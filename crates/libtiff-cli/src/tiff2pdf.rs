// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `tiff2pdf`: converts single/multi-page TIFF images into PDF 1.1+
//! documents supporting uncompressed, Flate (`/FlateDecode`), JPEG (`/DCTDecode`), and
//! CCITT G4 (`/CCITTFaxDecode`) streams, paper sizes, resolution overrides, and Info metadata.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Read as _, Seek as _, SeekFrom, Write};
use std::path::{Path, PathBuf};

use libtiff_core::TiffIo as _;

use crate::common::{
    BoxedIo, Photometric, TiffFile, TrackedVec, alloc_budgeted_cli_vec, checked_raster_bytes,
    composite_abgr_to_rgb, compression, dispatch_tool, expand_short_flags, get_resolution_dpi,
    get_string, get_u16_defaulted, get_u32, map_io_err, map_tiff_err, next_arg, open_tiff_read,
    parse_f64_arg, parse_i32_arg, parse_u64_arg, read_directory_as_rgba_tracked,
    read_raw_contig_or_separate_scanlines_tracked, require_codec, tag_ids,
};
use crate::pdf_streams::{jpeg_encode_baseline, zlib_compress};

/// Usage text for `tiff2pdf`.
pub const USAGE: &str = "\
usage:  tiff2pdf [options] input.tiff
where options are:
 -o: output to file name
 -j: compress with JPEG
 -z: compress with Zip/Deflate
 -q: compression quality
 -n: no compressed data passthrough
 -d: do not compress (decompress) - except monochrome to CCITT Group 4
 -i: invert colors
 -u: set distance unit, 'i' for inch, 'm' for centimeter
 -x: set x resolution default in dots per unit
 -y: set y resolution default in dots per unit
 -w: width in units
 -l: length in units
 -r: 'd' for resolution default, 'o' for resolution override
 -p: paper size, eg \"letter\", \"legal\", \"A4\"
 -F: make the tiff fill the PDF page
 -f: set PDF \"Fit Window\" user preference
 -e: date, overrides image or current date/time default, YYYYMMDDHHMMSS
 -c: sets document creator, overrides image software default
 -a: sets document author, overrides image artist default
 -t: sets document title, overrides image document name default
 -s: sets document subject, overrides image image description default
 -k: sets document keywords
 -b: set PDF \"Interpolate\" user preference
 -m: set memory allocation limit (in MiB). set to 0 to disable limit
 -h: usage
";

/// Internal PDF compression mode.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PdfCompMode {
    /// Automatic selection.
    Auto,
    /// DCT / JPEG.
    Jpeg,
    /// Flate.
    Flate,
    /// Uncompressed.
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResMode {
    Default,
    Override,
}

#[derive(Clone, Copy)]
enum PageDim {
    Points(f64),
    Units(f64),
}

/// Internal parsed options for `tiff2pdf`.
#[doc(hidden)]
#[allow(clippy::struct_excessive_bools)]
pub struct Options {
    out_file: Option<PathBuf>,
    /// Output PDF stream compression mode.
    pub comp: PdfCompMode,
    quality: i32,
    no_passthrough: bool,
    invert: bool,
    unit_cm: bool,
    xres: Option<f64>,
    yres: Option<f64>,
    page_w: Option<PageDim>,
    page_h: Option<PageDim>,
    res_mode: ResMode,
    fill_page: bool,
    fit_window: bool,
    interpolate: bool,
    date: Option<String>,
    creator: Option<String>,
    author: Option<String>,
    title: Option<String>,
    subject: Option<String>,
    keywords: Option<String>,
    max_mem_mib: Option<u64>,
    input: PathBuf,
    help: bool,
}

fn paper_size_points(name: &str) -> Option<(f64, f64)> {
    match name.to_ascii_lowercase().as_str() {
        "letter" => Some((612.0, 792.0)),
        "legal" => Some((612.0, 1008.0)),
        "executive" => Some((522.0, 756.0)),
        "tabloid" | "ledger" | "11x17" => Some((792.0, 1224.0)),
        "a0" => Some((2384.0, 3370.0)),
        "a1" => Some((1684.0, 2384.0)),
        "a2" => Some((1191.0, 1684.0)),
        "a3" => Some((842.0, 1191.0)),
        "a4" => Some((595.0, 842.0)),
        "a5" => Some((420.0, 595.0)),
        "a6" => Some((298.0, 420.0)),
        "b4" => Some((729.0, 1032.0)),
        "b5" => Some((516.0, 729.0)),
        "comm10" => Some((297.0, 684.0)),
        "dl" => Some((312.0, 624.0)),
        "c5" => Some((459.0, 649.0)),
        "monarch" => Some((279.0, 540.0)),
        _ => None,
    }
}

/// Parses `tiff2pdf` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "hjzdniFfb", "oqurxywlpcatsekm");
    let mut opts = Options {
        out_file: None,
        comp: PdfCompMode::Auto,
        quality: 75,
        no_passthrough: false,
        invert: false,
        unit_cm: false,
        xres: None,
        yres: None,
        page_w: None,
        page_h: None,
        res_mode: ResMode::Default,
        fill_page: false,
        fit_window: false,
        interpolate: false,
        date: None,
        creator: None,
        author: None,
        title: None,
        subject: None,
        keywords: None,
        max_mem_mib: Some(256),
        input: PathBuf::new(),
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
            "-o" => {
                opts.out_file = Some(PathBuf::from(next_arg(
                    &args, &mut idx, "-o", "tiff2pdf", USAGE,
                )?));
            }
            "-j" => opts.comp = PdfCompMode::Jpeg,
            "-z" => opts.comp = PdfCompMode::Flate,
            "-d" => opts.comp = PdfCompMode::None,
            "-q" => {
                let raw = next_arg(&args, &mut idx, "-q", "tiff2pdf", USAGE)?;
                let q = parse_i32_arg(raw, "-q", "tiff2pdf", USAGE)?;
                if !(1..=100).contains(&q) {
                    return Err(format!("tiff2pdf: -q quality must be 1..=100\n{USAGE}"));
                }
                opts.quality = q;
            }
            "-n" => opts.no_passthrough = true,
            "-i" => opts.invert = true,
            "-b" => opts.interpolate = true,
            "-F" => opts.fill_page = true,
            "-f" => opts.fit_window = true,
            "-u" => {
                let raw = next_arg(&args, &mut idx, "-u", "tiff2pdf", USAGE)?;
                opts.unit_cm = match raw {
                    "i" => false,
                    "m" => true,
                    _ => {
                        return Err(format!(
                            "tiff2pdf: -u expects 'i' or 'm', got '{raw}'\n{USAGE}"
                        ));
                    }
                };
            }
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "tiff2pdf", USAGE)?;
                opts.res_mode = match raw {
                    "d" => ResMode::Default,
                    "o" => ResMode::Override,
                    _ => {
                        return Err(format!(
                            "tiff2pdf: -r expects 'd' or 'o', got '{raw}'\n{USAGE}"
                        ));
                    }
                };
            }
            "-x" => {
                let raw = next_arg(&args, &mut idx, "-x", "tiff2pdf", USAGE)?;
                let r = parse_f64_arg(raw, "-x", "tiff2pdf", USAGE)?;
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!("tiff2pdf: -x must be > 0\n{USAGE}"));
                }
                opts.xres = Some(r);
            }
            "-y" => {
                let raw = next_arg(&args, &mut idx, "-y", "tiff2pdf", USAGE)?;
                let r = parse_f64_arg(raw, "-y", "tiff2pdf", USAGE)?;
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!("tiff2pdf: -y must be > 0\n{USAGE}"));
                }
                opts.yres = Some(r);
            }
            "-w" => {
                let raw = next_arg(&args, &mut idx, "-w", "tiff2pdf", USAGE)?;
                let w = parse_f64_arg(raw, "-w", "tiff2pdf", USAGE)?;
                if !w.is_finite() || w <= 0.0 {
                    return Err(format!("tiff2pdf: -w must be > 0\n{USAGE}"));
                }
                opts.page_w = Some(PageDim::Units(w));
            }
            "-l" => {
                let raw = next_arg(&args, &mut idx, "-l", "tiff2pdf", USAGE)?;
                let l = parse_f64_arg(raw, "-l", "tiff2pdf", USAGE)?;
                if !l.is_finite() || l <= 0.0 {
                    return Err(format!("tiff2pdf: -l must be > 0\n{USAGE}"));
                }
                opts.page_h = Some(PageDim::Units(l));
            }
            "-p" => {
                let raw = next_arg(&args, &mut idx, "-p", "tiff2pdf", USAGE)?;
                let (pw, ph) = paper_size_points(raw)
                    .ok_or_else(|| format!("tiff2pdf: unrecognized paper size '{raw}'\n{USAGE}"))?;
                opts.page_w = Some(PageDim::Points(pw));
                opts.page_h = Some(PageDim::Points(ph));
            }
            "-e" => {
                opts.date = Some(next_arg(&args, &mut idx, "-e", "tiff2pdf", USAGE)?.to_owned());
            }
            "-c" => {
                opts.creator = Some(next_arg(&args, &mut idx, "-c", "tiff2pdf", USAGE)?.to_owned());
            }
            "-a" => {
                opts.author = Some(next_arg(&args, &mut idx, "-a", "tiff2pdf", USAGE)?.to_owned());
            }
            "-t" => {
                opts.title = Some(next_arg(&args, &mut idx, "-t", "tiff2pdf", USAGE)?.to_owned());
            }
            "-s" => {
                opts.subject = Some(next_arg(&args, &mut idx, "-s", "tiff2pdf", USAGE)?.to_owned());
            }
            "-k" => {
                opts.keywords =
                    Some(next_arg(&args, &mut idx, "-k", "tiff2pdf", USAGE)?.to_owned());
            }
            "-m" => {
                let raw = next_arg(&args, &mut idx, "-m", "tiff2pdf", USAGE)?;
                opts.max_mem_mib = Some(parse_u64_arg(raw, "-m", "tiff2pdf", USAGE)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("tiff2pdf: invalid option -- '{other}'\n{USAGE}"));
            }
            path => pos.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    if pos.is_empty() {
        return Err(format!("tiff2pdf: No input file specified.\n{USAGE}"));
    }
    if pos.len() != 1 {
        return Err(USAGE.to_owned());
    }
    opts.input = pos.remove(0);
    Ok(opts)
}

#[derive(Clone, Copy)]
enum PdfFilter {
    None,
    Flate,
    Dct,
    CcittG4 { black_is_one: bool },
}

enum PdfStream {
    Owned(TrackedVec),
    StreamDirectContig {
        total_bytes: usize,
        invert_gray: bool,
        uncompressed_src: bool,
    },
}

/// Internal prepared PDF page payload.
#[doc(hidden)]
pub struct PdfPage {
    width: u32,
    height: u32,
    bps: u8,
    components: u8,
    is_cmyk: bool,
    filter: PdfFilter,
    stream: PdfStream,
    media_w: f64,
    media_h: f64,
    draw_w: f64,
    draw_h: f64,
    tx: f64,
    ty: f64,
}

fn pdf_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            '\\' => out.push_str("\\\\"),
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '\0' => out.push_str("\\000"),
            c => out.push(c),
        }
    }
    out
}

/// Extracts unsigned integer array tag values as `u64`.
#[doc(hidden)]
#[must_use]
pub fn tag_u64_values(file: &TiffFile<BoxedIo>, tag: u32) -> Option<Vec<u64>> {
    match file.get_field(tag)?.as_ref() {
        crate::common::TagValue::Long8s(v) => Some(v.clone()),
        crate::common::TagValue::Longs(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
        crate::common::TagValue::Shorts(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
        _ => None,
    }
}

/// Decodes contiguous stripped image bytes directly from `file`.
#[doc(hidden)]
pub fn read_direct_contig_strips(
    file: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    spp: u16,
) -> Result<TrackedVec, String> {
    let comp_id = get_u16_defaulted(file, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    require_codec(file, comp_id, "")?;
    let row_bytes = checked_raster_bytes(
        width,
        1,
        usize::from(spp),
        "raster row size overflows usize",
    )?;
    let total_bytes = checked_raster_bytes(
        width,
        height,
        usize::from(spp),
        "raster image size overflows usize",
    )?;
    let mut buf = alloc_budgeted_cli_vec(&file.tracker_arc(), total_bytes)?;
    let num_strips = map_tiff_err("failed counting strips", file.number_of_strips())?;
    let rps = get_u32(file, tag_ids::ROWSPERSTRIP)
        .unwrap_or(height)
        .clamp(1, height);
    let mut off = 0usize;
    for s in 0..num_strips {
        if off >= buf.len() {
            break;
        }
        let start_row = s.saturating_mul(rps);
        let strip_rows = rps.min(height.saturating_sub(start_row)).max(1);
        let expected_strip = map_tiff_err("strip size overflow", file.vstrip_size(strip_rows))?;
        let end = off
            .checked_add(expected_strip)
            .filter(|&e| e <= buf.len())
            .ok_or("decoded strip exceeds allocated image buffer")?;
        let _ = row_bytes;
        let n = map_tiff_err(
            "failed reading strip",
            file.read_encoded_strip(s, &mut buf[off..end]),
        )?;
        off += n.min(expected_strip);
    }
    Ok(buf)
}

/// Builds a PDF page object from the current TIFF directory.
#[doc(hidden)]
pub fn build_pdf_page(file: &mut TiffFile<BoxedIo>, opts: &Options) -> Result<PdfPage, String> {
    let Some(width) = get_u32(file, tag_ids::IMAGEWIDTH) else {
        return Err(String::from("missing ImageWidth tag"));
    };
    let Some(height) = get_u32(file, tag_ids::IMAGELENGTH) else {
        return Err(String::from("missing ImageLength tag"));
    };
    let photo = get_u16_defaulted(file, tag_ids::PHOTOMETRIC).unwrap_or(1);
    let bps = get_u16_defaulted(file, tag_ids::BITSPERSAMPLE).unwrap_or(1);
    let spp = get_u16_defaulted(file, tag_ids::SAMPLESPERPIXEL).unwrap_or(1);
    let in_comp = get_u16_defaulted(file, tag_ids::COMPRESSION).unwrap_or(1);

    let (fx, fy) = get_resolution_dpi(file);
    let unit_to_dpi = if opts.unit_cm { 2.54 } else { 1.0 };
    let def_x = opts.xres.map_or(300.0, |v| v * unit_to_dpi);
    let def_y = opts.yres.map_or(300.0, |v| v * unit_to_dpi);
    let (xres, yres) = match opts.res_mode {
        ResMode::Override => (def_x, def_y),
        ResMode::Default => (
            fx.filter(|&r| r.is_finite() && r > 0.0).unwrap_or(def_x),
            fy.filter(|&r| r.is_finite() && r > 0.0).unwrap_or(def_y),
        ),
    };
    let img_w_pts = f64::from(width) * 72.0 / xres;
    let img_h_pts = f64::from(height) * 72.0 / yres;

    let unit_pts = if opts.unit_cm { 72.0 / 2.54 } else { 72.0 };
    let to_pts = |d: PageDim| match d {
        PageDim::Points(p) => p,
        PageDim::Units(u) => u * unit_pts,
    };
    let (media_w, media_h) = match (opts.page_w, opts.page_h) {
        (Some(pw), Some(ph)) => (to_pts(pw), to_pts(ph)),
        _ => (img_w_pts, img_h_pts),
    };
    let (draw_w, draw_h, tx, ty) = if opts.fill_page {
        let s = (media_w / img_w_pts).min(media_h / img_h_pts);
        let dw = img_w_pts * s;
        let dh = img_h_pts * s;
        (dw, dh, (media_w - dw) / 2.0, (media_h - dh) / 2.0)
    } else if opts.page_w.is_some() && opts.page_h.is_some() {
        let s = (media_w / img_w_pts).min(media_h / img_h_pts).min(1.0);
        let dw = img_w_pts * s;
        let dh = img_h_pts * s;
        (dw, dh, (media_w - dw) / 2.0, (media_h - dh) / 2.0)
    } else {
        (img_w_pts, img_h_pts, 0.0, 0.0)
    };

    let tracker = file.tracker_arc();

    // Fast passthrough for single-strip CCITT Group 4 monochrome TIFFs.
    let allow_g4_passthrough =
        !opts.no_passthrough && !matches!(opts.comp, PdfCompMode::Flate | PdfCompMode::Jpeg);
    if bps == 1 && spp == 1 && matches!(photo, 0 | 1) {
        if allow_g4_passthrough
            && !file.is_tiled()
            && in_comp == compression::CCITT_FAX4
            && file.number_of_strips().unwrap_or(0) == 1
        {
            let raw_bc = map_tiff_err("failed reading raw G4 strip size", file.raw_strip_size(0))?;
            let Some(strip_off) = file
                .get_field(tag_ids::STRIPOFFSETS)
                .and_then(|v| v.first_u64())
            else {
                return Err(String::from("missing StripOffsets tag"));
            };
            let file_len = map_tiff_err("failed querying stream length", file.io().len())?;
            let raw_bc_u64 = u64::try_from(raw_bc).unwrap_or(u64::MAX);
            if strip_off
                .checked_add(raw_bc_u64)
                .is_none_or(|end| end > file_len)
            {
                return Err("raw G4 strip extends beyond end of file".to_owned());
            }
            let mut raw_g4 = alloc_budgeted_cli_vec(&tracker, raw_bc)?;
            let _ = map_tiff_err(
                "failed reading raw G4 strip",
                file.read_raw_strip(0, &mut raw_g4),
            )?;
            if get_u16_defaulted(file, tag_ids::FILLORDER).unwrap_or(1) == 2 {
                libtiff_core::reverse_bits(&mut raw_g4);
            }
            let black_is_one = photo == Photometric::MinIsBlack as u16;
            return Ok(PdfPage {
                width,
                height,
                bps: 1,
                components: 1,
                is_cmyk: false,
                filter: PdfFilter::CcittG4 { black_is_one },
                stream: PdfStream::Owned(raw_g4),
                media_w,
                media_h,
                draw_w,
                draw_h,
                tx,
                ty,
            });
        }

        let (_, _, _, _, _, mut mono) = read_raw_contig_or_separate_scanlines_tracked(file)?;
        if photo == Photometric::MinIsWhite as u16 {
            for b in &mut *mono {
                *b = !*b;
            }
        }
        let (stream, filter) = match opts.comp {
            PdfCompMode::Flate => (zlib_compress(&mono, Some(&tracker))?, PdfFilter::Flate),
            _ => (mono, PdfFilter::None),
        };
        return Ok(PdfPage {
            width,
            height,
            bps: 1,
            components: 1,
            is_cmyk: false,
            filter,
            stream: PdfStream::Owned(stream),
            media_w,
            media_h,
            draw_w,
            draw_h,
            tx,
            ty,
        });
    }

    let orient = get_u16_defaulted(file, tag_ids::ORIENTATION).unwrap_or(1);
    let planar = get_u16_defaulted(file, tag_ids::PLANARCONFIG).unwrap_or(1);
    let fill_order = get_u16_defaulted(file, tag_ids::FILLORDER).unwrap_or(1);
    let direct_contig_ok = orient == 1 && !file.is_tiled() && planar == 1 && fill_order == 1;
    let stream_uncomp_mode = matches!(opts.comp, PdfCompMode::Auto | PdfCompMode::None);

    let direct_spp_photo: Option<(u8, bool, bool)> =
        if photo == Photometric::Separated as u16 && bps == 8 && spp == 4 {
            Some((4, true, false))
        } else if matches!(photo, 0 | 1) && bps == 8 && spp == 1 {
            Some((1, false, photo == Photometric::MinIsWhite as u16))
        } else if photo == Photometric::Rgb as u16
            && bps == 8
            && spp == 3
            && orient == 1
            && file.get_field(tag_ids::EXTRASAMPLES).is_none()
        {
            Some((3, false, false))
        } else {
            None
        };

    if direct_contig_ok
        && stream_uncomp_mode
        && let Some((components, is_cmyk, invert_gray)) = direct_spp_photo
    {
        require_codec(file, in_comp, "")?;
        let total_bytes = checked_raster_bytes(
            width,
            height,
            usize::from(components),
            "raster image size overflows usize",
        )?;
        let _ = map_tiff_err("failed counting strips", file.number_of_strips())?;
        let _ = map_tiff_err("strip size overflow", file.strip_size())?;
        return Ok(PdfPage {
            width,
            height,
            bps: 8,
            components,
            is_cmyk,
            filter: PdfFilter::None,
            stream: PdfStream::StreamDirectContig {
                total_bytes,
                invert_gray,
                uncompressed_src: in_comp == compression::NONE,
            },
            media_w,
            media_h,
            draw_w,
            draw_h,
            tx,
            ty,
        });
    }

    let (components, is_cmyk, raw_pixels) = if let Some((components, is_cmyk, invert_gray)) =
        direct_spp_photo
    {
        let mut raw = if direct_contig_ok {
            read_direct_contig_strips(file, width, height, u16::from(components))?
        } else {
            read_raw_contig_or_separate_scanlines_tracked(file)?.5
        };
        if invert_gray {
            for b in &mut *raw {
                *b = 255 - *b;
            }
        }
        (components, is_cmyk, raw)
    } else {
        let (_, _, abgr) = read_directory_as_rgba_tracked(file)?;
        let rgb_bytes = checked_raster_bytes(width, height, 3, "RGB buffer size overflows usize")?;
        let mut rgb = alloc_budgeted_cli_vec(&tracker, rgb_bytes)?;
        for (dst, &px) in rgb.chunks_exact_mut(3).zip(abgr.iter()) {
            let c = composite_abgr_to_rgb(px, Some(255));
            dst[0] = c[0];
            dst[1] = c[1];
            dst[2] = c[2];
        }
        drop(abgr);
        (3u8, false, rgb)
    };

    let (stream, filter) = match opts.comp {
        PdfCompMode::Flate => (
            zlib_compress(&raw_pixels, Some(&tracker))?,
            PdfFilter::Flate,
        ),
        PdfCompMode::Jpeg => (
            jpeg_encode_baseline(
                &raw_pixels,
                width,
                height,
                components,
                opts.quality,
                Some(&tracker),
            )?,
            PdfFilter::Dct,
        ),
        PdfCompMode::Auto | PdfCompMode::None => (raw_pixels, PdfFilter::None),
    };

    Ok(PdfPage {
        width,
        height,
        bps: 8,
        components,
        is_cmyk,
        filter,
        stream: PdfStream::Owned(stream),
        media_w,
        media_h,
        draw_w,
        draw_h,
        tx,
        ty,
    })
}

trait PdfWrite: Write {
    fn as_file_mut(&mut self) -> Option<&mut File> {
        None
    }
}

impl PdfWrite for File {
    fn as_file_mut(&mut self) -> Option<&mut File> {
        Some(self)
    }
}

impl PdfWrite for &mut dyn Write {}

struct CountingWriter<'a> {
    inner: BufWriter<&'a mut dyn PdfWrite>,
    written: u64,
}

impl<'a> CountingWriter<'a> {
    fn with_capacity(w: &'a mut dyn PdfWrite, cap: usize) -> Self {
        Self {
            inner: BufWriter::with_capacity(cap, w),
            written: 0,
        }
    }

    fn flush_as_file(&mut self) -> Result<Option<&mut File>, String> {
        map_io_err("write error", self.inner.flush())?;
        Ok(self.inner.get_mut().as_file_mut())
    }

    fn write_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        map_io_err("write error", self.inner.write_all(data))?;
        self.written += u64::try_from(data.len()).unwrap_or(0);
        Ok(())
    }

    fn write_bytes_direct(&mut self, data: &[u8]) -> Result<(), String> {
        map_io_err("write error", self.inner.flush())?;
        map_io_err("write error", self.inner.get_mut().write_all(data))?;
        self.written += u64::try_from(data.len()).unwrap_or(0);
        Ok(())
    }

    fn push_obj(&mut self, offsets: &mut [u64], id: usize, body: &[u8]) -> Result<(), String> {
        offsets[id] = self.written;
        self.write_bytes(format!("{id} 0 obj\n").as_bytes())?;
        self.write_bytes(body)?;
        self.write_bytes(b"\nendobj\n")
    }

    fn push_next_obj(&mut self, offsets: &mut Vec<u64>, body: &[u8]) -> Result<(), String> {
        let id = offsets.len();
        offsets.push(self.written);
        self.write_bytes(format!("{id} 0 obj\n").as_bytes())?;
        self.write_bytes(body)?;
        self.write_bytes(b"\nendobj\n")
    }

    fn flush(mut self) -> Result<(), String> {
        map_io_err("write error", self.inner.flush())
    }
}

fn write_pdf_header_and_metadata(
    cw: &mut CountingWriter<'_>,
    offsets: &mut Vec<u64>,
    opts: &Options,
    info_defaults: (
        &Option<String>,
        &Option<String>,
        &Option<String>,
        &Option<String>,
    ),
) -> Result<(), String> {
    let version = if opts.comp == PdfCompMode::Flate {
        b"%PDF-1.2 \n%\xE2\xE3\xCF\xD3\n".as_slice()
    } else {
        b"%PDF-1.1 \n%\xE2\xE3\xCF\xD3\n".as_slice()
    };
    cw.write_bytes(version)?;

    offsets.push(0); // obj 0

    // Object 1: Catalog
    let mut cat = String::from("<< \n/Type /Catalog \n/Pages 3 0 R \n");
    if opts.fit_window {
        cat.push_str("/ViewerPreferences <</FitWindow true>>\n");
    }
    cat.push_str(">>");
    cw.push_next_obj(offsets, cat.as_bytes())?;

    // Object 2: Info
    let date_str = opts
        .date
        .clone()
        .unwrap_or_else(|| String::from("20260101000000"));
    let creator = opts.creator.as_ref().or(info_defaults.0.as_ref());
    let author = opts.author.as_ref().or(info_defaults.1.as_ref());
    let title = opts.title.as_ref().or(info_defaults.2.as_ref());
    let subject = opts.subject.as_ref().or(info_defaults.3.as_ref());

    let mut info = String::from("<< \n");
    if !date_str.is_empty() {
        let _ = writeln!(info, "/CreationDate (D:{})", pdf_escape_str(&date_str));
        let _ = writeln!(info, "/ModDate (D:{})", pdf_escape_str(&date_str));
    }
    let _ = writeln!(info, "/Producer (libtiff-rs / tiff2pdf)");
    if let Some(s) = creator.filter(|v| !v.is_empty()) {
        let _ = writeln!(info, "/Creator ({})", pdf_escape_str(s));
    }
    if let Some(s) = author.filter(|v| !v.is_empty()) {
        let _ = writeln!(info, "/Author ({})", pdf_escape_str(s));
    }
    if let Some(s) = title.filter(|v| !v.is_empty()) {
        let _ = writeln!(info, "/Title ({})", pdf_escape_str(s));
    }
    if let Some(s) = subject.filter(|v| !v.is_empty()) {
        let _ = writeln!(info, "/Subject ({})", pdf_escape_str(s));
    }
    if let Some(s) = opts.keywords.as_ref().filter(|v| !v.is_empty()) {
        let _ = writeln!(info, "/Keywords ({})", pdf_escape_str(s));
    }
    info.push_str(">>");
    cw.push_next_obj(offsets, info.as_bytes())?;

    // Reserve Object 3: /Pages (written after all pages so streams need not be buffered).
    offsets.push(0);
    Ok(())
}

fn next_strip_run(
    offs: &[u64],
    s: usize,
    n_strips: usize,
    full_strip_bytes: usize,
    last_strip_bytes: usize,
    max_run: usize,
) -> (usize, usize) {
    let run_start = offs[s];
    let mut run_len = if s + 1 < n_strips {
        full_strip_bytes
    } else {
        last_strip_bytes
    };
    let mut end_s = s + 1;
    while end_s < n_strips && offs[end_s] == run_start + run_len as u64 {
        let next_len = if end_s + 1 < n_strips {
            full_strip_bytes
        } else {
            last_strip_bytes
        };
        if run_len.saturating_add(next_len) > max_run {
            break;
        }
        run_len += next_len;
        end_s += 1;
    }
    (run_len, end_s)
}

fn stream_direct_contig_to_writer(
    src: &mut TiffFile<BoxedIo>,
    cw: &mut CountingWriter<'_>,
    p: &PdfPage,
    total_bytes: usize,
    invert_gray: bool,
    uncompressed_src: bool,
    src_path: Option<&Path>,
) -> Result<usize, String> {
    let num_strips = map_tiff_err("failed counting strips", src.number_of_strips())?;
    let rps = get_u32(src, tag_ids::ROWSPERSTRIP)
        .unwrap_or(p.height)
        .clamp(1, p.height);

    if uncompressed_src
        && !invert_gray
        && let (Some(offs), Some(bcs), Ok(file_len)) = (
            tag_u64_values(src, tag_ids::STRIPOFFSETS),
            tag_u64_values(src, tag_ids::STRIPBYTECOUNTS),
            src.io().len(),
        )
        && offs.len() >= num_strips as usize
        && bcs.len() >= num_strips as usize
    {
        let n_strips = num_strips as usize;
        let full_strip_bytes = map_tiff_err("strip size overflow", src.vstrip_size(rps))?;
        let rem_rows = p.height % rps;
        let last_strip_bytes = if rem_rows == 0 {
            full_strip_bytes
        } else {
            map_tiff_err("strip size overflow", src.vstrip_size(rem_rows))?
        };
        let mut all_valid = n_strips > 0;
        let mut expected_sum = 0usize;
        for s in 0..n_strips {
            let expected_strip = if s + 1 < n_strips {
                full_strip_bytes
            } else {
                last_strip_bytes
            };
            let req = u64::try_from(expected_strip).unwrap_or(u64::MAX);
            if bcs[s] < req || offs[s].checked_add(req).is_none_or(|end| end > file_len) {
                all_valid = false;
                break;
            }
            expected_sum = expected_sum.saturating_add(expected_strip);
        }
        if all_valid && expected_sum == total_bytes {
            if let Some(in_path) = src_path
                && let Ok(mut raw_in) = File::open(in_path)
                && let Some(dst_file) = cw.flush_as_file()?
            {
                let mut written = 0usize;
                let mut copied_total = 0u64;
                let mut s = 0usize;
                while s < n_strips {
                    let run_start = offs[s];
                    let (run_len, end_s) = next_strip_run(
                        &offs,
                        s,
                        n_strips,
                        full_strip_bytes,
                        last_strip_bytes,
                        usize::MAX,
                    );
                    let copied = map_io_err(
                        "failed copying uncompressed strip",
                        raw_in.seek(SeekFrom::Start(run_start)).and_then(|_| {
                            std::io::copy(&mut (&raw_in).take(run_len as u64), dst_file)
                        }),
                    )?;
                    copied_total += copied;
                    written += usize::try_from(copied).unwrap_or(run_len);
                    s = end_s;
                }
                cw.written += copied_total;
                return Ok(written);
            }

            let chunk_cap = total_bytes.clamp(1, 512 * 1024);
            let mut chunk = alloc_budgeted_cli_vec(&src.tracker_arc(), chunk_cap)?;
            let mut written = 0usize;
            let mut s = 0usize;
            while s < n_strips {
                let run_start = offs[s];
                let (run_len, end_s) = next_strip_run(
                    &offs,
                    s,
                    n_strips,
                    full_strip_bytes,
                    last_strip_bytes,
                    chunk.len(),
                );
                let mut pos = run_start;
                let mut rem = run_len;
                while rem > 0 {
                    let take = rem.min(chunk.len());
                    map_tiff_err(
                        "failed reading uncompressed strip",
                        src.io().read_at(pos, &mut chunk[..take]),
                    )?;
                    cw.write_bytes_direct(&chunk[..take])?;
                    pos += take as u64;
                    rem -= take;
                    written += take;
                }
                s = end_s;
            }
            return Ok(written);
        }
    }

    let max_strip = map_tiff_err("strip size overflow", src.strip_size())?;
    let mut strip_buf = alloc_budgeted_cli_vec(&src.tracker_arc(), max_strip)?;
    let mut written = 0usize;
    for s in 0..num_strips {
        if written >= total_bytes {
            break;
        }
        let start_row = s.saturating_mul(rps);
        let strip_rows = rps.min(p.height.saturating_sub(start_row)).max(1);
        let expected_strip = map_tiff_err("strip size overflow", src.vstrip_size(strip_rows))?
            .min(strip_buf.len())
            .min(total_bytes - written);
        let n = map_tiff_err(
            "failed reading strip",
            src.read_encoded_strip(s, &mut strip_buf[..expected_strip]),
        )?;
        let take = n.min(expected_strip);
        if invert_gray {
            for b in &mut strip_buf[..take] {
                *b = 255 - *b;
            }
        }
        cw.write_bytes(&strip_buf[..take])?;
        written += take;
    }
    Ok(written)
}

fn write_pdf_page(
    src: &mut TiffFile<BoxedIo>,
    cw: &mut CountingWriter<'_>,
    offsets: &mut Vec<u64>,
    page_idx: usize,
    p: &PdfPage,
    opts: &Options,
    src_path: Option<&Path>,
) -> Result<(), String> {
    let page_obj = 4 + page_idx * 5;
    let cont_obj = page_obj + 1;
    let cont_len_obj = page_obj + 2;
    let img_obj = page_obj + 3;
    let img_len_obj = page_obj + 4;
    let im_name = format!("Im{}", page_idx + 1);
    let procset = if p.components == 1 {
        "/ImageB"
    } else {
        "/ImageC"
    };

    let page_body = format!(
        "<<\n/Type /Page \n/Parent 3 0 R \n/MediaBox [0.0000 0.0000 {:.4} {:.4}] \n\
         /Contents {cont_obj} 0 R \n/Resources << \n/XObject <<\n/{im_name} {img_obj} 0 R >>\n\
         /ProcSet [ {procset} ]\n>>\n>>",
        p.media_w, p.media_h
    );
    cw.push_next_obj(offsets, page_body.as_bytes())?;

    let cont_stream = format!(
        "q  {:.4} 0.0000 0.0000 {:.4} {:.4} {:.4} cm /{im_name} Do Q\n",
        p.draw_w, p.draw_h, p.tx, p.ty
    );
    let cont_body =
        format!("<< \n/Length {cont_len_obj} 0 R \n >>\nstream\n{cont_stream}\nendstream");
    cw.push_next_obj(offsets, cont_body.as_bytes())?;
    cw.push_next_obj(offsets, cont_stream.len().to_string().as_bytes())?;

    let cs = if p.is_cmyk {
        "/DeviceCMYK"
    } else if p.components == 3 {
        "/DeviceRGB"
    } else {
        "/DeviceGray"
    };
    let mut dict = format!(
        "<< \n/Length {img_len_obj} 0 R \n/Type /XObject \n/Subtype /Image \n/Name /{im_name}\n\
         /Width {}\n/Height {}\n/BitsPerComponent {}\n/ColorSpace {cs} \n",
        p.width, p.height, p.bps
    );
    match p.filter {
        PdfFilter::None => {}
        PdfFilter::Flate => dict.push_str("/Filter /FlateDecode \n"),
        PdfFilter::Dct => {
            dict.push_str("/Filter /DCTDecode ");
            if p.components == 3 {
                dict.push_str("/DecodeParms << /ColorTransform 1 >>\n");
            }
        }
        PdfFilter::CcittG4 { black_is_one } => {
            let _ = writeln!(
                dict,
                "/Filter /CCITTFaxDecode \n/DecodeParms << /K -1 /Columns {} /Rows {} /BlackIs1 {} >>",
                p.width,
                p.height,
                if black_is_one { "true" } else { "false" }
            );
        }
    }
    if opts.interpolate {
        dict.push_str("/Interpolate true \n");
    }
    if opts.invert {
        let dec = match p.components {
            4 => "[1 0 1 0 1 0 1 0]",
            3 => "[1 0 1 0 1 0]",
            _ => "[1 0]",
        };
        let _ = writeln!(dict, "/Decode {dec}");
    }
    dict.push_str(" >>\nstream\n");

    offsets.push(cw.written);
    cw.write_bytes(format!("{img_obj} 0 obj\n").as_bytes())?;
    cw.write_bytes(dict.as_bytes())?;
    let stream_len = match &p.stream {
        PdfStream::Owned(bytes) => {
            cw.write_bytes(bytes)?;
            bytes.len()
        }
        &PdfStream::StreamDirectContig {
            total_bytes,
            invert_gray,
            uncompressed_src,
            ..
        } => stream_direct_contig_to_writer(
            src,
            cw,
            p,
            total_bytes,
            invert_gray,
            uncompressed_src,
            src_path,
        )?,
    };
    cw.write_bytes(b"\nendstream\nendobj\n")?;

    cw.push_next_obj(offsets, stream_len.to_string().as_bytes())
}

fn finish_pdf(
    mut cw: CountingWriter<'_>,
    mut offsets: Vec<u64>,
    page_count: usize,
) -> Result<(), String> {
    let mut kids = String::new();
    for i in 0..page_count {
        let page_obj = 4 + i * 5;
        let _ = write!(kids, "{page_obj} 0 R ");
    }
    let pages_body = format!("<< \n/Type /Pages \n/Kids [ {kids}]\n/Count {page_count} \n>>");
    cw.push_obj(&mut offsets, 3, pages_body.as_bytes())?;

    let xref_offset = cw.written;
    let total_objs = offsets.len();
    cw.write_bytes(format!("xref\n0 {total_objs} \n0000000000 65535 f \n").as_bytes())?;
    for &off in &offsets[1..] {
        cw.write_bytes(format!("{off:010} 00000 n \n").as_bytes())?;
    }
    let trailer = format!(
        "trailer\n<<\n/Size {total_objs}\n/Root 1 0 R \n/Info 2 0 R \n>>\nstartxref\n{xref_offset}\n%%EOF\n"
    );
    cw.write_bytes(trailer.as_bytes())?;
    cw.flush()
}

fn stream_pdf_inner(
    src: &mut TiffFile<BoxedIo>,
    page0: PdfPage,
    w: &mut dyn PdfWrite,
    opts: &Options,
    info_defaults: (
        &Option<String>,
        &Option<String>,
        &Option<String>,
        &Option<String>,
    ),
    buf_cap: usize,
    src_path: Option<&Path>,
) -> Result<(), String> {
    let mut cw = CountingWriter::with_capacity(w, buf_cap);
    let mut offsets = Vec::new();
    write_pdf_header_and_metadata(&mut cw, &mut offsets, opts, info_defaults)?;

    write_pdf_page(src, &mut cw, &mut offsets, 0, &page0, opts, src_path)?;
    drop(page0);

    let mut page_count = 1usize;
    while map_tiff_err("tiff2pdf: failed reading directory", src.read_directory())? {
        let page = build_pdf_page(src, opts)?;
        write_pdf_page(
            src,
            &mut cw,
            &mut offsets,
            page_count,
            &page,
            opts,
            src_path,
        )?;
        page_count += 1;
    }

    finish_pdf(cw, offsets, page_count)
}

/// Streams a multi-page TIFF document to a PDF writer with explicit buffer capacity.
#[doc(hidden)]
pub fn stream_pdf_to_writer_with_cap(
    src: &mut TiffFile<BoxedIo>,
    page0: PdfPage,
    mut w: &mut dyn Write,
    opts: &Options,
    info_defaults: (
        &Option<String>,
        &Option<String>,
        &Option<String>,
        &Option<String>,
    ),
    buf_cap: usize,
) -> Result<(), String> {
    stream_pdf_inner(src, page0, &mut w, opts, info_defaults, buf_cap, None)
}

/// Runs `tiff2pdf` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("tiff2pdf", args, out, err, run_inner)
}

fn run_inner(args: &[String], mut out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut src = open_tiff_read(&opts.input, opts.max_mem_mib)?;

    let def_creator = get_string(&src, tag_ids::SOFTWARE);
    let def_author = get_string(&src, tag_ids::ARTIST);
    let def_title = get_string(&src, tag_ids::DOCUMENTNAME);
    let def_subject = get_string(&src, tag_ids::IMAGEDESCRIPTION);
    let page0 = build_pdf_page(&mut src, &opts)?;

    let info_defaults = (&def_creator, &def_author, &def_title, &def_subject);
    if let Some(out_path) = &opts.out_file {
        let mut f = match File::create(out_path) {
            Ok(f) => f,
            Err(e) => return Err(format!("tiff2pdf: {}: {e}", out_path.display())),
        };
        stream_pdf_inner(
            &mut src,
            page0,
            &mut f,
            &opts,
            info_defaults,
            256 * 1024,
            Some(&opts.input),
        )
    } else {
        stream_pdf_inner(
            &mut src,
            page0,
            &mut out,
            &opts,
            info_defaults,
            256 * 1024,
            Some(&opts.input),
        )
    }
}
