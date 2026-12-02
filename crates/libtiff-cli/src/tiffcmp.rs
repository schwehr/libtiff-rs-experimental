// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust drop-in replacement for `LibTIFF` 4.7.2 `tiffcmp`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::common::{
    BoxedIo, PlanarConfig, SampleFormat, TagValue, TiffFile, TrackedVec, alloc_budgeted_cli_vec,
    compression, expand_short_flags, open_options_from_mib, open_tiff_file, opt_u16_field,
    req_u32_field, tag_ids,
};

const USAGE: &str = "\
LIBTIFF, Version 4.7.2 (libtiff-rs)
Compare the tags and data in two TIFF files

usage: tiffcmp [options] file1 file2
where options are:
 -l\t\tlist each byte of image data that differs between the files
 -z #\t\tlist specified number of bytes that differs between the files
 -t\t\tignore any differences in directory tags
";

/// Internal parsed options for `tiffcmp`.
#[doc(hidden)]
#[allow(clippy::struct_excessive_bools)]
pub struct CmpOptions {
    stop_on_err: Option<usize>,
    ignore_tags: bool,
    show_help: bool,
    file1: PathBuf,
    file2: PathBuf,
}

/// Parses `tiffcmp` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<CmpOptions, String> {
    let expanded = expand_short_flags(args, "hlt", "z");
    let mut stop_on_err = Some(1usize);
    let mut ignore_tags = false;
    let mut files = Vec::new();
    let mut idx = 0usize;

    while idx < expanded.len() {
        let arg = &expanded[idx];
        if arg == "--" {
            for rest in &expanded[idx + 1..] {
                files.push(PathBuf::from(rest));
            }
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            files.push(PathBuf::from(arg));
            idx += 1;
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                return Ok(CmpOptions {
                    stop_on_err,
                    ignore_tags,
                    show_help: true,
                    file1: PathBuf::new(),
                    file2: PathBuf::new(),
                });
            }
            "-l" => stop_on_err = None,
            "-t" => ignore_tags = true,
            "-z" => {
                idx += 1;
                let val = expanded
                    .get(idx)
                    .ok_or_else(|| String::from("tiffcmp: option requires an argument -- 'z'"))?;
                let n = val
                    .parse::<usize>()
                    .map_err(|_| format!("tiffcmp: invalid -z limit '{val}'"))?;
                stop_on_err = if n == 0 { None } else { Some(n) };
            }
            other => return Err(format!("tiffcmp: invalid option -- '{other}'")),
        }
        idx += 1;
    }

    if files.len() != 2 {
        return Err(format!("tiffcmp: expected 2 files, got {}", files.len()));
    }
    let file2 = files.pop().expect("len 2");
    let file1 = files.pop().expect("len 2");
    Ok(CmpOptions {
        stop_on_err,
        ignore_tags,
        show_help: false,
        file1,
        file2,
    })
}

/// Executes `tiffcmp` with CLI arguments (excluding `argv[0]`), returning `0` on match,
/// `1` on content/tag/directory difference, and `2` on CLI usage or open error.
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    run_impl(args, out, err)
}

fn run_impl(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(msg) => {
            let _ = writeln!(err, "{msg}");
            let _ = write!(err, "{USAGE}");
            return 2;
        }
    };
    if opts.show_help {
        let _ = write!(out, "{USAGE}");
        return 0;
    }

    let open_opts = open_options_from_mib(None);
    let mut tif1 = match open_tiff_file(&opts.file1, "r", open_opts.clone()) {
        Ok(f) => f,
        Err(e) => {
            let _ = writeln!(err, "{e}");
            return 2;
        }
    };
    let mut tif2 = match open_tiff_file(&opts.file2, "r", open_opts) {
        Ok(f) => f,
        Err(e) => {
            let _ = writeln!(err, "{e}");
            return 2;
        }
    };

    let name1 = opts.file1.display().to_string();
    let name2 = opts.file2.display().to_string();
    let mut dir = 0usize;
    let mut any_diff = false;

    loop {
        if dir > 0 {
            let _ = writeln!(out, "Directory {dir}:");
        }
        let dir_matched =
            compare_directories(&mut tif1, &mut tif2, &name1, &name2, &opts, out, err);
        if !dir_matched {
            any_diff = true;
            if opts.stop_on_err == Some(1) {
                return 1;
            }
        }

        let n1 = tif1.read_directory().unwrap_or(false);
        let n2 = tif2.read_directory().unwrap_or(false);
        if n1 != n2 {
            let ended = if n1 { &name2 } else { &name1 };
            let _ = writeln!(out, "No more directories for {ended}");
            return 1;
        }
        if !n1 {
            break;
        }
        dir += 1;
    }

    i32::from(any_diff)
}

fn alloc_cmp_buf(
    tif: &TiffFile<BoxedIo>,
    size: usize,
    name: &str,
    kind: &str,
    err: &mut dyn Write,
) -> Option<TrackedVec> {
    let Ok(buf) = alloc_budgeted_cli_vec(&tif.tracker_arc(), size) else {
        let _ = writeln!(err, "{name}: {kind} size {size} exceeds memory budget");
        return None;
    };
    Some(buf)
}

/// Allocates a pair of comparison buffers under each file's memory tracker.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn alloc_cmp_pair(
    tif1: &TiffFile<BoxedIo>,
    tif2: &TiffFile<BoxedIo>,
    sz1: usize,
    sz2: usize,
    name1: &str,
    name2: &str,
    kind: &str,
    err: &mut dyn Write,
) -> Option<(TrackedVec, TrackedVec)> {
    let b1 = alloc_cmp_buf(tif1, sz1, name1, kind, err)?;
    let b2 = alloc_cmp_buf(tif2, sz2, name2, kind, err)?;
    Some((b1, b2))
}

/// Extracts `(width, height, row_bytes)` for a directory if valid.
#[doc(hidden)]
#[must_use]
pub fn strip_dims(t: &TiffFile<BoxedIo>) -> Option<(u32, u32, usize)> {
    let w = req_u32_field(t, tag_ids::IMAGEWIDTH, "ImageWidth").ok()?;
    let h = req_u32_field(t, tag_ids::IMAGELENGTH, "ImageLength").ok()?;
    let rb = t.vstrip_size(1).ok()?;
    Some((w, h, rb))
}

/// Compares directory tags and raster payloads between two TIFF handles.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn compare_directories(
    tif1: &mut TiffFile<BoxedIo>,
    tif2: &mut TiffFile<BoxedIo>,
    name1: &str,
    name2: &str,
    opts: &CmpOptions,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> bool {
    let tags_ok = check_tags(tif1, tif2, name1, name2, opts.ignore_tags, out);
    if !tags_ok && !opts.ignore_tags {
        return false;
    }

    if tif1.is_tiled() {
        let _ = writeln!(err, "{name1}: Can not read scanlines from a tiled image.");
        let _ = writeln!(out, "{name1}: EOF at scanline 0");
        return false;
    }
    if tif2.is_tiled() {
        let _ = writeln!(err, "{name2}: Can not read scanlines from a tiled image.");
        let _ = writeln!(out, "{name2}: EOF at scanline 0");
        return false;
    }

    let (Some((w1, h1, rb1)), Some((w2, h2, rb2))) = (strip_dims(tif1), strip_dims(tif2)) else {
        return false;
    };
    let bps1 = opt_u16_field(tif1, tag_ids::BITSPERSAMPLE).unwrap_or(1);
    let bps2 = opt_u16_field(tif2, tag_ids::BITSPERSAMPLE).unwrap_or(1);
    let spp1 = opt_u16_field(tif1, tag_ids::SAMPLESPERPIXEL).unwrap_or(1);
    let spp2 = opt_u16_field(tif2, tag_ids::SAMPLESPERPIXEL).unwrap_or(1);
    if w1 != w2 || h1 != h2 || bps1 != bps2 || spp1 != spp2 {
        return false;
    }

    let pc1 = match opt_u16_field(tif1, tag_ids::PLANARCONFIG).unwrap_or(1) {
        2 => PlanarConfig::Separate,
        _ => PlanarConfig::Contig,
    };
    let pc2 = match opt_u16_field(tif2, tag_ids::PLANARCONFIG).unwrap_or(1) {
        2 => PlanarConfig::Separate,
        _ => PlanarConfig::Contig,
    };
    if pc1 != pc2 && !bps1.is_multiple_of(8) {
        let _ = writeln!(
            err,
            "Can't handle different planar configuration w/ different bits/sample"
        );
        return false;
    }

    let sf = SampleFormat::from_u16(opt_u16_field(tif1, tag_ids::SAMPLEFORMAT).unwrap_or(1))
        .unwrap_or(SampleFormat::Uint);

    let mut diffs = 0usize;
    let width = usize::try_from(w1).unwrap_or(0);
    let spp = usize::from(spp1.max(1));

    if pc1 == pc2
        && rb1 == rb2
        && rb1 > 0
        && opt_u16_field(tif1, tag_ids::PHOTOMETRIC).unwrap_or(1) != 6
        && opt_u16_field(tif2, tag_ids::PHOTOMETRIC).unwrap_or(1) != 6
        && let (Ok(n1), Ok(n2), Ok(sz1), Ok(sz2)) = (
            tif1.number_of_strips(),
            tif2.number_of_strips(),
            tif1.strip_size(),
            tif2.strip_size(),
        )
        && n1 > 0
        && n1 == n2
        && sz1 > 0
        && sz1 == sz2
        && sz1.is_multiple_of(rb1)
        && let Ok(rps_eff) = u32::try_from(sz1 / rb1)
        && rps_eff > 0
    {
        let strips_per_plane = if pc1 == PlanarConfig::Separate {
            n1 / u32::from(spp1.max(1))
        } else {
            n1
        };
        if strips_per_plane == h1.div_ceil(rps_eff) {
            if let Some(fast_res) = try_fast_uncompressed_cmp(
                tif1,
                tif2,
                &opts.file1,
                &opts.file2,
                h1,
                width,
                spp,
                bps1,
                sf,
                pc1,
                rb1,
                n1,
                rps_eff,
                strips_per_plane,
                opts.stop_on_err,
                tags_ok || opts.ignore_tags,
                out,
            ) {
                return fast_res;
            }
            let Some((mut sbuf1, mut sbuf2)) =
                alloc_cmp_pair(tif1, tif2, sz1, sz2, name1, name2, "strip buffer", err)
            else {
                return false;
            };
            let row_spp = if pc1 == PlanarConfig::Separate {
                1
            } else {
                spp
            };
            for strip in 0..n1 {
                let plane = strip / strips_per_plane;
                let strip_in_plane = strip % strips_per_plane;
                let base_row = strip_in_plane * rps_eff;
                let fixed_sample =
                    (pc1 == PlanarConfig::Separate).then(|| u16::try_from(plane).unwrap_or(0));
                let Ok(got1) = tif1.read_encoded_strip(strip, &mut sbuf1) else {
                    let _ = writeln!(out, "{name1}: EOF at scanline {base_row}");
                    return false;
                };
                let Ok(got2) = tif2.read_encoded_strip(strip, &mut sbuf2) else {
                    let _ = writeln!(out, "{name2}: EOF at scanline {base_row}");
                    return false;
                };
                let cmp_len = got1.min(got2);
                if sbuf1[..cmp_len] != sbuf2[..cmp_len] {
                    let rows_here = cmp_len / rb1;
                    for r in 0..rows_here {
                        let off = r * rb1;
                        let row = base_row + u32::try_from(r).unwrap_or(0);
                        if sbuf1[off..off + rb1] != sbuf2[off..off + rb1]
                            && !report_row_diffs(
                                &sbuf1[off..off + rb1],
                                &sbuf2[off..off + rb1],
                                row,
                                width,
                                row_spp,
                                bps1,
                                sf,
                                fixed_sample,
                                opts.stop_on_err,
                                &mut diffs,
                                out,
                            )
                        {
                            return false;
                        }
                    }
                }
                if got1 != got2 {
                    return false;
                }
            }
            return diffs == 0 && (tags_ok || opts.ignore_tags);
        }
    }

    if pc1 == PlanarConfig::Contig && pc2 == PlanarConfig::Contig {
        let Some((mut b1, mut b2)) =
            alloc_cmp_pair(tif1, tif2, rb1, rb2, name1, name2, "scanline", err)
        else {
            return false;
        };
        for row in 0..h1 {
            if tif1.read_scanline(&mut b1, row, 0).is_err() {
                let _ = writeln!(out, "{name1}: EOF at scanline {row}");
                return false;
            }
            if tif2.read_scanline(&mut b2, row, 0).is_err() {
                let _ = writeln!(out, "{name2}: EOF at scanline {row}");
                return false;
            }
            if b1[..] != b2[..]
                && !report_row_diffs(
                    &b1,
                    &b2,
                    row,
                    width,
                    spp,
                    bps1,
                    sf,
                    None,
                    opts.stop_on_err,
                    &mut diffs,
                    out,
                )
            {
                return false;
            }
        }
    } else if pc1 == PlanarConfig::Separate && pc2 == PlanarConfig::Separate {
        let Some((mut b1, mut b2)) =
            alloc_cmp_pair(tif1, tif2, rb1, rb2, name1, name2, "scanline", err)
        else {
            return false;
        };
        for s in 0..spp1 {
            for row in 0..h1 {
                if tif1.read_scanline(&mut b1, row, s).is_err() {
                    let _ = writeln!(out, "{name1}: EOF at scanline {row}");
                    return false;
                }
                if tif2.read_scanline(&mut b2, row, s).is_err() {
                    let _ = writeln!(out, "{name2}: EOF at scanline {row}");
                    return false;
                }
                if b1[..] != b2[..]
                    && !report_row_diffs(
                        &b1,
                        &b2,
                        row,
                        width,
                        1,
                        bps1,
                        sf,
                        Some(s),
                        opts.stop_on_err,
                        &mut diffs,
                        out,
                    )
                {
                    return false;
                }
            }
        }
    } else {
        // Mixed Contig vs Separate with byte-aligned samples.
        let sample_bytes = usize::from(bps1 / 8);
        let Some((plane_row_bytes, contig_row_bytes)) = width
            .checked_mul(sample_bytes)
            .and_then(|p| p.checked_mul(spp).map(|c| (p, c)))
        else {
            return false;
        };
        let (contig_tif, sep_tif, contig_is_1, c_name, s_name) = if pc1 == PlanarConfig::Contig {
            (tif1, tif2, true, name1, name2)
        } else {
            (tif2, tif1, false, name2, name1)
        };
        let Some((mut cbuf, mut assembled)) = alloc_cmp_pair(
            contig_tif,
            sep_tif,
            contig_row_bytes,
            contig_row_bytes,
            c_name,
            s_name,
            "scanline",
            err,
        ) else {
            return false;
        };
        let mut sbufs = Vec::with_capacity(spp);
        for _ in 0..spp {
            let Some(sb) = alloc_cmp_buf(sep_tif, plane_row_bytes, s_name, "scanline", err) else {
                return false;
            };
            sbufs.push(sb);
        }
        for row in 0..h1 {
            if contig_tif.read_scanline(&mut cbuf, row, 0).is_err() {
                return false;
            }
            for (s_idx, sbuf) in sbufs.iter_mut().enumerate() {
                if sep_tif
                    .read_scanline(sbuf, row, u16::try_from(s_idx).unwrap_or(0))
                    .is_err()
                {
                    return false;
                }
            }
            for x in 0..width {
                for (s_idx, sbuf) in sbufs.iter().enumerate().take(spp) {
                    let src = x * sample_bytes;
                    let dst = (x * spp + s_idx) * sample_bytes;
                    assembled[dst..dst + sample_bytes]
                        .copy_from_slice(&sbuf[src..src + sample_bytes]);
                }
            }
            let (left, right) = if contig_is_1 {
                (&cbuf[..], &assembled[..])
            } else {
                (&assembled[..], &cbuf[..])
            };
            if left != right
                && !report_row_diffs(
                    left,
                    right,
                    row,
                    width,
                    spp,
                    bps1,
                    sf,
                    None,
                    opts.stop_on_err,
                    &mut diffs,
                    out,
                )
            {
                return false;
            }
        }
    }

    diffs == 0 && (tags_ok || opts.ignore_tags)
}

/// Opens an uncompressed contiguous TIFF strip file directly if layout permits.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn open_contiguous_cmp(
    tif: &TiffFile<BoxedIo>,
    path: &Path,
    h1: u32,
    rb1: usize,
    n1: u32,
    rps_eff: u32,
    strips_per_plane: u32,
) -> Option<File> {
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    let rb_u64 = u64::try_from(rb1).ok()?;
    let off0 = tif.strile_offset(0).ok()?;
    let mut expect = off0;
    for s in 0..n1 {
        let base_row = (s % strips_per_plane) * rps_eff;
        let rows = (h1 - base_row).min(rps_eff);
        let exp = u64::from(rows) * rb_u64;
        let (Ok(off), Ok(bc)) = (tif.strile_offset(s), tif.strile_byte_count(s)) else {
            return None;
        };
        if off != expect || bc < exp {
            return None;
        }
        expect = expect.checked_add(exp)?;
    }
    if expect > file_len {
        return None;
    }
    f.seek(SeekFrom::Start(off0)).ok()?;
    Some(f)
}

/// Fast path for comparing two contiguous uncompressed TIFF files directly.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn try_fast_uncompressed_cmp(
    tif1: &TiffFile<BoxedIo>,
    tif2: &TiffFile<BoxedIo>,
    path1: &Path,
    path2: &Path,
    h1: u32,
    width: usize,
    spp: usize,
    bps1: u16,
    sf: SampleFormat,
    pc1: PlanarConfig,
    rb1: usize,
    n1: u32,
    rps_eff: u32,
    strips_per_plane: u32,
    stop_on_err: Option<usize>,
    tags_pass: bool,
    out: &mut dyn Write,
) -> Option<bool> {
    let comp1 = opt_u16_field(tif1, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    let comp2 = opt_u16_field(tif2, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    let fo1 = opt_u16_field(tif1, tag_ids::FILLORDER).unwrap_or(1);
    let fo2 = opt_u16_field(tif2, tag_ids::FILLORDER).unwrap_or(1);
    if comp1 != compression::NONE || comp2 != compression::NONE || fo1 != 1 || fo2 != 1 {
        return None;
    }
    let host_be = cfg!(target_endian = "big");
    if bps1 > 8 && (tif1.is_big_endian() != host_be || tif2.is_big_endian() != host_be) {
        return None;
    }
    let mut f1 = open_contiguous_cmp(tif1, path1, h1, rb1, n1, rps_eff, strips_per_plane)?;
    let mut f2 = open_contiguous_cmp(tif2, path2, h1, rb1, n1, rps_eff, strips_per_plane)?;

    let chunk_rows = (64 * 1024 / rb1).max(1);
    let buf_cap = chunk_rows * rb1;
    let mut b1 = alloc_budgeted_cli_vec(&tif1.tracker_arc(), buf_cap).ok()?;
    let mut b2 = alloc_budgeted_cli_vec(&tif2.tracker_arc(), buf_cap).ok()?;

    let planes = n1 / strips_per_plane;
    let row_spp = if pc1 == PlanarConfig::Separate {
        1
    } else {
        spp
    };
    let mut diffs = 0usize;
    let chunk_rows_u32 = u32::try_from(chunk_rows).unwrap_or(u32::MAX);

    for plane in 0..planes {
        let fixed_sample =
            (pc1 == PlanarConfig::Separate).then(|| u16::try_from(plane).unwrap_or(0));
        let mut row = 0u32;
        while row < h1 {
            let rows_here = (h1 - row).min(chunk_rows_u32);
            let bytes = usize::try_from(rows_here).unwrap_or(0) * rb1;
            f1.read_exact(&mut b1[..bytes]).ok()?;
            f2.read_exact(&mut b2[..bytes]).ok()?;
            if b1[..bytes] != b2[..bytes] {
                for r in 0..usize::try_from(rows_here).unwrap_or(0) {
                    let off = r * rb1;
                    let cur_row = row + u32::try_from(r).unwrap_or(0);
                    if b1[off..off + rb1] != b2[off..off + rb1]
                        && !report_row_diffs(
                            &b1[off..off + rb1],
                            &b2[off..off + rb1],
                            cur_row,
                            width,
                            row_spp,
                            bps1,
                            sf,
                            fixed_sample,
                            stop_on_err,
                            &mut diffs,
                            out,
                        )
                    {
                        return Some(false);
                    }
                }
            }
            row += rows_here;
        }
    }
    Some(diffs == 0 && tags_pass)
}

#[allow(clippy::too_many_arguments)]
fn report_row_diffs(
    b1: &[u8],
    b2: &[u8],
    row: u32,
    width: usize,
    row_spp: usize,
    bps: u16,
    sf: SampleFormat,
    fixed_sample: Option<u16>,
    stop_on_err: Option<usize>,
    diffs: &mut usize,
    out: &mut dyn Write,
) -> bool {
    let total_samples = width * row_spp;
    match bps {
        8 => {
            for idx in 0..total_samples.min(b1.len()).min(b2.len()) {
                if b1[idx] != b2[idx] {
                    let px = idx / row_spp;
                    let samp = fixed_sample.map_or(idx % row_spp, usize::from);
                    let _ = writeln!(
                        out,
                        "Scanline {row}, pixel {px}, sample {samp}: {:02x} {:02x}",
                        b1[idx], b2[idx]
                    );
                    *diffs += 1;
                    if stop_on_err.is_some_and(|lim| *diffs >= lim) {
                        return false;
                    }
                }
            }
        }
        16 => {
            for idx in 0..total_samples.min(b1.len() / 2).min(b2.len() / 2) {
                let off = idx * 2;
                let v1 = u16::from_ne_bytes([b1[off], b1[off + 1]]);
                let v2 = u16::from_ne_bytes([b2[off], b2[off + 1]]);
                if v1 != v2 {
                    let px = idx / row_spp;
                    let samp = fixed_sample.map_or(idx % row_spp, usize::from);
                    let _ = writeln!(
                        out,
                        "Scanline {row}, pixel {px}, sample {samp}: {v1:04x} {v2:04x}"
                    );
                    *diffs += 1;
                    if stop_on_err.is_some_and(|lim| *diffs >= lim) {
                        return false;
                    }
                }
            }
        }
        32 => {
            for idx in 0..total_samples.min(b1.len() / 4).min(b2.len() / 4) {
                let off = idx * 4;
                let bytes1 = [b1[off], b1[off + 1], b1[off + 2], b1[off + 3]];
                let bytes2 = [b2[off], b2[off + 1], b2[off + 2], b2[off + 3]];
                if bytes1 != bytes2 {
                    let px = idx / row_spp;
                    let samp = fixed_sample.map_or(idx % row_spp, usize::from);
                    if sf == SampleFormat::IeeeFp {
                        let v1 = f32::from_ne_bytes(bytes1);
                        let v2 = f32::from_ne_bytes(bytes2);
                        let _ =
                            writeln!(out, "Scanline {row}, pixel {px}, sample {samp}: {v1} {v2}");
                    } else {
                        let v1 = u32::from_ne_bytes(bytes1);
                        let v2 = u32::from_ne_bytes(bytes2);
                        let _ = writeln!(
                            out,
                            "Scanline {row}, pixel {px}, sample {samp}: {v1:08x} {v2:08x}"
                        );
                    }
                    *diffs += 1;
                    if stop_on_err.is_some_and(|lim| *diffs >= lim) {
                        return false;
                    }
                }
            }
        }
        _ => {
            for (byte_idx, (&v1, &v2)) in b1.iter().zip(b2.iter()).enumerate() {
                if v1 != v2 {
                    let px = (byte_idx * 8 / usize::from(bps.max(1))) / row_spp.max(1);
                    let samp = usize::from(fixed_sample.unwrap_or(0));
                    let _ = writeln!(
                        out,
                        "Scanline {row}, pixel {px}, sample {samp}: {v1:02x} {v2:02x}"
                    );
                    *diffs += 1;
                    if stop_on_err.is_some_and(|lim| *diffs >= lim) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn check_tags(
    tif1: &TiffFile<BoxedIo>,
    tif2: &TiffFile<BoxedIo>,
    name1: &str,
    name2: &str,
    ignore_tags: bool,
    out: &mut dyn Write,
) -> bool {
    const CHECKED_TAGS: &[(u32, &str)] = &[
        (tag_ids::SUBFILETYPE, "SubfileType"),
        (tag_ids::IMAGEWIDTH, "ImageWidth"),
        (tag_ids::IMAGELENGTH, "ImageLength"),
        (tag_ids::BITSPERSAMPLE, "BitsPerSample"),
        (tag_ids::COMPRESSION, "Compression"),
        (tag_ids::PHOTOMETRIC, "Photometric"),
        (tag_ids::THRESHHOLDING, "Threshholding"),
        (tag_ids::FILLORDER, "FillOrder"),
        (tag_ids::DOCUMENTNAME, "DocumentName"),
        (tag_ids::IMAGEDESCRIPTION, "ImageDescription"),
        (tag_ids::MAKE, "Make"),
        (tag_ids::MODEL, "Model"),
        (tag_ids::ORIENTATION, "Orientation"),
        (tag_ids::SAMPLESPERPIXEL, "SamplesPerPixel"),
        (tag_ids::MINSAMPLEVALUE, "MinSampleValue"),
        (tag_ids::MAXSAMPLEVALUE, "MaxSampleValue"),
        (tag_ids::XRESOLUTION, "XResolution"),
        (tag_ids::YRESOLUTION, "YResolution"),
        (tag_ids::PAGENAME, "PageName"),
        (tag_ids::XPOSITION, "XPosition"),
        (tag_ids::YPOSITION, "YPosition"),
        (tag_ids::GROUP3OPTIONS, "Group3Options"),
        (tag_ids::GROUP4OPTIONS, "Group4Options"),
        (tag_ids::RESOLUTIONUNIT, "ResolutionUnit"),
        (tag_ids::PAGENUMBER, "PageNumber"),
        (tag_ids::SOFTWARE, "Software"),
        (tag_ids::DATETIME, "DateTime"),
        (tag_ids::ARTIST, "Artist"),
        (tag_ids::HOSTCOMPUTER, "HostComputer"),
        (tag_ids::PREDICTOR, "Predictor"),
        (tag_ids::WHITEPOINT, "WhitePoint"),
        (tag_ids::PRIMARYCHROMATICITIES, "PrimaryChromaticities"),
        (tag_ids::HALFTONEHINTS, "HalftoneHints"),
        (tag_ids::INKSET, "InkSet"),
        (tag_ids::INKNAMES, "InkNames"),
        (tag_ids::DOTRANGE, "DotRange"),
        (tag_ids::TARGETPRINTER, "TargetPrinter"),
        (tag_ids::EXTRASAMPLES, "ExtraSamples"),
        (tag_ids::SAMPLEFORMAT, "SampleFormat"),
        (tag_ids::IMAGEDEPTH, "ImageDepth"),
    ];

    let mut all_ok = true;
    for &(tag, label) in CHECKED_TAGS {
        let v1 = tif1.get_field(tag);
        let v2 = tif2.get_field(tag);
        let same = match (v1.as_deref(), v2.as_deref()) {
            (None, None) => true,
            (Some(_), None) => {
                let _ = writeln!(out, "{label} tag appears only in {name1}");
                false
            }
            (None, Some(_)) => {
                let _ = writeln!(out, "{label} tag appears only in {name2}");
                false
            }
            (Some(a), Some(b)) => {
                if tag_values_equal(a, b) {
                    true
                } else {
                    let _ = writeln!(out, "{label}: {} {}", format_cmp_val(a), format_cmp_val(b));
                    false
                }
            }
        };
        if !same {
            all_ok = false;
            if !ignore_tags {
                return false;
            }
        }
    }
    all_ok
}

fn as_u64_vec(v: &TagValue) -> Option<Vec<u64>> {
    match v {
        TagValue::Bytes(x) => Some(x.iter().copied().map(u64::from).collect()),
        TagValue::Shorts(x) => Some(x.iter().copied().map(u64::from).collect()),
        TagValue::Longs(x) => Some(x.iter().copied().map(u64::from).collect()),
        TagValue::Long8s(x) => Some(x.clone()),
        _ => None,
    }
}

/// Compares two tag values with TIFF unsigned integer width normalization (`SHORT` == `LONG`).
#[must_use]
pub fn tag_values_equal(a: &TagValue, b: &TagValue) -> bool {
    if a == b {
        return true;
    }
    match (as_u64_vec(a), as_u64_vec(b)) {
        (Some(va), Some(vb)) => va == vb,
        _ => false,
    }
}

/// Formats a [`TagValue`] concisely for `tiffcmp` difference output.
#[must_use]
pub fn format_cmp_val(v: &TagValue) -> String {
    if let TagValue::Ascii(s) = v {
        return format!("\"{s}\"");
    }
    if let Some(u) = v.first_u64() {
        return u.to_string();
    }
    if let Some(vec) = v.to_f64_lossy_vec()
        && let Some(&f) = vec.first()
    {
        return format!("{f}");
    }
    String::from("<diff>")
}
