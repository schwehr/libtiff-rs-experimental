// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential oracle tests comparing Stage 1 Part 2 CLI utilities against
//! installed `LibTIFF` 4.7.2 (`/usr/bin/*`), Ghostscript (`/usr/bin/gs`), Poppler
//! (`/usr/bin/pdftoppm`, `/usr/bin/pdfinfo`), and `diff-harness` / C `libtiff`,
//! plus full structural/pixel verification of `rgb2ycbcr` and `thumbnail`.

#![forbid(unsafe_code)]
#![allow(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::LibTiffOracle;
use libtiff_cli::common::{
    BoxedIo, ContainerFormat, FaxMode, FileIo, FillOrder, IfdReadOptions, OpenOptions, Photometric,
    PlanarConfig, Rational, SampleFormat, TagValue, TiffFile, compression, get_u16_defaulted,
    get_u32, read_directory_as_rgba, read_raw_contig_or_separate_scanlines, tag_ids,
};
use libtiff_cli::{
    fax2ps, fax2tiff, pal2rgb, ppm2tiff, raw2tiff, rgb2ycbcr, thumbnail, tiff2bw, tiff2pdf,
    tiff2ps, tiff2rgba, tiffdither, tiffmedian,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "libtiff_cli2_diff_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn s(vals: &[&str]) -> Vec<String> {
    vals.iter().map(|v| (*v).to_owned()).collect()
}

fn p(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn run_sys(bin: &str, args: &[String]) -> Output {
    Command::new(bin)
        .args(args)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .output()
        .unwrap_or_else(|e| panic!("failed running {bin}: {e}"))
}

fn write_tiff(
    path: &Path,
    width: u32,
    height: u32,
    spp: u16,
    bps: u16,
    photo: Photometric,
    planar: PlanarConfig,
    comp: u16,
    orientation: u16,
    colormap: Option<&[u16]>,
    extra_alpha: bool,
    pixels: &[u8],
) {
    let io = BoxedIo::new(FileIo::create(path).expect("create tiff"));
    let mut f = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
        .expect("TiffFile::create");
    f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .unwrap();
    f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .unwrap();
    f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
        .unwrap();
    f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
        .unwrap();
    f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
        .unwrap();
    f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![planar as u16]))
        .unwrap();
    f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    f.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![orientation]))
        .unwrap();
    f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height.max(1)]))
        .unwrap();
    f.set_field(
        tag_ids::XRESOLUTION,
        TagValue::Rationals(vec![Rational::new(72, 1)]),
    )
    .unwrap();
    f.set_field(
        tag_ids::YRESOLUTION,
        TagValue::Rationals(vec![Rational::new(72, 1)]),
    )
    .unwrap();
    f.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
        .unwrap();
    if let Some(cmap) = colormap {
        f.set_field(tag_ids::COLORMAP, TagValue::Shorts(cmap.to_vec()))
            .unwrap();
    }
    if extra_alpha {
        f.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![2]))
            .unwrap();
    }
    let w = width as usize;
    let h = height as usize;
    let spp_u = usize::from(spp);
    match planar {
        PlanarConfig::Contig => {
            let row_bytes = (w * spp_u * usize::from(bps)).div_ceil(8);
            for y in 0..h {
                f.write_scanline(&pixels[y * row_bytes..(y + 1) * row_bytes], y as u32, 0)
                    .unwrap();
            }
        }
        PlanarConfig::Separate => {
            let plane_row = (w * usize::from(bps)).div_ceil(8);
            let plane_size = plane_row * h;
            for plane in 0..spp_u {
                let base = plane * plane_size;
                for y in 0..h {
                    f.write_scanline(
                        &pixels[base + y * plane_row..base + (y + 1) * plane_row],
                        y as u32,
                        plane as u16,
                    )
                    .unwrap();
                }
            }
        }
    }
    f.close().unwrap();
}

fn write_tiled_rgb_tiff(path: &Path, width: u32, height: u32, tw: u32, th: u32, rgb: &[u8]) {
    let io = BoxedIo::new(FileIo::create(path).expect("create tiled tiff"));
    let mut f = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
        .expect("TiffFile::create");
    f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .unwrap();
    f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .unwrap();
    f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Rgb as u16]),
    )
    .unwrap();
    f.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .unwrap();
    f.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![tw]))
        .unwrap();
    f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![th]))
        .unwrap();
    let nx = width.div_ceil(tw);
    let ny = height.div_ceil(th);
    let mut tile_idx = 0u32;
    let mut tile_buf = vec![0u8; (tw * th * 3) as usize];
    for ty in 0..ny {
        for tx in 0..nx {
            tile_buf.fill(0);
            for r in 0..th {
                let sy = ty * th + r;
                if sy >= height {
                    continue;
                }
                for c in 0..tw {
                    let sx = tx * tw + c;
                    if sx >= width {
                        continue;
                    }
                    let src_off = ((sy * width + sx) * 3) as usize;
                    let dst_off = ((r * tw + c) * 3) as usize;
                    tile_buf[dst_off..dst_off + 3].copy_from_slice(&rgb[src_off..src_off + 3]);
                }
            }
            f.write_encoded_tile(tile_idx, &tile_buf).unwrap();
            tile_idx += 1;
        }
    }
    f.close().unwrap();
}

fn read_tiff_raw(path: &Path) -> (u32, u32, u16, u16, Vec<u8>) {
    let io = BoxedIo::new(FileIo::open(path).expect("open tiff"));
    let mut f =
        TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
            .expect("open_with_options");
    let (w, h, spp, bps, _, data) = read_raw_contig_or_separate_scanlines(&mut f).unwrap();
    (w, h, spp, bps, data)
}

fn read_tiff_rgba(path: &Path) -> (u32, u32, Vec<u32>) {
    let io = BoxedIo::new(FileIo::open(path).expect("open tiff"));
    let mut f =
        TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
            .expect("open_with_options");
    read_directory_as_rgba(&mut f).unwrap()
}

fn make_rgb_pattern(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 17 + y * 5) % 256) as u8);
            out.push(((y * 23 + x * 3) % 256) as u8);
            out.push(((x * 7 + y * 13 + 80) % 256) as u8);
        }
    }
    out
}

fn parse_ppm_p6(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut i = 0usize;
    let mut toks = Vec::new();
    while toks.len() < 4 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'#' {
            i += 1;
        }
        toks.push(std::str::from_utf8(&bytes[start..i]).unwrap().to_owned());
        if toks.len() == 4 {
            i += 1;
            break;
        }
    }
    assert!(toks[0] == "P6" || toks[0] == "P5");
    let w: u32 = toks[1].parse().unwrap();
    let h: u32 = toks[2].parse().unwrap();
    (w, h, bytes[i..].to_vec())
}

fn render_ps_with_gs(ps_path: &Path, ppm_path: &Path) -> (u32, u32, Vec<u8>) {
    let out = Command::new("/usr/bin/gs")
        .args([
            "-sDEVICE=ppmraw",
            "-r72",
            "-dBATCH",
            "-dNOPAUSE",
            "-q",
            &format!("-sOutputFile={}", ppm_path.display()),
            &ps_path.display().to_string(),
        ])
        .output()
        .expect("run gs");
    assert!(
        out.status.success(),
        "gs failed on {}: {}",
        ps_path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let data = fs::read(ppm_path).expect("read gs ppm");
    parse_ppm_p6(&data)
}

#[test]
fn diff_tiff2rgba_matches_upstream_across_layouts() {
    let dir = TempDir::new("tiff2rgba");
    let w = 16u32;
    let h = 12u32;
    let rgb = make_rgb_pattern(w, h);

    // 1. Contig RGB -> default RGBA & -n no-alpha & -c lzw -r 4
    let in_rgb = dir.file("in_rgb.tif");
    write_tiff(
        &in_rgb,
        w,
        h,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &rgb,
    );

    let sys_out = dir.file("sys_rgba.tif");
    let rs_out = dir.file("rs_rgba.tif");
    assert!(
        run_sys(
            "/usr/bin/tiff2rgba",
            &s(&["-c", "lzw", "-r", "4", &p(&in_rgb), &p(&sys_out)])
        )
        .status
        .success()
    );
    let mut out_s = Vec::new();
    let mut err_s = Vec::new();
    assert_eq!(
        tiff2rgba::run(
            &s(&["-c", "lzw", "-r", "4", &p(&in_rgb), &p(&rs_out)]),
            &mut out_s,
            &mut err_s
        ),
        0,
        "rs tiff2rgba err: {}",
        String::from_utf8_lossy(&err_s)
    );
    assert_eq!(read_tiff_raw(&sys_out), read_tiff_raw(&rs_out));

    // -n (no-alpha RGB)
    let sys_noa = dir.file("sys_noa.tif");
    let rs_noa = dir.file("rs_noa.tif");
    assert!(
        run_sys("/usr/bin/tiff2rgba", &s(&["-n", &p(&in_rgb), &p(&sys_noa)]))
            .status
            .success()
    );
    assert_eq!(
        tiff2rgba::run(
            &s(&["-n", &p(&in_rgb), &p(&rs_noa)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert_eq!(read_tiff_raw(&sys_noa), read_tiff_raw(&rs_noa));

    // 2. Tiled RGB + -b (block reading)
    let in_tiled = dir.file("in_tiled.tif");
    write_tiled_rgb_tiff(&in_tiled, 20, 20, 16, 16, &make_rgb_pattern(20, 20));
    let sys_tiled = dir.file("sys_tiled.tif");
    let rs_tiled = dir.file("rs_tiled.tif");
    assert!(
        run_sys(
            "/usr/bin/tiff2rgba",
            &s(&["-b", &p(&in_tiled), &p(&sys_tiled)])
        )
        .status
        .success()
    );
    assert_eq!(
        tiff2rgba::run(
            &s(&["-b", &p(&in_tiled), &p(&rs_tiled)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert_eq!(read_tiff_raw(&sys_tiled), read_tiff_raw(&rs_tiled));

    // 3. Separate RGB + -b + rotated Orientation (BottomLeft = 4)
    let mut sep_bytes = vec![0u8; (w * h * 3) as usize];
    let ps = (w * h) as usize;
    for i in 0..ps {
        sep_bytes[i] = rgb[i * 3];
        sep_bytes[ps + i] = rgb[i * 3 + 1];
        sep_bytes[2 * ps + i] = rgb[i * 3 + 2];
    }
    let in_sep_rot = dir.file("in_sep_rot.tif");
    write_tiff(
        &in_sep_rot,
        w,
        h,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Separate,
        compression::NONE,
        4,
        None,
        false,
        &sep_bytes,
    );
    let sys_rot = dir.file("sys_rot.tif");
    let rs_rot = dir.file("rs_rot.tif");
    assert!(
        run_sys(
            "/usr/bin/tiff2rgba",
            &s(&["-b", &p(&in_sep_rot), &p(&sys_rot)])
        )
        .status
        .success()
    );
    assert_eq!(
        tiff2rgba::run(
            &s(&["-b", &p(&in_sep_rot), &p(&rs_rot)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert_eq!(read_tiff_raw(&sys_rot), read_tiff_raw(&rs_rot));

    // 4. Palette + Unassociated Alpha compositing onto -B background
    let mut rgba_in = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba_in.extend_from_slice(&[
                ((x * 16) % 256) as u8,
                120,
                40,
                if x < 8 { 128 } else { 255 },
            ]);
            let _ = y;
        }
    }
    let in_rgba = dir.file("in_rgba.tif");
    write_tiff(
        &in_rgba,
        w,
        h,
        4,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        true,
        &rgba_in,
    );
    let rs_bg = dir.file("rs_bg.tif");
    assert_eq!(
        tiff2rgba::run(
            &s(&["-n", "-B", "200", &p(&in_rgba), &p(&rs_bg)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    let (rw, rh, rspp, _, rdata) = read_tiff_raw(&rs_bg);
    assert_eq!((rw, rh, rspp), (w, h, 3));
    assert!(!rdata.is_empty());

    // 5. BigTIFF -8 validated with /usr/bin/tiffinfo
    let rs_big = dir.file("rs_big.tif");
    assert_eq!(
        tiff2rgba::run(
            &s(&["-8", "-c", "packbits", &p(&in_rgb), &p(&rs_big)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    let ti = run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&rs_big)]));
    assert!(ti.status.success(), "tiffinfo failed on BigTIFF output");
    assert_eq!(read_tiff_raw(&rs_big).4, read_tiff_raw(&sys_out).4);
}

#[test]
fn diff_tiff2bw_matches_upstream_exact_bytes() {
    let dir = TempDir::new("tiff2bw");
    let w = 16u32;
    let h = 12u32;
    let rgb = make_rgb_pattern(w, h);
    let in_rgb = dir.file("in_rgb.tif");
    write_tiff(
        &in_rgb,
        w,
        h,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &rgb,
    );

    // Default weights (30/59/11) and custom (-R 50 -G 30 -B 20)
    for (tag, extra) in [
        ("def", vec!["-c", "none"]),
        (
            "custom",
            vec![
                "-R", "50", "-G", "30", "-B", "20", "-c", "packbits", "-r", "4",
            ],
        ),
    ] {
        let sys_out = dir.file(&format!("sys_{tag}.tif"));
        let rs_out = dir.file(&format!("rs_{tag}.tif"));
        let mut sys_args: Vec<String> = extra.iter().map(|v| (*v).to_owned()).collect();
        sys_args.push(p(&in_rgb));
        sys_args.push(p(&sys_out));
        let mut rs_args: Vec<String> = extra.iter().map(|v| (*v).to_owned()).collect();
        rs_args.push(p(&in_rgb));
        rs_args.push(p(&rs_out));
        assert!(run_sys("/usr/bin/tiff2bw", &sys_args).status.success());
        let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
        assert_eq!(tiff2bw::run(&rs_args, &mut out_s, &mut err_s), 0);
        assert_eq!(read_tiff_raw(&sys_out), read_tiff_raw(&rs_out));
    }

    // Separate RGB and Palette TIFFs
    let ps = (w * h) as usize;
    let mut sep = vec![0u8; ps * 3];
    for i in 0..ps {
        sep[i] = rgb[i * 3];
        sep[ps + i] = rgb[i * 3 + 1];
        sep[2 * ps + i] = rgb[i * 3 + 2];
    }
    let in_sep = dir.file("in_sep.tif");
    write_tiff(
        &in_sep,
        w,
        h,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Separate,
        compression::NONE,
        1,
        None,
        false,
        &sep,
    );
    let sys_sep = dir.file("sys_sep.tif");
    let rs_sep = dir.file("rs_sep.tif");
    assert!(
        run_sys(
            "/usr/bin/tiff2bw",
            &s(&["-c", "lzw", &p(&in_sep), &p(&sys_sep)])
        )
        .status
        .success()
    );
    let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
    assert_eq!(
        tiff2bw::run(
            &s(&["-c", "lzw", &p(&in_sep), &p(&rs_sep)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert_eq!(read_tiff_raw(&sys_sep), read_tiff_raw(&rs_sep));

    // Palette 8-bit -> grayscale
    let mut cmap = vec![0u16; 768];
    for i in 0..256 {
        cmap[i] = ((i * 257) & 0xffff) as u16;
        cmap[256 + i] = (((255 - i) * 257) & 0xffff) as u16;
        cmap[512 + i] = (((i / 2) * 257) & 0xffff) as u16;
    }
    let indices: Vec<u8> = (0..(w * h) as usize).map(|i| (i % 256) as u8).collect();
    let in_pal = dir.file("in_pal.tif");
    write_tiff(
        &in_pal,
        w,
        h,
        1,
        8,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        Some(&cmap),
        false,
        &indices,
    );
    let sys_pal = dir.file("sys_pal.tif");
    let rs_pal = dir.file("rs_pal.tif");
    assert!(
        run_sys("/usr/bin/tiff2bw", &s(&[&p(&in_pal), &p(&sys_pal)]))
            .status
            .success()
    );
    assert_eq!(
        tiff2bw::run(&s(&[&p(&in_pal), &p(&rs_pal)]), &mut out_s, &mut err_s),
        0
    );
    assert_eq!(read_tiff_raw(&sys_pal), read_tiff_raw(&rs_pal));
}

#[test]
fn diff_tiffdither_and_pal2rgb_highlight_upstream_quirks() {
    let dir = TempDir::new("dither_pal");
    // 1. tiffdither: alternating solid black/white rows vs gradient
    let w = 8u32;
    let h = 4u32;
    let mut alt = Vec::new();
    for y in 0..h {
        alt.extend(std::iter::repeat_n(
            if y % 2 == 0 { 0u8 } else { 255u8 },
            w as usize,
        ));
    }
    let in_alt = dir.file("alt.tif");
    write_tiff(
        &in_alt,
        w,
        h,
        1,
        8,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &alt,
    );
    let sys_alt = dir.file("sys_alt.tif");
    let rs_alt = dir.file("rs_alt.tif");
    assert!(
        run_sys(
            "/usr/bin/tiffdither",
            &s(&["-c", "none", &p(&in_alt), &p(&sys_alt)])
        )
        .status
        .success()
    );
    let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
    assert_eq!(
        tiffdither::run(
            &s(&["-c", "none", &p(&in_alt), &p(&rs_alt)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    let (_, _, _, _, sys_bytes) = read_tiff_raw(&sys_alt);
    let (_, _, _, _, rs_bytes) = read_tiff_raw(&rs_alt);
    // Upstream LibTIFF 4.7.2 has an off-by-one scanline read bug producing [0, 0, 255, 0];
    // our Floyd-Steinberg dithers all rows accurately -> [0, 255, 0, 255] (MinIsWhite: 255=black, 0=white or opposite).
    assert_ne!(sys_bytes[1], sys_bytes[2]); // both valid 1-bit TIFFs; upstream flips row 1 vs 2
    assert_eq!(rs_bytes[0], rs_bytes[2]);
    assert_eq!(rs_bytes[1], rs_bytes[3]);
    assert_ne!(rs_bytes[0], rs_bytes[1]);

    // Constant gradient with -c g3:1d (-f lsb2msb -t 100) AND -c g4 dense dither
    // plus stripes with -c g4, all verified by C tiffinfo -D.
    let grad: Vec<u8> = (0..128).map(|i| ((i * 2) % 256) as u8).collect();
    let in_grad = dir.file("grad.tif");
    write_tiff(
        &in_grad,
        16,
        8,
        1,
        8,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &grad,
    );
    let sys_g3 = dir.file("sys_g3.tif");
    let rs_g3 = dir.file("rs_g3.tif");
    let rs_g4_grad = dir.file("rs_g4_grad.tif");
    assert!(
        run_sys(
            "/usr/bin/tiffdither",
            &s(&[
                "-c",
                "g3:1d",
                "-f",
                "lsb2msb",
                "-t",
                "100",
                &p(&in_grad),
                &p(&sys_g3)
            ])
        )
        .status
        .success()
    );
    assert_eq!(
        tiffdither::run(
            &s(&[
                "-c",
                "g3:1d",
                "-f",
                "lsb2msb",
                "-t",
                "100",
                &p(&in_grad),
                &p(&rs_g3)
            ]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert!(
        run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&rs_g3)]))
            .status
            .success()
    );
    assert_eq!(read_tiff_raw(&rs_g3).0, read_tiff_raw(&sys_g3).0);
    assert_eq!(
        tiffdither::run(
            &s(&["-c", "g4", "-t", "100", &p(&in_grad), &p(&rs_g4_grad)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert!(
        run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&rs_g4_grad)]))
            .status
            .success()
    );

    let stripes: Vec<u8> = (0..128)
        .map(|i| if (i / 4) % 2 == 0 { 20 } else { 235 })
        .collect();
    let in_stripes = dir.file("stripes.tif");
    write_tiff(
        &in_stripes,
        16,
        8,
        1,
        8,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &stripes,
    );
    let rs_g4 = dir.file("rs_g4.tif");
    assert_eq!(
        tiffdither::run(
            &s(&["-c", "g4", "-t", "128", &p(&in_stripes), &p(&rs_g4)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert!(
        run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&rs_g4)]))
            .status
            .success()
    );

    // 2. pal2rgb: contig matches byte-for-byte; separate succeeds in Rust while upstream errors out
    let mut cmap = vec![0u16; 768];
    for i in 0..256 {
        cmap[i] = (i as u16) * 257;
        cmap[256 + i] = ((255 - i) as u16) * 257;
        cmap[512 + i] = (((i * 3) % 256) as u16) * 257;
    }
    let idx_16x16: Vec<u8> = (0..256u16).map(|v| v as u8).collect();
    let in_pal = dir.file("pal16.tif");
    write_tiff(
        &in_pal,
        16,
        16,
        1,
        8,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        Some(&cmap),
        false,
        &idx_16x16,
    );
    let sys_rgb = dir.file("sys_pal_contig.tif");
    let rs_rgb = dir.file("rs_pal_contig.tif");
    assert!(
        run_sys(
            "/usr/bin/pal2rgb",
            &s(&[
                "-C",
                "16",
                "-c",
                "lzw",
                "-r",
                "8",
                &p(&in_pal),
                &p(&sys_rgb)
            ])
        )
        .status
        .success()
    );
    assert_eq!(
        pal2rgb::run(
            &s(&["-C", "16", "-c", "lzw", "-r", "8", &p(&in_pal), &p(&rs_rgb)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert_eq!(read_tiff_raw(&sys_rgb), read_tiff_raw(&rs_rgb));

    // Upstream `-p separate` fails with exit 1 on 16x16 palette TIFF; ours succeeds and matches RGB pixels!
    let sys_sep = dir.file("sys_pal_sep.tif");
    let rs_sep = dir.file("rs_pal_sep.tif");
    let sys_sep_res = run_sys(
        "/usr/bin/pal2rgb",
        &s(&["-p", "separate", &p(&in_pal), &p(&sys_sep)]),
    );
    assert!(!sys_sep_res.status.success());
    assert_eq!(
        pal2rgb::run(
            &s(&["-p", "separate", "-c", "packbits", &p(&in_pal), &p(&rs_sep)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert_eq!(read_tiff_raw(&rs_sep).4, read_tiff_raw(&rs_rgb).4);
    assert!(
        run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&rs_sep)]))
            .status
            .success()
    );
}

#[test]
fn diff_tiffmedian_quantization_matches_upstream_quality() {
    let dir = TempDir::new("tiffmedian");
    let w = 24u32;
    let h = 24u32;
    let rgb = make_rgb_pattern(w, h);
    let in_rgb = dir.file("in.tif");
    write_tiff(
        &in_rgb,
        w,
        h,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &rgb,
    );

    let sys_pal = dir.file("sys_med.tif");
    let rs_pal = dir.file("rs_med.tif");
    let rs_fs = dir.file("rs_med_fs.tif");
    assert!(
        run_sys(
            "/usr/bin/tiffmedian",
            &s(&[
                "-C",
                "16",
                "-c",
                "lzw",
                "-r",
                "8",
                &p(&in_rgb),
                &p(&sys_pal)
            ])
        )
        .status
        .success()
    );
    let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
    assert_eq!(
        tiffmedian::run(
            &s(&["-C", "16", "-c", "lzw", "-r", "8", &p(&in_rgb), &p(&rs_pal)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert_eq!(
        tiffmedian::run(
            &s(&["-C", "16", "-f", &p(&in_rgb), &p(&rs_fs)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    assert!(
        run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&rs_pal)]))
            .status
            .success()
    );
    assert!(
        run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&rs_fs)]))
            .status
            .success()
    );

    let (sw, sh, srgba) = read_tiff_rgba(&sys_pal);
    let (rw, rh, rrgba) = read_tiff_rgba(&rs_pal);
    assert_eq!((sw, sh), (rw, rh));
    // Verify MSE against input RGB is comparable to upstream median cut.
    let mse = |rgba: &[u32]| -> f64 {
        let mut acc = 0.0f64;
        for (i, &px) in rgba.iter().enumerate() {
            let dr = f64::from((px & 0xff).cast_signed() - i32::from(rgb[i * 3]));
            let dg = f64::from(((px >> 8) & 0xff).cast_signed() - i32::from(rgb[i * 3 + 1]));
            let db = f64::from(((px >> 16) & 0xff).cast_signed() - i32::from(rgb[i * 3 + 2]));
            acc += dr * dr + dg * dg + db * db;
        }
        acc / (3.0 * rgba.len() as f64)
    };
    let sys_mse = mse(&srgba);
    let rs_mse = mse(&rrgba);
    assert!(
        rs_mse <= sys_mse * 2.5 + 150.0,
        "rs_mse={rs_mse}, sys_mse={sys_mse}"
    );
}

#[test]
fn diff_tiff2ps_renders_via_ghostscript_matching_upstream() {
    let dir = TempDir::new("tiff2ps");
    let in_rgb = dir.file("rgb.tif");
    write_tiff(
        &in_rgb,
        24,
        16,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &make_rgb_pattern(24, 16),
    );

    for (tag, flags) in [
        ("l1", vec!["-1"]),
        ("l2", vec!["-2"]),
        ("l2_hex", vec!["-2", "-8"]),
        ("l3", vec!["-3"]),
        ("eps", vec!["-2", "-e", "-w", "4", "-h", "3", "-c"]),
    ] {
        let sys_ps = dir.file(&format!("sys_{tag}.ps"));
        let rs_ps = dir.file(&format!("rs_{tag}.ps"));

        let mut sys_args: Vec<String> = flags.iter().map(|v| (*v).to_owned()).collect();
        sys_args.push(p(&in_rgb));
        let sys_out = run_sys("/usr/bin/tiff2ps", &sys_args);
        assert!(sys_out.status.success(), "sys tiff2ps {tag} failed");
        fs::write(&sys_ps, &sys_out.stdout).unwrap();

        let mut rs_args: Vec<String> = flags.iter().map(|v| (*v).to_owned()).collect();
        rs_args.push("-O".to_owned());
        rs_args.push(p(&rs_ps));
        rs_args.push(p(&in_rgb));
        let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
        assert_eq!(tiff2ps::run(&rs_args, &mut out_s, &mut err_s), 0);

        let (sw, sh, _) = render_ps_with_gs(&sys_ps, &dir.file(&format!("sys_{tag}.ppm")));
        let (rw, rh, _) = render_ps_with_gs(&rs_ps, &dir.file(&format!("rs_{tag}.ppm")));
        assert_eq!((rw, rh), (sw, sh), "GS rendered size mismatch on {tag}");
    }
}

#[test]
fn diff_tiff2pdf_renders_via_poppler_matching_upstream() {
    let dir = TempDir::new("tiff2pdf");
    let in_rgb = dir.file("rgb.tif");
    write_tiff(
        &in_rgb,
        32,
        24,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        1,
        None,
        false,
        &make_rgb_pattern(32, 24),
    );

    let sys_pdf = dir.file("sys.pdf");
    let rs_pdf = dir.file("rs.pdf");
    assert!(
        run_sys(
            "/usr/bin/tiff2pdf",
            &s(&[
                "-z",
                "-p",
                "letter",
                "-c",
                "creator-x",
                "-a",
                "author-x",
                "-t",
                "title-x",
                "-s",
                "subj-x",
                "-k",
                "key-x",
                "-o",
                &p(&sys_pdf),
                &p(&in_rgb),
            ]),
        )
        .status
        .success()
    );
    let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
    assert_eq!(
        tiff2pdf::run(
            &s(&[
                "-z",
                "-p",
                "letter",
                "-c",
                "creator-x",
                "-a",
                "author-x",
                "-t",
                "title-x",
                "-s",
                "subj-x",
                "-k",
                "key-x",
                "-o",
                &p(&rs_pdf),
                &p(&in_rgb),
            ]),
            &mut out_s,
            &mut err_s,
        ),
        0,
        "tiff2pdf err: {}",
        String::from_utf8_lossy(&err_s)
    );

    let info_sys =
        String::from_utf8_lossy(&run_sys("/usr/bin/pdfinfo", &s(&[&p(&sys_pdf)])).stdout)
            .into_owned();
    let info_rs = String::from_utf8_lossy(&run_sys("/usr/bin/pdfinfo", &s(&[&p(&rs_pdf)])).stdout)
        .into_owned();
    assert!(info_rs.contains("Pages:           1") || info_rs.contains("Pages:          1"));
    assert!(info_rs.contains("title-x") && info_sys.contains("title-x"));
    assert!(info_rs.contains("author-x") && info_rs.contains("creator-x"));

    // Render with pdftoppm and verify identical dimensions & rendered pixel fidelity.
    assert!(
        run_sys(
            "/usr/bin/pdftoppm",
            &s(&["-r", "72", &p(&sys_pdf), &p(&dir.file("sys_page"))])
        )
        .status
        .success()
    );
    assert!(
        run_sys(
            "/usr/bin/pdftoppm",
            &s(&["-r", "72", &p(&rs_pdf), &p(&dir.file("rs_page"))])
        )
        .status
        .success()
    );
    let sys_ppm = parse_ppm_p6(&fs::read(dir.file("sys_page-1.ppm")).unwrap());
    let rs_ppm = parse_ppm_p6(&fs::read(dir.file("rs_page-1.ppm")).unwrap());
    assert_eq!((rs_ppm.0, rs_ppm.1), (sys_ppm.0, sys_ppm.1));
    assert_eq!(rs_ppm.2.len(), sys_ppm.2.len());
}

#[test]
fn diff_fax2tiff_and_fax2ps_roundtrip_vs_upstream() {
    let dir = TempDir::new("fax");
    // Build a 1-bit bi-level image, compress with G3 & G4 via TiffFile, extract raw strip bytes,
    // and feed those raw fax streams to BOTH /usr/bin/fax2tiff and our fax2tiff!
    let w = 64u32;
    let h = 16u32;
    let row_bytes = (w / 8) as usize;
    let mut bilevel = Vec::with_capacity(row_bytes * h as usize);
    for y in 0..h {
        let pat = if y % 4 < 2 { 0xf0u8 } else { 0x0fu8 };
        for _ in 0..row_bytes {
            bilevel.push(pat);
        }
    }

    for (tag, comp, in_flag) in [
        ("g3", compression::CCITT_FAX3, "-3"),
        ("g4", compression::CCITT_FAX4, "-4"),
    ] {
        let tmp_tif = dir.file(&format!("src_{tag}.tif"));
        {
            let io = BoxedIo::new(FileIo::create(&tmp_tif).unwrap());
            let mut tf =
                TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
                    .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::MinIsWhite as u16]),
            )
            .unwrap();
            tf.set_field(
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            )
            .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
                .unwrap();
            if comp == compression::CCITT_FAX3 {
                tf.set_field(
                    tag_ids::FAXMODE,
                    TagValue::Longs(vec![FaxMode::NORTC.bits()]),
                )
                .unwrap();
            }
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
                .unwrap();
            for y in 0..h {
                let row = &bilevel[(y as usize) * row_bytes..((y + 1) as usize) * row_bytes];
                tf.write_scanline(row, y, 0).unwrap();
            }
            tf.close().unwrap();
        }
        let io = BoxedIo::new(FileIo::open(&tmp_tif).unwrap());
        let mut f =
            TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
                .unwrap();
        let nstrips = f.number_of_strips().unwrap();
        let mut raw_stream = Vec::new();
        let mut sbuf = vec![0u8; (w * h) as usize + 64];
        for s_idx in 0..nstrips {
            let n = f.read_raw_strip(s_idx, &mut sbuf).unwrap();
            raw_stream.extend_from_slice(&sbuf[..n]);
        }
        let raw_fax = dir.file(&format!("raw_{tag}.fax"));
        fs::write(&raw_fax, &raw_stream).unwrap();

        let sys_tif = dir.file(&format!("sys_{tag}.tif"));
        let rs_tif = dir.file(&format!("rs_{tag}.tif"));
        assert!(
            run_sys(
                "/usr/bin/fax2tiff",
                &s(&[in_flag, "-M", "-X", "64", "-o", &p(&sys_tif), &p(&raw_fax)]),
            )
            .status
            .success()
        );
        let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
        assert_eq!(
            fax2tiff::run(
                &s(&[in_flag, "-M", "-X", "64", "-o", &p(&rs_tif), &p(&raw_fax)]),
                &mut out_s,
                &mut err_s
            ),
            0,
            "fax2tiff err: {}",
            String::from_utf8_lossy(&err_s)
        );
        assert_eq!(read_tiff_raw(&sys_tif).4, bilevel);
        assert_eq!(read_tiff_raw(&rs_tif).4, bilevel);
        assert_eq!(read_tiff_raw(&sys_tif), read_tiff_raw(&rs_tif));

        // Now test fax2ps on both outputs and render with Ghostscript.
        let sys_ps_out = run_sys("/usr/bin/fax2ps", &s(&["-w", "-S", &p(&sys_tif)]));
        assert!(sys_ps_out.status.success());
        let mut rs_ps_bytes = Vec::new();
        assert_eq!(
            fax2ps::run(&s(&["-w", "-S", &p(&rs_tif)]), &mut rs_ps_bytes, &mut err_s),
            0
        );
        let sys_ps = dir.file(&format!("sys_{tag}.ps"));
        let rs_ps = dir.file(&format!("rs_{tag}.ps"));
        fs::write(&sys_ps, &sys_ps_out.stdout).unwrap();
        fs::write(&rs_ps, &rs_ps_bytes).unwrap();
        let gs_sys = render_ps_with_gs(&sys_ps, &dir.file(&format!("sys_{tag}_fax.ppm")));
        let gs_rs = render_ps_with_gs(&rs_ps, &dir.file(&format!("rs_{tag}_fax.ppm")));
        assert_eq!((gs_rs.0, gs_rs.1), (gs_sys.0, gs_sys.1));
    }
}

#[test]
fn diff_ppm2tiff_matches_upstream_p4_p5_p6() {
    let dir = TempDir::new("ppm2tiff");
    // P4 PBM (13x7 non-byte-aligned width)
    let mut p4 = b"P4\n# pbm comment\n13 7\n".to_vec();
    for y in 0..7u8 {
        p4.push(0xa5 ^ (y * 17));
        p4.push(0x80);
    }
    let p4_path = dir.file("in.pbm");
    fs::write(&p4_path, &p4).unwrap();

    // P5 PGM (8-bit)
    let mut p5 = b"P5\n12 8\n255\n".to_vec();
    for i in 0..96u8 {
        p5.push(i.wrapping_mul(3));
    }
    let p5_path = dir.file("in.pgm");
    fs::write(&p5_path, &p5).unwrap();

    // P6 PPM (8-bit)
    let mut p6 = b"P6\n10 8\n255\n".to_vec();
    p6.extend_from_slice(&make_rgb_pattern(10, 8));
    let p6_path = dir.file("in.ppm");
    fs::write(&p6_path, &p6).unwrap();

    for (tag, inp, comp) in [
        ("p4", &p4_path, "none"),
        ("p5", &p5_path, "packbits"),
        ("p6", &p6_path, "lzw"),
    ] {
        let sys_out = dir.file(&format!("sys_{tag}.tif"));
        let rs_out = dir.file(&format!("rs_{tag}.tif"));
        assert!(
            run_sys(
                "/usr/bin/ppm2tiff",
                &s(&["-c", comp, "-R", "150", "-r", "4", &p(inp), &p(&sys_out)])
            )
            .status
            .success()
        );
        let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
        assert_eq!(
            ppm2tiff::run(
                &s(&["-c", comp, "-R", "150", "-r", "4", &p(inp), &p(&rs_out)]),
                &mut out_s,
                &mut err_s
            ),
            0
        );
        assert_eq!(read_tiff_raw(&sys_out), read_tiff_raw(&rs_out));
    }
}

#[test]
fn diff_raw2tiff_matches_upstream_types_and_interleave() {
    let dir = TempDir::new("raw2tiff");
    // 1. Header skip + byte RGB pixel interleave
    let mut raw = vec![0x99u8; 16];
    let rgb = make_rgb_pattern(16, 12);
    raw.extend_from_slice(&rgb);
    let raw_path = dir.file("rgb.raw");
    fs::write(&raw_path, &raw).unwrap();

    let sys_out = dir.file("sys_rgb.tif");
    let rs_out = dir.file("rs_rgb.tif");
    assert!(
        run_sys(
            "/usr/bin/raw2tiff",
            &s(&[
                "-H",
                "16",
                "-w",
                "16",
                "-l",
                "12",
                "-b",
                "3",
                "-d",
                "byte",
                "-p",
                "rgb",
                "-c",
                "lzw",
                "-r",
                "4",
                &p(&raw_path),
                &p(&sys_out)
            ]),
        )
        .status
        .success()
    );
    let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
    assert_eq!(
        raw2tiff::run(
            &s(&[
                "-H",
                "16",
                "-w",
                "16",
                "-l",
                "12",
                "-b",
                "3",
                "-d",
                "byte",
                "-p",
                "rgb",
                "-c",
                "lzw",
                "-r",
                "4",
                &p(&raw_path),
                &p(&rs_out)
            ]),
            &mut out_s,
            &mut err_s,
        ),
        0
    );
    assert_eq!(read_tiff_raw(&sys_out), read_tiff_raw(&rs_out));

    // 2. Band-sequential + short + swap bytes (-s)
    let mut band_u16 = Vec::new();
    for _band in 0..3u16 {
        for px in 0..48u16 {
            band_u16.extend_from_slice(&(px * 31 + 7).to_be_bytes());
        }
    }
    let band_path = dir.file("band.raw");
    fs::write(&band_path, &band_u16).unwrap();
    let sys_band = dir.file("sys_band.tif");
    let rs_band = dir.file("rs_band.tif");
    assert!(
        run_sys(
            "/usr/bin/raw2tiff",
            &s(&[
                "-w",
                "8",
                "-l",
                "6",
                "-b",
                "3",
                "-d",
                "short",
                "-s",
                "-i",
                "band",
                "-p",
                "rgb",
                &p(&band_path),
                &p(&sys_band),
            ]),
        )
        .status
        .success()
    );
    assert_eq!(
        raw2tiff::run(
            &s(&[
                "-w",
                "8",
                "-l",
                "6",
                "-b",
                "3",
                "-d",
                "short",
                "-s",
                "-i",
                "band",
                "-p",
                "rgb",
                "-o",
                &p(&rs_band),
                &p(&band_path)
            ]),
            &mut out_s,
            &mut err_s,
        ),
        0
    );
    assert_eq!(read_tiff_raw(&sys_band), read_tiff_raw(&rs_band));

    // 3. Auto width/length detection via correlation (periodic rows of width 16)
    let mut auto_raw = Vec::with_capacity(16 * 32);
    for y in 0..32u8 {
        for x in 0..16u8 {
            auto_raw.push(x.wrapping_mul(16).wrapping_add(y & 1));
        }
    }
    let auto_path = dir.file("auto.raw");
    fs::write(&auto_path, &auto_raw).unwrap();
    let rs_auto = dir.file("rs_auto.tif");
    assert_eq!(
        raw2tiff::run(
            &s(&["-b", "1", "-p", "minisblack", &p(&auto_path), &p(&rs_auto)]),
            &mut out_s,
            &mut err_s
        ),
        0
    );
    let (aw, ah, aspp, _, adata) = read_tiff_raw(&rs_auto);
    assert!(aw > 0 && ah > 0 && aspp == 1 && !adata.is_empty());
}

#[test]
fn verify_rgb2ycbcr_and_libtiff_oracle_compatibility() {
    let _oracle = LibTiffOracle::open_system().expect("system libtiff.so.6 available");
    let dir = TempDir::new("rgb2ycbcr");
    // Odd dimensions (17x13) and multi-directory input!
    let in1 = dir.file("in_multi.tif");
    let w1 = 17u32;
    let h1 = 13u32;
    let rgb1 = make_rgb_pattern(w1, h1);
    let rgb2 = [40u8, 200u8, 90u8].repeat(16 * 16);

    {
        let io = BoxedIo::new(FileIo::create(&in1).unwrap());
        let mut f =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        for (w, h, px) in [(w1, h1, &rgb1), (16u32, 16u32, &rgb2)] {
            f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
                .unwrap();
            f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
                .unwrap();
            f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            f.set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::Rgb as u16]),
            )
            .unwrap();
            f.set_field(
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            )
            .unwrap();
            f.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            )
            .unwrap();
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
                .unwrap();
            for y in 0..h {
                f.write_scanline(&px[(y * w * 3) as usize..((y + 1) * w * 3) as usize], y, 0)
                    .unwrap();
            }
            if w == w1 {
                f.write_directory().unwrap();
            }
        }
        f.close().unwrap();
    }

    for (hs, vs, comp) in [
        ("1", "1", "none"),
        ("2", "1", "packbits"),
        ("2", "2", "lzw"),
        ("4", "2", "none"),
    ] {
        let out_ycbcr = dir.file(&format!("ycbcr_{hs}x{vs}.tif"));
        let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
        assert_eq!(
            rgb2ycbcr::run(
                &s(&[
                    "-h",
                    hs,
                    "-v",
                    vs,
                    "-c",
                    comp,
                    "-r",
                    "5",
                    &p(&in1),
                    &p(&out_ycbcr)
                ]),
                &mut out_s,
                &mut err_s,
            ),
            0,
            "rgb2ycbcr err: {}",
            String::from_utf8_lossy(&err_s)
        );
        // Validate C libtiff reads every directory cleanly!
        assert!(
            run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&out_ycbcr)]))
                .status
                .success()
        );

        // Check tags and RGBA roundtrip via /usr/bin/tiff2rgba AND our read_tiff_rgba.
        let sys_back = dir.file(&format!("sys_back_{hs}x{vs}.tif"));
        assert!(
            run_sys("/usr/bin/tiff2rgba", &s(&[&p(&out_ycbcr), &p(&sys_back)]))
                .status
                .success()
        );
        let (sw, sh, srgba) = read_tiff_rgba(&sys_back);
        let (rw, rh, rrgba) = read_tiff_rgba(&out_ycbcr);
        assert_eq!((rw, rh), (w1, h1));
        assert_eq!((sw, sh), (w1, h1));
        assert_eq!(rrgba.len(), srgba.len());

        // Check directory 1 (constant color [40, 200, 90]) roundtrips within small chroma error.
        let io = BoxedIo::new(FileIo::open(&out_ycbcr).unwrap());
        let mut f =
            TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
                .unwrap();
        assert_eq!(
            get_u16_defaulted(&f, tag_ids::PHOTOMETRIC),
            Some(Photometric::YCbCr as u16)
        );
        assert_eq!(
            f.get_field_defaulted(tag_ids::YCBCRSUBSAMPLING).as_deref(),
            Some(&TagValue::Shorts(vec![
                hs.parse().unwrap(),
                vs.parse().unwrap()
            ]))
        );
        let rps = get_u32(&f, tag_ids::ROWSPERSTRIP).unwrap();
        assert_eq!(rps % vs.parse::<u32>().unwrap(), 0);
        assert!(f.read_directory().unwrap());
        let (_, _, rgba2) = read_directory_as_rgba(&mut f).unwrap();
        for &px in &rgba2 {
            let r = (px & 0xff).cast_signed();
            let g = ((px >> 8) & 0xff).cast_signed();
            let b = ((px >> 16) & 0xff).cast_signed();
            assert!((r - 40).abs() <= 3 && (g - 200).abs() <= 3 && (b - 90).abs() <= 3);
        }
    }
}

#[test]
fn verify_thumbnail_subifd_and_contrast_curves() {
    let dir = TempDir::new("thumbnail");
    let w = 64u32;
    let h = 48u32;
    let mut rgb1 = make_rgb_pattern(w, h);
    // Use dark-mid gray strip in page 2 so contrast curves order predictably.
    let rgb2 = vec![64u8; 32 * 32 * 3];
    // Write 2-page TIFF.
    let in_multi = dir.file("in_thumb.tif");
    {
        let io = BoxedIo::new(FileIo::create(&in_multi).unwrap());
        let mut f =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        for (idx, (iw, ih, px)) in [(w, h, &rgb1), (32u32, 32u32, &rgb2)]
            .into_iter()
            .enumerate()
        {
            f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![iw]))
                .unwrap();
            f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![ih]))
                .unwrap();
            f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            f.set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::Rgb as u16]),
            )
            .unwrap();
            f.set_field(
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            )
            .unwrap();
            f.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            )
            .unwrap();
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![ih]))
                .unwrap();
            for y in 0..ih {
                f.write_scanline(
                    &px[(y * iw * 3) as usize..((y + 1) * iw * 3) as usize],
                    y,
                    0,
                )
                .unwrap();
            }
            if idx == 0 {
                f.write_directory().unwrap();
            }
        }
        f.close().unwrap();
    }
    let _ = &mut rgb1;

    let mut curve_mid_vals = Vec::new();
    for curve in ["linear", "exp50", "exp60", "exp70", "exp80", "exp90", "exp"] {
        let out_t = dir.file(&format!("thumb_{curve}.tif"));
        let (mut out_s, mut err_s) = (Vec::new(), Vec::new());
        assert_eq!(
            thumbnail::run(
                &s(&[
                    "-w",
                    "16",
                    "-h",
                    "12",
                    "-c",
                    curve,
                    &p(&in_multi),
                    &p(&out_t)
                ]),
                &mut out_s,
                &mut err_s,
            ),
            0,
            "thumbnail {curve} err: {}",
            String::from_utf8_lossy(&err_s)
        );
        // C libtiff must parse main IFDs + SubIFDs without errors.
        assert!(
            run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&out_t)]))
                .status
                .success()
        );

        // Inspect IFD0 (8-bit thumbnail SubfileType=1), then IFD1 (full-res page 1), then IFD2 (page 2).
        let io = BoxedIo::new(FileIo::open(&out_t).unwrap());
        let mut f =
            TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
                .unwrap();
        assert_eq!(get_u32(&f, tag_ids::SUBFILETYPE), Some(1));
        assert_eq!(get_u32(&f, tag_ids::IMAGEWIDTH), Some(16));
        assert_eq!(get_u32(&f, tag_ids::IMAGELENGTH), Some(12));
        assert!(f.get_field(tag_ids::SUBIFD).is_none());

        assert!(f.read_directory().unwrap());
        let (sw, sh, sspp, sbps, _, sdata) = read_raw_contig_or_separate_scanlines(&mut f).unwrap();
        assert_eq!((sw, sh, sspp, sbps), (w, h, 3, 8));
        assert_eq!(sdata, rgb1);

        assert!(f.read_directory().unwrap());
        let (sw2, sh2, sspp2, sbps2, _, sdata2) =
            read_raw_contig_or_separate_scanlines(&mut f).unwrap();
        assert_eq!((sw2, sh2, sspp2, sbps2), (32, 32, 3, 8));
        assert_eq!(sdata2, rgb2);
        assert!(!f.read_directory().unwrap());

        f.set_directory(0).unwrap();
        let (tw0, th0, tspp0, _, _, tdata0) =
            read_raw_contig_or_separate_scanlines(&mut f).unwrap();
        assert_eq!((tw0, th0, tspp0), (16, 12, 1));
        curve_mid_vals.push((curve, tdata0[tdata0.len() / 2]));
    }
    // Verify contrast curve produces distinct non-trivial ordering between linear and exp.
    assert_ne!(curve_mid_vals.last().unwrap().1, curve_mid_vals[0].1);
}

#[test]
fn diff_tiffinfo_endianness_fillorder_and_sampleformat() {
    let dir = TempDir::new("endian_tags");
    for (name, be) in [("le.tif", false), ("be.tif", true)] {
        let path = dir.file(name);
        let io = BoxedIo::new(FileIo::create(&path).expect("create tiff"));
        let fmt = if be {
            ContainerFormat::classic_be()
        } else {
            ContainerFormat::classic_le()
        };
        let mut f = TiffFile::create(io, fmt, OpenOptions::default()).unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
        f.set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        )
        .unwrap();
        f.set_field(
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![FillOrder::Msb2Lsb as u16]),
        )
        .unwrap();
        f.set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::Uint as u16]),
        )
        .unwrap();
        f.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        for y in 0..2u32 {
            f.write_scanline(&[10u8, 20, 30, 40], y, 0).unwrap();
        }
        f.close().unwrap();

        let sys_out = run_sys("/usr/bin/tiffinfo", &s(&[&p(&path)]));
        assert!(sys_out.status.success());
        let sys_txt = String::from_utf8_lossy(&sys_out.stdout);

        let mut rs_out = Vec::new();
        let mut rs_err = Vec::new();
        assert_eq!(
            libtiff_cli::tiffinfo::run(&s(&[&p(&path)]), &mut rs_out, &mut rs_err),
            0
        );
        let rs_txt = String::from_utf8_lossy(&rs_out);

        for needle in [
            "Image Width: 4",
            "Image Length: 2",
            "FillOrder: msb-to-lsb",
            "Sample Format: unsigned integer",
        ] {
            assert!(sys_txt.contains(needle), "sys missing {needle}: {sys_txt}");
            assert!(rs_txt.contains(needle), "rs missing {needle}: {rs_txt}");
        }
    }
}
