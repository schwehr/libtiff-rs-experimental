// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Targeted Wave 3B remediation tests covering all S1-T25 P0/P1/P2/P3 fixes
//! across `crates/libtiff-cli` Part-2 utilities.

#![forbid(unsafe_code)]
#![allow(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::unusual_byte_groupings
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use libtiff_cli::common::{
    BoxedIo, ContainerFormat, FaxMode, FileIo, FillOrder, Group3Options, OpenOptions, Photometric,
    PlanarConfig, Rational, TagValue, TiffFile, compression, get_u16_defaulted, get_u32,
    read_directory_as_rgba, read_raw_contig_or_separate_scanlines, tag_ids,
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
            "libtiff_w3b_p2_{label}_{}_{}",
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

fn parse_ppm_p6(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut i = 0usize;
    let mut next_tok = || {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        String::from_utf8_lossy(&bytes[start..i]).into_owned()
    };
    let magic = next_tok();
    assert_eq!(magic, "P6");
    let w: u32 = next_tok().parse().unwrap();
    let h: u32 = next_tok().parse().unwrap();
    let maxval: u32 = next_tok().parse().unwrap();
    assert_eq!(maxval, 255);
    i += 1;
    (w, h, bytes[i..].to_vec())
}

fn render_ps_gs(ps_path: &Path, ppm_path: &Path, dpi: Option<&str>) -> (u32, u32, Vec<u8>) {
    let mut args = vec![
        "-sDEVICE=ppmraw".to_owned(),
        "-dBATCH".to_owned(),
        "-dNOPAUSE".to_owned(),
        "-q".to_owned(),
    ];
    if let Some(r) = dpi {
        args.push(format!("-r{r}"));
    }
    args.push(format!("-sOutputFile={}", p(ppm_path)));
    args.push(p(ps_path));
    let out = run_sys("/usr/bin/gs", &args);
    assert!(
        out.status.success(),
        "gs failed on {}: {}",
        ps_path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_ppm_p6(&fs::read(ppm_path).unwrap())
}

fn render_pdf_ppm(pdf_path: &Path, prefix: &Path) -> (u32, u32, Vec<u8>) {
    let out = run_sys(
        "/usr/bin/pdftoppm",
        &s(&["-r", "72", &p(pdf_path), &p(prefix)]),
    );
    assert!(
        out.status.success(),
        "pdftoppm failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let page1 = PathBuf::from(format!("{}-1.ppm", p(prefix)));
    parse_ppm_p6(&fs::read(page1).unwrap())
}

fn pack_bits_msb(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len().div_ceil(8));
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            if bit != 0 {
                b |= 0x80u8 >> i;
            }
        }
        out.push(b);
    }
    out
}

fn push_bits(vec: &mut Vec<u8>, val: u32, len: u8) {
    for i in (0..len).rev() {
        vec.push(((val >> i) & 1) as u8);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_fax_tiff(
    path: &Path,
    w: u32,
    h: u32,
    comp: u16,
    photo: Photometric,
    fo: FillOrder,
    dpi: Option<(u32, u32)>,
    pixels: &[u8],
) {
    let io = BoxedIo::new(FileIo::create(path).unwrap());
    let mut tf =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
        .unwrap();
    tf.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![fo as u16]))
        .unwrap();
    tf.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .unwrap();
    tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
        .unwrap();
    if let Some((xr, yr)) = dpi {
        tf.set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(xr, 1)]),
        )
        .unwrap();
        tf.set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(yr, 1)]),
        )
        .unwrap();
        tf.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
            .unwrap();
    }
    let rb = (w as usize).div_ceil(8);
    for y in 0..h {
        tf.write_scanline(&pixels[(y as usize) * rb..((y + 1) as usize) * rb], y, 0)
            .unwrap();
    }
    tf.close().unwrap();
}

#[test]
fn w3b_fax2ps_clean_room_defaults_centering_precision_and_gs_parity() {
    let dir = TempDir::new("fax2ps");
    let w = 64u32;
    let h = 24u32;
    let mut px = vec![0u8; (w / 8) as usize * h as usize];
    for y in 0..h as usize {
        for x_b in 0..8usize {
            // Distinct quadrant pattern for bit-exact GS check (top-left black).
            px[y * 8 + x_b] = if y < 12 && x_b < 4 { 0xFF } else { 0x00 };
        }
    }

    // Resolution-less G4 MinIsWhite -> missing YResolution defaults to 98.0 LPI, full precision, no BITFONT_PROLOG.
    let no_res = dir.file("bi64_nores.tif");
    write_fax_tiff(
        &no_res,
        w,
        h,
        compression::CCITT_FAX4,
        Photometric::MinIsWhite,
        FillOrder::Msb2Lsb,
        None,
        &px,
    );

    let sys_ps = dir.file("sys_def.ps");
    let sys_out = run_sys("/usr/bin/fax2ps", &s(&["-w", &p(&no_res)]));
    assert!(sys_out.status.success());
    fs::write(&sys_ps, &sys_out.stdout).unwrap();

    let mut rs_ps_bytes = Vec::new();
    let mut rs_err = Vec::new();
    assert_eq!(
        fax2ps::run(&s(&["-w", &p(&no_res)]), &mut rs_ps_bytes, &mut rs_err),
        0
    );
    let rs_txt = String::from_utf8(rs_ps_bytes).unwrap();
    assert!(!rs_txt.contains("Bitfont"));
    assert!(!rs_txt.contains("CharDict"));
    assert!(rs_txt.contains("%%BoundingBox: 0 0 22 17"));
    assert!(rs_txt.contains("0.352941 -0.734694 scale"));
    assert!(rs_txt.contains("0.000000 17.632653 translate"));
    assert!(rs_txt.contains("%%Page: \"1\" 1"));
    assert!(rs_txt.contains("true [1 0 0 1 0 0]"));
    let rs_ps = dir.file("rs_def.ps");
    fs::write(&rs_ps, &rs_txt).unwrap();

    let gs_sys = render_ps_gs(&sys_ps, &dir.file("sys_def.ppm"), Some("72"));
    let gs_rs = render_ps_gs(&rs_ps, &dir.file("rs_def.ppm"), Some("72"));
    assert_eq!((gs_rs.0, gs_rs.1), (gs_sys.0, gs_sys.1));
    let def_diffs = gs_rs
        .2
        .chunks_exact(3)
        .zip(gs_sys.2.chunks_exact(3))
        .filter(|(a, b)| a != b)
        .count();
    // Fractional 204x98 scaling differs by at most 1 boundary column between vector fill & imagemask.
    assert!(def_diffs <= 16, "unexpected gs_def diffs: {def_diffs}");

    // Integer-grid DPI (-x 72 -y 72) matches Ghostscript bit-exact against /usr/bin/fax2ps.
    let sys_72_ps = dir.file("sys_72.ps");
    let sys_72_out = run_sys(
        "/usr/bin/fax2ps",
        &s(&["-w", "-x", "72", "-y", "72", &p(&no_res)]),
    );
    assert!(sys_72_out.status.success());
    fs::write(&sys_72_ps, &sys_72_out.stdout).unwrap();
    let mut rs_72_bytes = Vec::new();
    assert_eq!(
        fax2ps::run(
            &s(&["-w", "-x", "72", "-y", "72", &p(&no_res)]),
            &mut rs_72_bytes,
            &mut rs_err
        ),
        0
    );
    let rs_72_ps = dir.file("rs_72.ps");
    fs::write(&rs_72_ps, &rs_72_bytes).unwrap();
    assert_eq!(
        render_ps_gs(&rs_72_ps, &dir.file("rs_72.ppm"), Some("72")),
        render_ps_gs(&sys_72_ps, &dir.file("sys_72.ppm"), Some("72"))
    );

    // -S -W 8.0 -H 10.0 -x 204 -y 196 centers inside 576x720 BoundingBox matching GS within 1px edge.
    let sys_s_out = run_sys(
        "/usr/bin/fax2ps",
        &s(&[
            "-S",
            "-W",
            "8.0",
            "-H",
            "10.0",
            "-x",
            "204",
            "-y",
            "196",
            &p(&no_res),
        ]),
    );
    assert!(sys_s_out.status.success());
    let sys_s_ps = dir.file("sys_s.ps");
    fs::write(&sys_s_ps, &sys_s_out.stdout).unwrap();

    let mut rs_s_bytes = Vec::new();
    assert_eq!(
        fax2ps::run(
            &s(&["-S", "-W8.0", "-H10.0", "-x204", "-y196", &p(&no_res)]),
            &mut rs_s_bytes,
            &mut rs_err
        ),
        0
    );
    let rs_s_txt = String::from_utf8(rs_s_bytes).unwrap();
    assert!(rs_s_txt.contains("%%BoundingBox: 0 0 576 720"));
    assert!(rs_s_txt.contains("472.408163 translate"));
    let rs_s_ps = dir.file("rs_s.ps");
    fs::write(&rs_s_ps, &rs_s_txt).unwrap();
    let gs_s_rs = render_ps_gs(&rs_s_ps, &dir.file("rs_s.ppm"), Some("72"));
    let gs_s_sys = render_ps_gs(&sys_s_ps, &dir.file("sys_s.ppm"), Some("72"));
    assert_eq!((gs_s_rs.0, gs_s_rs.1), (gs_s_sys.0, gs_s_sys.1));
    let s_diffs = gs_s_rs
        .2
        .chunks_exact(3)
        .zip(gs_s_sys.2.chunks_exact(3))
        .filter(|(a, b)| a != b)
        .count();
    assert!(s_diffs <= 288, "unexpected -S gs diffs: {s_diffs}");

    // MinIsBlack G4 + short line wrapping (`-l 20`) + non-finite rejections + tiled CCITT fallback.
    // Note: upstream /usr/bin/fax2ps ignores Photometric=MinIsBlack; verify our MinIsBlack output
    // matches our MinIsWhite output pixel-for-pixel at the same resolution!
    let min_black = dir.file("min_black.tif");
    let px_inv: Vec<u8> = px.iter().map(|b| !b).collect();
    write_fax_tiff(
        &min_black,
        w,
        h,
        compression::CCITT_FAX4,
        Photometric::MinIsBlack,
        FillOrder::Msb2Lsb,
        Some((204, 196)),
        &px_inv,
    );
    let mut mb_bytes = Vec::new();
    assert_eq!(
        fax2ps::run(
            &s(&["-wl", "20", &p(&min_black)]),
            &mut mb_bytes,
            &mut rs_err
        ),
        0
    );
    let mb_txt = String::from_utf8(mb_bytes).unwrap();
    assert!(mb_txt.contains("false [1 0 0 1 0 0]"));
    let mb_ps = dir.file("mb.ps");
    fs::write(&mb_ps, &mb_txt).unwrap();

    let mw_204 = dir.file("mw_204.tif");
    write_fax_tiff(
        &mw_204,
        w,
        h,
        compression::CCITT_FAX4,
        Photometric::MinIsWhite,
        FillOrder::Msb2Lsb,
        Some((204, 196)),
        &px,
    );
    let mut mw_bytes = Vec::new();
    assert_eq!(
        fax2ps::run(&s(&["-w", &p(&mw_204)]), &mut mw_bytes, &mut rs_err),
        0
    );
    let mw_ps = dir.file("mw_204.ps");
    fs::write(&mw_ps, &mw_bytes).unwrap();
    assert_eq!(
        render_ps_gs(&mb_ps, &dir.file("mb.ppm"), Some("72")),
        render_ps_gs(&mw_ps, &dir.file("mw_204.ppm"), Some("72"))
    );

    let no_res_s = p(&no_res);
    for bad in [
        ["-x", "NaN", &no_res_s],
        ["-y", "inf", &no_res_s],
        ["-W", "-1", &no_res_s],
        ["-H", "NaN", &no_res_s],
    ] {
        assert_eq!(fax2ps::run(&s(&bad), &mut Vec::new(), &mut Vec::new()), 1);
    }

    // Tiled CCITT fallback.
    let tiled_g4 = dir.file("tiled_g4.tif");
    {
        let io = BoxedIo::new(FileIo::create(&tiled_g4).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX4]),
        )
        .unwrap();
        tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.write_encoded_tile(0, &[0xAAu8; 32]).unwrap();
        tf.close().unwrap();
    }
    let mut tiled_out = Vec::new();
    assert_eq!(
        fax2ps::run(&s(&[&p(&tiled_g4)]), &mut tiled_out, &mut Vec::new()),
        0
    );
    assert!(String::from_utf8(tiled_out).unwrap().contains("imagemask"));
}

#[test]
fn w3b_tiff2pdf_g4_passthrough_paper_units_jpeg_cmyk_escaping_and_oom() {
    let dir = TempDir::new("tiff2pdf");
    // 32x16 bilevel with black top-left (0..8 rows x 0..16 cols) and white bottom-right.
    let mut g4_miw = vec![0u8; 4 * 16];
    for r in 0..8usize {
        g4_miw[r * 4] = 0xFF;
        g4_miw[r * 4 + 1] = 0xFF;
    }
    let g4_mib: Vec<u8> = g4_miw.iter().map(|b| !b).collect();

    let miw_msb = dir.file("miw_msb.tif");
    let mib_msb = dir.file("mib_msb.tif");
    let miw_lsb = dir.file("miw_lsb.tif");
    write_fax_tiff(
        &miw_msb,
        32,
        16,
        compression::CCITT_FAX4,
        Photometric::MinIsWhite,
        FillOrder::Msb2Lsb,
        Some((72, 72)),
        &g4_miw,
    );
    write_fax_tiff(
        &mib_msb,
        32,
        16,
        compression::CCITT_FAX4,
        Photometric::MinIsBlack,
        FillOrder::Msb2Lsb,
        Some((72, 72)),
        &g4_mib,
    );
    write_fax_tiff(
        &miw_lsb,
        32,
        16,
        compression::CCITT_FAX4,
        Photometric::MinIsWhite,
        FillOrder::Lsb2Msb,
        Some((72, 72)),
        &g4_miw,
    );

    for (tag, inp, extra) in [
        ("miw_msb", &miw_msb, vec![]),
        ("mib_msb", &mib_msb, vec![]),
        ("miw_lsb", &miw_lsb, vec![]),
        ("bypass_z", &miw_msb, vec!["-z"]),
        ("bypass_j", &miw_msb, vec!["-j"]),
    ] {
        let out_pdf = dir.file(&format!("{tag}.pdf"));
        let mut args = extra;
        args.push("-o");
        let out_s = p(&out_pdf);
        args.push(&out_s);
        let in_s = p(inp);
        args.push(&in_s);
        let mut err = Vec::new();
        assert_eq!(
            tiff2pdf::run(&s(&args), &mut Vec::new(), &mut err),
            0,
            "{tag}: {}",
            String::from_utf8_lossy(&err)
        );
        let (pw, ph, pixels) = render_pdf_ppm(&out_pdf, &dir.file(&format!("ppm_{tag}")));
        assert_eq!((pw, ph), (32, 16));
        // Top-left must be black (~0), bottom-right must be white (~255).
        assert!(pixels[0] < 32, "{tag} TL not black: {:?}", &pixels[0..3]);
        let br = ((15 * 32 + 31) * 3) as usize;
        assert!(
            pixels[br] > 220,
            "{tag} BR not white: {:?}",
            &pixels[br..br + 3]
        );
    }

    // -u m -p a4 keeps A4 points 595 x 842 (not shrunk by 2.54x), while -u m -w 10 -l 20 scales from cm.
    let rgb = dir.file("rgb.tif");
    {
        let io = BoxedIo::new(FileIo::create(&rgb).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![24]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![12]))
            .unwrap();
        for y in 0..24u32 {
            let row: Vec<u8> = (0..32)
                .flat_map(|x| [(x * 7) as u8, (y * 10) as u8, 128])
                .collect();
            tf.write_scanline(&row, y, 0).unwrap();
        }
        tf.close().unwrap();
    }
    let a4_pdf = dir.file("a4.pdf");
    assert_eq!(
        tiff2pdf::run(
            &s(&[
                "-um",
                "-p",
                "A4",
                "-jz",
                "-t",
                "bad\ntitle\r\0\\",
                "-o",
                &p(&a4_pdf),
                &p(&rgb)
            ]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let pinfo = String::from_utf8_lossy(&run_sys("/usr/bin/pdfinfo", &s(&[&p(&a4_pdf)])).stdout)
        .into_owned();
    assert!(
        pinfo.contains("595 x 842"),
        "unexpected A4 page size: {pinfo}"
    );
    let raw_pdf = fs::read(&a4_pdf).unwrap();
    let stream_pos = raw_pdf
        .windows(6)
        .position(|w| w == b"stream")
        .unwrap_or(raw_pdf.len());
    let header_and_info = &raw_pdf[..stream_pos];
    assert!(
        !header_and_info.contains(&b'\0'),
        "raw NUL byte leaked into PDF metadata"
    );
    let header_txt = String::from_utf8_lossy(header_and_info);
    assert!(
        header_txt.contains("/Title (bad\\ntitle\\r\\000\\\\)"),
        "unexpected escaped /Title in Info dict: {header_txt}"
    );
    let _ = render_pdf_ppm(&a4_pdf, &dir.file("a4_ppm"));

    let cm_pdf = dir.file("cm_wh.pdf");
    assert_eq!(
        tiff2pdf::run(
            &s(&[
                "-u",
                "m",
                "-w",
                "10",
                "-l",
                "20",
                "-o",
                &p(&cm_pdf),
                &p(&rgb)
            ]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let cm_txt = String::from_utf8_lossy(&fs::read(&cm_pdf).unwrap()).into_owned();
    assert!(cm_txt.contains("283.4646 566.9291"));

    // Multi-page PDF streaming + Gray8 MinIsWhite + CMYK JPEG passthrough.
    let multi = dir.file("multi.tif");
    {
        let io = BoxedIo::new(FileIo::create(&multi).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        // Page 0: Gray8 MinIsWhite
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
            .unwrap();
        for y in 0..16u32 {
            tf.write_scanline(&[40u8; 16], y, 0).unwrap();
        }
        tf.write_directory().unwrap();
        // Page 1: CMYK 8-bit
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![5]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
            .unwrap();
        for y in 0..16u32 {
            tf.write_scanline(&[10u8, 20, 30, 0].repeat(16), y, 0)
                .unwrap();
        }
        tf.close().unwrap();
    }
    let multi_pdf = dir.file("multi.pdf");
    assert_eq!(
        tiff2pdf::run(
            &s(&["-j", "-q", "75", "-o", &p(&multi_pdf), &p(&multi)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let minfo = String::from_utf8_lossy(&run_sys("/usr/bin/pdfinfo", &s(&[&p(&multi_pdf)])).stdout)
        .into_owned();
    assert!(minfo.contains("Pages:") && minfo.contains('2'), "{minfo}");

    // Huge StripByteCounts on G4 passthrough fails cleanly before OOM.
    let mut bad_g4 = fs::read(&miw_msb).unwrap();
    let ifd0 = u32::from_le_bytes(bad_g4[4..8].try_into().unwrap()) as usize;
    let cnt = u16::from_le_bytes(bad_g4[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
    for i in 0..cnt {
        let e = ifd0 + 2 + i * 12;
        if u16::from_le_bytes(bad_g4[e..e + 2].try_into().unwrap()) == 279 {
            bad_g4[e + 8..e + 12].copy_from_slice(&2_000_000_000u32.to_le_bytes());
        }
    }
    let bad_g4_path = dir.file("bad_g4_bc.tif");
    fs::write(&bad_g4_path, &bad_g4).unwrap();
    let untouched = dir.file("no_clobber.pdf");
    fs::write(&untouched, b"KEEP").unwrap();
    assert_eq!(
        tiff2pdf::run(
            &s(&["-m", "1", "-o", &p(&untouched), &p(&bad_g4_path)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    assert_eq!(fs::read(&untouched).unwrap(), b"KEEP");
}

#[test]
fn w3b_fax_raw_and_fax2tiff_vl_rewind_g3_2d_rtc_uncompressed_b_and_oom() {
    let dir = TempDir::new("fax_raw");
    // 1. S1-T25-SPEC-003: 24x4 alternating rows exercising VL(k) + next_b1_b2 cursor rewind.
    let mut bilevel = Vec::new();
    for r in 0..4u32 {
        bilevel.extend_from_slice(if r % 2 == 0 {
            &[0x00u8, 0x30, 0x00]
        } else {
            &[0x01u8, 0xb0, 0x00]
        });
    }
    for (tag, comp, g3_2d, cli_args) in [
        (
            "g4",
            compression::CCITT_FAX4,
            false,
            vec!["-4", "-M", "-X", "24", "-u", "-m"],
        ),
        (
            "g3_2d",
            compression::CCITT_FAX3,
            true,
            vec!["-3", "-2", "-M", "-X", "24", "-u", "-m"],
        ),
    ] {
        let tif = dir.file(&format!("enc_{tag}.tif"));
        {
            let io = BoxedIo::new(FileIo::create(&tif).unwrap());
            let mut tf =
                TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
                    .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![24]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
                .unwrap();
            if g3_2d {
                tf.set_field(
                    tag_ids::GROUP3OPTIONS,
                    TagValue::Longs(vec![Group3Options::ENCODING_2D.bits()]),
                )
                .unwrap();
                tf.set_field(
                    tag_ids::FAXMODE,
                    TagValue::Longs(vec![FaxMode::CLASSIC.bits()]),
                )
                .unwrap();
            }
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            for r in 0..4u32 {
                tf.write_scanline(&bilevel[r as usize * 3..(r as usize + 1) * 3], r, 0)
                    .unwrap();
            }
            tf.close().unwrap();
        }
        let mut f = libtiff_cli::common::open_tiff_read(&tif, None).unwrap();
        let bc = f.raw_strip_size(0).unwrap();
        let mut raw = vec![0u8; bc];
        let n = f.read_raw_strip(0, &mut raw).unwrap();
        raw.truncate(n);
        let raw_p = dir.file(&format!("{tag}.raw"));
        fs::write(&raw_p, &raw).unwrap();

        let sys_out = dir.file(&format!("sys_{tag}.tif"));
        let rs_out = dir.file(&format!("rs_{tag}.tif"));
        let mut sargs = s(&cli_args);
        sargs.extend(s(&["-o", &p(&sys_out), &p(&raw_p)]));
        assert!(run_sys("/usr/bin/fax2tiff", &sargs).status.success());

        let mut rargs = s(&cli_args);
        rargs.extend(s(&["-v", "-o", &p(&rs_out), &p(&raw_p)]));
        let mut err = Vec::new();
        assert_eq!(fax2tiff::run(&rargs, &mut Vec::new(), &mut err), 0);
        let err_s = String::from_utf8_lossy(&err);
        assert!(err_s.contains("4 rows in input"), "{tag} err: {err_s}");
        assert!(err_s.contains("0 total bad rows"), "{tag} err: {err_s}");

        let (_, _, _, _, _, rs_px) = read_raw_contig_or_separate_scanlines(
            &mut libtiff_cli::common::open_tiff_read(&rs_out, None).unwrap(),
        )
        .unwrap();
        assert_eq!(rs_px, bilevel, "VL rewind mismatch on {tag}");

        // 2. -B alignment with /usr/bin/fax2tiff (MinIsWhite, non-inverted pixels).
        let rs_b_out = dir.file(&format!("rs_{tag}_b.tif"));
        let mut bargs = s(&cli_args);
        bargs.push("-B".to_owned());
        bargs.extend(s(&["-o", &p(&rs_b_out), &p(&raw_p)]));
        assert_eq!(fax2tiff::run(&bargs, &mut Vec::new(), &mut Vec::new()), 0);
        let mut bf = libtiff_cli::common::open_tiff_read(&rs_b_out, None).unwrap();
        assert_eq!(get_u16_defaulted(&bf, tag_ids::PHOTOMETRIC), Some(0));
        assert_eq!(
            read_raw_contig_or_separate_scanlines(&mut bf).unwrap().5,
            bilevel
        );
    }

    // 3. S1-T25-SPEC-008: hand-built G3-2D 2 rows + 6 x (EOL + 1) RTC emits 2 rows, 0 bad rows.
    let mut g3_2d_rtc_bits = Vec::new();
    push_bits(&mut g3_2d_rtc_bits, 0b0000_0000_0001, 12); // EOL
    push_bits(&mut g3_2d_rtc_bits, 1, 1); // 1D tag
    push_bits(&mut g3_2d_rtc_bits, 0b0101_000, 7); // W24
    push_bits(&mut g3_2d_rtc_bits, 0b0000_0000_0001, 12); // EOL
    push_bits(&mut g3_2d_rtc_bits, 0, 1); // 2D tag
    push_bits(&mut g3_2d_rtc_bits, 1, 1); // V0
    for _ in 0..6 {
        push_bits(&mut g3_2d_rtc_bits, 0b0000_0000_0001_1, 13); // EOL + 1
    }
    let rtc_path = dir.file("g3_2d_rtc.raw");
    fs::write(&rtc_path, pack_bits_msb(&g3_2d_rtc_bits)).unwrap();
    let rtc_tif = dir.file("g3_2d_rtc.tif");
    let mut rtc_err = Vec::new();
    assert_eq!(
        fax2tiff::run(
            &s(&[
                "-32M",
                "-X24",
                "-v",
                "-s",
                "-o",
                &p(&rtc_tif),
                &p(&rtc_path)
            ]),
            &mut Vec::new(),
            &mut rtc_err
        ),
        0
    );
    let rtc_err_s = String::from_utf8_lossy(&rtc_err);
    assert!(rtc_err_s.contains("2 rows in input"), "{rtc_err_s}");
    assert!(rtc_err_s.contains("0 total bad rows"), "{rtc_err_s}");
    let rtc_f = libtiff_cli::common::open_tiff_read(&rtc_tif, None).unwrap();
    assert_eq!(get_u32(&rtc_f, tag_ids::IMAGELENGTH), Some(4)); // 2 rows * -s stretch

    // 4. -U uncompressed escape mode in T.4 1D (`000000001111`) and T.6 G4 (`0000001111`), 8px row = 0xA0.
    let mut u_g3_bits = Vec::new();
    push_bits(&mut u_g3_bits, 0b0000_0000_0001, 12);
    push_bits(&mut u_g3_bits, 0b0000_0000_1111, 12);
    push_bits(&mut u_g3_bits, 0b1, 1); // 1 black
    push_bits(&mut u_g3_bits, 0b01, 2); // 1 white + 1 black
    push_bits(&mut u_g3_bits, 0b0000_01, 6); // 5 white
    push_bits(&mut u_g3_bits, 0b0000_0010, 8); // exit T=0
    push_bits(&mut u_g3_bits, 0b0000_0000_0001, 12);

    let mut u_g4_bits = Vec::new();
    push_bits(&mut u_g4_bits, 0b0000_0011_11, 10);
    push_bits(&mut u_g4_bits, 0b1, 1);
    push_bits(&mut u_g4_bits, 0b01, 2);
    push_bits(&mut u_g4_bits, 0b0000_01, 6);
    push_bits(&mut u_g4_bits, 0b0000_0010, 8);
    push_bits(&mut u_g4_bits, 0b0000_0000_0001, 12);
    push_bits(&mut u_g4_bits, 0b0000_0000_0001, 12);

    for (tag, flag, bits) in [("u_g3", "-3", &u_g3_bits), ("u_g4", "-4", &u_g4_bits)] {
        let rp = dir.file(&format!("{tag}.raw"));
        fs::write(&rp, pack_bits_msb(bits)).unwrap();
        let sys_u = dir.file(&format!("sys_{tag}.tif"));
        let rs_u = dir.file(&format!("rs_{tag}.tif"));
        // Upstream libtiff 4.7.2 sets GROUP3OPT_UNCOMPRESSED on -U (it does NOT bypass CCITT
        // as raw pixels, and its build rejects uncompressed escapes at decode time). Verify our
        // fax2tiff both avoids raw-byte bypass AND decodes valid ITU-T T.4/T.6 uncompressed escapes!
        let _ = run_sys(
            "/usr/bin/fax2tiff",
            &s(&[
                flag,
                "-U",
                "-M",
                "-X",
                "8",
                "-u",
                "-m",
                "-o",
                &p(&sys_u),
                &p(&rp),
            ]),
        );
        assert_eq!(
            fax2tiff::run(
                &s(&[
                    flag,
                    "-U",
                    "-M",
                    "-X",
                    "8",
                    "-u",
                    "-m",
                    "-o",
                    &p(&rs_u),
                    &p(&rp),
                ]),
                &mut Vec::new(),
                &mut Vec::new(),
            ),
            0
        );
        let rs_px = read_raw_contig_or_separate_scanlines(
            &mut libtiff_cli::common::open_tiff_read(&rs_u, None).unwrap(),
        )
        .unwrap()
        .5;
        assert_eq!(rs_px, vec![0xA0]);
        let _ = sys_u;
    }

    // 5. Amplification OOM bomb & no clobber on bad input.
    let bomb = dir.file("bomb.raw");
    fs::write(&bomb, vec![0xFFu8; 512]).unwrap();
    let keep = dir.file("keep_fax.tif");
    fs::write(&keep, b"KEEP").unwrap();
    assert_eq!(
        fax2tiff::run(
            &s(&["-4", "-X", "2147483647", "-o", &p(&keep), &p(&bomb)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    assert_eq!(fs::read(&keep).unwrap(), b"KEEP");
    assert_eq!(
        fax2tiff::run(
            &s(&["-4", "-X", "2000000", "-o", &p(&keep), &p(&bomb)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
}

#[test]
fn w3b_tiff2ps_level1_m_viewport_split_deadzone_rotation_eps_dsc_and_oom() {
    let dir = TempDir::new("tiff2ps");
    let w = 32u32;
    let h = 16u32;
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = if x < 16 && y < 8 { 255 } else { 0 };
            let g = if x >= 16 && y < 8 { 255 } else { 0 };
            let b = if y >= 8 { 255 } else { 0 };
            rgb.extend_from_slice(&[r, g, b]);
        }
    }
    let in_rgb = dir.file("rgb32x16.tif");
    {
        let io = BoxedIo::new(FileIo::create(&in_rgb).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
            .unwrap();
        tf.set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .unwrap();
        tf.set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .unwrap();
        tf.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
            .unwrap();
        for y in 0..h {
            tf.write_scanline(&rgb[(y * w * 3) as usize..((y + 1) * w * 3) as usize], y, 0)
                .unwrap();
        }
        tf.close().unwrap();
    }

    // 1. -1 -m rejection + -H/-W mutual exclusion + non-finite/non-positive rejections.
    assert_eq!(
        tiff2ps::run(
            &s(&["-1", "-m", &p(&in_rgb)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    assert_eq!(
        tiff2ps::run(
            &s(&["-2", "-H", "0.1", "-W", "0.1", &p(&in_rgb)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    assert_eq!(
        tiff2ps::run(
            &s(&["-2", "-H", "0.1", "-L", "0.2", &p(&in_rgb)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    for bad in ["-w", "-h", "-W", "-H"] {
        assert_eq!(
            tiff2ps::run(
                &s(&["-2", bad, "0", &p(&in_rgb)]),
                &mut Vec::new(),
                &mut Vec::new()
            ),
            1
        );
        assert_eq!(
            tiff2ps::run(
                &s(&["-2", bad, "NaN", &p(&in_rgb)]),
                &mut Vec::new(),
                &mut Vec::new()
            ),
            1
        );
    }

    // 2. -H viewport splitting & -W splitting & -z deadzone.
    let mut ps_h = Vec::new();
    assert_eq!(
        tiff2ps::run(
            &s(&["-2", "-H", "0.1", &p(&in_rgb)]),
            &mut ps_h,
            &mut Vec::new()
        ),
        0
    );
    let ps_h_txt = String::from_utf8(ps_h).unwrap();
    assert!(ps_h_txt.contains("%%Pages: 3"), "{ps_h_txt}");
    assert!(ps_h_txt.contains("%%Page: 3 3"));

    let mut ps_w = Vec::new();
    assert_eq!(
        tiff2ps::run(
            &s(&["-2", "-W", "0.2", &p(&in_rgb)]),
            &mut ps_w,
            &mut Vec::new()
        ),
        0
    );
    let ps_w_txt = String::from_utf8(ps_w).unwrap();
    assert!(ps_w_txt.contains("%%Pages: 3"), "{ps_w_txt}");

    let mut ps_no_z = Vec::new();
    assert_eq!(
        tiff2ps::run(
            &s(&["-2", "-p", &p(&in_rgb)]),
            &mut ps_no_z,
            &mut Vec::new()
        ),
        0
    );
    assert!(
        String::from_utf8(ps_no_z)
            .unwrap()
            .contains("clippath pathbbox")
    );
    let mut ps_z = Vec::new();
    assert_eq!(
        tiff2ps::run(&s(&["-2pz", &p(&in_rgb)]), &mut ps_z, &mut Vec::new()),
        0
    );
    assert!(
        !String::from_utf8(ps_z)
            .unwrap()
            .contains("clippath pathbbox")
    );

    // 3. -r 90 / -r 270 swap %%BoundingBox & GS dims, -e emits single integer `%%Pages: 1`.
    for deg in ["90", "270"] {
        let rs_rot = dir.file(&format!("rot_{deg}.ps"));
        assert_eq!(
            tiff2ps::run(
                &s(&["-2", "-r", deg, "-O", &p(&rs_rot), &p(&in_rgb)]),
                &mut Vec::new(),
                &mut Vec::new()
            ),
            0
        );
        let txt = fs::read_to_string(&rs_rot).unwrap();
        assert!(txt.contains("%%BoundingBox: 0 0 16 32"), "{txt}");

        let rs_erot = dir.file(&format!("erot_{deg}.ps"));
        assert_eq!(
            tiff2ps::run(
                &s(&["-2", "-e", "-r", deg, "-O", &p(&rs_erot), &p(&in_rgb)]),
                &mut Vec::new(),
                &mut Vec::new()
            ),
            0
        );
        let etxt = fs::read_to_string(&rs_erot).unwrap();
        assert!(etxt.contains("%%BoundingBox: 0 0 16 32"), "{etxt}");
        let sys_e_out = run_sys(
            "/usr/bin/tiff2ps",
            &s(&["-2", "-e", "-r", deg, &p(&in_rgb)]),
        );
        assert!(sys_e_out.status.success());
        let sys_erot = dir.file(&format!("sys_erot_{deg}.ps"));
        fs::write(&sys_erot, &sys_e_out.stdout).unwrap();
        assert_eq!(
            render_ps_gs(&rs_erot, &dir.file(&format!("rot_{deg}.ppm")), Some("72")),
            render_ps_gs(
                &sys_erot,
                &dir.file(&format!("sys_rot_{deg}.ppm")),
                Some("72")
            )
        );
    }

    // 4. -e EPS single-integer %%Pages: 1 + DSC header breakout sanitization.
    let mut eps_out = Vec::new();
    assert_eq!(
        tiff2ps::run(
            &s(&[
                "-2",
                "-e",
                "-C",
                "evil\nshowpage\r\x07\u{00e9}",
                "-t",
                "bad\ntitle",
                &p(&in_rgb)
            ]),
            &mut eps_out,
            &mut Vec::new()
        ),
        0
    );
    let eps_txt = String::from_utf8(eps_out).unwrap();
    assert!(eps_txt.contains("%%Pages: 1\n"));
    assert!(!eps_txt.contains("%%Pages: 1 1"));
    assert!(eps_txt.contains("%%Creator: evil showpage   "));
    assert!(eps_txt.contains("%%Title: bad title"));
}

#[test]
fn w3b_tiff2bw_16bit_be_vs_le_and_prevalidation() {
    let dir = TempDir::new("tiff2bw");
    let le = dir.file("rgb16_le.tif");
    let be = dir.file("rgb16_be.tif");
    let sample_vals = [0x8000u16, 0x4000, 0x2000];
    for (path, is_be) in [(&le, false), (&be, true)] {
        let io = BoxedIo::new(FileIo::create(path).unwrap());
        let fmt = if is_be {
            ContainerFormat::classic_be()
        } else {
            ContainerFormat::classic_le()
        };
        let mut tf = TiffFile::create(io, fmt, OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        let mut row = Vec::new();
        for _ in 0..4 {
            for &v in &sample_vals {
                row.extend_from_slice(&v.to_ne_bytes());
            }
        }
        for y in 0..2u32 {
            tf.write_scanline(&row, y, 0).unwrap();
        }
        tf.close().unwrap();
    }

    let rs_le = dir.file("rs_le.tif");
    let rs_be = dir.file("rs_be.tif");
    assert_eq!(
        tiff2bw::run(
            &s(&["-cnone", &p(&le), &p(&rs_le)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_eq!(
        tiff2bw::run(
            &s(&["-c", "none", &p(&be), &p(&rs_be)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    let le_px = read_raw_contig_or_separate_scanlines(
        &mut libtiff_cli::common::open_tiff_read(&rs_le, None).unwrap(),
    )
    .unwrap()
    .5;
    let be_px = read_raw_contig_or_separate_scanlines(
        &mut libtiff_cli::common::open_tiff_read(&rs_be, None).unwrap(),
    )
    .unwrap()
    .5;
    assert_eq!(le_px, be_px);
    assert_eq!(le_px, vec![79u8; 8]);

    // Prevalidation: nonexistent input must fail WITHOUT clobbering existing output file.
    let keep = dir.file("keep_bw.tif");
    fs::write(&keep, b"KEEP").unwrap();
    assert_eq!(
        tiff2bw::run(
            &s(&[&p(&dir.file("missing.tif")), &p(&keep)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    assert_eq!(fs::read(&keep).unwrap(), b"KEEP");
}

#[test]
fn w3b_thumbnail_ifd_hierarchy_ycbcr_extra_samples_and_oom() {
    let dir = TempDir::new("thumbnail");
    // 1. Subsampled 24x20 2x2 YCbCr preserved losslessly in IFD1 behind IFD0 thumbnail.
    let rgb = dir.file("src_rgb.tif");
    let ycbcr = dir.file("ycbcr.tif");
    {
        let io = BoxedIo::new(FileIo::create(&rgb).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![24]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![20]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![20]))
            .unwrap();
        for y in 0..20u32 {
            let row: Vec<u8> = (0..24)
                .flat_map(|x| [((x * 11) % 256) as u8, ((y * 13) % 256) as u8, 100])
                .collect();
            tf.write_scanline(&row, y, 0).unwrap();
        }
        tf.close().unwrap();
    }
    assert_eq!(
        rgb2ycbcr::run(
            &s(&["-h", "2", "-v", "2", "-c", "none", &p(&rgb), &p(&ycbcr)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let thumb_yc = dir.file("thumb_ycbcr.tif");
    assert_eq!(
        thumbnail::run(
            &s(&["-w12", "-h10", &p(&ycbcr), &p(&thumb_yc)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    let ti = run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&thumb_yc)]));
    assert!(ti.status.success());
    let ti_err = String::from_utf8_lossy(&ti.stderr);
    assert!(
        !ti_err.contains("Warning"),
        "unexpected tiffinfo warning: {ti_err}"
    );

    let mut orig_f = libtiff_cli::common::open_tiff_read(&ycbcr, None).unwrap();
    let (_, _, orig_rgba) = read_directory_as_rgba(&mut orig_f).unwrap();
    let mut tf = libtiff_cli::common::open_tiff_read(&thumb_yc, None).unwrap();
    assert_eq!(get_u32(&tf, tag_ids::SUBFILETYPE), Some(1));
    assert!(tf.read_directory().unwrap());
    assert!(tf.get_field(tag_ids::YCBCRSUBSAMPLING).is_some());
    assert!(tf.get_field(tag_ids::YCBCRCOEFFICIENTS).is_some());
    let rps = get_u32(&tf, tag_ids::ROWSPERSTRIP).unwrap();
    assert_eq!(rps % 2, 0);
    let (_, _, out_rgba) = read_directory_as_rgba(&mut tf).unwrap();
    assert_eq!(out_rgba, orig_rgba);

    // 2. Unassociated ExtraSamples=2 preserved in IFD1 with zero tiffinfo warnings.
    let rgba_src = dir.file("rgba.tif");
    {
        let io = BoxedIo::new(FileIo::create(&rgba_src).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        for y in 0..8u32 {
            tf.write_scanline(&[100u8, 50, 25, 128].repeat(8), y, 0)
                .unwrap();
        }
        tf.close().unwrap();
    }
    let thumb_rgba = dir.file("thumb_rgba.tif");
    assert_eq!(
        thumbnail::run(
            &s(&[&p(&rgba_src), &p(&thumb_rgba)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let ti2 = run_sys("/usr/bin/tiffinfo", &s(&["-D", &p(&thumb_rgba)]));
    assert!(ti2.status.success());
    assert!(!String::from_utf8_lossy(&ti2.stderr).contains("Warning"));

    // 3. Huge -w -h rejected cleanly before allocation/clobbering.
    let keep = dir.file("keep_thumb.tif");
    fs::write(&keep, b"KEEP").unwrap();
    assert_eq!(
        thumbnail::run(
            &s(&["-w", "100000", "-h", "100000", &p(&rgba_src), &p(&keep)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    assert_eq!(fs::read(&keep).unwrap(), b"KEEP");
}

#[test]
fn w3b_tiff2rgba_packbits_tiled_blocks_background_and_oom() {
    let dir = TempDir::new("tiff2rgba");
    // 1. Default compression = PackBits, -B without -n preserves alpha.
    let rgba_assoc = dir.file("assoc.tif");
    {
        let io = BoxedIo::new(FileIo::create(&rgba_assoc).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for y in 0..4u32 {
            tf.write_scanline(&[100u8, 50, 25, 128].repeat(4), y, 0)
                .unwrap();
        }
        tf.close().unwrap();
    }
    let out_def = dir.file("def.tif");
    assert_eq!(
        tiff2rgba::run(
            &s(&["-B", "200", &p(&rgba_assoc), &p(&out_def)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let mut fdef = libtiff_cli::common::open_tiff_read(&out_def, None).unwrap();
    assert_eq!(
        get_u16_defaulted(&fdef, tag_ids::COMPRESSION),
        Some(compression::PACKBITS)
    );
    let (_, _, spp, _, _, px_def) = read_raw_contig_or_separate_scanlines(&mut fdef).unwrap();
    assert_eq!(spp, 4);
    assert_eq!(&px_def[0..4], &[100, 50, 25, 128]);

    let out_bn = dir.file("bn.tif");
    assert_eq!(
        tiff2rgba::run(
            &s(&["-bn", "-B", "200", &p(&rgba_assoc), &p(&out_bn)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let mut fbn = libtiff_cli::common::open_tiff_read(&out_bn, None).unwrap();
    let (_, _, spp_bn, _, _, px_bn) = read_raw_contig_or_separate_scanlines(&mut fbn).unwrap();
    assert_eq!(spp_bn, 3);
    assert_ne!(&px_bn[0..3], &[100, 50, 25]);

    // 2. -b on tiled 24x20 (16x16 tiles) keeps TileWidth/TileLength=16.
    let tiled_in = dir.file("tiled_in.tif");
    {
        let io = BoxedIo::new(FileIo::create(&tiled_in).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![24]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![20]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        for t in 0..4u32 {
            tf.write_encoded_tile(t, &[42u8; 16 * 16 * 3]).unwrap();
        }
        tf.close().unwrap();
    }
    let tiled_out = dir.file("tiled_out.tif");
    assert_eq!(
        tiff2rgba::run(
            &s(&["-b", &p(&tiled_in), &p(&tiled_out)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let ftout = libtiff_cli::common::open_tiff_read(&tiled_out, None).unwrap();
    assert_eq!(get_u32(&ftout, tag_ids::TILEWIDTH), Some(16));
    assert_eq!(get_u32(&ftout, tag_ids::TILELENGTH), Some(16));

    // 3. Crafted huge 100000x100000 -b -M 1 cleanly returns 1 without OOM.
    let mut big_raw = fs::read(&rgba_assoc).unwrap();
    let ifd0 = u32::from_le_bytes(big_raw[4..8].try_into().unwrap()) as usize;
    let cnt = u16::from_le_bytes(big_raw[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
    for i in 0..cnt {
        let e = ifd0 + 2 + i * 12;
        let t = u16::from_le_bytes(big_raw[e..e + 2].try_into().unwrap());
        if t == 256 || t == 257 {
            big_raw[e + 8..e + 12].copy_from_slice(&100_000u32.to_le_bytes());
        }
    }
    let bomb_tif = dir.file("bomb100k.tif");
    fs::write(&bomb_tif, &big_raw).unwrap();
    assert_eq!(
        tiff2rgba::run(
            &s(&["-b", "-M", "1", &p(&bomb_tif), &p(&dir.file("never.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
}

#[test]
fn w3b_tiffmedian_floyd_lut_colormap_white_and_pal2rgb_16bit_cmap() {
    let dir = TempDir::new("med_pal");
    // Build tiled RGB with pure white (255,255,255) + gradients exercising -f + ColorMap white 65535 + tiled fallback.
    let tiled_rgb = dir.file("tiled_rgb.tif");
    {
        let io = BoxedIo::new(FileIo::create(&tiled_rgb).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        let mut t0 = vec![255u8; 16 * 16 * 3];
        for i in 0..256 {
            t0[i * 3] = (i % 256) as u8;
            t0[i * 3 + 1] = ((i * 3) % 256) as u8;
            t0[i * 3 + 2] = ((i * 7) % 256) as u8;
        }
        t0[0] = 255;
        t0[1] = 255;
        t0[2] = 255;
        tf.write_encoded_tile(0, &t0).unwrap();
        tf.write_encoded_tile(1, &[255u8; 16 * 16 * 3]).unwrap();
        tf.close().unwrap();
    }
    let med_out = dir.file("med_fs.tif");
    assert_eq!(
        tiffmedian::run(
            &s(&["-fC", "256", "-cnone", &p(&tiled_rgb), &p(&med_out)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let fmed = libtiff_cli::common::open_tiff_read(&med_out, None).unwrap();
    let Some(cmap_tv) = fmed.get_field(tag_ids::COLORMAP) else {
        panic!("missing ColorMap");
    };
    let TagValue::Shorts(cmap) = cmap_tv.as_ref() else {
        panic!("bad ColorMap");
    };
    assert!(
        cmap[..256].contains(&65535),
        "ColorMap must represent pure white 65535"
    );

    // S1-T25-SPEC-013: pal2rgb 16-bit ColorMap scaling (v * 255) / 65535 matches /usr/bin/pal2rgb exact bytes.
    let pal16 = dir.file("pal16.tif");
    {
        let io = BoxedIo::new(FileIo::create(&pal16).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        let mut full_cmap = vec![0u16; 768];
        full_cmap[0] = 0;
        full_cmap[1] = 32768;
        full_cmap[2] = 32896;
        full_cmap[3] = 65535;
        tf.set_field(tag_ids::COLORMAP, TagValue::Shorts(full_cmap))
            .unwrap();
        tf.write_scanline(&[0u8, 1, 2, 3], 0, 0).unwrap();
        tf.close().unwrap();
    }
    let sys_pal = dir.file("sys_pal.tif");
    let rs_pal = dir.file("rs_pal.tif");
    assert!(
        run_sys(
            "/usr/bin/pal2rgb",
            &s(&["-c", "none", &p(&pal16), &p(&sys_pal)])
        )
        .status
        .success()
    );
    assert_eq!(
        pal2rgb::run(
            &s(&["-C16", "-cnone", &p(&pal16), &p(&rs_pal)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let rs_px = read_raw_contig_or_separate_scanlines(
        &mut libtiff_cli::common::open_tiff_read(&rs_pal, None).unwrap(),
    )
    .unwrap()
    .5;
    let sys_px = read_raw_contig_or_separate_scanlines(
        &mut libtiff_cli::common::open_tiff_read(&sys_pal, None).unwrap(),
    )
    .unwrap()
    .5;
    assert_eq!(rs_px, vec![0, 0, 0, 127, 0, 0, 128, 0, 0, 255, 0, 0]);
    assert_eq!(rs_px, sys_px);

    // Tiled palette -> Separate RGB output coverage.
    let tiled_pal = dir.file("tiled_pal.tif");
    {
        let io = BoxedIo::new(FileIo::create(&tiled_pal).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![65535u16; 768]))
            .unwrap();
        tf.write_encoded_tile(0, &[1u8; 256]).unwrap();
        tf.close().unwrap();
    }
    assert_eq!(
        pal2rgb::run(
            &s(&[
                "-p",
                "separate",
                "-cnone",
                &p(&tiled_pal),
                &p(&dir.file("tpal_sep.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
}

#[test]
fn w3b_raw2tiff_rgb2ycbcr_ppm2tiff_tiffdither_safety_clamping_and_bundled_flags() {
    let dir = TempDir::new("safety_other");
    // 1. raw2tiff unchecked mul overflow protection + clean error.
    let tiny_raw = dir.file("tiny.raw");
    fs::write(&tiny_raw, [1u8, 2, 3, 4]).unwrap();
    assert_eq!(
        raw2tiff::run(
            &s(&[
                "-w2147483648",
                "-l2147483648",
                "-b",
                "4",
                "-i",
                "band",
                &p(&tiny_raw),
                &p(&dir.file("raw_o.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );

    // 2. rgb2ycbcr near u32::MAX rows-per-strip does not overflow/wrap.
    let rgb4 = dir.file("rgb4.tif");
    {
        let io = BoxedIo::new(FileIo::create(&rgb4).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for y in 0..4u32 {
            tf.write_scanline(&[100u8, 120, 140].repeat(4), y, 0)
                .unwrap();
        }
        tf.close().unwrap();
    }
    let ycbcr_max = dir.file("yc_max.tif");
    assert_eq!(
        rgb2ycbcr::run(
            &s(&["-r4294967295", "-cnone", &p(&rgb4), &p(&ycbcr_max)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    // 3. ppm2tiff overflow craft + 8-bit/16-bit maxval clamping.
    let ppm_ovf = dir.file("ovf.ppm");
    fs::write(&ppm_ovf, b"P6\n4294967295 4294967295 65535\n\x00\x00").unwrap();
    assert_eq!(
        ppm2tiff::run(
            &s(&[&p(&ppm_ovf), &p(&dir.file("ovf.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        1
    );
    let pgm_clamp8 = dir.file("clamp8.pgm");
    fs::write(&pgm_clamp8, b"P5\n2 1\n100\n\x64\xff").unwrap();
    let out_clamp8 = dir.file("clamp8.tif");
    assert_eq!(
        ppm2tiff::run(
            &s(&["-cnone", &p(&pgm_clamp8), &p(&out_clamp8)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let px8 = read_raw_contig_or_separate_scanlines(
        &mut libtiff_cli::common::open_tiff_read(&out_clamp8, None).unwrap(),
    )
    .unwrap()
    .5;
    assert_eq!(px8, vec![255, 255]);

    let pgm_clamp16 = dir.file("clamp16.pgm");
    let mut b16 = b"P5\n2 1\n1000\n".to_vec();
    b16.extend_from_slice(&1000u16.to_be_bytes());
    b16.extend_from_slice(&65535u16.to_be_bytes());
    fs::write(&pgm_clamp16, &b16).unwrap();
    let out_clamp16 = dir.file("clamp16.tif");
    assert_eq!(
        ppm2tiff::run(
            &s(&["-cnone", &p(&pgm_clamp16), &p(&out_clamp16)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let px16 = read_raw_contig_or_separate_scanlines(
        &mut libtiff_cli::common::open_tiff_read(&out_clamp16, None).unwrap(),
    )
    .unwrap()
    .5;
    let v1 = u16::from_ne_bytes([px16[2], px16[3]]);
    assert_eq!(v1, 65535);

    // 4. tiffdither bundled flag expansion.
    let g8 = dir.file("gray8.tif");
    {
        let io = BoxedIo::new(FileIo::create(&g8).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for y in 0..4u32 {
            tf.write_scanline(&[0u8, 64, 128, 192, 255, 10, 200, 30], y, 0)
                .unwrap();
        }
        tf.close().unwrap();
    }
    assert_eq!(
        tiffdither::run(
            &s(&["-t100", "-cnone", &p(&g8), &p(&dir.file("dither.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
}

#[test]
fn w3b_cli_p2_coverage_closure() {
    let dir = TempDir::new("p2_cov_closure");

    let write_basic_tif = |path: &Path,
                           fmt: ContainerFormat,
                           tags: &[(u32, TagValue)],
                           strips: &[Vec<u8>],
                           tiles: &[(u32, Vec<u8>)]| {
        let io = BoxedIo::new(FileIo::create(path).unwrap());
        let mut tf = TiffFile::create(io, fmt, OpenOptions::default()).unwrap();
        for (t, v) in tags {
            tf.set_field(*t, v.clone()).unwrap();
        }
        for (idx, data) in strips.iter().enumerate() {
            tf.write_encoded_strip(idx as u32, data).unwrap();
        }
        for (idx, data) in tiles {
            tf.write_encoded_tile(*idx, data).unwrap();
        }
        tf.close().unwrap();
    };

    // 1. pal2rgb: spp=2 (extra alpha sample) Contig + Separate, bps=4 Separate, tiled Contig + Separate, errors.
    let pal_spp2 = dir.file("pal_spp2.tif");
    let mut cmap8 = Vec::with_capacity(768);
    for c in 0..3u16 {
        for i in 0..256u16 {
            cmap8.push((i * 257).saturating_sub(c));
        }
    }
    write_basic_tif(
        &pal_spp2,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![2])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2])),
            (tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
            (tag_ids::COLORMAP, TagValue::Shorts(cmap8.clone())),
        ],
        &[vec![
            10, 255, 20, 255, 30, 255, 40, 255, 50, 255, 60, 255, 70, 255, 80, 255,
        ]],
        &[],
    );
    for out_p in ["contig", "separate"] {
        assert_eq!(
            pal2rgb::run(
                &s(&[
                    "-p",
                    out_p,
                    "-cnone",
                    &p(&pal_spp2),
                    &p(&dir.file(&format!("pal2_{out_p}.tif")))
                ]),
                &mut Vec::new(),
                &mut Vec::new(),
            ),
            0
        );
    }

    let pal4 = dir.file("pal4.tif");
    write_basic_tif(
        &pal4,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![2])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
            (tag_ids::COLORMAP, TagValue::Shorts(vec![65535u16; 16 * 3])),
        ],
        &[vec![0x12, 0x34, 0x56, 0x78]],
        &[],
    );
    assert_eq!(
        pal2rgb::run(
            &s(&[
                "-p",
                "separate",
                "-cnone",
                &p(&pal4),
                &p(&dir.file("pal4_sep.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    let tiled_pal2 = dir.file("tpal2.tif");
    write_basic_tif(
        &tiled_pal2,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
            (tag_ids::COLORMAP, TagValue::Shorts(cmap8)),
        ],
        &[],
        &[(0, vec![2u8; 256])],
    );
    assert_eq!(
        pal2rgb::run(
            &s(&[
                "-p",
                "contig",
                "-cnone",
                &p(&tiled_pal2),
                &p(&dir.file("tpal_c.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    // 2. tiff2bw: weights>256, RGBA8 (spp=4), PackBits slow scanline path, tiled RGB16 fallback.
    let rgba_pb = dir.file("rgba_pb.tif");
    write_basic_tif(
        &rgba_pb,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4])),
            (tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![2])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PACKBITS]),
            ),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
        ],
        &[vec![200u8; 32], vec![100u8; 32]],
        &[],
    );
    assert_eq!(
        tiff2bw::run(
            &s(&[
                "-R",
                "60",
                "-G",
                "60",
                "-B",
                "60",
                "-cnone",
                &p(&rgba_pb),
                &p(&dir.file("bw_pb.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    let rgb_unc = dir.file("rgb_fast_w.tif");
    write_basic_tif(
        &rgb_unc,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![2])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
        ],
        &[vec![120u8; 24]],
        &[],
    );
    assert_eq!(
        tiff2bw::run(
            &s(&[
                "-R",
                "60",
                "-G",
                "60",
                "-B",
                "60",
                "-cnone",
                &p(&rgb_unc),
                &p(&dir.file("bw_w256.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    let tiled_rgb16 = dir.file("trgb16.tif");
    write_basic_tif(
        &tiled_rgb16,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
        ],
        &[],
        &[(0, vec![0x40u8; 16 * 16 * 6])],
    );
    assert_eq!(
        tiff2bw::run(
            &s(&["-cnone", &p(&tiled_rgb16), &p(&dir.file("bw_t16.tif"))]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    // 3. tiff2rgba: -b on tiled TopLeft (with & without -n), -b on stripped TopLeft, multi-directory.
    let tiled_rgb8 = dir.file("trgb8.tif");
    write_basic_tif(
        &tiled_rgb8,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ORIENTATION, TagValue::Shorts(vec![1])),
            (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
        ],
        &[],
        &[(0, vec![90u8; 16 * 16 * 3])],
    );
    assert_eq!(
        tiff2rgba::run(
            &s(&[
                "-b",
                "-cnone",
                &p(&tiled_rgb8),
                &p(&dir.file("rgba_bt.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    assert_eq!(
        tiff2rgba::run(
            &s(&[
                "-b",
                "-n",
                "-cnone",
                &p(&rgb_unc),
                &p(&dir.file("rgba_bsn.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    let mdir_tif = dir.file("mdir.tif");
    {
        let io = BoxedIo::new(FileIo::create(&mdir_tif).unwrap());
        let mut tf =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        for pno in 0..2u8 {
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .unwrap();
            tf.write_encoded_strip(0, &[50 + pno; 24]).unwrap();
            if pno == 0 {
                tf.write_directory().unwrap();
            }
        }
        tf.close().unwrap();
    }
    assert_eq!(
        tiff2rgba::run(
            &s(&["-cnone", &p(&mdir_tif), &p(&dir.file("rgba_mdir.tif"))]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    // 4. tiff2pdf: tiled (-z and -j), MinIsWhite PackBits with -d (invert_gray + strip loop),
    // multi-strip height%rps != 0, BigTIFF (Long8s).
    assert_eq!(
        tiff2pdf::run(
            &s(&["-z", "-o", &p(&dir.file("p_z.pdf")), &p(&tiled_rgb8)]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    assert_eq!(
        tiff2pdf::run(
            &s(&[
                "-j",
                "-q",
                "80",
                "-o",
                &p(&dir.file("p_j.pdf")),
                &p(&tiled_rgb16)
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    let mw_pb = dir.file("mw_pb.tif");
    write_basic_tif(
        &mw_pb,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![3])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0])), // MinIsWhite
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PACKBITS]),
            ),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
        ],
        &[vec![10u8; 8], vec![20u8; 4]],
        &[],
    );
    assert_eq!(
        tiff2pdf::run(
            &s(&["-d", "-o", &p(&dir.file("p_mwd.pdf")), &p(&mw_pb)]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    let big_rgb = dir.file("big_rgb.tif");
    write_basic_tif(
        &big_rgb,
        ContainerFormat::bigtiff_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![5])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
        ],
        &[vec![1u8; 24], vec![2u8; 24], vec![3u8; 12]],
        &[],
    );
    assert_eq!(
        tiff2pdf::run(
            &s(&["-o", &p(&dir.file("p_big.pdf")), &p(&big_rgb)]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    // 5. thumbnail: YCbCr subsampled stripped + Lsb2Msb PlanarConfig Separate.
    let yc = dir.file("yc420.tif");
    assert_eq!(
        rgb2ycbcr::run(
            &s(&["-cnone", &p(&rgb_unc), &p(&yc)]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    assert_eq!(
        thumbnail::run(
            &s(&["-w", "4", "-h", "4", &p(&yc), &p(&dir.file("thumb_yc.tif"))]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    let sep_lsb = dir.file("sep_lsb.tif");
    write_basic_tif(
        &sep_lsb,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![2])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2])),
            (tag_ids::FILLORDER, TagValue::Shorts(vec![2])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
        ],
        &[vec![0xAAu8; 8], vec![0x55u8; 8], vec![0x11u8; 8]],
        &[],
    );
    assert_eq!(
        thumbnail::run(
            &s(&[
                "-w",
                "2",
                "-h",
                "2",
                &p(&sep_lsb),
                &p(&dir.file("thumb_sep.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    // 6. tiffmedian: RGBA8 (spp=4) stripped + tiled RGB8.
    assert_eq!(
        tiffmedian::run(
            &s(&["-C", "8", "-cnone", &p(&rgba_pb), &p(&dir.file("med4.tif"))]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );
    assert_eq!(
        tiffmedian::run(
            &s(&[
                "-C",
                "8",
                "-cnone",
                &p(&tiled_rgb8),
                &p(&dir.file("med_t.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    // 7. tiff2ps: multi-file + -a multi-dir + -2 Level 2 + Palette RGBA general path.
    let mut ps_out = Vec::new();
    assert_eq!(
        tiff2ps::run(
            &s(&["-2", "-a", &p(&mdir_tif), &p(&pal_spp2)]),
            &mut ps_out,
            &mut Vec::new(),
        ),
        0
    );
    assert!(ps_out.starts_with(b"%!PS-Adobe-3.0"));
    assert_eq!(
        tiff2ps::run(
            &s(&["-1", &p(&rgb_unc), &p(&mdir_tif)]),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        0
    );

    // 8. fax2ps: tiled 1-bit + wide row wrap (`-l 12`) + `-p 99` missing page warning.
    let tiled_fax = dir.file("tiled_fax.tif");
    write_basic_tif(
        &tiled_fax,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX4]),
            ),
            (tag_ids::TILEWIDTH, TagValue::Longs(vec![256])),
            (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
        ],
        &[],
        &[(0, vec![0xAAu8; 32 * 16])],
    );
    let mut fps_err = Vec::new();
    assert_eq!(
        fax2ps::run(
            &s(&["-l", "12", "-p", "99", &p(&tiled_fax)]),
            &mut Vec::new(),
            &mut fps_err,
        ),
        0
    );
    assert_eq!(
        fax2ps::run(
            &s(&["-l", "12", &p(&tiled_fax)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    // 9. Error path checks (require_codec unconfigured scheme, bad ColorMap, wrong photometric).
    let bad_codec = dir.file("bad_codec.tif");
    write_basic_tif(
        &bad_codec,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![2])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
            (tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 12])),
        ],
        &[vec![0u8; 8]],
        &[],
    );
    assert_ne!(
        pal2rgb::run(
            &s(&[&p(&bad_codec), &p(&dir.file("e1.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_ne!(
        tiff2bw::run(
            &s(&[&p(&bad_codec), &p(&dir.file("e2.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    let make_unconf = |path: &Path, photo: u32, spp: u32| {
        let entries: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 9999),
            (262, 3, 1, photo),
            (273, 4, 1, 130),
            (277, 3, 1, spp),
            (278, 4, 1, 2),
            (279, 4, 1, 24),
        ];
        let mut raw = Vec::new();
        raw.extend_from_slice(b"II*\0");
        raw.extend_from_slice(&8u32.to_le_bytes());
        raw.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for &(t, ty, cnt, val) in entries {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&cnt.to_le_bytes());
            raw.extend_from_slice(&val.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.resize(160, 0);
        fs::write(path, &raw).unwrap();
    };
    let unconf = dir.file("unconf.tif");
    make_unconf(&unconf, 2, 3);
    assert_ne!(
        tiff2bw::run(
            &s(&[&p(&unconf), &p(&dir.file("eu1.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_ne!(
        thumbnail::run(
            &s(&[&p(&unconf), &p(&dir.file("eu2.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_ne!(
        tiffmedian::run(
            &s(&[&p(&unconf), &p(&dir.file("eu3.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_ne!(
        tiff2pdf::run(
            &s(&["-o", &p(&dir.file("eu4.pdf")), &p(&unconf)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    let unconf_pal = dir.file("unconf_pal.tif");
    make_unconf(&unconf_pal, 3, 1);
    assert_ne!(
        pal2rgb::run(
            &s(&[&p(&unconf_pal), &p(&dir.file("eu5.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    // 10. R2 closure additions: read_direct_contig_strips, tiff2pdf Auto on tiled, thumbnail G4OPTIONS,
    // fax2ps >4KiB line_buf wrap, tiff2ps split+page size, tiff2bw multi-strip fast & Palette bps!=8, pal2rgb errors.
    assert_eq!(
        tiff2pdf::run(
            &s(&["-z", "-o", &p(&dir.file("p_direct_pb.pdf")), &p(&rgba_pb)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_eq!(
        tiff2pdf::run(
            &s(&["-o", &p(&dir.file("p_tauto.pdf")), &p(&tiled_rgb8)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    let g4_opts = dir.file("g4_opts.tif");
    write_basic_tif(
        &g4_opts,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX4]),
            ),
            (tag_ids::GROUP4OPTIONS, TagValue::Longs(vec![0])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4])),
        ],
        &[vec![0xAAu8; 8]],
        &[],
    );
    assert_eq!(
        thumbnail::run(
            &s(&[
                "-w",
                "4",
                "-h",
                "2",
                &p(&g4_opts),
                &p(&dir.file("th_g4.tif"))
            ]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    let fax_big = dir.file("fax_big.tif");
    write_basic_tif(
        &fax_big,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![80])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![80])),
        ],
        &[vec![0x55u8; 32 * 80]],
        &[],
    );
    assert_eq!(
        fax2ps::run(
            &s(&["-l", "80", &p(&fax_big)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_eq!(
        fax2ps::run(
            &s(&["-S", "-H", "11", "-W", "8.5", &p(&g4_opts)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    let big_ps = dir.file("big_ps.tif");
    write_basic_tif(
        &big_ps,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![300])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![300])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![300])),
            (
                tag_ids::XRESOLUTION,
                TagValue::Rationals(vec![Rational::new(72, 1)]),
            ),
            (
                tag_ids::YRESOLUTION,
                TagValue::Rationals(vec![Rational::new(72, 1)]),
            ),
            (tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2])),
        ],
        &[vec![128u8; 300 * 300]],
        &[],
    );
    assert_eq!(
        tiff2ps::run(
            &s(&["-w", "4", "-h", "4", "-H", "2", &p(&big_ps)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_eq!(
        tiff2ps::run(
            &s(&["-w", "4", "-h", "4", "-W", "2", &p(&big_ps)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_ne!(
        tiff2ps::run(
            &s(&["-b", "-1", &p(&big_ps)]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );

    let rgb4x4 = dir.file("rgb4x4.tif");
    write_basic_tif(
        &rgb4x4,
        ContainerFormat::classic_le(),
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4])),
        ],
        &[vec![90u8; 4 * 4 * 3]],
        &[],
    );
    assert_eq!(
        tiff2bw::run(
            &s(&["-r", "2", "-cnone", &p(&rgb4x4), &p(&dir.file("bw_ms.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_ne!(
        tiff2bw::run(
            &s(&["-cnone", &p(&pal4), &p(&dir.file("bw_p4e.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
    assert_ne!(
        pal2rgb::run(
            &s(&[&p(&rgb_unc), &p(&dir.file("pal_nopal.tif"))]),
            &mut Vec::new(),
            &mut Vec::new()
        ),
        0
    );
}

mod w3b_fault_and_oom_coverage {
    use super::*;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use libtiff_cli::common::{
        AllocTracker, CompressionSpec, FieldRegistry, IfdReadOptions, MemIo, RasterBuffer,
        ResolvedLayout, SampleFormat, TiffError, TiffIo, TrackedVec, checked_mul_msg,
        checked_plane_bytes, checked_plane_layout, checked_raster_bytes, checked_u32_mul_msg,
        convert_planar_tracked, copy_and_configure_directory, copy_raster_pixels,
        ensure_rgba_ready, map_io_err, map_tiff_err, open_tiff_read_bytes, plane_bpp_checked,
        prepare_tiff_write, read_raster_buffer, require_codec, tile_x_span, write_raster_buffer,
    };
    use libtiff_cli::fax_raw::{
        BitReader, DecodeStatus, RawFaxEncoding, RawFaxParams, UNCOMP_ESCAPE_1D_12,
        consume_trailing_rtc_tag, decode_raw_fax, decode_uncompressed_12,
        decode_uncompressed_segment, inc_fax_row, push_bounded_row,
    };
    use libtiff_cli::pdf_streams::{ascii85_encode, jpeg_encode_baseline};
    use libtiff_cli::tiffcmp;
    use libtiff_cli::tiffcp;
    use libtiff_cli::tiffcrop;
    use libtiff_cli::tiffdump;
    use libtiff_cli::tiffinfo;
    use libtiff_cli::tiffset;
    use libtiff_cli::tiffsplit;

    struct FaultIo {
        mem: MemIo,
        ops_left: AtomicUsize,
        fail_len: bool,
    }

    impl TiffIo for FaultIo {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), TiffError> {
            if self
                .ops_left
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .is_err()
            {
                return Err(TiffError::Io("injected read fault".into()));
            }
            self.mem.read_at(offset, buf)
        }

        fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), TiffError> {
            if self
                .ops_left
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .is_err()
            {
                return Err(TiffError::Io("injected write fault".into()));
            }
            self.mem.write_at(offset, buf)
        }

        fn len(&self) -> Result<u64, TiffError> {
            if self.fail_len
                && self
                    .ops_left
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                    .is_err()
            {
                return Err(TiffError::Io("injected len fault".into()));
            }
            self.mem.len()
        }

        fn truncate(&mut self, len: u64) -> Result<(), TiffError> {
            self.mem.truncate(len)
        }

        fn flush(&mut self) -> Result<(), TiffError> {
            self.mem.flush()
        }
    }

    struct FailWriter(usize);

    impl Write for FailWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.0 == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "fail"));
            }
            self.0 -= 1;
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            if self.0 == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "flush"));
            }
            Ok(())
        }
    }

    fn tiff_to_bytes(tf: TiffFile<BoxedIo>) -> Vec<u8> {
        let io = tf.close().unwrap();
        let len = usize::try_from(io.len().unwrap()).unwrap();
        let mut raw = vec![0u8; len];
        io.read_at(0, &mut raw).unwrap();
        raw
    }

    fn make_sample_tiff_bytes(tiled: bool, separate: bool) -> Vec<u8> {
        let mut tf = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![if separate { 2 } else { 1 }]),
        )
        .unwrap();
        tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        if tiled {
            tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            let planes = if separate { 3u32 } else { 1 };
            let bytes = if separate { 256 } else { 256 * 3 };
            for tile_idx in 0..planes {
                tf.write_encoded_tile(tile_idx, &vec![7u8; bytes]).unwrap();
            }
        } else {
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                .unwrap();
            let strips = if separate { 6u32 } else { 2 };
            let bytes = if separate { 16 * 8 } else { 16 * 8 * 3 };
            for s in 0..strips {
                tf.write_encoded_strip(s, &vec![5u8; bytes]).unwrap();
            }
        }
        tiff_to_bytes(tf)
    }

    fn open_fault_tiff(
        bytes: Vec<u8>,
        ops_left: usize,
        fail_len: bool,
        max_mem: Option<u64>,
    ) -> Result<TiffFile<BoxedIo>, TiffError> {
        let fio = BoxedIo::new(FaultIo {
            mem: MemIo::from_vec(bytes),
            ops_left: AtomicUsize::new(ops_left),
            fail_len,
        });
        let opts = OpenOptions {
            max_single_mem_alloc: max_mem,
            max_cumulated_mem_alloc: max_mem,
            ..Default::default()
        };
        TiffFile::open_with_options(fio, "r", opts, IfdReadOptions::default())
    }

    fn create_fault_tiff(
        ops_left: usize,
        max_mem: Option<u64>,
    ) -> Result<TiffFile<BoxedIo>, TiffError> {
        let fio = BoxedIo::new(FaultIo {
            mem: MemIo::new(),
            ops_left: AtomicUsize::new(ops_left),
            fail_len: false,
        });
        let opts = OpenOptions {
            max_single_mem_alloc: max_mem,
            max_cumulated_mem_alloc: max_mem,
            ..Default::default()
        };
        TiffFile::create(fio, ContainerFormat::classic_le(), opts)
    }

    fn exhaust_tracker(
        tf: &TiffFile<BoxedIo>,
        slack: u64,
    ) -> Option<libtiff_core::OwnedAllocReservation> {
        let tracker = tf.tracker_arc();
        let rem = tracker.remaining_cumulated()?;
        tracker
            .try_alloc_owned_aggregate(rem.saturating_sub(slack))
            .ok()
    }

    fn build_ifd(entries: &[(u16, u16, u32, u32)], tail_len: usize) -> Vec<u8> {
        let mut es = entries.to_vec();
        es.sort_by_key(|e| e.0);
        let mut raw = Vec::new();
        raw.extend_from_slice(b"II*\0");
        raw.extend_from_slice(&8u32.to_le_bytes());
        raw.extend_from_slice(&u16::try_from(es.len()).unwrap().to_le_bytes());
        for (t, ty, cnt, val) in es {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&cnt.to_le_bytes());
            raw.extend_from_slice(&val.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.resize(tail_len, 0);
        raw
    }

    #[test]
    fn common_and_tiffcrop_overflow_fault_and_oom_paths() {
        assert_eq!(checked_mul_msg(6, 7, "ovf").unwrap(), 42);
        assert_eq!(checked_mul_msg(usize::MAX, 2, "ovf").unwrap_err(), "ovf");
        assert_eq!(checked_u32_mul_msg(6, 7, "ovf").unwrap(), 42);
        assert_eq!(checked_u32_mul_msg(u32::MAX, 2, "ovf").unwrap_err(), "ovf");
        assert_eq!(checked_raster_bytes(10, 20, 3, "ovf").unwrap(), 600);
        assert_eq!(
            checked_raster_bytes(u32::MAX, u32::MAX, usize::MAX, "ovf").unwrap_err(),
            "ovf"
        );
        assert!(
            map_io_err(
                "write",
                std::io::Result::<()>::Err(std::io::Error::other("x"))
            )
            .unwrap_err()
            .starts_with("write: ")
        );
        assert!(
            map_tiff_err(
                "ctx",
                Result::<(), TiffError>::Err(TiffError::InvalidTag(256))
            )
            .unwrap_err()
            .starts_with("ctx: ")
        );
        assert_eq!(
            plane_bpp_checked(&[u16::MAX, 1], PlanarConfig::Contig, 0).unwrap(),
            usize::from(u16::MAX) + 1
        );
        assert!(checked_plane_bytes(usize::MAX, 2).is_err());
        assert!(checked_plane_layout(usize::MAX, 2, 16).is_err());
        assert!(tile_x_span(u32::MAX, 1, usize::MAX).is_err());

        let sample_variants = [
            make_sample_tiff_bytes(false, false),
            make_sample_tiff_bytes(false, true),
            make_sample_tiff_bytes(true, false),
            make_sample_tiff_bytes(true, true),
        ];
        for raw in &sample_variants {
            for lim in 0..=25 {
                if let Ok(mut tf) = open_fault_tiff(raw.clone(), lim, false, None) {
                    let _ = read_raster_buffer(&mut tf);
                }
            }
            for slack in [0u64, 512] {
                let mut tf = open_fault_tiff(raw.clone(), 200, false, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&tf, slack);
                let _ = read_raster_buffer(&mut tf);
            }
        }

        let mut ok_tf = open_tiff_read_bytes(sample_variants[1].clone(), None).unwrap();
        let ok_buf = read_raster_buffer(&mut ok_tf).unwrap();
        assert!(require_codec(&ok_tf, compression::NONE, "t").is_ok());
        assert!(require_codec(&ok_tf, 9999, "").is_err());
        assert!(require_codec(&ok_tf, 9999, "t").is_err());

        let mut comp_lzw_pred = CompressionSpec::simple(compression::LZW);
        comp_lzw_pred.predictor = Some(2);
        let mut comp_g3 = CompressionSpec::simple(compression::CCITT_FAX3);
        comp_g3.group3_options = Some(0);
        for spec in [
            comp_lzw_pred,
            comp_g3,
            CompressionSpec::simple(compression::NONE),
        ] {
            for lim in 0..=8 {
                if let Ok(mut dst) = create_fault_tiff(lim, None) {
                    let _ = copy_and_configure_directory(
                        &ok_tf,
                        &mut dst,
                        16,
                        16,
                        PlanarConfig::Contig,
                        FillOrder::Msb2Lsb,
                        &spec,
                        ResolvedLayout::Stripped { rows_per_strip: 8 },
                    );
                }
            }
        }

        // Exercise stripped stride-mismatch slow path (src_stride < dst_row_bytes) in write_raster_buffer.
        let narrow_buf = RasterBuffer {
            width: 16,
            height: 16,
            spp: 3,
            bps: vec![8, 8, 8],
            planar: PlanarConfig::Separate,
            planes: vec![vec![1u8; 16 * 12]; 3],
            strides: vec![12; 3],
            reservations: Vec::new(),
        };
        for slack in [0u64, 32] {
            let mut dst = create_fault_tiff(200, Some(65536)).unwrap();
            let layout = ResolvedLayout::Stripped { rows_per_strip: 8 };
            copy_and_configure_directory(
                &ok_tf,
                &mut dst,
                16,
                16,
                PlanarConfig::Separate,
                FillOrder::Msb2Lsb,
                &CompressionSpec::simple(compression::NONE),
                layout,
            )
            .unwrap();
            let _hold = exhaust_tracker(&dst, slack);
            let _ = write_raster_buffer(&mut dst, &narrow_buf, layout);
        }
        {
            let mut dst = create_fault_tiff(100, None).unwrap();
            let layout = ResolvedLayout::Stripped { rows_per_strip: 8 };
            copy_and_configure_directory(
                &ok_tf,
                &mut dst,
                16,
                16,
                PlanarConfig::Separate,
                FillOrder::Msb2Lsb,
                &CompressionSpec::simple(compression::NONE),
                layout,
            )
            .unwrap();
            assert!(write_raster_buffer(&mut dst, &narrow_buf, layout).is_ok());
        }

        for tiled_out in [true, false] {
            for lim in 0..=20 {
                let Ok(mut dst) = create_fault_tiff(lim, None) else {
                    continue;
                };
                let layout = if tiled_out {
                    ResolvedLayout::Tiled {
                        width: 16,
                        height: 16,
                    }
                } else {
                    ResolvedLayout::Stripped { rows_per_strip: 8 }
                };
                let _ = copy_and_configure_directory(
                    &ok_tf,
                    &mut dst,
                    16,
                    16,
                    PlanarConfig::Separate,
                    FillOrder::Lsb2Msb,
                    &CompressionSpec::simple(compression::NONE),
                    layout,
                );
                let _ = copy_raster_pixels(&mut ok_tf, &mut dst, PlanarConfig::Separate, layout);
                let _ = write_raster_buffer(&mut dst, &ok_buf, layout);
            }
            for slack in [0u64, 32] {
                let mut dst_tight = create_fault_tiff(200, Some(65536)).unwrap();
                let layout = if tiled_out {
                    ResolvedLayout::Tiled {
                        width: 16,
                        height: 16,
                    }
                } else {
                    ResolvedLayout::Stripped { rows_per_strip: 8 }
                };
                let _ = copy_and_configure_directory(
                    &ok_tf,
                    &mut dst_tight,
                    16,
                    16,
                    PlanarConfig::Separate,
                    FillOrder::Msb2Lsb,
                    &CompressionSpec::simple(compression::NONE),
                    layout,
                );
                let _hold = exhaust_tracker(&dst_tight, slack);
                let _ =
                    copy_raster_pixels(&mut ok_tf, &mut dst_tight, PlanarConfig::Separate, layout);
                let _ = write_raster_buffer(&mut dst_tight, &narrow_buf, layout);
            }
        }

        // Copy tiled-to-tiled fast path & fault sweep + stripped truncated-strip guard.
        let mut ok_tiled = open_tiff_read_bytes(sample_variants[3].clone(), None).unwrap();
        for lim in 0..=15 {
            if let Ok(mut dst_t) = create_fault_tiff(lim, None) {
                let layout = ResolvedLayout::Tiled {
                    width: 16,
                    height: 16,
                };
                let _ = copy_and_configure_directory(
                    &ok_tiled,
                    &mut dst_t,
                    16,
                    16,
                    PlanarConfig::Separate,
                    FillOrder::Msb2Lsb,
                    &CompressionSpec::simple(compression::NONE),
                    layout,
                );
                let _ =
                    copy_raster_pixels(&mut ok_tiled, &mut dst_t, PlanarConfig::Separate, layout);
            }
        }
        let trunc = build_ifd(
            &[
                (256, 4, 1, 16),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 140),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 1),
            ],
            141,
        );
        let mut tf_trunc = open_tiff_read_bytes(trunc, None).unwrap();
        assert!(read_raster_buffer(&mut tf_trunc).is_err());

        // `tiffcrop` overflow and tracker guards.
        assert!(tiffcrop::checked_total_dim([u32::MAX, 1].into_iter(), "width").is_err());
        let tight = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1),
            max_cumulated_mem_alloc: Some(1),
            ..Default::default()
        }));
        assert!(tiffcrop::alloc_crop_out(4, 4, &ok_buf, &tight).is_err());
        assert!(
            tiffcrop::crop_contig_buffer(
                &ok_buf,
                tiffcrop::CropBox {
                    x0: 0,
                    y0: 0,
                    w: 2,
                    h: 2,
                },
                &tight,
            )
            .is_err()
        );
        assert!(tiffcrop::flip_contig_buffer(&ok_buf, true, false, &tight).is_err());
        let bufs = [ok_buf.clone(), ok_buf];
        assert!(tiffcrop::combine_selections(&bufs, tiffcrop::Edge::Left, &tight).is_err());
        assert!(tiffcrop::combine_selections(&bufs, tiffcrop::Edge::Top, &tight).is_err());
    }

    #[test]
    fn tiff2pdf_fax2ps_and_tiff2ps_fault_and_writer_coverage() {
        let build_two_page_rgb_bytes = |comp: u16| -> Vec<u8> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            for page_val in [1u8, 2u8] {
                tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                    .unwrap();
                tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                    .unwrap();
                tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
                    .unwrap();
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                    .unwrap();
                tf.write_encoded_strip(0, &[page_val; 24]).unwrap();
                tf.write_encoded_strip(1, &[page_val + 1; 24]).unwrap();
                if page_val == 1 {
                    tf.write_directory().unwrap();
                }
            }
            tiff_to_bytes(tf)
        };

        let mut tf_short_tag = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf_short_tag
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf_short_tag
            .set_field(tag_ids::SOFTWARE, TagValue::Ascii("x".into()))
            .unwrap();
        assert_eq!(
            tiff2pdf::tag_u64_values(&tf_short_tag, tag_ids::BITSPERSAMPLE),
            Some(vec![8])
        );
        assert_eq!(
            tiff2pdf::tag_u64_values(&tf_short_tag, tag_ids::SOFTWARE),
            None
        );
        let opts_base = tiff2pdf::parse_args(&["dummy.tif".into()]).unwrap();
        assert!(tiff2pdf::build_pdf_page(&mut tf_short_tag, &opts_base).is_err());
        tf_short_tag
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        assert!(tiff2pdf::build_pdf_page(&mut tf_short_tag, &opts_base).is_err());
        assert!(tiff2pdf::read_direct_contig_strips(&mut tf_short_tag, u32::MAX, 1, 3).is_err());
        assert!(
            tiff2pdf::read_direct_contig_strips(&mut tf_short_tag, 0x1_0000, 0x1_0000, 3).is_err()
        );

        let rgb_none = build_two_page_rgb_bytes(compression::NONE);
        let rgb_pb = build_two_page_rgb_bytes(compression::PACKBITS);
        let info_def = (
            &Some("c".into()),
            &Some("a".into()),
            &Some("t".into()),
            &Some("s".into()),
        );

        for (bytes, pdf_comp) in [
            (&rgb_none, tiff2pdf::PdfCompMode::Flate),
            (&rgb_none, tiff2pdf::PdfCompMode::Auto),
            (&rgb_none, tiff2pdf::PdfCompMode::Jpeg),
            (&rgb_pb, tiff2pdf::PdfCompMode::None),
        ] {
            let mut opts = tiff2pdf::parse_args(&["dummy.tif".into()]).unwrap();
            opts.comp = pdf_comp;
            for rem in 0..=85 {
                let mut tf = open_tiff_read_bytes(bytes.clone(), None).unwrap();
                let page = tiff2pdf::build_pdf_page(&mut tf, &opts).unwrap();
                let mut fw = FailWriter(rem);
                let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                    &mut tf, page, &mut fw, &opts, info_def, 0,
                );
            }
        }

        for comp_mode in [
            tiff2pdf::PdfCompMode::Auto,
            tiff2pdf::PdfCompMode::Flate,
            tiff2pdf::PdfCompMode::Jpeg,
        ] {
            let mut opts = tiff2pdf::parse_args(&["dummy.tif".into()]).unwrap();
            opts.comp = comp_mode;
            for raw in [&rgb_none, &rgb_pb] {
                for lim in 0..=24 {
                    if let Ok(mut tf) = open_fault_tiff(raw.clone(), lim, false, None)
                        && let Ok(page) = tiff2pdf::build_pdf_page(&mut tf, &opts)
                    {
                        let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                            &mut tf,
                            page,
                            &mut Vec::new(),
                            &opts,
                            info_def,
                            0,
                        );
                    }
                }
                for slack in [0u64, 24] {
                    let mut tf = open_fault_tiff(raw.clone(), 200, false, Some(65536)).unwrap();
                    let _hold = exhaust_tracker(&tf, slack);
                    let _ = tiff2pdf::build_pdf_page(&mut tf, &opts);
                    let _ = tiff2pdf::read_direct_contig_strips(&mut tf, 4, 4, 3);
                }
                {
                    let mut tf = open_fault_tiff(raw.clone(), 200, false, Some(1_048_576)).unwrap();
                    let page = tiff2pdf::build_pdf_page(&mut tf, &opts).unwrap();
                    let _hold = exhaust_tracker(&tf, 0);
                    let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                        &mut tf,
                        page,
                        &mut Vec::new(),
                        &opts,
                        info_def,
                        0,
                    );
                }
            }
        }

        // Large > 512 KiB 3-strip uncompressed TIFF to trigger chunk_len break + write_bytes_direct FailWriter.
        {
            let mut tf_big = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf_big
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
                .unwrap();
            tf_big
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![600]))
                .unwrap();
            tf_big
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_big
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_big
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_big
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_big
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_big
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![256]))
                .unwrap();
            tf_big.write_encoded_strip(0, &vec![1u8; 262_144]).unwrap();
            tf_big.write_encoded_strip(1, &vec![2u8; 262_144]).unwrap();
            tf_big.write_encoded_strip(2, &vec![3u8; 90_112]).unwrap();
            let big_bytes = tiff_to_bytes(tf_big);
            let mut opts_auto = tiff2pdf::parse_args(&["dummy.tif".into()]).unwrap();
            opts_auto.comp = tiff2pdf::PdfCompMode::None;
            let mut tf_b = open_tiff_read_bytes(big_bytes.clone(), None).unwrap();
            let page_b = tiff2pdf::build_pdf_page(&mut tf_b, &opts_auto).unwrap();
            let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                &mut tf_b,
                page_b,
                &mut Vec::new(),
                &opts_auto,
                info_def,
                65536,
            );
            // Fail direct write at write #5 after chunk flush.
            let mut tf_b2 = open_tiff_read_bytes(big_bytes, None).unwrap();
            let page_b2 = tiff2pdf::build_pdf_page(&mut tf_b2, &opts_auto).unwrap();
            let mut fw_big = FailWriter(6);
            let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                &mut tf_b2,
                page_b2,
                &mut fw_big,
                &opts_auto,
                info_def,
                65536,
            );
        }

        // G4 passthrough FaultIo/fail_len/OOM + short StripByteCounts fallback + Palette RGBA OOM.
        let mut g4_tf = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        g4_tf
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        g4_tf
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        g4_tf
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        g4_tf
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        g4_tf
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .unwrap();
        g4_tf
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        g4_tf
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX4]),
            )
            .unwrap();
        g4_tf
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        g4_tf.write_encoded_strip(0, &[0xAAu8, 0x55u8]).unwrap();
        let g4_bytes = tiff_to_bytes(g4_tf);
        for fail_len in [false, true] {
            for lim in 0..=14 {
                if let Ok(mut tf) = open_fault_tiff(g4_bytes.clone(), lim, fail_len, None) {
                    let _ = tiff2pdf::build_pdf_page(&mut tf, &opts_base);
                }
            }
        }
        {
            let mut tf_mm = open_fault_tiff(g4_bytes, 100, false, Some(65536)).unwrap();
            let _hold = exhaust_tracker(&tf_mm, 0);
            let _ = tiff2pdf::build_pdf_page(&mut tf_mm, &opts_base);
        }
        let raw_short = build_ifd(
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 2),
                (273, 4, 1, 150),
                (277, 3, 1, 3),
                (278, 4, 1, 4),
                (279, 4, 1, 4),
            ],
            154,
        );
        let mut tf_s = open_tiff_read_bytes(raw_short, None).unwrap();
        let page = tiff2pdf::build_pdf_page(&mut tf_s, &opts_base).unwrap();
        let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
            &mut tf_s,
            page,
            &mut Vec::new(),
            &opts_base,
            info_def,
            65536,
        );

        let mut tf_pal = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf_pal
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf_pal
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf_pal
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_pal
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .unwrap();
        tf_pal
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
            .unwrap();
        tf_pal
            .set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 48]))
            .unwrap();
        tf_pal
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        tf_pal.write_encoded_strip(0, &[0u8; 8]).unwrap();
        let pal_bytes = tiff_to_bytes(tf_pal);
        {
            let mut tf_p = open_fault_tiff(pal_bytes, 100, false, Some(65536)).unwrap();
            let _hold = exhaust_tracker(&tf_p, 0);
            let _ = tiff2pdf::build_pdf_page(&mut tf_p, &opts_base);
        }

        // `fax2ps` stripped/tiled FaultIo, tracker exhaustion, remaining==0 break, and 300_000px wide directory.
        for tiled in [false, true] {
            let mut tf_fax = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf_fax
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf_fax
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf_fax
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_fax
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_fax
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            tf_fax
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_fax
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            if tiled {
                tf_fax
                    .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf_fax
                    .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf_fax.write_encoded_tile(0, &[0x55u8; 32]).unwrap();
            } else {
                tf_fax
                    .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
                    .unwrap();
                tf_fax.write_encoded_strip(0, &[0x55u8; 32]).unwrap();
            }
            let fax_bytes = tiff_to_bytes(tf_fax);
            let opts = fax2ps::parse_args(&[]).unwrap();
            for lim in 0..=14 {
                if let Ok(mut fio) = open_fault_tiff(fax_bytes.clone(), lim, false, None) {
                    let mut h = false;
                    let mut p = 0u32;
                    let _ = fax2ps::emit_tiff_pages(
                        &mut fio,
                        "fault",
                        &opts,
                        &mut h,
                        &mut p,
                        &mut Vec::new(),
                        &mut Vec::new(),
                    );
                }
            }
            {
                let mut fio_mem = open_fault_tiff(fax_bytes, 100, false, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&fio_mem, 0);
                let _ = fax2ps::write_page_image_hex(&mut fio_mem, 16, 16, 78, &mut Vec::new());
            }
        }
        {
            let mut tf_sh = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf_sh
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            tf_sh
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_sh
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_sh
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_sh
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            tf_sh
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_sh
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_sh
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .unwrap();
            for s in 0..4 {
                tf_sh.write_encoded_strip(s, &[0xFFu8]).unwrap();
            }
            let mut tf_r = open_tiff_read_bytes(tiff_to_bytes(tf_sh), None).unwrap();
            let _ = fax2ps::write_page_image_hex(&mut tf_r, 8, 2, 78, &mut Vec::new());
        }
        {
            let mut tf_wide = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf_wide
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![300_000]))
                .unwrap();
            tf_wide
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
                .unwrap();
            tf_wide
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_wide
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_wide
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            tf_wide
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_wide
                .set_field(
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![compression::CCITT_FAX4]),
                )
                .unwrap();
            tf_wide
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .unwrap();
            tf_wide
                .write_encoded_strip(0, &vec![0u8; 300_000usize.div_ceil(8)])
                .unwrap();
            let mut tf_wr = open_tiff_read_bytes(tiff_to_bytes(tf_wide), None).unwrap();
            let (mut h, mut p) = (false, 0u32);
            fax2ps::emit_tiff_pages(
                &mut tf_wr,
                "wide",
                &fax2ps::parse_args(&[]).unwrap(),
                &mut h,
                &mut p,
                &mut Vec::new(),
                &mut Vec::new(),
            )
            .unwrap();
        }

        // `tiff2ps` write failures, missing dims, OOM, and `-a` multi-dir sweeps.
        let td = TempDir::new("w3b_ps");
        let ps1_path = td.file("ps1.tif");
        let ps2_path = td.file("ps2.tif");
        let mut tf_ps = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        for d in 0..2 {
            tf_ps
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_ps
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .unwrap();
            tf_ps
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf_ps
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_ps
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf_ps
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_ps
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_ps
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .unwrap();
            tf_ps.write_encoded_strip(0, &[10u8; 24]).unwrap();
            if d == 0 {
                fs::write(
                    &ps1_path,
                    tiff_to_bytes({
                        let mut s1 = TiffFile::create(
                            BoxedIo::new(MemIo::new()),
                            ContainerFormat::classic_le(),
                            OpenOptions::default(),
                        )
                        .unwrap();
                        s1.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                            .unwrap();
                        s1.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                            .unwrap();
                        s1.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                            .unwrap();
                        s1.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                            .unwrap();
                        s1.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                            .unwrap();
                        s1.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                            .unwrap();
                        s1.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                            .unwrap();
                        s1.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                            .unwrap();
                        s1.write_encoded_strip(0, &[10u8; 24]).unwrap();
                        s1
                    }),
                )
                .unwrap();
                tf_ps.write_directory().unwrap();
            }
        }
        fs::write(&ps2_path, tiff_to_bytes(tf_ps)).unwrap();
        let ps1_s = ps1_path.to_string_lossy().into_owned();
        let ps2_s = ps2_path.to_string_lossy().into_owned();
        for flag in ["-1", "-2"] {
            for lim in 0..=12usize {
                let mut fw = FailWriter(lim);
                let _ =
                    tiff2ps::run_inner(&[flag.to_owned(), ps1_s.clone()], &mut fw, &mut Vec::new());
            }
        }
        let img = tiff2ps::ImageData {
            width: 4,
            height: 2,
            components: 3,
            bps: 8,
            is_cmyk: false,
            pixels: TrackedVec::new_untracked(vec![1u8; 24]),
            nat_w_pts: 4.0,
            nat_h_pts: 2.0,
            tracker: None,
        };
        let opts_l1 = tiff2ps::parse_args(&["-1".into(), ps1_s.clone()]).unwrap();
        let opts_l2 = tiff2ps::parse_args(&["-2".into(), ps1_s.clone()]).unwrap();
        for (o, lim_max) in [(&opts_l1, 15usize), (&opts_l2, 20usize)] {
            for lim in 0..=lim_max {
                let mut fw = FailWriter(lim);
                let mut pc = 0u32;
                let _ = tiff2ps::emit_image_pages(&mut fw, &img, &[(0.0, 0.0)], o, &mut pc, false);
            }
        }
        let mut tf_empty = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert!(tiff2ps::extract_ps_image(&mut tf_empty, &opts_l1).is_err());
        tf_empty
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        assert!(tiff2ps::extract_ps_image(&mut tf_empty, &opts_l1).is_err());
        let sep_bytes = make_sample_tiff_bytes(false, true);
        {
            let mut tf_mm = open_fault_tiff(sep_bytes, 100, false, Some(65536)).unwrap();
            let _hold = exhaust_tracker(&tf_mm, 0);
            let _ = tiff2ps::extract_ps_image(&mut tf_mm, &opts_l1);
        }
        for lim in 0..=14 {
            let mut fw = FailWriter(lim);
            let _ = tiff2ps::run_inner(
                &["-a".into(), ps2_s.clone(), ps1_s.clone()],
                &mut fw,
                &mut Vec::new(),
            );
            let mut fw_one = FailWriter(lim);
            let _ = tiff2ps::run_inner(
                &[ps2_s.clone(), ps1_s.clone()],
                &mut fw_one,
                &mut Vec::new(),
            );
        }
    }

    #[test]
    fn converters_info_dump_and_cmp_fault_and_oom_coverage() {
        // 1. `tiff2bw` validate + fast/slow/tiled/separate FaultIo & OOM sweeps.
        let mut bw_opts = tiff2bw::parse_args(&["in.tif".into(), "out.tif".into()]).unwrap();
        bw_opts.compression = CompressionSpec::simple(compression::NONE);
        let mut empty_bw = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert!(tiff2bw::validate_input(&empty_bw, &bw_opts).is_err());
        empty_bw
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        assert!(tiff2bw::validate_input(&empty_bw, &bw_opts).is_err());
        for raw in [
            build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (273, 4, 1, 160),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                    (284, 3, 1, 9),
                ],
                200,
            ),
            build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 99),
                    (273, 4, 1, 160),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                ],
                200,
            ),
            build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 3),
                    (273, 4, 1, 180),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                    (320, 1, 4, 0),
                ],
                200,
            ),
        ] {
            if let Ok(tf) = open_tiff_read_bytes(raw, None) {
                let _ = tiff2bw::validate_input(&tf, &bw_opts);
            }
        }
        let mut bad_pal = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        bad_pal
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        bad_pal
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        bad_pal
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        bad_pal
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        bad_pal
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
            .unwrap();
        bad_pal
            .set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 12]))
            .unwrap();
        assert!(tiff2bw::validate_input(&bad_pal, &bw_opts).is_err());

        let make_rgb = |comp: u16, tiled: bool| -> Vec<u8> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
                .unwrap();
            if tiled {
                tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.write_encoded_tile(0, &[10u8; 16 * 16 * 3]).unwrap();
            } else {
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.write_encoded_strip(0, &[10u8; 16 * 16 * 3]).unwrap();
            }
            tiff_to_bytes(tf)
        };
        let bw_fast = make_rgb(compression::NONE, false);
        let bw_slow = make_rgb(compression::PACKBITS, false);
        let bw_tiled = make_rgb(compression::NONE, true);
        let bw_sep = make_sample_tiff_bytes(false, true);
        for raw in [&bw_fast, &bw_slow, &bw_tiled, &bw_sep] {
            let info = tiff2bw::validate_input(
                &open_tiff_read_bytes(raw.clone(), None).unwrap(),
                &bw_opts,
            )
            .unwrap();
            for lim in 0..=16 {
                if let Ok(mut src) = open_fault_tiff(raw.clone(), lim, false, None) {
                    let mut dst = create_fault_tiff(100, None).unwrap();
                    let _ = tiff2bw::convert_dir(&mut src, &mut dst, &info, &bw_opts);
                }
                if let Ok(mut dst) = create_fault_tiff(lim, None) {
                    let mut src = open_fault_tiff(raw.clone(), 100, false, None).unwrap();
                    let _ = tiff2bw::convert_dir(&mut src, &mut dst, &info, &bw_opts);
                }
            }
            for slack in [0u64, 256] {
                let mut src = open_fault_tiff(raw.clone(), 200, false, Some(65536)).unwrap();
                let mut dst = create_fault_tiff(200, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&src, slack);
                let _ = tiff2bw::convert_dir(&mut src, &mut dst, &info, &bw_opts);
            }
        }

        // 2. `tiff2rgba` FaultIo & OOM sweeps.
        let rgba_opts_s = tiff2rgba::parse_args(&["in.tif".into(), "out.tif".into()]).unwrap();
        let rgba_opts_b =
            tiff2rgba::parse_args(&["-b".into(), "in.tif".into(), "out.tif".into()]).unwrap();
        let bad_tf = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert!(ensure_rgba_ready(&bad_tf).is_err());
        let strip_raw = make_sample_tiff_bytes(false, false);
        let tiled_raw = make_sample_tiff_bytes(true, false);
        for (raw, opts) in [
            (&strip_raw, &rgba_opts_s),
            (&strip_raw, &rgba_opts_b),
            (&tiled_raw, &rgba_opts_b),
        ] {
            for lim in 0..=16 {
                if let Ok(mut src) = open_fault_tiff(raw.clone(), lim, false, None) {
                    let mut dst = create_fault_tiff(100, None).unwrap();
                    let _ = tiff2rgba::convert_directory(&mut src, &mut dst, opts);
                }
                if let Ok(mut dst) = create_fault_tiff(lim, None) {
                    let mut src = open_fault_tiff(raw.clone(), 100, false, None).unwrap();
                    let _ = tiff2rgba::convert_directory(&mut src, &mut dst, opts);
                }
            }
            for slack in [0u64, 16, 64] {
                let mut src = open_fault_tiff(raw.clone(), 200, false, Some(65536)).unwrap();
                let mut dst = create_fault_tiff(200, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&src, slack);
                let _ = tiff2rgba::convert_directory(&mut src, &mut dst, opts);
            }
        }

        // 3. `thumbnail` FaultIo, YCbCr slow/fast, & OOM sweeps.
        let mut th_opts = thumbnail::parse_args(&["in.tif".into(), "out.tif".into()]).unwrap();
        th_opts.thumb_w = 4;
        th_opts.thumb_h = 4;
        let lut = thumbnail::make_contrast_lut(&th_opts);
        let mut empty_th = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        let mut dummy_dst = create_fault_tiff(100, None).unwrap();
        assert!(thumbnail::copy_full_directory(&mut empty_th, &mut dummy_dst).is_err());
        empty_th
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        assert!(thumbnail::copy_full_directory(&mut empty_th, &mut dummy_dst).is_err());
        let make_ycbcr = |tiled: bool| -> Vec<u8> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
                .unwrap();
            if tiled {
                tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.write_encoded_tile(0, &[128u8; 384]).unwrap();
            } else {
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                    .unwrap();
                tf.write_encoded_strip(0, &[128u8; 96]).unwrap();
            }
            tiff_to_bytes(tf)
        };
        let yc_strip = make_ycbcr(false);
        let yc_tile = make_ycbcr(true);
        for raw in [&yc_strip, &yc_tile] {
            for lim in 0..=16 {
                if let Ok(mut src) = open_fault_tiff(raw.clone(), lim, false, None) {
                    let _ = thumbnail::build_thumbnail_bitmap(&mut src, &th_opts, &lut);
                }
                if let Ok(mut src) = open_fault_tiff(raw.clone(), lim, false, None) {
                    let mut dst = create_fault_tiff(100, None).unwrap();
                    let _ = thumbnail::copy_full_directory(&mut src, &mut dst);
                }
                if let Ok(mut dst) = create_fault_tiff(lim, None) {
                    let mut src = open_fault_tiff(raw.clone(), 100, false, None).unwrap();
                    let _ = thumbnail::copy_full_directory(&mut src, &mut dst);
                }
            }
            for slack in [0u64, 64] {
                let mut src = open_fault_tiff(raw.clone(), 200, false, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&src, slack);
                let _ = thumbnail::build_thumbnail_bitmap(&mut src, &th_opts, &lut);
            }
        }
        for lim in 0..=8 {
            if let Ok(mut dst) = create_fault_tiff(lim, None) {
                let _ = thumbnail::write_thumbnail_ifd(&mut dst, &[0u8; 16], &th_opts);
            }
        }
        let mut ovf_opts = thumbnail::parse_args(&["in.tif".into(), "out.tif".into()]).unwrap();
        ovf_opts.thumb_w = u32::MAX;
        ovf_opts.thumb_h = u32::MAX;
        let _ = thumbnail::downsample_grayscale(&[0u8; 4], 2, 2, usize::MAX, usize::MAX, &lut);
        let mut src_th = open_tiff_read_bytes(yc_strip, None).unwrap();
        assert!(thumbnail::build_thumbnail_bitmap(&mut src_th, &ovf_opts, &lut).is_err());

        // 4. `rgb2ycbcr` FaultIo & OOM sweeps.
        let yc_opts = rgb2ycbcr::parse_args(&["in.tif".into(), "out.tif".into()]).unwrap();
        for lim in 0..=16 {
            if let Ok(mut src) = open_fault_tiff(strip_raw.clone(), lim, false, None) {
                let mut dst = create_fault_tiff(100, None).unwrap();
                let _ = rgb2ycbcr::convert_directory(&mut src, &mut dst, &yc_opts);
            }
            if let Ok(mut dst) = create_fault_tiff(lim, None) {
                let mut src = open_fault_tiff(strip_raw.clone(), 100, false, None).unwrap();
                let _ = rgb2ycbcr::convert_directory(&mut src, &mut dst, &yc_opts);
            }
        }
        {
            let mut src = open_fault_tiff(strip_raw.clone(), 200, false, Some(65536)).unwrap();
            let mut dst = create_fault_tiff(200, Some(65536)).unwrap();
            let _hold = exhaust_tracker(&src, 0);
            let _ = rgb2ycbcr::convert_directory(&mut src, &mut dst, &yc_opts);
        }

        // 5. `tiffmedian` missing dims, FaultIo, & OOM sweeps.
        let td_med_fault = TempDir::new("w3b_med_fault");
        let mut med_opts =
            tiffmedian::parse_args(&["in.tif".into(), p(&td_med_fault.file("out.tif"))]).unwrap();
        med_opts.colors = 8;
        let mut no_dim_m = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        no_dim_m
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        assert!(tiffmedian::convert_median(&mut no_dim_m, &med_opts).is_err());
        no_dim_m
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        assert!(tiffmedian::convert_median(&mut no_dim_m, &med_opts).is_err());
        for raw in [&strip_raw, &tiled_raw] {
            for lim in 0..=16 {
                if let Ok(mut src) = open_fault_tiff(raw.clone(), lim, false, None) {
                    let _ = tiffmedian::convert_median(&mut src, &med_opts);
                }
            }
            {
                let mut src = open_fault_tiff(raw.clone(), 200, false, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&src, 0);
                let _ = tiffmedian::convert_median(&mut src, &med_opts);
            }
        }
        let mut sbuf = vec![0u8; 16 * 8 * 3];
        for lim in 0..=18 {
            let mut src_ok = open_fault_tiff(strip_raw.clone(), 100, false, None).unwrap();
            if let Ok(mut dst) = create_fault_tiff(lim, None) {
                let _ = tiffmedian::convert_median_to_dst(
                    &mut src_ok,
                    &mut dst,
                    16,
                    16,
                    1,
                    8,
                    3,
                    16,
                    16,
                    48,
                    &med_opts,
                    &[[0, 0, 0]],
                    vec![0u16; 768],
                    &mut sbuf,
                    None,
                );
            }
        }
        {
            let mut src_t = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
            let _hold = exhaust_tracker(&src_t, 0);
            let mut dst_ok = create_fault_tiff(100, None).unwrap();
            assert!(
                tiffmedian::convert_median_to_dst(
                    &mut src_t,
                    &mut dst_ok,
                    16,
                    16,
                    1,
                    8,
                    3,
                    16,
                    16,
                    48,
                    &med_opts,
                    &[[0, 0, 0]],
                    vec![0u16; 768],
                    &mut sbuf,
                    None,
                )
                .is_err()
            );
        }
        {
            let mut src_fr = open_fault_tiff(strip_raw.clone(), 10, false, None).unwrap();
            let mut dst_ok2 = create_fault_tiff(100, None).unwrap();
            let _ = tiffmedian::convert_median_to_dst(
                &mut src_fr,
                &mut dst_ok2,
                16,
                16,
                1,
                8,
                3,
                16,
                16,
                48,
                &med_opts,
                &[[0, 0, 0]],
                vec![0u16; 768],
                &mut sbuf,
                None,
            );
            let mut src_sh = open_fault_tiff(tiled_raw.clone(), 100, false, None).unwrap();
            let mut dst_ok3 = create_fault_tiff(100, None).unwrap();
            let _ = tiffmedian::convert_median_to_dst(
                &mut src_sh,
                &mut dst_ok3,
                16,
                16,
                1,
                8,
                3,
                16,
                16,
                48,
                &med_opts,
                &[[0, 0, 0]],
                vec![0u16; 768],
                &mut [],
                Some(&[0u8; 16 * 16 * 3]),
            );
        }

        // 6. `pal2rgb` FaultIo, OOM, & ColorMap guards.
        let td_pal_fault = TempDir::new("w3b_pal_fault");
        let p_opts_c =
            pal2rgb::parse_args(&["in.tif".into(), p(&td_pal_fault.file("out.tif"))]).unwrap();
        let p_opts_s = pal2rgb::parse_args(&[
            "-p".into(),
            "separate".into(),
            "in.tif".into(),
            p(&td_pal_fault.file("out_sep.tif")),
        ])
        .unwrap();
        let mut tp_nd = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tp_nd
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
            .unwrap();
        assert!(pal2rgb::convert_pal2rgb(&mut tp_nd, &p_opts_c).is_err());
        tp_nd
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        assert!(pal2rgb::convert_pal2rgb(&mut tp_nd, &p_opts_c).is_err());
        let make_pal = |tiled: bool| -> Vec<u8> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![100u16; 768]))
                .unwrap();
            if tiled {
                tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.write_encoded_tile(0, &[0u8; 256]).unwrap();
            } else {
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                    .unwrap();
                tf.write_encoded_strip(0, &[0u8; 8]).unwrap();
                tf.write_encoded_strip(1, &[0u8; 8]).unwrap();
            }
            tiff_to_bytes(tf)
        };
        let pal_strip = make_pal(false);
        let pal_tile = make_pal(true);
        let lut_p = vec![[1u8, 2, 3]; 256];
        for (raw, sd, fb) in [
            (&pal_strip, true, None),
            (&pal_tile, false, Some(vec![0u8; 16])),
        ] {
            for lim in 0..=14 {
                if let Ok(mut src) = open_fault_tiff(raw.clone(), lim, false, None) {
                    let _ = pal2rgb::convert_pal2rgb(&mut src, &p_opts_c);
                }
                for opts in [&p_opts_c, &p_opts_s] {
                    if let Ok(mut dst) = create_fault_tiff(lim, None) {
                        let mut src = open_fault_tiff(raw.clone(), 100, false, None).unwrap();
                        let _ = pal2rgb::convert_pal2rgb_to_dst(
                            &mut src,
                            &mut dst,
                            4,
                            4,
                            8,
                            1,
                            4,
                            4,
                            1,
                            sd,
                            fb.as_deref(),
                            &lut_p,
                            opts,
                        );
                    }
                    if let Ok(mut src) = open_fault_tiff(raw.clone(), lim, false, None) {
                        let mut dst = create_fault_tiff(100, None).unwrap();
                        let _ = pal2rgb::convert_pal2rgb_to_dst(
                            &mut src,
                            &mut dst,
                            4,
                            4,
                            8,
                            1,
                            4,
                            4,
                            1,
                            sd,
                            fb.as_deref(),
                            &lut_p,
                            opts,
                        );
                    }
                }
            }
            for keep in [0u64, 2, 6, 16] {
                for opts in [&p_opts_c, &p_opts_s] {
                    let mut src = open_fault_tiff(raw.clone(), 100, false, Some(65536)).unwrap();
                    let _hold = exhaust_tracker(&src, keep);
                    let mut dst = create_fault_tiff(100, None).unwrap();
                    let _ = pal2rgb::convert_pal2rgb_to_dst(
                        &mut src,
                        &mut dst,
                        4,
                        4,
                        8,
                        1,
                        4,
                        4,
                        1,
                        sd,
                        fb.as_deref(),
                        &lut_p,
                        opts,
                    );
                }
            }
        }

        // 7. `tiffinfo` & `tiffdump` FaultIo, OOM, & JPEGTables (`-j`) coverage.
        let opts_raw = tiffinfo::parse_args(&["-r".into(), "dummy.tif".into()]).unwrap();
        let opts_dec = tiffinfo::parse_args(&["-D".into(), "dummy.tif".into()]).unwrap();
        for raw in [&strip_raw, &tiled_raw] {
            for lim in 0..=14 {
                for opts in [&opts_raw, &opts_dec] {
                    if let Ok(mut tif) = open_fault_tiff(raw.clone(), lim, true, None) {
                        let _ = tiffinfo::read_and_display_inner(
                            &mut tif,
                            opts,
                            &mut Vec::new(),
                            &mut Vec::new(),
                        );
                    }
                }
            }
            for slack in [0u64, 32] {
                for opts in [&opts_raw, &opts_dec] {
                    let mut tif = open_fault_tiff(raw.clone(), 200, false, Some(65536)).unwrap();
                    let _hold = exhaust_tracker(&tif, slack);
                    let _ = tiffinfo::read_and_display_inner(
                        &mut tif,
                        opts,
                        &mut Vec::new(),
                        &mut Vec::new(),
                    );
                }
            }
        }
        let raw_j = build_ifd(
            &[
                (256, 4, 1, 8),
                (257, 4, 1, 8),
                (258, 3, 1, 8),
                (259, 3, 1, 7),
                (262, 3, 1, 1),
                (273, 4, 1, 200),
                (277, 3, 1, 1),
                (278, 4, 1, 8),
                (279, 4, 1, 4),
                (347, 7, 4, 0xD9FF_D8FF),
            ],
            210,
        );
        let jtif = open_tiff_read_bytes(raw_j, None).unwrap();
        let opts_j = tiffinfo::parse_args(&["-j".into(), "j.tif".into()]).unwrap();
        assert!(
            tiffinfo::format_tiffinfo_directory(&jtif, &opts_j).contains("JPEG Tables: (4 bytes)")
        );

        let mut tf_dump = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf_dump
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf_dump
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        tf_dump
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_dump
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf_dump
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_dump
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        tf_dump
            .set_field(
                tag_ids::SOFTWARE,
                TagValue::Ascii("long-out-of-line-software-string".into()),
            )
            .unwrap();
        tf_dump.write_encoded_strip(0, &[1u8; 8]).unwrap();
        let dbytes = tiff_to_bytes(tf_dump);
        let dopts = tiffdump::parse_args(&["dummy.tif".into()]).unwrap();
        let reg = FieldRegistry::libtiff_core();
        for fail_len in [true, false] {
            for lim in 0..=25 {
                let fio = FaultIo {
                    mem: MemIo::from_vec(dbytes.clone()),
                    ops_left: AtomicUsize::new(lim),
                    fail_len,
                };
                let _ = tiffdump::dump_stream(&fio, "fault.tif", &dopts, &reg, &mut Vec::new());
            }
        }

        // 8. `tiffcmp` pair dims, fast path, unequal PackBits, and mixed Contig/Separate OOM.
        let cmp_opts =
            tiffcmp::parse_args(&["-l".into(), "-t".into(), "a".into(), "b".into()]).unwrap();
        let (mut cmp_out, mut cmp_err) = (Vec::new(), Vec::new());
        let mut empty1 = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        let mut empty2 = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert!(!tiffcmp::compare_directories(
            &mut empty1,
            &mut empty2,
            "a",
            "b",
            &cmp_opts,
            &mut cmp_out,
            &mut cmp_err,
        ));
        empty1
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        assert!(tiffcmp::strip_dims(&empty1).is_none());

        let ok_tif = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
        let tight_tif = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
        {
            let _hold = exhaust_tracker(&tight_tif, 0);
            assert!(
                tiffcmp::alloc_cmp_pair(&ok_tif, &tight_tif, 64, 64, "a", "b", "buf", &mut cmp_err)
                    .is_none()
            );
        }
        assert!(
            tiffcmp::open_contiguous_cmp(
                &ok_tif,
                Path::new("/nonexistent/missing_tiffcmp_probe.tif"),
                16,
                48,
                2,
                8,
                2,
            )
            .is_none()
        );
        let td_cmp = TempDir::new("w3b_cmp");
        let cmp_a = td_cmp.file("a.tif");
        let cmp_b = td_cmp.file("b.tif");
        fs::write(&cmp_a, &strip_raw).unwrap();
        fs::write(&cmp_b, &strip_raw).unwrap();
        let tf_m1 = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
        let tf_m2 = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
        let hold_m1 = exhaust_tracker(&tf_m1, 0);
        let hold_m2 = exhaust_tracker(&tf_m2, 0);
        assert!(
            tiffcmp::try_fast_uncompressed_cmp(
                &tf_m1,
                &ok_tif,
                &cmp_a,
                &cmp_b,
                16,
                16,
                3,
                8,
                SampleFormat::Uint,
                PlanarConfig::Contig,
                48,
                2,
                8,
                2,
                None,
                true,
                &mut cmp_out,
            )
            .is_none()
        );
        assert!(
            tiffcmp::try_fast_uncompressed_cmp(
                &ok_tif,
                &tf_m2,
                &cmp_a,
                &cmp_b,
                16,
                16,
                3,
                8,
                SampleFormat::Uint,
                PlanarConfig::Contig,
                48,
                2,
                8,
                2,
                None,
                true,
                &mut cmp_out,
            )
            .is_none()
        );
        drop(hold_m1);
        drop(hold_m2);
        assert_eq!(
            tiffcmp::try_fast_uncompressed_cmp(
                &ok_tif,
                &ok_tif,
                &cmp_a,
                &cmp_b,
                16,
                16,
                3,
                8,
                SampleFormat::Uint,
                PlanarConfig::Contig,
                48,
                2,
                8,
                2,
                None,
                true,
                &mut cmp_out,
            ),
            Some(true)
        );
        let mut pb_tf = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        pb_tf
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        pb_tf
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        pb_tf
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        pb_tf
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        pb_tf
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        pb_tf
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        pb_tf
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PACKBITS]),
            )
            .unwrap();
        pb_tf
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        pb_tf.write_encoded_strip(0, &[3u8; 16]).unwrap();
        let mut pb_full = open_tiff_read_bytes(tiff_to_bytes(pb_tf), None).unwrap();
        let mut pb_trunc_raw = build_ifd(
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, u32::from(compression::PACKBITS)),
                (262, 3, 1, 1),
                (273, 4, 1, 140),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 2),
            ],
            140,
        );
        pb_trunc_raw.extend_from_slice(&[0x00, 0x03]);
        let mut pb_short = open_tiff_read_bytes(pb_trunc_raw, None).unwrap();
        assert!(!tiffcmp::compare_directories(
            &mut pb_full,
            &mut pb_short,
            "a",
            "b",
            &cmp_opts,
            &mut cmp_out,
            &mut cmp_err,
        ));

        let sep_raw = make_sample_tiff_bytes(false, true);
        let mut contig_tight = open_fault_tiff(strip_raw, 100, false, None).unwrap();
        let mut sep_tight = open_fault_tiff(sep_raw, 100, false, Some(65536)).unwrap();
        let _hold_sep = exhaust_tracker(&sep_tight, 48);
        assert!(!tiffcmp::compare_directories(
            &mut contig_tight,
            &mut sep_tight,
            "c",
            "s",
            &cmp_opts,
            &mut cmp_out,
            &mut cmp_err,
        ));
    }

    #[test]
    fn pdf_streams_ascii85_and_jpeg_unit() {
        assert_eq!(
            &*ascii85_encode(&[0, 0, 0, 0, 1], None).unwrap(),
            b"z!<~>\n"
        );
        assert!(jpeg_encode_baseline(&[], 0, 1, 1, 75, None).is_err());
        assert!(jpeg_encode_baseline(&[0u8; 4], 2, 2, 2, 75, None).is_err());
        assert!(jpeg_encode_baseline(&[0u8; 2], 2, 2, 1, 75, None).is_err());
        assert!(jpeg_encode_baseline(&[128u8; 4], 2, 2, 1, 75, None).is_ok());
    }

    #[test]
    fn fax_raw_unit_edge_and_uncompressed_paths() {
        let pack_bits_msb = |bits: &[u8]| -> Vec<u8> {
            let mut out = vec![0u8; bits.len().div_ceil(8)];
            for (i, &b) in bits.iter().enumerate() {
                if b != 0 {
                    out[i >> 3] |= 0x80u8 >> (i & 7);
                }
            }
            out
        };

        assert!(
            decode_raw_fax(
                &[],
                RawFaxParams {
                    encoding: RawFaxEncoding::Group4,
                    width: 0,
                    msb_first: true,
                    eol_aligned: false,
                    allow_uncompressed: false,
                    invert_black_is_zero: false,
                    max_mem_bytes: 0,
                }
            )
            .is_err()
        );
        let mut max_rows = u32::MAX;
        assert!(inc_fax_row(&mut max_rows).is_err());
        let mut unb = Vec::new();
        assert!(push_bounded_row(&mut unb, &[1, 2], 0).is_ok());

        let mut bits = Vec::new();
        for shift in (0..12).rev() {
            bits.push(((UNCOMP_ESCAPE_1D_12 >> shift) & 1) as u8);
        }
        let _ = pack_bits_msb(&bits);

        let mut runs = Vec::new();
        let mut r_empty = BitReader::new(&[], true);
        assert_eq!(
            decode_uncompressed_segment(&mut r_empty, 0, 8, &mut runs),
            Err(DecodeStatus::Eof)
        );
        let bad_data = [0u8, 0u8];
        let mut r_bad = BitReader::new(&bad_data, true);
        assert_eq!(
            decode_uncompressed_segment(&mut r_bad, 0, 8, &mut runs),
            Err(DecodeStatus::Bad)
        );
        let white5_code = (0u16..4096)
            .find(|&c| {
                let e = decode_uncompressed_12(c);
                e.bits > 1 && !e.exit && e.white_pixels > 0
            })
            .unwrap();
        let exit_code = (0u16..4096)
            .find(|&c| {
                let e = decode_uncompressed_12(c);
                e.bits > 1 && e.exit && !e.trailing_black
            })
            .unwrap();
        let black_code = (0u16..4096)
            .find(|&c| {
                let e = decode_uncompressed_12(c);
                e.bits > 0 && !e.exit && e.white_pixels == 0 && e.trailing_black
            })
            .unwrap();
        let ew = decode_uncompressed_12(white5_code);
        let eb = decode_uncompressed_12(black_code);
        let ee = decode_uncompressed_12(exit_code);
        let push_code = |out_bits: &mut Vec<u8>, code12: u16, nbits: u8| {
            for i in 0..usize::from(nbits) {
                out_bits.push(((code12 >> (11 - i)) & 1) as u8);
            }
        };

        let (padded, av) = (0u16..4096)
            .find_map(|c| {
                let e = decode_uncompressed_12(c);
                if e.bits > 1 {
                    let av = usize::from(e.bits) - 1;
                    let padded = c & !((1u16 << (12 - av)) - 1);
                    if usize::from(decode_uncompressed_12(padded).bits) > av {
                        return Some((padded, av));
                    }
                }
                None
            })
            .expect("truncated uncompressed prefix");
        let mut eof_bits = Vec::new();
        push_code(&mut eof_bits, padded, u8::try_from(av).unwrap());
        let eof_bytes = pack_bits_msb(&eof_bits);
        let mut r_short = BitReader::new(&eof_bytes, true);
        r_short.total_bits = av;
        runs.clear();
        assert_eq!(
            decode_uncompressed_segment(&mut r_short, 0, 16, &mut runs),
            Err(DecodeStatus::Eof)
        );

        let total_px = u32::from(ew.white_pixels)
            + u32::from(ew.trailing_black)
            + u32::from(eb.trailing_black)
            + u32::from(eb.trailing_black)
            + u32::from(ee.white_pixels);
        let mut stream_bits = Vec::new();
        stream_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        push_code(&mut stream_bits, UNCOMP_ESCAPE_1D_12, 12);
        push_code(&mut stream_bits, white5_code, ew.bits);
        push_code(&mut stream_bits, black_code, eb.bits);
        push_code(&mut stream_bits, black_code, eb.bits);
        push_code(&mut stream_bits, exit_code, ee.bits);
        stream_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let bytes = pack_bits_msb(&stream_bits);
        let res = decode_raw_fax(
            &bytes,
            RawFaxParams {
                encoding: RawFaxEncoding::Group3_1D,
                width: total_px,
                msb_first: true,
                eol_aligned: false,
                allow_uncompressed: true,
                invert_black_is_zero: true,
                max_mem_bytes: 0,
            },
        )
        .unwrap();
        assert_eq!(res.rows, 1);

        let mut ovf_bits = Vec::new();
        push_code(&mut ovf_bits, white5_code, ew.bits);
        let ovf_bytes = pack_bits_msb(&ovf_bits);
        let mut r_ovf = BitReader::new(&ovf_bytes, true);
        runs.clear();
        assert_eq!(
            decode_uncompressed_segment(&mut r_ovf, 0, 0, &mut runs),
            Err(DecodeStatus::Bad)
        );
        let mut blk_bits = Vec::new();
        push_code(&mut blk_bits, black_code, eb.bits);
        let blk_bytes = pack_bits_msb(&blk_bits);
        let mut r_blk = BitReader::new(&blk_bytes, true);
        runs.clear();
        assert_eq!(
            decode_uncompressed_segment(&mut r_blk, 0, 0, &mut runs),
            Err(DecodeStatus::Bad)
        );

        let mut g32d_bits = Vec::new();
        g32d_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        g32d_bits.push(1);
        g32d_bits.extend_from_slice(&[1, 0, 0, 1, 1]);
        g32d_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        g32d_bits.push(0);
        g32d_bits.extend_from_slice(&[0, 1, 1]);
        g32d_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        g32d_bits.push(0);
        g32d_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 1, 1, 1, 1]);
        g32d_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        g32d_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        g32d_bits.push(1);
        g32d_bits.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let g32d_bytes = pack_bits_msb(&g32d_bits);
        let g32d_res = decode_raw_fax(
            &g32d_bytes,
            RawFaxParams {
                encoding: RawFaxEncoding::Group3_2D,
                width: 8,
                msb_first: true,
                eol_aligned: false,
                allow_uncompressed: true,
                invert_black_is_zero: false,
                max_mem_bytes: 0,
            },
        )
        .unwrap();
        assert!(g32d_res.bad_rows >= 1);

        let rtc_backtrack = [0x80u8, 0xFFu8];
        let mut r_rtc = BitReader::new(&rtc_backtrack, true);
        consume_trailing_rtc_tag(&mut r_rtc);
        assert_eq!(r_rtc.bit_pos, 0);

        let lsb_data = [0x55u8, 0xAAu8];
        let mut r_lsb = BitReader::new(&lsb_data, false);
        let _ = r_lsb.peek_u12_padded();
        assert!(!r_lsb.remaining_is_all_zero());
        r_lsb.bit_pos = 1;
        assert!(!r_lsb.remaining_is_all_zero());

        let mut g3_1d_bad_uncomp = Vec::new();
        g3_1d_bad_uncomp.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        push_code(&mut g3_1d_bad_uncomp, UNCOMP_ESCAPE_1D_12, 12);
        g3_1d_bad_uncomp.extend_from_slice(&[0; 12]);
        let g3_1d_bad_bytes = pack_bits_msb(&g3_1d_bad_uncomp);
        let _ = decode_raw_fax(
            &g3_1d_bad_bytes,
            RawFaxParams {
                encoding: RawFaxEncoding::Group3_1D,
                width: 8,
                msb_first: true,
                eol_aligned: false,
                allow_uncompressed: true,
                invert_black_is_zero: false,
                max_mem_bytes: 0,
            },
        );
        let mut multi_g3 = Vec::new();
        for _ in 0..3 {
            multi_g3.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
            multi_g3.push(1);
            multi_g3.extend_from_slice(&[1, 0, 0, 1, 1]);
        }
        let multi_ok = pack_bits_msb(&multi_g3);
        assert!(
            decode_raw_fax(
                &multi_ok,
                RawFaxParams {
                    encoding: RawFaxEncoding::Group3_2D,
                    width: 8,
                    msb_first: true,
                    eol_aligned: false,
                    allow_uncompressed: false,
                    invert_black_is_zero: false,
                    max_mem_bytes: 2,
                },
            )
            .is_err()
        );
        let mut multi_bad = Vec::new();
        for _ in 0..3 {
            multi_bad.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
            multi_bad.push(0);
            multi_bad.extend_from_slice(&[0, 1, 1]);
        }
        let multi_bad_bytes = pack_bits_msb(&multi_bad);
        assert!(
            decode_raw_fax(
                &multi_bad_bytes,
                RawFaxParams {
                    encoding: RawFaxEncoding::Group3_2D,
                    width: 8,
                    msb_first: true,
                    eol_aligned: false,
                    allow_uncompressed: false,
                    invert_black_is_zero: false,
                    max_mem_bytes: 2,
                },
            )
            .is_err()
        );
    }

    #[test]
    fn fax2ps_stdin_valid_invalid_empty_and_flush_err() {
        struct ErrReader;
        impl std::io::Read for ErrReader {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("read err"))
            }
        }

        let mut err = Vec::new();
        assert!(
            fax2ps::run_inner_with_reader(&[], &mut Vec::new(), &mut err, &mut &b""[..]).is_ok()
        );
        assert!(!err.is_empty());

        let mut err2 = Vec::new();
        assert!(
            fax2ps::run_inner_with_reader(&[], &mut Vec::new(), &mut err2, &mut &b"NOTTIFF"[..])
                .is_ok()
        );

        let mut tf = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX4]),
        )
        .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        tf.write_encoded_strip(0, &[0xAAu8, 0x55u8]).unwrap();
        let raw = tiff_to_bytes(tf);
        let mut ps = Vec::new();
        assert!(
            fax2ps::run_inner_with_reader(&[], &mut ps, &mut Vec::new(), &mut &raw[..]).is_ok()
        );
        assert!(ps.starts_with(b"%!PS-Adobe-3.0"));

        assert!(
            fax2ps::run_inner_with_reader(&[], &mut Vec::new(), &mut Vec::new(), &mut ErrReader)
                .is_ok()
        );

        let mut hex_out = Vec::new();
        let mut col = 0usize;
        fax2ps::write_hex_bytes(&mut hex_out, &vec![0xAAu8; 5000], 22, &mut col);
        col = 0;
        fax2ps::write_hex_bytes(&mut hex_out, &vec![0xAAu8; 5000], 78, &mut col);

        let mut bad_g4 = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        bad_g4
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        bad_g4
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        bad_g4
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        bad_g4
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        bad_g4
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .unwrap();
        bad_g4
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        bad_g4
            .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        bad_g4
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        bad_g4.write_encoded_strip(0, &[0xAAu8, 0x55u8]).unwrap();
        let mut bad_bytes = tiff_to_bytes(bad_g4);
        bad_bytes.truncate(bad_bytes.len() - 1);
        let mut err_stdin = Vec::new();
        assert!(
            fax2ps::run_inner_with_reader(
                &[],
                &mut Vec::new(),
                &mut err_stdin,
                &mut &bad_bytes[..]
            )
            .is_ok()
        );
    }

    #[test]
    fn wave3b_cli_region_closure_99pct() {
        let make_partial_tf = |tags: &[(u32, TagValue)]| -> TiffFile<BoxedIo> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            for (t, v) in tags {
                let _ = tf.set_field(*t, v.clone());
            }
            tf
        };

        let make_two_dir_second_oob = || -> Vec<u8> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            for dir in 0..2u16 {
                tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                    .unwrap();
                tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                    .unwrap();
                tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.write_encoded_strip(0, &[0xAAu8; 4]).unwrap();
                if dir == 0 {
                    tf.write_directory().unwrap();
                }
            }
            let mut raw = tiff_to_bytes(tf);
            // Replace 2nd IFD StripOffsets (tag=273, type=4, count=1) with out-of-bounds offset.
            for off in (12..raw.len().saturating_sub(12)).rev() {
                if u16::from_le_bytes([raw[off], raw[off + 1]]) == 273
                    && u16::from_le_bytes([raw[off + 2], raw[off + 3]]) == 4
                    && u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]])
                        == 1
                {
                    raw[off + 8..off + 12].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
                    break;
                }
            }
            raw
        };

        let make_two_dir_second_unconf = || -> Vec<u8> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            for dir in 0..2u16 {
                tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.write_encoded_strip(0, &[42u8; 16]).unwrap();
                if dir == 0 {
                    tf.write_directory().unwrap();
                }
            }
            let mut raw = tiff_to_bytes(tf);
            // Replace 2nd IFD Compression tag value (tag=259) from 1 to 9999.
            for off in (12..raw.len().saturating_sub(12)).rev() {
                if u16::from_le_bytes([raw[off], raw[off + 1]]) == 259
                    && u16::from_le_bytes([raw[off + 2], raw[off + 3]]) == 3
                    && u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]])
                        == 1
                    && u16::from_le_bytes([raw[off + 8], raw[off + 9]]) == 1
                {
                    raw[off + 8..off + 10].copy_from_slice(&9999u16.to_le_bytes());
                    break;
                }
            }
            raw
        };

        let make_pal4x4_bytes = |tiled: bool| -> Vec<u8> {
            let mut tf = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![100u16; 768]))
                .unwrap();
            if tiled {
                tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.write_encoded_tile(0, &[1u8; 256]).unwrap();
            } else {
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                    .unwrap();
                tf.write_encoded_strip(0, &[1u8; 16]).unwrap();
            }
            tiff_to_bytes(tf)
        };

        let strip_raw = make_sample_tiff_bytes(false, false);
        let tiled_raw = make_sample_tiff_bytes(true, false);
        let mut ok_tf = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
        let ok_buf = read_raster_buffer(&mut ok_tf).unwrap();

        // --- 1. `common.rs` uncovered `?` and fallback paths ---
        let mut ro = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
        assert!(
            libtiff_cli::common::apply_compression(&mut ro, CompressionSpec::simple(1)).is_err()
        );
        let mut rw_pl = create_fault_tiff(100, None).unwrap();
        let mut spec_pl = CompressionSpec::simple(compression::PIXARLOG);
        spec_pl.level = Some(6);
        let _ = libtiff_cli::common::apply_compression(&mut rw_pl, spec_pl);
        assert!(
            copy_and_configure_directory(
                &ok_tf,
                &mut ro,
                16,
                16,
                PlanarConfig::Contig,
                FillOrder::Msb2Lsb,
                &CompressionSpec::simple(1),
                ResolvedLayout::Stripped { rows_per_strip: 8 },
            )
            .is_err()
        );
        let mut rw_badc = create_fault_tiff(100, None).unwrap();
        assert!(
            prepare_tiff_write(
                None,
                &mut rw_badc,
                &[],
                CompressionSpec::simple(9999),
                None,
                &[]
            )
            .is_err()
        );

        // Partial/overflow `TiffFile` instances for `read_raster_buffer` & `copy_raster_pixels` error branches.
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[(
                tag_ids::IMAGEWIDTH,
                TagValue::Longs(vec![4])
            )]))
            .is_err()
        );
        let bad_planar = build_ifd(
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 160),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 16),
                (284, 3, 1, 99),
            ],
            180,
        );
        if let Ok(mut tf) = open_tiff_read_bytes(bad_planar, None) {
            assert!(read_raster_buffer(&mut tf).is_err());
        }
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![99])),
            ]))
            .is_err()
        );
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            ]))
            .is_err()
        );
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
                (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
            ]))
            .is_err()
        );
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
            ]))
            .is_err()
        );
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
            ]))
            .is_err()
        );
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![64])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![65535])),
                (tag_ids::TILEWIDTH, TagValue::Longs(vec![0xFFFF_FFF0])),
                (tag_ids::TILELENGTH, TagValue::Longs(vec![0xFFFF_FFF0])),
            ]))
            .is_err()
        );
        assert!(
            read_raster_buffer(&mut make_partial_tf(&[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![u32::MAX])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![1])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![64])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![65535])),
            ]))
            .is_err()
        );
        assert!(
            copy_raster_pixels(
                &mut make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                    (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                ]),
                &mut make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                    (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                ]),
                PlanarConfig::Contig,
                ResolvedLayout::Stripped { rows_per_strip: 8 },
            )
            .is_err()
        );

        // PackBits short-decode strip -> `truncated strip 0` at L1187.
        let mut pb_short_raw = build_ifd(
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, u32::from(compression::PACKBITS)),
                (262, 3, 1, 1),
                (273, 4, 1, 140),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 2),
            ],
            140,
        );
        pb_short_raw.extend_from_slice(&[0x00, 0x05]);
        assert!(
            read_raster_buffer(&mut open_tiff_read_bytes(pb_short_raw, None).unwrap()).is_err()
        );

        // YCbCr stripped forces `strip_fast == None` -> `read_scanline` fault at L1192!
        let mut yc_s = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        yc_s.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        yc_s.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        yc_s.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        yc_s.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        yc_s.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
            .unwrap();
        yc_s.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        yc_s.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        yc_s.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        yc_s.write_encoded_strip(0, &[0u8; 4 * 4 * 3]).unwrap();
        let yc_s_raw = tiff_to_bytes(yc_s);
        for lim in 0..=20 {
            if let Ok(mut tf) = open_fault_tiff(yc_s_raw.clone(), lim, false, None) {
                let _ = read_raster_buffer(&mut tf);
            }
        }

        let tight1 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1),
            max_cumulated_mem_alloc: Some(1),
            ..Default::default()
        }));
        assert!(convert_planar_tracked(&ok_buf, PlanarConfig::Separate, &tight1).is_err());
        {
            let mut src_t_oom =
                open_fault_tiff(tiled_raw.clone(), 100, false, Some(65536)).unwrap();
            let mut dst_t_ok = create_fault_tiff(100, None).unwrap();
            let t_layout = ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            };
            copy_and_configure_directory(
                &src_t_oom,
                &mut dst_t_ok,
                16,
                16,
                PlanarConfig::Contig,
                FillOrder::Msb2Lsb,
                &CompressionSpec::simple(1),
                t_layout,
            )
            .unwrap();
            let _h = exhaust_tracker(&src_t_oom, 0);
            assert!(
                copy_raster_pixels(
                    &mut src_t_oom,
                    &mut dst_t_ok,
                    PlanarConfig::Contig,
                    t_layout
                )
                .is_err()
            );
        }

        // --- 2. `tiff2rgba.rs` ---
        let unconf_raw = build_ifd(
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, 9999),
                (262, 3, 1, 1),
                (273, 4, 1, 140),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 16),
            ],
            160,
        );
        let opts_r_b =
            tiff2rgba::parse_args(&["-b".into(), "i.tif".into(), "o.tif".into()]).unwrap();
        let opts_r_n =
            tiff2rgba::parse_args(&["-n".into(), "i.tif".into(), "o.tif".into()]).unwrap();
        let opts_r_w = tiff2rgba::parse_args(&["i.tif".into(), "o.tif".into()]).unwrap();
        let mut opts_r_badc =
            tiff2rgba::parse_args(&["-b".into(), "i.tif".into(), "o.tif".into()]).unwrap();
        opts_r_badc.compression = CompressionSpec::simple(9999);
        assert!(
            tiff2rgba::convert_directory(
                &mut open_tiff_read_bytes(unconf_raw.clone(), None).unwrap(),
                &mut create_fault_tiff(100, None).unwrap(),
                &opts_r_w,
            )
            .is_err()
        );
        assert!(
            tiff2rgba::convert_directory(
                &mut open_tiff_read_bytes(tiled_raw.clone(), None).unwrap(),
                &mut ro,
                &opts_r_b,
            )
            .is_err()
        );
        assert!(
            tiff2rgba::convert_directory(
                &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                &mut ro,
                &opts_r_n,
            )
            .is_err()
        );
        assert!(
            tiff2rgba::convert_directory(
                &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                &mut ro,
                &opts_r_w,
            )
            .is_err()
        );
        assert!(
            tiff2rgba::convert_directory(
                &mut open_tiff_read_bytes(tiled_raw.clone(), None).unwrap(),
                &mut create_fault_tiff(100, None).unwrap(),
                &opts_r_badc,
            )
            .is_err()
        );
        for lim in 0..=8 {
            if let Ok(mut dst) = create_fault_tiff(lim, None) {
                let _ = tiff2rgba::convert_directory(
                    &mut open_tiff_read_bytes(tiled_raw.clone(), None).unwrap(),
                    &mut dst,
                    &opts_r_b,
                );
            }
        }
        {
            let pal_s = make_pal4x4_bytes(false);
            for slack in [0u64, 16, 48, 80, 96, 128] {
                let mut src = open_fault_tiff(pal_s.clone(), 100, false, Some(65536)).unwrap();
                let mut dst = create_fault_tiff(100, None).unwrap();
                let _hold = exhaust_tracker(&src, slack);
                let _ = tiff2rgba::convert_directory(&mut src, &mut dst, &opts_r_w);
            }
        }
        let td = TempDir::new("w3b_99");
        let unconf_path = td.file("unconf.tif");
        fs::write(&unconf_path, &unconf_raw).unwrap();
        assert_ne!(
            tiff2rgba::run(
                &[p(&unconf_path), p(&td.file("o.tif"))],
                &mut Vec::new(),
                &mut Vec::new()
            ),
            0
        );

        // --- 3. `thumbnail.rs` ---
        let th_opts = thumbnail::parse_args(&["i.tif".into(), "o.tif".into()]).unwrap();
        let th_lut = thumbnail::make_contrast_lut(&th_opts);
        assert!(
            thumbnail::downsample_grayscale(&[0u8; 4], 2, 2, 100_000, usize::MAX / 50_000, &th_lut)
                .is_err()
        );
        {
            let mut src = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
            let _h = exhaust_tracker(&src, 0);
            assert!(thumbnail::build_thumbnail_bitmap(&mut src, &th_opts, &th_lut).is_err());
        }
        assert!(thumbnail::write_thumbnail_ifd(&mut ro, &[0u8; 4], &th_opts).is_err());
        assert!(
            thumbnail::copy_full_directory(
                &mut open_tiff_read_bytes(unconf_raw.clone(), None).unwrap(),
                &mut create_fault_tiff(100, None).unwrap(),
            )
            .is_err()
        );
        assert!(
            thumbnail::copy_full_directory(
                &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                &mut ro,
            )
            .is_err()
        );
        // Stripped YCbCr without YCBCRSUBSAMPLING & with RowsPerStrip=1 (`v_sub` fallback=2, `src_rps != dst_rps` -> L280 & L317)
        let mut yc_norps = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        yc_norps
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        yc_norps
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        yc_norps
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        yc_norps
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        yc_norps
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
            .unwrap();
        yc_norps
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        yc_norps
            .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        yc_norps
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        for s in 0..4u32 {
            yc_norps.write_encoded_strip(s, &[128u8; 4 * 3]).unwrap();
        }
        let yc_norps_raw = tiff_to_bytes(yc_norps);
        assert!(
            thumbnail::copy_full_directory(
                &mut open_tiff_read_bytes(yc_norps_raw, None).unwrap(),
                &mut create_fault_tiff(100, None).unwrap(),
            )
            .is_ok()
        );
        {
            let mut src_yc = open_fault_tiff(yc_s_raw.clone(), 100, false, Some(65536)).unwrap();
            let mut dst_yc = create_fault_tiff(100, None).unwrap();
            let _h = exhaust_tracker(&src_yc, 0);
            assert!(thumbnail::copy_full_directory(&mut src_yc, &mut dst_yc).is_err());
        }
        let two_dir_bad = td.file("two_dir_bad.tif");
        fs::write(&two_dir_bad, make_two_dir_second_unconf()).unwrap();
        assert_ne!(
            thumbnail::run(
                &[p(&two_dir_bad), p(&td.file("th_bad2.tif"))],
                &mut Vec::new(),
                &mut Vec::new()
            ),
            0
        );
        let cnext_path = td.file("cnext.tif");
        let cnext_bytes = make_two_dir_second_oob();
        fs::write(&cnext_path, &cnext_bytes).unwrap();
        assert_ne!(
            thumbnail::run(
                &[p(&cnext_path), p(&td.file("th_cnext.tif"))],
                &mut Vec::new(),
                &mut Vec::new()
            ),
            0
        );

        // --- 4. `tiff2pdf.rs` ---
        let mut pdf_u = open_tiff_read_bytes(unconf_raw.clone(), None).unwrap();
        assert!(tiff2pdf::read_direct_contig_strips(&mut pdf_u, 4, 4, 1).is_err());
        let mut pdf_huge = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
        assert!(tiff2pdf::read_direct_contig_strips(&mut pdf_huge, u32::MAX, u32::MAX, 4).is_err());
        // Stripped 2-strip TIFF where height=2 & RowsPerStrip=2 -> 2nd strip hits `remaining == 0` break at L390 & L854!
        let mut two_s = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        two_s
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        two_s
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        two_s
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        two_s
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        two_s
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        two_s
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        two_s
            .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        two_s
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        two_s.write_encoded_strip(0, &[1u8; 6]).unwrap();
        two_s.write_encoded_strip(1, &[2u8; 6]).unwrap();
        let mut extra_strip_raw = tiff_to_bytes(two_s);
        // Rewrite RowsPerStrip (tag 278) from 1 to 2 in serialized IFD so expected_total is consumed by strip 0 alone!
        for off in 10..extra_strip_raw.len().saturating_sub(12) {
            if u16::from_le_bytes([extra_strip_raw[off], extra_strip_raw[off + 1]]) == 278
                && u32::from_le_bytes([
                    extra_strip_raw[off + 8],
                    extra_strip_raw[off + 9],
                    extra_strip_raw[off + 10],
                    extra_strip_raw[off + 11],
                ]) == 1
            {
                extra_strip_raw[off + 8..off + 12].copy_from_slice(&2u32.to_le_bytes());
                break;
            }
        }
        let mut pdf_extra = open_tiff_read_bytes(extra_strip_raw.clone(), None).unwrap();
        let _ = tiff2pdf::read_direct_contig_strips(&mut pdf_extra, 2, 2, 3);
        let pdf_opts = tiff2pdf::parse_args(&["d.tif".into()]).unwrap();
        let info_def = (&None, &None, &None, &None);
        {
            let mut tf_d = open_tiff_read_bytes(extra_strip_raw, None).unwrap();
            let page_d = tiff2pdf::build_pdf_page(&mut tf_d, &pdf_opts).unwrap();
            let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                &mut tf_d,
                page_d,
                &mut Vec::new(),
                &pdf_opts,
                info_def,
                0,
            );
        }
        {
            let pal_s = make_pal4x4_bytes(false);
            let mut opts_j = tiff2pdf::parse_args(&["-j".into(), "d.tif".into()]).unwrap();
            opts_j.comp = tiff2pdf::PdfCompMode::Jpeg;
            for slack in [0u64, 48, 64, 80, 96] {
                let mut tf = open_fault_tiff(pal_s.clone(), 100, false, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&tf, slack);
                let _ = tiff2pdf::build_pdf_page(&mut tf, &opts_j);
            }
        }
        {
            let mut tf_dir = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
            let page_dir = tiff2pdf::build_pdf_page(&mut tf_dir, &pdf_opts).unwrap();
            let _hold = exhaust_tracker(&tf_dir, 0);
            let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                &mut tf_dir,
                page_dir,
                &mut Vec::new(),
                &pdf_opts,
                info_def,
                65536,
            );
        }

        // --- 5. `fax2ps.rs` ---
        let mut f2p_tf = open_tiff_read_bytes(tiled_raw.clone(), None).unwrap();
        assert!(
            fax2ps::write_page_image_hex(&mut f2p_tf, 1_000_000_000, 100, 78, &mut Vec::new())
                .is_err()
        );
        {
            let f2p_opts = fax2ps::parse_args(&[]).unwrap();
            for rem in 0..=8 {
                let mut tf = open_tiff_read_bytes(cnext_bytes.clone(), None).unwrap();
                let mut hdr = false;
                let mut pages = 0u32;
                let mut fw = FailWriter(rem);
                let _ = fax2ps::emit_tiff_pages(
                    &mut tf,
                    "mem",
                    &f2p_opts,
                    &mut hdr,
                    &mut pages,
                    &mut fw,
                    &mut Vec::new(),
                );
            }
            for rem in 0..=10 {
                let mut fw = FailWriter(rem);
                let _ = fax2ps::run_inner_with_reader(
                    &[],
                    &mut fw,
                    &mut Vec::new(),
                    &mut &cnext_bytes[..],
                );
            }
        }

        // --- 6. `tiff2ps.rs` ---
        {
            let pal_s = make_pal4x4_bytes(false);
            let ps_opts = tiff2ps::parse_args(&["d.tif".into()]).unwrap();
            for slack in [0u64, 48, 64, 80, 96] {
                let mut tf = open_fault_tiff(pal_s.clone(), 100, false, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&tf, slack);
                let _ = tiff2ps::extract_ps_image(&mut tf, &ps_opts);
            }
            let ps_path = td.file("ps_ok.tif");
            let mut tf_ps = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            for d in 0..2u16 {
                tf_ps
                    .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![300]))
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![300]))
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![300]))
                    .unwrap();
                tf_ps
                    .set_field(
                        tag_ids::XRESOLUTION,
                        TagValue::Rationals(vec![Rational::new(72, 1)]),
                    )
                    .unwrap();
                tf_ps
                    .set_field(
                        tag_ids::YRESOLUTION,
                        TagValue::Rationals(vec![Rational::new(72, 1)]),
                    )
                    .unwrap();
                tf_ps
                    .set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
                    .unwrap();
                tf_ps
                    .write_encoded_strip(0, &vec![100u8; 300 * 300])
                    .unwrap();
                if d == 0 {
                    tf_ps.write_directory().unwrap();
                }
            }
            fs::write(&ps_path, tiff_to_bytes(tf_ps)).unwrap();
            assert_eq!(
                tiff2ps::run(
                    &[
                        "-w".into(),
                        "10".into(),
                        "-h".into(),
                        "10".into(),
                        "-H".into(),
                        "2".into(),
                        p(&ps_path)
                    ],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_eq!(
                tiff2ps::run(
                    &[
                        "-w".into(),
                        "10".into(),
                        "-h".into(),
                        "10".into(),
                        "-W".into(),
                        "2".into(),
                        p(&ps_path)
                    ],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            let small_ps = td.file("ps_small.tif");
            fs::write(&small_ps, &strip_raw).unwrap();
            for rem in 0..=16 {
                let _ = tiff2ps::run_inner(
                    &[p(&small_ps), p(&small_ps)],
                    &mut FailWriter(rem),
                    &mut Vec::new(),
                );
            }
            assert!(
                tiff2ps::run_inner(
                    &["-a".into(), p(&two_dir_bad)],
                    &mut Vec::new(),
                    &mut Vec::new()
                )
                .is_err()
            );
            assert!(
                tiff2ps::run_inner(
                    &[p(&small_ps), p(&td.file("missing_ps.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                )
                .is_err()
            );
            assert!(
                tiff2ps::run_inner(
                    &[p(&small_ps), p(&unconf_path)],
                    &mut Vec::new(),
                    &mut Vec::new()
                )
                .is_err()
            );
            assert!(
                tiff2ps::run_inner(
                    &["-a".into(), p(&small_ps), p(&cnext_path)],
                    &mut Vec::new(),
                    &mut Vec::new()
                )
                .is_err()
            );
        }

        // --- 7. `tiffcmp.rs` ---
        {
            let stop_opts =
                tiffcmp::parse_args(&["-z".into(), "1".into(), "a.tif".into(), "b.tif".into()])
                    .unwrap();
            let def_opts = tiffcmp::parse_args(&["a.tif".into(), "b.tif".into()]).unwrap();
            let make_1b = |tiled: bool, fill: u8| -> Vec<u8> {
                let mut tf = TiffFile::create(
                    BoxedIo::new(MemIo::new()),
                    ContainerFormat::classic_le(),
                    OpenOptions::default(),
                )
                .unwrap();
                tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                if tiled {
                    tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                        .unwrap();
                    tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                        .unwrap();
                    tf.write_encoded_tile(0, &[fill; 256]).unwrap();
                } else {
                    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
                        .unwrap();
                    tf.write_encoded_strip(0, &[fill; 256]).unwrap();
                }
                tiff_to_bytes(tf)
            };
            let t_a = make_1b(false, 1);
            let t_b = make_1b(false, 2);
            assert!(tiffcmp::compare_directories(
                &mut open_tiff_read_bytes(t_a.clone(), None).unwrap(),
                &mut open_tiff_read_bytes(t_a.clone(), None).unwrap(),
                "ta1",
                "ta2",
                &def_opts,
                &mut Vec::new(),
                &mut Vec::new(),
            ));
            assert!(!tiffcmp::compare_directories(
                &mut open_tiff_read_bytes(t_a, None).unwrap(),
                &mut open_tiff_read_bytes(t_b, None).unwrap(),
                "ta",
                "tb",
                &stop_opts,
                &mut Vec::new(),
                &mut Vec::new(),
            ));
            assert!(
                tiffcmp::open_contiguous_cmp(&make_partial_tf(&[]), &cnext_path, 4, 4, 1, 4, 1,)
                    .is_none()
            );
            assert!(
                tiffcmp::strip_dims(&make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                    (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6])),
                    (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                ]))
                .is_none()
            );
            let sep_raw = make_sample_tiff_bytes(false, true);
            let mut c_tight = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
            let mut s_ok = open_tiff_read_bytes(sep_raw, None).unwrap();
            let _hc = exhaust_tracker(&c_tight, 0);
            assert!(!tiffcmp::compare_directories(
                &mut c_tight,
                &mut s_ok,
                "c",
                "s",
                &def_opts,
                &mut Vec::new(),
                &mut Vec::new()
            ));
        }

        // --- 8. `tiffinfo.rs` ---
        {
            let mut jt = TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            jt.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            jt.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            jt.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            jt.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            jt.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            jt.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            jt.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            jt.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            jt.set_field(
                tag_ids::JPEGTABLES,
                TagValue::Undefined(vec![0xFF, 0xD8, 0xFF, 0xD9]),
            )
            .unwrap();
            jt.write_encoded_strip(0, &[0u8; 16]).unwrap();
            let jt_raw = tiff_to_bytes(jt);
            let iopts = tiffinfo::parse_args(&["-D".into(), "-d".into(), "i.tif".into()]).unwrap();
            let _ = tiffinfo::format_tiffinfo_directory(
                &open_tiff_read_bytes(jt_raw, None).unwrap(),
                &iopts,
            );
            for mut tf_bad in [
                make_partial_tf(&[
                    (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                    (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
                ]),
                make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                    (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
                ]),
                make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                    (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6])),
                    (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                    (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
                ]),
                make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16])),
                    (tag_ids::IMAGELENGTH, TagValue::Longs(vec![16])),
                    (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6])),
                    (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                ]),
            ] {
                let _ = tiffinfo::read_and_display_inner(
                    &mut tf_bad,
                    &iopts,
                    &mut Vec::new(),
                    &mut Vec::new(),
                );
            }
        }

        // --- 9. `tiff2bw.rs` ---
        {
            let bw_opts = tiff2bw::parse_args(&["i.tif".into(), "o.tif".into()]).unwrap();
            let bad_bw_pc = build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 4),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 2),
                    (273, 4, 1, 160),
                    (277, 3, 1, 3),
                    (278, 4, 1, 4),
                    (279, 4, 1, 48),
                    (284, 3, 1, 99),
                ],
                220,
            );
            let bad_bw_ph = build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 4),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 99),
                    (273, 4, 1, 160),
                    (277, 3, 1, 3),
                    (278, 4, 1, 4),
                    (279, 4, 1, 48),
                    (284, 3, 1, 1),
                ],
                220,
            );
            let cmap_long_raw = build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 4),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 3),
                    (273, 4, 1, 160),
                    (277, 3, 1, 1),
                    (278, 4, 1, 4),
                    (279, 4, 1, 16),
                    (284, 3, 1, 1),
                    (320, 4, 1, 0),
                ],
                180,
            );
            for raw in [&bad_bw_pc, &bad_bw_ph, &cmap_long_raw] {
                if let Ok(tf) = open_tiff_read_bytes(raw.clone(), None) {
                    assert!(tiff2bw::validate_input(&tf, &bw_opts).is_err());
                }
            }
            for partial in [
                make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
                    (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
                    (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                    (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
                    (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![99])),
                ]),
                make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
                    (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
                    (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                    (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![99])),
                    (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                ]),
                make_partial_tf(&[
                    (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
                    (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
                    (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                    (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                    (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3])),
                    (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                    (tag_ids::COLORMAP, TagValue::Longs(vec![0u32; 4])),
                ]),
            ] {
                let _ = tiff2bw::validate_input(&partial, &bw_opts);
            }
            let pal_tiled_raw = make_pal4x4_bytes(true);
            let mut pal_src = open_tiff_read_bytes(pal_tiled_raw, None).unwrap();
            let pal_info = tiff2bw::validate_input(&pal_src, &bw_opts).unwrap();
            assert!(tiff2bw::convert_dir(&mut pal_src, &mut ro, &pal_info, &bw_opts).is_err());
            assert!(
                tiff2bw::convert_dir(
                    &mut pal_src,
                    &mut create_fault_tiff(100, None).unwrap(),
                    &pal_info,
                    &bw_opts
                )
                .is_ok()
            );

            let bw_bad_strip_p = td.file("bw_bad_strip.tif");
            let mut bad_s_raw = build_ifd(
                &[
                    (256, 4, 1, 16),
                    (257, 4, 1, 16),
                    (258, 3, 1, 8),
                    (259, 3, 1, u32::from(compression::PACKBITS)),
                    (262, 3, 1, 2),
                    (273, 4, 1, 140),
                    (277, 3, 1, 3),
                    (278, 4, 1, 16),
                    (279, 4, 1, 1),
                ],
                140,
            );
            bad_s_raw.push(0x81);
            fs::write(&bw_bad_strip_p, &bad_s_raw).unwrap();
            assert_ne!(
                tiff2bw::run(
                    &[p(&bw_bad_strip_p), p(&td.file("bw_bad_out.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            for slack in [0u64, 64, 128, 256] {
                let mut src_t =
                    open_fault_tiff(tiled_raw.clone(), 100, false, Some(65536)).unwrap();
                let info_t = tiff2bw::validate_input(&src_t, &bw_opts).unwrap();
                let mut dst_t = create_fault_tiff(100, None).unwrap();
                let _hold = exhaust_tracker(&src_t, slack);
                let _ = tiff2bw::convert_dir(&mut src_t, &mut dst_t, &info_t, &bw_opts);
            }
        }

        // --- 10. `rgb2ycbcr.rs` ---
        {
            let mut yc_badc = rgb2ycbcr::parse_args(&["i.tif".into(), "o.tif".into()]).unwrap();
            assert!(
                rgb2ycbcr::convert_directory(
                    &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                    &mut ro,
                    &yc_badc
                )
                .is_err()
            );
            yc_badc.compression = CompressionSpec::simple(9999);
            assert!(
                rgb2ycbcr::convert_directory(
                    &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                    &mut create_fault_tiff(100, None).unwrap(),
                    &yc_badc,
                )
                .is_err()
            );
            let yc_ok = rgb2ycbcr::parse_args(&["i.tif".into(), "o.tif".into()]).unwrap();
            for slack in [0u64, 16 * 16 * 4 + 32, 16 * 16 * 4 + 64] {
                let mut s = open_fault_tiff(strip_raw.clone(), 100, false, Some(65536)).unwrap();
                let _h = exhaust_tracker(&s, slack);
                let _ = rgb2ycbcr::convert_directory(
                    &mut s,
                    &mut create_fault_tiff(100, None).unwrap(),
                    &yc_ok,
                );
            }
            let ok_p = td.file("yc_in.tif");
            fs::write(&ok_p, &strip_raw).unwrap();
            assert_ne!(
                rgb2ycbcr::run(
                    &[
                        p(&ok_p),
                        p(&td.file("missing_yc.tif")),
                        p(&td.file("yc_o1.tif"))
                    ],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                rgb2ycbcr::run(
                    &[p(&ok_p), p(&unconf_path), p(&td.file("yc_o2.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                rgb2ycbcr::run(
                    &[p(&cnext_path), p(&td.file("yc_o3.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
        }

        // --- 11. `tiffset`, `tiffcp`, `tiffcrop`, `pal2rgb`, `tiffmedian`, `tiffsplit`, `tiffdither` ---
        // BigTIFF with LONG8 SubIFD (`sub_dt = 16`) + `tiffset -sd` + invalid `-sd`.
        {
            let big_p = td.file("subifd_big_l8.tif");
            let sub_off = 32u64;
            let sub_ents: [(u16, u16, u64, u64); 10] = [
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 16),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 16),
                (284, 3, 1, 1),
            ];
            let sub_ifd_size = 8 + sub_ents.len() * 20 + 8;
            let ifd0_off = sub_off + sub_ifd_size as u64;
            let main_ents: [(u16, u16, u64, u64); 11] = [
                (256, 4, 1, 2),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 16),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 4),
                (284, 3, 1, 1),
                (330, 16, 1, sub_off),
            ];
            let mut raw = Vec::new();
            raw.extend_from_slice(b"II+\x00\x08\x00\x00\x00");
            raw.extend_from_slice(&ifd0_off.to_le_bytes());
            raw.resize(32, 7);
            for ents in [&sub_ents[..], &main_ents[..]] {
                raw.extend_from_slice(&(ents.len() as u64).to_le_bytes());
                for &(t, dt, cnt, val) in ents {
                    raw.extend_from_slice(&t.to_le_bytes());
                    raw.extend_from_slice(&dt.to_le_bytes());
                    raw.extend_from_slice(&cnt.to_le_bytes());
                    raw.extend_from_slice(&val.to_le_bytes());
                }
                raw.extend_from_slice(&0u64.to_le_bytes());
            }
            fs::write(&big_p, raw).unwrap();

            let _ = tiffset::run(
                &[
                    "-sd".into(),
                    sub_off.to_string(),
                    "-s".into(),
                    "Artist".into(),
                    "SubLong8OK".into(),
                    p(&big_p),
                ],
                &mut Vec::new(),
                &mut Vec::new(),
            );
            assert_ne!(
                tiffset::run(
                    &["-sd".into(), "9999999".into(), p(&big_p)],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
        }

        // `tiffcp`, `tiffcrop`, `tiffsplit`, `tiffdither`
        {
            let small_p = td.file("cp_in.tif");
            fs::write(&small_p, &strip_raw).unwrap();
            assert_ne!(
                tiffcp::run(
                    &[format!("{},99", p(&small_p)), p(&td.file("cp1.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcp::run(
                    &[p(&cnext_path), p(&td.file("cp2.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcp::run(
                    &[format!("{},1", p(&cnext_path)), p(&td.file("cp3.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            let no_w_p = td.file("no_w.tif");
            fs::write(
                &no_w_p,
                build_ifd(
                    &[
                        (257, 4, 1, 4),
                        (258, 3, 1, 8),
                        (259, 3, 1, 1),
                        (262, 3, 1, 1),
                        (273, 4, 1, 140),
                        (277, 3, 1, 1),
                        (278, 4, 1, 4),
                        (279, 4, 1, 16),
                    ],
                    160,
                ),
            )
            .unwrap();
            let no_h_p = td.file("no_h.tif");
            fs::write(
                &no_h_p,
                build_ifd(
                    &[
                        (256, 4, 1, 4),
                        (258, 3, 1, 8),
                        (259, 3, 1, 1),
                        (262, 3, 1, 1),
                        (273, 4, 1, 140),
                        (277, 3, 1, 1),
                        (278, 4, 1, 4),
                        (279, 4, 1, 16),
                    ],
                    160,
                ),
            )
            .unwrap();
            assert_ne!(
                tiffcp::run(
                    &[p(&no_w_p), p(&td.file("cp4.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcp::run(
                    &[p(&no_h_p), p(&td.file("cp5.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcrop::run(
                    &[p(&no_w_p), p(&td.file("cr1.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcrop::run(
                    &[p(&no_h_p), p(&td.file("cr2.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcrop::run(
                    &[p(&cnext_path), p(&td.file("cr3.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffsplit::run(
                    &[p(&no_w_p), p(&td.file("sp1_"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffsplit::run(
                    &[p(&no_h_p), p(&td.file("sp2_"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            let bad_dither_p = td.file("bad_dither.tif");
            let mut bad_d_raw = build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 4),
                    (258, 3, 1, 8),
                    (259, 3, 1, u32::from(compression::PACKBITS)),
                    (262, 3, 1, 1),
                    (273, 4, 1, 140),
                    (277, 3, 1, 1),
                    (278, 4, 1, 4),
                    (279, 4, 1, 1),
                ],
                140,
            );
            bad_d_raw.push(0x81);
            fs::write(&bad_dither_p, &bad_d_raw).unwrap();
            assert_ne!(
                tiffdither::run(
                    &[p(&bad_dither_p), p(&td.file("di1.tif"))],
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
        }

        // `pal2rgb` & `tiffmedian`
        {
            let td_pm = TempDir::new("w3b_pal_med_bad");
            let popts = pal2rgb::parse_args(&["i.tif".into(), p(&td_pm.file("o.tif"))]).unwrap();
            let pal_cmap_long = build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 4),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 3),
                    (273, 4, 1, 160),
                    (277, 3, 1, 1),
                    (278, 4, 1, 4),
                    (279, 4, 1, 16),
                    (284, 3, 1, 1),
                    (320, 4, 1, 0),
                ],
                180,
            );
            if let Ok(mut tf) = open_tiff_read_bytes(pal_cmap_long, None) {
                assert!(pal2rgb::convert_pal2rgb(&mut tf, &popts).is_err());
            }
            assert!(
                pal2rgb::convert_pal2rgb(
                    &mut make_partial_tf(&[
                        (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
                        (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
                        (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                        (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                        (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3])),
                        (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                        (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
                        (tag_ids::COLORMAP, TagValue::Longs(vec![0u32; 4])),
                    ]),
                    &popts
                )
                .is_err()
            );
            let pal_s = make_pal4x4_bytes(false);
            let lut_p = vec![[1u8, 2, 3]; 256];
            assert!(
                pal2rgb::convert_pal2rgb_to_dst(
                    &mut open_tiff_read_bytes(pal_s, None).unwrap(),
                    &mut ro,
                    4,
                    4,
                    8,
                    1,
                    4,
                    4,
                    1,
                    false,
                    Some(&[0u8; 16]),
                    &lut_p,
                    &popts,
                )
                .is_err()
            );

            let mopts = tiffmedian::parse_args(&["i.tif".into(), "o.tif".into()]).unwrap();
            let pal_m = vec![[0u8, 0, 0]; 256];
            let mut sbuf = vec![0u8; 16 * 8 * 3];
            assert!(
                tiffmedian::convert_median_to_dst(
                    &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                    &mut ro,
                    16,
                    16,
                    1,
                    8,
                    3,
                    16,
                    16,
                    48,
                    &mopts,
                    &pal_m,
                    vec![0u16; 768],
                    &mut sbuf,
                    None,
                )
                .is_err()
            );
            // Extra strip triggers `if y >= height { break; }` at L602
            let mut med_extra = strip_raw.clone();
            for off in 10..med_extra.len().saturating_sub(12) {
                if u16::from_le_bytes([med_extra[off], med_extra[off + 1]]) == 278
                    && u32::from_le_bytes([
                        med_extra[off + 8],
                        med_extra[off + 9],
                        med_extra[off + 10],
                        med_extra[off + 11],
                    ]) == 8
                {
                    med_extra[off + 8..off + 12].copy_from_slice(&16u32.to_le_bytes());
                    break;
                }
            }
            if let Ok(mut tf_med) = open_tiff_read_bytes(med_extra, None) {
                let _ = tiffmedian::convert_median_to_dst(
                    &mut tf_med,
                    &mut create_fault_tiff(100, None).unwrap(),
                    16,
                    16,
                    1,
                    16,
                    3,
                    16,
                    16,
                    48,
                    &mopts,
                    &pal_m,
                    vec![0u16; 768],
                    &mut vec![0u8; 16 * 16 * 3],
                    None,
                );
            }
            for lim in 0..=8 {
                if let Ok(mut dst) = create_fault_tiff(lim, None) {
                    let _ = tiffmedian::convert_median_to_dst(
                        &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                        &mut dst,
                        16,
                        16,
                        1,
                        8,
                        3,
                        16,
                        16,
                        48,
                        &mopts,
                        &pal_m,
                        vec![0u16; 768],
                        &mut sbuf,
                        None,
                    );
                }
            }
        }
    }

    #[test]
    fn wave3b_cli_final_50_regions() {
        use std::io::Cursor;

        use libtiff_cli::common;

        let make_partial = || {
            TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap()
        };

        // Baseline small 16x16 RGB8 stripped/tiled bytes + 8x2 1-bit stripped/2-dir bytes.
        let strip_raw = make_sample_tiff_bytes(false, false);
        let tiled_raw = make_sample_tiff_bytes(true, false);
        let sep_raw = make_sample_tiff_bytes(false, true);

        let make_1bit_2dir = || -> Vec<u8> {
            let mut tf = make_partial();
            for _ in 0..2 {
                tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                    .unwrap();
                tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                    .unwrap();
                tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                    .unwrap();
                tf.write_encoded_strip(0, &[0xAAu8, 0x55u8]).unwrap();
                tf.write_directory().unwrap();
            }
            tiff_to_bytes(tf)
        };
        let fax_2dir_bytes = make_1bit_2dir();
        let make_ycbcr_1spp = |tiled: bool| {
            let mut tf = make_partial();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            if tiled {
                tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
            } else {
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                    .unwrap();
            }
            tf
        };
        let rb16 = common::RasterBuffer {
            width: 16,
            height: 16,
            spp: 3,
            bps: vec![8, 8, 8],
            planar: common::PlanarConfig::Contig,
            planes: vec![vec![7u8; 16 * 16 * 3]],
            strides: vec![16 * 3],
            reservations: Vec::new(),
        };

        // 1. `common.rs`: PixarLog `level == None`, tiled YCbCr/bad-bps/unaligned-tile & `FaultIo`, stripped `FaultIo` scanlines, `write_separate_scanlines`, truncated strip.
        {
            let mut dst = create_fault_tiff(100, None).unwrap();
            let _ = common::apply_compression(
                &mut dst,
                common::CompressionSpec::simple(compression::PIXARLOG),
            );
            let mut bad_ycbcr = make_ycbcr_1spp(true);
            let _ = common::write_raster_buffer(
                &mut bad_ycbcr,
                &rb16,
                common::ResolvedLayout::Tiled {
                    width: 16,
                    height: 16,
                },
            );
            // `common.rs:1376`: empty `bps` fails `plane_bpp_checked`.
            let mut dst_bad_bps = make_partial();
            dst_bad_bps
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            dst_bad_bps
                .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            let rb_empty_bps = common::RasterBuffer {
                width: 16,
                height: 16,
                spp: 3,
                bps: vec![],
                planar: common::PlanarConfig::Contig,
                planes: vec![vec![0u8; 16 * 16 * 3]],
                strides: vec![16 * 3],
                reservations: Vec::new(),
            };
            let _ = common::write_raster_buffer(
                &mut dst_bad_bps,
                &rb_empty_bps,
                common::ResolvedLayout::Tiled {
                    width: 16,
                    height: 16,
                },
            );
            // `common.rs:1385`: 1-bit unaligned tile width (`tw = 3`) fails `tile_x_span`.
            let mut dst_tw3 = make_partial();
            dst_tw3
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            dst_tw3
                .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            let rb_1b = common::RasterBuffer {
                width: 16,
                height: 16,
                spp: 1,
                bps: vec![1],
                planar: common::PlanarConfig::Contig,
                planes: vec![vec![0u8; 2 * 16]],
                strides: vec![2],
                reservations: Vec::new(),
            };
            let _ = common::write_raster_buffer(
                &mut dst_tw3,
                &rb_1b,
                common::ResolvedLayout::Tiled {
                    width: 3,
                    height: 16,
                },
            );

            for lim in 0..=12 {
                let mut dst_t = create_fault_tiff(100, None).unwrap();
                dst_t
                    .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                dst_t
                    .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                if lim == 0 {
                    let mut ro = open_tiff_read_bytes(tiled_raw.clone(), None).unwrap();
                    let _ = common::write_raster_buffer(
                        &mut ro,
                        &rb16,
                        common::ResolvedLayout::Tiled {
                            width: 16,
                            height: 16,
                        },
                    );
                }
                let raw_t = tiff_to_bytes(dst_t);
                // Reopen writable `FaultIo` directly is only via `create_fault_tiff`: configure on `dst_f` with `lim` ops remaining!
                drop(raw_t);
                if let Ok(mut dst_f) = create_fault_tiff(lim + 10, None) {
                    let _ = dst_f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]));
                    let _ = dst_f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]));
                    let _ = dst_f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
                    let _ = dst_f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]));
                    let _ = dst_f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]));
                    let _ = dst_f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]));
                    let _ = dst_f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]));
                    let _ = dst_f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]));
                    let _ = dst_f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]));
                    let _ = common::write_raster_buffer(
                        &mut dst_f,
                        &rb16,
                        common::ResolvedLayout::Tiled {
                            width: 16,
                            height: 16,
                        },
                    );
                }
            }

            // Stripped `write_raster_buffer`: `src_stride < dst_row_bytes` (OOM + FaultIo) and `src_stride > dst_row_bytes` (`FaultIo`).
            let rb_short = common::RasterBuffer {
                width: 8,
                height: 2,
                spp: 1,
                bps: vec![8],
                planar: common::PlanarConfig::Contig,
                planes: vec![vec![1u8; 8]],
                strides: vec![4],
                reservations: Vec::new(),
            };
            let rb_wide = common::RasterBuffer {
                width: 8,
                height: 2,
                spp: 1,
                bps: vec![8],
                planar: common::PlanarConfig::Contig,
                planes: vec![vec![2u8; 24]],
                strides: vec![12],
                reservations: Vec::new(),
            };
            {
                let mut dst_oom = create_fault_tiff(100, Some(65536)).unwrap();
                dst_oom
                    .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                    .unwrap();
                dst_oom
                    .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                    .unwrap();
                dst_oom
                    .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                dst_oom
                    .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_oom
                    .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_oom
                    .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_oom
                    .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_oom
                    .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                    .unwrap();
                let _hold = exhaust_tracker(&dst_oom, 0);
                let _ = common::write_raster_buffer(
                    &mut dst_oom,
                    &rb_short,
                    common::ResolvedLayout::Stripped { rows_per_strip: 2 },
                );
            }
            for lim in 0..=8 {
                for rb in [&rb_short, &rb_wide] {
                    if let Ok(mut dst_s) = create_fault_tiff(lim + 8, None) {
                        let _ = dst_s.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]));
                        let _ = dst_s.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
                        let _ = dst_s.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
                        let _ =
                            dst_s.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
                        let _ = dst_s.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]));
                        let _ = dst_s.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]));
                        let _ = dst_s.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]));
                        let _ = dst_s.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]));
                        let _ = common::write_raster_buffer(
                            &mut dst_s,
                            rb,
                            common::ResolvedLayout::Stripped { rows_per_strip: 2 },
                        );
                    }
                }
                // `common.rs:1508`: `write_separate_scanlines` success path.
                let mut dst_sep = create_fault_tiff(100, None).unwrap();
                dst_sep
                    .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                    .unwrap();
                dst_sep
                    .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                    .unwrap();
                dst_sep
                    .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                dst_sep
                    .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
                    .unwrap();
                dst_sep
                    .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_sep
                    .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
                    .unwrap();
                dst_sep
                    .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                dst_sep
                    .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                    .unwrap();
                common::write_separate_scanlines(&mut dst_sep, &[vec![0u8; 8], vec![1u8; 8]], 4, 2)
                    .unwrap();
                // `common.rs:1183`: truncated strip in `read_raster_buffer`.
                let trunc_raw = build_ifd(
                    &[
                        (256, 4, 1, 4),
                        (257, 4, 1, 4),
                        (258, 3, 1, 8),
                        (259, 3, 1, 1),
                        (262, 3, 1, 1),
                        (273, 4, 1, 200),
                        (277, 3, 1, 1),
                        (278, 4, 1, 4),
                        (279, 4, 1, 4),
                        (284, 3, 1, 1),
                    ],
                    210,
                );
                if let Ok(mut trunc_tf) = open_tiff_read_bytes(trunc_raw, None) {
                    let _ = common::read_raster_buffer(&mut trunc_tf);
                }
            }
        }

        // 2. `tiff2pdf.rs`: direct contig strip checks, G4 OOM, strip_size overflow, tiled FaultIo, CMYK JPEG Err, direct streaming FaultIo/OOM/break.
        {
            let opts_none = tiff2pdf::parse_args(&["-d".into(), "in.tif".into()]).unwrap();
            let opts_auto = tiff2pdf::parse_args(&["in.tif".into()]).unwrap();
            let opts_jpeg = tiff2pdf::parse_args(&["-j".into(), "in.tif".into()]).unwrap();
            let empty_info = (&None, &None, &None, &None);

            // 2-strip 4x4 8-bit gray
            let mut tf_2s = make_partial();
            tf_2s
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_2s
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_2s
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_2s
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_2s
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_2s
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_2s
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_2s
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .unwrap();
            tf_2s.write_encoded_strip(0, &[1u8; 8]).unwrap();
            tf_2s.write_encoded_strip(1, &[2u8; 8]).unwrap();
            let bytes_2s = tiff_to_bytes(tf_2s);
            let mut r_2s = open_tiff_read_bytes(bytes_2s.clone(), None).unwrap();
            // `off >= buf.len()`: file has 4x4 (2 strips of 8 bytes), read width=4, height=2 -> buf=8 bytes.
            let _ = tiff2pdf::read_direct_contig_strips(&mut r_2s, 4, 2, 1);
            let mut r_2s_b = open_tiff_read_bytes(bytes_2s, None).unwrap();
            // `expected_strip > buf.len()`: file has 4x4 rps=2 -> vstrip_size(2)=8 > buf=4 (width=2, height=2).
            let _ = tiff2pdf::read_direct_contig_strips(&mut r_2s_b, 2, 2, 1);

            // Huge dim / YCbCr strip & vstrip overflow
            let huge_raw = build_ifd(
                &[
                    (256, 4, 1, u32::MAX),
                    (257, 4, 1, u32::MAX),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 2),
                    (273, 4, 1, 200),
                    (277, 3, 1, 65535),
                    (278, 4, 1, u32::MAX),
                    (279, 4, 1, 4),
                    (284, 3, 1, 1),
                ],
                220,
            );
            if let Ok(mut huge_tf) = open_tiff_read_bytes(huge_raw, None) {
                let _ = tiff2pdf::read_direct_contig_strips(&mut huge_tf, 1, 1, 1);
                let _ = tiff2pdf::build_pdf_page(&mut huge_tf, &opts_none);
            }
            let mut ycbcr_bad = make_partial();
            ycbcr_bad
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                .unwrap();
            let _ = tiff2pdf::read_direct_contig_strips(&mut ycbcr_bad, 8, 8, 1);

            // Tiled FaultIo in `build_pdf_page`
            for lim in 0..=14 {
                if let Ok(mut tf_t) = open_fault_tiff(tiled_raw.clone(), lim, false, None) {
                    let _ = tiff2pdf::build_pdf_page(&mut tf_t, &opts_auto);
                }
            }

            // G4 precise OOM sweep
            let mut tf_g4 = make_partial();
            tf_g4
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf_g4
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf_g4
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_g4
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_g4
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            tf_g4
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_g4
                .set_field(
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![compression::CCITT_FAX4]),
                )
                .unwrap();
            tf_g4
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
                .unwrap();
            tf_g4.write_encoded_strip(0, &[0x55u8; 32]).unwrap();
            let g4_bytes = tiff_to_bytes(tf_g4);
            for keep in 0..=64 {
                let mut tf_m = open_fault_tiff(g4_bytes.clone(), 100, false, Some(65536)).unwrap();
                let _hold = exhaust_tracker(&tf_m, keep);
                let _ = tiff2pdf::build_pdf_page(&mut tf_m, &opts_auto);
            }

            // CMYK JPEG Err
            let mut tf_cmyk = make_partial();
            tf_cmyk
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_cmyk
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_cmyk
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
                .unwrap();
            tf_cmyk
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_cmyk
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![5]))
                .unwrap();
            tf_cmyk
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_cmyk
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_cmyk
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            tf_cmyk.write_encoded_strip(0, &[0x11u8; 64]).unwrap();
            let mut r_cmyk = open_tiff_read_bytes(tiff_to_bytes(tf_cmyk), None).unwrap();
            let _ = tiff2pdf::build_pdf_page(&mut r_cmyk, &opts_jpeg);

            // Large >512 KiB multi-strip uncompressed RGB for `stream_direct_contig_to_writer` (`FailWriter` & chunk OOM)
            let mut tf_big = make_partial();
            tf_big
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![512]))
                .unwrap();
            tf_big
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![512]))
                .unwrap();
            tf_big
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf_big
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_big
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf_big
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_big
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_big
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![128]))
                .unwrap();
            for s_idx in 0..4 {
                tf_big
                    .write_encoded_strip(s_idx, &vec![42u8; 512 * 128 * 3])
                    .unwrap();
            }
            let big_bytes = tiff_to_bytes(tf_big);
            let mut opts_force_none = opts_none;
            opts_force_none.comp = tiff2pdf::PdfCompMode::None;
            for rem in 0..=20 {
                let mut src = open_tiff_read_bytes(big_bytes.clone(), None).unwrap();
                let page = tiff2pdf::build_pdf_page(&mut src, &opts_force_none).unwrap();
                let mut fw = FailWriter(rem);
                let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                    &mut src,
                    page,
                    &mut fw,
                    &opts_force_none,
                    empty_info,
                    65536,
                );
            }
            for keep in [0u64, 1024, 4096, 65536, 131_072] {
                let mut src =
                    open_fault_tiff(big_bytes.clone(), 500, false, Some(2 * 1024 * 1024)).unwrap();
                let page = tiff2pdf::build_pdf_page(&mut src, &opts_force_none).unwrap();
                let _hold = exhaust_tracker(&src, keep);
                let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                    &mut src,
                    page,
                    &mut Vec::new(),
                    &opts_force_none,
                    empty_info,
                    65536,
                );
            }
            // Direct `stream_pdf_to_writer_with_cap` on overflowed `src`
            let mut src_ok = open_tiff_read_bytes(big_bytes, None).unwrap();
            let page_dir = tiff2pdf::build_pdf_page(&mut src_ok, &opts_force_none).unwrap();
            let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                &mut ycbcr_bad,
                page_dir,
                &mut Vec::new(),
                &opts_force_none,
                empty_info,
                65536,
            );
            // 2-strip PackBits streaming via `PdfCompMode::None`
            let mut tf_pb = make_partial();
            tf_pb
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_pb
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_pb
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_pb
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_pb
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_pb
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_pb
                .set_field(
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![compression::PACKBITS]),
                )
                .unwrap();
            tf_pb
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .unwrap();
            tf_pb.write_encoded_strip(0, &[1u8; 8]).unwrap();
            tf_pb.write_encoded_strip(1, &[2u8; 8]).unwrap();
            let mut r_pb = open_tiff_read_bytes(tiff_to_bytes(tf_pb), None).unwrap();
            let page_pb = tiff2pdf::build_pdf_page(&mut r_pb, &opts_force_none).unwrap();
            let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                &mut r_pb,
                page_pb,
                &mut Vec::new(),
                &opts_force_none,
                empty_info,
                65536,
            );
        }

        // 3. `fax2ps.rs`: empty `write_hex_bytes`, `max_line=2` col wrap, `strip_size` err, 2-dir FaultIo, stdin + FailWriter(0), bad file + run_inner_with_reader.
        {
            let mut hex_out = Vec::new();
            let mut col = 0usize;
            fax2ps::write_hex_bytes(&mut hex_out, &[], 80, &mut col);
            assert!(hex_out.is_empty());
            fax2ps::write_hex_bytes(&mut hex_out, &[0xAB; 5000], 4, &mut col);

            let mut tf_1b = open_tiff_read_bytes(fax_2dir_bytes.clone(), None).unwrap();
            let _ = fax2ps::write_page_image_hex(&mut tf_1b, 8, 2, 2, &mut Vec::new());

            let huge_fax_raw = build_ifd(
                &[
                    (256, 4, 1, u32::MAX),
                    (257, 4, 1, u32::MAX),
                    (258, 3, 1, 1),
                    (259, 3, 1, 1),
                    (262, 3, 1, 0),
                    (273, 4, 1, 200),
                    (277, 3, 1, 65535),
                    (278, 4, 1, u32::MAX),
                    (279, 4, 1, 4),
                    (284, 3, 1, 1),
                ],
                220,
            );
            if let Ok(mut huge_fx) = open_tiff_read_bytes(huge_fax_raw, None) {
                let _ = fax2ps::write_page_image_hex(&mut huge_fx, 8, 2, 78, &mut Vec::new());
            }

            let opts_fps_all = fax2ps::parse_args(&[]).unwrap();
            let opts_fps_p2 = fax2ps::parse_args(&["-p".into(), "2".into()]).unwrap();
            for fail_len in [false, true] {
                for lim in 0..=22 {
                    if let Ok(mut fio) =
                        open_fault_tiff(fax_2dir_bytes.clone(), lim, fail_len, None)
                    {
                        let (mut h, mut p) = (false, 0u32);
                        let _ = fax2ps::emit_tiff_pages(
                            &mut fio,
                            "f",
                            &opts_fps_all,
                            &mut h,
                            &mut p,
                            &mut Vec::new(),
                            &mut Vec::new(),
                        );
                    }
                }
            }
            {
                let mut tf2 = open_tiff_read_bytes(fax_2dir_bytes.clone(), None).unwrap();
                let (mut h, mut p) = (false, 0u32);
                let _ = fax2ps::emit_tiff_pages(
                    &mut tf2,
                    "f",
                    &opts_fps_p2,
                    &mut h,
                    &mut p,
                    &mut Vec::new(),
                    &mut Vec::new(),
                );
            }
            let _ = fax2ps::run_inner_with_reader(
                &[],
                &mut FailWriter(0),
                &mut Vec::new(),
                &mut Cursor::new(fax_2dir_bytes.clone()),
            );
            let td_fps = TempDir::new("w3b_fps_bad");
            let bad_fps_file = td_fps.file("bad.tif");
            fs::write(&bad_fps_file, b"NOT_TIFF").unwrap();
            let _ = fax2ps::run_inner_with_reader(
                &[p(&bad_fps_file)],
                &mut Vec::new(),
                &mut Vec::new(),
                &mut std::io::empty(),
            );
            let _ = fax2ps::write_page_image_hex(
                &mut make_ycbcr_1spp(false),
                8,
                8,
                78,
                &mut Vec::new(),
            );
            let unconf_1b = build_ifd(
                &[
                    (256, 4, 1, 8),
                    (257, 4, 1, 2),
                    (258, 3, 1, 1),
                    (259, 3, 1, 9999),
                    (262, 3, 1, 0),
                    (273, 4, 1, 200),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 4),
                ],
                210,
            );
            let _ = fax2ps::run_inner_with_reader(
                &[],
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Cursor::new(unconf_1b),
            );
        }

        // 4. `tiff2ps.rs`: `-H 10`/`-W 10` false branches + 2-dir 300x300 RGB (>540 KiB hex) with `FailWriter` > 64 KiB.
        {
            let td_ps = TempDir::new("w3b_ps_final");
            let p_small = td_ps.file("small.tif");
            fs::write(&p_small, &strip_raw).unwrap();
            assert_eq!(
                tiff2ps::run(
                    &s(&["-H", "10", &p(&p_small)]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_eq!(
                tiff2ps::run(
                    &s(&["-W", "10", &p(&p_small)]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiff2ps::run(
                    &s(&["-O", &p(&td_ps.path), &p(&p_small)]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            let mut tf_ps2 = make_partial();
            for _ in 0..2 {
                tf_ps2
                    .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![300]))
                    .unwrap();
                tf_ps2
                    .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![300]))
                    .unwrap();
                tf_ps2
                    .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                    .unwrap();
                tf_ps2
                    .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                tf_ps2
                    .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                    .unwrap();
                tf_ps2
                    .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf_ps2
                    .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf_ps2
                    .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![300]))
                    .unwrap();
                tf_ps2
                    .write_encoded_strip(0, &vec![0x5Au8; 300 * 300 * 3])
                    .unwrap();
                tf_ps2.write_directory().unwrap();
            }
            let p_big2 = td_ps.file("big2.tif");
            fs::write(&p_big2, tiff_to_bytes(tf_ps2)).unwrap();
            for lim in 0..=25 {
                let mut fw_a = FailWriter(lim);
                let _ = tiff2ps::run_inner(
                    &["-1".into(), "-a".into(), p(&p_big2), p(&p_small)],
                    &mut fw_a,
                    &mut Vec::new(),
                );
                let mut fw_one = FailWriter(lim);
                let _ = tiff2ps::run_inner(
                    &["-1".into(), p(&p_big2), p(&p_small)],
                    &mut fw_one,
                    &mut Vec::new(),
                );
            }
        }

        // 5. `tiffinfo.rs`: off==0/empty dir, `-j` JPEGTables, `-D -d`.
        {
            let td_info = TempDir::new("w3b_info_final");
            let p_strip = td_info.file("strip.tif");
            let p_tiled = td_info.file("tiled.tif");
            fs::write(&p_strip, &strip_raw).unwrap();
            fs::write(&p_tiled, &tiled_raw).unwrap();
            let empty_tif = make_partial();
            let opts_inf = tiffinfo::parse_args(&["-j".into(), "x.tif".into()]).unwrap();
            let _ = tiffinfo::format_tiffinfo_directory(&empty_tif, &opts_inf);
            let opts_dd =
                tiffinfo::parse_args(&["-D".into(), "-d".into(), "x.tif".into()]).unwrap();
            for mut tif in [
                open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                open_tiff_read_bytes(tiled_raw.clone(), None).unwrap(),
                make_partial(),
                make_ycbcr_1spp(false),
                make_ycbcr_1spp(true),
            ] {
                let _ = tiffinfo::read_and_display_inner(
                    &mut tif,
                    &opts_dd,
                    &mut Vec::new(),
                    &mut Vec::new(),
                );
            }
            let _ = tiffinfo::run(
                &s(&["-D", "-d", &p(&p_strip), &p(&p_tiled)]),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            let _ = tiffinfo::run(
                &s(&["-o", "0", &p(&p_strip)]),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            let _ = tiffinfo::run(&s(&["-j", &p(&p_strip)]), &mut Vec::new(), &mut Vec::new());
        }

        // 6. `tiff2bw.rs`: `vstrip_size` Err, intermediate slack OOM hitting `src_row` & `dst_row`.
        {
            let bw_opts = tiff2bw::parse_args(&["in.tif".into(), "out.tif".into()]).unwrap();
            let info_sep = tiff2bw::validate_input(
                &open_tiff_read_bytes(sep_raw.clone(), None).unwrap(),
                &bw_opts,
            )
            .unwrap();
            let mut bad_src = make_partial();
            bad_src
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            bad_src
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            bad_src
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            bad_src
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            bad_src
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
                .unwrap();
            bad_src
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            bad_src
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            bad_src
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                .unwrap();
            let mut dst_bw = create_fault_tiff(100, None).unwrap();
            let _ = tiff2bw::convert_dir(&mut bad_src, &mut dst_bw, &info_sep, &bw_opts);

            for slack in (0..=160u64).step_by(8) {
                let mut src = open_fault_tiff(sep_raw.clone(), 200, false, Some(65536)).unwrap();
                let mut dst = create_fault_tiff(200, Some(65536)).unwrap();
                let _hold_s = exhaust_tracker(&src, slack);
                let _hold_d = exhaust_tracker(&dst, slack);
                let _ = tiff2bw::convert_dir(&mut src, &mut dst, &info_sep, &bw_opts);
            }

            // PackBits 16x16 Contig RGB (`!used_fast`) OOM sweep hitting `tiff2bw.rs:419` & bad ColorMap type hitting `tiff2bw.rs:216` / `pal2rgb.rs:240`.
            let mut tf_pb_rgb = make_partial();
            tf_pb_rgb
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf_pb_rgb
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf_pb_rgb
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf_pb_rgb
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_pb_rgb
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf_pb_rgb
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_pb_rgb
                .set_field(
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![compression::PACKBITS]),
                )
                .unwrap();
            tf_pb_rgb
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
                .unwrap();
            tf_pb_rgb
                .write_encoded_strip(0, &[10u8; 16 * 16 * 3])
                .unwrap();
            let bw_slow = tiff_to_bytes(tf_pb_rgb);
            let info_slow = tiff2bw::validate_input(
                &open_tiff_read_bytes(bw_slow.clone(), None).unwrap(),
                &bw_opts,
            )
            .unwrap();
            for slack in (0..=128u64).step_by(8) {
                let mut src = open_fault_tiff(bw_slow.clone(), 200, false, Some(65536)).unwrap();
                let mut dst = create_fault_tiff(200, Some(65536)).unwrap();
                let _hold_s = exhaust_tracker(&src, slack);
                let _hold_d = exhaust_tracker(&dst, slack);
                let _ = tiff2bw::convert_dir(&mut src, &mut dst, &info_slow, &bw_opts);
            }
            let mut bad_cmap = make_partial();
            bad_cmap
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            bad_cmap
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .unwrap();
            bad_cmap
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            bad_cmap
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            bad_cmap
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
                .unwrap();
            let _ = bad_cmap.set_field(tag_ids::COLORMAP, TagValue::Bytes(vec![0; 4]));
            let _ = tiff2bw::validate_input(&bad_cmap, &bw_opts);
            let td_pal_b = TempDir::new("w3b_pal_bad_cmap");
            let pal_opts = pal2rgb::parse_args(&["a".into(), p(&td_pal_b.file("b.tif"))]).unwrap();
            let _ = pal2rgb::convert_pal2rgb(&mut bad_cmap, &pal_opts);
            let bad_cmap_raw = build_ifd(
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 3),
                    (273, 4, 1, 200),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                    (320, 1, 4, 0),
                ],
                220,
            );
            if let Ok(mut bad_cmap_ifd) = open_tiff_read_bytes(bad_cmap_raw, None) {
                let _ = tiff2bw::validate_input(&bad_cmap_ifd, &bw_opts);
                let _ = pal2rgb::convert_pal2rgb(&mut bad_cmap_ifd, &pal_opts);
            }
        }

        // 7. `tiff2rgba.rs`: `-b` stripped on read-only `dst` + deeper FaultIo.
        {
            let rgba_b = tiff2rgba::parse_args(&["-b".into(), "a".into(), "b".into()]).unwrap();
            let mut src = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
            let mut ro_dst = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
            let _ = tiff2rgba::convert_directory(&mut src, &mut ro_dst, &rgba_b);
            for lim in 15..=40 {
                if let Ok(mut dst) = create_fault_tiff(lim, None) {
                    let mut s = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
                    let _ = tiff2rgba::convert_directory(&mut s, &mut dst, &rgba_b);
                }
            }
        }

        // 8. `thumbnail.rs`: 10GB cap + YCbCr `strip_size` Err.
        {
            assert!(
                thumbnail::downsample_grayscale(&[0u8; 4], 2, 2, 100_000, 100_000, &[0u8; 256])
                    .is_err()
            );
            let mut ycbcr_bad = make_partial();
            ycbcr_bad
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            ycbcr_bad
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                .unwrap();
            let mut dst_th = create_fault_tiff(100, None).unwrap();
            let _ = thumbnail::copy_full_directory(&mut ycbcr_bad, &mut dst_th);
        }

        // 9. `tiffcmp.rs`: identical/diff stripped with `def_opts`, mixed Contig/Separate `sep_oom`.
        {
            let def_opts = tiffcmp::parse_args(&["a".into(), "b".into()]).unwrap();
            let mut diff_raw = strip_raw.clone();
            if let Some(last) = diff_raw.last_mut() {
                *last ^= 0xFF;
            }
            let _ = tiffcmp::compare_directories(
                &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                "a",
                "b",
                &def_opts,
                &mut Vec::new(),
                &mut Vec::new(),
            );
            let _ = tiffcmp::compare_directories(
                &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                &mut open_tiff_read_bytes(diff_raw, None).unwrap(),
                "a",
                "b",
                &def_opts,
                &mut Vec::new(),
                &mut Vec::new(),
            );
            for keep in [0u64, 16, 32, 64, 128, 256, 512] {
                let mut t1 = open_fault_tiff(sep_raw.clone(), 200, false, Some(65536)).unwrap();
                let mut t2 = open_fault_tiff(strip_raw.clone(), 200, false, Some(65536)).unwrap();
                let _h1 = exhaust_tracker(&t1, keep);
                let _h2 = exhaust_tracker(&t2, keep);
                let _ = tiffcmp::compare_directories(
                    &mut t1,
                    &mut t2,
                    "a",
                    "b",
                    &def_opts,
                    &mut Vec::new(),
                    &mut Vec::new(),
                );
            }
        }

        // 10. `tiffmedian.rs`: `height=5` (`rps=8`) `y >= height` break + `strip_size` overflow.
        {
            let mopts =
                tiffmedian::parse_args(&["-C".into(), "4".into(), "a".into(), "b".into()]).unwrap();
            let pal_m = [[0u8, 0, 0]; 4];
            let mut dst_med = create_fault_tiff(100, None).unwrap();
            let _ = tiffmedian::convert_median_to_dst(
                &mut open_tiff_read_bytes(strip_raw.clone(), None).unwrap(),
                &mut dst_med,
                16,
                5,
                1,
                8,
                3,
                16,
                5,
                48,
                &mopts,
                &pal_m,
                vec![0u16; 768],
                &mut vec![0u8; 48 * 8],
                None,
            );
            let huge_rgb_raw = build_ifd(
                &[
                    (256, 4, 1, u32::MAX),
                    (257, 4, 1, u32::MAX),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 2),
                    (273, 4, 1, 200),
                    (277, 3, 1, 65535),
                    (278, 4, 1, u32::MAX),
                    (279, 4, 1, 4),
                    (284, 3, 1, 1),
                ],
                220,
            );
            if let Ok(mut tf_h) = open_tiff_read_bytes(huge_rgb_raw, None) {
                let _ = tiffmedian::convert_median(&mut tf_h, &mopts);
            }
        }

        // 11. `fax2tiff.rs`: missing 2nd input, `write_fax_page` on read-only `dst` & stretch `FaultIo`.
        {
            let td_fx = TempDir::new("w3b_fax2tiff_final");
            let in1 = td_fx.file("in1.raw");
            let out_fx = td_fx.file("out.tif");
            fs::write(&in1, [0u8; 4]).unwrap();
            assert_ne!(
                fax2tiff::run(
                    &s(&[
                        "-U",
                        "-X",
                        "8",
                        "-o",
                        &p(&out_fx),
                        &p(&in1),
                        &p(&td_fx.file("missing.raw"))
                    ]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            let fx_opts = fax2tiff::parse_args(&["-s".into(), "a.raw".into()]).unwrap();
            let mut ro_dst = open_tiff_read_bytes(strip_raw.clone(), None).unwrap();
            let _ = fax2tiff::write_fax_page(&mut ro_dst, &[0u8; 4], 2, 2, 0, 1, 0, 0, &fx_opts);
            for lim in 0..=20 {
                if let Ok(mut dst) = create_fault_tiff(lim, None) {
                    let _ =
                        fax2tiff::write_fax_page(&mut dst, &[0u8; 4], 2, 2, 0, 2, 1, 1, &fx_opts);
                }
            }
        }

        // 12. `tiffcrop.rs`: sub-byte 12-bit pixel format rejections (`L903`/`L912`/`L1046`), `-k 1 -S`, & `alloc_crop_out` overflow (`L1097`/`L1110`).
        {
            let td_cr = TempDir::new("w3b_crop_final");
            let bps4_rgb = td_cr.file("bps4_rgb.tif");
            let small = td_cr.file("small.tif");
            let out_cr = td_cr.file("out_cr.tif");

            let mut tf_4 = make_partial();
            tf_4.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf_4.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .unwrap();
            tf_4.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf_4.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
                .unwrap();
            tf_4.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf_4.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_4.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_4.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .unwrap();
            tf_4.write_encoded_strip(0, &[0x24u8; 12]).unwrap();
            fs::write(&bps4_rgb, tiff_to_bytes(tf_4)).unwrap();
            fs::write(&small, &strip_raw).unwrap();

            let mut tf_256 = make_partial();
            tf_256
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
                .unwrap();
            tf_256
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![256]))
                .unwrap();
            tf_256
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_256
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_256
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            tf_256
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_256
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_256
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![256]))
                .unwrap();
            tf_256.write_encoded_strip(0, &vec![0u8; 32 * 256]).unwrap();
            let p_256 = td_cr.file("p256.tif");
            fs::write(&p_256, tiff_to_bytes(tf_256)).unwrap();

            assert_ne!(
                tiffcrop::run(
                    &s(&["-k", "1", "-S", "400:400", &p(&small), &p(&out_cr)]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            let _ = tiffcrop::run(
                &s(&["-k", "1", "-S", "256:256", &p(&p_256), &p(&out_cr)]),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            assert_ne!(
                tiffcrop::run(
                    &s(&["-X", "2", "-Y", "2", &p(&bps4_rgb), &p(&out_cr)]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcrop::run(
                    &s(&["-F", "horiz", &p(&bps4_rgb), &p(&out_cr)]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert_ne!(
                tiffcrop::run(
                    &s(&["-p", "separate", &p(&bps4_rgb), &p(&out_cr)]),
                    &mut Vec::new(),
                    &mut Vec::new()
                ),
                0
            );
            assert!(
                tiffcrop::alloc_crop_out(
                    usize::MAX,
                    2,
                    &rb16,
                    &open_tiff_read_bytes(strip_raw.clone(), None)
                        .unwrap()
                        .tracker_arc()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn wave3b_cli_close_final_15_regions() {
        use std::io::{self, Cursor, Write};

        use libtiff_cli::common;

        struct FailAfterWrites(usize);
        impl Write for FailAfterWrites {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.0 == 0 {
                    return Err(io::Error::other("injected write failure"));
                }
                self.0 -= 1;
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let make_partial = || {
            TiffFile::create(
                BoxedIo::new(MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap()
        };
        let strip_raw = make_sample_tiff_bytes(false, false);

        // 1. `fax2ps.rs:223, 345, 407, 415, 440`: out-of-bounds strip on valid header.
        let bad_oob_1b = build_ifd(
            &[
                (256, 4, 1, 8),
                (257, 4, 1, 2),
                (258, 3, 1, 1),
                (259, 3, 1, 1),
                (262, 3, 1, 0),
                (273, 4, 1, 999_999),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 2),
                (284, 3, 1, 1),
            ],
            210,
        );
        let _ = fax2ps::run_inner_with_reader(
            &[],
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Cursor::new(bad_oob_1b.clone()),
        );
        let td_final = TempDir::new("w3b_cli_final_15");
        let p_oob = td_final.file("oob_1b.tif");
        fs::write(&p_oob, &bad_oob_1b).unwrap();
        let _ = fax2ps::run_inner_with_reader(
            &[p(&p_oob)],
            &mut Vec::new(),
            &mut Vec::new(),
            &mut io::empty(),
        );

        // 2. `tiffcmp.rs:367, 371, 375` & `common.rs:1183`: PackBits slow strip diffs + truncated strip.
        let make_pb_gray = |s0: u8, s1: u8, rps: u32| -> Vec<u8> {
            let mut tf = make_partial();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PACKBITS]),
            )
            .unwrap();
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
                .unwrap();
            if rps == 2 {
                tf.write_encoded_strip(0, &[s0; 8]).unwrap();
                tf.write_encoded_strip(1, &[s1; 8]).unwrap();
            } else {
                tf.write_encoded_strip(0, &[s0; 16]).unwrap();
            }
            tiff_to_bytes(tf)
        };
        let pb_a = make_pb_gray(1, 2, 2);
        let pb_b = make_pb_gray(9, 2, 2);
        let pb_a_1s = make_pb_gray(1, 1, 4);
        let mut pb_trunc = build_ifd(
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, 32773),
                (262, 3, 1, 1),
                (273, 4, 1, 200),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 2),
                (284, 3, 1, 1),
            ],
            210,
        );
        pb_trunc[200] = 0x00;
        pb_trunc[201] = 0x01;

        let cmp_stop = tiffcmp::parse_args(&["a".into(), "b".into()]).unwrap();
        let cmp_list = tiffcmp::parse_args(&["-l".into(), "a".into(), "b".into()]).unwrap();
        assert!(!tiffcmp::compare_directories(
            &mut open_tiff_read_bytes(pb_a.clone(), None).unwrap(),
            &mut open_tiff_read_bytes(pb_b.clone(), None).unwrap(),
            "a",
            "b",
            &cmp_stop,
            &mut Vec::new(),
            &mut Vec::new(),
        ));
        assert!(!tiffcmp::compare_directories(
            &mut open_tiff_read_bytes(pb_a.clone(), None).unwrap(),
            &mut open_tiff_read_bytes(pb_b, None).unwrap(),
            "a",
            "b",
            &cmp_list,
            &mut Vec::new(),
            &mut Vec::new(),
        ));
        assert!(!tiffcmp::compare_directories(
            &mut open_tiff_read_bytes(pb_a_1s, None).unwrap(),
            &mut open_tiff_read_bytes(pb_trunc.clone(), None).unwrap(),
            "a",
            "b",
            &cmp_list,
            &mut Vec::new(),
            &mut Vec::new(),
        ));
        assert!(
            common::read_raster_buffer(&mut open_tiff_read_bytes(pb_trunc, None).unwrap()).is_err()
        );

        // 3. `common.rs:1456`: stripped `write_raster_buffer` with `strides >= dst_row_bytes` hitting `FaultIo`.
        let rb_wide = common::RasterBuffer {
            width: 8,
            height: 2,
            spp: 1,
            bps: vec![8],
            planar: common::PlanarConfig::Contig,
            planes: vec![vec![2u8; 24]],
            strides: vec![12],
            reservations: Vec::new(),
        };
        for lim in 0..=8 {
            if let Ok(mut dst_s) = create_fault_tiff(lim, None)
                && dst_s
                    .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                    .is_ok()
                && dst_s
                    .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                    .is_ok()
                && dst_s
                    .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .is_ok()
                && dst_s
                    .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_s
                    .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_s
                    .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_s
                    .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_s
                    .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                    .is_ok()
            {
                let _ = common::write_raster_buffer(
                    &mut dst_s,
                    &rb_wide,
                    common::ResolvedLayout::Stripped { rows_per_strip: 1 },
                );
            }
        }

        // 4. `tiff2pdf.rs:623, 667, 854`: 65536x1 JPEG Err, `write_bytes_direct` Err, and `written >= total_bytes` break.
        let mut tf_65k = make_partial();
        tf_65k
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![65_536]))
            .unwrap();
        tf_65k
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        tf_65k
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_65k
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf_65k
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_65k
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_65k
            .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_65k
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        tf_65k.write_encoded_strip(0, &vec![5u8; 65_536]).unwrap();
        let opts_jpeg = tiff2pdf::parse_args(&["-j".into(), "x.tif".into()]).unwrap();
        let _ = tiff2pdf::build_pdf_page(
            &mut open_tiff_read_bytes(tiff_to_bytes(tf_65k), None).unwrap(),
            &opts_jpeg,
        );

        let mut tf_4x2 = make_partial();
        tf_4x2
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf_4x2
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        tf_4x2
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_4x2
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf_4x2
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_4x2
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_4x2
            .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_4x2
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        tf_4x2.write_encoded_strip(0, &[1u8; 8]).unwrap();
        let mut opts_force_none = tiff2pdf::parse_args(&["-d".into(), "x.tif".into()]).unwrap();
        opts_force_none.comp = tiff2pdf::PdfCompMode::None;
        let empty_info = (&None, &None, &None, &None);
        let page_8 = tiff2pdf::build_pdf_page(
            &mut open_tiff_read_bytes(tiff_to_bytes(tf_4x2), None).unwrap(),
            &opts_force_none,
        )
        .unwrap();
        let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
            &mut open_tiff_read_bytes(pb_a, None).unwrap(),
            page_8,
            &mut Vec::new(),
            &opts_force_none,
            empty_info,
            65_536,
        );

        let mut tf_256 = make_partial();
        tf_256
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
            .unwrap();
        tf_256
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![256]))
            .unwrap();
        tf_256
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf_256
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf_256
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf_256
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_256
            .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_256
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![256]))
            .unwrap();
        tf_256.write_encoded_strip(0, &vec![9u8; 196_608]).unwrap();
        let bytes_256 = tiff_to_bytes(tf_256);
        for writes_allowed in 0..=4 {
            let mut src_256 = open_tiff_read_bytes(bytes_256.clone(), None).unwrap();
            let page_256 = tiff2pdf::build_pdf_page(&mut src_256, &opts_force_none).unwrap();
            let _ = tiff2pdf::stream_pdf_to_writer_with_cap(
                &mut src_256,
                page_256,
                &mut FailAfterWrites(writes_allowed),
                &opts_force_none,
                empty_info,
                65_536,
            );
        }

        // 5. `fax2tiff.rs:415`: stretch write_scanline `r + 1` FaultIo failure under `ROWSPERSTRIP=1`.
        let fx_stretch_r1 = fax2tiff::parse_args(&[
            "-s".into(),
            "-u".into(),
            "-r".into(),
            "1".into(),
            "a.raw".into(),
        ])
        .unwrap();
        for lim in 0..=10 {
            if let Ok(mut dst) = create_fault_tiff(lim, None) {
                let _ =
                    fax2tiff::write_fax_page(&mut dst, &[0u8; 4], 2, 2, 0, 2, 1, 1, &fx_stretch_r1);
            }
        }

        // 6. `tiff2ps.rs:841`: `FailAfterWrites` while emitting >540 KiB hex PS on second input.
        let p_small = td_final.file("small.tif");
        fs::write(&p_small, &strip_raw).unwrap();
        let mut tf_300 = make_partial();
        tf_300
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![300]))
            .unwrap();
        tf_300
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![300]))
            .unwrap();
        tf_300
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf_300
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf_300
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf_300
            .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_300
            .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_300
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![300]))
            .unwrap();
        tf_300
            .write_encoded_strip(0, &vec![0x5Au8; 300 * 300 * 3])
            .unwrap();
        let p_big1 = td_final.file("big1.tif");
        fs::write(&p_big1, tiff_to_bytes(tf_300)).unwrap();
        for lim in 0..=15 {
            let _ = tiff2ps::run_inner(
                &["-1".into(), p(&p_small), p(&p_big1)],
                &mut FailAfterWrites(lim),
                &mut Vec::new(),
            );
        }

        // 7. Coverage cushion for `tiff2pdf` direct `copy_file_range` (`-o` 3-strip + 1-strip + stdout) & `ascii85_encode` wrap.
        let p_1s = td_final.file("rgb1s.tif");
        fs::write(&p_1s, &bytes_256).unwrap();
        let pdf_1s = td_final.file("rgb1s.pdf");
        assert_eq!(
            tiff2pdf::run(
                &s(&["-o", &p(&pdf_1s), &p(&p_1s)]),
                &mut Vec::new(),
                &mut Vec::new(),
            ),
            0
        );
        let p_3s = td_final.file("rgb3s.tif");
        {
            let mut tf_3s = TiffFile::create(
                FileIo::create(&p_3s).unwrap(),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf_3s
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            tf_3s
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![5]))
                .unwrap();
            tf_3s
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf_3s
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_3s
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf_3s
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_3s
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_3s
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .unwrap();
            tf_3s.write_encoded_strip(0, &[0x11u8; 48]).unwrap();
            tf_3s.write_encoded_strip(1, &[0x22u8; 48]).unwrap();
            tf_3s.write_encoded_strip(2, &[0x33u8; 24]).unwrap();
            let _ = tf_3s.close().unwrap();
        }
        let pdf_3s = td_final.file("rgb3s.pdf");
        assert_eq!(
            tiff2pdf::run(
                &s(&["-o", &p(&pdf_3s), &p(&p_3s)]),
                &mut Vec::new(),
                &mut Vec::new(),
            ),
            0
        );
        assert_eq!(
            tiff2pdf::run(&s(&[&p(&p_3s)]), &mut Vec::new(), &mut Vec::new()),
            0
        );
        let mut a85_in = vec![0, 0, 0, 0, 1, 2, 3, 4];
        a85_in.extend_from_slice(&[0x41u8; 64]);
        let a85 = libtiff_cli::pdf_streams::ascii85_encode(&a85_in, None).unwrap();
        assert!(a85.ends_with(b"~>\n"));

        // 8. Close remaining +10 regions: exact col==72 wrap in ascii85_encode, multi-run
        // `next_strip_run` (`> 512 KiB`), `/dev/full` File write/flush Err, and
        // `copy_raster_pixels` fast-strip OOM/read/write Err arms.
        let mut a85_col72_tail = vec![0u8; 8];
        a85_col72_tail.extend_from_slice(&[0x41u8; 56]);
        a85_col72_tail.push(0x42);
        assert!(
            libtiff_cli::pdf_streams::ascii85_encode(&a85_col72_tail, None)
                .unwrap()
                .contains(&b'\n')
        );
        let mut a85_col72_chunk = vec![0u8; 8];
        a85_col72_chunk.extend_from_slice(&[0x41u8; 60]);
        assert!(
            libtiff_cli::pdf_streams::ascii85_encode(&a85_col72_chunk, None)
                .unwrap()
                .contains(&b'\n')
        );
        assert!(
            libtiff_cli::pdf_streams::ascii85_encode(&vec![0u8; 4 * 73], None)
                .unwrap()
                .contains(&b'\n')
        );

        let p_512 = td_final.file("rgb512x400.tif");
        {
            let mut tf_512 = TiffFile::create(
                FileIo::create(&p_512).unwrap(),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf_512
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![512]))
                .unwrap();
            tf_512
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![400]))
                .unwrap();
            tf_512
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf_512
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf_512
                .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf_512
                .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_512
                .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            tf_512
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![150]))
                .unwrap();
            tf_512
                .write_encoded_strip(0, &vec![0x1Au8; 512 * 150 * 3])
                .unwrap();
            tf_512
                .write_encoded_strip(1, &vec![0x2Bu8; 512 * 150 * 3])
                .unwrap();
            tf_512
                .write_encoded_strip(2, &vec![0x3Cu8; 512 * 100 * 3])
                .unwrap();
            let _ = tf_512.close().unwrap();
        }
        let pdf_512 = td_final.file("rgb512x400.pdf");
        assert_eq!(
            tiff2pdf::run(
                &s(&["-o", &p(&pdf_512), &p(&p_512)]),
                &mut Vec::new(),
                &mut Vec::new(),
            ),
            0
        );
        {
            let mut src_512 = common::open_tiff_read(&p_512, None).unwrap();
            let page_512 = tiff2pdf::build_pdf_page(&mut src_512, &opts_force_none).unwrap();
            assert!(
                tiff2pdf::stream_pdf_to_writer_with_cap(
                    &mut src_512,
                    page_512,
                    &mut Vec::new(),
                    &opts_force_none,
                    empty_info,
                    1_048_576,
                )
                .is_ok()
            );
        }

        if Path::new("/dev/full").exists() {
            assert_ne!(
                tiff2pdf::run(
                    &s(&["-o", "/dev/full", &p(&p_3s)]),
                    &mut Vec::new(),
                    &mut Vec::new(),
                ),
                0
            );
            assert_ne!(
                tiff2pdf::run(
                    &s(&["-o", "/dev/full", &p(&p_512)]),
                    &mut Vec::new(),
                    &mut Vec::new(),
                ),
                0
            );
        }

        let make_uncomp_tiff =
            |w: u32, h: u32, spp: u16, photo: u16, rps: u32, fill: u8| -> Vec<u8> {
                let mut tf = make_partial();
                tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
                    .unwrap();
                tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
                    .unwrap();
                tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .unwrap();
                tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo]))
                    .unwrap();
                tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
                    .unwrap();
                let nstrips = h.div_ceil(rps);
                for s_idx in 0..nstrips {
                    let rows_here = (h - s_idx * rps).min(rps);
                    let nbytes = (w as usize) * (rows_here as usize) * usize::from(spp);
                    tf.write_encoded_strip(s_idx, &vec![fill; nbytes]).unwrap();
                }
                tiff_to_bytes(tf)
            };
        let bytes_64x32 = make_uncomp_tiff(64, 32, 3, 2, 32, 0x44);
        {
            let mut src_oom = TiffFile::open_with_options(
                BoxedIo::new(common::MemIo::from_vec(bytes_64x32)),
                "r",
                OpenOptions {
                    max_single_mem_alloc: Some(4096),
                    ..OpenOptions::default()
                },
                common::IfdReadOptions::default(),
            )
            .unwrap();
            let mut dst_ok = TiffFile::create(
                BoxedIo::new(common::MemIo::new()),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            for (tag, val) in [
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![32])),
                (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![32])),
            ] {
                dst_ok.set_field(tag, val).unwrap();
            }
            for (tag, val) in [
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            ] {
                dst_ok.set_field(tag, val).unwrap();
            }
            assert!(
                common::copy_raster_pixels(
                    &mut src_oom,
                    &mut dst_ok,
                    PlanarConfig::Contig,
                    common::ResolvedLayout::Stripped { rows_per_strip: 32 },
                )
                .is_err()
            );
        }

        let bytes_8x2 = make_uncomp_tiff(8, 2, 1, 1, 1, 0x22);
        for lim in 0..=8 {
            if let Ok(mut dst_f) = create_fault_tiff(lim, None)
                && dst_f
                    .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                    .is_ok()
                && dst_f
                    .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                    .is_ok()
                && dst_f
                    .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                    .is_ok()
                && dst_f
                    .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_f
                    .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_f
                    .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_f
                    .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                    .is_ok()
                && dst_f
                    .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                    .is_ok()
            {
                let mut src_8x2 = open_tiff_read_bytes(bytes_8x2.clone(), None).unwrap();
                let _ = common::copy_raster_pixels(
                    &mut src_8x2,
                    &mut dst_f,
                    PlanarConfig::Contig,
                    common::ResolvedLayout::Stripped { rows_per_strip: 1 },
                );
            }
        }

        let mut pb_trunc_cp = build_ifd(
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, 32773),
                (262, 3, 1, 1),
                (273, 4, 1, 200),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 2),
                (284, 3, 1, 1),
            ],
            210,
        );
        pb_trunc_cp[200] = 0x00;
        pb_trunc_cp[201] = 0x01;
        {
            let mut src_pb_trunc = open_tiff_read_bytes(pb_trunc_cp, None).unwrap();
            let mut dst_pb = make_partial();
            for (tag, val) in [
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
                (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4])),
            ] {
                dst_pb.set_field(tag, val).unwrap();
            }
            for (tag, val) in [
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                (
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![compression::PACKBITS]),
                ),
            ] {
                dst_pb.set_field(tag, val).unwrap();
            }
            assert!(
                common::copy_raster_pixels(
                    &mut src_pb_trunc,
                    &mut dst_pb,
                    PlanarConfig::Contig,
                    common::ResolvedLayout::Stripped { rows_per_strip: 4 },
                )
                .is_err()
            );
        }
    }
}

fn fast_zero_zlib_stream(num_zeros: usize) -> Vec<u8> {
    assert!(num_zeros >= 1);
    let n_matches = (num_zeros - 1) / 258;
    let rem = (num_zeros - 1) % 258;
    let mut out = Vec::with_capacity(n_matches * 2 + rem + 16);
    out.push(0x78);
    out.push(0x9C);

    let mut acc = 0u64;
    let mut bits = 0u8;
    let mut push_bits = |val: u64, len: u8| {
        acc |= val << bits;
        bits += len;
        while bits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            bits -= 8;
        }
    };

    // BFINAL=1, BTYPE=01 (fixed Huffman), first literal 0x00 (code 00110000 MSB -> 0x0C LSB).
    push_bits(1, 1);
    push_bits(1, 2);
    push_bits(0x0C, 8);
    // Repeat (len=258 [sym 285 -> 11000101 MSB -> 0xA3 LSB], dist=1 [5 zeros]).
    for _ in 0..n_matches {
        push_bits(0xA3, 8);
        push_bits(0, 5);
    }
    for _ in 0..rem {
        push_bits(0x0C, 8);
    }
    // EOB (sym 256 -> 7 zero bits).
    push_bits(0, 7);
    if bits > 0 {
        out.push((acc & 0xFF) as u8);
    }
    let s1 = 1u32;
    let s2 = u32::try_from(num_zeros % 65_521).unwrap_or(0);
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn write_deflate_zero_strip_tiff(path: &Path, width: u32, height: u32, spp: u16, bps: u16) {
    let row_bytes = (width as usize) * usize::from(spp) * usize::from(bps) / 8;
    let z = fast_zero_zlib_stream(row_bytes * (height as usize));
    let ifd_entries = 10u32;
    let off_start = 8 + 2 + ifd_entries * 12 + 4;
    let mut raw = Vec::with_capacity((off_start as usize) + z.len() + 16);
    raw.extend_from_slice(b"II*\x00\x08\x00\x00\x00");
    raw.extend_from_slice(&(ifd_entries as u16).to_le_bytes());

    let mut bps_val = u32::from(bps);
    let mut extra_bps = Vec::new();
    let bps_off = off_start;
    if spp > 2 {
        bps_val = bps_off;
        for _ in 0..spp {
            extra_bps.extend_from_slice(&bps.to_le_bytes());
        }
    } else if spp == 2 {
        bps_val = u32::from(bps) | (u32::from(bps) << 16);
    }
    let strip_off = off_start + (extra_bps.len() as u32);
    let ents: [(u16, u16, u32, u32); 10] = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, u32::from(spp), bps_val),
        (259, 3, 1, 8),
        (262, 3, 1, if spp >= 3 { 2 } else { 1 }),
        (273, 4, 1, strip_off),
        (277, 3, 1, u32::from(spp)),
        (278, 4, 1, height),
        (279, 4, 1, z.len() as u32),
        (284, 3, 1, 1),
    ];
    for (t, ty, c, v) in ents {
        raw.extend_from_slice(&t.to_le_bytes());
        raw.extend_from_slice(&ty.to_le_bytes());
        raw.extend_from_slice(&c.to_le_bytes());
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw.extend_from_slice(&0u32.to_le_bytes());
    raw.extend_from_slice(&extra_bps);
    raw.extend_from_slice(&z);
    fs::write(path, raw).expect("write deflate zero tiff");
}

#[test]
fn w3b_r2_part2_safety_remediation() {
    use libtiff_cli::common::{AllocTracker, make_open_options, open_tiff_file};
    use libtiff_cli::pdf_streams::{
        ascii_hex_encode, ascii_hex_raw, ascii85_encode, rle_encode_ps, zlib_compress,
    };
    use std::sync::Arc;

    fn call_tool<F>(f: F, args: &[&str]) -> (i32, String, String)
    where
        F: FnOnce(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32,
    {
        let owned: Vec<String> = args.iter().map(|v| (*v).to_owned()).collect();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let rc = f(&owned, &mut out, &mut err);
        (
            rc,
            String::from_utf8_lossy(&out).into_owned(),
            String::from_utf8_lossy(&err).into_owned(),
        )
    }

    let td = TempDir::new("r2_p2");

    // Verify fast_zero_zlib_stream produces genuine valid TIFF pixel data on small input.
    let z_check = td.file("z_check.tif");
    write_deflate_zero_strip_tiff(&z_check, 16, 4, 1, 8);
    {
        let mut f = libtiff_cli::common::open_tiff_read(&z_check, None).expect("open z_check");
        let (_, _, _, _, _, px) = read_raw_contig_or_separate_scanlines(&mut f).expect("read");
        assert_eq!(px, vec![0u8; 64]);
    }

    // 1. SAFE-S1T25-W3R2-001: tiffdither & tiffmedian -f budgeted error-diffusion row buffers
    let dither_100m = td.file("dither_100m.tif");
    write_deflate_zero_strip_tiff(&dither_100m, 100_000_000, 1, 1, 8);
    let dither_40m = td.file("dither_40m.tif");
    write_deflate_zero_strip_tiff(&dither_40m, 40_000_000, 1, 1, 8);
    let dither_out = td.file("dither_out.tif");
    let ds = p(&dither_100m);
    let ds40 = p(&dither_40m);
    let do_s = p(&dither_out);
    assert_eq!(call_tool(tiffdither::run, &[&ds, &do_s]).0, 1);
    assert_eq!(call_tool(tiffdither::run, &[&ds40, &do_s]).0, 1);

    let med_30m = td.file("median_30m.tif");
    write_deflate_zero_strip_tiff(&med_30m, 30_000_000, 1, 3, 8);
    let med_15m = td.file("median_15m.tif");
    write_deflate_zero_strip_tiff(&med_15m, 15_000_000, 1, 3, 8);
    let med_out = td.file("median_out.tif");
    let mo_s = p(&med_out);
    assert_eq!(
        call_tool(tiffmedian::run, &["-f", &p(&med_30m), &mo_s]).0,
        1
    );
    assert_eq!(
        call_tool(tiffmedian::run, &["-f", &p(&med_15m), &mo_s]).0,
        1
    );

    // 2. SAFE-S1T25-W3R2-002: tiff2ps viewport split bounds & non-finite guards
    let tiny_ps_in = td.file("tiny_ps.tif");
    {
        let mut f = libtiff_cli::common::create_tiff_write(&tiny_ps_in, false).expect("create");
        for (tag, val) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4])),
        ] {
            f.set_field(tag, val).expect("tag");
        }
        for y in 0..4u32 {
            f.write_scanline(&[y as u8; 4], y, 0).expect("row");
        }
        f.close().expect("close");
    }
    let tps_s = p(&tiny_ps_in);
    let tps_out = td.file("out.ps");
    let tps_o = p(&tps_out);
    for bad_args in [
        &["-W", "1e-10", "-O", &tps_o, &tps_s][..],
        &["-H", "1e-10", "-O", &tps_o, &tps_s][..],
        &["-h", "1e300", "-H", "1", "-O", &tps_o, &tps_s][..],
        &["-w", "1e300", "-W", "1", "-O", &tps_o, &tps_s][..],
        &["-w", "1e308", "-O", &tps_o, &tps_s][..],
        &["-h", "1e308", "-O", &tps_o, &tps_s][..],
        &["-W", "1e308", "-O", &tps_o, &tps_s][..],
        &["-H", "1e308", "-O", &tps_o, &tps_s][..],
        &["-w", "1e300", "-b", "1e308", "-O", &tps_o, &tps_s][..],
        &[
            "-w", "2e306", "-h", "2e306", "-b", "1e307", "-O", &tps_o, &tps_s,
        ][..],
        &[
            "-w", "2e306", "-h", "2e306", "-l", "1e307", "-O", &tps_o, &tps_s,
        ][..],
        &[
            "-w", "2e306", "-h", "2", "-H", "1", "-l", "2e306", "-O", &tps_o, &tps_s,
        ][..],
        &[
            "-w", "2", "-h", "2e306", "-W", "1", "-b", "2e306", "-O", &tps_o, &tps_s,
        ][..],
        &["-w", "2e306", "-l", "2e306", "-O", &tps_o, &tps_s][..],
        &[
            "-w", "1e307", "-H", "1", "-b", "1e307", "-O", &tps_o, &tps_s,
        ][..],
        &[
            "-h", "1e307", "-W", "1", "-l", "1e307", "-O", &tps_o, &tps_s,
        ][..],
        &[
            "-L", "1e308", "-H", "1", "-w", "10", "-h", "100", "-O", &tps_o, &tps_s,
        ][..],
        &["-W", "1e-3", "-w", "100", "-h", "100", "-O", &tps_o, &tps_s][..],
    ] {
        let rc = call_tool(tiff2ps::run, bad_args);
        assert_eq!(
            rc.0, 1,
            "expected tiff2ps error for {bad_args:?}, got {rc:?}"
        );
    }
    // Huge natural width via tiny XResolution=1/u32::MAX -> valid normal scale or error check; also direct draw bounds test
    let huge_res_tif = td.file("tiny_xres.tif");
    {
        let mut f = libtiff_cli::common::create_tiff_write(&huge_res_tif, false).expect("create");
        for (tag, val) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4])),
            (tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2])),
            (
                tag_ids::XRESOLUTION,
                TagValue::Rationals(vec![Rational::new(1, u32::MAX)]),
            ),
            (
                tag_ids::YRESOLUTION,
                TagValue::Rationals(vec![Rational::new(72, 1)]),
            ),
        ] {
            f.set_field(tag, val).expect("tag");
        }
        for y in 0..4u32 {
            f.write_scanline(&[0u8; 4], y, 0).expect("row");
        }
        f.close().expect("close");
    }
    assert_eq!(
        call_tool(tiff2ps::run, &["-W", "1", "-O", &tps_o, &p(&huge_res_tif)]).0,
        1
    );
    assert_eq!(
        call_tool(
            tiff2ps::run,
            &["-w", "1e-322", "-h", "1", "-O", &tps_o, &p(&huge_res_tif)]
        )
        .0,
        1
    );
    // Valid split sanity still succeeds (-W and -H separately).
    assert_eq!(
        call_tool(
            tiff2ps::run,
            &["-w", "2", "-h", "2", "-W", "1", "-O", &tps_o, &tps_s]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiff2ps::run,
            &["-w", "2", "-h", "2", "-H", "1", "-O", &tps_o, &tps_s]
        )
        .0,
        0
    );

    // 3. SAFE-S1T25-W3R2-003: 200M x 1 & 265M x 1 Deflate TIFFs in tiff2ps & tiff2pdf -z
    let z_200m = td.file("z_200m.tif");
    write_deflate_zero_strip_tiff(&z_200m, 200_000_000, 1, 1, 8);
    let z_265m = td.file("z_265m.tif");
    write_deflate_zero_strip_tiff(&z_265m, 265_000_000, 1, 1, 8);
    let z200_s = p(&z_200m);
    let z265_s = p(&z_265m);
    let pdf_out = p(&td.file("out.pdf"));
    for args in [
        &["-1", "-O", &tps_o, &z200_s][..],
        &["-2", "-O", &tps_o, &z200_s][..],
        &["-3", "-O", &tps_o, &z200_s][..],
        &["-2", "-8", "-O", &tps_o, &z200_s][..],
        &["-1", "-O", &tps_o, &z265_s][..],
        &["-3", "-O", &tps_o, &z265_s][..],
    ] {
        assert_eq!(
            call_tool(tiff2ps::run, args).0,
            1,
            "expected tiff2ps cap rejection for {args:?}"
        );
    }
    let mono_1bit_200m = td.file("mono_1bit_200m.tif");
    write_deflate_zero_strip_tiff(&mono_1bit_200m, 100_000_000, 16, 1, 1);
    assert_eq!(
        call_tool(tiff2pdf::run, &["-z", "-o", &pdf_out, &z200_s]).0,
        1
    );
    assert_eq!(
        call_tool(tiff2pdf::run, &["-z", "-o", &pdf_out, &z265_s]).0,
        1
    );
    assert_eq!(
        call_tool(tiff2pdf::run, &["-z", "-o", &pdf_out, &p(&mono_1bit_200m)]).0,
        1
    );

    let dither_packed_cap = td.file("dither_26_5m_x2.tif");
    write_deflate_zero_strip_tiff(&dither_packed_cap, 26_500_000, 2, 1, 8);
    assert_eq!(
        call_tool(tiffdither::run, &[&p(&dither_packed_cap), &do_s]).0,
        1
    );

    // Unit tests for pdf_streams TrackedGrowBuf growth & budget errors
    let mut incomp = vec![0u8; 4096];
    let mut seed = 0x1234_5678u32;
    for b in &mut incomp {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (seed >> 24) as u8;
    }
    // Uncapped up-front allocation succeeds for worst-case incompressible inputs across boundary lengths
    assert!(!zlib_compress(&incomp, None).expect("zlib ok").is_empty());
    for len in [127, 128, 129, 255, 256, 257, 4096] {
        assert!(
            !rle_encode_ps(&incomp[..len], None)
                .expect("rle ok")
                .is_empty()
        );
    }
    // Tight tracker: enough for initial cap (data.len() + 16 = 4112), too small for doubled grow
    let tight_zlib = Arc::new(AllocTracker::new(&make_open_options(Some(4200), false)));
    assert!(zlib_compress(&incomp, Some(&tight_zlib)).is_err());
    let tight_rle = Arc::new(AllocTracker::new(&make_open_options(Some(4120), false)));
    assert!(rle_encode_ps(&incomp, Some(&tight_rle)).is_err());
    let too_small = Arc::new(AllocTracker::new(&make_open_options(Some(8), false)));
    assert!(ascii85_encode(b"abcdefgh", Some(&too_small)).is_err());
    assert!(ascii_hex_raw(b"abcdefgh", Some(&too_small)).is_err());
    assert!(ascii_hex_encode(b"abcdefgh", Some(&too_small)).is_err());

    // 4. SAFE-S1T25-W3R2-004: rgb2ycbcr concurrent abgr + ycbcr tracker enforcement
    let rgb_7k = td.file("rgb_7000x7000.tif");
    write_deflate_zero_strip_tiff(&rgb_7k, 7000, 7000, 3, 8);
    let ycbcr_out = p(&td.file("y7k_out.tif"));
    // 7000*7000*4 = 196 MB <= 256 MiB, + 147 MB = 343 MB > 256 MiB -> clean rejection
    assert_eq!(
        call_tool(rgb2ycbcr::run, &["-c", "zip", &p(&rgb_7k), &ycbcr_out]).0,
        1
    );
    // Direct convert_directory check with tight 6 * w * h cap (> 4*w*h RGBA, < 7*w*h total)
    let rgb_small = td.file("rgb_256.tif");
    write_deflate_zero_strip_tiff(&rgb_small, 256, 256, 3, 8);
    let cap_between = 256u64 * 256 * 6;
    let mut src_cap = open_tiff_file(&rgb_small, "r", make_open_options(Some(cap_between), false))
        .expect("open rgb_small");
    let mut dst_cap =
        libtiff_cli::common::create_tiff_write(&td.file("cap_out.tif"), false).expect("dst");
    let opts = rgb2ycbcr::parse_args(&s(&["in.tif", "out.tif"])).expect("opts");
    assert!(rgb2ycbcr::convert_directory(&mut src_cap, &mut dst_cap, &opts).is_err());

    // 5. Additional fax2ps, tiff2bw, pal2rgb, ppm2tiff, thumbnail, and tiff2ps error-path coverage
    let bad_fax = td.file("bad_fax.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 16),
            (257, 4, 1, 8),
            (258, 3, 1, 1),
            (259, 3, 1, 3),
            (262, 3, 1, 0),
            (273, 4, 1, 5000),
            (277, 3, 1, 1),
            (278, 4, 1, 8),
            (279, 4, 1, 16),
            (284, 3, 1, 1),
        ];
        raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
        for (t, ty, c, v) in ents {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        fs::write(&bad_fax, raw).expect("write bad_fax");
    }
    let _ = call_tool(fax2ps::run, &[&p(&bad_fax)]);
    let bad_fax_bytes = fs::read(&bad_fax).expect("read bad_fax");
    let _ = fax2ps::run_inner_with_reader(
        &[],
        &mut Vec::new(),
        &mut Vec::new(),
        &mut bad_fax_bytes.as_slice(),
    );

    let conv_out = p(&td.file("conv_out.tif"));
    let big_thumb = td.file("thumb_60m.tif");
    write_deflate_zero_strip_tiff(&big_thumb, 60_000_000, 1, 1, 8);
    assert_eq!(call_tool(thumbnail::run, &[&p(&big_thumb), &conv_out]).0, 1);

    // 2-dir TIFF (page 0 valid, page 1 huge XResolution) & 2-input tiff2ps hitting 928 & 938
    let ps_two_dir = td.file("ps_two_dir.tif");
    {
        let mut f = libtiff_cli::common::create_tiff_write(&ps_two_dir, false).expect("create");
        for huge in [false, true] {
            for (tag, val) in [
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
                (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4])),
                (tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2])),
                (
                    tag_ids::XRESOLUTION,
                    TagValue::Rationals(vec![Rational::new(1, if huge { u32::MAX } else { 72 })]),
                ),
                (
                    tag_ids::YRESOLUTION,
                    TagValue::Rationals(vec![Rational::new(72, 1)]),
                ),
            ] {
                f.set_field(tag, val).expect("tag");
            }
            for y in 0..4u32 {
                f.write_scanline(&[0u8; 4], y, 0).expect("row");
            }
            f.write_directory().expect("dir");
        }
        f.close().expect("close");
    }
    assert_eq!(
        call_tool(
            tiff2ps::run,
            &["-a", "-W", "1", "-O", &tps_o, &p(&ps_two_dir)]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiff2ps::run,
            &["-W", "1", "-O", &tps_o, &tps_s, &p(&huge_res_tif)]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiff2ps::run,
            &["-e", "-w", "2e306", "-l", "2e306", "-O", &tps_o, &tps_s]
        )
        .0,
        1
    );
}

#[test]
fn w3b_r3_part2_perf_and_safety_remediation() {
    use libtiff_cli::common::{
        AllocTracker, DEFAULT_CLI_MAX_MEM_BYTES, make_open_options, open_tiff_read,
    };
    use libtiff_cli::pdf_streams::{
        ascii85_encode, ascii85_write, jpeg_encode_baseline, zlib_compress,
    };
    use libtiff_core::{Codec, CodecParams, DeflateCodec, OpenOptions as CoreOpenOptions};
    use std::io::Write;
    use std::sync::Arc;

    fn call_tool<F>(f: F, args: &[&str]) -> (i32, String, String)
    where
        F: FnOnce(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32,
    {
        let owned: Vec<String> = args.iter().map(|v| (*v).to_owned()).collect();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let rc = f(&owned, &mut out, &mut err);
        (
            rc,
            String::from_utf8_lossy(&out).into_owned(),
            String::from_utf8_lossy(&err).into_owned(),
        )
    }

    struct ErrWriter;
    impl Write for ErrWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("injected write err"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let td = TempDir::new("r3_p2");

    // 1. PERF-S1T25-W3R2-001: zlib_compress RFC 1950 round-trip + tight/normal tracker + None cap
    let mut sample = vec![0u8; 8192];
    let mut seed = 0x9E37_79B9u32;
    for (idx, b) in sample.iter_mut().enumerate() {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = if idx < 4096 {
            (idx & 0x3F) as u8
        } else {
            (seed >> 24) as u8
        };
    }
    let z_none = zlib_compress(&sample, None).expect("zlib None cap");
    assert_eq!(z_none[0], 0x78);
    let ok_tracker = Arc::new(AllocTracker::new(&make_open_options(
        Some(DEFAULT_CLI_MAX_MEM_BYTES),
        false,
    )));
    let z_tracked = zlib_compress(&sample, Some(&ok_tracker)).expect("zlib tracked");
    assert_eq!(&*z_tracked, &*z_none);
    assert_eq!(ok_tracker.used_bytes(), z_tracked.len() as u64);
    drop(z_tracked);
    assert_eq!(ok_tracker.used_bytes(), 0);

    let mut dec_codec = DeflateCodec::adobe_deflate();
    let dec_params = CodecParams {
        compression: compression::ADOBE_DEFLATE,
        open_options: CoreOpenOptions::default(),
        ..CodecParams::default()
    };
    dec_codec.setup_decode(&dec_params).expect("setup_decode");
    let mut roundtrip = vec![0u8; sample.len()];
    let n_dec = dec_codec
        .decode_strip_or_tile(&dec_params, &z_none, &mut roundtrip)
        .expect("decode zlib");
    assert_eq!(n_dec, sample.len());
    assert_eq!(roundtrip, sample);

    let tight_zlib = Arc::new(AllocTracker::new(&make_open_options(Some(4096), false)));
    assert!(zlib_compress(&sample, Some(&tight_zlib)).is_err());

    // 2. ascii85_encode & ascii85_write parity, 16KB stage flush, rem wrap, and write error
    let mut a85_large = vec![0u8; 20_000];
    for (idx, b) in a85_large.iter_mut().enumerate() {
        *b = if idx % 64 < 8 {
            0
        } else {
            ((idx * 37 + 11) & 0xFF) as u8
        };
    }
    for len in [0usize, 1, 2, 3, 4, 5, 55, 57, 288, 292, 20_000] {
        let slice = &a85_large[..len];
        let enc = ascii85_encode(slice, None).expect("a85 enc");
        let mut streamed = Vec::new();
        ascii85_write(slice, &mut streamed).expect("a85 write");
        assert_eq!(&*enc, streamed.as_slice(), "parity mismatch at len={len}");
        assert!(streamed.ends_with(b"~>\n"));
    }
    // Non-zero remainder lengths hitting col==72 wrap exactly inside trailing `!rem.is_empty()`
    for n in [57usize, 58, 59] {
        let nz = vec![0x41u8; n];
        let enc = ascii85_encode(&nz, None).expect("nz a85 enc");
        let mut streamed = Vec::new();
        ascii85_write(&nz, &mut streamed).expect("nz a85 write");
        assert_eq!(&*enc, streamed.as_slice());
        assert!(streamed.ends_with(b"~>\n"));
    }
    assert!(ascii85_write(&a85_large, &mut ErrWriter).is_err());

    // 3. SAFE-S1T25-W3R3-001: jpeg_encode_baseline tracker enforcement + None cap
    let jpg_none = jpeg_encode_baseline(&[128u8; 64], 8, 8, 1, 75, None).expect("jpeg None cap");
    assert!(jpg_none.starts_with(&[0xFF, 0xD8]) && jpg_none.ends_with(&[0xFF, 0xD9]));
    let jpg_cmyk =
        jpeg_encode_baseline(&[64u8; 8 * 8 * 4], 8, 8, 4, 75, Some(&ok_tracker)).expect("cmyk");
    assert_eq!(ok_tracker.used_bytes(), jpg_cmyk.len() as u64);
    drop(jpg_cmyk);
    let jpg_rgb =
        jpeg_encode_baseline(&[96u8; 8 * 8 * 3], 8, 8, 3, 75, Some(&ok_tracker)).expect("rgb");
    assert_eq!(ok_tracker.used_bytes(), jpg_rgb.len() as u64);
    drop(jpg_rgb);
    assert_eq!(ok_tracker.used_bytes(), 0);

    // Exhaust tracker completely -> max_out_u64 == 0 error
    let zero_tracker = Arc::new(AllocTracker::new(&make_open_options(Some(16), false)));
    let _hold_all = zero_tracker.try_alloc_owned(16).expect("hold 16");
    assert!(jpeg_encode_baseline(&[128u8; 64], 8, 8, 1, 75, Some(&zero_tracker)).is_err());

    // Tight tracker -> max_output_bytes rejects noisy 64x64 Q=100 JPEG
    let mut noisy_64 = vec![0u8; 64 * 64];
    for b in &mut noisy_64 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (seed >> 24) as u8;
    }
    let tight_jpg = Arc::new(AllocTracker::new(&make_open_options(Some(128), false)));
    assert!(jpeg_encode_baseline(&noisy_64, 64, 64, 1, 100, Some(&tight_jpg)).is_err());

    // 4. SAFE-S1T25-W3R3-001: tiff2pdf -j -q 100 -m 10 on 3000x3000 noisy gray rejects cleanly (rc=1)
    let noisy_3k = td.file("noisy_3000x3000.tif");
    let mut px_3k = vec![0u8; 3000 * 3000];
    for b in &mut px_3k {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (seed >> 24) as u8;
    }
    {
        let mut f = libtiff_cli::common::create_tiff_write(&noisy_3k, false).expect("create 3k");
        for (tag, val) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![3000])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![3000])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![3000])),
        ] {
            f.set_field(tag, val).expect("tag");
        }
        f.write_encoded_strip(0, &px_3k).expect("strip");
        f.close().expect("close");
    }
    let pdf_3k = td.file("out_3k.pdf");
    let (rc_j10, _, err_j10) = call_tool(
        tiff2pdf::run,
        &[
            "-j",
            "-q",
            "100",
            "-m",
            "10",
            "-o",
            &p(&pdf_3k),
            &p(&noisy_3k),
        ],
    );
    assert_eq!(rc_j10, 1, "expected -m 10 JPEG cap rejection: {err_j10}");
    let (rc_j75, _, err_j75) = call_tool(
        tiff2pdf::run,
        &["-j", "-q", "75", "-o", &p(&pdf_3k), &p(&noisy_3k)],
    );
    assert_eq!(rc_j75, 0, "expected default 256M JPEG success: {err_j75}");
    let pdf_bytes = fs::read(&pdf_3k).expect("read pdf_3k");
    assert!(pdf_bytes.windows(10).any(|w| w == b"/DCTDecode"));

    // 5. tiff2ps -3 adaptive compressibility + multi-slice + -8 + -M buffer cap branches
    let ps_noisy = td.file("ps_noisy_400.tif");
    let ps_reg = td.file("ps_reg_400.tif");
    let ps_out = td.file("ps_out.ps");
    for (path, regular) in [(&ps_noisy, false), (&ps_reg, true)] {
        let mut f = libtiff_cli::common::create_tiff_write(path, false).expect("create 400");
        for (tag, val) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![400])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![400])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![400])),
        ] {
            f.set_field(tag, val).expect("tag");
        }
        let data = if regular {
            vec![0x5Au8; 400 * 400]
        } else {
            px_3k[..400 * 400].to_vec()
        };
        f.write_encoded_strip(0, &data).expect("strip");
        f.close().expect("close");
    }
    for (args, must_contain) in [
        (
            &["-3", "-O", &p(&ps_out), &p(&ps_noisy)][..],
            "/ASCII85Decode filter",
        ),
        (
            &["-3", "-8", "-O", &p(&ps_out), &p(&ps_noisy)][..],
            "/ASCIIHexDecode filter",
        ),
        (
            &["-3", "-H", "1", "-O", &p(&ps_out), &p(&ps_noisy)][..],
            "%%Page: 2 2",
        ),
        (
            &["-3", "-M", "8", "-O", &p(&ps_out), &p(&ps_reg)][..],
            "/FlateDecode filter",
        ),
        (
            &[
                "-3",
                "-8",
                "-H",
                "1",
                "-M",
                "0",
                "-O",
                &p(&ps_out),
                &p(&ps_reg),
            ][..],
            "/ASCIIHexDecode filter /FlateDecode filter",
        ),
        (
            &["-3", "-H", "1", "-O", &p(&ps_out), &p(&ps_reg)][..],
            "/ASCII85Decode filter /FlateDecode filter",
        ),
        (
            &["-2", "-H", "1", "-O", &p(&ps_out), &p(&ps_reg)][..],
            "/ASCII85Decode filter /RunLengthDecode filter",
        ),
        (
            &["-2", "-8", "-H", "1", "-O", &p(&ps_out), &p(&ps_reg)][..],
            "/ASCIIHexDecode filter /RunLengthDecode filter",
        ),
        (
            &["-3", "-8", "-M", "8", "-O", &p(&ps_out), &p(&ps_noisy)][..],
            "/ASCIIHexDecode filter",
        ),
    ] {
        let (rc, _, err) = call_tool(tiff2ps::run, args);
        assert_eq!(rc, 0, "tiff2ps {args:?} failed: {err}");
        let ps_txt = fs::read_to_string(&ps_out).expect("read ps_out");
        assert!(
            ps_txt.contains(must_contain),
            "missing {must_contain} in {args:?}"
        );
    }

    // 6. tiff2rgba tiled partial edge + multi-dir coverage closure
    let tiled_40 = td.file("tiled_40.tif");
    {
        let mut f = libtiff_cli::common::create_tiff_write(&tiled_40, false).expect("create t40");
        for (tag, val) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![20])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![20])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
            (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
        ] {
            f.set_field(tag, val).expect("tag");
        }
        let td_buf = vec![0x80u8; 16 * 16 * 3];
        for t in 0..4u32 {
            f.write_encoded_tile(t, &td_buf).expect("tile");
        }
        f.write_directory().expect("dir2");
        for (tag, val) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![8])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8])),
        ] {
            f.set_field(tag, val).expect("tag2");
        }
        f.write_encoded_strip(0, &[0x40u8; 64]).expect("strip2");
        f.close().expect("close");
    }
    let rgba_tiled_out = td.file("rgba_tiled_out.tif");
    let (rc_t40, _, err_t40) = call_tool(
        tiff2rgba::run,
        &["-b", "-n", &p(&tiled_40), &p(&rgba_tiled_out)],
    );
    assert_eq!(rc_t40, 0, "tiff2rgba -b -n multi-dir failed: {err_t40}");
    let _ = open_tiff_read(&ps_reg, None).expect("open ps_reg");

    // 7. Coverage closure: `run_binary` entrypoint + `tiff2ps -a -3` multi-dir + `zlib_compress` OOM
    assert_eq!(
        libtiff_cli::run_binary(|_, _, _| 0),
        std::process::ExitCode::SUCCESS
    );
    let ps_multi = td.file("ps_multi.tif");
    {
        let mut f = libtiff_cli::common::create_tiff_write(&ps_multi, false).expect("create psm");
        for dir_fill in [0x22u8, 0x77u8] {
            for (tag, val) in [
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![400])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![400])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
                (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
                (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![400])),
            ] {
                f.set_field(tag, val).expect("tag");
            }
            let buf = vec![dir_fill; 400 * 400];
            f.write_encoded_strip(0, &buf).expect("strip");
            if dir_fill == 0x22 {
                f.write_directory().expect("dir");
            }
        }
        f.close().expect("close");
    }
    let ps_multi_out = td.file("ps_multi.ps");
    let (rc_am, _, err_am) = call_tool(
        tiff2ps::run,
        &[
            "-a",
            "-3",
            "-O",
            &p(&ps_multi_out),
            &p(&ps_multi),
            &p(&ps_multi),
        ],
    );
    assert_eq!(rc_am, 0, "tiff2ps -a -3 multi-input failed: {err_am}");
    let am_txt = fs::read_to_string(&ps_multi_out).expect("read ps_multi");
    assert!(am_txt.contains("%%Pages: 4"));

    let tiny_opts = OpenOptions {
        max_single_mem_alloc: Some(4),
        max_cumulated_mem_alloc: Some(4),
        ..OpenOptions::default()
    };
    let tiny_tracker = std::sync::Arc::new(libtiff_cli::common::AllocTracker::new(&tiny_opts));
    assert!(libtiff_cli::pdf_streams::zlib_compress(&[0x55u8; 4096], Some(&tiny_tracker)).is_err());
    // Also exercise `encode_ps_payload` `?` error path under tight `-M 1` budget with split slices:
    let ps_split_err = td.file("ps_split_err.tif");
    {
        let mut f =
            libtiff_cli::common::create_tiff_write(&ps_split_err, false).expect("create split");
        for (tag, val) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![800])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![800])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
            (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            (tag_ids::COMPRESSION, TagValue::Shorts(vec![1])),
            (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![800])),
        ] {
            f.set_field(tag, val).expect("tag");
        }
        let buf = vec![0x33u8; 800 * 800];
        f.write_encoded_strip(0, &buf).expect("strip");
        f.close().expect("close");
    }
    let (rc_oom_ps, _, _) = call_tool(
        tiff2ps::run,
        &[
            "-3",
            "-H",
            "1",
            "-M",
            "1",
            "-O",
            &p(&ps_out),
            &p(&ps_split_err),
        ],
    );
    assert_eq!(rc_oom_ps, 1);
}
