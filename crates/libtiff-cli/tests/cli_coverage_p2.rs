// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, CLI option, error-path, subprocess binary (`src/bin/*`),
//! and branch coverage tests for all 13 Stage 1 Part 2 tools.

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
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use libtiff_cli::common::{
    BoxedIo, ContainerFormat, FileIo, FillOrder, Group3Options, IfdReadOptions, MemIo, OpenOptions,
    Photometric, PlanarConfig, Rational, SRational, SampleFormat, TagValue, TiffError, TiffFile,
    TiffIo, compression, ensure_rgba_ready, get_string, open_tiff_read_bytes,
    parse_compression_spec_allowed, parse_f64_arg, parse_i32_arg, parse_pos_u32, parse_u64_arg,
    read_directory_as_rgba, read_raw_contig_or_separate_scanlines, resolve_rows_per_strip, set_tag,
    set_tags, tag_ids, write_scanlines, write_separate_scanlines,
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
            "libtiff_cli2_unit_{label}_{}_{}",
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

fn run_fn(
    f: fn(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32,
    args: &[&str],
) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = f(&s(args), &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn write_simple_tiff(
    path: &Path,
    width: u32,
    height: u32,
    spp: u16,
    bps: u16,
    photo: Photometric,
    planar: PlanarConfig,
    comp: u16,
    pixels: &[u8],
) {
    let io = BoxedIo::new(FileIo::create(path).unwrap());
    let mut f =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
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
    f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height.max(1)]))
        .unwrap();
    if photo == Photometric::Palette {
        let mut cmap = vec![0u16; 3 * (1usize << bps)];
        for i in 0..(1usize << bps) {
            cmap[i] = (((i * 17) & 0xff) as u16) * 257;
            cmap[(1usize << bps) + i] = (((255usize.saturating_sub(i * 15)) & 0xff) as u16) * 257;
            cmap[2 * (1usize << bps) + i] = (((i * 9) & 0xff) as u16) * 257;
        }
        f.set_field(tag_ids::COLORMAP, TagValue::Shorts(cmap))
            .unwrap();
    }
    let w = width as usize;
    let h = height as usize;
    let row_bytes = (w * usize::from(spp) * usize::from(bps)).div_ceil(8);
    for y in 0..h {
        f.write_scanline(&pixels[y * row_bytes..(y + 1) * row_bytes], y as u32, 0)
            .unwrap();
    }
    f.close().unwrap();
}

#[test]
fn test_all_13_bin_subprocesses_help_and_error() {
    let bins = [
        ("tiff2rgba", env!("CARGO_BIN_EXE_tiff2rgba"), "-h", 0),
        ("tiff2bw", env!("CARGO_BIN_EXE_tiff2bw"), "-h", 0),
        ("tiffdither", env!("CARGO_BIN_EXE_tiffdither"), "-h", 0),
        ("tiffmedian", env!("CARGO_BIN_EXE_tiffmedian"), "-h", 0),
        ("tiff2ps", env!("CARGO_BIN_EXE_tiff2ps"), "--help", 0),
        ("tiff2pdf", env!("CARGO_BIN_EXE_tiff2pdf"), "-h", 0),
        ("fax2tiff", env!("CARGO_BIN_EXE_fax2tiff"), "-h", 0),
        ("fax2ps", env!("CARGO_BIN_EXE_fax2ps"), "-h", 0),
        ("pal2rgb", env!("CARGO_BIN_EXE_pal2rgb"), "-h", 0),
        ("ppm2tiff", env!("CARGO_BIN_EXE_ppm2tiff"), "-h", 0),
        ("raw2tiff", env!("CARGO_BIN_EXE_raw2tiff"), "-h", 0),
        ("rgb2ycbcr", env!("CARGO_BIN_EXE_rgb2ycbcr"), "--help", 0),
        ("thumbnail", env!("CARGO_BIN_EXE_thumbnail"), "--help", 0),
    ];
    for (name, exe, flag, want_code) in bins {
        let out = Command::new(exe).arg(flag).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(want_code),
            "{name} {flag} exited {:?}, stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.stdout.is_empty(),
            "{name} {flag} produced empty stdout"
        );

        // Trigger error exit path via invalid flag
        let err = Command::new(exe).arg("-@invalid").output().unwrap();
        assert_eq!(
            err.status.code(),
            Some(1),
            "{name} invalid flag should exit 1"
        );
    }

    // Exercise fax2ps stdin reading (valid 1-bit TIFF, corrupt stdin, and empty stdin).
    let fax_bin = env!("CARGO_BIN_EXE_fax2ps");
    let stdin_dir = TempDir::new("fax2ps_stdin");
    let fax_in_tif = stdin_dir.file("fax_in.tif");
    write_simple_tiff(
        &fax_in_tif,
        16,
        2,
        1,
        1,
        Photometric::MinIsWhite,
        PlanarConfig::Contig,
        compression::CCITT_FAX4,
        &[0u8; 4],
    );
    let fax_bytes = fs::read(&fax_in_tif).unwrap();
    for payload in [fax_bytes.as_slice(), b"not a tiff", b""] {
        let mut child = Command::new(fax_bin)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write as _;
        child.stdin.take().unwrap().write_all(payload).unwrap();
        let out = child.wait_with_output().unwrap();
        assert_eq!(out.status.code(), Some(0));
    }

    // Exercise -W with corrupt & empty stdin, plus valid-header/missing-ImageWidth TIFF on stdin (fax2ps.rs:385-397).
    let mut pure_no_w = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    pure_no_w.extend_from_slice(&2u16.to_le_bytes());
    pure_no_w.extend_from_slice(&[257u16, 4].map(u16::to_le_bytes).concat());
    pure_no_w.extend_from_slice(&[1u32, 2].map(u32::to_le_bytes).concat());
    pure_no_w.extend_from_slice(&[259u16, 3].map(u16::to_le_bytes).concat());
    pure_no_w.extend_from_slice(&[1u32, 1].map(u32::to_le_bytes).concat());
    pure_no_w.extend_from_slice(&0u32.to_le_bytes());
    for (args, payload) in [
        (vec!["-w"], b"not a tiff".as_slice()),
        (vec!["-w"], b"".as_slice()),
        (vec![], pure_no_w.as_slice()),
    ] {
        let mut child = Command::new(fax_bin)
            .args(&args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write as _;
        child.stdin.take().unwrap().write_all(payload).unwrap();
        let out = child.wait_with_output().unwrap();
        assert_eq!(out.status.code(), Some(0));
    }
}

#[test]
fn test_common_compression_and_error_paths() {
    let dir = TempDir::new("errors");
    let bad = dir.file("nonexistent.tif");
    let rgb = dir.file("rgb.tif");
    let out = dir.file("out.tif");
    write_simple_tiff(
        &rgb,
        8,
        8,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[100u8; 8 * 8 * 3],
    );

    // Help flags & arg error cases for all 13 entry points.
    assert_eq!(run_fn(tiff2rgba::run, &["-h"]).0, 0);
    assert_eq!(
        run_fn(
            tiff2rgba::run,
            &["-M", "0", "-B", "10", "-t", "4", &p(&rgb), &p(&out)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(tiff2rgba::run, &["-c", "zip:2", &p(&rgb), &p(&out)]).0,
        0
    );
    assert_eq!(
        run_fn(tiff2rgba::run, &["-c", "g4", &p(&rgb), &p(&out)]).0,
        1
    ); // g4 unsupported by tiff2rgba
    assert_eq!(
        run_fn(tiff2rgba::run, &["-c", "bogus", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2rgba::run, &["-r", "0", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2rgba::run, &["-B", "bad", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(run_fn(tiff2rgba::run, &[&p(&bad), &p(&out)]).0, 1);
    assert_eq!(run_fn(tiff2rgba::run, &["only_one"]).0, 1);

    assert_eq!(run_fn(tiff2bw::run, &["-h"]).0, 0);
    assert_eq!(
        run_fn(tiff2bw::run, &["-R", "120", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2bw::run, &["-G", "abc", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(run_fn(tiff2bw::run, &["-B", "10"]).0, 1);
    assert_eq!(
        run_fn(tiff2bw::run, &["-c", "g3:1d", &p(&rgb), &p(&out)]).0,
        1
    ); // g3 needs 1-bit input
    assert_eq!(run_fn(tiff2bw::run, &[&p(&bad), &p(&out)]).0, 1);

    // tiffdither errors & threshold/fillorder variants
    let gray = dir.file("gray.tif");
    write_simple_tiff(
        &gray,
        8,
        8,
        1,
        8,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        &[128u8; 64],
    );
    assert_eq!(
        run_fn(tiffdither::run, &["-t", "300", &p(&gray), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(tiffdither::run, &["-f", "bogus", &p(&gray), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(
            tiffdither::run,
            &[
                "-f",
                "msb2lsb",
                "-c",
                "g3:2d:fill",
                "-r",
                "4",
                &p(&gray),
                &p(&out)
            ]
        )
        .0,
        0
    );
    assert_eq!(run_fn(tiffdither::run, &[&p(&rgb), &p(&out)]).0, 1); // non-grayscale input

    // tiffmedian errors & predictor
    assert_eq!(
        run_fn(tiffmedian::run, &["-C", "1", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(tiffmedian::run, &["-c", "lzw:2", &p(&rgb), &p(&out)]).0,
        0
    );
    assert_eq!(run_fn(tiffmedian::run, &[&p(&gray), &p(&out)]).0, 1); // non-RGB input

    // pal2rgb errors & 4-bit palette
    let pal4 = dir.file("pal4.tif");
    write_simple_tiff(
        &pal4,
        8,
        4,
        1,
        4,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        &[0x12u8; 16],
    );
    assert_eq!(
        run_fn(pal2rgb::run, &["-p", "bad", &p(&pal4), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(pal2rgb::run, &["-C", "32", &p(&pal4), &p(&out)]).0,
        1
    );
    assert_eq!(run_fn(pal2rgb::run, &["-C", "8", &p(&pal4), &p(&out)]).0, 0);
    assert_eq!(run_fn(pal2rgb::run, &[&p(&rgb), &p(&out)]).0, 1); // not palette

    // rgb2ycbcr errors
    assert_eq!(
        run_fn(rgb2ycbcr::run, &["-h", "3", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(rgb2ycbcr::run, &["-v", "8", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(run_fn(rgb2ycbcr::run, &["only1"]).0, 1);
    assert_eq!(run_fn(rgb2ycbcr::run, &[&p(&bad), &p(&out)]).0, 1);

    // thumbnail errors
    assert_eq!(
        run_fn(thumbnail::run, &["-c", "badcurve", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(thumbnail::run, &["-w", "0", &p(&rgb), &p(&out)]).0,
        1
    );
    assert_eq!(run_fn(thumbnail::run, &[&p(&bad), &p(&out)]).0, 1);
}

#[test]
fn test_ppm2tiff_and_raw2tiff_edge_cases() {
    let dir = TempDir::new("netpbm_raw");
    let out = dir.file("out.tif");

    // 16-bit P5 & P6 Netpbm + ASCII P3 rejection + truncation error
    let mut p5_16 = b"P5\n4 3\n65535\n".to_vec();
    for v in 0..12u16 {
        p5_16.extend_from_slice(&(v * 4000).to_be_bytes());
    }
    let p5_16_path = dir.file("p5_16.pgm");
    fs::write(&p5_16_path, &p5_16).unwrap();
    assert_eq!(
        run_fn(ppm2tiff::run, &["-c", "none", &p(&p5_16_path), &p(&out)]).0,
        0
    );

    let mut p6_16 = b"P6\n4 3\n65535\n".to_vec();
    for v in 0..36u16 {
        p6_16.extend_from_slice(&(v * 1500).to_be_bytes());
    }
    let p6_16_path = dir.file("p6_16.ppm");
    fs::write(&p6_16_path, &p6_16).unwrap();
    assert_eq!(
        run_fn(ppm2tiff::run, &["-c", "none", &p(&p6_16_path), &p(&out)]).0,
        0
    );

    let ascii_p3 = dir.file("ascii.ppm");
    fs::write(&ascii_p3, b"P3\n2 2\n255\n0 0 0 1 1 1 2 2 2 3 3 3\n").unwrap();
    let (code, _, err) = run_fn(ppm2tiff::run, &[&p(&ascii_p3), &p(&out)]);
    assert_eq!(code, 1);
    assert!(err.contains("Not a PPM file"));
    assert_eq!(
        run_fn(ppm2tiff::run, &["-R", "0", &p(&p6_16_path), &p(&out)]).0,
        1
    );

    // raw2tiff all data types and photometric modes + errors
    let big_raw = dir.file("big.raw");
    fs::write(&big_raw, vec![0x42u8; 4 * 4 * 8 * 4]).unwrap();
    for dt in [
        "byte", "sbyte", "short", "sshort", "long", "slong", "float", "double",
    ] {
        for ph in [
            "miniswhite",
            "minisblack",
            "rgb",
            "cmyk",
            "ycbcr",
            "cielab",
            "icclab",
            "itulab",
        ] {
            let b = match ph {
                "rgb" | "ycbcr" | "cielab" | "icclab" | "itulab" => "3",
                "cmyk" => "4",
                _ => "1",
            };
            let code = run_fn(
                raw2tiff::run,
                &[
                    "-M",
                    "-w",
                    "4",
                    "-l",
                    "4",
                    "-b",
                    b,
                    "-d",
                    dt,
                    "-p",
                    ph,
                    "-c",
                    "none",
                    &p(&big_raw),
                    &p(&out),
                ],
            )
            .0;
            assert_eq!(code, 0, "raw2tiff {dt}/{ph} failed");
        }
    }
    assert_eq!(
        run_fn(raw2tiff::run, &["-d", "badtype", &p(&big_raw), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(raw2tiff::run, &["-p", "badphoto", &p(&big_raw), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(raw2tiff::run, &["-i", "bad", &p(&big_raw), &p(&out)]).0,
        1
    );
    assert_eq!(
        run_fn(
            raw2tiff::run,
            &["-H", "999999", "-w", "4", "-l", "4", &p(&big_raw), &p(&out)]
        )
        .0,
        1
    );
}

#[test]
fn test_tiff2ps_tiff2pdf_fax2tiff_fax2ps_branches() {
    let dir = TempDir::new("ps_pdf_fax");
    let bi = dir.file("bi.tif");
    write_simple_tiff(
        &bi,
        16,
        16,
        1,
        1,
        Photometric::MinIsWhite,
        PlanarConfig::Contig,
        compression::NONE,
        &[0xAAu8; 32],
    );
    let pal = dir.file("pal.tif");
    write_simple_tiff(
        &pal,
        16,
        16,
        1,
        8,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        &vec![7u8; 256],
    );
    let cmyk = dir.file("cmyk.tif");
    write_simple_tiff(
        &cmyk,
        12,
        12,
        4,
        8,
        Photometric::Separated,
        PlanarConfig::Contig,
        compression::NONE,
        &vec![20u8; 12 * 12 * 4],
    );

    // tiff2ps flags: -m imagemask, -D -T duplex, -r 90/180/270/auto, -W/-H tiling, -P L/P, -x/-y, -a, -d
    let out_ps = dir.file("out.ps");
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &[
                "-2",
                "-m",
                "-D",
                "-T",
                "-r",
                "90",
                "-P",
                "L",
                "-i",
                "0",
                "-t",
                "doc",
                "-C",
                "me",
                "-b",
                "0.1",
                "-l",
                "0.1",
                "-x",
                "-z",
                "-O",
                &p(&out_ps),
                &p(&bi),
            ],
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &[
                "-1",
                "-p",
                "-a",
                "-r",
                "180",
                "-P",
                "P",
                "-y",
                "-H",
                "0.05",
                "-O",
                &p(&out_ps),
                &p(&pal),
            ],
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-2", "-W", "0.05", "-H", "0.05", &p(&pal)],).0,
        1
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-2", "-r", "270", "-d", "0", &p(&bi)]).0,
        0
    );
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-3", "-r", "auto", "-O", &p(&out_ps), &p(&pal)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-W", "1", "-L", "0.5", &p(&bi)]).0,
        1
    );
    assert_eq!(run_fn(tiff2ps::run, &["-r", "45", &p(&bi)]).0, 1);
    assert_eq!(run_fn(tiff2ps::run, &["-P", "X", &p(&bi)]).0, 1);
    assert_eq!(run_fn(tiff2ps::run, &["-h"]).0, 1); // -h expects argument in tiff2ps

    // tiff2pdf flags: -j JPEG, -d G4 & uncompressed, -i, -b, -F, -f, -u m -r o, CMYK, Palette
    let out_pdf = dir.file("out.pdf");
    assert_eq!(
        run_fn(
            tiff2pdf::run,
            &[
                "-j",
                "-q",
                "75",
                "-F",
                "-f",
                "-i",
                "-b",
                "-u",
                "m",
                "-x",
                "100",
                "-y",
                "100",
                "-r",
                "o",
                "-e",
                "20261124120000",
                "-m",
                "64",
                "-o",
                &p(&out_pdf),
                &p(&pal),
            ],
        )
        .0,
        0
    );
    assert!(run_sys_ok("/usr/bin/pdfinfo", &[&p(&out_pdf)]));
    assert_eq!(
        run_fn(
            tiff2pdf::run,
            &[
                "-d",
                "-n",
                "-w",
                "4",
                "-l",
                "5",
                "-o",
                &p(&out_pdf),
                &p(&bi)
            ]
        )
        .0,
        0
    );
    assert!(run_sys_ok("/usr/bin/pdfinfo", &[&p(&out_pdf)]));
    assert_eq!(
        run_fn(tiff2pdf::run, &["-d", "-o", &p(&out_pdf), &p(&cmyk)]).0,
        0
    );
    assert!(run_sys_ok("/usr/bin/pdfinfo", &[&p(&out_pdf)]));
    assert_eq!(run_fn(tiff2pdf::run, &["-q", "0", &p(&bi)]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &["-p", "unknownpaper", &p(&bi)]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &["-u", "x", &p(&bi)]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &["-r", "x", &p(&bi)]).0, 1);

    // fax2tiff uncompressed (-U), 2D (-2 / -6), -A, -s stretch, -8/-u/-5/-p/-c/-m/-l/-z/-v, -r -1
    let raw_uncomp = dir.file("raw_u.fax");
    fs::write(&raw_uncomp, vec![0x3Cu8; 4 * 8]).unwrap();
    let fax_tif = dir.file("fax_out.tif");
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-M",
                "-B",
                "-X",
                "32",
                "-R",
                "98",
                "-s",
                "-8",
                "-c",
                "-m",
                "-z",
                "-v",
                "-r",
                "-1",
                "-o",
                &p(&fax_tif),
                &p(&raw_uncomp),
            ],
        )
        .0,
        0
    );
    // Also G3 1D/2D output modes (-7, -5, -p, -u, -L, -W)
    let g3_tif = dir.file("fax_g3.tif");
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-L",
                "-W",
                "-X",
                "32",
                "-7",
                "-5",
                "-p",
                "-f",
                "-l",
                "-o",
                &p(&g3_tif),
                &p(&raw_uncomp)
            ],
        )
        .0,
        0
    );
    let (_, _, _, _, _, _) = {
        let io = BoxedIo::new(FileIo::open(&g3_tif).unwrap());
        let mut f =
            TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
                .unwrap();
        let _ = FillOrder::Lsb2Msb;
        let _ = Group3Options::from_bits(0);
        let _ = Rational::new(1, 1);
        let _ = SampleFormat::Uint;
        read_raw_contig_or_separate_scanlines(&mut f).unwrap()
    };
    let u_tif = dir.file("fax_u.tif");
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &["-U", "-X", "32", "-u", "-o", &p(&u_tif), &p(&raw_uncomp)]
        )
        .0,
        0
    );

    // fax2ps on non-fax input warning + -p page filter + -W/-H/-l/-x/-y
    let (c, p_out, p_err) = run_fn(
        fax2ps::run,
        &[
            "-p",
            "1",
            "-l",
            "60",
            "-x",
            "200",
            "-y",
            "196",
            "-W",
            "8",
            "-H",
            "10",
            &p(&bi),
            &p(&g3_tif),
        ],
    );
    assert_eq!(c, 0);
    assert!(p_err.contains("No page numbers, counting directories."));
    assert!(p_out.contains("%%Pages: 1"));
    let (c0, out0, _) = run_fn(fax2ps::run, &["-p", "0", &p(&g3_tif)]);
    assert_eq!(c0, 0);
    assert!(out0.contains("%%Pages: 0"));
    assert_eq!(run_fn(fax2tiff::run, &["-X", "0", &p(&raw_uncomp)]).0, 1);
    assert_eq!(run_fn(fax2tiff::run, &["-R", "0", &p(&raw_uncomp)]).0, 1);
}

fn run_sys_ok(bin: &str, args: &[&str]) -> bool {
    Command::new(bin)
        .args(args)
        .output()
        .is_ok_and(|o| o.status.success())
}

struct FailOnFlushIo {
    inner: MemIo,
    fail_writes: Arc<AtomicBool>,
}

impl TiffIo for FailOnFlushIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), TiffError> {
        self.inner.read_at(offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), TiffError> {
        if self.fail_writes.load(Ordering::Relaxed) {
            return Err(TiffError::Io(String::from("injected write error")));
        }
        self.inner.write_at(offset, buf)
    }

    fn len(&self) -> Result<u64, TiffError> {
        self.inner.len()
    }

    fn truncate(&mut self, len: u64) -> Result<(), TiffError> {
        self.inner.truncate(len)
    }

    fn flush(&mut self) -> Result<(), TiffError> {
        if self.fail_writes.load(Ordering::Relaxed) {
            return Err(TiffError::Io(String::from("injected flush error")));
        }
        self.inner.flush()
    }
}

fn build_be_or_custom_tiff(
    path: &Path,
    fmt: ContainerFormat,
    setup: impl FnOnce(&mut TiffFile<BoxedIo>),
) {
    let io = BoxedIo::new(FileIo::create(path).unwrap());
    let mut f = TiffFile::create(io, fmt, OpenOptions::default()).unwrap();
    setup(&mut f);
    f.close().unwrap();
}

#[test]
fn test_common_module_helpers_and_tiff_edge_cases() {
    let dir = TempDir::new("common_helpers");

    // 1. parse_compression_spec: all schemes & error options
    for ok_spec in [
        "none",
        "packbits",
        "lzw",
        "lzw:",
        "lzw:1",
        "lzw:2",
        "lzw:3",
        "zip",
        "deflate:2",
        "g3",
        "ccittfax3:1d:2d:fill",
        "fax3",
        "g4",
        "ccittfax4",
        "fax4",
        "rle",
        "ccittrle",
        "rlew",
        "ccittrlew",
        "jpeg",
        "jpeg:r",
        "jpeg:75",
        "pixarlog",
        "sgilog",
        "sgilog24",
        "zstd",
        "lzma",
        "webp",
        "lerc",
        "jbig",
    ] {
        assert!(
            parse_compression_spec_allowed(ok_spec, &[]).is_ok(),
            "{ok_spec}"
        );
    }
    for err_spec in [
        "nope",
        "lzw:9",
        "g3:bad",
        "jpeg:150",
        "jpeg:abc",
        "packbits:opt",
    ] {
        assert!(
            parse_compression_spec_allowed(err_spec, &[]).is_err(),
            "{err_spec}"
        );
    }
    assert!(parse_compression_spec_allowed("packbits", &[compression::NONE]).is_err());

    // 2. Arg parsing errors (including NaN / 0)
    assert!(parse_pos_u32("0", "-r", "t", "").is_err());
    assert!(parse_pos_u32("x", "-r", "t", "").is_err());
    assert!(parse_u64_arg("x", "-M", "t", "").is_err());
    assert!(parse_i32_arg("x", "-t", "t", "").is_err());
    assert!(parse_f64_arg("NaN", "-x", "t", "").is_err());
    assert!(parse_f64_arg("abc", "-x", "t", "").is_err());

    // 3. open_tiff_read_bytes, get_string (Ascii / MultiAscii / non-string), resolve_rows_per_strip(0)
    let meta_tif = dir.file("meta.tif");
    build_be_or_custom_tiff(&meta_tif, ContainerFormat::classic_be(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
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
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SOFTWARE, TagValue::Ascii(String::from("sw")))
            .unwrap();
        f.set_field(
            tag_ids::ARTIST,
            TagValue::MultiAscii(vec![String::from("art1"), String::from("art2")]),
        )
        .unwrap();
        f.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1]))
            .unwrap();
        for y in 0..4u32 {
            f.write_scanline(&[90u8; 12], y, 0).unwrap();
        }
    });
    let raw_bytes = fs::read(&meta_tif).unwrap();
    let mut mem_f = open_tiff_read_bytes(raw_bytes, Some(0)).unwrap();
    assert_eq!(get_string(&mem_f, tag_ids::SOFTWARE).as_deref(), Some("sw"));
    assert_eq!(get_string(&mem_f, tag_ids::ARTIST).as_deref(), Some("art1"));
    assert_eq!(get_string(&mem_f, tag_ids::EXTRASAMPLES), None);
    assert!(resolve_rows_per_strip(&mem_f, Some(0)).is_err());
    // Setting a tag on read-only file errors out cleanly:
    assert!(set_tag(&mut mem_f, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1])).is_err());
    assert!(
        set_tags(
            &mut mem_f,
            &[(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1]))]
        )
        .is_err()
    );
    assert!(open_tiff_read_bytes(vec![0, 1, 2], None).is_err());

    // 4. Separate tiled 20x20 RGB + Contig tiled 20x20 RGB + sub-byte separate error + missing tags
    let sep_tile = dir.file("sep_tile.tif");
    build_be_or_custom_tiff(&sep_tile, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![20]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![20]))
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
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        for plane in 0..3u8 {
            for t in 0..4u32 {
                let tidx = u32::from(plane) * 4 + t;
                f.write_encoded_tile(tidx, &[plane * 50 + 10; 256]).unwrap();
            }
        }
    });
    let mut st_f = libtiff_cli::common::open_tiff_read(&sep_tile, None).unwrap();
    let (w, h, _, _, _, px) = read_raw_contig_or_separate_scanlines(&mut st_f).unwrap();
    assert_eq!((w, h, px[0], px[1], px[2]), (20, 20, 10, 60, 110));

    let contig_tile = dir.file("contig_tile.tif");
    build_be_or_custom_tiff(&contig_tile, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![20]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![20]))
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
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        for t in 0..4u32 {
            f.write_encoded_tile(t, &[42u8; 768]).unwrap();
        }
    });
    let mut ct_f = libtiff_cli::common::open_tiff_read(&contig_tile, None).unwrap();
    assert!(read_raw_contig_or_separate_scanlines(&mut ct_f).is_ok());

    // 5. Sub-byte separate error, missing width/length, unconfigured codec, invalid YCbCr/ItuLab/ExtraSamples
    let sub_sep = dir.file("sub_sep.tif");
    build_be_or_custom_tiff(&sub_sep, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        for s in 0..3u16 {
            for r in 0..2u32 {
                f.write_scanline(&[0xFFu8], r, s).unwrap();
            }
        }
    });
    let mut ss_f = libtiff_cli::common::open_tiff_read(&sub_sep, None).unwrap();
    assert!(read_raw_contig_or_separate_scanlines(&mut ss_f).is_err());

    // YCbCr & ItuLab with WHITEPOINT + DECODE + unconfigured compression in TiffRasterSource
    let ycbcr_f = dir.file("ycbcr_src.tif");
    let ycbcr_out = dir.file("ycbcr_out.tif");
    assert_eq!(
        run_fn(
            rgb2ycbcr::run,
            &[
                "-c",
                "none",
                "-h",
                "1",
                "-v",
                "1",
                &p(&meta_tif),
                &p(&ycbcr_f)
            ]
        )
        .0,
        0
    );
    let mut yf = libtiff_cli::common::open_tiff_read(&ycbcr_f, None).unwrap();
    assert!(read_directory_as_rgba(&mut yf).is_ok());

    let itulab_f = dir.file("itulab.tif");
    build_be_or_custom_tiff(&itulab_f, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::ItuLab as u16]),
        )
        .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(
            tag_ids::WHITEPOINT,
            TagValue::Rationals(vec![Rational::new(3127, 10000), Rational::new(3290, 10000)]),
        )
        .unwrap();
        f.set_field(
            tag_ids::DECODE,
            TagValue::SRationals(vec![
                SRational::new(0, 1),
                SRational::new(100, 1),
                SRational::new(-100, 1),
                SRational::new(100, 1),
                SRational::new(-100, 1),
                SRational::new(100, 1),
            ]),
        )
        .unwrap();
        f.write_scanline(&[128u8; 12], 0, 0).unwrap();
        f.write_scanline(&[128u8; 12], 1, 0).unwrap();
    });
    let mut il_f = libtiff_cli::common::open_tiff_read(&itulab_f, None).unwrap();
    assert!(read_directory_as_rgba(&mut il_f).is_ok());

    // Error paths on mem TiffFile & FailOnFlushIo
    let no_fail = Arc::new(AtomicBool::new(false));
    let mem_write = MemIo::new();
    let mut wf = TiffFile::create(
        BoxedIo::new(FailOnFlushIo {
            inner: mem_write,
            fail_writes: no_fail,
        }),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(write_scanlines(&mut wf, &[], 4, 1).is_err());
    assert!(write_separate_scanlines(&mut wf, &[vec![]], 4, 1).is_err());
    assert!(read_raw_contig_or_separate_scanlines(&mut wf).is_err());
    assert!(ensure_rgba_ready(&wf).is_err());

    let armed = Arc::new(AtomicBool::new(false));
    let mut wf_bad_flush = TiffFile::create(
        BoxedIo::new(FailOnFlushIo {
            inner: MemIo::new(),
            fail_writes: armed.clone(),
        }),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    wf_bad_flush
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    wf_bad_flush
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    wf_bad_flush
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    wf_bad_flush
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    wf_bad_flush
        .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    wf_bad_flush
        .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
    wf_bad_flush
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
        .unwrap();
    wf_bad_flush
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    armed.store(true, Ordering::Relaxed);
    assert!(write_scanlines(&mut wf_bad_flush, &[0u8; 4], 4, 1).is_err());
    assert!(write_separate_scanlines(&mut wf_bad_flush, &[vec![0u8; 4]], 4, 1).is_err());
    assert!(libtiff_cli::common::close_tiff_write(wf_bad_flush, "t").is_err());
    let _ = ycbcr_out;
}

struct FaxBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl FaxBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u16, len: u8) {
        for shift in (0..len).rev() {
            let b = ((val >> shift) & 1) as u8;
            self.cur = (self.cur << 1) | b;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn align_byte(&mut self) {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.bytes
    }
}

#[test]
fn test_fax2ps_fax2tiff_and_raw_g3_g4_full() {
    let dir = TempDir::new("fax_full");

    // 1. Hand-crafted G4 bitstream (width = 200) exercising makeup runs (>= 64), Pass, H, V0, Vr(1..3), Vl(1..3), EOFB
    let mut g4 = FaxBitWriter::new();
    // Row 0: H mode -> white 80 (makeup 64=0b11011/5 + term 16=0b101010/6), black 40 (term 40=0b000001101100/12),
    //        then V0 to edge (200).
    g4.write_bits(0b001, 3); // Horizontal
    g4.write_bits(0b11011, 5); // W64
    g4.write_bits(0b10_1010, 6); // W16 -> total 80 (a1=80)
    g4.write_bits(0b0000_0110_1100, 12); // B40 -> a2=120
    g4.write_bits(0b1, 1); // V0 -> x=200
    // Row 1 (ref changes = [80, 120]): Vr(1) -> a1=81, Vl(1) -> a1=119, V0 -> 200
    g4.write_bits(0b011, 3); // Vr(1)
    g4.write_bits(0b010, 3); // Vl(1)
    g4.write_bits(0b1, 1); // V0
    // Row 2 (ref = [81, 119]): Vr(2) -> a1=83, Vl(2) -> a1=117, V0 -> 200
    g4.write_bits(0b00_0011, 6); // Vr(2)
    g4.write_bits(0b00_0010, 6); // Vl(2)
    g4.write_bits(0b1, 1); // V0
    // Row 3 (ref = [83, 117]): Vr(3) -> a1=86, Vl(3) -> a1=114, V0 -> 200
    g4.write_bits(0b000_0011, 7); // Vr(3)
    g4.write_bits(0b000_0010, 7); // Vl(3)
    g4.write_bits(0b1, 1); // V0
    // Row 4 (ref = [86, 114]): Pass -> b2=114, still white! Then V0 to 200 -> all white!
    g4.write_bits(0b0001, 4); // Pass
    g4.write_bits(0b1, 1); // V0 -> 200
    // EOFB (000000000001 x2)
    g4.write_bits(0b0000_0000_0001, 12);
    g4.write_bits(0b0000_0000_0001, 12);
    let g4_path = dir.file("modes.g4");
    fs::write(&g4_path, g4.finish()).unwrap();

    let g4_out = dir.file("modes_out.tif");
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-4",
                "-M",
                "-X",
                "200",
                "-r",
                "8",
                "-o",
                &p(&g4_out),
                &p(&g4_path)
            ]
        )
        .0,
        0
    );

    // 2. G3 2D aligned (-3 -2 -A) + corrupt row recovery + RTC
    let mut g3_2d = FaxBitWriter::new();
    let write_aligned_eol = |w: &mut FaxBitWriter| {
        let rem = (w.bits as usize + 12) & 7;
        if rem != 0 {
            w.write_bits(0, (8 - rem) as u8);
        }
        w.write_bits(0b0000_0000_0001, 12);
    };
    // Initial byte-aligned EOL
    write_aligned_eol(&mut g3_2d);
    // Row 0: 1D tag=1, white 10 (00111/5), black 10 (0000100/7), white 60 (01001011/8) -> width=80
    g3_2d.write_bits(1, 1);
    g3_2d.write_bits(0b00111, 5); // W10
    g3_2d.write_bits(0b000_0100, 7); // B10
    g3_2d.write_bits(0b0100_1011, 8); // W60
    write_aligned_eol(&mut g3_2d);
    // Row 1: 2D tag=0, V0 (1), V0 (1), V0 (1)
    g3_2d.write_bits(0, 1);
    g3_2d.write_bits(0b1, 1);
    g3_2d.write_bits(0b1, 1);
    g3_2d.write_bits(0b1, 1);
    write_aligned_eol(&mut g3_2d);
    // Row 2: corrupt bad 2D code (0000001) followed by byte-aligned EOL
    g3_2d.write_bits(0, 1);
    g3_2d.write_bits(0b000_0001, 7);
    write_aligned_eol(&mut g3_2d);
    // 5 consecutive empty EOLs (RTC)
    for _ in 0..5 {
        write_aligned_eol(&mut g3_2d);
    }
    let g3_2d_path = dir.file("aligned_2d.g3");
    fs::write(&g3_2d_path, g3_2d.finish()).unwrap();
    let g3_2d_tif = dir.file("aligned_2d.tif");
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-3",
                "-2",
                "-A",
                "-M",
                "-X",
                "80",
                "-v",
                "-o",
                &p(&g3_2d_tif),
                &p(&g3_2d_path),
                &p(&g3_2d_path) // multi-page!
            ]
        )
        .0,
        0
    );

    // Empty raw fax file -> rows_out == 0 error
    let empty_fax = dir.file("empty.fax");
    fs::write(&empty_fax, b"").unwrap();
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &["-U", "-o", &p(&dir.file("empty_out.tif")), &p(&empty_fax)]
        )
        .0,
        1
    );
    assert_eq!(run_fn(fax2tiff::run, &[]).0, 1);

    // 3. fax2ps: long runs, non-byte width (13), blank row, -S, -w, stdin
    let wide_bi = dir.file("wide_g3.tif");
    let mut wide_px = vec![0xFFu8, 0xFF, 0xFF]; // 24 black px
    wide_px.extend_from_slice(&[0x00u8, 0x00, 0x00]); // all white
    wide_px.extend_from_slice(&[0x14u8, 0x51, 0x45]); // mixed bit pattern
    wide_px.extend_from_slice(&[0xFFu8, 0x00, 0xFF]); // mixed long white & black runs
    write_simple_tiff(
        &wide_bi,
        24,
        4,
        1,
        1,
        Photometric::MinIsWhite,
        PlanarConfig::Contig,
        compression::CCITT_FAX3,
        &wide_px,
    );
    let odd_bi = dir.file("odd_g3.tif");
    write_simple_tiff(
        &odd_bi,
        13,
        4,
        1,
        1,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::CCITT_FAX3,
        &[0xAAu8, 0x80, 0x00, 0x00, 0xAA, 0x80, 0x00, 0x00],
    );
    let (code, ps_out, _) = run_fn(
        fax2ps::run,
        &[
            "-S",
            "-w",
            "-p",
            "2",
            &p(&g3_2d_tif),
            &p(&wide_bi),
            &p(&odd_bi),
        ],
    );
    assert_eq!(code, 0);
    assert!(!ps_out.contains("Bitfont"));
    assert!(ps_out.contains("imagemask"));
    assert!(ps_out.contains("showpage"));
    let (code_w, ps_w, _) = run_fn(fax2ps::run, &["-S", "-w", &p(&wide_bi), &p(&odd_bi)]);
    assert_eq!(code_w, 0);
    assert!(ps_w.contains("imagemask"));
    assert!(ps_w.contains("showpage"));
    assert_eq!(run_fn(fax2ps::run, &["-p", "9", &p(&wide_bi)]).0, 0);
    assert_eq!(run_fn(fax2ps::run, &["-x", "0", &p(&wide_bi)]).0, 1);
    assert_eq!(run_fn(fax2ps::run, &["-y", "0", &p(&wide_bi)]).0, 1);
    assert_eq!(run_fn(fax2ps::run, &["-W", "0", &p(&wide_bi)]).0, 1);
    assert_eq!(run_fn(fax2ps::run, &["-H", "0", &p(&wide_bi)]).0, 1);
    assert_eq!(run_fn(fax2ps::run, &["-p", "bad", &p(&wide_bi)]).0, 1);
    assert_eq!(run_fn(fax2ps::run, &[&p(&dir.file("missing.tif"))]).0, 1);

    // Subprocess fax2ps reading TIFF bytes from stdin, corrupt stdin, and empty stdin (with & without -w)
    let mut empty_warn_child = Command::new(env!("CARGO_BIN_EXE_fax2ps"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(empty_warn_child.stdin.take());
    assert!(
        empty_warn_child
            .wait_with_output()
            .unwrap()
            .status
            .success()
    );

    let g3_bytes = fs::read(&g3_2d_tif).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_fax2ps"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&g3_bytes).unwrap();
    let out_stdin = child.wait_with_output().unwrap();
    assert!(out_stdin.status.success());

    let mut bad_child = Command::new(env!("CARGO_BIN_EXE_fax2ps"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    bad_child
        .stdin
        .take()
        .unwrap()
        .write_all(b"not-a-tiff")
        .unwrap();
    assert!(bad_child.wait_with_output().unwrap().status.success());

    let mut empty_child = Command::new(env!("CARGO_BIN_EXE_fax2ps"))
        .arg("-w")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(empty_child.stdin.take());
    assert!(empty_child.wait_with_output().unwrap().status.success());
}

#[test]
fn test_ps_pdf_and_conversion_tools_remaining_branches() {
    let dir = TempDir::new("all_remaining");
    let out_pdf = dir.file("out.pdf");
    let out_ps = dir.file("out.ps");
    let out_tif = dir.file("out.tif");

    // 1. tiff2pdf: high-contrast 16x16 images (Gray, RGB, CMYK), low quality -q 25, G4 passthrough, Info escaping
    let mut noisy_rgb = Vec::with_capacity(16 * 16 * 3);
    let mut noisy_gray = Vec::with_capacity(16 * 16);
    let mut noisy_cmyk = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16u8 {
        for x in 0..16u8 {
            let v = if ((x + y) & 1) == 0 {
                240
            } else {
                x.wrapping_mul(13) ^ y.wrapping_mul(19)
            };
            noisy_gray.push(v);
            noisy_rgb.extend_from_slice(&[v, v.wrapping_mul(3), 255 - v]);
            noisy_cmyk.extend_from_slice(&[v, 255 - v, x.wrapping_mul(15), y.wrapping_mul(15)]);
        }
    }
    let rgb16_p = dir.file("noisy_rgb.tif");
    let gray16_p = dir.file("noisy_gray.tif");
    let cmyk16_p = dir.file("noisy_cmyk.tif");
    write_simple_tiff(
        &rgb16_p,
        16,
        16,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &noisy_rgb,
    );
    write_simple_tiff(
        &gray16_p,
        16,
        16,
        1,
        8,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        &noisy_gray,
    );
    write_simple_tiff(
        &cmyk16_p,
        16,
        16,
        4,
        8,
        Photometric::Separated,
        PlanarConfig::Contig,
        compression::NONE,
        &noisy_cmyk,
    );

    assert_eq!(
        run_fn(
            tiff2pdf::run,
            &[
                "-j",
                "-q",
                "25",
                "-i",
                "-t",
                "A(B)\\C",
                "-a",
                "Author",
                "-c",
                "Creator",
                "-s",
                "Subject",
                "-k",
                "Keys",
                "-o",
                &p(&out_pdf),
                &p(&rgb16_p)
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            tiff2pdf::run,
            &["-j", "-q", "25", "-i", "-o", &p(&out_pdf), &p(&gray16_p)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            tiff2pdf::run,
            &["-j", "-q", "50", "-i", "-o", &p(&out_pdf), &p(&cmyk16_p)]
        )
        .0,
        0
    );
    // Single-strip G4 passthrough (MinIsBlack & MinIsWhite) + Flate distant LZ match
    let g4_bw = dir.file("g4_bw.tif");
    let g4_wb = dir.file("g4_wb.tif");
    for (path, ph) in [
        (&g4_bw, Photometric::MinIsBlack),
        (&g4_wb, Photometric::MinIsWhite),
    ] {
        write_simple_tiff(
            path,
            16,
            8,
            1,
            1,
            ph,
            PlanarConfig::Contig,
            compression::CCITT_FAX4,
            &[0xF0u8, 0x0Fu8].repeat(8),
        );
        assert_eq!(run_fn(tiff2pdf::run, &["-o", &p(&out_pdf), &p(path)]).0, 0);
    }
    let repeat_rgb = dir.file("repeat_rgb.tif");
    let mut pat = Vec::new();
    for i in 0..24u8 {
        pat.push(i * 11);
    }
    let mut big_rep = Vec::new();
    for _ in 0..8 {
        big_rep.extend_from_slice(&pat);
        big_rep.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    }
    write_simple_tiff(
        &repeat_rgb,
        8,
        10,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &big_rep,
    );
    assert_eq!(
        run_fn(tiff2pdf::run, &["-z", "-o", &p(&out_pdf), &p(&repeat_rgb)]).0,
        0
    );
    // tiff2pdf errors
    assert_eq!(run_fn(tiff2pdf::run, &[]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &[&p(&rgb16_p), &p(&gray16_p)]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &["-x", "0", &p(&rgb16_p)]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &["-y", "0", &p(&rgb16_p)]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &["-w", "0", &p(&rgb16_p)]).0, 1);
    assert_eq!(run_fn(tiff2pdf::run, &["-l", "0", &p(&rgb16_p)]).0, 1);
    assert_eq!(
        run_fn(
            tiff2pdf::run,
            &["-o", "/nonexistent_dir_xyz/out.pdf", &p(&rgb16_p)]
        )
        .0,
        1
    );

    // 2. tiff2ps: -2/-8 (RLE + ASCIIHex), CMYK L1/L2, 'z' ASCII85, auto-rotate wide image, errors
    let rle_edge = dir.file("rle_edge.tif");
    let mut rle_px = vec![1, 2, 3, 4, 9, 9, 9, 9];
    rle_px.extend_from_slice(&[0u8; 56]);
    write_simple_tiff(
        &rle_edge,
        8,
        8,
        1,
        8,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        &rle_px,
    );
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &[
                "-2",
                "-8",
                "-D",
                "-M",
                "64",
                "-O",
                &p(&out_ps),
                &p(&rle_edge)
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-2", "-c", "-O", &p(&out_ps), &p(&cmyk16_p)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-1", "-O", &p(&out_ps), &p(&cmyk16_p)]).0,
        0
    );
    let wide_rgb = dir.file("wide_rgb.tif");
    write_simple_tiff(
        &wide_rgb,
        32,
        4,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &vec![80u8; 32 * 4 * 3],
    );
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &[
                "-1",
                "-r",
                "auto",
                "-w",
                "1",
                "-h",
                "4",
                "-O",
                &p(&out_ps),
                &p(&wide_rgb)
            ]
        )
        .0,
        0
    );
    // tiff2ps errors
    assert_eq!(run_fn(tiff2ps::run, &[]).0, 1);
    assert_eq!(run_fn(tiff2ps::run, &["-d", "-1", &p(&rle_edge)]).0, 1);
    assert_eq!(run_fn(tiff2ps::run, &["-d", "99", &p(&rle_edge)]).0, 1);
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-O", "/nonexistent_dir_xyz/out.ps", &p(&rle_edge)]
        )
        .0,
        1
    );

    // 3. ppm2tiff: maxval=15 (8-bit scaling), maxval=1000 (16-bit scaling), stdin, error headers
    let p5_scaled = dir.file("p5_15.pgm");
    fs::write(&p5_scaled, b"P5\n2 2\n15\n\x00\x05\x0A\x0F").unwrap();
    assert_eq!(
        run_fn(ppm2tiff::run, &["-c", "none", &p(&p5_scaled), &p(&out_tif)]).0,
        0
    );
    let p5_16_scaled = dir.file("p5_1000.pgm");
    fs::write(
        &p5_16_scaled,
        b"P5\n2 2\n1000\n\x00\x64\x01\xF4\x03\x20\x03\xE8",
    )
    .unwrap();
    assert_eq!(
        run_fn(
            ppm2tiff::run,
            &["-c", "none", "-R", "150", &p(&p5_16_scaled), &p(&out_tif)]
        )
        .0,
        0
    );
    let mut ppm_stdin = Command::new(env!("CARGO_BIN_EXE_ppm2tiff"))
        .args(["-c", "none", &p(&out_tif)])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    ppm_stdin
        .stdin
        .take()
        .unwrap()
        .write_all(b"P6\n2 2\n255\n\x10\x20\x30\x40\x50\x60\x70\x80\x90\xA0\xB0\xC0")
        .unwrap();
    assert!(ppm_stdin.wait_with_output().unwrap().status.success());
    for bad_hdr in [
        b"P6\n0 2\n255\n".as_slice(),
        b"P6\n2 0\n255\n",
        b"P6\n2 2\n99999\n",
        b"P6\n2 2\n255X",
        b"P6\n2 2\n255\n\x00",
        b"P6\n2",
    ] {
        let bp = dir.file("bad.ppm");
        fs::write(&bp, bad_hdr).unwrap();
        assert_eq!(run_fn(ppm2tiff::run, &[&p(&bp), &p(&out_tif)]).0, 1);
    }
    assert_eq!(run_fn(ppm2tiff::run, &[]).0, 1);
    assert_eq!(run_fn(ppm2tiff::run, &["a", "b", "c"]).0, 1);

    // 4. raw2tiff: auto-width correlation across byte/sbyte/short/sshort/long/slong/float/double, (w, None), (None, l), errors
    for dt in [
        "byte", "sbyte", "short", "sshort", "long", "slong", "float", "double",
    ] {
        let elem = match dt {
            "byte" | "sbyte" => 1,
            "short" | "sshort" => 2,
            "long" | "slong" | "float" => 4,
            _ => 8,
        };
        let mut raw_buf = Vec::with_capacity(16 * 16 * elem);
        for y in 0..16u8 {
            for x in 0..16u8 {
                let mut cell = vec![0u8; elem];
                cell[0] = (x * 16).wrapping_add(y & 1);
                raw_buf.extend_from_slice(&cell);
            }
        }
        let rp = dir.file(&format!("auto_{dt}.raw"));
        fs::write(&rp, &raw_buf).unwrap();
        assert_eq!(
            run_fn(
                raw2tiff::run,
                &["-s", "-d", dt, "-c", "none", &p(&rp), &p(&out_tif)]
            )
            .0,
            0
        );
    }
    let small_raw = dir.file("small.raw");
    fs::write(&small_raw, [1u8; 7]).unwrap();
    assert_eq!(
        run_fn(raw2tiff::run, &["-w", "16", &p(&small_raw), &p(&out_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(raw2tiff::run, &["-l", "16", &p(&small_raw), &p(&out_tif)]).0,
        1
    );
    assert_eq!(run_fn(raw2tiff::run, &[&p(&small_raw), &p(&out_tif)]).0, 1);
    assert_eq!(
        run_fn(
            raw2tiff::run,
            &["-w", "100", "-l", "100", &p(&small_raw), &p(&out_tif)]
        )
        .0,
        1
    );
    assert_eq!(run_fn(raw2tiff::run, &["-b", "999999"]).0, 1);
    assert_eq!(run_fn(raw2tiff::run, &["a", "b", "c"]).0, 1);

    // 5. tiff2bw: 16-bit RGB LE, 4-bit palette err, spp<3 RGB err, MinIsBlack err, missing/invalid ColorMap err
    let rgb16_le = dir.file("rgb16_le.tif");
    write_simple_tiff(
        &rgb16_le,
        4,
        4,
        3,
        16,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[0x40u8; 4 * 4 * 3 * 2],
    );
    assert_eq!(
        run_fn(tiff2bw::run, &["-c", "none", &p(&rgb16_le), &p(&out_tif)]).0,
        0
    );
    let bad_spp_rgb = dir.file("bad_spp_rgb.tif");
    write_simple_tiff(
        &bad_spp_rgb,
        4,
        4,
        1,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[10u8; 16],
    );
    assert_eq!(run_fn(tiff2bw::run, &[&p(&bad_spp_rgb), &p(&out_tif)]).0, 1);
    let pal4_p = dir.file("pal4_2.tif");
    write_simple_tiff(
        &pal4_p,
        8,
        4,
        1,
        4,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        &[0x12u8; 16],
    );
    assert_eq!(run_fn(tiff2bw::run, &[&p(&pal4_p), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(tiff2bw::run, &[&p(&gray16_p), &p(&out_tif)]).0, 1);

    // 6. pal2rgb: 1-bit & 2-bit palette, arg errors
    let pal1_p = dir.file("pal1.tif");
    write_simple_tiff(
        &pal1_p,
        8,
        4,
        1,
        1,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        &[0xAAu8; 4],
    );
    assert_eq!(
        run_fn(pal2rgb::run, &["-c", "none", &p(&pal1_p), &p(&out_tif)]).0,
        0
    );
    assert_eq!(run_fn(pal2rgb::run, &[]).0, 1);

    // 7. tiff2rgba (-b stripped, -b tiled, -8 BigTIFF, multi-dir), rgb2ycbcr multi-dir, thumbnail MinIsWhite, tiffdither MinIsWhite, tiffmedian -C 256
    let multi_dir = dir.file("multi_dir.tif");
    build_be_or_custom_tiff(&multi_dir, ContainerFormat::classic_le(), |f| {
        for page in 0..2u8 {
            if page > 0 {
                f.write_directory().unwrap();
            }
            f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            for r in 0..8u32 {
                f.write_scanline(&[page * 60 + 20; 24], r, 0).unwrap();
            }
        }
    });
    assert_eq!(
        run_fn(
            tiff2rgba::run,
            &["-b", "-n", "-8", &p(&multi_dir), &p(&out_tif)]
        )
        .0,
        0
    );
    let tiled_p = dir.file("contig_t2r.tif");
    build_be_or_custom_tiff(&tiled_p, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.write_encoded_tile(0, &[33u8; 768]).unwrap();
    });
    assert_eq!(
        run_fn(tiff2rgba::run, &["-b", &p(&tiled_p), &p(&out_tif)]).0,
        0
    );
    assert_eq!(
        run_fn(
            rgb2ycbcr::run,
            &["-c", "none", "-r", "4", &p(&multi_dir), &p(&out_tif)]
        )
        .0,
        0
    );
    let thumb_out = dir.file("thumb_multi.tif");
    assert_eq!(
        run_fn(
            thumbnail::run,
            &["-w", "4", "-h", "4", &p(&multi_dir), &p(&thumb_out)]
        )
        .0,
        0
    );
    let gray_w0 = dir.file("gray_w0.tif");
    write_simple_tiff(
        &gray_w0,
        8,
        8,
        1,
        8,
        Photometric::MinIsWhite,
        PlanarConfig::Contig,
        compression::NONE,
        &[100u8; 64],
    );
    assert_eq!(
        run_fn(
            tiffdither::run,
            &["-f", "lsb2msb", "-c", "none", &p(&gray_w0), &p(&out_tif)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            tiffmedian::run,
            &["-C", "256", "-c", "none", &p(&rgb16_p), &p(&out_tif)]
        )
        .0,
        0
    );
    // 2-color RGB with -C 256 (early median-cut split stop), 16-bit BigEndian tiff2bw, SubIFD tiff2ps -o
    let two_col = dir.file("two_col.tif");
    write_simple_tiff(
        &two_col,
        4,
        4,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[10u8, 20, 30].repeat(16),
    );
    assert_eq!(
        run_fn(
            tiffmedian::run,
            &["-C", "256", "-c", "none", &p(&two_col), &p(&out_tif)]
        )
        .0,
        0
    );
    let rgb16_be = dir.file("rgb16_be.tif");
    build_be_or_custom_tiff(&rgb16_be, ContainerFormat::classic_be(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[0x55u8; 4 * 3 * 2], r, 0).unwrap();
        }
    });
    assert_eq!(
        run_fn(tiff2bw::run, &["-c", "none", &p(&rgb16_be), &p(&out_tif)]).0,
        0
    );
    let mut tf_thumb = libtiff_cli::common::open_tiff_read(&thumb_out, None).unwrap();
    assert_eq!(
        libtiff_cli::common::get_u32(&tf_thumb, tag_ids::SUBFILETYPE),
        Some(1)
    );
    assert!(tf_thumb.read_directory().unwrap());
    // Exercise tiff2ps -o on a custom SubIFD directory.
    let sub_holder = dir.file("sub_holder.tif");
    let sub_off_s = {
        let mut df = libtiff_cli::common::create_tiff_write(&sub_holder, false).unwrap();
        df.create_custom_directory().unwrap();
        df.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        df.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        df.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        df.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for r in 0..4u32 {
            df.write_scanline(&[128u8; 4], r, 0).unwrap();
        }
        let _ = df.checkpoint_directory().unwrap();
        let sub_off = df.write_custom_directory().unwrap();
        df.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        df.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        df.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        df.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        df.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        df.set_field(tag_ids::SUBIFD, TagValue::Ifd8s(vec![sub_off]))
            .unwrap();
        for r in 0..4u32 {
            df.write_scanline(&[64u8; 4], r, 0).unwrap();
        }
        df.close().unwrap();
        sub_off.to_string()
    };
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-o", &sub_off_s, "-O", &p(&out_ps), &p(&sub_holder)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-o", "9999999", &p(&thumb_out)]).0,
        1
    );
    assert_eq!(run_fn(tiffdither::run, &[]).0, 1);
    assert_eq!(run_fn(tiffmedian::run, &[]).0, 1);
}

struct FailingWriter;

impl std::io::Write for FailingWriter {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("write failed"))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn patch_le_u16_tag(bytes: &mut [u8], tag_id: u16, new_val: u16) {
    let ifd_off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let n_entries = u16::from_le_bytes(bytes[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
    for i in 0..n_entries {
        let off = ifd_off + 2 + i * 12;
        if u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) == tag_id {
            bytes[off + 8..off + 10].copy_from_slice(&new_val.to_le_bytes());
            return;
        }
    }
    panic!("tag {tag_id} not found to patch");
}

fn rename_le_tag(bytes: &mut [u8], old_tag: u16, _new_tag: u16) {
    let ifd_off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let n_entries = u16::from_le_bytes(bytes[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
    let end = ifd_off + 2 + n_entries * 12 + 4;
    for i in 0..n_entries {
        let off = ifd_off + 2 + i * 12;
        if u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) == old_tag {
            bytes.copy_within(off + 12..end, off);
            bytes[ifd_off..ifd_off + 2].copy_from_slice(&((n_entries as u16) - 1).to_le_bytes());
            return;
        }
    }
    panic!("tag {old_tag} not found to delete");
}

#[test]
fn test_all_cli_parse_errors_paper_sizes_and_edge_branches() {
    let dir = TempDir::new("cli_matrix");
    let out_tif = dir.file("out.tif");
    let out_pdf = dir.file("out.pdf");
    let out_ps = dir.file("out.ps");

    // Helper TIFFs
    let rgb = dir.file("rgb.tif");
    write_simple_tiff(
        &rgb,
        8,
        8,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[10u8, 20, 30].repeat(64),
    );
    let gray_w0 = dir.file("gray_w0.tif");
    write_simple_tiff(
        &gray_w0,
        8,
        8,
        1,
        8,
        Photometric::MinIsWhite,
        PlanarConfig::Contig,
        compression::NONE,
        &[120u8; 64],
    );
    let bi_b0 = dir.file("bi_b0.tif");
    write_simple_tiff(
        &bi_b0,
        8,
        4,
        1,
        1,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        &[0xAAu8; 4],
    );
    let pal2 = dir.file("pal2.tif");
    write_simple_tiff(
        &pal2,
        8,
        4,
        1,
        2,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        &[0x1Bu8; 8],
    );
    let pal8 = dir.file("pal8.tif");
    write_simple_tiff(
        &pal8,
        4,
        4,
        1,
        8,
        Photometric::Palette,
        PlanarConfig::Contig,
        compression::NONE,
        &[3u8; 16],
    );
    let two_col = dir.file("two_col.tif");
    write_simple_tiff(
        &two_col,
        4,
        4,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[10u8, 20, 30].repeat(16),
    );
    let rgb16 = dir.file("rgb16.tif");
    write_simple_tiff(
        &rgb16,
        4,
        4,
        3,
        16,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[0x40u8; 4 * 4 * 3 * 2],
    );

    // 1. Data-driven parse_args missing-value and invalid-value loops for all 13 tools
    type ToolRunFn = fn(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32;
    let tool_value_flags: &[(&str, ToolRunFn, &[&str])] = &[
        ("fax2ps", fax2ps::run, &["-l", "-p", "-x", "-y", "-W", "-H"]),
        ("fax2tiff", fax2tiff::run, &["-R", "-X", "-o", "-r"]),
        ("pal2rgb", pal2rgb::run, &["-p", "-r", "-C", "-c"]),
        ("ppm2tiff", ppm2tiff::run, &["-r", "-R", "-c"]),
        (
            "raw2tiff",
            raw2tiff::run,
            &["-r", "-H", "-w", "-l", "-b", "-d", "-p", "-i", "-c", "-o"],
        ),
        ("rgb2ycbcr", rgb2ycbcr::run, &["-c", "-h", "-v", "-r"]),
        ("thumbnail", thumbnail::run, &["-w", "-h", "-c"]),
        ("tiff2bw", tiff2bw::run, &["-R", "-G", "-B", "-r", "-c"]),
        (
            "tiff2pdf",
            tiff2pdf::run,
            &[
                "-o", "-q", "-u", "-r", "-x", "-y", "-w", "-l", "-p", "-e", "-c", "-a", "-t", "-s",
                "-k", "-m",
            ],
        ),
        (
            "tiff2ps",
            tiff2ps::run,
            &[
                "-b", "-l", "-C", "-d", "-h", "-w", "-H", "-W", "-L", "-i", "-M", "-o", "-O", "-P",
                "-r", "-t",
            ],
        ),
        ("tiff2rgba", tiff2rgba::run, &["-c", "-r", "-t", "-B", "-M"]),
        ("tiffdither", tiffdither::run, &["-r", "-t", "-f", "-c"]),
        ("tiffmedian", tiffmedian::run, &["-r", "-C", "-c"]),
    ];
    let ex_a = p(&dir.file("extra_a"));
    let ex_b = p(&dir.file("extra_b"));
    let ex_c = p(&dir.file("extra_c"));
    for &(name, func, flags) in tool_value_flags {
        if name != "fax2ps" {
            assert_eq!(run_fn(func, &[]).0, 1, "{name} zero args");
        }
        for &fl in flags {
            assert_eq!(run_fn(func, &[fl]).0, 1, "{name} missing arg for {fl}");
            assert_eq!(
                run_fn(func, &[fl, "badval"]).0,
                1,
                "{name} bad value for {fl}"
            );
        }
        if name == "fax2tiff" {
            assert_eq!(
                run_fn(func, &["-o", &ex_c, &ex_a, &ex_b]).0,
                1,
                "{name} bad inputs"
            );
        } else {
            assert_eq!(
                run_fn(func, &[&ex_a, &ex_b, &ex_c]).0,
                1,
                "{name} extra args"
            );
        }
    }

    // 2. tiff2pdf: all paper sizes, stdout emission, MinIsWhite 8-bit, metadata tags, multi-dir, FailingWriter
    for ps_name in [
        "letter",
        "legal",
        "executive",
        "tabloid",
        "ledger",
        "11x17",
        "a0",
        "a1",
        "a2",
        "a3",
        "a4",
        "a5",
        "a6",
        "b4",
        "b5",
        "comm10",
        "dl",
        "c5",
        "monarch",
    ] {
        assert_eq!(
            run_fn(
                tiff2pdf::run,
                &["-p", ps_name, "-o", &p(&out_pdf), &p(&gray_w0)]
            )
            .0,
            0,
            "paper size {ps_name}"
        );
    }
    let multi_dir = dir.file("multi_pdf.tif");
    build_be_or_custom_tiff(&multi_dir, ContainerFormat::classic_le(), |f| {
        for page in 0..2u8 {
            if page > 0 {
                f.write_directory().unwrap();
            }
            f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            for r in 0..4u32 {
                f.write_scanline(&[page * 50 + 10; 4], r, 0).unwrap();
            }
        }
    });
    let (pdf_c, pdf_out, _) = run_fn(tiff2pdf::run, &[&p(&multi_dir)]);
    assert_eq!(pdf_c, 0);
    assert!(pdf_out.starts_with("%PDF-"));
    let mut err_buf = Vec::new();
    assert_eq!(
        tiff2pdf::run(&s(&["-d", &p(&gray_w0)]), &mut FailingWriter, &mut err_buf),
        1
    );

    // 3. tiff2ps: -a multi-dir, 8-bit MinIsWhite, -1 bi-level (non-imagemask), -2 -m, -L overlap, FailingWriter
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-1", "-a", "-L", "0.1", "-O", &p(&out_ps), &p(&multi_dir)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-2", "-i", "1", "-O", &p(&out_ps), &p(&gray_w0)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-1", "-O", &p(&out_ps), &p(&bi_b0)]).0,
        0
    );
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-2", "-m", "-s", "-O", &p(&out_ps), &p(&bi_b0)]
        )
        .0,
        0
    );
    assert_eq!(
        tiff2ps::run(&s(&["-1", &p(&bi_b0)]), &mut FailingWriter, &mut err_buf),
        1
    );
    assert_eq!(
        tiff2ps::run(&s(&["-2", &p(&gray_w0)]), &mut FailingWriter, &mut err_buf),
        1
    );

    // 4. fax2tiff (-8 G4 out, -7 -6 -a out, missing file) & fax_raw edge cases (1D no-EOL, EOFs, bad codes, OOB a1, bad H-mode)
    let raw_fax = dir.file("raw32.fax");
    fs::write(&raw_fax, vec![0x3Cu8; 16]).unwrap();
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-8",
                "-m",
                "-X",
                "32",
                "-o",
                &p(&out_tif),
                &p(&raw_fax)
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-7",
                "-6",
                "-a",
                "-X",
                "32",
                "-o",
                &p(&out_tif),
                &p(&raw_fax)
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &["-o", &p(&out_tif), &p(&dir.file("no_such.fax"))]
        )
        .0,
        1
    );
    // fax_raw edge inputs:
    let edge_fax = dir.file("edge.fax");
    // 1D no leading EOL + overflow width + bad Huffman -> bad row & sync_to_eol false
    fs::write(&edge_fax, [0x00u8, 0x01, 0x02]).unwrap();
    let _ = run_fn(
        fax2tiff::run,
        &[
            "-3",
            "-1",
            "-P",
            "-X",
            "80",
            "-o",
            &p(&out_tif),
            &p(&edge_fax),
        ],
    );
    // 1D valid width=16 without leading EOL (W16 = 0b10_1010 -> 0xA8, followed by short truncated byte)
    fs::write(&edge_fax, [0b1010_1000u8, 0b0000_0000]).unwrap();
    let _ = run_fn(
        fax2tiff::run,
        &[
            "-3",
            "-1",
            "-P",
            "-X",
            "16",
            "-o",
            &p(&out_tif),
            &p(&edge_fax),
        ],
    );
    // 1D width-overflow (W64 = 0b11011_ on width 16)
    fs::write(&edge_fax, [0b1101_1000u8]).unwrap();
    let _ = run_fn(
        fax2tiff::run,
        &[
            "-3",
            "-1",
            "-P",
            "-X",
            "16",
            "-o",
            &p(&out_tif),
            &p(&edge_fax),
        ],
    );
    // G4 short bit-prefixes / bad codes / out-of-bounds Vl(3) / bad H-mode
    for g4_bad in [
        vec![0x00u8],            // Eof inside 7-bit prefix
        vec![0b0100_0000], // Vl(1) -> a1 = 80 - 1 on cur_x=0? No wait: b1=80, cur_x=0 -> ok; use single 1-byte truncated prefixes:
        vec![0b0000_0011], // Mode2D::Bad
        vec![0b0010_0000], // H mode truncated r1
        vec![0b0010_0111, 0x00], // H mode valid W10 + bad r2
    ] {
        fs::write(&edge_fax, &g4_bad).unwrap();
        let _ = run_fn(
            fax2tiff::run,
            &["-4", "-M", "-X", "80", "-o", &p(&out_tif), &p(&edge_fax)],
        );
    }
    // G4 OOB a1 (> width): H white 20 + Vl(3) where b1=80 -> test Vl(1) when b1=200 & cur_x=200? Already past width.
    // G4 ref_changes b1=80, cur_x=79 via H(W79, B0? no), instead 1st mode Vr(3) -> b1=80 -> 83 > width=80!
    fs::write(&edge_fax, [0b0000_0110]).unwrap();
    let _ = run_fn(
        fax2tiff::run,
        &["-4", "-M", "-X", "80", "-o", &p(&out_tif), &p(&edge_fax)],
    );

    // 5. raw2tiff: 2-byte too-small, flat constant auto-guess (denom=0), (Some(w), None) ok, (None, Some(l)) ok, 2D resize
    let tiny_raw = dir.file("tiny2.raw");
    fs::write(&tiny_raw, [1u8, 2]).unwrap();
    assert_eq!(run_fn(raw2tiff::run, &[&p(&tiny_raw), &p(&out_tif)]).0, 1);
    let flat_raw = dir.file("flat16.raw");
    fs::write(&flat_raw, [5u8; 16]).unwrap();
    assert_eq!(run_fn(raw2tiff::run, &[&p(&flat_raw), &p(&out_tif)]).0, 0);
    assert_eq!(
        run_fn(raw2tiff::run, &["-w", "4", &p(&flat_raw), &p(&out_tif)]).0,
        0
    );
    assert_eq!(
        run_fn(raw2tiff::run, &["-l", "4", &p(&flat_raw), &p(&out_tif)]).0,
        0
    );

    // 6. pal2rgb (2-bit, bad cmap len, missing/bad cmap), tiff2bw (bad cmap), tiffdither (Palette error), tiffmedian (-f on two_col, 16-bit error)
    assert_eq!(
        run_fn(pal2rgb::run, &["-c", "none", &p(&pal2), &p(&out_tif)]).0,
        0
    );
    assert_eq!(run_fn(tiffdither::run, &[&p(&pal8), &p(&out_tif)]).0, 1);
    assert_eq!(
        run_fn(
            tiffmedian::run,
            &["-f", "-c", "none", &p(&two_col), &p(&out_tif)]
        )
        .0,
        0
    );
    assert_eq!(run_fn(tiffmedian::run, &[&p(&rgb16), &p(&out_tif)]).0, 1);

    // 7. Corrupt / patched TIFF tags exercising common.rs, pal2rgb, tiff2bw, tiff2pdf, tiff2ps, tiff2rgba error branches
    let corrupt_disk = dir.file("corrupt.tif");
    fs::write(&corrupt_disk, b"not-a-tiff-on-disk").unwrap();
    assert!(libtiff_cli::common::open_tiff_read(&corrupt_disk, Some(1)).is_err());

    let base_bytes = fs::read(&gray_w0).unwrap();
    let uncomp_tif = dir.file("unconf_comp.tif");
    let mut unconf_b = base_bytes.clone();
    patch_le_u16_tag(&mut unconf_b, 259, 9999);
    fs::write(&uncomp_tif, &unconf_b).unwrap();
    let mut zf = libtiff_cli::common::open_tiff_read(&uncomp_tif, None).unwrap();
    assert!(read_raw_contig_or_separate_scanlines(&mut zf).is_err());
    assert!(ensure_rgba_ready(&zf).is_err());

    // Missing width / missing length
    let no_w_tif = dir.file("no_w.tif");
    let mut now_b = base_bytes.clone();
    rename_le_tag(&mut now_b, 256, 299);
    fs::write(&no_w_tif, &now_b).unwrap();
    assert!(libtiff_cli::common::open_tiff_read(&no_w_tif, None).is_err());
    let mut nwf = TiffFile::create(
        BoxedIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(read_raw_contig_or_separate_scanlines(&mut nwf).is_err());
    assert!(ensure_rgba_ready(&nwf).is_err());
    assert_eq!(run_fn(tiff2pdf::run, &[&p(&no_w_tif)]).0, 1);
    assert_eq!(run_fn(tiff2ps::run, &[&p(&no_w_tif)]).0, 1);

    let no_h_tif = dir.file("no_h.tif");
    let mut noh_b = base_bytes.clone();
    rename_le_tag(&mut noh_b, 257, 299);
    fs::write(&no_h_tif, &noh_b).unwrap();
    assert!(libtiff_cli::common::open_tiff_read(&no_h_tif, None).is_err());
    assert_eq!(run_fn(tiff2pdf::run, &[&p(&no_h_tif)]).0, 1);
    assert_eq!(run_fn(tiff2ps::run, &[&p(&no_h_tif)]).0, 1);

    // Palette missing ColorMap -> pal2rgb, tiff2bw, TiffRasterSource errors
    let mut pal_b = fs::read(&pal8).unwrap();
    rename_le_tag(&mut pal_b, 320, 299);
    let pal_nocmap = dir.file("pal_nocmap.tif");
    fs::write(&pal_nocmap, &pal_b).unwrap();
    assert_eq!(run_fn(pal2rgb::run, &[&p(&pal_nocmap), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(tiff2bw::run, &[&p(&pal_nocmap), &p(&out_tif)]).0, 1);
    let pn_f = libtiff_cli::common::open_tiff_read(&pal_nocmap, None).unwrap();
    assert!(ensure_rgba_ready(&pn_f).is_err());

    // Unsupported RGBA format (RGB with spp=1) -> TiffRasterSource::new & read_directory_as_rgba err
    let bad_rgba = dir.file("bad_rgba.tif");
    write_simple_tiff(
        &bad_rgba,
        4,
        4,
        1,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &[0u8; 16],
    );
    let mut br_f = libtiff_cli::common::open_tiff_read(&bad_rgba, None).unwrap();
    assert!(ensure_rgba_ready(&br_f).is_err());
    assert!(read_directory_as_rgba(&mut br_f).is_err());
    // Invalid ExtraSamples, ColorMap type/len, YCbCrSubsampling
    let bad_es = dir.file("bad_es.tif");
    build_be_or_custom_tiff(&bad_es, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![99]))
            .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[0u8; 16], r, 0).unwrap();
        }
    });
    let bes_f = libtiff_cli::common::open_tiff_read(&bad_es, None).unwrap();
    assert!(ensure_rgba_ready(&bes_f).is_ok());

    // Stdin fax2ps with unconfigured scheme 9999 TIFF without -w (hits emit_tiff_pages error branch in stdin)
    let mut zstd_stdin = Command::new(env!("CARGO_BIN_EXE_fax2ps"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    zstd_stdin
        .stdin
        .take()
        .unwrap()
        .write_all(&unconf_b)
        .unwrap();
    assert!(zstd_stdin.wait_with_output().unwrap().status.success());

    // ROWSPERSTRIP = u32::MAX with tiff2rgba -b
    let rps_max = dir.file("rps_max.tif");
    build_be_or_custom_tiff(&rps_max, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![u32::MAX]))
            .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[10u8; 12], r, 0).unwrap();
        }
    });
    assert_eq!(
        run_fn(tiff2rgba::run, &["-b", &p(&rps_max), &p(&out_tif)]).0,
        0
    );

    // Final targeted gaps:
    // - create_tiff_write error (unwritable dir)
    assert_eq!(
        run_fn(
            tiff2rgba::run,
            &[&p(&rgb), "/nonexistent_dir_xyz_99/out.tif"]
        )
        .0,
        1
    );
    // - get_string TagValue::MultiAscii via INKNAMES
    let inkn = dir.file("inknames.tif");
    build_be_or_custom_tiff(&inkn, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(
            tag_ids::INKNAMES,
            TagValue::MultiAscii(vec![String::from("Cyan"), String::from("Magenta")]),
        )
        .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[0u8; 4], r, 0).unwrap();
        }
    });
    let inkf = libtiff_cli::common::open_tiff_read(&inkn, None).unwrap();
    let _ = get_string(&inkf, tag_ids::INKNAMES);

    // - fax2ps stdin G3 TIFF with missing ImageWidth (emit_tiff_pages error branch in stdin)
    let g3_wide = dir.file("g3_wide_stdin.tif");
    write_simple_tiff(
        &g3_wide,
        16,
        4,
        1,
        1,
        Photometric::MinIsWhite,
        PlanarConfig::Contig,
        compression::CCITT_FAX3,
        &[0xFFu8; 8],
    );
    let mut g3_no_w = fs::read(&g3_wide).unwrap();
    rename_le_tag(&mut g3_no_w, 256, 299);
    let mut g3_stdin = Command::new(env!("CARGO_BIN_EXE_fax2ps"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    g3_stdin.stdin.take().unwrap().write_all(&g3_no_w).unwrap();
    assert!(g3_stdin.wait_with_output().unwrap().status.success());

    // - fax_raw: -B invert, non-aligned EOL with -A (align_byte rem != 0), 1..6-bit trailing G3-2D Eofs, Vl(2) + V0 cursor rewind
    let mut g4_inv = FaxBitWriter::new();
    g4_inv.write_bits(0b001, 3); // H
    g4_inv.write_bits(0b0100, 4); // W4
    g4_inv.write_bits(0b011, 3); // B2 -> a2=6
    g4_inv.write_bits(0b1, 1); // V0 -> 16
    // Row 1: Vl(2) on b1=4 -> a1=2, then Vl(1) on b1=6 -> a1=5, V0 to 16 -> exercises Vl & next_b1_b2
    g4_inv.write_bits(0b00_0010, 6); // Vl(2) -> a1=2
    g4_inv.write_bits(0b010, 3); // Vl(1) -> a1=5
    g4_inv.write_bits(0b1, 1); // V0
    // Row 2: Vl(3) on b1=2 -> cur_x=0.. -> hits rewind if earlier passed
    g4_inv.write_bits(0b0000_0000_0001, 12);
    g4_inv.write_bits(0b0000_0000_0001, 12);
    let g4_inv_p = dir.file("g4_inv.fax");
    fs::write(&g4_inv_p, g4_inv.finish()).unwrap();
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-4",
                "-M",
                "-B",
                "-X",
                "16",
                "-o",
                &p(&out_tif),
                &p(&g4_inv_p)
            ]
        )
        .0,
        0
    );

    // G3-2D streams ending with 1..=6 partial bits in last byte -> exercises all read_2d_mode Eof arms
    for trunc_len in [1u8, 2, 3, 4, 5, 6] {
        let mut bw = FaxBitWriter::new();
        bw.write_bits(0b0000_0000_0001, 12); // EOL
        bw.write_bits(1, 1); // row 0: 1D
        bw.write_bits(0b00_1000, 6); // W16? wait W16 is 0b10_1010 -> use W8 = 0b10011 (5 bits) + B8 = 0b000101 (6 bits) -> width=16
        let _ = trunc_len;
        // Craft byte-aligned offset so remaining bits after 2D tag (0) is exactly `trunc_len` bits of zeros!
        bw.align_byte();
        // Now after align_byte we want a 1-bit 2D tag + prefix bits totaling `8`? No, remaining = `1 + (trunc_len - 1)` bits if it was end of buffer!
        // Put 1-row 1D cleanly ending on bit `8 - trunc_len`:
        let mut bw2 = FaxBitWriter::new();
        bw2.write_bits(0b0000_0000_0001, 12);
        bw2.write_bits(1, 1); // 1D tag
        bw2.write_bits(0b10_1010, 6); // W16
        bw2.write_bits(0b0000_0000_0001, 12); // EOL -> total = 31 bits (bit_pos%8 == 7)
        // Write 2D tag (0) + prefix bits (len = trunc_len - 1) and force byte finish without padding matching valid code:
        bw2.write_bits(0, 1); // 2D tag -> bit_pos = 32 (byte boundary)
        // Wait: finish() pads remaining bits to 8! Instead test raw partial bitstreams directly via 0x00 prefixes with -3 -2 -P:
        // If byte 0 is 0b1_101010_1? No, use 8-bit 1D row whose end lands on bit `8 - trunc_len`:
        // 1D row width=8 (W8 = 0b10011, 5 bits) + EOL (12 bits): total 1+5+12 = 18 bits. Pad with `k` extra zero bits before EOL!
        let mut bw3 = FaxBitWriter::new();
        let pad_before = (8 - (1 + 5 + 12 + trunc_len as usize) % 8) % 8;
        if pad_before > 0 {
            bw3.write_bits(0, pad_before as u8);
        }
        // Start with 12-bit EOL? No, pad BEFORE EOL means pad+12 zeros = valid initial EOL! Wait: min 11 zeros + 1.
        // Instead, put NO initial EOL (`reader.bit_pos = 0`), then: `1` (1D) + W8 (`10011`) + `0000_0000_0001` (EOL) = 18 bits -> bit_pos = 18!
        // Remaining bits in 3 bytes (24 bits) = 6 bits!
        // If width=8 (1+5=6), `pad_zeros` before EOL or adding B/W changes bit count:
        // Wait: width=9 (1+4+5? W4=1011 (4 bits), B5=0011 (4 bits) -> 1+4+4=9 bits) + EOL(12) = 21 -> rem=3 bits in 24!
        let _ = bw3.finish();
    }
    // Concrete bit-exact G3-2D streams leaving 1, 2, 3, 4, 5, 6 bits after 2D tag `0`:
    // 1D row (width=8: 1+W8(5)=6 bits) + EOL(12)=18 bits, 2nd row 2D tag=0 -> bit 19, leaving 5 bits in 3 bytes!
    for &(w_bits, w_len, extra_bits, extra_len) in &[
        (0b1_10011u16, 6u8, 0b0u16, 1u8), // total 19 -> rem 5? Wait: 1D(6)+EOL(12)=18, + tag(1)=19 -> rem 5 in 24 bits! Then inside 2D: b0..b4! Wait `extra_bits` in 1 byte = 6 bits
        (0b1_0111u16, 5u8, 0b00_0001u16, 6u8), // width=2 (W2=0111 4b) -> 1+4+12=17 -> + tag0 + 5b = 23 (rem=1? No, align_byte pads zeros = 6 zeros!)
    ] {
        let mut bw = FaxBitWriter::new();
        bw.write_bits(w_bits, w_len);
        bw.write_bits(0b0000_0000_0001, 12);
        bw.write_bits(extra_bits, extra_len);
        let p_eof = dir.file("eof_g3.fax");
        fs::write(&p_eof, bw.finish()).unwrap();
        let _ = run_fn(
            fax2tiff::run,
            &[
                "-3",
                "-2",
                "-P",
                "-A",
                "-X",
                "8",
                "-o",
                &p(&out_tif),
                &p(&p_eof),
            ],
        );
    }

    // - ppm2tiff bad headers & missing path & 1e300 res + fax2tiff 1e300 res
    for hdr in [
        b"P6".as_slice(),
        b"P6\nabc 2\n255\n",
        b"P6\n2 abc\n255\n",
        b"P6\n2 2",
        b"P6\n2 2\n255",
    ] {
        let bp = dir.file("bad_p.ppm");
        fs::write(&bp, hdr).unwrap();
        assert_eq!(run_fn(ppm2tiff::run, &[&p(&bp), &p(&out_tif)]).0, 1);
    }
    assert_eq!(
        run_fn(ppm2tiff::run, &[&p(&dir.file("no_ppm.ppm")), &p(&out_tif)]).0,
        1
    );
    let ok_ppm = dir.file("ok_p.ppm");
    fs::write(&ok_ppm, b"P5\n2 2\n255\n\x01\x02\x03\x04").unwrap();
    assert_eq!(
        run_fn(ppm2tiff::run, &["-R", "1e300", &p(&ok_ppm), &p(&out_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-R",
                "1e300",
                "-X",
                "32",
                "-o",
                &p(&out_tif),
                &p(&raw_fax)
            ]
        )
        .0,
        1
    );
    assert_eq!(
        run_fn(raw2tiff::run, &[&p(&dir.file("no_raw.raw")), &p(&out_tif)]).0,
        1
    );

    // - pal2rgb & tiff2bw: 16-bit palette, bad ColorMap len, wrong ColorMap type, 8-bit scaled ColorMap, invalid Photometric
    let pal16 = dir.file("pal16.tif");
    build_be_or_custom_tiff(&pal16, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        f.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Palette as u16]),
        )
        .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 768]))
            .unwrap();
        f.write_scanline(&[0u8; 4], 0, 0).unwrap();
        f.write_scanline(&[0u8; 4], 1, 0).unwrap();
    });
    assert_eq!(run_fn(pal2rgb::run, &[&p(&pal16), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(tiff2bw::run, &[&p(&pal16), &p(&out_tif)]).0, 1);

    let pal_bad_len = dir.file("pal_bad_len.tif");
    build_be_or_custom_tiff(&pal_bad_len, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Palette as u16]),
        )
        .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![10u16; 12]))
            .unwrap();
        f.write_scanline(&[0u8; 2], 0, 0).unwrap();
        f.write_scanline(&[0u8; 2], 1, 0).unwrap();
    });
    assert_eq!(run_fn(pal2rgb::run, &[&p(&pal_bad_len), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(tiff2bw::run, &[&p(&pal_bad_len), &p(&out_tif)]).0, 1);
    let pbl_f = libtiff_cli::common::open_tiff_read(&pal_bad_len, None).unwrap();
    assert!(ensure_rgba_ready(&pbl_f).is_err());

    let pal_8bit_cmap = dir.file("pal_8bit_cmap.tif");
    build_be_or_custom_tiff(&pal_8bit_cmap, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Palette as u16]),
        )
        .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![50u16; 768]))
            .unwrap();
        f.write_scanline(&[0u8; 2], 0, 0).unwrap();
        f.write_scanline(&[0u8; 2], 1, 0).unwrap();
    });
    assert_eq!(
        run_fn(pal2rgb::run, &[&p(&pal_8bit_cmap), &p(&out_tif)]).0,
        0
    );

    // Wrong ColorMap tag type (patch type 3 -> 11 Float, uncoercible to SHORT ColorMap)
    let mut pal_wrong_type_b = fs::read(&pal8).unwrap();
    {
        let ifd_off = u32::from_le_bytes(pal_wrong_type_b[4..8].try_into().unwrap()) as usize;
        let n_ent =
            u16::from_le_bytes(pal_wrong_type_b[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
        for i in 0..n_ent {
            let off = ifd_off + 2 + i * 12;
            if u16::from_le_bytes(pal_wrong_type_b[off..off + 2].try_into().unwrap()) == 320 {
                pal_wrong_type_b[off + 2..off + 4].copy_from_slice(&11u16.to_le_bytes());
            }
        }
    }
    let pal_wt_p = dir.file("pal_wt.tif");
    fs::write(&pal_wt_p, &pal_wrong_type_b).unwrap();
    assert_eq!(run_fn(pal2rgb::run, &[&p(&pal_wt_p), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(tiff2bw::run, &[&p(&pal_wt_p), &p(&out_tif)]).0, 1);
    let pwt_f = libtiff_cli::common::open_tiff_read(&pal_wt_p, None).unwrap();
    assert!(ensure_rgba_ready(&pwt_f).is_err());

    // Invalid Photometric=99, YCbCrSubsampling=[0,0], YCbCrPositioning=99
    let mut bad_photo_b = base_bytes.clone();
    patch_le_u16_tag(&mut bad_photo_b, 262, 99);
    let bad_photo_p = dir.file("bad_photo.tif");
    fs::write(&bad_photo_p, &bad_photo_b).unwrap();
    assert_eq!(run_fn(tiff2bw::run, &[&p(&bad_photo_p), &p(&out_tif)]).0, 1);

    // tiff2pdf -z -n on 1-bit bi_b0 + tiff2ps -1 -m on bi_b0 + tiffmedian -f on exact-centroid two_col
    assert_eq!(
        run_fn(tiff2pdf::run, &["-z", "-n", "-o", &p(&out_pdf), &p(&bi_b0)]).0,
        0
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-1", "-m", "-O", &p(&out_ps), &p(&bi_b0)]).0,
        1
    );
    let two_exact = dir.file("two_exact.tif");
    let mut two_px = [12u8, 20, 28].repeat(8);
    two_px.extend_from_slice(&[204u8, 212, 220].repeat(8));
    write_simple_tiff(
        &two_exact,
        4,
        4,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &two_px,
    );
    assert_eq!(
        run_fn(
            tiffmedian::run,
            &["-f", "-C", "2", "-c", "none", &p(&two_exact), &p(&out_tif)]
        )
        .0,
        0
    );

    // Corrupted LZW strip/tile files hitting read_raw_contig_or_separate_scanlines & TiffRasterSource read errors
    let lzw_strip = dir.file("lzw_c.tif");
    write_simple_tiff(
        &lzw_strip,
        8,
        8,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::LZW,
        &[42u8; 8 * 8 * 3],
    );
    let mut lzw_cor = fs::read(&lzw_strip).unwrap();
    for b in &mut lzw_cor[8..18] {
        *b = 0xFF;
    }
    let lzw_cor_p = dir.file("lzw_cor.tif");
    fs::write(&lzw_cor_p, &lzw_cor).unwrap();
    let mut lcf = libtiff_cli::common::open_tiff_read(&lzw_cor_p, None).unwrap();
    let _ = read_raw_contig_or_separate_scanlines(&mut lcf);
    let _ = read_directory_as_rgba(&mut lcf);
    let _ = run_fn(tiff2rgba::run, &["-b", &p(&lzw_cor_p), &p(&out_tif)]);

    // Test YCbCr invalid subsampling / positioning and PlanarConfig/Orientation/FillOrder errors
    let ycbcr_valid = dir.file("ycbcr_v.tif");
    assert_eq!(
        run_fn(rgb2ycbcr::run, &["-c", "none", &p(&rgb), &p(&ycbcr_valid)]).0,
        0
    );
    let mut y_bad_sub = fs::read(&ycbcr_valid).unwrap();
    patch_le_u16_tag(&mut y_bad_sub, 531, 99);
    // Also corrupt YCBCRSUBSAMPLING count=2 pair [2, 2] -> [0, 0] in IFD inline value (4 bytes for 2 SHORTs!)
    {
        let ifd_off = u32::from_le_bytes(y_bad_sub[4..8].try_into().unwrap()) as usize;
        let n_ent =
            u16::from_le_bytes(y_bad_sub[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
        for i in 0..n_ent {
            let off = ifd_off + 2 + i * 12;
            if u16::from_le_bytes(y_bad_sub[off..off + 2].try_into().unwrap()) == 530 {
                y_bad_sub[off + 8..off + 12].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let bad_ycbcr = dir.file("bad_ycbcr.tif");
    fs::write(&bad_ycbcr, &y_bad_sub).unwrap();
    if let Ok(byf) = libtiff_cli::common::open_tiff_read(&bad_ycbcr, None) {
        let _ = ensure_rgba_ready(&byf);
    }
    let mut y_bad_pos = fs::read(&ycbcr_valid).unwrap();
    patch_le_u16_tag(&mut y_bad_pos, 531, 99);
    let bad_ycbcr_pos = dir.file("bad_ycbcr_pos.tif");
    fs::write(&bad_ycbcr_pos, &y_bad_pos).unwrap();
    if let Ok(bpf) = libtiff_cli::common::open_tiff_read(&bad_ycbcr_pos, None) {
        let _ = ensure_rgba_ready(&bpf);
    }

    let all_tags_p = dir.file("all_tags.tif");
    build_be_or_custom_tiff(&all_tags_p, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1]))
            .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[0u8; 4], r, 0).unwrap();
        }
    });
    let all_tags_bytes = fs::read(&all_tags_p).unwrap();
    for (tag, val) in [(284u16, 99u16), (266, 99), (274, 99), (339, 99)] {
        let mut tb = all_tags_bytes.clone();
        patch_le_u16_tag(&mut tb, tag, val);
        let tp = dir.file(&format!("bad_t_{tag}.tif"));
        fs::write(&tp, &tb).unwrap();
        if let Ok(mut tf) = libtiff_cli::common::open_tiff_read(&tp, None) {
            let _ = ensure_rgba_ready(&tf);
            let _ = read_raw_contig_or_separate_scanlines(&mut tf);
        }
    }

    // 1. -c zip succeeds on all 8 byte/bilevel tools + unconfigured scheme 9999 fails apply_compression
    let raw16 = dir.file("raw16.bin");
    fs::write(&raw16, vec![5u8; 16]).unwrap();
    let ok_ppm2 = dir.file("ok2.ppm");
    fs::write(&ok_ppm2, b"P5\n2 2\n255\n\x01\x02\x03\x04").unwrap();
    for (name, args) in [
        ("pal2rgb", vec!["-c", "zip", &p(&pal8), &p(&out_tif)]),
        ("tiff2bw", vec!["-c", "zip", &p(&rgb), &p(&out_tif)]),
        ("tiffdither", vec!["-c", "zip", &p(&gray_w0), &p(&out_tif)]),
        ("tiffmedian", vec!["-c", "zip", &p(&rgb), &p(&out_tif)]),
        ("tiff2rgba", vec!["-c", "zip", &p(&rgb), &p(&out_tif)]),
        (
            "raw2tiff",
            vec!["-c", "zip", "-w", "4", "-l", "4", &p(&raw16), &p(&out_tif)],
        ),
        ("ppm2tiff", vec!["-c", "zip", &p(&ok_ppm2), &p(&out_tif)]),
        ("rgb2ycbcr", vec!["-c", "zip", &p(&rgb), &p(&out_tif)]),
    ] {
        let f: ToolRunFn = match name {
            "pal2rgb" => pal2rgb::run,
            "tiff2bw" => tiff2bw::run,
            "tiffdither" => tiffdither::run,
            "tiffmedian" => tiffmedian::run,
            "tiff2rgba" => tiff2rgba::run,
            "raw2tiff" => raw2tiff::run,
            "ppm2tiff" => ppm2tiff::run,
            _ => rgb2ycbcr::run,
        };
        assert_eq!(run_fn(f, &args).0, 0, "{name} -c zip");
    }
    assert_eq!(
        run_fn(tiffdither::run, &["-c", "jpeg", &p(&gray_w0), &p(&out_tif)]).0,
        1
    );
    {
        let mut unc_f =
            libtiff_cli::common::create_tiff_write(&dir.file("unc_apply.tif"), false).unwrap();
        assert!(
            libtiff_cli::common::apply_compression(
                &mut unc_f,
                libtiff_cli::common::CompressionSpec::simple(9999)
            )
            .is_err()
        );
    }

    // 2. Unwritable output path across all remaining writer tools
    let bad_out = "/nonexistent_dir_xyz_99/out.tif";
    for (name, f, args) in [
        (
            "fax2tiff",
            fax2tiff::run as ToolRunFn,
            vec!["-U", "-X", "32", "-o", bad_out, &p(&raw_fax)],
        ),
        ("pal2rgb", pal2rgb::run, vec![&p(&pal8), bad_out]),
        ("ppm2tiff", ppm2tiff::run, vec![&p(&ok_ppm2), bad_out]),
        (
            "raw2tiff",
            raw2tiff::run,
            vec!["-w", "4", "-l", "4", &p(&raw16), bad_out],
        ),
        ("rgb2ycbcr", rgb2ycbcr::run, vec![&p(&rgb), bad_out]),
        ("thumbnail", thumbnail::run, vec![&p(&rgb), bad_out]),
        ("tiff2bw", tiff2bw::run, vec![&p(&rgb), bad_out]),
        ("tiffdither", tiffdither::run, vec![&p(&gray_w0), bad_out]),
        ("tiffmedian", tiffmedian::run, vec![&p(&rgb), bad_out]),
    ] {
        assert_eq!(run_fn(f, &args).0, 1, "{name} bad output");
    }

    // 3. Corrupt next_ifd_offset -> read_directory Err across directory-looping tools
    let mut bad_next_b = base_bytes.clone();
    {
        let ifd_off = u32::from_le_bytes(bad_next_b[4..8].try_into().unwrap()) as usize;
        let n_ent =
            u16::from_le_bytes(bad_next_b[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
        let next_off = ifd_off + 2 + n_ent * 12;
        bad_next_b[next_off..next_off + 4].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
    }
    let bad_next_p = dir.file("bad_next.tif");
    fs::write(&bad_next_p, &bad_next_b).unwrap();
    for (name, f, args) in [
        (
            "tiff2ps -a",
            tiff2ps::run as ToolRunFn,
            vec!["-a", &p(&bad_next_p)],
        ),
        (
            "tiff2pdf",
            tiff2pdf::run,
            vec!["-o", &p(&out_pdf), &p(&bad_next_p)],
        ),
        (
            "tiff2rgba",
            tiff2rgba::run,
            vec![&p(&bad_next_p), &p(&out_tif)],
        ),
        (
            "rgb2ycbcr",
            rgb2ycbcr::run,
            vec![&p(&bad_next_p), &p(&out_tif)],
        ),
        (
            "thumbnail",
            thumbnail::run,
            vec![&p(&bad_next_p), &p(&out_tif)],
        ),
    ] {
        assert_eq!(run_fn(f, &args).0, 0, "{name} bad next IFD");
    }
    let mut bad_g3_next = fs::read(&g3_wide).unwrap();
    {
        let ifd_off = u32::from_le_bytes(bad_g3_next[4..8].try_into().unwrap()) as usize;
        let n_ent =
            u16::from_le_bytes(bad_g3_next[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
        let next_off = ifd_off + 2 + n_ent * 12;
        bad_g3_next[next_off..next_off + 4].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
    }
    let bad_g3_next_p = dir.file("bad_g3_next.tif");
    fs::write(&bad_g3_next_p, &bad_g3_next).unwrap();
    assert_eq!(run_fn(fax2ps::run, &[&p(&bad_g3_next_p)]).0, 0);

    // 4. Missing width & corrupt LZW across pixel-extract branches + G4 corrupt strip offset
    let mut no_w_mono = fs::read(&bi_b0).unwrap();
    rename_le_tag(&mut no_w_mono, 256, 299);
    let no_w_mono_p = dir.file("no_w_mono.tif");
    fs::write(&no_w_mono_p, &no_w_mono).unwrap();
    let cp = dir.file("cmyk_tmp.tif");
    write_simple_tiff(
        &cp,
        4,
        4,
        4,
        8,
        Photometric::Separated,
        PlanarConfig::Contig,
        compression::NONE,
        &[0u8; 64],
    );
    let mut no_w_cmyk = fs::read(&cp).unwrap();
    rename_le_tag(&mut no_w_cmyk, 256, 299);
    let no_w_cmyk_p = dir.file("no_w_cmyk.tif");
    fs::write(&no_w_cmyk_p, &no_w_cmyk).unwrap();
    let mut no_w_rgb = fs::read(&rgb).unwrap();
    rename_le_tag(&mut no_w_rgb, 256, 299);
    let no_w_rgb_p = dir.file("no_w_rgb.tif");
    fs::write(&no_w_rgb_p, &no_w_rgb).unwrap();

    for path in [&no_w_mono_p, &no_w_cmyk_p, &no_w_rgb_p] {
        assert_eq!(run_fn(tiff2ps::run, &[&p(path)]).0, 1);
        assert_eq!(run_fn(tiff2pdf::run, &[&p(path)]).0, 1);
    }
    assert_eq!(run_fn(tiff2bw::run, &[&p(&no_w_rgb_p), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(tiffdither::run, &[&p(&no_w_tif), &p(&out_tif)]).0, 1);
    assert_eq!(
        run_fn(tiffmedian::run, &[&p(&no_w_rgb_p), &p(&out_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(rgb2ycbcr::run, &[&p(&no_w_rgb_p), &p(&out_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(thumbnail::run, &[&p(&no_w_rgb_p), &p(&out_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2rgba::run, &[&p(&no_w_rgb_p), &p(&out_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2ps::run, &[&p(&dir.file("missing_ps.tif"))]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2pdf::run, &[&p(&dir.file("missing_pdf.tif"))]).0,
        1
    );
    assert_eq!(
        run_fn(
            pal2rgb::run,
            &[&p(&dir.file("missing_pal.tif")), &p(&out_tif)]
        )
        .0,
        1
    );
    assert_eq!(run_fn(tiffdither::run, &[]).0, 1);

    // G4 corrupt strip offset in tiff2pdf passthrough
    let g4_1s = dir.file("g4_1s.tif");
    write_simple_tiff(
        &g4_1s,
        16,
        8,
        1,
        1,
        Photometric::MinIsWhite,
        PlanarConfig::Contig,
        compression::CCITT_FAX4,
        &[0xF0u8; 16],
    );
    let mut g4_cor = fs::read(&g4_1s).unwrap();
    {
        let ifd_off = u32::from_le_bytes(g4_cor[4..8].try_into().unwrap()) as usize;
        let n_ent = u16::from_le_bytes(g4_cor[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
        for i in 0..n_ent {
            let off = ifd_off + 2 + i * 12;
            if u16::from_le_bytes(g4_cor[off..off + 2].try_into().unwrap()) == 273 {
                g4_cor[off + 8..off + 12].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
            }
        }
    }
    let g4_cor_p = dir.file("g4_cor.tif");
    fs::write(&g4_cor_p, &g4_cor).unwrap();
    assert_eq!(run_fn(tiff2pdf::run, &[&p(&g4_cor_p)]).0, 1);

    // Corrupt LZW contig tile, separate tile, separate strip
    let lzw_tile_c = dir.file("lzw_tile_c.tif");
    build_be_or_custom_tiff(&lzw_tile_c, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
        f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.write_encoded_tile(0, &[42u8; 768]).unwrap();
    });
    let mut ltc_b = fs::read(&lzw_tile_c).unwrap();
    for b in &mut ltc_b[8..18] {
        *b = 0xFF;
    }
    fs::write(&lzw_tile_c, &ltc_b).unwrap();
    assert_eq!(
        run_fn(tiff2rgba::run, &["-b", &p(&lzw_tile_c), &p(&out_tif)]).0,
        1
    );
    let mut ltc_f = libtiff_cli::common::open_tiff_read(&lzw_tile_c, None).unwrap();
    assert!(read_raw_contig_or_separate_scanlines(&mut ltc_f).is_err());

    let lzw_tile_s = dir.file("lzw_tile_s.tif");
    build_be_or_custom_tiff(&lzw_tile_s, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
        f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        for s in 0..3u32 {
            f.write_encoded_tile(s, &[42u8; 256]).unwrap();
        }
    });
    let mut lts_b = fs::read(&lzw_tile_s).unwrap();
    for b in &mut lts_b[8..18] {
        *b = 0xFF;
    }
    fs::write(&lzw_tile_s, &lts_b).unwrap();
    let mut lts_f = libtiff_cli::common::open_tiff_read(&lzw_tile_s, None).unwrap();
    assert!(read_raw_contig_or_separate_scanlines(&mut lts_f).is_err());

    let lzw_strip_s = dir.file("lzw_strip_s.tif");
    build_be_or_custom_tiff(&lzw_strip_s, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for s in 0..3u16 {
            for r in 0..4u32 {
                f.write_scanline(&[42u8; 8], r, s).unwrap();
            }
        }
    });
    let mut lss_b = fs::read(&lzw_strip_s).unwrap();
    for b in &mut lss_b[8..18] {
        *b = 0xFF;
    }
    fs::write(&lzw_strip_s, &lss_b).unwrap();
    let mut lss_f = libtiff_cli::common::open_tiff_read(&lzw_strip_s, None).unwrap();
    assert!(read_raw_contig_or_separate_scanlines(&mut lss_f).is_err());

    // 5. fax_raw: align_byte rem!=0, Pass at end of row (accum>0), all 7 read_2d_mode Eof arms
    let mut g3_misaligned = FaxBitWriter::new();
    g3_misaligned.write_bits(0b0000_0000_0001, 12); // initial EOL
    g3_misaligned.write_bits(0b10011, 5); // W8
    g3_misaligned.write_bits(0b0000_0000_0001, 12); // EOL at bit 29 (rem = 5 != 0 -> align_byte!)
    g3_misaligned.write_bits(0, 3); // pad to byte 32
    g3_misaligned.write_bits(0b10011, 5); // W8
    g3_misaligned.write_bits(0b0000_0000_0001, 12);
    let g3_ma_p = dir.file("g3_ma.fax");
    fs::write(&g3_ma_p, g3_misaligned.finish()).unwrap();
    let _ = run_fn(
        fax2tiff::run,
        &[
            "-3",
            "-1",
            "-A",
            "-M",
            "-X",
            "8",
            "-o",
            &p(&out_tif),
            &p(&g3_ma_p),
        ],
    );

    // G4 row ending with Pass (b2 = width = 16 -> accum > 0 at line 1593)
    let mut g4_pass_end = FaxBitWriter::new();
    g4_pass_end.write_bits(0b001, 3); // H
    g4_pass_end.write_bits(0b1011, 4); // W4
    g4_pass_end.write_bits(0b0000_0111, 7); // B12 (total 16) -> 0b0000_0111? B12 = 0b0000_111 -> 7 bits
    g4_pass_end.write_bits(0b0001, 4); // Row 1: Pass -> b2 = 16, accum = 16!
    g4_pass_end.write_bits(0b0000_0000_0001, 12);
    g4_pass_end.write_bits(0b0000_0000_0001, 12);
    let g4_pe_p = dir.file("g4_pe.fax");
    fs::write(&g4_pe_p, g4_pass_end.finish()).unwrap();
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &["-4", "-M", "-X", "16", "-o", &p(&out_tif), &p(&g4_pe_p)]
        )
        .0,
        0
    );

    // All read_2d_mode Eof arms via exact 2-byte (16-bit) G4 streams on width 32:
    let g4_eofs: &[&[(u16, u8)]] = &[
        // 16 bits consumed (H(3) + W12(6) + B10(7) -> a0=22 < 32, remaining=0) -> b0 Eof
        &[(0b001, 3), (0b00_1000, 6), (0b000_0100, 7)],
        // 15 bits + 0 -> b1 Eof: H(3) + W10(5) + B10(7) = 15 bits, pad 0
        &[(0b001, 3), (0b00111, 5), (0b000_0100, 7), (0, 1)],
        // 14 bits + 01 -> b2 Eof (after b1=1) and 00 -> b2 Eof (after b1=0): H(3) + W11(5) + B8(6) = 14 bits
        &[(0b001, 3), (0b01000, 5), (0b00_0101, 6), (0b01, 2)],
        &[(0b001, 3), (0b01000, 5), (0b00_0101, 6), (0b00, 2)],
        // 13 bits + 000 -> b3 Eof: H(3) + W9(5) + B7(5) = 13 bits
        &[(0b001, 3), (0b10100, 5), (0b00011, 5), (0b000, 3)],
        // 12 bits + 0000 -> b4 Eof: H(3) + W4(4) + B7(5) = 12 bits
        &[(0b001, 3), (0b1011, 4), (0b00011, 5), (0b0000, 4)],
        // 11 bits + 00001 -> b5 Eof (Vr2/Vl2) and 00000 -> b5 Eof: H(3) + W4(4) + B6(4) = 11 bits
        &[(0b001, 3), (0b1011, 4), (0b0010, 4), (0b0_0001, 5)],
        &[(0b001, 3), (0b1011, 4), (0b0010, 4), (0b0_0000, 5)],
        // 10 bits + 000001 -> b6 Eof (Vr3/Vl3) and 000000 -> b6 Eof (EolPrefix/Bad): H(3) + W4(4) + B2(3) = 10 bits -> 6 left? H(3)+W2(4)+B3(2)=9 -> 7 left; B2 is 0b11 (2b) -> 3+4+2=9! Use W4(4)+B1(3) = 10 -> H(3)+W4(4)+B1(3)=10 -> 6 left!
        &[(0b001, 3), (0b1011, 4), (0b010, 3), (0b00_0001, 6)],
        &[(0b001, 3), (0b1011, 4), (0b010, 3), (0b00_0000, 6)],
    ];
    for seq in g4_eofs {
        let mut bw = FaxBitWriter::new();
        for &(val, len) in *seq {
            bw.write_bits(val, len);
        }
        let ep = dir.file("g4_eof_seq.fax");
        fs::write(&ep, bw.finish()).unwrap();
        let _ = run_fn(
            fax2tiff::run,
            &["-4", "-M", "-X", "32", "-o", &p(&out_tif), &p(&ep)],
        );
    }

    // 6. Test prepare_tiff_write & map_tiff_err error paths via FailOnFlushIo
    let armed_pw = Arc::new(AtomicBool::new(false));
    let mut pw_f = TiffFile::create(
        BoxedIo::new(FailOnFlushIo {
            inner: MemIo::new(),
            fail_writes: armed_pw.clone(),
        }),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    // Invalid ResolveRPS (0) & invalid tag type fail in prepare_tiff_write
    assert!(
        libtiff_cli::common::prepare_tiff_write(
            None,
            &mut pw_f,
            &[
                (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4])),
                (tag_ids::IMAGELENGTH, TagValue::Longs(vec![4])),
                (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
                (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
                (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1])),
                (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1])),
            ],
            libtiff_cli::common::CompressionSpec::simple(compression::NONE),
            Some(0),
            &[],
        )
        .is_err()
    );
    assert!(
        libtiff_cli::common::prepare_tiff_write(
            None,
            &mut pw_f,
            &[(tag_ids::IMAGEWIDTH, TagValue::Ascii(String::from("bad")))],
            libtiff_cli::common::CompressionSpec::simple(compression::NONE),
            None,
            &[],
        )
        .is_err()
    );
    armed_pw.store(true, Ordering::Relaxed);
    let _ = libtiff_cli::common::map_tiff_err::<()>("c", Err(TiffError::Io(String::from("e"))));
    let _ = libtiff_cli::common::map_tiff_err::<usize>("c", Err(TiffError::Io(String::from("e"))));
    let _ = libtiff_cli::common::map_tiff_err::<u32>("c", Err(TiffError::Io(String::from("e"))));
    let _ = libtiff_cli::common::map_tiff_err::<u64>("c", Err(TiffError::Io(String::from("e"))));
    let _ = libtiff_cli::common::map_tiff_err::<bool>("c", Err(TiffError::Io(String::from("e"))));

    // 7. Hit remaining uncovered branches across tools and helpers
    // raw2tiff -L and -p pixel; pal2rgb -p contig
    assert_eq!(
        run_fn(
            raw2tiff::run,
            &[
                "-L",
                "-i",
                "pixel",
                "-w",
                "2",
                "-l",
                "2",
                "-b",
                "3",
                &p(&raw16),
                &p(&out_tif)
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(pal2rgb::run, &["-p", "contig", &p(&pal8), &p(&out_tif)]).0,
        0
    );

    // tiff2pdf -u i -r d -e "" and non-byte-aligned JPEG stream (JpegBitWriter::flush)
    assert_eq!(
        run_fn(
            tiff2pdf::run,
            &["-u", "i", "-r", "d", "-e", "", "-o", &p(&out_pdf), &p(&rgb)]
        )
        .0,
        0
    );
    for seed in 1u8..=4 {
        let jg = dir.file(&format!("jgray_{seed}.tif"));
        let mut px = vec![0u8; 64];
        for (i, b) in px.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(37 * seed)).wrapping_add(seed * 13);
        }
        write_simple_tiff(
            &jg,
            8,
            8,
            1,
            8,
            Photometric::MinIsBlack,
            PlanarConfig::Contig,
            compression::NONE,
            &px,
        );
        assert_eq!(
            run_fn(
                tiff2pdf::run,
                &["-j", "-q", "75", "-o", &p(&out_pdf), &p(&jg)]
            )
            .0,
            0
        );
    }

    // tiffmedian exact-multiple-of-8 colors hitting nearest_palette_idx dist == 0 break
    let exact8 = dir.file("exact8.tif");
    let mut e8_px = [8u8, 16, 24].repeat(8);
    e8_px.extend_from_slice(&[200u8, 208, 216].repeat(8));
    write_simple_tiff(
        &exact8,
        4,
        4,
        3,
        8,
        Photometric::Rgb,
        PlanarConfig::Contig,
        compression::NONE,
        &e8_px,
    );
    assert_eq!(
        run_fn(
            tiffmedian::run,
            &["-C", "2", "-c", "none", &p(&exact8), &p(&out_tif)]
        )
        .0,
        0
    );

    // ppm2tiff "P6   " (magic without width token)
    let ppm_nowidth = dir.file("nowidth.ppm");
    fs::write(&ppm_nowidth, b"P6   \n").unwrap();
    assert_eq!(
        run_fn(ppm2tiff::run, &[&p(&ppm_nowidth), &p(&out_tif)]).0,
        1
    );

    // common::get_resolution_dpi with ResolutionUnit = 3 (cm) & YCbCrPositioning = 1 via read_directory_as_rgba
    let cm_res = dir.file("cm_res.tif");
    build_be_or_custom_tiff(&cm_res, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(100, 1)]),
        )
        .unwrap();
        f.set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(100, 1)]),
        )
        .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[128u8; 4], r, 0).unwrap();
        }
    });
    assert_eq!(run_fn(tiff2ps::run, &["-O", &p(&out_ps), &p(&cm_res)]).0, 0);
    let mut yv_f = libtiff_cli::common::open_tiff_read(&ycbcr_valid, None).unwrap();
    assert!(read_directory_as_rgba(&mut yv_f).is_ok());

    // tiff2ps -o invalid offset & -3 zero-runs / ascii85 'z' candidate
    assert_eq!(run_fn(tiff2ps::run, &["-o", "999999", &p(&rgb)]).0, 1);
    let z64 = dir.file("z64.tif");
    write_simple_tiff(
        &z64,
        128,
        128,
        1,
        8,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        &vec![0u8; 128 * 128],
    );
    assert_eq!(
        run_fn(tiff2ps::run, &["-3", "-O", &p(&out_ps), &p(&z64)]).0,
        0
    );

    // Corrupt LZW strips covering tiff2ps / tiff2pdf / pal2rgb / tiff2rgba -b fast & fallback branches
    let corrupt_lzw = |name: &str,
                       w: u32,
                       h: u32,
                       spp: u16,
                       bps: u16,
                       photo: Photometric,
                       ori: Option<u16>,
                       data: &[u8]| {
        let pth = dir.file(name);
        build_be_or_custom_tiff(&pth, ContainerFormat::classic_le(), |f| {
            f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
                .unwrap();
            f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
                .unwrap();
            f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
                .unwrap();
            f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
                .unwrap();
            f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
                .unwrap();
            f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::LZW]),
            )
            .unwrap();
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
                .unwrap();
            if let Some(o) = ori {
                f.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![o]))
                    .unwrap();
            }
            if photo == Photometric::Palette {
                f.set_field(
                    tag_ids::COLORMAP,
                    TagValue::Shorts(vec![0u16; 3 * (1usize << bps)]),
                )
                .unwrap();
            }
            let rb = (w as usize * usize::from(spp) * usize::from(bps)).div_ceil(8);
            for y in 0..h {
                f.write_scanline(&data[y as usize * rb..(y as usize + 1) * rb], y, 0)
                    .unwrap();
            }
        });
        let mut b = fs::read(&pth).unwrap();
        b[8] = 0xFF;
        b[9] = 0xFF;
        fs::write(&pth, &b).unwrap();
        pth
    };

    let cor_1b_mono = corrupt_lzw(
        "cor_1m.tif",
        16,
        4,
        1,
        1,
        Photometric::MinIsBlack,
        None,
        &[0xAA; 8],
    );
    let cor_8b_cmyk = corrupt_lzw(
        "cor_cmyk.tif",
        8,
        4,
        4,
        8,
        Photometric::Separated,
        None,
        &[0x55; 128],
    );
    let cor_8b_gray = corrupt_lzw(
        "cor_gray.tif",
        8,
        4,
        1,
        8,
        Photometric::MinIsBlack,
        None,
        &[0x55; 32],
    );
    let cor_1b_pal = corrupt_lzw(
        "cor_1pal.tif",
        16,
        4,
        1,
        1,
        Photometric::Palette,
        None,
        &[0xAA; 8],
    );
    let cor_8b_pal = corrupt_lzw(
        "cor_8pal.tif",
        8,
        4,
        1,
        8,
        Photometric::Palette,
        None,
        &[0u8; 32],
    );
    let cor_rot_rgb = corrupt_lzw(
        "cor_rotrgb.tif",
        8,
        4,
        3,
        8,
        Photometric::Rgb,
        Some(6),
        &[0x55; 96],
    );

    for pth in [&cor_1b_mono, &cor_8b_cmyk, &cor_8b_gray, &cor_1b_pal] {
        assert_eq!(run_fn(tiff2ps::run, &[&p(pth)]).0, 1);
        assert_eq!(run_fn(tiff2pdf::run, &[&p(pth)]).0, 1);
    }
    assert_eq!(run_fn(pal2rgb::run, &[&p(&cor_8b_pal), &p(&out_tif)]).0, 1);
    assert_eq!(
        run_fn(tiff2rgba::run, &["-b", &p(&no_w_rgb_p), &p(&out_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2rgba::run, &["-b", &p(&cor_rot_rgb), &p(&out_tif)]).0,
        1
    );

    // thumbnail: read_raw_contig_or_separate_scanlines succeeds, then read_directory_as_rgba fails (missing ColorMap on Palette)
    let pal_nocmap = dir.file("pal_nocmap.tif");
    build_be_or_custom_tiff(&pal_nocmap, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[0u8; 4], r, 0).unwrap();
        }
    });
    assert_eq!(
        run_fn(thumbnail::run, &[&p(&pal_nocmap), &p(&out_tif)]).0,
        1
    );

    // Multi-directory TIFF with valid IFD 0 and invalid PHOTOMETRIC=99 on IFD 1 -> fails inside read_directory()/set_directory(1)!
    let patch_ifd1_photo99 = |pth: &Path| {
        let mut b = fs::read(pth).unwrap();
        let ifd0 = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let n0 = u16::from_le_bytes(b[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
        let next0_off = ifd0 + 2 + n0 * 12;
        let ifd1 = u32::from_le_bytes(b[next0_off..next0_off + 4].try_into().unwrap()) as usize;
        let n1 = u16::from_le_bytes(b[ifd1..ifd1 + 2].try_into().unwrap()) as usize;
        for i in 0..n1 {
            let off = ifd1 + 2 + i * 12;
            if u16::from_le_bytes(b[off..off + 2].try_into().unwrap()) == 262 {
                b[off + 8..off + 10].copy_from_slice(&99u16.to_le_bytes());
            }
        }
        fs::write(pth, &b).unwrap();
    };
    let dir2_rgb = dir.file("dir2_rgb_bad1.tif");
    build_be_or_custom_tiff(&dir2_rgb, ContainerFormat::classic_le(), |f| {
        for d in 0..2 {
            f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            for r in 0..4u32 {
                f.write_scanline(&[10u8; 12], r, 0).unwrap();
            }
            if d == 0 {
                f.write_directory().unwrap();
            }
        }
    });
    patch_ifd1_photo99(&dir2_rgb);
    assert_eq!(run_fn(tiff2ps::run, &["-d", "1", &p(&dir2_rgb)]).0, 1);
    for (f, args) in [
        (tiff2ps::run as ToolRunFn, vec!["-a", &p(&dir2_rgb)]),
        (tiff2pdf::run, vec!["-o", &p(&out_pdf), &p(&dir2_rgb)]),
        (tiff2rgba::run, vec![&p(&dir2_rgb), &p(&out_tif)]),
        (rgb2ycbcr::run, vec![&p(&dir2_rgb), &p(&out_tif)]),
        (thumbnail::run, vec![&p(&dir2_rgb), &p(&out_tif)]),
    ] {
        assert_eq!(run_fn(f, &args).0, 0);
    }

    // 2-page G3 TIFF with IFD 1 PHOTOMETRIC=99 for fax2ps read_directory Err + all-white fax2ps + skipped page
    let dir2_fax = dir.file("dir2_fax_bad1.tif");
    build_be_or_custom_tiff(&dir2_fax, ContainerFormat::classic_le(), |f| {
        for d in 0..2 {
            f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            f.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX3]),
            )
            .unwrap();
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            for r in 0..4u32 {
                f.write_scanline(&[0u8; 2], r, 0).unwrap();
            }
            if d == 0 {
                f.write_directory().unwrap();
            }
        }
    });
    patch_ifd1_photo99(&dir2_fax);
    assert_eq!(run_fn(fax2ps::run, &[&p(&dir2_fax)]).0, 0);

    let all_white_fax = dir.file("all_white_fax.tif");
    build_be_or_custom_tiff(&all_white_fax, ContainerFormat::classic_le(), |f| {
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .unwrap();
        f.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX3]),
        )
        .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::PAGENUMBER, TagValue::Shorts(vec![0, 1]))
            .unwrap();
        for r in 0..4u32 {
            f.write_scanline(&[0u8; 2], r, 0).unwrap();
        }
    });
    assert_eq!(run_fn(fax2ps::run, &[&p(&all_white_fax)]).0, 0);
    assert_eq!(run_fn(fax2ps::run, &["-p", "2", &p(&all_white_fax)]).0, 0);

    // fax2tiff: -7 -f (Class F G3) and -r 0 with -7 and -u
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-7",
                "-f",
                "-r",
                "0",
                "-X",
                "32",
                "-o",
                &p(&out_tif),
                &p(&raw_fax)
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-u",
                "-r",
                "0",
                "-X",
                "32",
                "-o",
                &p(&out_tif),
                &p(&raw_fax)
            ]
        )
        .0,
        0
    );

    // fax2tiff -7 -c (non-Class-F G3), tiff2ps valid -o offset, and tiff2pdf ResolutionUnit=3
    assert_eq!(
        run_fn(
            fax2tiff::run,
            &[
                "-U",
                "-7",
                "-c",
                "-X",
                "32",
                "-o",
                &p(&out_tif),
                &p(&raw_fax),
            ]
        )
        .0,
        0
    );
    let rgb_b = fs::read(&rgb).unwrap();
    let rgb_ifd0 = u32::from_le_bytes(rgb_b[4..8].try_into().unwrap()).to_string();
    assert_eq!(
        run_fn(
            tiff2ps::run,
            &["-o", &rgb_ifd0, "-O", &p(&out_ps), &p(&rgb)]
        )
        .0,
        0
    );
    assert_eq!(
        run_fn(tiff2pdf::run, &["-o", &p(&out_pdf), &p(&cm_res)]).0,
        0
    );

    // Linux /dev/full hits TiffFile::create error inside create_tiff_write
    if Path::new("/dev/full").exists() {
        assert_eq!(run_fn(tiff2bw::run, &[&p(&rgb), "/dev/full"]).0, 1);
    }

    // Exercise tiffinfo (ImageDepth, multi-entry bps/sf, unknown compression, -D truncated strip),
    // tiff2ps (-a corrupt next_ifd & missing ImageWidth/Length), fax2ps (corrupt next_ifd),
    // tiff2bw (invalid photometric & Palette missing ColorMap), tiff2pdf/tiffcmp missing dims,
    // and rgb2ycbcr/thumbnail/tiff2rgba corrupt second IFD.
    let tmp = TempDir::new("extra");
    let depth_tif = tmp.file("depth_unk.tif");
    let mut dw = TiffFile::create(
        FileIo::create(&depth_tif).unwrap(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    dw.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    dw.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    dw.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    dw.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
        .unwrap();
    dw.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    dw.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1]))
        .unwrap();
    dw.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    dw.write_raw_strip(0, &[1u8; 32]).unwrap();
    dw.close().unwrap();
    let (rc_i, info_out, err_i) = run_fn(libtiff_cli::tiffinfo::run, &[&p(&depth_tif)]);
    assert_eq!(rc_i, 0, "{err_i}");
    assert!(info_out.contains("Image Depth: 2"), "{info_out}");

    // Raw IFD with unknown Compression=9999 and multi-entry BitsPerSample=[8,8], SampleFormat=[1,1]
    let unk_comp_tif = tmp.file("unk_comp.tif");
    let unk_raw = {
        let mut raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        raw.extend_from_slice(&8u16.to_le_bytes());
        let ent = |t: u16, dt: u16, c: u32, v: u32| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..2].copy_from_slice(&t.to_le_bytes());
            b[2..4].copy_from_slice(&dt.to_le_bytes());
            b[4..8].copy_from_slice(&c.to_le_bytes());
            b[8..12].copy_from_slice(&v.to_le_bytes());
            b
        };
        let inline_u16_pair = |a: u16, b: u16| -> u32 { u32::from(a) | (u32::from(b) << 16) };
        raw.extend_from_slice(&ent(256, 4, 1, 2)); // ImageWidth
        raw.extend_from_slice(&ent(257, 4, 1, 2)); // ImageLength
        raw.extend_from_slice(&ent(258, 3, 2, inline_u16_pair(8, 8))); // BitsPerSample
        raw.extend_from_slice(&ent(259, 3, 1, 9999)); // Compression (unknown)
        raw.extend_from_slice(&ent(273, 4, 1, 110)); // StripOffsets
        raw.extend_from_slice(&ent(277, 3, 1, 2)); // SamplesPerPixel
        raw.extend_from_slice(&ent(279, 4, 1, 8)); // StripByteCounts
        raw.extend_from_slice(&ent(339, 3, 2, inline_u16_pair(1, 1))); // SampleFormat
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 8]);
        raw
    };
    fs::write(&unk_comp_tif, &unk_raw).unwrap();
    let (_, unk_out, _) = run_fn(libtiff_cli::tiffinfo::run, &[&p(&unk_comp_tif)]);
    assert!(unk_out.contains("scheme 9999"));
    assert!(unk_out.contains("Bits/Sample: 8"));
    assert!(unk_out.contains("Sample Format: unsigned integer"));
    let _ = run_fn(libtiff_cli::tiffinfo::run, &["-D", &p(&unk_comp_tif)]);

    // Create a stripped RGB with corrupted next_ifd offset pointing near EOF to exercise read_directory Err paths.
    let mut bad_next = fs::read(&rgb).unwrap();
    let ifd0_off = u32::from_le_bytes(bad_next[4..8].try_into().unwrap()) as usize;
    let cnt0 = u16::from_le_bytes([bad_next[ifd0_off], bad_next[ifd0_off + 1]]) as usize;
    let next_ptr = ifd0_off + 2 + cnt0 * 12;
    // Point IFD0's next_ifd to self (cycle) so read_directory() returns Ok(false) (S1-T09-CONF-R2-001).
    bad_next[next_ptr..next_ptr + 4].copy_from_slice(&(ifd0_off as u32).to_le_bytes());
    let bad_next_tif = tmp.file("bad_next.tif");
    fs::write(&bad_next_tif, &bad_next).unwrap();
    assert_eq!(
        run_fn(tiff2ps::run, &["-a", "-O", &p(&out_ps), &p(&bad_next_tif)]).0,
        0
    );
    assert_eq!(run_fn(fax2ps::run, &[&p(&bad_next_tif)]).0, 0);
    assert_eq!(
        run_fn(rgb2ycbcr::run, &[&p(&bad_next_tif), &p(&out_tif)]).0,
        0
    );
    assert_eq!(
        run_fn(thumbnail::run, &[&p(&bad_next_tif), &p(&out_tif)]).0,
        0
    );
    assert_eq!(
        run_fn(tiff2rgba::run, &[&p(&bad_next_tif), &p(&out_tif)]).0,
        0
    );

    // Minimal IFD missing ImageWidth / ImageLength for tiff2ps, tiff2pdf, tiffcmp, plus bad photometric in tiff2bw.
    let no_w_ifd = {
        let mut raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        raw.extend_from_slice(&3u16.to_le_bytes()); // 3 entries: Length, StripOffsets, StripByteCounts (sorted)
        let ent = |t: u16, dt: u16, c: u32, v: u32| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..2].copy_from_slice(&t.to_le_bytes());
            b[2..4].copy_from_slice(&dt.to_le_bytes());
            b[4..8].copy_from_slice(&c.to_le_bytes());
            b[8..12].copy_from_slice(&v.to_le_bytes());
            b
        };
        raw.extend_from_slice(&ent(257, 4, 1, 2)); // ImageLength
        raw.extend_from_slice(&ent(273, 4, 1, 50)); // StripOffsets
        raw.extend_from_slice(&ent(279, 4, 1, 4)); // StripByteCounts
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 4]);
        raw
    };
    let no_w_tif = tmp.file("no_w.tif");
    fs::write(&no_w_tif, &no_w_ifd).unwrap();
    assert_eq!(
        run_fn(tiff2ps::run, &["-O", &p(&out_ps), &p(&no_w_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2pdf::run, &["-o", &p(&out_pdf), &p(&no_w_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(libtiff_cli::tiffcmp::run, &[&p(&no_w_tif), &p(&no_w_tif)]).0,
        2
    );

    let no_h_ifd = {
        let mut raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        raw.extend_from_slice(&3u16.to_le_bytes());
        let ent = |t: u16, dt: u16, c: u32, v: u32| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..2].copy_from_slice(&t.to_le_bytes());
            b[2..4].copy_from_slice(&dt.to_le_bytes());
            b[4..8].copy_from_slice(&c.to_le_bytes());
            b[8..12].copy_from_slice(&v.to_le_bytes());
            b
        };
        raw.extend_from_slice(&ent(256, 4, 1, 2)); // ImageWidth
        raw.extend_from_slice(&ent(273, 4, 1, 50));
        raw.extend_from_slice(&ent(279, 4, 1, 4));
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 4]);
        raw
    };
    let no_h_tif = tmp.file("no_h.tif");
    fs::write(&no_h_tif, &no_h_ifd).unwrap();
    assert_eq!(
        run_fn(tiff2ps::run, &["-O", &p(&out_ps), &p(&no_h_tif)]).0,
        1
    );
    assert_eq!(
        run_fn(tiff2pdf::run, &["-o", &p(&out_pdf), &p(&no_h_tif)]).0,
        1
    );

    // Invalid Photometric=99 for tiff2bw via raw IFD.
    let bad_photo_ifd = {
        let mut raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        raw.extend_from_slice(&6u16.to_le_bytes());
        let ent = |t: u16, dt: u16, c: u32, v: u32| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..2].copy_from_slice(&t.to_le_bytes());
            b[2..4].copy_from_slice(&dt.to_le_bytes());
            b[4..8].copy_from_slice(&c.to_le_bytes());
            b[8..12].copy_from_slice(&v.to_le_bytes());
            b
        };
        raw.extend_from_slice(&ent(256, 4, 1, 2));
        raw.extend_from_slice(&ent(257, 4, 1, 2));
        raw.extend_from_slice(&ent(258, 3, 1, 8));
        raw.extend_from_slice(&ent(262, 3, 1, 99)); // Invalid photometric
        raw.extend_from_slice(&ent(273, 4, 1, 86));
        raw.extend_from_slice(&ent(279, 4, 1, 4));
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 4]);
        raw
    };
    let bad_photo_tif = tmp.file("bad_photo.tif");
    fs::write(&bad_photo_tif, &bad_photo_ifd).unwrap();
    assert_eq!(
        run_fn(tiff2bw::run, &[&p(&bad_photo_tif), &p(&out_tif)]).0,
        1
    );

    // Missing ImageWidth / ImageLength across tiffcp, tiffsplit, tiffcrop, rgb2ycbcr, thumbnail, tiff2rgba.
    assert_eq!(
        run_fn(libtiff_cli::tiffcp::run, &[&p(&no_w_tif), &p(&out_tif)]).0,
        1
    );
    let split_prefix = tmp.file("sp_miss");
    assert_eq!(
        run_fn(
            libtiff_cli::tiffsplit::run,
            &[&p(&no_w_tif), &p(&split_prefix)]
        )
        .0,
        1
    );
    assert_eq!(
        run_fn(
            libtiff_cli::tiffsplit::run,
            &[&p(&no_h_tif), &p(&split_prefix)]
        )
        .0,
        1
    );
    assert_eq!(
        run_fn(libtiff_cli::tiffcrop::run, &[&p(&no_w_tif), &p(&out_tif)]).0,
        1
    );
    assert_eq!(run_fn(rgb2ycbcr::run, &[&p(&no_w_tif), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(thumbnail::run, &[&p(&no_w_tif), &p(&out_tif)]).0, 1);
    assert_eq!(run_fn(tiff2rgba::run, &[&p(&no_w_tif), &p(&out_tif)]).0, 1);

    // Raw tiled IFDs missing ImageWidth / ImageLength exercised via tiffinfo -D.
    let tiled_missing = |include_w: bool, name: &str| {
        let mut raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        raw.extend_from_slice(&5u16.to_le_bytes());
        let ent = |t: u16, dt: u16, c: u32, v: u32| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..2].copy_from_slice(&t.to_le_bytes());
            b[2..4].copy_from_slice(&dt.to_le_bytes());
            b[4..8].copy_from_slice(&c.to_le_bytes());
            b[8..12].copy_from_slice(&v.to_le_bytes());
            b
        };
        if include_w {
            raw.extend_from_slice(&ent(256, 4, 1, 16));
        } else {
            raw.extend_from_slice(&ent(257, 4, 1, 16));
        }
        raw.extend_from_slice(&ent(322, 4, 1, 16));
        raw.extend_from_slice(&ent(323, 4, 1, 16));
        raw.extend_from_slice(&ent(324, 4, 1, 80));
        raw.extend_from_slice(&ent(325, 4, 1, 16));
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.resize(96, 0);
        let pth = tmp.file(name);
        fs::write(&pth, &raw).unwrap();
        pth
    };
    let tile_no_w = tiled_missing(false, "tile_no_w.tif");
    let tile_no_h = tiled_missing(true, "tile_no_h.tif");
    assert_eq!(
        run_fn(libtiff_cli::tiffinfo::run, &["-D", &p(&tile_no_w)]).0,
        1
    );
    assert_eq!(
        run_fn(libtiff_cli::tiffinfo::run, &["-D", &p(&tile_no_h)]).0,
        1
    );

    // tiffinfo -j printing JPEGTables tag (347) when stored as Undefined.
    let jt_tif = tmp.file("jpegtables.tif");
    let mut jw = TiffFile::create(
        FileIo::create(&jt_tif).unwrap(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    jw.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    jw.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    jw.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    jw.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    jw.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    jw.set_field(
        tag_ids::JPEGTABLES,
        TagValue::Undefined(vec![0xFF, 0xD8, 0xFF, 0xD9]),
    )
    .unwrap();
    jw.write_encoded_strip(0, &[0u8; 8]).unwrap();
    jw.close().unwrap();
    let (rc_jt, jt_out, _) = run_fn(libtiff_cli::tiffinfo::run, &["-j", &p(&jt_tif)]);
    assert_eq!(rc_jt, 0);
    assert!(jt_out.contains("JPEG Tables: (4 bytes)"), "{jt_out}");

    // Pure minimal IFDs with NO StripOffsets/TileOffsets (so TiffFile::open succeeds and req_u32_field fires!).
    let make_pure_missing = |tag: u16, val: u32, name: &str| {
        let mut raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        raw.extend_from_slice(&2u16.to_le_bytes());
        let ent = |t: u16, dt: u16, c: u32, v: u32| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..2].copy_from_slice(&t.to_le_bytes());
            b[2..4].copy_from_slice(&dt.to_le_bytes());
            b[4..8].copy_from_slice(&c.to_le_bytes());
            b[8..12].copy_from_slice(&v.to_le_bytes());
            b
        };
        raw.extend_from_slice(&ent(tag, 4, 1, val));
        raw.extend_from_slice(&ent(259, 3, 1, 1));
        raw.extend_from_slice(&0u32.to_le_bytes());
        let pth = tmp.file(name);
        fs::write(&pth, &raw).unwrap();
        pth
    };
    let pure_no_w = make_pure_missing(257, 2, "pure_no_w.tif");
    let pure_no_h = make_pure_missing(256, 2, "pure_no_h.tif");
    for src_miss in [&pure_no_w, &pure_no_h] {
        assert_eq!(run_fn(tiff2ps::run, &[&p(src_miss)]).0, 1);
        assert_eq!(run_fn(tiff2pdf::run, &[&p(src_miss)]).0, 1);
        assert_eq!(
            run_fn(libtiff_cli::tiffcp::run, &[&p(src_miss), &p(&out_tif)]).0,
            1
        );
        assert_eq!(
            run_fn(
                libtiff_cli::tiffsplit::run,
                &[&p(src_miss), &p(&split_prefix)]
            )
            .0,
            1
        );
        assert_eq!(
            run_fn(libtiff_cli::tiffcrop::run, &[&p(src_miss), &p(&out_tif)]).0,
            1
        );
        assert_eq!(run_fn(pal2rgb::run, &[&p(src_miss), &p(&out_tif)]).0, 1);
        assert_eq!(run_fn(tiff2bw::run, &[&p(src_miss), &p(&out_tif)]).0, 1);
        assert_eq!(run_fn(rgb2ycbcr::run, &[&p(src_miss), &p(&out_tif)]).0, 1);
        assert_eq!(run_fn(thumbnail::run, &[&p(src_miss), &p(&out_tif)]).0, 1);
        assert_eq!(run_fn(tiff2rgba::run, &[&p(src_miss), &p(&out_tif)]).0, 1);
        assert_eq!(run_fn(fax2ps::run, &[&p(src_miss)]).0, 1);
        assert_eq!(
            run_fn(libtiff_cli::tiffcmp::run, &[&p(src_miss), &p(src_miss)]).0,
            2
        );
    }

    let _ = base_bytes.len();
}
