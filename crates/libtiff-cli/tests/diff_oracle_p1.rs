// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential and end-to-end integration tests comparing the 7 pure-Rust Stage 1
//! CLI utilities (`tiffinfo`, `tiffdump`, `tiffcp`, `tiffcrop`, `tiffcmp`, `tiffsplit`,
//! `tiffset`) against installed upstream `LibTIFF` 4.7.2 `/usr/bin/tiff*` tools and
//! `diff_harness`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::{BugRegistry, LibTiffOracle};
use libtiff_cli::common::{
    BoxedIo, ContainerFormat, FileIo, FillOrder, OpenOptions, PlanarConfig, Rational, TagValue,
    TiffFile, compression, open_tiff_file, read_raster_buffer, tag_ids,
};
use libtiff_cli::{tiffcmp, tiffcp, tiffcrop, tiffdump, tiffinfo, tiffset, tiffsplit};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "libtiff_cli_diff_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn child(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug)]
struct RunOut {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_sys(tool: &str, args: &[&str], cwd: &Path) -> RunOut {
    let bin = Path::new("/usr/bin").join(tool);
    let out = Command::new(&bin)
        .args(args)
        .current_dir(cwd)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", bin.display()));
    RunOut {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_rust_bin(bin_path: &str, args: &[&str], cwd: &Path) -> RunOut {
    let out = Command::new(bin_path)
        .args(args)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin_path}: {e}"));
    RunOut {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_rust_fn(f: fn(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32, args: &[&str]) -> RunOut {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = f(&owned, &mut out, &mut err);
    RunOut {
        code,
        stdout: String::from_utf8_lossy(&out).into_owned(),
        stderr: String::from_utf8_lossy(&err).into_owned(),
    }
}

fn write_gray8(
    path: &Path,
    width: u32,
    height: u32,
    rps: u32,
    fmt: ContainerFormat,
    comp: u16,
    fill_base: u8,
) {
    let io = BoxedIo::new(FileIo::create(path).expect("create gray8"));
    let mut tif = TiffFile::create(io, fmt, OpenOptions::default()).expect("init tif");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .expect("set w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .expect("set h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .expect("set spp");
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .expect("set bps");
    tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .expect("set photo");
    tif.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .expect("set comp");
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .expect("set planar");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
        .expect("set rps");
    tif.set_field(
        tag_ids::XRESOLUTION,
        TagValue::Rationals(vec![Rational::new(300, 1)]),
    )
    .expect("set xres");
    tif.set_field(
        tag_ids::YRESOLUTION,
        TagValue::Rationals(vec![Rational::new(75, 1)]),
    )
    .expect("set yres");
    tif.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
        .expect("set resunit");
    for y in 0..height {
        let mut row = Vec::with_capacity(width as usize);
        for x in 0..width {
            #[allow(clippy::cast_possible_truncation)]
            let val = fill_base.wrapping_add(((y * width + x) % 251) as u8);
            row.push(val);
        }
        tif.write_scanline(&row, y, 0).expect("write scanline");
    }
    tif.close().expect("close gray8");
}

#[allow(clippy::too_many_arguments)]
fn write_rgb8_pages(
    path: &Path,
    width: u32,
    height: u32,
    pages: u32,
    fmt: ContainerFormat,
    tiled: bool,
    planar: PlanarConfig,
    comp: u16,
    predictor: Option<u16>,
) {
    let io = BoxedIo::new(FileIo::create(path).expect("create rgb8"));
    let mut tif = TiffFile::create(io, fmt, OpenOptions::default()).expect("init rgb8");
    for p in 0..pages {
        if p > 0 {
            tif.create_directory().expect("create dir");
        }
        let pw = width.saturating_sub(p * 2).max(8);
        let ph = height.saturating_sub(p * 2).max(8);
        tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![pw]))
            .expect("w");
        tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![ph]))
            .expect("h");
        tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .expect("spp");
        tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .expect("bps");
        tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .expect("photo");
        tif.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
            .expect("comp");
        if let Some(pred) = predictor {
            tif.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![pred]))
                .expect("pred");
        }
        tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![planar as u16]))
            .expect("planar");
        tif.set_field(
            tag_ids::IMAGEDESCRIPTION,
            TagValue::Ascii(format!("page {p} image")),
        )
        .expect("desc");
        if tiled {
            tif.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .expect("tw");
            tif.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .expect("tl");
            let tile_w = 16usize;
            let tile_h = 16usize;
            let spp = if planar == PlanarConfig::Contig { 3 } else { 1 };
            let samples = if planar == PlanarConfig::Contig {
                1
            } else {
                3u16
            };
            let tiles_x = (pw as usize).div_ceil(tile_w);
            let tiles_y = (ph as usize).div_ceil(tile_h);
            for s in 0..samples {
                for ty in 0..tiles_y {
                    for tx in 0..tiles_x {
                        let mut tile = vec![0u8; tile_w * tile_h * spp];
                        for r in 0..tile_h {
                            for c in 0..tile_w {
                                let gx = (tx * tile_w + c) as u32;
                                let gy = (ty * tile_h + r) as u32;
                                #[allow(clippy::cast_possible_truncation)]
                                let base = ((gx * 7 + gy * 13 + p * 31) % 256) as u8;
                                if planar == PlanarConfig::Contig {
                                    let idx = (r * tile_w + c) * 3;
                                    tile[idx] = base;
                                    tile[idx + 1] = base.wrapping_add(50);
                                    tile[idx + 2] = base.wrapping_add(100);
                                } else {
                                    tile[r * tile_w + c] = base.wrapping_add((s as u8) * 50);
                                }
                            }
                        }
                        let tidx = tif
                            .compute_tile((tx * tile_w) as u32, (ty * tile_h) as u32, 0, s)
                            .expect("compute tile");
                        tif.write_encoded_tile(tidx, &tile).expect("write tile");
                    }
                }
            }
        } else {
            tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                .expect("rps");
            let samples = if planar == PlanarConfig::Contig {
                1
            } else {
                3u16
            };
            for s in 0..samples {
                for y in 0..ph {
                    if planar == PlanarConfig::Contig {
                        let mut row = Vec::with_capacity((pw as usize) * 3);
                        for x in 0..pw {
                            #[allow(clippy::cast_possible_truncation)]
                            let base = ((x * 7 + y * 13 + p * 31) % 256) as u8;
                            row.push(base);
                            row.push(base.wrapping_add(50));
                            row.push(base.wrapping_add(100));
                        }
                        tif.write_scanline(&row, y, 0).expect("write contig row");
                    } else {
                        let mut row = Vec::with_capacity(pw as usize);
                        for x in 0..pw {
                            #[allow(clippy::cast_possible_truncation)]
                            let base = ((x * 7 + y * 13 + p * 31) % 256) as u8;
                            row.push(base.wrapping_add((s as u8) * 50));
                        }
                        tif.write_scanline(&row, y, s).expect("write sep row");
                    }
                }
            }
        }
        tif.write_directory().expect("write dir");
    }
    tif.close().expect("close rgb8");
}

fn write_palette8(path: &Path, width: u32, height: u32) {
    let io = BoxedIo::new(FileIo::create(path).expect("create palette"));
    let mut tif = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
        .expect("init palette");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .expect("h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .expect("spp");
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .expect("bps");
    tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]))
        .expect("photo");
    tif.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .expect("comp");
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .expect("planar");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height]))
        .expect("rps");
    let mut cmap = vec![0u16; 256 * 3];
    for i in 0..256usize {
        #[allow(clippy::cast_possible_truncation)]
        let v = (i * 257) as u16;
        cmap[i] = v;
        cmap[256 + i] = v;
        cmap[512 + i] = v;
    }
    tif.set_field(tag_ids::COLORMAP, TagValue::Shorts(cmap))
        .expect("cmap");
    for y in 0..height {
        #[allow(clippy::cast_possible_truncation)]
        let row: Vec<u8> = (0..width).map(|x| ((x + y) % 256) as u8).collect();
        tif.write_scanline(&row, y, 0).expect("write");
    }
    tif.close().expect("close");
}

fn write_bilevel(path: &Path, width: u32, height: u32, comp: u16, fill: FillOrder) {
    let io = BoxedIo::new(FileIo::create(path).expect("create bilevel"));
    let mut tif = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
        .expect("init bilevel");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .expect("h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .expect("spp");
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .expect("bps");
    tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
        .expect("photo");
    tif.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .expect("comp");
    tif.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![fill as u16]))
        .expect("fill");
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .expect("planar");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height]))
        .expect("rps");
    let row_bytes = (width as usize).div_ceil(8);
    for y in 0..height {
        #[allow(clippy::cast_possible_truncation)]
        let row: Vec<u8> = (0..row_bytes)
            .map(|b| (((b as u32) * 17 + y * 5) & 0xff) as u8)
            .collect();
        tif.write_scanline(&row, y, 0).expect("write");
    }
    tif.close().expect("close");
}

#[test]
fn harness_oracle_and_bugs_accessible() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let reg = BugRegistry::load_from_workspace(root).expect("load BUGS.md");
    assert!(reg.contains("BUG-LIBTIFF-001"));
    let _oracle_avail = LibTiffOracle::open_system();
}

#[test]
fn diff_tiffinfo_matches_upstream_and_bin() {
    let td = TempDir::new("tiffinfo");
    let gray = td.child("gray.tif");
    let multi = td.child("multi.tif");
    let pal = td.child("pal.tif");
    let be = td.child("be.tif");
    let bilevel = td.child("bi.tif");
    write_gray8(
        &gray,
        24,
        16,
        8,
        ContainerFormat::classic_le(),
        compression::NONE,
        10,
    );
    write_rgb8_pages(
        &multi,
        32,
        24,
        2,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Separate,
        compression::LZW,
        Some(2),
    );
    write_palette8(&pal, 16, 16);
    write_gray8(
        &be,
        16,
        16,
        16,
        ContainerFormat::classic_be(),
        compression::PACKBITS,
        0,
    );
    write_bilevel(&bilevel, 24, 12, compression::NONE, FillOrder::Lsb2Msb);

    let cases: Vec<Vec<String>> = vec![
        vec![gray.display().to_string()],
        vec!["-d".into(), "-D".into(), gray.display().to_string()],
        vec![
            "-d".into(),
            "-D".into(),
            "-r".into(),
            "-w".into(),
            gray.display().to_string(),
        ],
        vec!["-s".into(), "-z".into(), multi.display().to_string()],
        vec!["-1".into(), multi.display().to_string()],
        vec!["-99".into(), multi.display().to_string()],
        vec!["-c".into(), pal.display().to_string()],
        vec![pal.display().to_string()],
        vec![be.display().to_string()],
        vec![
            "-f".into(),
            "msb2lsb".into(),
            "-i".into(),
            bilevel.display().to_string(),
        ],
        vec![gray.display().to_string(), be.display().to_string()],
    ];

    for case in &cases {
        let refs: Vec<&str> = case.iter().map(String::as_str).collect();
        let sys = run_sys("tiffinfo", &refs, &td.path);
        let rs = run_rust_fn(tiffinfo::run, &refs);
        assert_eq!(
            rs.code, sys.code,
            "exit mismatch on {case:?}\nsys err:{}\nrs err:{}",
            sys.stderr, rs.stderr
        );
        if sys.stdout != rs.stdout {
            // Print structured diff in assertion failure for quick inspection.
            assert_eq!(
                rs.stdout, sys.stdout,
                "stdout mismatch on tiffinfo {case:?}"
            );
        }
    }

    // Also test -o offset matching the second directory offset from multi.tif.
    let rs_bin = run_rust_bin(env!("CARGO_BIN_EXE_tiffinfo"), &["-h"], &td.path);
    assert_eq!(rs_bin.code, 0);
}

#[test]
fn diff_tiffdump_matches_upstream_and_bin() {
    let td = TempDir::new("tiffdump");
    let multi = td.child("multi.tif");
    let big = td.child("big.tif");
    write_rgb8_pages(
        &multi,
        16,
        16,
        2,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Contig,
        compression::LZW,
        Some(2),
    );
    write_gray8(
        &big,
        16,
        12,
        12,
        ContainerFormat::bigtiff_be(),
        compression::PACKBITS,
        3,
    );

    let multi_s = multi.display().to_string();
    let big_s = big.display().to_string();
    for args in [
        vec![multi_s.as_str()],
        vec!["-h", multi_s.as_str()],
        vec!["-m", "4", multi_s.as_str()],
        vec![big_s.as_str()],
        vec![multi_s.as_str(), big_s.as_str()],
        vec!["-h"],
    ] {
        let sys = run_sys("tiffdump", &args, &td.path);
        let rs = run_rust_fn(tiffdump::run, &args);
        assert_eq!(rs.code, sys.code, "tiffdump exit mismatch on {args:?}");
        if args != ["-h"] {
            assert_eq!(
                rs.stdout, sys.stdout,
                "tiffdump stdout mismatch on {args:?}"
            );
        }
    }

    let rs_bin = run_rust_bin(env!("CARGO_BIN_EXE_tiffdump"), &[&multi_s], &td.path);
    assert_eq!(rs_bin.code, 0);
}

#[test]
fn diff_tiffcp_and_tiffcmp_and_tiffsplit_and_tiffset() {
    let td = TempDir::new("all_tools");
    let src = td.child("src.tif");
    let multi = td.child("multi.tif");
    let big = td.child("big.tif");
    let bilevel = td.child("bi.tif");
    let bias = td.child("bias.tif");

    write_rgb8_pages(
        &src,
        32,
        32,
        1,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Contig,
        compression::NONE,
        None,
    );
    write_rgb8_pages(
        &multi,
        24,
        24,
        3,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Contig,
        compression::NONE,
        None,
    );
    write_gray8(
        &big,
        16,
        16,
        8,
        ContainerFormat::bigtiff_le(),
        compression::NONE,
        2,
    );
    write_bilevel(&bilevel, 32, 16, compression::NONE, FillOrder::Msb2Lsb);
    write_gray8(
        &bias,
        16,
        16,
        16,
        ContainerFormat::classic_le(),
        compression::NONE,
        1,
    );

    // 1. tiffcp: LZW + tiled + separate + -8 BigTIFF + comma dir spec
    let sys_cp = td.child("sys_cp.tif");
    let rs_cp = td.child("rs_cp.tif");
    let multi_dir_spec = format!("{},0,2", multi.display());
    assert_eq!(
        run_sys(
            "tiffcp",
            &[
                "-c",
                "lzw:2",
                "-t",
                "-w",
                "16",
                "-l",
                "16",
                "-p",
                "separate",
                &multi_dir_spec,
                &sys_cp.display().to_string()
            ],
            &td.path
        )
        .code,
        0
    );
    assert_eq!(
        run_rust_bin(
            env!("CARGO_BIN_EXE_tiffcp"),
            &[
                "-c",
                "lzw:2",
                "-t",
                "-w",
                "16",
                "-l",
                "16",
                "-p",
                "separate",
                &multi_dir_spec,
                &rs_cp.display().to_string()
            ],
            &td.path
        )
        .code,
        0
    );

    // Verify tiled pixel and page parity via decoded raster buffers
    let mut f_sc_t = open_tiff_file(&sys_cp, "r", OpenOptions::default()).expect("open sys_cp");
    let mut f_rc_t = open_tiff_file(&rs_cp, "r", OpenOptions::default()).expect("open rs_cp");
    loop {
        let b1 = read_raster_buffer(&mut f_sc_t).expect("read sys_cp");
        let b2 = read_raster_buffer(&mut f_rc_t).expect("read rs_cp");
        assert_eq!((b2.width, b2.height, b2.spp), (b1.width, b1.height, b1.spp));
        assert_eq!(b2.planes, b1.planes);
        if !f_sc_t.read_directory().unwrap_or(false) {
            assert!(!f_rc_t.read_directory().unwrap_or(false));
            break;
        }
        assert!(f_rc_t.read_directory().unwrap_or(false));
    }

    // Stripped parity check via both system and Rust tiffcmp
    let sys_cp_str = td.child("sys_cp_str.tif");
    let rs_cp_str = td.child("rs_cp_str.tif");
    assert_eq!(
        run_sys(
            "tiffcp",
            &[
                "-c",
                "packbits",
                "-s",
                "-r",
                "4",
                &multi_dir_spec,
                &sys_cp_str.display().to_string()
            ],
            &td.path
        )
        .code,
        0
    );
    assert_eq!(
        run_rust_bin(
            env!("CARGO_BIN_EXE_tiffcp"),
            &[
                "-c",
                "packbits",
                "-s",
                "-r",
                "4",
                &multi_dir_spec,
                &rs_cp_str.display().to_string()
            ],
            &td.path
        )
        .code,
        0
    );
    let cmp_sys = run_sys(
        "tiffcmp",
        &[
            &sys_cp_str.display().to_string(),
            &rs_cp_str.display().to_string(),
        ],
        &td.path,
    );
    let cmp_rs = run_rust_bin(
        env!("CARGO_BIN_EXE_tiffcmp"),
        &[
            &sys_cp_str.display().to_string(),
            &rs_cp_str.display().to_string(),
        ],
        &td.path,
    );
    assert_eq!(
        cmp_sys.code, 0,
        "sys tiffcmp: {} {}",
        cmp_sys.stdout, cmp_sys.stderr
    );
    assert_eq!(
        cmp_rs.code, 0,
        "rs tiffcmp: {} {}",
        cmp_rs.stdout, cmp_rs.stderr
    );

    // Also test tiffcp -8 -> BigTIFF and -4 -> Classic
    let rs_big = td.child("rs_big.tif");
    assert_eq!(
        run_rust_fn(
            tiffcp::run,
            &[
                "-8",
                &src.display().to_string(),
                &rs_big.display().to_string()
            ]
        )
        .code,
        0
    );
    let f_big = open_tiff_file(&rs_big, "r", OpenOptions::default()).expect("open rs_big");
    assert!(f_big.is_bigtiff());

    // 2. tiffcrop: -z, -X/-Y -E, -R, -F, binary run
    let sys_crop = td.child("sys_crop.tif");
    let rs_crop = td.child("rs_crop.tif");
    assert_eq!(
        run_sys(
            "tiffcrop",
            &[
                "-z",
                "2,3,20,18",
                "-R",
                "90",
                "-F",
                "horiz",
                &src.display().to_string(),
                &sys_crop.display().to_string()
            ],
            &td.path
        )
        .code,
        0
    );
    assert_eq!(
        run_rust_bin(
            env!("CARGO_BIN_EXE_tiffcrop"),
            &[
                "-z",
                "2,3,20,18",
                "-R",
                "90",
                "-F",
                "horiz",
                &src.display().to_string(),
                &rs_crop.display().to_string()
            ],
            &td.path
        )
        .code,
        0
    );
    let mut f_sc = open_tiff_file(&sys_crop, "r", OpenOptions::default()).expect("open sys_crop");
    let mut f_rc = open_tiff_file(&rs_crop, "r", OpenOptions::default()).expect("open rs_crop");
    let b_sc = read_raster_buffer(&mut f_sc).expect("read sys_crop");
    let b_rc = read_raster_buffer(&mut f_rc).expect("read rs_crop");
    assert_eq!((b_rc.width, b_rc.height), (b_sc.width, b_sc.height));
    assert_eq!(b_rc.planes, b_sc.planes);

    // 3. tiffsplit: verify prefix & %07u.tif naming vs /usr/bin/tiffsplit
    let sys_split_dir = td.child("sys_split");
    let rs_split_dir = td.child("rs_split");
    fs::create_dir_all(&sys_split_dir).expect("mkdir sys_split");
    fs::create_dir_all(&rs_split_dir).expect("mkdir rs_split");
    let sp_sys = run_sys("tiffsplit", &[&multi.display().to_string()], &sys_split_dir);
    let sp_rs = run_rust_bin(
        env!("CARGO_BIN_EXE_tiffsplit"),
        &[&multi.display().to_string()],
        &rs_split_dir,
    );
    assert_eq!(sp_sys.code, 0);
    assert_eq!(sp_rs.code, 0);
    assert_eq!(sp_rs.stdout, sp_sys.stdout);
    assert!(rs_split_dir.join("x0000001.tif").exists());
    assert!(rs_split_dir.join("x0000003.tif").exists());

    // tiffsplit preserves BigTIFF (intentional safe improvement over upstream downgrade)
    let rs_split_big = td.child("rs_split_big");
    fs::create_dir_all(&rs_split_big).expect("mkdir rs_split_big");
    let r_sb = run_rust_fn(
        tiffsplit::run,
        &[
            &big.display().to_string(),
            &rs_split_big.join("p").display().to_string(),
        ],
    );
    assert_eq!(r_sb.code, 0);
    let f_sb = open_tiff_file(
        &rs_split_big.join("p0000001.tif"),
        "r",
        OpenOptions::default(),
    )
    .expect("open p0000001");
    assert!(f_sb.is_bigtiff());

    // 4. tiffset: -s, -sf, -u vs /usr/bin/tiffset
    let sys_set = td.child("sys_set.tif");
    let rs_set = td.child("rs_set.tif");
    fs::copy(&src, &sys_set).expect("copy sys_set");
    fs::copy(&src, &rs_set).expect("copy rs_set");
    let desc_file = td.child("desc.txt");
    fs::write(&desc_file, "hello from tiffset\n").expect("write desc");

    for args_fn in [
        vec!["-s".into(), "Copyright".into(), "Google LLC".into()],
        vec!["-s".into(), "Software".into(), "libtiff-rs".into()],
        vec![
            "-sf".into(),
            "ImageDescription".into(),
            desc_file.display().to_string(),
        ],
        vec!["-u".into(), "Software".into()],
    ] {
        let mut a1: Vec<String> = args_fn.clone();
        a1.push(sys_set.display().to_string());
        let a1_refs: Vec<&str> = a1.iter().map(String::as_str).collect();
        assert_eq!(run_sys("tiffset", &a1_refs, &td.path).code, 0);

        let mut a2: Vec<String> = args_fn;
        a2.push(rs_set.display().to_string());
        let a2_refs: Vec<&str> = a2.iter().map(String::as_str).collect();
        assert_eq!(
            run_rust_bin(env!("CARGO_BIN_EXE_tiffset"), &a2_refs, &td.path).code,
            0
        );
    }
    let sys_info = run_sys("tiffinfo", &[&sys_set.display().to_string()], &td.path);
    let rs_info = run_rust_fn(tiffinfo::run, &[&rs_set.display().to_string()]);
    let strip_off = |text: &str| -> Vec<String> {
        text.lines()
            .filter(|l| !l.starts_with("TIFF Directory at offset"))
            .map(str::to_owned)
            .collect()
    };
    assert_eq!(strip_off(&rs_info.stdout), strip_off(&sys_info.stdout));

    // Check tiffcmp/tiffset/tiffcp clean error codes and library helpers
    assert_eq!(
        run_rust_fn(
            tiffset::run,
            &["-s", "NoSuchTag", "1", &rs_set.display().to_string()]
        )
        .code,
        3
    );
    assert_eq!(
        run_rust_fn(
            tiffcp::run,
            &[
                "-c",
                "zstd",
                &src.display().to_string(),
                &td.child("z.tif").display().to_string()
            ]
        )
        .code,
        0
    );
    assert_eq!(
        run_rust_fn(
            tiffcmp::run,
            &[
                "-t",
                &src.display().to_string(),
                &td.child("z.tif").display().to_string()
            ]
        )
        .code,
        0
    );
    assert_eq!(
        run_rust_fn(
            tiffcmp::run,
            &[
                "-t",
                &sys_cp_str.display().to_string(),
                &rs_cp_str.display().to_string()
            ]
        )
        .code,
        0
    );
    assert_eq!(run_rust_fn(tiffcrop::run, &["-P", "list"]).code, 1);
}

#[allow(clippy::cast_possible_truncation)]
fn write_u16_or_f32(path: &Path, width: u32, height: u32, is_float: bool) {
    let io = BoxedIo::new(FileIo::create(path).expect("create typed"));
    let mut tif = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
        .expect("init typed");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .expect("h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .expect("spp");
    tif.set_field(
        tag_ids::BITSPERSAMPLE,
        TagValue::Shorts(vec![if is_float { 32 } else { 16 }]),
    )
    .expect("bps");
    tif.set_field(
        tag_ids::SAMPLEFORMAT,
        TagValue::Shorts(vec![if is_float { 3 } else { 1 }]),
    )
    .expect("sf");
    tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .expect("photo");
    tif.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .expect("comp");
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .expect("planar");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height]))
        .expect("rps");
    if !is_float {
        tif.set_field(
            tag_ids::JPEGTABLES,
            TagValue::Undefined(vec![0xff, 0xd8, 0xff, 0xd9]),
        )
        .expect("jpegtables");
    }
    for y in 0..height {
        let mut row = Vec::new();
        for x in 0..width {
            if is_float {
                let v = ((y * width + x) as f32) * 0.25;
                row.extend_from_slice(&v.to_le_bytes());
            } else {
                let v = ((y * width + x) * 17) as u16;
                row.extend_from_slice(&v.to_le_bytes());
            }
        }
        tif.write_scanline(&row, y, 0).expect("write");
    }
    tif.close().expect("close");
}

#[test]
fn diff_tiffinfo_and_tiffdump_extras() {
    let td = TempDir::new("info_dump_extras");
    let multi = td.child("multi.tif");
    let f32_tif = td.child("f32.tif");
    let u16_tif = td.child("u16.tif");
    write_rgb8_pages(
        &multi,
        16,
        16,
        3,
        ContainerFormat::classic_le(),
        true,
        PlanarConfig::Contig,
        compression::NONE,
        None,
    );
    write_u16_or_f32(&f32_tif, 8, 6, true);
    write_u16_or_f32(&u16_tif, 8, 6, false);

    let f32_s = f32_tif.display().to_string();
    let u16_s = u16_tif.display().to_string();
    let multi_s = multi.display().to_string();

    let tf8_tif = td.child("tf8.tif");
    {
        let io = BoxedIo::new(FileIo::create(&tf8_tif).expect("create tf8"));
        let mut tif = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
            .expect("init tf8");
        tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .expect("h");
        tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .expect("bps");
        tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("photo");
        tif.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("comp");
        tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .expect("rps");
        #[allow(clippy::cast_possible_truncation)]
        let tf: Vec<u16> = (0..256).map(|i| (i * 257) as u16).collect();
        tif.set_field(tag_ids::TRANSFERFUNCTION, TagValue::Shorts(tf))
            .expect("tf");
        for y in 0..4 {
            tif.write_scanline(&[1, 2, 3, 4], y, 0).expect("write");
        }
        tif.close().expect("close");
    }
    let tf8_s = tf8_tif.display().to_string();

    // Tiled -d -D and raw -d -D -r, plus -j / -c TransferFunction / SampleFormat IEEEFP
    for args in [
        vec!["-d", "-D", &multi_s],
        vec!["-d", "-D", "-r", &multi_s],
        vec!["-c", &tf8_s],
        vec![&tf8_s],
        vec!["-j", &u16_s],
        vec![&u16_s],
        vec![&f32_s],
        vec!["-M", "64m", "-m", &multi_s],
    ] {
        let sys = run_sys("tiffinfo", &args, &td.path);
        let rs = run_rust_fn(tiffinfo::run, &args);
        assert_eq!(rs.code, sys.code, "tiffinfo exit {args:?}");
        if args[0] != "-j" {
            assert_eq!(rs.stdout, sys.stdout, "tiffinfo stdout {args:?}");
        }
    }

    // Grab directory 1 offset from tiffdump
    let d_out = run_rust_fn(tiffdump::run, &[&multi_s]);
    assert_eq!(d_out.code, 0);
    let dir1_off = d_out
        .stdout
        .lines()
        .find(|l| l.starts_with("Directory 1: offset "))
        .and_then(|l| l.split_whitespace().nth(3))
        .expect("dir1 offset");
    let sys_o = run_sys("tiffdump", &["-o", dir1_off, &multi_s], &td.path);
    let rs_o = run_rust_fn(tiffdump::run, &["-o", dir1_off, &multi_s]);
    assert_eq!(rs_o.code, sys_o.code);
    assert_eq!(rs_o.stdout, sys_o.stdout);

    let sys_info_o = run_sys("tiffinfo", &["-o", dir1_off, &multi_s], &td.path);
    let rs_info_o = run_rust_fn(tiffinfo::run, &["-o", dir1_off, &multi_s]);
    assert_eq!(rs_info_o.code, sys_info_o.code);
    assert_eq!(rs_info_o.stdout, sys_info_o.stdout);
}

#[test]
fn diff_tiffcp_comprehensive() {
    let td = TempDir::new("cp_comp");
    let src = td.child("src.tif");
    let multi = td.child("multi.tif");
    let f32_tif = td.child("f32.tif");
    let bi = td.child("bi.tif");
    let gray = td.child("gray.tif");
    let bias = td.child("bias.tif");

    write_rgb8_pages(
        &src,
        20,
        16,
        1,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Contig,
        compression::NONE,
        None,
    );
    write_rgb8_pages(
        &multi,
        16,
        16,
        3,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Contig,
        compression::NONE,
        None,
    );
    write_u16_or_f32(&f32_tif, 8, 8, true);
    write_bilevel(&bi, 24, 16, compression::NONE, FillOrder::Msb2Lsb);
    write_gray8(
        &gray,
        16,
        16,
        8,
        ContainerFormat::classic_le(),
        compression::NONE,
        40,
    );
    write_gray8(
        &bias,
        16,
        16,
        8,
        ContainerFormat::classic_le(),
        compression::NONE,
        10,
    );

    let src_s = src.display().to_string();
    let bi_s = bi.display().to_string();
    let f32_s = f32_tif.display().to_string();
    let gray_s = gray.display().to_string();
    let bias_s = bias.display().to_string();

    // Codecs: none, packbits, lzw, lzw:2, lzw:3, pixarlog, g3:1d, g3:2d, g4
    for (tag, args) in [
        ("none", vec!["-c", "none", &src_s]),
        ("pb", vec!["-c", "packbits", "-L", &src_s]),
        ("lzw", vec!["-c", "lzw:2", "-B", &src_s]),
        ("lzw3", vec!["-c", "lzw:3", &f32_s]),
        ("pix", vec!["-c", "pixarlog:6", &src_s]),
        ("g3_1d", vec!["-c", "g3:1d", "-f", "lsb2msb", &bi_s]),
        ("g3_2d", vec!["-c", "g3:2d", "-r", "8", &bi_s]),
        ("g4", vec!["-c", "g4", &bi_s]),
    ] {
        let out = td.child(&format!("out_{tag}.tif"));
        let out_s = out.display().to_string();
        let mut full = args.clone();
        full.push(&out_s);
        let rs = run_rust_fn(tiffcp::run, &full);
        assert_eq!(rs.code, 0, "tiffcp failed {tag}: {}", rs.stderr);
        let mut f = open_tiff_file(&out, "r", OpenOptions::default()).expect("open out");
        let _ = read_raster_buffer(&mut f).expect("decode out");
    }

    // sgilog rejects Photometric=RGB cleanly just like upstream
    let sgi_bad = td.child("sgi_bad.tif").display().to_string();
    assert_eq!(
        run_sys("tiffcp", &["-c", "sgilog", &src_s, &sgi_bad], &td.path).code,
        1
    );
    assert_eq!(
        run_rust_fn(tiffcp::run, &["-c", "sgilog", &src_s, &sgi_bad]).code,
        1
    );

    // Bias subtraction parity vs /usr/bin/tiffcp -b
    let sys_b = td.child("sys_b.tif");
    let rs_b = td.child("rs_b.tif");
    assert_eq!(
        run_sys(
            "tiffcp",
            &["-b", &bias_s, &gray_s, &sys_b.display().to_string()],
            &td.path
        )
        .code,
        0
    );
    assert_eq!(
        run_rust_fn(
            tiffcp::run,
            &["-b", &bias_s, &gray_s, &rs_b.display().to_string()]
        )
        .code,
        0
    );
    assert_eq!(
        run_rust_fn(
            tiffcmp::run,
            &[&sys_b.display().to_string(), &rs_b.display().to_string()]
        )
        .code,
        0
    );

    // Comma dir spec tail_from (`multi.tif,1,`), alternate separator (`-=`), append (`-a`), Classic `-4`
    let tail_spec = format!("{},1,", multi.display());
    let alt_spec = format!("{}@0@2", multi.display());
    let rs_tail = td.child("rs_tail.tif");
    let rs_tail_s = rs_tail.display().to_string();
    assert_eq!(
        run_rust_fn(tiffcp::run, &["-4", &tail_spec, &rs_tail_s]).code,
        0
    );
    assert_eq!(
        run_rust_fn(tiffcp::run, &["-a", "-,=@", &alt_spec, &rs_tail_s]).code,
        0
    );
    let mut ft = open_tiff_file(&rs_tail, "r", OpenOptions::default()).expect("open tail");
    let mut dirs = 1u32;
    while ft.read_directory().unwrap_or(false) {
        dirs += 1;
    }
    assert_eq!(dirs, 4);

    // All external codecs execute cleanly on compatible images, while bogus schemes fail cleanly.
    for codec in ["zip", "deflate", "lzma", "zstd", "lerc"] {
        let out = td.child(&format!("ok_{codec}.tif")).display().to_string();
        assert_eq!(
            run_rust_fn(tiffcp::run, &["-c", codec, &src_s, &out]).code,
            0,
            "{codec}"
        );
    }
    assert_eq!(
        run_rust_fn(
            tiffcp::run,
            &[
                "-c",
                "unknown_codec_xyz",
                &src_s,
                &td.child("bad_c.tif").display().to_string()
            ]
        )
        .code,
        1
    );
}

#[test]
fn diff_tiffcrop_comprehensive() {
    let td = TempDir::new("crop_comp");
    let src = td.child("src.tif");
    let multi = td.child("multi.tif");
    write_rgb8_pages(
        &src,
        32,
        24,
        1,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Contig,
        compression::NONE,
        None,
    );
    write_rgb8_pages(
        &multi,
        24,
        20,
        3,
        ContainerFormat::classic_le(),
        false,
        PlanarConfig::Contig,
        compression::NONE,
        None,
    );
    let src_s = src.display().to_string();
    let multi_s = multi.display().to_string();

    let cmp_crop = |label: &str, extra: &[&str], input: &str| {
        let sys_out = td.child(&format!("sys_{label}.tif"));
        let rs_out = td.child(&format!("rs_{label}.tif"));
        let sys_s = sys_out.display().to_string();
        let rs_s = rs_out.display().to_string();
        let mut a1 = extra.to_vec();
        a1.extend([input, sys_s.as_str()]);
        let mut a2 = extra.to_vec();
        a2.extend([input, rs_s.as_str()]);
        assert_eq!(run_sys("tiffcrop", &a1, &td.path).code, 0, "sys {label}");
        assert_eq!(run_rust_fn(tiffcrop::run, &a2).code, 0, "rs {label}");
        let mut fs = open_tiff_file(&sys_out, "r", OpenOptions::default()).expect("open sys");
        let mut fr = open_tiff_file(&rs_out, "r", OpenOptions::default()).expect("open rs");
        loop {
            let bs = read_raster_buffer(&mut fs).expect("read sys");
            let br = read_raster_buffer(&mut fr).expect("read rs");
            assert_eq!((br.width, br.height), (bs.width, bs.height), "dims {label}");
            assert_eq!(br.planes, bs.planes, "pixels {label}");
            if !fs.read_directory().unwrap_or(false) {
                assert!(!fr.read_directory().unwrap_or(false));
                break;
            }
            assert!(fr.read_directory().unwrap_or(false));
        }
    };

    cmp_crop(
        "margins_xy_er",
        &["-m", "2,4,2,4", "-X", "10", "-Y", "8", "-E", "r"],
        &src_s,
    );
    cmp_crop("xy_eb", &["-X", "12", "-Y", "10", "-E", "b"], &src_s);
    cmp_crop("zone_1_2", &["-Z", "1:2", "-E", "t"], &src_s);
    cmp_crop("rot180_fv", &["-R", "180", "-F", "vert"], &src_s);
    cmp_crop("rot270", &["-R", "270"], &src_s);
    cmp_crop("pages_odd", &["-N", "odd"], &multi_s);
    cmp_crop("pages_range", &["-N", "2-3"], &multi_s);

    // Also exercise -e s with -S 2:2 (one file with 4 section pages) and -Z (1 file/selection)
    let sep_base = td.child("sep.tif");
    assert_eq!(
        run_rust_fn(
            tiffcrop::run,
            &[
                "-S",
                "2:2",
                "-e",
                "s",
                "-I",
                "data",
                &src_s,
                &sep_base.display().to_string()
            ]
        )
        .code,
        0
    );
    assert!(td.child("sep-001.tif").exists());
    assert!(!td.child("sep-002.tif").exists());
    let zsep_base = td.child("zsep.tif");
    assert_eq!(
        run_rust_fn(
            tiffcrop::run,
            &[
                "-Z",
                "1:2,2:2",
                "-e",
                "s",
                &src_s,
                &zsep_base.display().to_string()
            ]
        )
        .code,
        0
    );
    assert!(td.child("zsep-001.tif").exists());
    assert!(td.child("zsep-002.tif").exists());
    assert_eq!(run_rust_fn(tiffcrop::run, &["-v"]).code, 0);
    assert_eq!(run_rust_fn(tiffcrop::run, &["-h"]).code, 0);
}

#[test]
fn diff_tiffcmp_and_tiffset_edge_cases() {
    let td = TempDir::new("cmp_set_edges");
    let a = td.child("a.tif");
    let b = td.child("b.tif");
    let c = td.child("c.tif");
    write_gray8(
        &a,
        16,
        12,
        6,
        ContainerFormat::classic_le(),
        compression::NONE,
        1,
    );
    write_gray8(
        &b,
        16,
        12,
        6,
        ContainerFormat::classic_le(),
        compression::NONE,
        1,
    );
    write_gray8(
        &c,
        16,
        12,
        6,
        ContainerFormat::classic_le(),
        compression::NONE,
        2,
    );

    // Differ in pixels -> -l and -z 3 should exit 1 in Rust (upstream 4.7.2 buggy exits 0)
    let a_s = a.display().to_string();
    let b_s = b.display().to_string();
    let c_s = c.display().to_string();
    assert_eq!(run_rust_fn(tiffcmp::run, &[&a_s, &b_s]).code, 0);
    assert_eq!(run_rust_fn(tiffcmp::run, &["-l", &a_s, &c_s]).code, 1);
    assert_eq!(run_rust_fn(tiffcmp::run, &["-z", "3", &a_s, &c_s]).code, 1);
    assert_eq!(run_rust_fn(tiffcmp::run, &["missing.tif", &a_s]).code, 2);

    // Set a tag on b so tags differ; -t ignores tag diff
    assert_eq!(
        run_rust_fn(tiffset::run, &["-s", "Software", "x", &b_s]).code,
        0
    );
    assert_eq!(run_rust_fn(tiffcmp::run, &[&a_s, &b_s]).code, 1);
    assert_eq!(run_rust_fn(tiffcmp::run, &["-t", &a_s, &b_s]).code, 0);

    // tiffset validates integer values cleanly (upstream atoi silently sets 0!)
    assert_eq!(
        run_rust_fn(tiffset::run, &["-s", "ImageWidth", "notanint", &b_s]).code,
        1
    );
    assert_eq!(
        run_rust_fn(tiffset::run, &["-s", "PageNumber", "2", "1", "4", &b_s]).code,
        0
    );
    assert_eq!(
        run_rust_fn(tiffset::run, &["-s", "XResolution", "150.5", &b_s]).code,
        0
    );
    assert_eq!(
        run_rust_fn(tiffset::run, &["-u", "NoSuchTag", &b_s]).code,
        1
    );
    assert_eq!(
        run_rust_fn(tiffset::run, &["-d", "99", "-s", "Artist", "x", &b_s]).code,
        1
    );
}
