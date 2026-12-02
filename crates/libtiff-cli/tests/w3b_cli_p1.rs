// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Wave 3B remediation tests covering S1-T24 conformance, safety, bounds, sub-byte
//! `tiffcrop`, `tiffset -sd`, `tiffinfo -d` & tile-bomb guards, `tiffdump` MDI/OOM bounds,
//! `tiffcp -o`/`u32::MAX,`, `tiffcmp` strip comparison & caps, and bundled POSIX flags.

#![forbid(unsafe_code)]
#![allow(clippy::cast_possible_truncation)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use libtiff_cli::common::{
    BoxedIo, ContainerFormat, FieldDomain, FieldInfo, FileIo, OpenOptions, PlanarConfig,
    RasterBuffer, Rational, ResolvedLayout, TagValue, TiffDataType, TiffFile,
    alloc_budgeted_bytes_capped, compression, convert_planar, create_tiff_file, expand_short_flags,
    open_tiff_file, read_raster_buffer, tag_ids, write_raster_buffer,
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
            "libtiff_cli_w3b_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn child(&self, name: impl AsRef<Path>) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn call_tool<F>(f: F, args: &[&str]) -> (i32, String, String)
where
    F: FnOnce(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32,
{
    let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = f(&owned, &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn run_sys(tool: &str, args: &[&str], cwd: &Path) -> (i32, String, String) {
    let bin = Path::new("/usr/bin").join(tool);
    let out = Command::new(&bin)
        .args(args)
        .current_dir(cwd)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", bin.display()));
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn write_raw_classic_ifd(path: &Path, ents: &[(u16, u16, u32, u32)], next_ifd: u32, extra: &[u8]) {
    let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
    raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
    for &(t, ty, c, v) in ents {
        raw.extend_from_slice(&t.to_le_bytes());
        raw.extend_from_slice(&ty.to_le_bytes());
        raw.extend_from_slice(&c.to_le_bytes());
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw.extend_from_slice(&next_ifd.to_le_bytes());
    raw.extend_from_slice(extra);
    fs::write(path, raw).expect("write crafted classic TIFF");
}

fn write_subbyte_gray(path: &Path, w: u32, h: u32, bps: u16, photo: u16, with_res: bool) {
    let io = BoxedIo::new(FileIo::create(path).expect("create subbyte"));
    let mut t =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("tif");
    t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .expect("w");
    t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .expect("h");
    t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .expect("spp");
    t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
        .expect("bps");
    t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo]))
        .expect("ph");
    t.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .expect("comp");
    t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .expect("pc");
    t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
        .expect("rps");
    if with_res {
        t.set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .expect("xr");
        t.set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .expect("yr");
        t.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
            .expect("ru");
    }
    let rb = (w as usize * usize::from(bps)).div_ceil(8);
    let mut row = vec![0u8; rb];
    for y in 0..h {
        for (i, b) in row.iter_mut().enumerate() {
            *b = ((y as usize * 31 + i * 73 + 0x5A) & 0xFF) as u8;
        }
        let rem = (w as usize * usize::from(bps)) % 8;
        if rem > 0 {
            let mask = !((1u8 << (8 - rem)) - 1);
            if let Some(last) = row.last_mut() {
                *last &= mask;
            }
        }
        t.write_scanline(&row, y, 0).expect("write row");
    }
    t.close().expect("close");
}

fn write_rgb_pages(path: &Path, dims: &[(u32, u32)], planar: u16, rps: Option<u32>, bps: u16) {
    let io = BoxedIo::new(FileIo::create(path).expect("create rgb"));
    let mut t =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("tif");
    for (p_idx, &(w, h)) in dims.iter().enumerate() {
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("comp");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![planar]))
            .expect("pc");
        t.set_field(
            tag_ids::ROWSPERSTRIP,
            TagValue::Longs(vec![rps.unwrap_or(h)]),
        )
        .expect("rps");
        t.set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .expect("xr");
        t.set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .expect("yr");
        t.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
            .expect("ru");
        let sb = usize::from(bps / 8);
        if planar == 2 {
            let mut row = vec![0u8; w as usize * sb];
            for s in 0..3u16 {
                for y in 0..h {
                    for x in 0..w {
                        let v = ((x + y * 5 + u32::from(s) * 41 + p_idx as u32 * 13) & 0xFF) as u8;
                        let off = x as usize * sb;
                        for b in 0..sb {
                            row[off + b] = v.wrapping_add(b as u8);
                        }
                    }
                    t.write_scanline(&row, y, s).expect("write sep");
                }
            }
        } else {
            let mut row = vec![0u8; w as usize * 3 * sb];
            for y in 0..h {
                for x in 0..w {
                    for s in 0..3usize {
                        let v = ((x + y * 5 + s as u32 * 41 + p_idx as u32 * 13) & 0xFF) as u8;
                        let off = (x as usize * 3 + s) * sb;
                        for b in 0..sb {
                            row[off + b] = v.wrapping_add(b as u8);
                        }
                    }
                }
                t.write_scanline(&row, y, 0).expect("write contig");
            }
        }
        t.write_directory().expect("write dir");
    }
    t.close().expect("close");
}

fn write_tiled_gray(path: &Path, w: u32, h: u32, tw: u32, th: u32, pages: u32) {
    let io = BoxedIo::new(FileIo::create(path).expect("create tiled"));
    let mut t =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("tif");
    for p in 0..pages {
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("comp");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![tw]))
            .expect("tw");
        t.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![th]))
            .expect("th");
        let ntiles = t.number_of_tiles().expect("nt");
        let tsz = t.tile_size().expect("tsz");
        for tile in 0..ntiles {
            let mut buf = vec![0u8; tsz];
            for (i, b) in buf.iter_mut().enumerate() {
                *b = ((tile as usize * 17 + p as usize * 29 + i) & 0xFF) as u8;
            }
            t.write_encoded_tile(tile, &buf).expect("write tile");
        }
        t.write_directory().expect("write dir");
    }
    t.close().expect("close");
}

#[test]
fn w3b_oom_bombs_and_overflow_bounds_p1() {
    let td = TempDir::new("oom_bounds");

    // 1. Crafted 150B 100000x100000 stripped TIFF (huge spp/bps & byte counts)
    let bomb_strip = td.child("bomb_strip.tif");
    write_raw_classic_ifd(
        &bomb_strip,
        &[
            (256, 4, 1, 100_000),
            (257, 4, 1, 100_000),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8),
            (277, 3, 1, 100),
            (278, 4, 1, 100_000),
            (279, 4, 1, 2_000_000_000),
            (284, 3, 1, 1),
        ],
        0,
        &[],
    );
    let bs = bomb_strip.display().to_string();
    let out1 = td.child("out1.tif").display().to_string();
    assert_eq!(call_tool(tiffcp::run, &["-m", "1", "-t", &bs, &out1]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-k", "1", &bs, &out1]).0, 1);
    assert_eq!(
        call_tool(
            tiffsplit::run,
            &["-M", "1", &bs, &td.child("sp_bomb").display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-r", "-M", "1", &bs]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-M", "1", &bs]).0, 1);
    assert_eq!(call_tool(tiffcmp::run, &[&bs, &bs]).0, 1);

    // 2. Overflow bomb: u32::MAX x u32::MAX x spp=8 (row/plane usize::checked_mul overflow)
    let ovf_tif = td.child("ovf_dim.tif");
    write_raw_classic_ifd(
        &ovf_tif,
        &[
            (256, 4, 1, u32::MAX),
            (257, 4, 1, u32::MAX),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8),
            (277, 3, 1, 100),
            (278, 4, 1, u32::MAX),
            (279, 4, 1, 100),
            (284, 3, 1, 1),
        ],
        0,
        &[],
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-k", "0", &ovf_tif.display().to_string(), &out1]
        )
        .0,
        1
    );

    // 3. Tiled 100000x100000 16x16 bomb for tiffinfo -D -i (SAFE-S1T24-W3-008) & tiffcrop -k 1
    let bomb_tile = td.child("bomb_tile.tif");
    write_raw_classic_ifd(
        &bomb_tile,
        &[
            (256, 4, 1, 100_000),
            (257, 4, 1, 100_000),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
            (324, 4, 1, 8),
            (325, 4, 1, 256),
        ],
        0,
        &[],
    );
    let bts = bomb_tile.display().to_string();
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-M", "1", &bts]).0, 1);
    // Upstream libtiff (TIFFFetchStripThing) also rejects >1M mismatched TileOffsets at open.
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-i", &bts]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-k", "1", &bts, &out1]).0, 1);

    let bomb_tile_1m = td.child("bomb_tile_1m.tif");
    write_raw_classic_ifd(
        &bomb_tile_1m,
        &[
            (256, 4, 1, 16_000),
            (257, 4, 1, 16_000),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
            (324, 4, 1, 8),
            (325, 4, 1, 256),
        ],
        0,
        &[],
    );
    let bts_1m = bomb_tile_1m.display().to_string();
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-M", "1", &bts_1m]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-i", &bts_1m]).0, 0);

    // 4. Multi-strip EOF bomb under tiffinfo -D -i and -D -r -i (breaks at consecutive_errs)
    let multi_bad_strip = td.child("multi_bad_strip.tif");
    let mut offs_and_bcs = Vec::new();
    for _ in 0..20u32 {
        offs_and_bcs.extend_from_slice(&999_999u32.to_le_bytes());
    }
    for _ in 0..20u32 {
        offs_and_bcs.extend_from_slice(&16u32.to_le_bytes());
    }
    let off_table_pos = 8 + 2 + 10 * 12 + 4u32;
    let bc_table_pos = off_table_pos + 80;
    write_raw_classic_ifd(
        &multi_bad_strip,
        &[
            (256, 4, 1, 16),
            (257, 4, 1, 20),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 20, off_table_pos),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 20, bc_table_pos),
            (284, 3, 1, 1),
        ],
        0,
        &offs_and_bcs,
    );
    let mbs = multi_bad_strip.display().to_string();
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-i", &mbs]).0, 0);
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-r", "-i", &mbs]).0, 0);

    // 5. Direct convert_planar / read_raster_buffer checks on valid & invalid RasterBuffer
    let tiny = td.child("tiny_1x1.tif");
    write_subbyte_gray(&tiny, 1, 1, 8, 1, false);
    let mut tf = open_tiff_file(&tiny, "r", OpenOptions::default()).expect("open");
    let buf = read_raster_buffer(&mut tf).expect("read");
    assert_eq!(
        convert_planar(&buf, PlanarConfig::Contig)
            .expect("noop")
            .width,
        1
    );
    let rgb = td.child("rgb_sep.tif");
    write_rgb_pages(&rgb, &[(4, 4)], 2, Some(4), 8);
    let mut tf_sep = open_tiff_file(&rgb, "r", OpenOptions::default()).expect("open sep");
    let sep_buf = read_raster_buffer(&mut tf_sep).expect("read sep");
    let c_buf = convert_planar(&sep_buf, PlanarConfig::Contig).expect("to contig");
    assert_eq!(c_buf.planar, PlanarConfig::Contig);
    let _ = convert_planar(&c_buf, PlanarConfig::Separate).expect("back to sep");
    let mut ovf_buf = sep_buf;
    ovf_buf.width = u32::MAX;
    ovf_buf.height = u32::MAX;
    assert!(convert_planar(&ovf_buf, PlanarConfig::Contig).is_err());

    // 6. Mixed Contig/Separate huge width rejected cleanly in tiffcmp
    let huge_c = td.child("huge_c.tif");
    let huge_s = td.child("huge_s.tif");
    write_raw_classic_ifd(
        &huge_c,
        &[
            (256, 4, 1, 50_000_000),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, 8),
            (277, 3, 1, 10),
            (278, 4, 1, 1),
            (279, 4, 1, 500_000_000),
            (284, 3, 1, 1),
        ],
        0,
        &[],
    );
    write_raw_classic_ifd(
        &huge_s,
        &[
            (256, 4, 1, 50_000_000),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, 8),
            (277, 3, 1, 10),
            (278, 4, 1, 1),
            (279, 4, 1, 50_000_000),
            (284, 3, 1, 2),
        ],
        0,
        &[],
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &huge_c.display().to_string(),
                &huge_s.display().to_string()
            ]
        )
        .0,
        1
    );
}

#[test]
fn w3b_tiffset_sd_and_parse_tag_values() {
    let td = TempDir::new("tiffset_sd");

    // SAFE-S1T24-W3-010: empty raw_vals never panics
    let fi_ascii = FieldInfo::anonymous(50000, TiffDataType::Ascii, FieldDomain::Main);
    assert!(tiffset::parse_tag_values(&fi_ascii, &[]).is_err());
    let fi_short = FieldInfo::anonymous(50001, TiffDataType::Short, FieldDomain::Main);
    assert!(tiffset::parse_tag_values(&fi_short, &[]).is_err());

    // S1-T24-CONF-W3B-001: main-chain -sd <offset> matches /usr/bin/tiffset -sd
    let m3_sys = td.child("m3_sys.tif");
    let m3_rs = td.child("m3_rs.tif");
    write_rgb_pages(&m3_sys, &[(8, 8), (12, 10), (16, 12)], 1, None, 8);
    fs::copy(&m3_sys, &m3_rs).expect("copy m3");
    let dump = call_tool(tiffdump::run, &[&m3_rs.display().to_string()]);
    let dir1_off = dump
        .1
        .lines()
        .find(|l| l.starts_with("Directory 1: offset "))
        .and_then(|l| l.split_whitespace().nth(3))
        .expect("dir1 off");

    assert_eq!(
        run_sys(
            "tiffset",
            &[
                "-sd",
                dir1_off,
                "-s",
                "Artist",
                "ViaSD",
                m3_sys.to_str().unwrap()
            ],
            &td.path
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-sd",
                dir1_off,
                "-s",
                "Artist",
                "ViaSD",
                &m3_rs.display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_sys(
            "tiffcmp",
            &["-t", m3_sys.to_str().unwrap(), m3_rs.to_str().unwrap()],
            &td.path
        )
        .0,
        0
    );
    let info_rs = call_tool(tiffinfo::run, &["-1", &m3_rs.display().to_string()]);
    assert!(info_rs.1.contains("Artist: ViaSD"));

    // SubIFD -sd relinks parent SUBIFD pointer (Classic & BigTIFF)
    for is_big in [false, true] {
        let sub_tif = td.child(if is_big { "sub_big.tif" } else { "sub_cls.tif" });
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
        let sub_ifd_size = if is_big {
            8 + sub_ents.len() * 20 + 8
        } else {
            2 + sub_ents.len() * 12 + 4
        };
        let ifd0_off = sub_off + sub_ifd_size as u64;
        let sub_dt = if is_big { 18u16 } else { 13u16 };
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
            (330, sub_dt, 1, sub_off),
        ];
        let mut raw = Vec::new();
        if is_big {
            raw.extend_from_slice(b"II+\x00\x08\x00\x00\x00");
            raw.extend_from_slice(&ifd0_off.to_le_bytes());
        } else {
            raw.extend_from_slice(b"II*\x00");
            raw.extend_from_slice(&(ifd0_off as u32).to_le_bytes());
        }
        raw.resize(32, 7); // offsets 16..32 = 16 pixel bytes
        let push_ifd = |buf: &mut Vec<u8>, ents: &[(u16, u16, u64, u64)]| {
            if is_big {
                buf.extend_from_slice(&(ents.len() as u64).to_le_bytes());
                for &(t, dt, cnt, val) in ents {
                    buf.extend_from_slice(&t.to_le_bytes());
                    buf.extend_from_slice(&dt.to_le_bytes());
                    buf.extend_from_slice(&cnt.to_le_bytes());
                    buf.extend_from_slice(&val.to_le_bytes());
                }
                buf.extend_from_slice(&0u64.to_le_bytes());
            } else {
                buf.extend_from_slice(&(ents.len() as u16).to_le_bytes());
                for &(t, dt, cnt, val) in ents {
                    buf.extend_from_slice(&t.to_le_bytes());
                    buf.extend_from_slice(&dt.to_le_bytes());
                    buf.extend_from_slice(&(cnt as u32).to_le_bytes());
                    buf.extend_from_slice(&(val as u32).to_le_bytes());
                }
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
        };
        push_ifd(&mut raw, &sub_ents);
        push_ifd(&mut raw, &main_ents);
        fs::write(&sub_tif, raw).expect("write sub_tif");

        let off_s = sub_off.to_string();
        let sd_res = call_tool(
            tiffset::run,
            &[
                "-sd",
                &off_s,
                "-s",
                "Artist",
                "SubOK",
                "-s",
                "Software",
                "SubSW",
                &sub_tif.display().to_string(),
            ],
        );
        assert_eq!(sd_res.0, 0, "is_big={is_big} stderr={}", sd_res.2);
        let mut check = open_tiff_file(&sub_tif, "r", OpenOptions::default()).expect("reopen");
        assert!(check.read_sub_ifd(0).expect("read subifd"));
        assert_eq!(
            check
                .get_field(tag_ids::ARTIST)
                .and_then(|v| match v.as_ref() {
                    TagValue::Ascii(s) => Some(s.clone()),
                    _ => None,
                })
                .as_deref(),
            Some("SubOK")
        );
        assert_eq!(
            check
                .get_field(tag_ids::SOFTWARE)
                .and_then(|v| match v.as_ref() {
                    TagValue::Ascii(s) => Some(s.clone()),
                    _ => None,
                })
                .as_deref(),
            Some("SubSW")
        );
    }

    // Unlinked offset (at byte 200 inside trailing data) must error non-zero, not silently drop
    let unlinked = td.child("unlinked.tif");
    write_raw_classic_ifd(
        &unlinked,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 200),
            (279, 4, 1, 4),
        ],
        0,
        &[0u8; 256],
    );
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-sd",
                "160",
                "-s",
                "Artist",
                "NoLink",
                &unlinked.display().to_string()
            ]
        )
        .0,
        1
    );
    // Bundled short flags in tiffset (-d0 -m0 -uArtist)
    assert_eq!(
        call_tool(
            tiffset::run,
            &["-m0", "-d0", "-uArtist", &m3_rs.display().to_string()]
        )
        .0,
        0
    );
}

#[test]
fn w3b_tiffinfo_tiffdump_tiffcp_tiffcmp_tiffsplit_fixes() {
    let td = TempDir::new("tools_misc");

    // 1. tiffinfo -d (without -D) outputs decoded strip & tile data + bundled flags
    let gray = td.child("gray.tif");
    write_subbyte_gray(&gray, 8, 4, 8, 1, false);
    let gs = gray.display().to_string();
    let rs_d = call_tool(tiffinfo::run, &["-d", &gs]);
    assert_eq!(rs_d.0, 0);
    assert!(rs_d.1.contains("Strip 0:"));
    let sys_d = run_sys("tiffinfo", &["-d", gray.to_str().unwrap()], &td.path);
    assert_eq!(sys_d.0, 0);
    assert!(sys_d.1.contains("Strip 0:"));

    let tiled = td.child("tiled.tif");
    write_tiled_gray(&tiled, 32, 32, 16, 16, 2);
    let ts = tiled.display().to_string();
    let rs_td = call_tool(tiffinfo::run, &["-sD", &ts]);
    assert_eq!(rs_td.0, 0);
    assert!(rs_td.1.contains("Strips/Tiles") || rs_td.1.contains("Tile"));
    let rs_d_only = call_tool(tiffinfo::run, &["-d", &ts]);
    assert_eq!(rs_d_only.0, 0);
    assert!(rs_d_only.1.contains("Tile (0,0):"));
    assert_eq!(call_tool(tiffinfo::run, &["-dD", &gs]).0, 0);

    // 2. tiffdump MDI LE (0x5045) and BE (0x4550) magic + OOM guard (SAFE-S1T24-W3-006)
    let mdi_le = td.child("mdi_le.mdi");
    let mut mle = Vec::from(b"EP*\x00\x08\x00\x00\x00".as_slice());
    mle.extend_from_slice(&0u16.to_le_bytes());
    mle.extend_from_slice(&0u32.to_le_bytes());
    fs::write(&mdi_le, mle).expect("write mdi le");
    let d_mle = call_tool(tiffdump::run, &["-hm5", &mdi_le.display().to_string()]);
    assert_eq!(d_mle.0, 0);
    assert!(d_mle.1.contains("Magic: 0x5045 <little-endian>"));
    let sys_mle = run_sys("tiffdump", &[mdi_le.to_str().unwrap()], &td.path);
    assert!(sys_mle.1.contains("Magic: 0x5045 <little-endian>"));

    let mdi_be = td.child("mdi_be.mdi");
    let mut mbe = Vec::from(b"PE\x00*\x00\x00\x00\x08".as_slice());
    mbe.extend_from_slice(&0u16.to_be_bytes());
    mbe.extend_from_slice(&0u32.to_be_bytes());
    fs::write(&mdi_be, mbe).expect("write mdi be");
    let d_mbe = call_tool(tiffdump::run, &[&mdi_be.display().to_string()]);
    assert_eq!(d_mbe.0, 0);
    assert!(d_mbe.1.contains("Magic: 0x4550 <big-endian>"));

    // BigTIFF -m 1000000000 OOM bomb (out-of-bounds BEFORE allocation)
    let big_bomb = td.child("big_bomb.tif");
    let mut bb = Vec::from(b"II+\x00\x08\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00".as_slice());
    bb.extend_from_slice(&1u64.to_le_bytes());
    bb.extend_from_slice(&270u16.to_le_bytes()); // ImageDescription
    bb.extend_from_slice(&12u16.to_le_bytes()); // DOUBLE (elem_width=8)
    bb.extend_from_slice(&1_000_000_000u64.to_le_bytes());
    bb.extend_from_slice(&64u64.to_le_bytes());
    bb.extend_from_slice(&0u64.to_le_bytes());
    bb.resize(600, 0);
    fs::write(&big_bomb, bb).expect("write big bomb");
    assert_eq!(
        call_tool(
            tiffdump::run,
            &["-m", "1000000000", &big_bomb.display().to_string()]
        )
        .0,
        1
    );

    // Sparse file within file_len hitting alloc_budgeted_bytes_capped (>256 MiB)
    let sparse_dump = td.child("sparse_dump.tif");
    {
        let mut sd =
            Vec::from(b"II+\x00\x08\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00".as_slice());
        sd.extend_from_slice(&1u64.to_le_bytes());
        sd.extend_from_slice(&270u16.to_le_bytes());
        sd.extend_from_slice(&12u16.to_le_bytes());
        sd.extend_from_slice(&40_000_000u64.to_le_bytes()); // 320 MB < sparse len
        sd.extend_from_slice(&64u64.to_le_bytes());
        sd.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&sparse_dump, sd).expect("write sparse header");
        let f = File::options()
            .write(true)
            .open(&sparse_dump)
            .expect("open sparse");
        f.set_len(330 * 1024 * 1024).expect("set_len");
    }
    assert_eq!(
        call_tool(
            tiffdump::run,
            &["-m", "40000000", &sparse_dump.display().to_string()]
        )
        .0,
        1
    );

    // 3. tiffcp -o <offset> copies remaining chain + trailing comma overflow (SAFE-S1T24-W3-007)
    let m3 = td.child("m3.tif");
    write_rgb_pages(&m3, &[(8, 8), (12, 10), (16, 12)], 1, None, 8);
    let dm3 = call_tool(tiffdump::run, &[&m3.display().to_string()]);
    let dir1_off = dm3
        .1
        .lines()
        .find(|l| l.starts_with("Directory 1: offset "))
        .and_then(|l| l.split_whitespace().nth(3))
        .expect("off");
    let cp_o_rs = td.child("cp_o_rs.tif");
    let cp_o_sys = td.child("cp_o_sys.tif");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-o",
                dir1_off,
                &m3.display().to_string(),
                &cp_o_rs.display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_sys(
            "tiffcp",
            &[
                "-o",
                dir1_off,
                m3.to_str().unwrap(),
                cp_o_sys.to_str().unwrap()
            ],
            &td.path
        )
        .0,
        0
    );
    assert_eq!(
        run_sys(
            "tiffcmp",
            &["-t", cp_o_sys.to_str().unwrap(), cp_o_rs.to_str().unwrap()],
            &td.path
        )
        .0,
        0
    );
    // u32::MAX trailing comma rejected cleanly without wraparound or panic
    let cp_ovf = td.child("cp_ovf.tif");
    let ovf_spec = format!("{},4294967295,", m3.display());
    assert_eq!(
        call_tool(tiffcp::run, &[&ovf_spec, &cp_ovf.display().to_string()]).0,
        1
    );
    // Normal trailing comma + bundled short flags (-8B)
    let cp_tail = td.child("cp_tail.tif");
    let tail_spec = format!("{},1,", m3.display());
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-8B", &tail_spec, &cp_tail.display().to_string()]
        )
        .0,
        0
    );

    // 4. tiffcmp whole-strip diffs & EOF + bundled flags + Separate fast path
    let sep1 = td.child("sep1.tif");
    let sep2 = td.child("sep2.tif");
    write_rgb_pages(&sep1, &[(16, 12)], 2, Some(4), 8);
    fs::copy(&sep1, &sep2).expect("copy sep");
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-lt",
                &sep1.display().to_string(),
                &sep2.display().to_string()
            ]
        )
        .0,
        0
    );
    // Modify one byte inside sep2 and compare with -z5
    {
        let mut raw = fs::read(&sep2).expect("read sep2");
        let last = raw.len() / 2;
        raw[last] ^= 0x55;
        fs::write(&sep2, raw).expect("write sep2");
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-z5",
                &sep1.display().to_string(),
                &sep2.display().to_string()
            ]
        )
        .0,
        1
    );

    // 5. tiffsplit -M1 + tiled page splitting (exercises tiled-to-tiled copy_raster_pixels)
    let sp_tile_pfx = td.child("spt_").display().to_string();
    assert_eq!(call_tool(tiffsplit::run, &["-M1", &ts, &sp_tile_pfx]).0, 0);
    assert!(td.child("spt_0000001.tif").exists());
    assert!(td.child("spt_0000002.tif").exists());
}

#[test]
fn w3b_tiffcrop_sections_subbyte_and_safety() {
    let td = TempDir::new("tiffcrop_w3b");

    // 1. S1-T24-CONF-W3B-002: -S 2:2 across -e c|d|i|m|s vs /usr/bin/tiffcrop on 1-page & 2-page RGB
    let rgb1 = td.child("rgb1.tif");
    let rgb2 = td.child("rgb2.tif");
    write_rgb_pages(&rgb1, &[(24, 20)], 1, Some(10), 8);
    write_rgb_pages(&rgb2, &[(24, 20), (16, 12)], 1, Some(10), 8);

    for (tag, src) in [("p1", &rgb1), ("p2", &rgb2)] {
        for mode in ["c", "d", "i", "m", "s"] {
            let sys_out = td.child(format!("sys_{tag}_{mode}.tif"));
            let rs_out = td.child(format!("rs_{tag}_{mode}.tif"));
            let rc_sys = run_sys(
                "tiffcrop",
                &[
                    "-S",
                    "2:2",
                    "-e",
                    mode,
                    src.to_str().unwrap(),
                    sys_out.to_str().unwrap(),
                ],
                &td.path,
            );
            assert_eq!(rc_sys.0, 0, "C {tag}/{mode}: {}", rc_sys.2);
            let rc_rs = call_tool(
                tiffcrop::run,
                &[
                    "-S",
                    "2:2",
                    "-e",
                    mode,
                    &src.display().to_string(),
                    &rs_out.display().to_string(),
                ],
            );
            assert_eq!(rc_rs.0, 0, "RS {tag}/{mode}: {}", rc_rs.2);

            if mode == "c" {
                assert_eq!(
                    run_sys(
                        "tiffcmp",
                        &["-t", sys_out.to_str().unwrap(), rs_out.to_str().unwrap()],
                        &td.path
                    )
                    .0,
                    0,
                    "cmp {tag}/{mode}"
                );
            } else {
                let pages = if tag == "p1" { 1 } else { 2 };
                for seq in 1..=pages {
                    let sp = td.child(format!("sys_{tag}_{mode}-{seq:03}.tif"));
                    let rp = td.child(format!("rs_{tag}_{mode}-{seq:03}.tif"));
                    assert!(sp.exists(), "missing C {}", sp.display());
                    assert!(rp.exists(), "missing RS {}", rp.display());
                    assert_eq!(
                        run_sys(
                            "tiffcmp",
                            &["-t", sp.to_str().unwrap(), rp.to_str().unwrap()],
                            &td.path
                        )
                        .0,
                        0,
                        "cmp {tag}/{mode}-{seq:03}"
                    );
                }
                let extra = td.child(format!("rs_{tag}_{mode}-{:03}.tif", pages + 1));
                assert!(!extra.exists(), "unexpected extra {}", extra.display());
            }
        }
    }

    // 2. SAFE-S1T24-W3-003 & -004: -E bottom/right -Z 1:2 on 1x1, -S overflow, -m overflow, bps=3
    let tiny1 = td.child("tiny1.tif");
    write_subbyte_gray(&tiny1, 1, 1, 8, 1, true);
    let t1s = tiny1.display().to_string();
    for edge in ["top", "bottom", "left", "right"] {
        let eo = td.child(format!("z1x1_{edge}.tif")).display().to_string();
        assert_eq!(
            call_tool(tiffcrop::run, &["-E", edge, "-Z", "1:2", &t1s, &eo]).0,
            0,
            "1x1 -E {edge} -Z 1:2"
        );
    }
    let out_err = td.child("err.tif").display().to_string();
    assert_eq!(
        call_tool(tiffcrop::run, &["-S", "50000:50000", &t1s, &out_err]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-S", "100000:100000", &t1s, &out_err]).0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-m", "0,2147483648,0,2147483648", &t1s, &out_err]
        )
        .0,
        1
    );
    let bad_bps3 = td.child("bps3.tif");
    write_subbyte_gray(&bad_bps3, 8, 4, 3, 1, false);
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-R", "90", &bad_bps3.display().to_string(), &out_err]
        )
        .0,
        1
    );

    // 3. S1-T24-CONF-W3B-003 / S1-T24-SPEC-001: 1-bit sub-byte ops vs /usr/bin/tiffcrop
    let bi = td.child("bilevel_32x16.tif");
    write_subbyte_gray(&bi, 32, 16, 1, 0, true);
    for (label, flags) in [
        ("r90", vec!["-R", "90"]),
        ("r180", vec!["-R", "180"]),
        ("r270", vec!["-R", "270"]),
        ("fh", vec!["-F", "horiz"]),
        ("fv", vec!["-F", "vert"]),
        ("fb", vec!["-F", "both"]),
        ("xy_aligned", vec!["-X", "16", "-Y", "8"]),
        ("xy_unaligned", vec!["-X", "13", "-Y", "7"]),
        ("region_aligned", vec!["-z", "1,3,15,10"]),
        ("region_byte8", vec!["-z", "9,3,24,10"]),
        ("zone_top", vec!["-E", "top", "-Z", "1:2,2:2"]),
        ("zone_left", vec!["-E", "left", "-Z", "1:2,2:2"]),
        ("margins_byte8", vec!["-m", "1,8,3,8"]),
    ] {
        let sys_out = td.child(format!("bi_sys_{label}.tif"));
        let rs_out = td.child(format!("bi_rs_{label}.tif"));
        let mut sys_args: Vec<&str> = flags.clone();
        sys_args.push(bi.to_str().unwrap());
        sys_args.push(sys_out.to_str().unwrap());
        let sc = run_sys("tiffcrop", &sys_args, &td.path);
        assert_eq!(sc.0, 0, "C 1-bit {label}: {}", sc.2);

        let mut rs_args: Vec<&str> = flags;
        rs_args.push(bi.to_str().unwrap());
        rs_args.push(rs_out.to_str().unwrap());
        let rc = call_tool(tiffcrop::run, &rs_args);
        assert_eq!(rc.0, 0, "RS 1-bit {label}: {}", rc.2);

        assert_eq!(
            run_sys(
                "tiffcmp",
                &["-t", sys_out.to_str().unwrap(), rs_out.to_str().unwrap()],
                &td.path
            )
            .0,
            0,
            "1-bit diff mismatch on {label}"
        );
    }
    // Bit-unaligned 1-bit crop (-z 2,3,15,10) and margins (-m 1,2,3,4) extract exact pixels
    for (name, flag_args, x_off, y_off, exp_w, exp_h) in [
        (
            "z_unaligned",
            vec!["-z", "2,3,15,10"],
            1usize,
            2usize,
            14u32,
            8u32,
        ),
        (
            "m_unaligned",
            vec!["-m", "1,2,3,4"],
            2usize,
            1usize,
            26u32,
            12u32,
        ),
    ] {
        let out_p = td.child(format!("bi_{name}.tif"));
        let out_s = out_p.display().to_string();
        let bi_s = bi.display().to_string();
        let mut full = flag_args;
        full.push(&bi_s);
        full.push(&out_s);
        assert_eq!(call_tool(tiffcrop::run, &full).0, 0, "{name}");
        let mut tf_in = open_tiff_file(&bi, "r", OpenOptions::default()).expect("open in");
        let buf_in = read_raster_buffer(&mut tf_in).expect("read in");
        let mut tf_out = open_tiff_file(&out_p, "r", OpenOptions::default()).expect("open out");
        let buf_out = read_raster_buffer(&mut tf_out).expect("read out");
        assert_eq!((buf_out.width, buf_out.height), (exp_w, exp_h), "{name}");
        for y in 0..exp_h as usize {
            for x in 0..exp_w as usize {
                let in_bit = (buf_in.planes[0]
                    [(y + y_off) * buf_in.strides[0] + ((x + x_off) >> 3)]
                    >> (7 - ((x + x_off) & 7)))
                    & 1;
                let out_bit =
                    (buf_out.planes[0][y * buf_out.strides[0] + (x >> 3)] >> (7 - (x & 7))) & 1;
                assert_eq!(out_bit, in_bit, "{name} 1-bit pixel ({x},{y}) mismatch");
            }
        }
    }

    // 4. 2-bit and 4-bit crop, flip, rotate, and horizontal/vertical combine
    for bps in [2u16, 4] {
        let p = td.child(format!("sub_{bps}bit.tif"));
        write_subbyte_gray(&p, 16, 12, bps, 1, true);
        let ps = p.display().to_string();
        for (idx, args) in [
            vec!["-iR90", &ps],
            vec!["-R180", &ps],
            vec!["-R270", &ps],
            vec!["-Fhoriz", &ps],
            vec!["-Fvert", &ps],
            vec!["-z", "2,2,9,7", &ps],
            vec!["-E", "left", "-Z", "1:2,2:2", &ps],
            vec!["-E", "top", "-Z", "1:2,2:2", &ps],
        ]
        .into_iter()
        .enumerate()
        {
            let o = td
                .child(format!("sub_{bps}_{idx}.tif"))
                .display()
                .to_string();
            let mut full = args;
            full.push(&o);
            assert_eq!(call_tool(tiffcrop::run, &full).0, 0, "bps={bps} case {idx}");
        }
    }

    // 5. Byte rotations covering 1-byte (Gray8), 4-byte (RGBA8), and 6-byte (RGB16 generic dyn)
    let rgba = td.child("rgba.tif");
    {
        let io = BoxedIo::new(FileIo::create(&rgba).expect("create rgba"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![36]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![34]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .expect("bps");
        t.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![2]))
            .expect("es");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![34]))
            .expect("rps");
        for y in 0..34u32 {
            let row: Vec<u8> = (0..36 * 4)
                .map(|i| ((i + y as usize) & 0xFF) as u8)
                .collect();
            t.write_scanline(&row, y, 0).expect("row");
        }
        t.write_directory().expect("wd");
        t.close().expect("c");
    }
    let rgb16 = td.child("rgb16.tif");
    write_rgb_pages(&rgb16, &[(36, 34)], 1, Some(34), 16);
    let gray8 = td.child("gray8.tif");
    write_subbyte_gray(&gray8, 36, 34, 8, 1, false);

    for (tag, src) in [("g8", &gray8), ("rgba", &rgba), ("rgb16", &rgb16)] {
        for deg in ["90", "180", "270"] {
            let sys_o = td.child(format!("rot_sys_{tag}_{deg}.tif"));
            let rs_o = td.child(format!("rot_rs_{tag}_{deg}.tif"));
            assert_eq!(
                run_sys(
                    "tiffcrop",
                    &["-R", deg, src.to_str().unwrap(), sys_o.to_str().unwrap()],
                    &td.path
                )
                .0,
                0
            );
            assert_eq!(
                call_tool(
                    tiffcrop::run,
                    &[
                        "-R",
                        deg,
                        &src.display().to_string(),
                        &rs_o.display().to_string()
                    ]
                )
                .0,
                0
            );
            assert_eq!(
                run_sys(
                    "tiffcmp",
                    &["-t", sys_o.to_str().unwrap(), rs_o.to_str().unwrap()],
                    &td.path
                )
                .0,
                0,
                "rot mismatch {tag} {deg}"
            );
        }
    }
}

#[test]
fn w3b_coverage_fallbacks_p1() {
    let td = TempDir::new("cov_fallbacks");

    // 1. tiffcmp scanline fallbacks (differing RowsPerStrip on Contig and Separate + EOF + diffs)
    for pc in [1u16, 2] {
        let a = td.child(format!("cmp_pc{pc}_rps2.tif"));
        let b = td.child(format!("cmp_pc{pc}_rps4.tif"));
        write_rgb_pages(&a, &[(8, 8)], pc, Some(2), 8);
        write_rgb_pages(&b, &[(8, 8)], pc, Some(4), 8);
        let a_s = a.display().to_string();
        let b_s = b.display().to_string();
        assert_eq!(call_tool(tiffcmp::run, &["-t", &a_s, &b_s]).0, 0);

        // Mutate first pixel byte of strip 0 in b so diff triggers scanline report_row_diffs
        let b_diff = td.child(format!("cmp_pc{pc}_diff.tif"));
        write_rgb_pages(&b_diff, &[(8, 8)], pc, Some(4), 8);
        {
            let tf_b = open_tiff_file(&b_diff, "r", OpenOptions::default()).expect("open b_diff");
            let off = tf_b.strile_offset(0).expect("off0") as usize;
            drop(tf_b);
            let mut raw = fs::read(&b_diff).expect("read");
            raw[off] ^= 1;
            fs::write(&b_diff, raw).expect("write");
        }
        assert_eq!(
            call_tool(tiffcmp::run, &["-lt", &a_s, &b_diff.display().to_string()]).0,
            1
        );
        assert_eq!(
            call_tool(tiffcmp::run, &["-t", &a_s, &b_diff.display().to_string()]).0,
            1
        );

        // EOF on file1 vs file2 scanline fallback
        let eof_f = td.child(format!("cmp_pc{pc}_eof.tif"));
        write_raw_classic_ifd(
            &eof_f,
            &[
                (256, 4, 1, 8),
                (257, 4, 1, 8),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 2),
                (273, 4, 1, 999_999),
                (277, 3, 1, 3),
                (278, 4, 1, 8),
                (279, 4, 1, 64),
                (284, 3, 1, u32::from(pc)),
            ],
            0,
            &[],
        );
        let es = eof_f.display().to_string();
        assert_eq!(call_tool(tiffcmp::run, &["-t", &es, &b_s]).0, 1);
        assert_eq!(call_tool(tiffcmp::run, &["-t", &a_s, &es]).0, 1);
    }

    // tiffcmp fast-path -t single-diff stop_on_err (returns early on first diff) & FillOrder=2 fallback
    let fo_a = td.child("fo2_a.tif");
    let fo_b = td.child("fo2_b.tif");
    write_rgb_pages(&fo_a, &[(8, 8)], 1, Some(4), 8);
    write_rgb_pages(&fo_b, &[(8, 8)], 1, Some(4), 8);
    let cp_fo = td.child("cp_fo2.tif");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-f",
                "lsb2msb",
                &fo_a.display().to_string(),
                &cp_fo.display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &cp_fo.display().to_string(),
                &cp_fo.display().to_string()
            ]
        )
        .0,
        0
    );
    {
        let tf_fo = open_tiff_file(&fo_b, "r", OpenOptions::default()).expect("open fo_b");
        let off = tf_fo.strile_offset(0).expect("off0") as usize;
        drop(tf_fo);
        let mut raw = fs::read(&fo_b).expect("read fo_b");
        raw[off] ^= 0x11;
        fs::write(&fo_b, raw).expect("write fo_b");
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &fo_a.display().to_string(),
                &fo_b.display().to_string()
            ]
        )
        .0,
        1
    );

    // tiffcmp vstrip_size overflow (hits strip_dims None -> L200)
    let no_dim = td.child("cmp_nodim.tif");
    write_raw_classic_ifd(
        &no_dim,
        &[
            (256, 4, 1, u32::MAX),
            (257, 4, 1, 1),
            (258, 3, 1, 32),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8),
            (277, 3, 1, 65535),
            (278, 4, 1, 1),
            (279, 4, 1, 4),
            (284, 3, 1, 1),
        ],
        0,
        &[],
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &no_dim.display().to_string(),
                &fo_a.display().to_string()
            ]
        )
        .0,
        1
    );

    // tiffcmp read_encoded_strip compressed partial/EOF fallback
    let pack_a = td.child("pack_a.tif");
    let pack_b = td.child("pack_b.tif");
    let pack_ifd_off = 8 + 2 + 10 * 12 + 4;
    write_raw_classic_ifd(
        &pack_a,
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, u32::from(compression::PACKBITS)),
            (262, 3, 1, 1),
            (273, 4, 1, pack_ifd_off),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 1, 2),
            (284, 3, 1, 1),
        ],
        0,
        &[0xFD, 0x42], // PackBits run of 4 bytes of 0x42
    );
    write_raw_classic_ifd(
        &pack_b,
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, u32::from(compression::PACKBITS)),
            (262, 3, 1, 1),
            (273, 4, 1, pack_ifd_off),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 1, 2),
            (284, 3, 1, 1),
        ],
        0,
        &[0x00, 0x42], // PackBits run of only 1 byte -> got1 (4) != got2 (1)
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &pack_a.display().to_string(),
                &pack_b.display().to_string()
            ]
        )
        .0,
        1
    );
    let pack_cp_out = td.child("pack_cp.tif").display().to_string();
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-t", &pack_b.display().to_string(), &pack_cp_out]
        )
        .0,
        1
    );

    // 2. tiffcp -o <off> with corrupt next_ifd (with & without -i)
    let bad_chain = td.child("bad_chain.tif");
    let mut bc_bytes = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
    let ents = [
        (256u16, 4u16, 1u32, 2u32),
        (257, 4, 1, 2),
        (258, 3, 1, 8),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, 8 + 2 + 10 * 12 + 4),
        (277, 3, 1, 1),
        (278, 4, 1, 2),
        (279, 4, 1, 4),
        (284, 3, 1, 1),
    ];
    bc_bytes.extend_from_slice(&(ents.len() as u16).to_le_bytes());
    for &(t, ty, c, v) in &ents {
        bc_bytes.extend_from_slice(&t.to_le_bytes());
        bc_bytes.extend_from_slice(&ty.to_le_bytes());
        bc_bytes.extend_from_slice(&c.to_le_bytes());
        bc_bytes.extend_from_slice(&v.to_le_bytes());
    }
    bc_bytes.extend_from_slice(&999_999u32.to_le_bytes()); // bad next_ifd
    bc_bytes.extend_from_slice(&[1u8, 2, 3, 4]);
    fs::write(&bad_chain, bc_bytes).expect("write bad_chain");
    let bc_s = bad_chain.display().to_string();
    let bc_o = td.child("bc_out.tif").display().to_string();
    assert_eq!(call_tool(tiffcp::run, &["-o", "8", &bc_s, &bc_o]).0, 1);
    assert_eq!(
        call_tool(tiffcp::run, &["-i", "-o", "8", &bc_s, &bc_o]).0,
        0
    );

    // 3. tiffcrop remaining branches: non-finite -z, -S > 65536, -X alone, -Y alone, bps=0
    let gray = td.child("crop_cov.tif");
    write_subbyte_gray(&gray, 8, 8, 8, 1, true);
    let gs = gray.display().to_string();
    let co = td.child("co.tif").display().to_string();
    assert_eq!(
        call_tool(tiffcrop::run, &["-z", "NaN,1,2,3", &gs, &co]).0,
        1
    );
    assert_eq!(call_tool(tiffcrop::run, &["-X", "4", &gs, &co]).0, 0);
    assert_eq!(call_tool(tiffcrop::run, &["-Y", "4", &gs, &co]).0, 0);

    let grid_big = td.child("grid_big.tif");
    write_subbyte_gray(&grid_big, 300, 300, 1, 0, true);
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-S", "257:257", &grid_big.display().to_string(), &co]
        )
        .0,
        1
    );

    let bps0 = td.child("bps0.tif");
    write_raw_classic_ifd(
        &bps0,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 0),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 4),
            (284, 3, 1, 1),
        ],
        0,
        &[0u8; 4],
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-R", "90", &bps0.display().to_string(), &co]
        )
        .0,
        1
    );

    // 4. common.rs helpers: OOM try_alloc_zeroed, unknown tail flag, overflow layout, YCbCr scanline fallback,
    //    truncated PackBits strip, short-stride write_raster_buffer, undersized tile copy, invalid PlanarConfig.
    assert!(alloc_budgeted_bytes_capped(0, usize::MAX).is_err());
    assert_eq!(
        expand_short_flags(&["-hx".to_owned()], "h", ""),
        vec!["-h".to_owned(), "-x".to_owned()]
    );

    let ovf_tif = td.child("ovf_dims.tif");
    write_raw_classic_ifd(
        &ovf_tif,
        &[
            (256, 4, 1, u32::MAX),
            (257, 4, 1, u32::MAX),
            (258, 3, 1, 16),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
            (324, 4, 1, 8 + 2 + 11 * 12 + 4),
            (325, 4, 1, 512),
        ],
        0,
        &[0u8; 512],
    );
    if let Ok(mut f) = open_tiff_file(&ovf_tif, "r", OpenOptions::default()) {
        assert!(read_raster_buffer(&mut f).is_err());
    }
    assert_eq!(
        call_tool(tiffcrop::run, &["-m", "1000,0,0,0", &gs, &co]).0,
        1
    );

    let ycbcr_in = td.child("ycbcr_uncomp.tif");
    {
        let io = BoxedIo::new(FileIo::create(&ycbcr_in).expect("create ycbcr"));
        let mut t = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
            .expect("create");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
            .unwrap();
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        t.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![1, 1]))
            .unwrap();
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        for s in 0..2 {
            t.write_encoded_strip(s, &[128u8; 24]).unwrap();
        }
        t.write_directory().unwrap();
        let _ = t.close().unwrap();
    }
    let ycbcr_out = td.child("ycbcr_out.tif");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-r",
                "2",
                &ycbcr_in.display().to_string(),
                &ycbcr_out.display().to_string()
            ]
        )
        .0,
        0
    );
    {
        let mut f = open_tiff_file(&ycbcr_in, "r", OpenOptions::default()).unwrap();
        let rbuf = read_raster_buffer(&mut f).expect("ycbcr read_raster_buffer");
        let y2 = td.child("ycbcr_out2.tif");
        let mut dst = create_tiff_file(&y2, "w", OpenOptions::default()).unwrap();
        dst.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        dst.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        dst.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        dst.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        dst.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        dst.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
            .unwrap();
        dst.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        dst.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![1, 1]))
            .unwrap();
        dst.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        write_raster_buffer(
            &mut dst,
            &rbuf,
            ResolvedLayout::Stripped { rows_per_strip: 2 },
        )
        .expect("ycbcr write_raster_buffer");
        dst.write_directory().unwrap();
        let _ = dst.close().unwrap();
    }

    let trunc_none = td.child("trunc_none.tif");
    write_raw_classic_ifd(
        &trunc_none,
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 4),
            (284, 3, 1, 1),
        ],
        0,
        &[1u8, 2, 3, 4],
    );
    {
        let mut f = open_tiff_file(&trunc_none, "r", OpenOptions::default()).unwrap();
        assert!(read_raster_buffer(&mut f).is_err());
    }

    let trunc_pb = td.child("trunc_pb.tif");
    write_raw_classic_ifd(
        &trunc_pb,
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, u32::from(compression::PACKBITS)),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 2),
            (284, 3, 1, 1),
        ],
        0,
        &[0x00u8, 0xAAu8],
    );
    {
        let mut f = open_tiff_file(&trunc_pb, "r", OpenOptions::default()).unwrap();
        assert!(read_raster_buffer(&mut f).is_err());
    }

    let short_stride_tif = td.child("short_stride.tif");
    {
        let mut dst = create_tiff_file(&short_stride_tif, "w", OpenOptions::default()).unwrap();
        dst.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        dst.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        dst.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        dst.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        dst.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        dst.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        dst.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        let short_buf = RasterBuffer {
            width: 2,
            height: 2,
            spp: 1,
            bps: vec![16],
            planar: PlanarConfig::Contig,
            planes: vec![vec![7u8, 8u8]],
            strides: vec![1],
            reservations: Vec::new(),
        };
        assert!(
            write_raster_buffer(
                &mut dst,
                &short_buf,
                ResolvedLayout::Stripped { rows_per_strip: 2 }
            )
            .is_ok()
        );
    }

    let bad_tile_tif = td.child("bad_tile_buf.tif");
    {
        let mut dst = create_tiff_file(&bad_tile_tif, "w", OpenOptions::default()).unwrap();
        dst.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        dst.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        dst.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        dst.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        dst.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        dst.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        dst.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        dst.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        let tiny_buf = RasterBuffer {
            width: 16,
            height: 16,
            spp: 1,
            bps: vec![8],
            planar: PlanarConfig::Contig,
            planes: vec![vec![0u8; 4]],
            strides: vec![16],
            reservations: Vec::new(),
        };
        assert!(
            write_raster_buffer(
                &mut dst,
                &tiny_buf,
                ResolvedLayout::Tiled {
                    width: 16,
                    height: 16
                }
            )
            .is_err()
        );
    }

    let bad_pc = td.child("bad_pc.tif");
    write_raw_classic_ifd(
        &bad_pc,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 4),
            (284, 3, 1, 99),
        ],
        0,
        &[0u8; 4],
    );
    if let Ok(mut f) = open_tiff_file(&bad_pc, "r", OpenOptions::default()) {
        assert!(read_raster_buffer(&mut f).is_err());
    }

    // 5. tiffinfo: missing strile offsets + 0-byte strips triggering read_raw_strip err & >=16 streak
    let short_striles = td.child("short_striles.tif");
    write_raw_classic_ifd(
        &short_striles,
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 4),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 1, 4),
            (284, 3, 1, 1),
        ],
        0,
        &[0u8; 4],
    );
    assert_eq!(
        call_tool(tiffinfo::run, &["-D", &short_striles.display().to_string()]).0,
        1
    );

    let zero_strips = td.child("zero_strips.tif");
    {
        let n = 18u32;
        let data_off = 8u32 + 2 + 10 * 12 + 4;
        let mut extra = Vec::new();
        for _ in 0..n {
            extra.extend_from_slice(&data_off.to_le_bytes());
        }
        for _ in 0..n {
            extra.extend_from_slice(&0u32.to_le_bytes());
        }
        write_raw_classic_ifd(
            &zero_strips,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, n),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, n, data_off),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, n, data_off + n * 4),
                (284, 3, 1, 1),
            ],
            0,
            &extra,
        );
    }
    let zs_s = zero_strips.display().to_string();
    assert_eq!(call_tool(tiffinfo::run, &["-r", "-d", &zs_s]).0, 1);
    let (rc_zi, _, err_zi) = call_tool(tiffinfo::run, &["-r", "-d", "-i", &zs_s]);
    assert_eq!(rc_zi, 0);
    assert_eq!(err_zi.matches("read error on strile").count(), 16);

    // 6. tiffcmp: missing dims, budget fail, BE 16-bit fast bypass, non-contig strips + -t stop + got1 != got2
    let no_w = td.child("no_width.tif");
    write_raw_classic_ifd(
        &no_w,
        &[(257, 4, 1, 2), (258, 3, 1, 8), (259, 3, 1, 1)],
        0,
        &[],
    );
    let cmp_ref = td.child("cmp_ref_2x2.tif");
    write_subbyte_gray(&cmp_ref, 2, 2, 8, 1, false);
    assert_ne!(
        call_tool(
            tiffcmp::run,
            &[&no_w.display().to_string(), &cmp_ref.display().to_string()]
        )
        .0,
        0
    );

    let huge_rb = td.child("huge_rb.tif");
    write_raw_classic_ifd(
        &huge_rb,
        &[
            (256, 4, 1, 300_000_000),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 1, 1),
            (284, 3, 1, 1),
        ],
        0,
        &[0u8; 4],
    );
    let huge_s = huge_rb.display().to_string();
    assert_eq!(call_tool(tiffcmp::run, &[&huge_s, &huge_s]).0, 1);

    let be16 = td.child("be16.tif");
    {
        let io = BoxedIo::new(FileIo::create(&be16).expect("create be16"));
        let mut t = TiffFile::create(io, ContainerFormat::classic_be(), OpenOptions::default())
            .expect("create");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        t.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
            .unwrap();
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        t.write_encoded_strip(0, &[0u8, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8])
            .unwrap();
        t.write_encoded_strip(1, &[0u8, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8])
            .unwrap();
        t.write_directory().unwrap();
        let _ = t.close().unwrap();
    }
    let be16_s = be16.display().to_string();
    assert_eq!(call_tool(tiffcmp::run, &[&be16_s, &be16_s]).0, 0);

    let gap1 = td.child("gap1.tif");
    let gap2 = td.child("gap2.tif");
    {
        let base_off = 8u32 + 2 + 10 * 12 + 4;
        let off0 = base_off + 16;
        let off1 = off0 + 16; // gap > 4 bytes breaks contiguous fast path
        let mut extra1 = Vec::new();
        extra1.extend_from_slice(&off0.to_le_bytes());
        extra1.extend_from_slice(&off1.to_le_bytes());
        extra1.extend_from_slice(&4u32.to_le_bytes());
        extra1.extend_from_slice(&4u32.to_le_bytes());
        extra1.extend_from_slice(&[1u8, 2, 3, 4]);
        extra1.resize(extra1.len() + 12, 0);
        extra1.extend_from_slice(&[5u8, 6, 7, 8]);
        let mut extra2 = extra1.clone();
        extra2[16] = 9;
        extra2[17] = 10;
        let ents = [
            (256, 4, 1, 2),
            (257, 4, 1, 4),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 2, base_off),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 2, base_off + 8),
            (284, 3, 1, 1),
        ];
        write_raw_classic_ifd(&gap1, &ents, 0, &extra1);
        write_raw_classic_ifd(&gap2, &ents, 0, &extra2);
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-z",
                "1",
                &gap1.display().to_string(),
                &gap2.display().to_string()
            ]
        )
        .0,
        1
    );

    let none_full = td.child("none_full.tif");
    let none_short = td.child("none_short.tif");
    {
        let base_off = 8u32 + 2 + 10 * 12 + 4;
        write_raw_classic_ifd(
            &none_full,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, base_off),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 8),
                (284, 3, 1, 1),
            ],
            0,
            &[1u8; 8],
        );
        write_raw_classic_ifd(
            &none_short,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, base_off),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 4),
                (284, 3, 1, 1),
            ],
            0,
            &[1u8; 4],
        );
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                &none_full.display().to_string(),
                &none_short.display().to_string()
            ]
        )
        .0,
        1
    );

    let huge_rps2 = td.child("huge_rps2.tif");
    write_raw_classic_ifd(
        &huge_rps2,
        &[
            (256, 4, 1, 300_000_000),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 1),
            (284, 3, 1, 1),
        ],
        0,
        &[0u8; 4],
    );
    assert_eq!(
        call_tool(tiffcmp::run, &[&huge_s, &huge_rps2.display().to_string()]).0,
        1
    );

    let huge_sep = td.child("huge_sep.tif");
    write_raw_classic_ifd(
        &huge_sep,
        &[
            (256, 4, 1, 300_000_000),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 1, 1),
            (284, 3, 1, 2),
        ],
        0,
        &[0u8; 4],
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                &huge_sep.display().to_string(),
                &huge_sep.display().to_string()
            ]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(tiffcmp::run, &[&huge_s, &huge_sep.display().to_string()]).0,
        1
    );

    // 7. tiffinfo non-raster IFD (-o exif without ImageWidth/Length) & tiffset SubIFD LONG/ASCII
    let exif_tif = td.child("exif_only.tif");
    {
        let exif_off = 8u32 + 2 + 11 * 12 + 4 + 4;
        let mut extra = vec![0u8; 4];
        extra.extend_from_slice(&1u16.to_le_bytes());
        // Exif tag 36864 (ExifVersion, ASCII 4 = "0230")
        extra.extend_from_slice(&36864u16.to_le_bytes());
        extra.extend_from_slice(&2u16.to_le_bytes());
        extra.extend_from_slice(&4u32.to_le_bytes());
        extra.extend_from_slice(b"0230");
        extra.extend_from_slice(&0u32.to_le_bytes());
        write_raw_classic_ifd(
            &exif_tif,
            &[
                (256, 4, 1, 2),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 8 + 2 + 11 * 12 + 4),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 4),
                (284, 3, 1, 1),
                (34665, 4, 1, exif_off),
            ],
            0,
            &extra,
        );
        assert_eq!(
            call_tool(
                tiffinfo::run,
                &["-o", &exif_off.to_string(), &exif_tif.display().to_string()]
            )
            .0,
            1
        );
    }

    let sub_long = td.child("sub_long.tif");
    {
        let sub_off = 8u32 + 2 + 11 * 12 + 4 + 4;
        let mut extra = vec![1u8, 2, 3, 4];
        // SubIFD at sub_off
        let sub_ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, sub_off + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 4),
            (284, 3, 1, 1),
        ];
        extra.extend_from_slice(&(sub_ents.len() as u16).to_le_bytes());
        for &(t, ty, c, v) in &sub_ents {
            extra.extend_from_slice(&t.to_le_bytes());
            extra.extend_from_slice(&ty.to_le_bytes());
            extra.extend_from_slice(&c.to_le_bytes());
            extra.extend_from_slice(&v.to_le_bytes());
        }
        extra.extend_from_slice(&0u32.to_le_bytes());
        extra.extend_from_slice(&[9u8; 4]);
        write_raw_classic_ifd(
            &sub_long,
            &[
                (256, 4, 1, 2),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 8 + 2 + 11 * 12 + 4),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 4),
                (284, 3, 1, 1),
                (330, 4, 1, sub_off),
            ],
            0,
            &extra,
        );
        assert_eq!(
            call_tool(
                tiffset::run,
                &[
                    "-sd",
                    &sub_off.to_string(),
                    "-s",
                    "ImageDescription",
                    "longsub",
                    &sub_long.display().to_string()
                ]
            )
            .0,
            0
        );
    }

    let sub_ascii = td.child("sub_ascii.tif");
    write_raw_classic_ifd(
        &sub_ascii,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 11 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 4),
            (284, 3, 1, 1),
            (330, 2, 4, u32::from_le_bytes(*b"bad\0")),
        ],
        0,
        &[0u8; 4],
    );
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-sd",
                "999",
                "-s",
                "ImageDescription",
                "x",
                &sub_ascii.display().to_string()
            ]
        )
        .0,
        1
    );

    let pb_full = td.child("pb_full.tif");
    let pb_short = td.child("pb_short.tif");
    {
        let base_off = 8u32 + 2 + 10 * 12 + 4;
        // Strip bytes: 4x2 = 8 bytes -> PackBits literal run 0x07 + 8 bytes (len 9) vs 0x03 + 4 bytes (len 5)
        let mut d_full = vec![0x07u8];
        d_full.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut d_short = vec![0x03u8];
        d_short.extend_from_slice(&[1, 2, 3, 4]);
        write_raw_classic_ifd(
            &pb_full,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, u32::from(compression::PACKBITS)),
                (262, 3, 1, 1),
                (273, 4, 1, base_off),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, d_full.len() as u32),
                (284, 3, 1, 1),
            ],
            0,
            &d_full,
        );
        write_raw_classic_ifd(
            &pb_short,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, u32::from(compression::PACKBITS)),
                (262, 3, 1, 1),
                (273, 4, 1, base_off),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, d_short.len() as u32),
                (284, 3, 1, 1),
            ],
            0,
            &d_short,
        );
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                &pb_full.display().to_string(),
                &pb_short.display().to_string()
            ]
        )
        .0,
        1
    );

    // 8. tiffcmp contig/separate mismatched-rps huge scanline fails
    let huge_c1 = td.child("huge_c1.tif");
    let huge_c2 = td.child("huge_c2.tif");
    let huge_s1 = td.child("huge_s1.tif");
    let huge_s2 = td.child("huge_s2.tif");
    {
        let off = 8u32 + 2 + 10 * 12 + 4;
        write_raw_classic_ifd(
            &huge_c1,
            &[
                (256, 4, 1, 300_000_000),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 2, off),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, 2, off + 8),
                (284, 3, 1, 1),
            ],
            0,
            &[0u8; 32],
        );
        write_raw_classic_ifd(
            &huge_c2,
            &[
                (256, 4, 1, 300_000_000),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, u32::from(compression::PACKBITS)),
                (262, 3, 1, 1),
                (273, 4, 1, off),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 1),
                (284, 3, 1, 1),
            ],
            0,
            &[0u8; 4],
        );
        write_raw_classic_ifd(
            &huge_s1,
            &[
                (256, 4, 1, 300_000_000),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 2, off),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, 2, off + 8),
                (284, 3, 1, 2),
            ],
            0,
            &[0u8; 32],
        );
        write_raw_classic_ifd(
            &huge_s2,
            &[
                (256, 4, 1, 300_000_000),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, off),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 1),
                (284, 3, 1, 2),
            ],
            0,
            &[0u8; 4],
        );
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &huge_c1.display().to_string(),
                &huge_c2.display().to_string()
            ]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &huge_s1.display().to_string(),
                &huge_s2.display().to_string()
            ]
        )
        .0,
        1
    );
    let lzw_full = td.child("lzw_full.tif");
    let lzw_eoi = td.child("lzw_eoi.tif");
    {
        let base_off = 8u32 + 2 + 10 * 12 + 4;
        let mut t = create_tiff_file(&lzw_full, "w", OpenOptions::default()).unwrap();
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        t.write_encoded_strip(0, &[0x41u8; 8]).unwrap();
        t.write_directory().unwrap();
        let _ = t.close().unwrap();
        // LZW 9-bit MSB-first codes: CLEAR(0x100), 'A'(0x41), EOI(0x101)
        let eoi_bytes = [0x80u8, 0x10u8, 0x60u8, 0x20u8];
        write_raw_classic_ifd(
            &lzw_eoi,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, u32::from(compression::LZW)),
                (262, 3, 1, 1),
                (273, 4, 1, base_off),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, eoi_bytes.len() as u32),
                (284, 3, 1, 1),
            ],
            0,
            &eoi_bytes,
        );
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &lzw_full.display().to_string(),
                &lzw_eoi.display().to_string()
            ]
        )
        .0,
        1
    );

    // 9. tiffcrop missing-resolution -U in & 720 KiB -k 1 allocation failures across ops + common.rs tiled/planar OOM
    let no_res = td.child("no_res_gray.tif");
    write_subbyte_gray(&no_res, 16, 16, 8, 1, false);
    let nrs = no_res.display().to_string();
    assert_eq!(
        call_tool(tiffcrop::run, &["-U", "in", "-m", "1e308,0,0,0", &gs, &co]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-z", "1,NaN,2,2", &nrs, &co]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-z", "1,1,NaN,2", &nrs, &co]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-z", "1,1,2,NaN", &nrs, &co]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-U", "in", "-X", "1e308", &gs, &co]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-U", "in", "-Y", "1e308", &gs, &co]).0,
        1
    );
    assert!(
        convert_planar(
            &RasterBuffer {
                width: u32::MAX,
                height: u32::MAX,
                spp: 2,
                bps: vec![16, 16],
                planar: PlanarConfig::Contig,
                planes: vec![vec![]],
                strides: vec![0],
                reservations: Vec::new(),
            },
            PlanarConfig::Separate
        )
        .is_err()
    );

    let mid_rgb = td.child("mid_rgb_720k.tif");
    write_rgb_pages(&mid_rgb, &[(600, 400)], 1, Some(400), 8);
    let ms = mid_rgb.display().to_string();
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-k",
                "1",
                "-E",
                "left",
                "-z",
                "1,1,600,400",
                "-z",
                "1,1,600,400",
                &ms,
                &co
            ]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-k",
                "1",
                "-E",
                "top",
                "-z",
                "1,1,600,400",
                "-z",
                "1,1,600,400",
                &ms,
                &co
            ]
        )
        .0,
        1
    );
    let mid_sep = td.child("mid_sep_1470k.tif");
    write_rgb_pages(&mid_sep, &[(700, 700)], 2, Some(700), 8);
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-m",
                "1",
                "-p",
                "contig",
                &mid_sep.display().to_string(),
                &bc_o
            ]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-m", "1", "-t", "-w", "2048", "-l", "2048", &ms, &bc_o]
        )
        .0,
        1
    );

    let huge_tile = td.child("huge_tile.tif");
    write_raw_classic_ifd(
        &huge_tile,
        &[
            (256, 4, 1, 2048),
            (257, 4, 1, 2048),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, 2048),
            (323, 4, 1, 2048),
            (324, 4, 1, 8 + 2 + 11 * 12 + 4),
            (325, 4, 1, 16),
        ],
        0,
        &[0u8; 16],
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-m", "1", "-s", &huge_tile.display().to_string(), &bc_o]
        )
        .0,
        1
    );

    let big_tiled_plane = td.child("big_tiled_plane.tif");
    {
        // 4096x4096 with 64x64 tiles -> 64*64 = 4096 tiles; tile_bytes = 4096 B (<1 MiB), plane_bytes = 16 MiB (>1 MiB)
        let n_tiles = 4096u32;
        let off_base = 8u32 + 2 + 11 * 12 + 4;
        let bc_base = off_base + n_tiles * 4;
        let data_off = bc_base + n_tiles * 4;
        let mut extra = Vec::with_capacity((n_tiles as usize) * 8 + 4);
        for _ in 0..n_tiles {
            extra.extend_from_slice(&data_off.to_le_bytes());
        }
        for _ in 0..n_tiles {
            extra.extend_from_slice(&4096u32.to_le_bytes());
        }
        extra.resize(extra.len() + 4096, 0);
        write_raw_classic_ifd(
            &big_tiled_plane,
            &[
                (256, 4, 1, 4096),
                (257, 4, 1, 4096),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (277, 3, 1, 1),
                (284, 3, 1, 1),
                (322, 4, 1, 64),
                (323, 4, 1, 64),
                (324, 4, n_tiles, off_base),
                (325, 4, n_tiles, bc_base),
            ],
            0,
            &extra,
        );
        assert_eq!(
            call_tool(
                tiffcp::run,
                &[
                    "-m",
                    "1",
                    "-s",
                    &big_tiled_plane.display().to_string(),
                    &bc_o
                ]
            )
            .0,
            1
        );
    }
}

#[test]
fn w3b_r2_part1_safety_remediation() {
    use libtiff_cli::common::{
        AllocTracker, Photometric, TrackedBuf, alloc_tracked_vec, convert_planar_tracked,
        make_open_options, open_tiff_read, reserve_tracked_bytes,
    };
    use libtiff_cli::pdf_streams::zlib_compress;
    use libtiff_cli::rgb2ycbcr;
    use libtiff_cli::tiffcrop::{
        CropBox, Edge, alloc_crop_out, checked_total_dim, combine_selections, crop_contig_buffer,
        flip_contig_buffer,
    };
    use std::sync::Arc;

    let td = TempDir::new("r2_p1");

    // 1. SAFE-S1T24-W3R2-001: subsampled YCbCr (Photometric=6) clean rejection on pixel-wise ops
    let rgb_src = td.child("rgb8x8.tif");
    write_rgb_pages(&rgb_src, &[(8, 8)], 1, Some(8), 8);
    let ycbcr_422 = td.child("ycbcr_422.tif");
    let ycbcr_420 = td.child("ycbcr_420.tif");
    let ycbcr_444 = td.child("ycbcr_444.tif");
    assert_eq!(
        call_tool(
            rgb2ycbcr::run,
            &[
                "-h",
                "2",
                "-v",
                "1",
                &rgb_src.display().to_string(),
                &ycbcr_422.display().to_string(),
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            rgb2ycbcr::run,
            &[
                "-h",
                "2",
                "-v",
                "2",
                &rgb_src.display().to_string(),
                &ycbcr_420.display().to_string(),
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            rgb2ycbcr::run,
            &[
                "-h",
                "1",
                "-v",
                "1",
                &rgb_src.display().to_string(),
                &ycbcr_444.display().to_string(),
            ]
        )
        .0,
        0
    );

    let y422_s = ycbcr_422.display().to_string();
    let y420_s = ycbcr_420.display().to_string();
    let y444_s = ycbcr_444.display().to_string();
    let y_out = td.child("y_out.tif").display().to_string();
    for src_s in [&y422_s, &y420_s] {
        for flags in [
            &["-m", "0,0,0,1"][..],
            &["-F", "horiz"][..],
            &["-F", "vert"][..],
            &["-R", "90"][..],
            &["-R", "180"][..],
            &["-R", "270"][..],
            &["-I", "data"][..],
            &["-I", "both"][..],
            &["-p", "separate"][..],
            &["-S", "2:2"][..],
        ] {
            let mut argv: Vec<&str> = flags.to_vec();
            argv.push(src_s);
            argv.push(&y_out);
            let (rc, _, err) = call_tool(tiffcrop::run, &argv);
            assert_eq!(rc, 1, "expected exit 1 for tiffcrop {flags:?}");
            assert!(err.contains("subsampled YCbCr"), "err={err}");
        }
        assert_eq!(
            call_tool(tiffcp::run, &["-p", "separate", src_s, &y_out]).0,
            1
        );
        let (rc, _, err) = call_tool(
            tiffcp::run,
            &["-b", src_s, &rgb_src.display().to_string(), &y_out],
        );
        assert_eq!(rc, 1, "expected tiffcp -b rejection for {src_s}: {err}");
        let (rc, _, err) = call_tool(
            tiffcp::run,
            &["-b", &rgb_src.display().to_string(), src_s, &y_out],
        );
        assert_eq!(rc, 1, "expected tiffcp -b src rejection for {src_s}: {err}");
    }
    // 4:4:4 YCbCr ([1,1]) remains supported for crop/rotate/planar conversion; non-pixel InvertMode::Black preserves subsampled full-frame path.
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-R", "90", "-m", "1,1,1,1", &y444_s, &y_out]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-I", "black", &y422_s, &y_out]).0,
        0
    );
    // Separate subsampled YCbCr bias triggers bias planar conversion rejection.
    let y_sep = td.child("ycbcr_422_sep.tif");
    write_raw_classic_ifd(
        &y_sep,
        &[
            (256, 4, 1, 8),
            (257, 4, 1, 8),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, u32::from(Photometric::YCbCr as u16)),
            (273, 4, 3, 250),
            (277, 3, 1, 3),
            (278, 4, 1, 8),
            (279, 4, 3, 262),
            (284, 3, 1, 2),
        ],
        0,
        &{
            // Minimal separate planes (Y=64B, Cb=32B, Cr=32B) starting at offset 250
            let mut ex = vec![0u8; 250 - (8 + 2 + 10 * 12 + 4)];
            ex.extend_from_slice(&300u32.to_le_bytes());
            ex.extend_from_slice(&364u32.to_le_bytes());
            ex.extend_from_slice(&396u32.to_le_bytes());
            ex.extend_from_slice(&64u32.to_le_bytes());
            ex.extend_from_slice(&32u32.to_le_bytes());
            ex.extend_from_slice(&32u32.to_le_bytes());
            ex.resize(428 - (8 + 2 + 10 * 12 + 4), 0);
            ex
        },
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-b",
                &y_sep.display().to_string(),
                &rgb_src.display().to_string(),
                &y_out,
            ]
        )
        .0,
        1
    );

    // Direct RasterBuffer validation & TrackedBuf/alloc_tracked_vec boundary unit coverage
    let tracker = Arc::new(AllocTracker::new(&make_open_options(Some(1024), false)));
    let mut tb: TrackedBuf<u8> = TrackedBuf::new_untracked(vec![1, 2, 3]);
    assert_eq!(&*tb, &[1, 2, 3]);
    tb[1] = 9;
    assert_eq!(tb.into_vec(), vec![1, 9, 3]);
    assert!(reserve_tracked_bytes(None, u64::MAX).is_err());
    assert!(reserve_tracked_bytes(Some(&tracker), 2048).is_err());
    assert!(alloc_tracked_vec(None, usize::MAX / 2, 0i32).is_err());
    assert!(alloc_tracked_vec(None, 300 * 1024 * 1024, 0u8).is_err());
    assert!(alloc_tracked_vec(Some(&tracker), 2048, 0u8).is_err());
    assert!(alloc_budgeted_bytes_capped(64, 128).is_err());

    let sep_buf = RasterBuffer {
        width: 4,
        height: 4,
        spp: 3,
        bps: vec![8, 8, 8],
        planar: PlanarConfig::Separate,
        planes: vec![vec![0; 16], vec![0; 8], vec![0; 16]],
        strides: vec![4, 4, 4],
        reservations: Vec::new(),
    };
    assert!(
        crop_contig_buffer(
            &sep_buf,
            CropBox {
                x0: 0,
                y0: 0,
                w: 2,
                h: 2
            },
            &tracker
        )
        .is_err()
    );
    assert!(flip_contig_buffer(&sep_buf, true, false, &tracker).is_err());
    assert!(convert_planar_tracked(&sep_buf, PlanarConfig::Contig, &tracker).is_err());
    assert!(
        convert_planar_tracked(
            &RasterBuffer {
                strides: vec![2, 4, 4],
                ..sep_buf.clone()
            },
            PlanarConfig::Contig,
            &tracker,
        )
        .is_err()
    );
    assert!(
        convert_planar_tracked(
            &RasterBuffer {
                height: u32::MAX,
                strides: vec![usize::MAX / 2, 4, 4],
                ..sep_buf.clone()
            },
            PlanarConfig::Contig,
            &tracker,
        )
        .is_err()
    );
    assert!(
        convert_planar_tracked(
            &RasterBuffer {
                planes: vec![vec![0; 16]],
                strides: vec![4],
                ..sep_buf.clone()
            },
            PlanarConfig::Contig,
            &tracker,
        )
        .is_err()
    );

    let subbyte_bps = RasterBuffer {
        width: 4,
        height: 4,
        spp: 1,
        bps: vec![3],
        planar: PlanarConfig::Contig,
        planes: vec![vec![0; 16]],
        strides: vec![4],
        reservations: Vec::new(),
    };
    assert!(
        crop_contig_buffer(
            &subbyte_bps,
            CropBox {
                x0: 0,
                y0: 0,
                w: 2,
                h: 2
            },
            &tracker
        )
        .is_err()
    );
    assert!(
        convert_planar(
            &RasterBuffer {
                spp: 2,
                bps: vec![4, 4],
                ..subbyte_bps
            },
            PlanarConfig::Separate
        )
        .is_err()
    );
    assert!(
        convert_planar(
            &RasterBuffer {
                width: 4,
                height: 4,
                spp: 3,
                bps: vec![8, 8],
                planar: PlanarConfig::Contig,
                planes: vec![vec![0; 48]],
                strides: vec![12],
                reservations: Vec::new(),
            },
            PlanarConfig::Separate,
        )
        .is_err()
    );
    assert!(
        convert_planar(
            &RasterBuffer {
                width: 4,
                height: 4,
                spp: 2,
                bps: vec![8, 8],
                planar: PlanarConfig::Contig,
                planes: vec![],
                strides: vec![],
                reservations: Vec::new(),
            },
            PlanarConfig::Separate,
        )
        .is_err()
    );
    assert!(
        convert_planar(
            &RasterBuffer {
                width: 4,
                height: 4,
                spp: 2,
                bps: vec![8, 8],
                planar: PlanarConfig::Contig,
                planes: vec![vec![0; 8]],
                strides: vec![2],
                reservations: Vec::new(),
            },
            PlanarConfig::Separate,
        )
        .is_err()
    );

    let empty_contig = RasterBuffer {
        width: 4,
        height: 4,
        spp: 3,
        bps: vec![8, 8, 8],
        planar: PlanarConfig::Contig,
        planes: vec![],
        strides: vec![],
        reservations: Vec::new(),
    };
    assert!(
        crop_contig_buffer(
            &empty_contig,
            CropBox {
                x0: 0,
                y0: 0,
                w: 1,
                h: 1
            },
            &tracker
        )
        .is_err()
    );
    let narrow_contig = RasterBuffer {
        planes: vec![vec![0; 8]],
        strides: vec![4],
        ..empty_contig.clone()
    };
    assert!(
        crop_contig_buffer(
            &narrow_contig,
            CropBox {
                x0: 0,
                y0: 0,
                w: 1,
                h: 1
            },
            &tracker
        )
        .is_err()
    );
    let short_contig = RasterBuffer {
        planes: vec![vec![0; 24]],
        strides: vec![12],
        ..empty_contig.clone()
    };
    assert!(
        crop_contig_buffer(
            &short_contig,
            CropBox {
                x0: 0,
                y0: 0,
                w: 1,
                h: 1
            },
            &tracker
        )
        .is_err()
    );
    let ovf_stride_contig = RasterBuffer {
        height: u32::MAX,
        planes: vec![vec![0; 16]],
        strides: vec![usize::MAX / 2],
        ..empty_contig.clone()
    };
    assert!(
        crop_contig_buffer(
            &ovf_stride_contig,
            CropBox {
                x0: 0,
                y0: 0,
                w: 1,
                h: 1
            },
            &tracker
        )
        .is_err()
    );

    let valid_4x4 = RasterBuffer {
        planes: vec![vec![7; 48]],
        strides: vec![12],
        ..empty_contig
    };
    assert!(
        crop_contig_buffer(
            &valid_4x4,
            CropBox {
                x0: 3,
                y0: 0,
                w: 2,
                h: 1
            },
            &tracker
        )
        .is_err()
    );
    assert!(
        crop_contig_buffer(
            &valid_4x4,
            CropBox {
                x0: 0,
                y0: 3,
                w: 1,
                h: 2
            },
            &tracker
        )
        .is_err()
    );
    assert!(combine_selections(&[], Edge::Left, &tracker).is_err());
    let valid_1ch = RasterBuffer {
        width: 4,
        height: 4,
        spp: 1,
        bps: vec![8],
        planar: PlanarConfig::Contig,
        planes: vec![vec![0; 16]],
        strides: vec![4],
        reservations: Vec::new(),
    };
    assert!(combine_selections(&[valid_4x4.clone(), valid_1ch], Edge::Left, &tracker).is_err());
    assert!(
        combine_selections(
            &[
                valid_4x4.clone(),
                RasterBuffer {
                    height: 2,
                    ..valid_4x4.clone()
                }
            ],
            Edge::Left,
            &tracker,
        )
        .is_err()
    );
    assert!(
        combine_selections(
            &[
                valid_4x4.clone(),
                RasterBuffer {
                    width: 2,
                    ..valid_4x4.clone()
                }
            ],
            Edge::Top,
            &tracker,
        )
        .is_err()
    );
    assert!(checked_total_dim([u32::MAX, 1].into_iter(), "width").is_err());
    let tf_ok = open_tiff_read(&rgb_src, None).expect("open");
    assert!(alloc_crop_out(usize::MAX / 8, 16, &valid_4x4, &tf_ok.tracker_arc()).is_err());

    // 2. SAFE-S1T24-W3R2-002: 500x500 spp=2500 Separate Deflate under -m 1 / -k 1 rejects cleanly at 1 MiB cap
    let spp_bomb = td.child("spp2500_sep_deflate.tif");
    {
        let zero_strip = vec![0u8; 500 * 500];
        let z_payload = zlib_compress(&zero_strip, None).expect("zlib");
        let n_planes = 2500u32;
        let ifd_entries = 10u32;
        let ifd_end = 8 + 2 + ifd_entries * 12 + 4;
        let bps_off = ifd_end;
        let off_tbl = bps_off + n_planes * 2;
        let bc_tbl = off_tbl + n_planes * 4;
        let strip_data_off = bc_tbl + n_planes * 4;

        let mut extra = Vec::with_capacity((strip_data_off - ifd_end) as usize + z_payload.len());
        for _ in 0..n_planes {
            extra.extend_from_slice(&8u16.to_le_bytes());
        }
        for _ in 0..n_planes {
            extra.extend_from_slice(&strip_data_off.to_le_bytes());
        }
        let z_len_u32 = z_payload.len() as u32;
        for _ in 0..n_planes {
            extra.extend_from_slice(&z_len_u32.to_le_bytes());
        }
        extra.extend_from_slice(&z_payload);

        write_raw_classic_ifd(
            &spp_bomb,
            &[
                (256, 4, 1, 500),
                (257, 4, 1, 500),
                (258, 3, n_planes, bps_off),
                (259, 3, 1, 8),
                (262, 3, 1, 1),
                (273, 4, n_planes, off_tbl),
                (277, 3, 1, n_planes),
                (278, 4, 1, 500),
                (279, 4, n_planes, bc_tbl),
                (284, 3, 1, 2),
            ],
            0,
            &extra,
        );
    }
    let bomb_s = spp_bomb.display().to_string();
    let bomb_out = td.child("spp_out.tif").display().to_string();
    let (rc_crop, _, err_crop) = call_tool(tiffcrop::run, &["-k", "1", &bomb_s, &bomb_out]);
    assert_eq!(rc_crop, 1, "expected tiffcrop -k 1 rejection: {err_crop}");
    assert!(
        err_crop.contains("memory") || err_crop.contains("limit"),
        "unexpected err: {err_crop}"
    );
    let (rc_cp1, _, err_cp1) = call_tool(
        tiffcp::run,
        &["-m", "1", "-p", "contig", &bomb_s, &bomb_out],
    );
    assert_eq!(
        rc_cp1, 1,
        "expected tiffcp -m 1 -p contig rejection: {err_cp1}"
    );
    let (rc_cp2, _, err_cp2) = call_tool(
        tiffcp::run,
        &[
            "-m", "1", "-p", "separate", "-t", "-w", "64", "-l", "64", &bomb_s, &bomb_out,
        ],
    );
    assert_eq!(rc_cp2, 1, "expected tiffcp -m 1 tiled rejection: {err_cp2}");

    // Additional branch coverage for common, tiffcrop, tiffcp, and tiffset
    // 1) truncated PackBits strip -> common::read_raster_buffer truncated strip error
    let trunc_pb = td.child("trunc_pb.tif");
    write_raw_classic_ifd(
        &trunc_pb,
        &[
            (256, 4, 1, 8),
            (257, 4, 1, 8),
            (258, 3, 1, 8),
            (259, 3, 1, 32773),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 10 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 8),
            (279, 4, 1, 2),
            (284, 3, 1, 1),
        ],
        0,
        &[0x00, 0x2A], // decodes only 1 byte out of 64
    );
    {
        let mut tf = open_tiff_read(&trunc_pb, None).expect("open trunc_pb");
        assert!(read_raster_buffer(&mut tf).is_err());
    }
    // 2) convert_planar_tracked Separate->Contig failing at alloc_tracked_vec under tight tracker
    let valid_sep = RasterBuffer {
        width: 4,
        height: 4,
        spp: 3,
        bps: vec![8, 8, 8],
        planar: PlanarConfig::Separate,
        planes: vec![vec![1; 16], vec![2; 16], vec![3; 16]],
        strides: vec![4, 4, 4],
        reservations: Vec::new(),
    };
    let tight16 = Arc::new(AllocTracker::new(&make_open_options(Some(16), false)));
    assert!(convert_planar_tracked(&valid_sep, PlanarConfig::Contig, &tight16).is_err());
    // 3) copy_raster_pixels scanline loop failure (src_rb > cap and truncated scanline fallback)
    let rps1_big = td.child("rps1_big.tif");
    let z_row = zlib_compress(&vec![0u8; 600_000], None).expect("z_row");
    {
        let ifd_end = 8 + 2 + 10 * 12 + 4u32;
        let off_tbl = ifd_end;
        let bc_tbl = off_tbl + 8;
        let data_off = bc_tbl + 8;
        let mut ex = Vec::new();
        ex.extend_from_slice(&data_off.to_le_bytes());
        ex.extend_from_slice(&data_off.to_le_bytes());
        ex.extend_from_slice(&(z_row.len() as u32).to_le_bytes());
        ex.extend_from_slice(&(z_row.len() as u32).to_le_bytes());
        ex.extend_from_slice(&z_row);
        write_raw_classic_ifd(
            &rps1_big,
            &[
                (256, 4, 1, 600_000),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 8),
                (262, 3, 1, 1),
                (273, 4, 2, off_tbl),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, 2, bc_tbl),
                (284, 3, 1, 1),
            ],
            0,
            &ex,
        );
    }
    // Note rps1_big has src_rb = 600 KB; with -r 2 under -m 1 (1 MiB) or truncated strip scanline:
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-r",
                "2",
                &trunc_pb.display().to_string(),
                &td.child("cp_trunc_pb.tif").display().to_string(),
            ]
        )
        .0,
        1
    );
    {
        let mut src_r = open_tiff_file(&rps1_big, "r", make_open_options(Some(500_000), false))
            .expect("open rps1_big");
        let mut dst_r = create_tiff_file(
            &td.child("cp_scanline_cap.tif"),
            "w",
            make_open_options(Some(500_000), false),
        )
        .expect("create dst");
        let comp_none = libtiff_cli::common::CompressionSpec::simple(compression::NONE);
        let _ = libtiff_cli::common::copy_and_configure_directory(
            &src_r,
            &mut dst_r,
            600_000,
            2,
            PlanarConfig::Contig,
            libtiff_cli::common::FillOrder::Msb2Lsb,
            &comp_none,
            ResolvedLayout::Stripped { rows_per_strip: 2 },
        );
        assert!(
            libtiff_cli::common::copy_raster_pixels(
                &mut src_r,
                &mut dst_r,
                PlanarConfig::Contig,
                ResolvedLayout::Stripped { rows_per_strip: 2 },
            )
            .is_err()
        );
    }
    // 4) tiffcrop flip/rotate/combine tight tracker & invalid bps branches
    let valid_4x4 = RasterBuffer {
        width: 4,
        height: 4,
        spp: 3,
        bps: vec![8, 8, 8],
        planar: PlanarConfig::Contig,
        planes: vec![vec![5; 48]],
        strides: vec![12],
        reservations: Vec::new(),
    };
    let bad_bps = RasterBuffer {
        width: 4,
        height: 4,
        spp: 1,
        bps: vec![3],
        planar: PlanarConfig::Contig,
        planes: vec![vec![0; 16]],
        strides: vec![4],
        reservations: Vec::new(),
    };
    assert!(flip_contig_buffer(&valid_4x4, true, false, &tight16).is_err());
    assert!(combine_selections(std::slice::from_ref(&bad_bps), Edge::Left, &tight16).is_err());
    assert!(combine_selections(&[valid_4x4.clone(), bad_bps], Edge::Left, &tight16).is_err());
    assert!(
        combine_selections(
            &[valid_4x4.clone(), valid_4x4.clone()],
            Edge::Left,
            &tight16
        )
        .is_err()
    );
    assert!(combine_selections(&[valid_4x4.clone(), valid_4x4], Edge::Top, &tight16).is_err());
    // rotate_contig_buffer hitting -k 1 budget (900KB read ok <= 1 MiB, 900KB rotate out > 1 MiB)
    let rot_900k = td.child("rot_900k.tif");
    {
        let payload = zlib_compress(&vec![0u8; 900 * 1000], None).expect("z900");
        let ifd_end = 8 + 2 + 10 * 12 + 4u32;
        write_raw_classic_ifd(
            &rot_900k,
            &[
                (256, 4, 1, 900),
                (257, 4, 1, 1000),
                (258, 3, 1, 8),
                (259, 3, 1, 8),
                (262, 3, 1, 1),
                (273, 4, 1, ifd_end),
                (277, 3, 1, 1),
                (278, 4, 1, 1000),
                (279, 4, 1, payload.len() as u32),
                (284, 3, 1, 1),
            ],
            0,
            &payload,
        );
    }
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-k",
                "1",
                "-R",
                "90",
                &rot_900k.display().to_string(),
                &bomb_out,
            ]
        )
        .0,
        1
    );
    // 5) tiffcp bias conversion hitting -m 1 cap during convert_planar_tracked
    let sep_600k = td.child("sep_600k.tif");
    let bias_600k = td.child("bias_600k.tif");
    {
        let p300 = zlib_compress(&vec![0u8; 600 * 500], None).expect("z300");
        let ifd_end = 8 + 2 + 10 * 12 + 4u32;
        let off_tbl = ifd_end;
        let bc_tbl = off_tbl + 8;
        let data_off = bc_tbl + 8;
        let mut ex = Vec::new();
        ex.extend_from_slice(&data_off.to_le_bytes());
        ex.extend_from_slice(&data_off.to_le_bytes());
        ex.extend_from_slice(&(p300.len() as u32).to_le_bytes());
        ex.extend_from_slice(&(p300.len() as u32).to_le_bytes());
        ex.extend_from_slice(&p300);
        write_raw_classic_ifd(
            &sep_600k,
            &[
                (256, 4, 1, 600),
                (257, 4, 1, 500),
                (258, 3, 2, 8u32 | (8u32 << 16)),
                (259, 3, 1, 8),
                (262, 3, 1, 1),
                (273, 4, 2, off_tbl),
                (277, 3, 1, 2),
                (278, 4, 1, 500),
                (279, 4, 2, bc_tbl),
                (284, 3, 1, 2),
            ],
            0,
            &ex,
        );
        let p600 = zlib_compress(&vec![0u8; 600 * 500 * 2], None).expect("z600");
        write_raw_classic_ifd(
            &bias_600k,
            &[
                (256, 4, 1, 600),
                (257, 4, 1, 500),
                (258, 3, 2, 8u32 | (8u32 << 16)),
                (259, 3, 1, 8),
                (262, 3, 1, 1),
                (273, 4, 1, ifd_end),
                (277, 3, 1, 2),
                (278, 4, 1, 500),
                (279, 4, 1, p600.len() as u32),
                (284, 3, 1, 1),
            ],
            0,
            &p600,
        );
    }
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-m",
                "1",
                "-b",
                &bias_600k.display().to_string(),
                &sep_600k.display().to_string(),
                &bomb_out,
            ]
        )
        .0,
        1
    );
    // 500x500 spp=2 (500KB): read+contig=1MB <= 1MiB, then -t 256x256 tile write exceeds 1MiB at tiffcp.rs:518
    let sep_500k = td.child("sep_500k.tif");
    let bias_500k = td.child("bias_500k.tif");
    {
        let p250 = zlib_compress(&vec![0u8; 500 * 500], None).expect("z250");
        let ifd_end = 8 + 2 + 10 * 12 + 4u32;
        let off_tbl = ifd_end;
        let bc_tbl = off_tbl + 8;
        let data_off = bc_tbl + 8;
        let mut ex = Vec::new();
        ex.extend_from_slice(&data_off.to_le_bytes());
        ex.extend_from_slice(&data_off.to_le_bytes());
        ex.extend_from_slice(&(p250.len() as u32).to_le_bytes());
        ex.extend_from_slice(&(p250.len() as u32).to_le_bytes());
        ex.extend_from_slice(&p250);
        write_raw_classic_ifd(
            &sep_500k,
            &[
                (256, 4, 1, 500),
                (257, 4, 1, 500),
                (258, 3, 2, 8u32 | (8u32 << 16)),
                (259, 3, 1, 8),
                (262, 3, 1, 1),
                (273, 4, 2, off_tbl),
                (277, 3, 1, 2),
                (278, 4, 1, 500),
                (279, 4, 2, bc_tbl),
                (284, 3, 1, 2),
            ],
            0,
            &ex,
        );
        let p500 = zlib_compress(&vec![0u8; 500 * 500 * 2], None).expect("z500");
        write_raw_classic_ifd(
            &bias_500k,
            &[
                (256, 4, 1, 500),
                (257, 4, 1, 500),
                (258, 3, 2, 8u32 | (8u32 << 16)),
                (259, 3, 1, 8),
                (262, 3, 1, 1),
                (273, 4, 1, ifd_end),
                (277, 3, 1, 2),
                (278, 4, 1, 500),
                (279, 4, 1, p500.len() as u32),
                (284, 3, 1, 1),
            ],
            0,
            &p500,
        );
    }
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-m",
                "1",
                "-p",
                "contig",
                "-t",
                "-w",
                "256",
                "-l",
                "256",
                "-b",
                &bias_500k.display().to_string(),
                &sep_500k.display().to_string(),
                &bomb_out,
            ]
        )
        .0,
        1
    );
}
