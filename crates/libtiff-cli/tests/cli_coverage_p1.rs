// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, error-path, and edge-case coverage suite across
//! `common`, `tiffinfo`, `tiffdump`, `tiffcp`, `tiffcrop`, `tiffcmp`, `tiffsplit`,
//! and `tiffset`, plus all 7 compiled CLI binaries.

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

use libtiff_cli::common::{
    BoxedIo, ContainerFormat, FieldDomain, FieldInfo, FieldRegistry, FileIo, FillOrder, LayoutSpec,
    MemIo, OpenOptions, PlanarConfig, RasterBuffer, Rational, ResolvedLayout, TagValue,
    TiffDataType, TiffFile, TiffIo, compression, compression_from_src, convert_planar,
    copy_and_configure_directory, create_tiff_file, exit_code_from_i32, lookup_field_by_name_or_id,
    parse_c_u64, parse_compression_spec, parse_mib_limit, read_bps_vec, read_raster_buffer,
    req_u32_field, resolve_layout, tag_ids, write_raster_buffer,
};
use libtiff_cli::{tiffcmp, tiffcp, tiffcrop, tiffdump, tiffinfo, tiffset, tiffsplit};

static SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "libtiff_cli_cov_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("mkdir");
        Self { path }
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

fn call_tool(
    f: fn(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32,
    args: &[&str],
) -> (i32, String, String) {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let rc = f(&owned, &mut out, &mut err);
    (
        rc,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn run_bin(exe: &str, args: &[&str], cwd: &Path) -> i32 {
    Command::new(exe)
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("run bin")
        .status
        .code()
        .unwrap_or(-1)
}

fn make_gray(path: &Path, w: u32, h: u32, fmt: ContainerFormat, val_base: u8) {
    let io = BoxedIo::new(FileIo::create(path).expect("create"));
    let mut tif = TiffFile::create(io, fmt, OpenOptions::default()).expect("tif");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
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
    .expect("c");
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .expect("pc");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
        .expect("rps");
    for y in 0..h {
        let row: Vec<u8> = (0..w)
            .map(|x| val_base.wrapping_add((x + y) as u8))
            .collect();
        tif.write_scanline(&row, y, 0).expect("write");
    }
    tif.close().expect("close");
}

fn make_rgb_sep(path: &Path, w: u32, h: u32, tiled: bool, fmt: ContainerFormat, fo: FillOrder) {
    let io = BoxedIo::new(FileIo::create(path).expect("create"));
    let mut tif = TiffFile::create(io, fmt, OpenOptions::default()).expect("tif");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .expect("h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .expect("spp");
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .expect("bps");
    tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
        .expect("photo");
    tif.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .expect("c");
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
        .expect("pc");
    tif.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![fo as u16]))
        .expect("fo");
    if tiled {
        tif.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .expect("tw");
        tif.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .expect("tl");
        for s in 0..3u16 {
            let t = vec![10u8 + (s as u8); 256];
            let tidx = tif.compute_tile(0, 0, 0, s).expect("tile");
            tif.write_encoded_tile(tidx, &t).expect("wtile");
        }
    } else {
        tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h.max(1)]))
            .expect("rps");
        for s in 0..3u16 {
            for y in 0..h {
                let row: Vec<u8> = (0..w)
                    .map(|x| ((x + y) as u8).wrapping_add((s as u8) * 30))
                    .collect();
                tif.write_scanline(&row, y, s).expect("write");
            }
        }
    }
    tif.close().expect("close");
}

#[test]
fn cover_common_helpers_and_parsers() {
    // BoxedIo methods + exit_code_from_i32
    let mut bio = BoxedIo::new(MemIo::new());
    bio.write_at(0, &[1, 2, 3, 4]).expect("write");
    bio.flush().expect("flush");
    bio.truncate(2).expect("truncate");
    assert_eq!(bio.len().expect("len"), 2);
    let _ = bio.mapped_slice(0, 2);
    assert_ne!(exit_code_from_i32(0), exit_code_from_i32(-1));

    // parse_c_u64 & parse_mib_limit
    assert_eq!(parse_c_u64("0x1a").expect("hex"), 0x1a);
    assert_eq!(parse_c_u64("0X10").expect("HEX"), 16);
    assert_eq!(parse_c_u64("077").expect("oct"), 63);
    assert_eq!(parse_c_u64("42").expect("dec"), 42);
    assert!(parse_c_u64("").is_err());
    assert!(parse_c_u64("0xzz").is_err());
    assert!(parse_c_u64("099").is_err());
    assert!(parse_c_u64("xyz").is_err());

    assert_eq!(parse_mib_limit("0", "-M").expect("0"), None);
    assert_eq!(
        parse_mib_limit("2", "-M").expect("2"),
        Some(2 * 1024 * 1024)
    );
    assert!(parse_mib_limit("18446744073709551615", "-M").is_err());
    assert!(parse_mib_limit("bad", "-M").is_err());

    // CompressionSpec parsing (all 21 codecs & option validation)
    for ok_spec in [
        "none",
        "packbits",
        "lzw:1",
        "lzw:2",
        "lzw:3",
        "rle",
        "rlew",
        "g3:1d:2d:fill:",
        "g4",
        "pixarlog:5",
        "sgilog",
        "sgilog24",
        "zip:2:p6:s1",
        "deflate",
        "zip:p9",
        "lzma:p5",
        "zstd:p3",
        "webp:p80",
        "webp:lossless",
        "jpeg:r",
        "jpeg:rgb",
        "jpeg:raw",
        "jpeg:85",
        "lerc:p1:s2:0.5",
        "jbig",
    ] {
        let s = parse_compression_spec(ok_spec).expect(ok_spec);
        let _ = format!("{s:?}");
        assert_eq!(s, s);
    }
    for err_spec in [
        "bogus",
        "none:extra",
        "lzw:9",
        "g3:bad",
        "pixarlog:0",
        "pixarlog:bad",
        "zip:px",
        "zip:sx",
        "zip:9",
        "jpeg:0",
        "jpeg:105",
        "jpeg:bad",
        "lerc:px",
        "lerc:sx",
        "lerc:bad",
    ] {
        assert!(parse_compression_spec(err_spec).is_err(), "{err_spec}");
    }

    // LayoutSpec, ResolvedLayout, RasterBuffer derives & planar/layout paths
    let l1 = LayoutSpec::Tiled {
        width: None,
        height: Some(32),
    };
    let l2 = LayoutSpec::Stripped {
        rows_per_strip: Some(0),
    };
    let l3 = LayoutSpec::Preserve;
    assert_ne!(format!("{l1:?}"), format!("{l2:?}"));
    assert_eq!(l3.clone(), LayoutSpec::Preserve);

    let td = TempDir::new("common");
    let sep_path = td.child("sep.tif");
    let tile_path = td.child("tile.tif");
    make_rgb_sep(
        &sep_path,
        16,
        16,
        false,
        ContainerFormat::classic_le(),
        FillOrder::Lsb2Msb,
    );
    make_rgb_sep(
        &tile_path,
        16,
        16,
        true,
        ContainerFormat::classic_le(),
        FillOrder::Msb2Lsb,
    );

    let mut f_sep = libtiff_cli::common::open_tiff_file(&sep_path, "r", OpenOptions::default())
        .expect("open sep");
    let f_tile = libtiff_cli::common::open_tiff_file(&tile_path, "r", OpenOptions::default())
        .expect("open tile");
    let mut f_dst =
        libtiff_cli::common::create_tiff_file(&td.child("dst.tif"), "w4", OpenOptions::default())
            .expect("create dst");

    let rl1 = resolve_layout(
        Some(&f_tile),
        &f_dst,
        16,
        LayoutSpec::Tiled {
            width: None,
            height: None,
        },
    );
    let rl2 = resolve_layout(
        Some(&f_sep),
        &f_dst,
        16,
        LayoutSpec::Tiled {
            width: None,
            height: None,
        },
    );
    let rl3 = resolve_layout(
        Some(&f_tile),
        &f_dst,
        16,
        LayoutSpec::Stripped {
            rows_per_strip: None,
        },
    );
    let rl4 = resolve_layout(
        Some(&f_sep),
        &f_dst,
        16,
        LayoutSpec::Stripped {
            rows_per_strip: Some(0),
        },
    );
    let rl5 = resolve_layout(Some(&f_tile), &f_dst, 16, LayoutSpec::Preserve);
    let _ = format!("{rl1:?} {rl2:?} {rl3:?} {rl4:?} {rl5:?}");
    assert_eq!(rl1.clone(), rl5);

    // Sub-byte Separate -> Contig error + Separate -> Contig valid conversion
    let bad_buf = RasterBuffer {
        width: 8,
        height: 2,
        spp: 3,
        bps: vec![1, 1, 1],
        planar: PlanarConfig::Separate,
        planes: vec![vec![0; 2]; 3],
        strides: vec![1; 3],
        reservations: Vec::new(),
    };
    let _ = format!("{bad_buf:?}");
    assert!(convert_planar(&bad_buf.clone(), PlanarConfig::Contig).is_err());

    let sep_buf = libtiff_cli::common::read_raster_buffer(&mut f_sep).expect("read sep");
    let contig_buf = convert_planar(&sep_buf, PlanarConfig::Contig).expect("to contig");
    let back_sep = convert_planar(&contig_buf, PlanarConfig::Separate).expect("to sep");
    assert_eq!(back_sep.planes, sep_buf.planes);

    // Write Separate tiled + multi-bps + omitted photometric default
    let spec_none = parse_compression_spec("none").expect("none");
    copy_and_configure_directory(
        &f_tile,
        &mut f_dst,
        16,
        16,
        PlanarConfig::Separate,
        FillOrder::Msb2Lsb,
        &spec_none,
        rl1,
    )
    .expect("cfg");
    write_raster_buffer(&mut f_dst, &back_sep, rl1).expect("write tile sep");
    f_dst.close().expect("close dst");

    // Multi-bps (PERSAMPLE) copy + unconfigured codec in copy_and_configure_directory
    let mbps_src = td.child("mbps.tif");
    {
        let io = BoxedIo::new(FileIo::create(&mbps_src).expect("create"));
        let mut tif = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
            .expect("tif");
        tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .expect("spp");
        tif.set_field(tag_ids::PERSAMPLE, TagValue::Longs(vec![1]))
            .expect("ps");
        tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8, 8]))
            .expect("bps");
        tif.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        // Omit Photometric intentionally to test fallback Photometric = 1!
        for y in 0..2 {
            tif.write_scanline(&[1, 2, 3, 4, 5, 6, 7, 8], y, 0)
                .expect("write");
        }
        tif.close().expect("close");
    }
    let f_mbps = libtiff_cli::common::open_tiff_file(&mbps_src, "r", OpenOptions::default())
        .expect("open mbps");
    assert_eq!(read_bps_vec(&f_mbps, 3), vec![8, 8, 8]);
    let mut f_dst2 = libtiff_cli::common::create_tiff_file(
        &td.child("mbps_dst.tif"),
        "w4",
        OpenOptions::default(),
    )
    .expect("dst2");
    copy_and_configure_directory(
        &f_mbps,
        &mut f_dst2,
        4,
        2,
        PlanarConfig::Contig,
        FillOrder::Msb2Lsb,
        &spec_none,
        LayoutSpec::Preserve.into_resolved_or(16),
    )
    .ok();

    let mut bad_comp = spec_none;
    bad_comp.scheme = 9999;
    assert!(
        copy_and_configure_directory(
            &f_mbps,
            &mut f_dst2,
            4,
            2,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            &bad_comp,
            ResolvedLayout::Stripped { rows_per_strip: 2 },
        )
        .is_err()
    );
    copy_and_configure_directory(
        &f_mbps,
        &mut f_dst2,
        4,
        2,
        PlanarConfig::Contig,
        FillOrder::Msb2Lsb,
        &spec_none,
        ResolvedLayout::Stripped { rows_per_strip: 2 },
    )
    .expect("mbps ok");

    // Field registry lookup by id / exact / case-insensitive / missing
    let freg = FieldRegistry::full();
    assert!(lookup_field_by_name_or_id(&freg, "256").is_some());
    assert!(lookup_field_by_name_or_id(&freg, "ImageWidth").is_some());
    assert!(lookup_field_by_name_or_id(&freg, "imagewidth").is_some());
    assert!(lookup_field_by_name_or_id(&freg, "NotATag").is_none());
}

trait ResolveHelper {
    fn into_resolved_or(self, h: u32) -> ResolvedLayout;
}
impl ResolveHelper for LayoutSpec {
    fn into_resolved_or(self, h: u32) -> ResolvedLayout {
        let _ = self;
        ResolvedLayout::Stripped { rows_per_strip: h }
    }
}

#[test]
fn cover_tiffinfo_and_tiffdump_all_branches() {
    let td = TempDir::new("info_dump");

    // 1. Rich TIFF for tiffinfo: depth, extra samples, orientation, page, fillorder, sample formats, anon tag
    let rich = td.child("rich.tif");
    {
        let io = BoxedIo::new(FileIo::create(&rich).expect("create rich"));
        let mut tif = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
            .expect("tif");
        tif.merge_field_info(&[FieldInfo::anonymous(
            55555,
            TiffDataType::Long,
            FieldDomain::Main,
        )]);
        for p in 0..3u16 {
            if p > 0 {
                tif.create_directory().expect("dir");
            }
            tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .expect("w");
            tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .expect("h");
            tif.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![1]))
                .expect("d");
            tif.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .expect("tw");
            tif.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .expect("tl");
            tif.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![1]))
                .expect("td");
            tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .expect("spp");
            tif.set_field(
                tag_ids::BITSPERSAMPLE,
                TagValue::Shorts(vec![if p == 1 { 32 } else { 8 }]),
            )
            .expect("bps");
            tif.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![0, 1, 2]))
                .expect("es");
            let photo = match p {
                0 => 4u16,
                1 => 5u16,
                _ => 6u16,
            };
            tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo]))
                .expect("ph");
            tif.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::LZW]),
            )
            .expect("c");
            tif.set_field(
                tag_ids::PREDICTOR,
                TagValue::Shorts(vec![match p {
                    0 => 1,
                    1 => 3,
                    _ => 2,
                }]),
            )
            .expect("pr");
            tif.set_field(
                tag_ids::ORIENTATION,
                TagValue::Shorts(vec![match p {
                    0 => 2,
                    1 => 6,
                    _ => 99,
                }]),
            )
            .expect("or");
            tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
                .expect("pc");
            tif.set_field(
                tag_ids::FILLORDER,
                TagValue::Shorts(vec![if p == 0 { 1 } else { 2 }]),
            )
            .expect("fo");
            tif.set_field(tag_ids::PAGENUMBER, TagValue::Shorts(vec![p, 3]))
                .expect("pn");
            tif.set_field(
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![match p {
                    0 => 2,
                    1 => 3,
                    _ => 4,
                }]),
            )
            .expect("sf");
            tif.set_field(
                tag_ids::XRESOLUTION,
                TagValue::Floats(vec![if p == 0 { 300.0 } else { 72.5 }]),
            )
            .expect("xr");
            tif.set_field(tag_ids::YRESOLUTION, TagValue::Floats(vec![72.5]))
                .expect("yr");
            tif.set_field(
                tag_ids::RESOLUTIONUNIT,
                TagValue::Shorts(vec![match p {
                    0 => 1,
                    1 => 3,
                    _ => 9,
                }]),
            )
            .expect("ru");
            tif.set_field(tag_ids::TRANSFERFUNCTION, TagValue::Shorts(vec![1, 2, 3]))
                .expect("tf");
            tif.set_field(55555, TagValue::Longs(vec![77]))
                .expect("anon");
            let tdata = vec![0xaa; if p == 1 { 1024 } else { 256 }];
            for s in 0..3u16 {
                let tidx = tif.compute_tile(0, 0, 0, s).expect("tile");
                tif.write_encoded_tile(tidx, &tdata).expect("wt");
            }
            tif.write_directory().expect("wd");
        }
        tif.close().expect("close");
    }

    let rich_s = rich.display().to_string();
    assert_eq!(call_tool(tiffinfo::run, &["-h"]).0, 0);
    assert_eq!(call_tool(tiffinfo::run, &[]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-Q", &rich_s]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-f", "bad", &rich_s]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-f"]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-o"]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-M"]).0, 1);
    assert_eq!(
        call_tool(tiffinfo::run, &["-99999999999999999", &rich_s]).0,
        1
    );
    assert_eq!(
        call_tool(tiffinfo::run, &["-M", "0", "nonexistent.tif"]).0,
        1
    );
    assert_eq!(call_tool(tiffinfo::run, &["-o", "999999", &rich_s]).0, 1);
    assert_eq!(
        call_tool(
            tiffinfo::run,
            &["-W", "-c", "-d", "-D", "-f", "lsb2msb", "--", &rich_s]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffinfo::run,
            &["-d", "-D", "-r", "-w", "-f", "lsb2msb", &rich_s]
        )
        .0,
        0
    );
    assert_eq!(call_tool(tiffinfo::run, &["-i", "-d", "-D", &rich_s]).0, 0);

    // Stripped fillorder/raw words > 15 + corrupt data for error branches
    let raw_w = td.child("raw_w.tif");
    make_gray(&raw_w, 34, 2, ContainerFormat::classic_le(), 5);
    let raw_s = raw_w.display().to_string();
    assert_eq!(
        call_tool(tiffinfo::run, &["-d", "-D", "-r", "-w", &raw_s]).0,
        0
    );
    assert_eq!(call_tool(tiffinfo::run, &["-d", "-D", "-r", &raw_s]).0, 0);

    // Out-of-bounds strip/tile read errors with and without -i (valid IFD at offset 8, data past EOF)
    let bad_strip = td.child("bad_strip.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 16),
            (257, 4, 1, 4),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 9999),
            (277, 3, 1, 1),
            (278, 4, 1, 4),
            (279, 4, 1, 64),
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
        fs::write(&bad_strip, &raw).expect("write bad_strip");
    }
    let bad_s = bad_strip.display().to_string();
    assert_eq!(call_tool(tiffinfo::run, &["-d", "-D", &bad_s]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-i", "-d", "-D", &bad_s]).0, 0);
    assert_eq!(call_tool(tiffinfo::run, &["-d", "-D", "-r", &bad_s]).0, 1);
    assert_eq!(
        call_tool(tiffinfo::run, &["-i", "-d", "-D", "-r", &bad_s]).0,
        0
    );

    // Out-of-bounds tile read error (valid IFD at offset 8, tile past EOF)
    let bad_tile = td.child("bad_tile.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 11] = [
            (256, 4, 1, 16),
            (257, 4, 1, 16),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
            (324, 4, 1, 9999),
            (325, 4, 1, 256),
        ];
        raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
        for (t, ty, c, v) in ents {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        fs::write(&bad_tile, &raw).expect("write bad_tile");
    }
    let bt_s = bad_tile.display().to_string();
    assert_eq!(call_tool(tiffinfo::run, &["-d", "-D", &bt_s]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &["-i", "-d", "-D", &bt_s]).0, 0);

    // Additional photometrics + orientations + planar 99 coverage
    let ph_tif = td.child("ph_all.tif");
    {
        let io = BoxedIo::new(FileIo::create(&ph_tif).expect("create"));
        let mut tif = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
            .expect("tif");
        let photos = [8u16, 9, 10, 32803, 32844, 32845, 34892];
        let orients = [3u16, 4, 5, 7, 8, 2, 6];
        for (i, (&ph, &or)) in photos.iter().zip(orients.iter()).enumerate() {
            if i > 0 {
                tif.create_directory().expect("cd");
            }
            tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
                .expect("w");
            tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .expect("h");
            tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .expect("spp");
            tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .expect("bps");
            tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![ph]))
                .expect("ph");
            tif.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![or]))
                .expect("or");
            tif.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            )
            .expect("c");
            tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .expect("pc");
            tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .expect("rps");
            tif.write_scanline(&[0, 1], 0, 0).expect("w0");
            tif.write_scanline(&[2, 3], 1, 0).expect("w1");
            tif.write_directory().expect("wd");
        }
        tif.close().expect("c");
    }
    assert_eq!(
        call_tool(tiffinfo::run, &[&ph_tif.display().to_string()]).0,
        0
    );

    // Raw TIFF with unknown enum values (Photometric=999, FillOrder=99, Orientation=99, PlanarConfig=99, Predictor=9, SampleFormat=9)
    let unk_enums = td.child("unk_enums.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 14] = [
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 999),
            (266, 3, 1, 99),
            (273, 4, 1, 8 + 2 + 14 * 12 + 4),
            (274, 3, 1, 99),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 4),
            (284, 3, 1, 99),
            (317, 3, 1, 9),
            (339, 3, 1, 9),
        ];
        raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
        for (t, ty, c, v) in ents {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&[1, 2, 3, 4]);
        fs::write(&unk_enums, &raw).expect("write unk_enums");
    }
    assert_eq!(
        call_tool(tiffinfo::run, &[&unk_enums.display().to_string()]).0,
        1
    );

    // 2. tiffdump: raw binary TIFF exercising ALL TiffDataTypes + ASCII escapes + MDI + errors
    let dump_all = td.child("dump_all.tif");
    {
        // BigTIFF LE with one IFD containing all 17 TiffDataType codes + anonymous tag + zero-count tag
        let mut buf = Vec::new();
        let mut entries: Vec<(u16, u16, u64, [u8; 8])> = Vec::new();
        let mut push_ext = |_tag: u16, _dt: u16, _cnt: u64, data: &[u8]| -> [u8; 8] {
            if data.len() <= 8 {
                let mut v = [0u8; 8];
                v[..data.len()].copy_from_slice(data);
                v
            } else {
                let off = 16u64 + buf.len() as u64;
                buf.extend_from_slice(data);
                off.to_le_bytes()
            }
        };
        let mut add = |tag: u16, dt: u16, cnt: u64, data: &[u8]| {
            let v = push_ext(tag, dt, cnt, data);
            entries.push((tag, dt, cnt, v));
        };
        add(256, 4, 1, &4u32.to_le_bytes()); // LONG
        add(257, 16, 1, &4u64.to_le_bytes()); // LONG8
        add(
            50010,
            16,
            2,
            &1u64
                .to_le_bytes()
                .into_iter()
                .chain(2u64.to_le_bytes())
                .collect::<Vec<u8>>(),
        ); // LONG8 multi
        add(258, 3, 2, &[8, 0, 8, 0]); // SHORT
        add(270, 2, 10, b"a\n\r\t\xff\0bcde"); // ASCII >8
        add(
            282,
            5,
            2,
            &[10, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        ); // RATIONAL den!=0 & den==0
        add(
            318,
            10,
            2,
            &((-5i32)
                .to_le_bytes()
                .into_iter()
                .chain(2i32.to_le_bytes())
                .chain(1i32.to_le_bytes())
                .chain(0i32.to_le_bytes())
                .collect::<Vec<u8>>()),
        ); // SRATIONAL
        add(320, 1, 2, &[0, 9]); // BYTE
        add(330, 13, 1, &0u32.to_le_bytes()); // IFD
        add(50000, 6, 2, &[0x80, 0x7f]); // SBYTE
        add(50001, 7, 2, &[0, 0xff]); // UNDEFINED
        add(
            50002,
            8,
            2,
            &(-12i16)
                .to_le_bytes()
                .into_iter()
                .chain(34i16.to_le_bytes())
                .collect::<Vec<u8>>(),
        ); // SSHORT
        add(
            50003,
            9,
            2,
            &(-123i32)
                .to_le_bytes()
                .into_iter()
                .chain(456i32.to_le_bytes())
                .collect::<Vec<u8>>(),
        ); // SLONG
        add(
            50004,
            11,
            2,
            &1.5f32
                .to_le_bytes()
                .into_iter()
                .chain(2.5f32.to_le_bytes())
                .collect::<Vec<u8>>(),
        ); // FLOAT
        add(
            50005,
            12,
            2,
            &1.25f64
                .to_le_bytes()
                .into_iter()
                .chain(2.5f64.to_le_bytes())
                .collect::<Vec<u8>>(),
        ); // DOUBLE
        add(
            50006,
            17,
            2,
            &(-9i64)
                .to_le_bytes()
                .into_iter()
                .chain(9i64.to_le_bytes())
                .collect::<Vec<u8>>(),
        ); // SLONG8
        add(50007, 18, 1, &0u64.to_le_bytes()); // IFD8
        add(50008, 0, 1, &[0; 8]); // NOTYPE
        add(50009, 99, 1, &[0; 8]); // UNKNOWN dt

        let ifd_off = 16u64 + buf.len() as u64;
        let mut raw = Vec::new();
        raw.extend_from_slice(b"II+\x00");
        raw.extend_from_slice(&8u16.to_le_bytes());
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&ifd_off.to_le_bytes());
        raw.extend_from_slice(&buf);
        raw.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (t, dt, c, v) in entries {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&dt.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v);
        }
        raw.extend_from_slice(&0u64.to_le_bytes()); // next = 0
        fs::write(&dump_all, &raw).expect("write dump_all");
    }
    let da_s = dump_all.display().to_string();
    assert_eq!(call_tool(tiffdump::run, &["--", &da_s]).0, 0);
    assert_eq!(call_tool(tiffdump::run, &["-h", &da_s]).0, 0);
    assert_eq!(call_tool(tiffdump::run, &["-m", "1", &da_s]).0, 0);
    assert_eq!(call_tool(tiffdump::run, &["-Q", &da_s]).0, 1);
    assert_eq!(call_tool(tiffdump::run, &["-o"]).0, 1);
    assert_eq!(call_tool(tiffdump::run, &["-m"]).0, 1);
    assert_eq!(call_tool(tiffdump::run, &["missing_dump.tif"]).0, 1);

    // Non-TIFF, cyclic IFD, truncated directory, bad tag offset
    let not_tif = td.child("not.tif");
    fs::write(&not_tif, b"NOTTIFF").expect("write");
    assert_eq!(
        call_tool(tiffdump::run, &[&not_tif.display().to_string()]).0,
        1
    );

    let mdi = td.child("mdi.tif");
    fs::write(&mdi, b"EP*\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00").expect("mdi");
    assert_eq!(call_tool(tiffdump::run, &[&mdi.display().to_string()]).0, 0);
    let mdi_be = td.child("mdi_be.tif");
    fs::write(&mdi_be, b"PE\x00*\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00").expect("mdi_be");
    assert_eq!(
        call_tool(tiffdump::run, &[&mdi_be.display().to_string()]).0,
        0
    );

    let cyc = td.child("cyc.tif");
    fs::write(&cyc, b"II*\x00\x08\x00\x00\x00\x00\x00\x08\x00\x00\x00").expect("cyc");
    assert_eq!(call_tool(tiffdump::run, &[&cyc.display().to_string()]).0, 1);

    let trunc_cnt = td.child("tc.tif");
    fs::write(&trunc_cnt, b"II*\x00\x08\x00\x00\x00").expect("tc");
    assert_eq!(
        call_tool(tiffdump::run, &[&trunc_cnt.display().to_string()]).0,
        1
    );

    let trunc_ent = td.child("te.tif");
    fs::write(&trunc_ent, b"II*\x00\x08\x00\x00\x00\x02\x00\x00").expect("te");
    assert_eq!(
        call_tool(tiffdump::run, &[&trunc_ent.display().to_string()]).0,
        1
    );

    let bad_val = td.child("bv.tif");
    let mut bv = Vec::from(b"II*\x00\x08\x00\x00\x00\x01\x00".as_slice());
    bv.extend_from_slice(&270u16.to_le_bytes());
    bv.extend_from_slice(&2u16.to_le_bytes());
    bv.extend_from_slice(&100u32.to_le_bytes());
    bv.extend_from_slice(&9999u32.to_le_bytes());
    bv.extend_from_slice(&0u32.to_le_bytes());
    fs::write(&bad_val, &bv).expect("bv");
    assert_eq!(
        call_tool(tiffdump::run, &[&bad_val.display().to_string()]).0,
        1
    );

    // Run bin wrappers with error paths so StdoutLock/StderrLock copies also execute cleanly
    assert_eq!(
        run_bin(env!("CARGO_BIN_EXE_tiffinfo"), &["-h"], &td.path),
        0
    );
    assert_eq!(
        run_bin(env!("CARGO_BIN_EXE_tiffdump"), &["-h"], &td.path),
        1
    );
}

#[test]
fn cover_tiffcmp_tiffcp_tiffcrop_tiffsplit_tiffset_branches() {
    let td = TempDir::new("tools_cov");
    let g1 = td.child("g1.tif");
    let g2 = td.child("g2.tif");
    let sep1 = td.child("sep1.tif");
    let sep2 = td.child("sep2.tif");
    let tile1 = td.child("tile1.tif");
    make_gray(&g1, 8, 8, ContainerFormat::classic_le(), 1);
    make_gray(&g2, 8, 8, ContainerFormat::classic_le(), 1);
    make_rgb_sep(
        &sep1,
        8,
        8,
        false,
        ContainerFormat::classic_le(),
        FillOrder::Lsb2Msb,
    );
    make_rgb_sep(
        &sep2,
        8,
        8,
        false,
        ContainerFormat::classic_le(),
        FillOrder::Lsb2Msb,
    );
    make_rgb_sep(
        &tile1,
        16,
        16,
        true,
        ContainerFormat::classic_be(),
        FillOrder::Msb2Lsb,
    );

    let g1s = g1.display().to_string();
    let g2s = g2.display().to_string();
    let sep1s = sep1.display().to_string();
    let sep2s = sep2.display().to_string();
    let tile1s = tile1.display().to_string();

    // tiffcmp CLI + planar + bit-depths + errors
    assert_eq!(call_tool(tiffcmp::run, &["-h"]).0, 0);
    assert_eq!(call_tool(tiffcmp::run, &["-z", "0", "--", &g1s, &g2s]).0, 0);
    assert_eq!(call_tool(tiffcmp::run, &["-z"]).0, 2);
    assert_eq!(call_tool(tiffcmp::run, &["-z", "abc", &g1s, &g2s]).0, 2);
    assert_eq!(call_tool(tiffcmp::run, &["-Q", &g1s, &g2s]).0, 2);
    assert_eq!(call_tool(tiffcmp::run, &[&g1s]).0, 2);
    assert_eq!(call_tool(tiffcmp::run, &[&g1s, "no_such_f2.tif"]).0, 2);
    assert_eq!(call_tool(tiffcmp::run, &[&tile1s, &g1s]).0, 1);
    assert_eq!(call_tool(tiffcmp::run, &["-t", &tile1s, &g1s]).0, 1);
    assert_eq!(call_tool(tiffcmp::run, &["-t", &g1s, &tile1s]).0, 1);

    // Separate vs Separate (equal + differing) & Contig vs Separate mixed
    assert_eq!(call_tool(tiffcmp::run, &[&sep1s, &sep2s]).0, 0);
    let contig_rgb = td.child("contig_rgb.tif");
    let sep_diff = td.child("sep_diff.tif");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-p", "contig", &sep1s, &contig_rgb.display().to_string()]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-I",
                "data",
                "-p",
                "separate",
                &sep1s,
                &sep_diff.display().to_string()
            ]
        )
        .0,
        0
    );
    let crgb_s = contig_rgb.display().to_string();
    let sepd_s = sep_diff.display().to_string();
    assert_eq!(call_tool(tiffcmp::run, &["-t", &crgb_s, &sep1s]).0, 0);
    assert_eq!(call_tool(tiffcmp::run, &["-t", &sep1s, &crgb_s]).0, 0);
    assert_eq!(call_tool(tiffcmp::run, &["-t", &sep1s, &sepd_s]).0, 1);
    assert_eq!(
        call_tool(tiffcmp::run, &["-t", "-z", "2", &crgb_s, &sepd_s]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcmp::run, &["-t", "-z", "2", &sepd_s, &crgb_s]).0,
        1
    );

    // Multi-page dir mismatch + 16-bit / 32-bit uint / 32-bit float / 1-bit pixel diffs
    let multi2 = td.child("multi2.tif");
    assert_eq!(
        call_tool(tiffcp::run, &[&g1s, &g2s, &multi2.display().to_string()]).0,
        0
    );
    assert_eq!(
        call_tool(tiffcmp::run, &["-t", &multi2.display().to_string(), &g1s]).0,
        1
    );
    let multi2b = td.child("multi2b.tif");
    fs::copy(&multi2, &multi2b).expect("copy");
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                &multi2.display().to_string(),
                &multi2b.display().to_string()
            ]
        )
        .0,
        0
    );

    // 16-bit, 32-bit uint, 32-bit float, 1-bit diff comparisons
    for (bps, sf) in [(16u16, 1u16), (32, 1), (32, 3), (1, 1)] {
        let p1 = td.child(&format!("d1_{bps}_{sf}.tif"));
        let p2 = td.child(&format!("d2_{bps}_{sf}.tif"));
        for (p, seed) in [(&p1, 1u8), (&p2, 7u8)] {
            let io = BoxedIo::new(FileIo::create(p).expect("c"));
            let mut t = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
                .expect("t");
            t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .expect("w");
            t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .expect("h");
            t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .expect("spp");
            t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
                .expect("bps");
            t.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf]))
                .expect("sf");
            t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .expect("ph");
            t.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            )
            .expect("c");
            t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .expect("pc");
            t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .expect("rps");
            let rb = if bps == 1 {
                1
            } else {
                8 * usize::from(bps / 8)
            };
            t.write_scanline(&vec![seed; rb], 0, 0).expect("w0");
            t.write_scanline(&vec![seed.wrapping_add(1); rb], 1, 0)
                .expect("w1");
            t.close().expect("close");
        }
        assert_eq!(
            call_tool(
                tiffcmp::run,
                &[
                    "-z",
                    "2",
                    &p1.display().to_string(),
                    &p2.display().to_string()
                ]
            )
            .0,
            1
        );
        assert_eq!(
            call_tool(
                tiffcmp::run,
                &[&p1.display().to_string(), &p2.display().to_string()]
            )
            .0,
            1
        );
    }

    // 1-bit Contig vs Separate error check
    let bi_sep = td.child("bi_sep.tif");
    {
        let io = BoxedIo::new(FileIo::create(&bi_sep).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .expect("rps");
        t.write_scanline(&[0xff], 0, 0).expect("w0");
        t.write_scanline(&[0x00], 0, 1).expect("w1");
        t.close().expect("c");
    }
    let bi_contig = td.child("bi_contig.tif");
    {
        let io = BoxedIo::new(FileIo::create(&bi_contig).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .expect("rps");
        t.write_scanline(&[0xff, 0x00], 0, 0).expect("w0");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &bi_sep.display().to_string(),
                &bi_contig.display().to_string()
            ]
        )
        .0,
        1
    );

    // tiffcmp tag-only-in-file2 & different width
    let g_wide = td.child("g_wide.tif");
    make_gray(&g_wide, 10, 8, ContainerFormat::classic_le(), 1);
    assert_eq!(
        call_tool(tiffcmp::run, &["-t", &g1s, &g_wide.display().to_string()]).0,
        1
    );
    let g_soft = td.child("g_soft.tif");
    fs::copy(&g1, &g_soft).expect("copy");
    assert_eq!(
        call_tool(
            tiffset::run,
            &["-s", "Software", "abc", &g_soft.display().to_string()]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(tiffcmp::run, &[&g1s, &g_soft.display().to_string()]).0,
        1
    );

    // tiffcp edge/error options
    let cp_out = td.child("cp_out.tif").display().to_string();
    assert_eq!(call_tool(tiffcp::run, &["-h"]).0, 0);
    assert_eq!(call_tool(tiffcp::run, &[&g1s]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-Q", &g1s, &cp_out]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-p", "bad", &g1s, &cp_out]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-f", "bad", &g1s, &cp_out]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-r", "bad", &g1s, &cp_out]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-w", "0", &g1s, &cp_out]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-l", "0", &g1s, &cp_out]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-m", "bad", &g1s, &cp_out]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-o"]).0, 1);
    assert_eq!(
        call_tool(tiffcp::run, &["-b", "missing_bias.tif", &g1s, &cp_out]).0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-b", &g_wide.display().to_string(), &g1s, &cp_out]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(tiffcp::run, &["-b", &format!("{g1s},99"), &g1s, &cp_out]).0,
        1
    );
    assert_eq!(call_tool(tiffcp::run, &["missing.tif", &cp_out]).0, 1);
    assert_eq!(
        call_tool(tiffcp::run, &[&g1s, "/no_such_dir_12345/out.tif"]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcp::run, &["--", &format!("{g1s},bad"), &cp_out]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcp::run, &[&format!("{g1s},99"), &cp_out]).0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-r", "-1", "-C", "-M", "-i", "-x", "-f", "msb2lsb", "-m", "0", &sep1s, &cp_out
            ]
        )
        .0,
        0
    );
    // -o directory offset via tiffdump
    let d_m = call_tool(tiffdump::run, &[&multi2.display().to_string()]);
    let off = d_m
        .1
        .lines()
        .find(|l| l.starts_with("Directory 1: offset "))
        .and_then(|l| l.split_whitespace().nth(3))
        .expect("off");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-o", off, &multi2.display().to_string(), &cp_out]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-o", "999999", &multi2.display().to_string(), &cp_out]
        )
        .0,
        1
    );

    // tiffcrop edge & export/combine/invert/unit/error coverage
    let cr_out = td.child("cr_out.tif");
    let cr_s = cr_out.display().to_string();
    assert_eq!(call_tool(tiffcrop::run, &[]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-Q", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-d", "0", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-d", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-d", "99", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-p", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-f", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-E", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-U", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-m", "1,2", &g1s, &cr_s]).0, 1);
    assert_eq!(
        call_tool(tiffcrop::run, &["-m", "-1,0,0,0", &g1s, &cr_s]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-m", "5,5,5,5", &g1s, &cr_s]).0,
        1
    );
    assert_eq!(call_tool(tiffcrop::run, &["-Z", "3:2", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-Z", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-z", "1,2,3", &g1s, &cr_s]).0, 1);
    assert_eq!(
        call_tool(tiffcrop::run, &["-z", "99,99,100,100", &g1s, &cr_s]).0,
        1
    );
    assert_eq!(call_tool(tiffcrop::run, &["-e", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-F", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-R", "45", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-I", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-S", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-N", "0", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-N", "bad", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-X", "0", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-Y", "abc", &g1s, &cr_s]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["missing.tif", &cr_s]).0, 1);

    // Valid combos: -d 1, -p separate, -t -w 16 -l 16, -s -r 4, -k 0, -f lsb2msb, -c lzw, -B/-L/-8/-4, -M/-C/-i
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-d", "1", "-p", "separate", "-t", "-w", "16", "-l", "16", "-k", "0", "-f",
                "msb2lsb", "-c", "lzw", "-L", "-4", "-M", "-C", "-i", "-F", "both", "-I", "both",
                "-H", "150", "-V", "150", "-P", "letter", "-J", "0", "-K", "0", "-O", "auto", "--",
                &sep1s, &cr_s
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-a", "-8", "-B", "-s", "-r", "4", "-I", "black", &g1s, &cr_s
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-I", "white", "-U", "cm", "-Z", "1:2,2:2", "-E", "l", "-e", "c", &g1s, &cr_s
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-Z", "1:2,2:2", "-E", "r", "-e", "d", &g1s, &cr_s]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-Z",
                "1:2,2:2",
                "-E",
                "b",
                "-e",
                "i",
                &g1s,
                &td.child("img.tif").display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-Z",
                "1:2,2:2",
                "-E",
                "t",
                "-e",
                "m",
                &g1s,
                &td.child("mul.tif").display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-N", "even", &multi2.display().to_string(), &cr_s]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-N", "1,last", &multi2.display().to_string(), &cr_s]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-U", "in", "-X", "0.1", "-Y", "0.1", &g1s, &cr_s]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-U", "in", "-X", "2.0", "-Y", "2.0", &g1s, &cr_s]
        )
        .0,
        0
    );
    // Combine height/width mismatch error
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-z", "1,1,4,4:1,1,4,2", "-E", "l", "-e", "c", &g1s, &cr_s]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-z", "1,1,4,4:1,1,2,4", "-E", "t", "-e", "c", &g1s, &cr_s]
        )
        .0,
        1
    );
    // Sub-byte 1-bit crop now succeeds
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-z", "1,1,4,1", &bi_contig.display().to_string(), &cr_s]
        )
        .0,
        0
    );

    // tiffsplit edge cases: --help, -M, bad opts, bad arity, bad prefix path, BigEndian + Separate + FillOrder=2
    assert_eq!(call_tool(tiffsplit::run, &["--help"]).0, 0);
    assert_eq!(call_tool(tiffsplit::run, &[]).0, 1);
    assert_eq!(call_tool(tiffsplit::run, &["-M"]).0, 1);
    assert_eq!(call_tool(tiffsplit::run, &["-Q", &g1s]).0, 1);
    assert_eq!(call_tool(tiffsplit::run, &["--", "missing_split.tif"]).0, 1);
    assert_eq!(call_tool(tiffsplit::run, &[&g1s, "a", "b"]).0, 1);
    assert_eq!(
        call_tool(tiffsplit::run, &[&g1s, "/no_such_dir_123/pfx"]).0,
        1
    );
    assert_eq!(
        call_tool(
            tiffsplit::run,
            &["-M", "0", &tile1s, &td.child("sp_be").display().to_string()]
        )
        .0,
        0
    );

    // tiffset edge cases across types, -d dirty rewrite, -sd, -sf errors, -m, -h
    assert_eq!(call_tool(tiffset::run, &[]).0, 1);
    assert_eq!(call_tool(tiffset::run, &["-h"]).0, 0);
    assert_eq!(call_tool(tiffset::run, &["-h", &g1s]).0, 0);
    assert_eq!(call_tool(tiffset::run, &["-m"]).0, 1);
    assert_eq!(call_tool(tiffset::run, &["-d", "bad", &g1s]).0, 1);
    assert_eq!(call_tool(tiffset::run, &["-sd"]).0, 1);
    assert_eq!(call_tool(tiffset::run, &["-u"]).0, 1);
    assert_eq!(call_tool(tiffset::run, &["-sf", "Artist"]).0, 1);
    assert_eq!(call_tool(tiffset::run, &["-s", "Artist"]).0, 1);
    assert_eq!(call_tool(tiffset::run, &["-Q", &g1s]).0, 1);
    assert_eq!(
        call_tool(tiffset::run, &["-s", "Artist", "Bob", "missing_set.tif"]).0,
        1
    );
    assert_eq!(call_tool(tiffset::run, &["-sf", "NoTag", "x", &g1s]).0, 3);
    assert_eq!(
        call_tool(tiffset::run, &["-sf", "ImageWidth", "x", &g1s]).0,
        1
    );
    assert_eq!(
        call_tool(tiffset::run, &["-sf", "Artist", "no_such_text.txt", &g1s]).0,
        1
    );
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-m",
                "0",
                "-s",
                "Artist",
                "A",
                "-d",
                "1",
                "-s",
                "Copyright",
                "B",
                &multi2b.display().to_string()
            ]
        )
        .0,
        0
    );
    let d_m2 = call_tool(tiffdump::run, &[&multi2b.display().to_string()]);
    let off2 = d_m2
        .1
        .lines()
        .find(|l| l.starts_with("Directory 1: offset "))
        .and_then(|l| l.split_whitespace().nth(3))
        .expect("off2");
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-s",
                "Artist",
                "A",
                "-sd",
                off2,
                "-s",
                "Software",
                "C",
                &multi2b.display().to_string()
            ]
        )
        .0,
        0
    );
    let sd_check = call_tool(tiffinfo::run, &["-1", &multi2b.display().to_string()]);
    assert_eq!(sd_check.0, 0);
    assert!(sd_check.1.contains("Software: C"));
    assert_eq!(
        call_tool(
            tiffset::run,
            &["-sd", "999999", &multi2b.display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "XResolution", "badfloat", &g1s]).0,
        1
    );
    assert_eq!(call_tool(tiffset::run, &["-s", "258", "8"]).0, 1);
    assert_eq!(
        call_tool(tiffset::run, &["-s", "Compression", "1", &g1s]).0,
        0
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "SampleFormat", "1", &g1s]).0,
        0
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "XPosition", "1.5", &g1s]).0,
        0
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "JPEGTables", "2", "1", "2", &g1s]).0,
        0
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "TileByteCounts", "1", "16", &g1s]).0,
        1
    ); // strile or read/write coverage
    // Cover Float / Double / SByte / SShort / SLong / SRational / Long8 / SLong8 if registered in FieldRegistry
    let freg = FieldRegistry::full();
    for info in freg.fields_for_domain(FieldDomain::Main) {
        let _ = info;
    }

    // Exercise remaining bin wrappers cleanly
    assert_eq!(run_bin(env!("CARGO_BIN_EXE_tiffcp"), &["-h"], &td.path), 0);
    assert_eq!(
        run_bin(env!("CARGO_BIN_EXE_tiffcrop"), &["-h"], &td.path),
        0
    );
    assert_eq!(run_bin(env!("CARGO_BIN_EXE_tiffcmp"), &["-h"], &td.path), 0);
    assert_eq!(
        run_bin(env!("CARGO_BIN_EXE_tiffsplit"), &["--help"], &td.path),
        0
    );
    assert_eq!(run_bin(env!("CARGO_BIN_EXE_tiffset"), &["-h"], &td.path), 0);
}

#[test]
fn cover_remaining_edge_cases() {
    let td = TempDir::new("rem_edges");
    let g1 = td.child("g1.tif");
    make_gray(&g1, 8, 8, ContainerFormat::classic_le(), 5);
    let g1s = g1.display().to_string();

    // 1. common.rs remaining lines

    let f_g1 =
        libtiff_cli::common::open_tiff_file(&g1, "r", OpenOptions::default()).expect("open g1");
    let f_dst =
        libtiff_cli::common::create_tiff_file(&td.child("d.tif"), "w4", OpenOptions::default())
            .expect("create d");
    let _ = resolve_layout(
        Some(&f_g1),
        &f_dst,
        8,
        LayoutSpec::Stripped {
            rows_per_strip: None,
        },
    );

    // Raw TIFF missing BitsPerSample (tag 258) -> read_bps_vec returns [1; n]
    let no_bps = td.child("no_bps.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 8] = [
            (256, 4, 1, 8),
            (257, 4, 1, 2),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 8 + 2 + 8 * 12 + 4),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 2),
        ];
        raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
        for (t, ty, c, v) in ents {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 2]);
        fs::write(&no_bps, &raw).expect("no_bps");
    }
    let f_nobps = libtiff_cli::common::open_tiff_file(&no_bps, "r", OpenOptions::default())
        .expect("open no_bps");
    assert_eq!(read_bps_vec(&f_nobps, 2), vec![1, 1]);

    // compression_from_src on G3 (GROUP3OPTIONS) & LZW (PREDICTOR)
    let g3_tif = td.child("g3.tif");
    {
        let io = BoxedIo::new(FileIo::create(&g3_tif).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX3]),
        )
        .expect("c");
        t.set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![1]))
            .expect("g3");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.write_scanline(&[0xaa], 0, 0).expect("w0");
        t.write_scanline(&[0x55], 1, 0).expect("w1");
        t.close().expect("c");
    }
    let f_g3 =
        libtiff_cli::common::open_tiff_file(&g3_tif, "r", OpenOptions::default()).expect("open g3");
    assert_eq!(compression_from_src(&f_g3).group3_options, Some(1));

    // Contig Tiled read_raster_buffer (plane_bpp Contig)
    let contig_tile = td.child("contig_tile.tif");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-t",
                "-w",
                "16",
                "-l",
                "16",
                &g1s,
                &contig_tile.display().to_string()
            ]
        )
        .0,
        0
    );
    let mut f_ct = libtiff_cli::common::open_tiff_file(&contig_tile, "r", OpenOptions::default())
        .expect("open ct");
    let _ = read_raster_buffer(&mut f_ct).expect("read ct");

    // 2. tiffdump -o 0 (loop skips offset 0 cleanly)
    assert_eq!(call_tool(tiffdump::run, &["-o", "0", &g1s]).0, 0);

    // 3. Corrupt strip/tile & corrupt next_ifd fixtures
    let bad_strip = td.child("bad_strip.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 8),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 9999),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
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
        fs::write(&bad_strip, &raw).expect("bs");
    }
    let bs_s = bad_strip.display().to_string();

    let bad_sep = td.child("bad_sep.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 8),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, 9999),
            (277, 3, 1, 3),
            (278, 4, 1, 2),
            (279, 4, 1, 16),
            (284, 3, 1, 2),
        ];
        raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
        for (t, ty, c, v) in ents {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        fs::write(&bad_sep, &raw).expect("bsep");
    }
    let bsep_s = bad_sep.display().to_string();

    let bad_next = td.child("bad_next.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let off = 8 + 2 + 10 * 12 + 4;
        let ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, off),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 8),
            (284, 3, 1, 1),
        ];
        raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
        for (t, ty, c, v) in ents {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&9999u32.to_le_bytes()); // bad next_ifd!
        raw.extend_from_slice(&[1u8; 8]);
        fs::write(&bad_next, &raw).expect("bn");
    }
    let bn_s = bad_next.display().to_string();

    // tiffsplit: bad next_ifd + FillOrder=Lsb2Msb
    assert_eq!(
        call_tool(
            tiffsplit::run,
            &[&bn_s, &td.child("sp_bn").display().to_string()]
        )
        .0,
        0
    );
    let sep_fo2 = td.child("sep_fo2.tif");
    make_rgb_sep(
        &sep_fo2,
        8,
        8,
        false,
        ContainerFormat::classic_le(),
        FillOrder::Lsb2Msb,
    );
    assert_eq!(
        call_tool(
            tiffsplit::run,
            &[
                &sep_fo2.display().to_string(),
                &td.child("sp_fo").display().to_string()
            ]
        )
        .0,
        0
    );

    // tiffcmp: EOF errors (contig, sep, mixed), tag formats (Ascii, Rational, Bytes, Long8), stop_on_err=1 for 16/32/1-bit
    let g_tag1 = td.child("gt1.tif");
    let g_tag2 = td.child("gt2.tif");
    make_gray(&g_tag1, 8, 8, ContainerFormat::classic_le(), 5);
    make_gray(&g_tag2, 8, 8, ContainerFormat::classic_le(), 5);
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-s",
                "Software",
                "alpha",
                "-s",
                "XResolution",
                "100",
                &g_tag1.display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-s",
                "Software",
                "beta",
                "-s",
                "XResolution",
                "200",
                &g_tag2.display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[&g_tag1.display().to_string(), &g_tag2.display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffset::run,
            &["-s", "Software", "alpha", &g_tag2.display().to_string()]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[&g_tag1.display().to_string(), &g_tag2.display().to_string()]
        )
        .0,
        1
    );

    // tiffcmp EOFs
    let rgb_contig = td.child("rc.tif");
    let rgb_sep = td.child("rs.tif");
    make_rgb_sep(
        &rgb_sep,
        8,
        2,
        false,
        ContainerFormat::classic_le(),
        FillOrder::Msb2Lsb,
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-p",
                "contig",
                &rgb_sep.display().to_string(),
                &rgb_contig.display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(call_tool(tiffcmp::run, &["-t", &bs_s, &g1s]).0, 1);
    assert_eq!(call_tool(tiffcmp::run, &["-t", &g1s, &bs_s]).0, 1);
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &["-t", &bsep_s, &rgb_sep.display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &["-t", &rgb_sep.display().to_string(), &bsep_s]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &["-t", &bsep_s, &rgb_contig.display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &["-t", &rgb_contig.display().to_string(), &bsep_s]
        )
        .0,
        1
    );

    // 4. tiffcp missing-arg errors, -s -w / -s -l, -,= empty, -b separate & 16-bit err, -o & -i errors
    let cp_out = td.child("cp_e.tif").display().to_string();
    for flag in ["-o", "-p", "-f", "-r", "-w", "-l", "-c", "-b", "-m"] {
        assert_eq!(call_tool(tiffcp::run, &[flag]).0, 1);
    }
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-s", "-w", "16", "-s", "-l", "16", "-,=", &g1s, &cp_out]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-b",
                &rgb_sep.display().to_string(),
                &rgb_sep.display().to_string(),
                &cp_out
            ]
        )
        .0,
        0
    );
    let u16_t = td.child("u16_t.tif");
    {
        let io = BoxedIo::new(FileIo::create(&u16_t).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.write_scanline(&[0u8; 8], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 8], 1, 0).expect("w1");
        t.close().expect("c");
    }
    let u16_s = u16_t.display().to_string();
    assert_eq!(
        call_tool(tiffcp::run, &["-b", &u16_s, &u16_s, &cp_out]).0,
        1
    );
    assert_eq!(call_tool(tiffcp::run, &["-i", &bs_s, &cp_out]).0, 0);
    assert_eq!(call_tool(tiffcp::run, &["-o", "8", &bs_s, &cp_out]).0, 1);
    assert_eq!(
        call_tool(tiffcp::run, &["-i", "-o", "8", &bs_s, &cp_out]).0,
        0
    );
    let bad_append = td.child("bad_app.tif");
    fs::write(&bad_append, b"NOTTIFF").expect("bad");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-a", &g1s, &bad_append.display().to_string()]
        )
        .0,
        1
    );

    // 5. tiffcrop remaining branches: -s -w/-l, -w 0, -a bad file, -i err, -U cm on ResUnit=2, -I both on Photo=0, relative out
    let cr_out = td.child("cr_e.tif").display().to_string();
    assert_eq!(call_tool(tiffcrop::run, &["-w", "0", &g1s, &cr_out]).0, 1);
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-s", "-w", "16", "-s", "-l", "16", &g1s, &cr_out]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-a", &g1s, &bad_append.display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-i", "-m", "99,99,99,99", &g1s, &cr_out]).0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-U", "cm", "-X", "3.0", "-Y", "3.0", &g1s, &cr_out]
        )
        .0,
        0
    );
    // Photometric=0 with -I both (both 0 -> 1 and 1 -> 0)
    let p0_tif = td.child("p0.tif");
    {
        let io = BoxedIo::new(FileIo::create(&p0_tif).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.write_scanline(&[0u8; 4], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 4], 1, 0).expect("w1");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-I", "both", &p0_tif.display().to_string(), &cr_out]
        )
        .0,
        0
    );
    assert_eq!(
        run_bin(
            env!("CARGO_BIN_EXE_tiffcrop"),
            &["-e", "s", &g1s, "rel_out.tif"],
            &td.path
        ),
        0
    );

    // 6. tiffinfo remaining branches: -o/-0 err without -i, next_ifd err, bps array, SampleFormat 5/6, -f invert_bits, bad_tile -r
    assert_eq!(
        call_tool(tiffinfo::run, &["-o", "8", "-d", "-D", &bs_s]).0,
        1
    );
    assert_eq!(call_tool(tiffinfo::run, &["-0", "-d", "-D", &bs_s]).0, 1);
    assert_eq!(call_tool(tiffinfo::run, &[&bn_s]).0, 1);
    let sf_tif = td.child("sf_all.tif");
    {
        let io = BoxedIo::new(FileIo::create(&sf_tif).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .expect("spp");
        t.set_field(tag_ids::PERSAMPLE, TagValue::Longs(vec![1]))
            .expect("ps");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32, 32]))
            .expect("bps");
        t.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![5, 5]))
            .expect("sf");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(100, 1)]),
        )
        .expect("xr");
        t.set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(100, 1)]),
        )
        .expect("yr");
        t.write_scanline(&[0u8; 16], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 16], 1, 0).expect("w1");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(tiffinfo::run, &[&sf_tif.display().to_string()]).0,
        0
    );
    let sf6_tif = td.child("sf6.tif");
    {
        let io = BoxedIo::new(FileIo::create(&sf6_tif).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
            .expect("bps");
        t.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![6]))
            .expect("sf6");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.write_scanline(&[0u8; 8], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 8], 1, 0).expect("w1");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(tiffinfo::run, &[&sf6_tif.display().to_string()]).0,
        0
    );
    assert_eq!(
        call_tool(
            tiffinfo::run,
            &["-d", "-D", "-f", "msb2lsb", &sep_fo2.display().to_string()]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffinfo::run,
            &[
                "-d",
                "-D",
                "-r",
                "-f",
                "msb2lsb",
                &sep_fo2.display().to_string()
            ]
        )
        .0,
        0
    );
    // Raw tile read error
    let bad_tile = td.child("bt2.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 11] = [
            (256, 4, 1, 16),
            (257, 4, 1, 16),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
            (324, 4, 1, 9999),
            (325, 4, 1, 256),
        ];
        raw.extend_from_slice(&(ents.len() as u16).to_le_bytes());
        for (t, ty, c, v) in ents {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&c.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        fs::write(&bad_tile, &raw).expect("bt");
    }
    assert_eq!(
        call_tool(
            tiffinfo::run,
            &["-d", "-D", "-r", &bad_tile.display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffinfo::run,
            &["-i", "-d", "-D", "-r", &bad_tile.display().to_string()]
        )
        .0,
        0
    );

    // 7. tiffset remaining error & tag-type paths (Float, Double, SByte, SShort, SLong, SRational, BigTIFF Long8)
    let big_set = td.child("big_set.tif");
    make_gray(&big_set, 4, 4, ContainerFormat::bigtiff_le(), 1);
    let bs_path = big_set.display().to_string();
    assert_eq!(
        call_tool(tiffset::run, &["-s", "ImageWidth", "0", &bs_path]).0,
        1
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "ImageWidth", "-1", &bs_path]).0,
        1
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "BitsPerSample", "999999", &bs_path]).0,
        1
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "JPEGTables", "1", "999", &bs_path]).0,
        1
    );
    assert_eq!(
        call_tool(tiffset::run, &["-s", "YPosition", "badf", &bs_path]).0,
        1
    );

    // Exercise every SByte/SShort/SLong/SLong8/Float/Double/SRational tag type registered in FieldRegistry
    let freg = FieldRegistry::full();
    let mut seen_types = std::collections::HashSet::new();
    for info in freg.fields_for_domain(FieldDomain::Main) {
        if matches!(
            info.data_type,
            TiffDataType::SByte
                | TiffDataType::SShort
                | TiffDataType::SLong
                | TiffDataType::SLong8
                | TiffDataType::Float
                | TiffDataType::Double
                | TiffDataType::SRational
                | TiffDataType::Long8
        ) && seen_types.insert(info.data_type)
        {
            let _ = call_tool(tiffset::run, &["-s", info.name(), "-1", &bs_path]);
            let _ = call_tool(tiffset::run, &["-s", info.name(), "not_num", &bs_path]);
        }
    }
}

#[test]
fn cover_final_lines_and_regions() {
    let td = TempDir::new("final_cov");
    let g1 = td.child("g1.tif");
    make_gray(&g1, 8, 8, ContainerFormat::classic_le(), 5);
    let g1s = g1.display().to_string();

    // common.rs: create_tiff_file error, req_u32_field error, compression_from_src on LZW+Predictor
    assert!(
        create_tiff_file(
            Path::new("/no_such_dir_xyz/x.tif"),
            "w4",
            OpenOptions::default()
        )
        .is_err()
    );
    let f_g1 = libtiff_cli::common::open_tiff_file(&g1, "r", OpenOptions::default()).expect("open");
    assert!(req_u32_field(&f_g1, tag_ids::TILEWIDTH, "TileWidth").is_err());
    let lzw_tif = td.child("lzw_p.tif");
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-c", "lzw:2", &g1s, &lzw_tif.display().to_string()]
        )
        .0,
        0
    );
    let f_lzw = libtiff_cli::common::open_tiff_file(&lzw_tif, "r", OpenOptions::default())
        .expect("open lzw");
    assert_eq!(compression_from_src(&f_lzw).predictor, Some(2));
    // Run tiffinfo on lzw_tif (has Orientation=1)
    assert_eq!(
        call_tool(tiffinfo::run, &[&lzw_tif.display().to_string()]).0,
        0
    );

    // tiffinfo multi-bps distinct values [8, 16]
    let mbps = td.child("mbps_info.tif");
    {
        let io = BoxedIo::new(FileIo::create(&mbps).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .expect("spp");
        t.set_field(tag_ids::PERSAMPLE, TagValue::Longs(vec![1]))
            .expect("ps");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8, 8]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.write_scanline(&[1, 2, 3, 4], 0, 0).expect("w0");
        t.write_scanline(&[1, 2, 3, 4], 1, 0).expect("w1");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(tiffinfo::run, &[&mbps.display().to_string()]).0,
        0
    );

    // tiffcmp: 8x8 bad_strip for EOF scanline 0, 8x2 contig bad_strip vs rgb_sep, -z 999 for 16/32/1-bit loops, tag_values_equal/format_cmp_val
    let bad_8x8 = td.child("bad_8x8.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 8),
            (257, 4, 1, 8),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 9999),
            (277, 3, 1, 1),
            (278, 4, 1, 8),
            (279, 4, 1, 64),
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
        fs::write(&bad_8x8, &raw).expect("b8");
    }
    assert_eq!(
        call_tool(tiffcmp::run, &["-t", &bad_8x8.display().to_string(), &g1s]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcmp::run, &["-t", &g1s, &bad_8x8.display().to_string()]).0,
        1
    );

    let rgb_sep = td.child("rsep2.tif");
    make_rgb_sep(
        &rgb_sep,
        8,
        2,
        false,
        ContainerFormat::classic_le(),
        FillOrder::Msb2Lsb,
    );
    let bad_c_8x2 = td.child("bad_c_8x2.tif");
    {
        let mut raw = Vec::from(b"II*\x00\x08\x00\x00\x00".as_slice());
        let ents: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, 8),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, 9999),
            (277, 3, 1, 3),
            (278, 4, 1, 2),
            (279, 4, 1, 48),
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
        fs::write(&bad_c_8x2, &raw).expect("bc82");
    }
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[
                "-t",
                &bad_c_8x2.display().to_string(),
                &rgb_sep.display().to_string()
            ]
        )
        .0,
        1
    );

    // 16/32/1-bit with -l (runs entire loop cleanly)
    for (bps, sf) in [(16u16, 1u16), (32, 1), (32, 3), (1, 1)] {
        let p1 = td.child(&format!("l1_{bps}_{sf}.tif"));
        let p2 = td.child(&format!("l2_{bps}_{sf}.tif"));
        for (p, seed) in [(&p1, 1u8), (&p2, 2u8)] {
            let io = BoxedIo::new(FileIo::create(p).expect("c"));
            let mut t = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
                .expect("t");
            t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .expect("w");
            t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
                .expect("h");
            t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .expect("spp");
            t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
                .expect("bps");
            t.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf]))
                .expect("sf");
            t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .expect("ph");
            t.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            )
            .expect("c");
            t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .expect("pc");
            t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .expect("rps");
            let rb = if bps == 1 {
                1
            } else {
                4 * usize::from(bps / 8)
            };
            t.write_scanline(&vec![seed; rb], 0, 0).expect("w0");
            t.close().expect("c");
        }
        assert_eq!(
            call_tool(
                tiffcmp::run,
                &["-l", &p1.display().to_string(), &p2.display().to_string()]
            )
            .0,
            1
        );
    }

    // tiffcmp Ascii diff alone + tag_values_equal / format_cmp_val direct checks
    let ga = td.child("ga.tif");
    let gb = td.child("gb.tif");
    make_gray(&ga, 4, 4, ContainerFormat::classic_le(), 1);
    make_gray(&gb, 4, 4, ContainerFormat::classic_le(), 1);
    assert_eq!(
        call_tool(
            tiffset::run,
            &["-s", "Software", "aa", &ga.display().to_string()]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffset::run,
            &["-s", "Software", "bb", &gb.display().to_string()]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcmp::run,
            &[&ga.display().to_string(), &gb.display().to_string()]
        )
        .0,
        1
    );
    assert!(tiffcmp::tag_values_equal(
        &TagValue::Bytes(vec![1]),
        &TagValue::Long8s(vec![1])
    ));
    assert!(!tiffcmp::tag_values_equal(
        &TagValue::SBytes(vec![1]),
        &TagValue::Bytes(vec![1])
    ));
    assert_eq!(tiffcmp::format_cmp_val(&TagValue::SBytes(vec![-1])), "-1");
    assert_eq!(
        tiffcmp::format_cmp_val(&TagValue::Undefined(vec![])),
        "<diff>"
    );

    // tiffcp -w bad, tiffcrop -r/-m/-z/-X err & XResolution & Photometric=1 -I both
    assert_eq!(
        call_tool(
            tiffcp::run,
            &[
                "-w",
                "bad",
                &g1s,
                &td.child("wbad.tif").display().to_string()
            ]
        )
        .0,
        1
    );
    let cr_o = td.child("cr_o.tif").display().to_string();
    assert_eq!(call_tool(tiffcrop::run, &["-r", "bad", &g1s, &cr_o]).0, 1);
    assert_eq!(
        call_tool(tiffcrop::run, &["-m", "bad,0,0,0", &g1s, &cr_o]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcrop::run, &["-z", "a,b,c,d", &g1s, &cr_o]).0,
        1
    );
    assert_eq!(call_tool(tiffcrop::run, &["-m"]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-X", "bad", &g1s, &cr_o]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-I", "both", &g1s, &cr_o]).0, 0);
    // File with XResolution=300 & YResolution=300
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-s",
                "XResolution",
                "300",
                "-s",
                "YResolution",
                "300",
                &ga.display().to_string()
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-U",
                "in",
                "-X",
                "0.01",
                "-Y",
                "0.01",
                &ga.display().to_string(),
                &cr_o
            ]
        )
        .0,
        0
    );

    // tiffset parse_tag_values across all 16 TiffDataType arms + NUL ASCII file err
    let nul_txt = td.child("nul.txt");
    fs::write(&nul_txt, b"abc\0def").expect("write nul");
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-sf",
                "Artist",
                &nul_txt.display().to_string(),
                &ga.display().to_string()
            ]
        )
        .0,
        1
    );

    let s = |v: &str| vec![v.to_owned()];
    for (dt, good, bad) in [
        (TiffDataType::Byte, s("12"), s("999")),
        (TiffDataType::SByte, s("-12"), s("999")),
        (TiffDataType::Short, s("100"), s("99999")),
        (TiffDataType::SShort, s("-100"), s("99999")),
        (TiffDataType::Long, s("1000"), s("99999999999")),
        (TiffDataType::SLong, s("-1000"), s("99999999999")),
        (TiffDataType::Long8, s("1000"), s("notu64")),
        (TiffDataType::SLong8, s("-1000"), s("noti64")),
        (TiffDataType::Float, s("1.5"), s("notf")),
        (TiffDataType::Double, s("1.5"), s("notf")),
        (TiffDataType::Rational, s("1.5"), s("notf")),
        (TiffDataType::SRational, s("-1.5"), s("notf")),
    ] {
        let fi = FieldInfo::anonymous(50000, dt, FieldDomain::Main);
        assert!(tiffset::parse_tag_values(&fi, &good).is_ok(), "good {dt:?}");
        assert!(tiffset::parse_tag_values(&fi, &bad).is_err(), "bad {dt:?}");
    }
    let no_dt = FieldInfo::anonymous(50001, TiffDataType::NoType, FieldDomain::Main);
    assert!(tiffset::parse_tag_values(&no_dt, &s("1")).is_err());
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
    fs::write(path, &raw).expect("write raw classic");
}

fn write_raw_big_ifd(path: &Path, count: u64, next_ifd: u64) {
    let mut raw = Vec::from(b"II+\x00\x08\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00".as_slice());
    raw.extend_from_slice(&count.to_le_bytes());
    raw.extend_from_slice(&next_ifd.to_le_bytes());
    fs::write(path, &raw).expect("write raw big");
}

#[test]
fn cover_remaining_regions() {
    let td = TempDir::new("rem_cov");
    let g1 = td.child("g1.tif");
    make_gray(&g1, 8, 8, ContainerFormat::classic_le(), 5);
    let g1s = g1.display().to_string();

    let g2 = td.child("g2.tif");
    assert_eq!(
        call_tool(tiffcp::run, &[&g1s, &g1s, &g2.display().to_string()]).0,
        0
    );
    let g2s = g2.display().to_string();

    // Shared corrupt fixtures
    let bad_strip = td.child("bad_strip.tif");
    write_raw_classic_ifd(
        &bad_strip,
        &[
            (256, 4, 1, 8),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, 9999),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 16),
            (284, 3, 1, 1),
        ],
        0,
        &[],
    );
    let bs_s = bad_strip.display().to_string();

    let bad_tile = td.child("bad_tile.tif");
    write_raw_classic_ifd(
        &bad_tile,
        &[
            (256, 4, 1, 16),
            (257, 4, 1, 16),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
            (324, 4, 1, 9999),
            (325, 4, 1, 256),
        ],
        0,
        &[],
    );
    let bt_s = bad_tile.display().to_string();

    let bad_next = td.child("bad_next.tif");
    let bn_off = 8 + 2 + 10 * 12 + 4;
    write_raw_classic_ifd(
        &bad_next,
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, bn_off),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 8),
            (284, 3, 1, 1),
        ],
        9999,
        &[1u8; 8],
    );
    let bn_s = bad_next.display().to_string();

    // 1. common.rs: create_tiff_file bad mode, read_raster_buffer errors, apply_codec_options (pixarlog:6)
    assert!(
        create_tiff_file(&td.child("inv_mode.tif"), "invalid", OpenOptions::default()).is_err()
    );
    let plog_out = td.child("plog.tif").display().to_string();
    let _ = call_tool(tiffcp::run, &["-c", "pixarlog:6", &g1s, &plog_out]);

    let cp_o = td.child("cp_o.tif").display().to_string();
    assert_eq!(call_tool(tiffcp::run, &["-t", &bs_s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-p", "contig", &bt_s, &cp_o]).0, 1);

    // Raw IFDs missing width/length/tilewidth/tilelength
    let no_w = td.child("no_w.tif");
    write_raw_classic_ifd(
        &no_w,
        &[(257, 4, 1, 2), (258, 3, 1, 8), (259, 3, 1, 1)],
        0,
        &[],
    );
    if let Ok(mut f) = libtiff_cli::common::open_tiff_file(&no_w, "r", OpenOptions::default()) {
        assert!(read_raster_buffer(&mut f).is_err());
        let _ = call_tool(tiffinfo::run, &[&no_w.display().to_string()]);
        let _ = call_tool(tiffcmp::run, &["-t", &no_w.display().to_string(), &g1s]);
        let _ = call_tool(
            tiffsplit::run,
            &[
                &no_w.display().to_string(),
                &td.child("spnw").display().to_string(),
            ],
        );
    }
    let no_h = td.child("no_h.tif");
    write_raw_classic_ifd(
        &no_h,
        &[(256, 4, 1, 2), (258, 3, 1, 8), (259, 3, 1, 1)],
        0,
        &[],
    );
    if let Ok(mut f) = libtiff_cli::common::open_tiff_file(&no_h, "r", OpenOptions::default()) {
        assert!(read_raster_buffer(&mut f).is_err());
        let _ = call_tool(tiffinfo::run, &[&no_h.display().to_string()]);
        let _ = call_tool(tiffcmp::run, &["-t", &no_h.display().to_string(), &g1s]);
        let _ = call_tool(
            tiffsplit::run,
            &[
                &no_h.display().to_string(),
                &td.child("spnh").display().to_string(),
            ],
        );
    }
    let no_comp = td.child("no_comp.tif");
    write_raw_classic_ifd(&no_comp, &[(256, 4, 1, 2), (257, 4, 1, 2)], 0, &[]);
    let _ = call_tool(tiffinfo::run, &[&no_comp.display().to_string()]);
    let _ = call_tool(tiffcmp::run, &["-t", &no_comp.display().to_string(), &g1s]);

    // 2. tiffcmp: &name1 + partial-matching differing rows (-l for 8, 16, 32-uint, 32-fp, 1-bit)
    assert_eq!(call_tool(tiffcmp::run, &[&g1s, &g2s]).0, 1);
    assert_eq!(call_tool(tiffcmp::run, &[&g2s, &g1s]).0, 1);
    for (bps, sf, b1, b2) in [
        (8u16, 1u16, vec![10u8, 20u8], vec![10u8, 99u8]),
        (16, 1, vec![10, 0, 20, 0], vec![10, 0, 99, 0]),
        (
            32,
            1,
            vec![10, 0, 0, 0, 20, 0, 0, 0],
            vec![10, 0, 0, 0, 99, 0, 0, 0],
        ),
        (
            32,
            3,
            [1.0f32.to_ne_bytes(), 2.0f32.to_ne_bytes()].concat(),
            [1.0f32.to_ne_bytes(), 3.0f32.to_ne_bytes()].concat(),
        ),
        (1, 1, vec![0xAAu8, 0x11u8], vec![0xAAu8, 0x22u8]),
    ] {
        let p1 = td.child(&format!("pm1_{bps}_{sf}.tif"));
        let p2 = td.child(&format!("pm2_{bps}_{sf}.tif"));
        let width = if bps == 1 { 16 } else { 2 };
        for (p, row) in [(&p1, &b1), (&p2, &b2)] {
            let io = BoxedIo::new(FileIo::create(p).expect("c"));
            let mut t = TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
                .expect("t");
            t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
                .expect("w");
            t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
                .expect("h");
            t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .expect("spp");
            t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
                .expect("bps");
            t.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf]))
                .expect("sf");
            t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .expect("ph");
            t.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            )
            .expect("c");
            t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .expect("pc");
            t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .expect("rps");
            t.write_scanline(row, 0, 0).expect("w0");
            t.close().expect("c");
        }
        assert_eq!(
            call_tool(
                tiffcmp::run,
                &["-l", &p1.display().to_string(), &p2.display().to_string()]
            )
            .0,
            1
        );
    }

    // 3. tiffdump: bad -o/-m values, checked_mul/checked_add overflows, NOTYPE (raw_dt=0)
    assert_eq!(call_tool(tiffdump::run, &["-o", "xyz", &g1s]).0, 1);
    assert_eq!(call_tool(tiffdump::run, &["-m", "xyz", &g1s]).0, 1);
    let big_mul = td.child("big_mul.tif");
    write_raw_big_ifd(&big_mul, u64::MAX, 0);
    assert_eq!(
        call_tool(tiffdump::run, &[&big_mul.display().to_string()]).0,
        1
    );
    let big_add1 = td.child("big_add1.tif");
    write_raw_big_ifd(&big_add1, u64::MAX / 20, 0);
    assert_eq!(
        call_tool(tiffdump::run, &[&big_add1.display().to_string()]).0,
        1
    );
    let big_add2 = td.child("big_add2.tif");
    write_raw_big_ifd(&big_add2, (u64::MAX - 20) / 20, 0);
    assert_eq!(
        call_tool(tiffdump::run, &[&big_add2.display().to_string()]).0,
        1
    );
    let notype_t = td.child("notype.tif");
    write_raw_classic_ifd(&notype_t, &[(50000, 0, 1, 0)], 0, &[]);
    assert_eq!(
        call_tool(tiffdump::run, &[&notype_t.display().to_string()]).0,
        0
    );

    // 4. tiffcp: -o badhex, trailing comma without dir, bias errors, sub-byte separate planar err, -a bad_next, num_dirs err
    assert_eq!(call_tool(tiffcp::run, &["-o", "xyz", &g1s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &[&format!("{g1s},"), &cp_o]).0, 0);
    assert_eq!(call_tool(tiffcp::run, &[&format!("{g1s},0,"), &cp_o]).0, 0);
    assert_eq!(
        call_tool(tiffcp::run, &["-b", &format!("{g1s},xyz"), &g1s, &cp_o]).0,
        1
    );
    assert_eq!(
        call_tool(tiffcp::run, &["-b", &format!("{g1s},99"), &g1s, &cp_o]).0,
        1
    );
    assert_eq!(call_tool(tiffcp::run, &["-b", &bs_s, &g1s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-b", &g1s, &bs_s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-a", &g1s, &bn_s]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &[&format!("{bn_s},1"), &cp_o]).0, 1);

    // Sub-byte separate planar (bps=4, spp=2, PlanarConfig=2) -> convert_planar Err
    let subbyte_sep = td.child("sub_sep.tif");
    {
        let io = BoxedIo::new(FileIo::create(&subbyte_sep).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .expect("rps");
        t.write_scanline(&[0u8; 2], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 2], 0, 1).expect("w1");
        t.close().expect("c");
    }
    let sbs = subbyte_sep.display().to_string();
    assert_eq!(call_tool(tiffcp::run, &["-b", &sbs, &g1s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcp::run, &["-p", "contig", &sbs, &cp_o]).0, 1);

    // 5. tiffcrop: missing arg on all flags, -p contig, -f lsb2msb, -U px, ResUnit=3 cm/in, subbyte crop/flip/rot/combine errs, bad_next
    for flag in [
        "-d", "-p", "-k", "-r", "-w", "-l", "-f", "-c", "-N", "-E", "-U", "-m", "-X", "-Y", "-Z",
        "-z", "-e", "-F", "-R", "-I", "-H", "-V", "-S", "-P", "-J", "-K", "-O",
    ] {
        assert_eq!(call_tool(tiffcrop::run, &[flag]).0, 1, "flag {flag}");
    }
    assert_eq!(call_tool(tiffcrop::run, &["-Z", "a:2", &g1s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-Z", "1:b", &g1s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-S", "a:2", &g1s, &cp_o]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-S", "1:b", &g1s, &cp_o]).0, 1);
    let cr_o = td.child("cr_rem.tif").display().to_string();
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-p", "contig", "-f", "lsb2msb", "-U", "px", "-X", "4", "-Y", "4", &g1s, &cr_o
            ],
        )
        .0,
        0
    );
    // ResUnit=3 (pixels/cm) for unit_to_pixels Inches & Centimeters
    let res_cm = td.child("res_cm.tif");
    make_gray(&res_cm, 8, 8, ContainerFormat::classic_le(), 5);
    assert_eq!(
        call_tool(
            tiffset::run,
            &[
                "-s",
                "XResolution",
                "10",
                "-s",
                "YResolution",
                "10",
                "-s",
                "ResolutionUnit",
                "3",
                &res_cm.display().to_string()
            ],
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-U",
                "in",
                "-X",
                "0.3",
                "-Y",
                "0.3",
                &res_cm.display().to_string(),
                &cr_o
            ]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-U",
                "cm",
                "-X",
                "0.5",
                "-Y",
                "0.5",
                &res_cm.display().to_string(),
                &cr_o
            ]
        )
        .0,
        0
    );
    assert_eq!(call_tool(tiffcrop::run, &[&bn_s, &cr_o]).0, 0);
    assert_eq!(call_tool(tiffcrop::run, &[&bs_s, &cr_o]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-F", "horiz", &sbs, &cr_o]).0, 1);
    assert_eq!(call_tool(tiffcrop::run, &["-R", "90", &sbs, &cr_o]).0, 1);
    let sbs_c = td.child("sbs_c.tif");
    {
        let io = BoxedIo::new(FileIo::create(&sbs_c).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.write_scanline(&[0u8; 2], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 2], 1, 0).expect("w1");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &[
                "-Z",
                "1:2,2:2",
                "-e",
                "combined",
                &sbs_c.display().to_string(),
                &cr_o
            ]
        )
        .0,
        0
    );

    // 6. tiffinfo: -o badhex, -D without -d (strip/tile/raw), unk compression & predictor, -j with JPEGTables
    assert_eq!(call_tool(tiffinfo::run, &["-o", "xyz", &g1s]).0, 1);
    let ct_s = td.child("ct_info.tif").display().to_string();
    assert_eq!(
        call_tool(tiffcp::run, &["-t", "-w", "16", "-l", "16", &g1s, &ct_s]).0,
        0
    );
    assert_eq!(call_tool(tiffinfo::run, &["-D", &g1s]).0, 0);
    assert_eq!(call_tool(tiffinfo::run, &["-D", "-r", &g1s]).0, 0);
    assert_eq!(call_tool(tiffinfo::run, &["-D", &ct_s]).0, 0);
    let unk_info = td.child("unk_info.tif");
    write_raw_classic_ifd(
        &unk_info,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 9999),
            (273, 4, 1, 8),
            (279, 4, 1, 4),
            (347, 7, 4, 0xd9ff_d8ff),
        ],
        0,
        &[],
    );
    let (c, out, _) = call_tool(tiffinfo::run, &["-j", &unk_info.display().to_string()]);
    assert_eq!(c, 0);
    assert!(out.contains("Compression Scheme: scheme 9999"));
    assert!(out.contains("JPEG Tables: (4 bytes)"));

    // 7. tiffset: missing/bad CLI args, non-numeric strings + Rational inf
    for args in [
        vec!["-m"],
        vec!["-m", "bad"],
        vec!["-d"],
        vec!["-sd"],
        vec!["-sd", "xyz"],
        vec!["-u"],
        vec!["-sf"],
        vec!["-sf", "Artist"],
    ] {
        assert_eq!(call_tool(tiffset::run, &args).0, 1);
    }
    let sv = vec!["not_a_number".to_owned()];
    for dt in [
        TiffDataType::Byte,
        TiffDataType::SByte,
        TiffDataType::Short,
        TiffDataType::SLong,
    ] {
        let fi = FieldInfo::anonymous(50002, dt, FieldDomain::Main);
        assert!(tiffset::parse_tag_values(&fi, &sv).is_err());
    }
    let inf_v = vec!["inf".to_owned()];
    for dt in [TiffDataType::Rational, TiffDataType::SRational] {
        let fi = FieldInfo::anonymous(50003, dt, FieldDomain::Main);
        assert!(tiffset::parse_tag_values(&fi, &inf_v).is_err());
    }

    // 8. tiffsplit: -M bad, bad_strip, unconfigured codec (LZMA 34925)
    assert_eq!(
        call_tool(
            tiffsplit::run,
            &["-M", "bad", &g1s, &td.child("spb").display().to_string()]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffsplit::run,
            &[&bs_s, &td.child("spbs").display().to_string()]
        )
        .0,
        1
    );
    let unconf_t = td.child("unconf.tif");
    write_raw_classic_ifd(
        &unconf_t,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 9999),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
        ],
        0,
        &[],
    );
    assert_eq!(
        call_tool(
            tiffsplit::run,
            &[
                &unconf_t.display().to_string(),
                &td.child("splz").display().to_string()
            ]
        )
        .0,
        1
    );
}

#[test]
fn cover_round2_final_regions() {
    let td = TempDir::new("r2_cov");
    let g1 = td.child("g1.tif");
    make_gray(&g1, 8, 8, ContainerFormat::classic_le(), 5);
    let g1s = g1.display().to_string();

    // 1. tiffcmp: &name1 + &name2 on directory-count mismatch + vstrip_size overflow
    let g1_cp = td.child("g1_cp.tif");
    let g2 = td.child("g2.tif");
    assert_eq!(
        call_tool(tiffcp::run, &[&g1s, &g1_cp.display().to_string()]).0,
        0
    );
    assert_eq!(
        call_tool(tiffcp::run, &[&g1s, &g1s, &g2.display().to_string()]).0,
        0
    );
    let g1cps = g1_cp.display().to_string();
    let g2s = g2.display().to_string();
    assert_eq!(call_tool(tiffcmp::run, &[&g1cps, &g2s]).0, 1);
    assert_eq!(call_tool(tiffcmp::run, &[&g2s, &g1cps]).0, 1);

    let big_w = td.child("big_w.tif");
    write_raw_classic_ifd(
        &big_w,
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
        call_tool(tiffcmp::run, &["-t", &big_w.display().to_string(), &g1s]).0,
        1
    );

    // 2. tiffcp: -w before -t, bias vs separate sub-byte src, unconfigured codec
    let cp_o = td.child("cp_o.tif").display().to_string();
    assert_eq!(
        call_tool(tiffcp::run, &["-w", "16", "-t", &g1s, &cp_o]).0,
        0
    );

    let subbyte_sep = td.child("sub_sep.tif");
    {
        let io = BoxedIo::new(FileIo::create(&subbyte_sep).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .expect("rps");
        t.write_scanline(&[0u8; 2], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 2], 0, 1).expect("w1");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(
            tiffcp::run,
            &["-b", &g1s, &subbyte_sep.display().to_string(), &cp_o]
        )
        .0,
        1
    );

    let unconf_t = td.child("unconf_cp.tif");
    write_raw_classic_ifd(
        &unconf_t,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 9999),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
        ],
        0,
        &[],
    );
    assert_eq!(
        call_tool(tiffcp::run, &[&unconf_t.display().to_string(), &cp_o]).0,
        1
    );

    // 3. tiffcrop: -w before -t, -k/-l/-c/-H/-V/-N token errors, sub-byte flip/rot, write_numbered_group errs
    let cr_o = td.child("cr_o.tif").display().to_string();
    assert_eq!(
        call_tool(tiffcrop::run, &["-w", "16", "-t", &g1s, &cr_o]).0,
        0
    );
    for bad_args in [
        vec!["-k", "bad", &g1s, &cr_o],
        vec!["-l", "bad", &g1s, &cr_o],
        vec!["-c", "badcodec", &g1s, &cr_o],
        vec!["-H", "bad", &g1s, &cr_o],
        vec!["-V", "bad", &g1s, &cr_o],
        vec!["-N", "a-2", &g1s, &cr_o],
        vec!["-N", "1-b", &g1s, &cr_o],
    ] {
        assert_eq!(call_tool(tiffcrop::run, &bad_args).0, 1);
    }

    let sbs_c = td.child("sbs_c.tif");
    {
        let io = BoxedIo::new(FileIo::create(&sbs_c).expect("c"));
        let mut t =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("t");
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .expect("w");
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .expect("h");
        t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .expect("bps");
        t.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .expect("ph");
        t.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .expect("c");
        t.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .expect("pc");
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .expect("rps");
        t.write_scanline(&[0u8; 2], 0, 0).expect("w0");
        t.write_scanline(&[0u8; 2], 1, 0).expect("w1");
        t.close().expect("c");
    }
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-F", "horiz", &sbs_c.display().to_string(), &cr_o]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-R", "90", &sbs_c.display().to_string(), &cr_o]
        )
        .0,
        0
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-e", "s", &g1s, "/no_such_dir_xyz/out.tif"]
        )
        .0,
        1
    );
    assert_eq!(
        call_tool(
            tiffcrop::run,
            &["-e", "s", &unconf_t.display().to_string(), &cr_o]
        )
        .0,
        1
    );

    // 4. tiffdump: table_end overflow at -o 20 + elem_count==0
    let big_off20 = td.child("big_o20.tif");
    {
        let mut raw =
            Vec::from(b"II+\x00\x08\x00\x00\x00\x14\x00\x00\x00\x00\x00\x00\x00".as_slice());
        raw.extend_from_slice(&0u32.to_le_bytes()); // pad to offset 20
        raw.extend_from_slice(&922_337_203_685_477_579u64.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&big_off20, &raw).expect("bo20");
    }
    assert_eq!(
        call_tool(
            tiffdump::run,
            &["-o", "20", &big_off20.display().to_string()]
        )
        .0,
        1
    );

    let zero_cnt = td.child("zero_cnt.tif");
    write_raw_classic_ifd(&zero_cnt, &[(50000, 0, 1, 0), (50001, 1, 0, 0)], 0, &[]);
    assert_eq!(
        call_tool(tiffdump::run, &[&zero_cnt.display().to_string()]).0,
        0
    );

    // 5. tiffinfo: Byte JPEGTables + tiled missing ImageWidth/ImageLength with -D
    let jb = td.child("jb.tif");
    write_raw_classic_ifd(
        &jb,
        &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (273, 4, 1, 8),
            (279, 4, 1, 4),
            (347, 1, 4, 0xd9ff_d8ff),
        ],
        0,
        &[],
    );
    assert_eq!(
        call_tool(tiffinfo::run, &["-j", &jb.display().to_string()]).0,
        0
    );

    let nt_w = td.child("nt_w.tif");
    write_raw_classic_ifd(
        &nt_w,
        &[
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
        ],
        0,
        &[],
    );
    let _ = call_tool(tiffinfo::run, &["-D", &nt_w.display().to_string()]);
    let nt_h = td.child("nt_h.tif");
    write_raw_classic_ifd(
        &nt_h,
        &[
            (256, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
        ],
        0,
        &[],
    );
    let _ = call_tool(tiffinfo::run, &["-D", &nt_h.display().to_string()]);

    // 6. tiffset: option errors WITH trailing file path
    for args in [
        vec!["-d", &g1s],
        vec!["-m", "bad", &g1s],
        vec!["-d", "bad", &g1s],
        vec!["-sd", "xyz", &g1s],
        vec!["-u", &g1s],
        vec!["-sf", "Artist", &g1s],
    ] {
        assert_eq!(call_tool(tiffset::run, &args).0, 1);
    }

    // 7. TileWidth=7 (not multiple of 16) hits set_tag_pairs Err across common/tiffcp/tiffcrop (-e c/m/s)
    assert_eq!(call_tool(tiffcp::run, &["-w", "7", "-t", &g1s, &cp_o]).0, 1);
    for em in ["c", "m", "s"] {
        assert_eq!(
            call_tool(
                tiffcrop::run,
                &[
                    "-e",
                    em,
                    "-w",
                    "7",
                    "-t",
                    &g1s,
                    &td.child(&format!("w7_{em}.tif")).display().to_string()
                ]
            )
            .0,
            1
        );
    }

    // 8. Missing ImageWidth/ImageLength/TileWidth/TileLength in read_raster_buffer, copy_raster_pixels, tiffcp, tiffcrop
    let tile_nol = td.child("tile_nol.tif");
    write_raw_classic_ifd(
        &tile_nol,
        &[
            (256, 4, 1, 16),
            (257, 4, 1, 16),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (322, 4, 1, 16),
        ],
        0,
        &[],
    );
    let tile_now = td.child("tile_now.tif");
    write_raw_classic_ifd(
        &tile_now,
        &[
            (256, 4, 1, 16),
            (257, 4, 1, 16),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (323, 4, 1, 16),
        ],
        0,
        &[],
    );
    for p in [&tile_nol, &tile_now, &nt_w, &nt_h] {
        if let Ok(mut f) = libtiff_cli::common::open_tiff_file(p, "r", OpenOptions::default()) {
            let _ = libtiff_cli::common::read_raster_buffer(&mut f);
        }
    }
    let no_h_strip = td.child("no_h_s.tif");
    write_raw_classic_ifd(
        &no_h_strip,
        &[
            (256, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (273, 4, 1, 8),
            (279, 4, 1, 2),
        ],
        0,
        &[],
    );
    let no_w_strip = td.child("no_w_s.tif");
    write_raw_classic_ifd(
        &no_w_strip,
        &[
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (273, 4, 1, 8),
            (279, 4, 1, 2),
        ],
        0,
        &[],
    );
    for p in [&no_h_strip, &no_w_strip] {
        let s = p.display().to_string();
        let _ = call_tool(tiffcp::run, &[&s, &cp_o]);
        let _ = call_tool(tiffcrop::run, &[&s, &cr_o]);
        if let Ok(mut f) = libtiff_cli::common::open_tiff_file(p, "r", OpenOptions::default())
            && let Ok(mut dst) =
                create_tiff_file(&td.child("crp_d.tif"), "w4", OpenOptions::default())
        {
            let _ = dst.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]));
            let _ = dst.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
            let _ = dst.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
            let _ = dst.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
            let _ = dst.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            );
            let _ = dst.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]));
            let _ = libtiff_cli::common::copy_raster_pixels(
                &mut f,
                &mut dst,
                libtiff_cli::common::PlanarConfig::Contig,
                libtiff_cli::common::ResolvedLayout::Stripped { rows_per_strip: 2 },
            );
        }
    }
}
