// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stage 1 system differential and `LD_PRELOAD` parity suite verifying
//! `target/release/soname/libtiff.so.6` against `/usr/lib/x86_64-linux-gnu/libtiff.so.6`,
//! `/usr/bin/gdalinfo`, `/usr/bin/gdal_translate`, `/usr/bin/convert`, `/usr/bin/identify`,
//! and Python `PIL.Image`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use diff_harness::{BugRegistry, DynLibrary, LibTiffOracle};
use tiff_simd::SimdLevel;
use tiff_simd::color::ycbcr_to_rgba_row;
use tiff_simd::swab::{bit_rev_table, reverse_bits, swab_triples, swab_u16, swab_u32, swab_u64};

const SYSTEM_LIBTIFF_PATH: &str = "/usr/lib/x86_64-linux-gnu/libtiff.so.6";

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn rust_soname_path() -> PathBuf {
    workspace_root().join("target/release/soname/libtiff.so.6")
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "libtiff_stage1_suite_{}_{}_{id}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create stage1 temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[repr(C)]
struct CTiffFieldInfo {
    tag: u32,
    readcount: i16,
    writecount: i16,
    field_type: c_int,
    bit: u16,
    ok_to_change: u8,
    pass_count: u8,
    name: *const c_char,
}

struct Case<'a> {
    name: &'a str,
    mode: &'a str,
    w: u32,
    h: u32,
    bps: u16,
    spp: u16,
    photo: u16,
    planar: u16,
    scheme: u16,
    predictor: u16,
    sample_fmt: u16,
    tiled: bool,
}

unsafe extern "C" fn custom_extender(tif: *mut c_void) {
    // SAFETY: `tif` is a live `TIFF*` inside `TIFFSetTagExtender` callback.
    let r_lib_path = rust_soname_path();
    let api = TiffApi::open_path(r_lib_path.to_str().unwrap());
    let name = c"CustomStage1Tag";
    let fields = [CTiffFieldInfo {
        tag: 65050,
        readcount: 1,
        writecount: 1,
        field_type: 4, // TIFF_LONG
        bit: 65,       // FIELD_CUSTOM
        ok_to_change: 1,
        pass_count: 0,
        name: name.as_ptr(),
    }];
    // SAFETY: `fields` stays alive through `TIFFMergeFieldInfo`.
    unsafe {
        (api.merge_field_info)(tif, fields.as_ptr(), 1);
    }
}

type TiffOpenFn = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
type TiffCloseFn = unsafe extern "C" fn(*mut c_void);
type TiffSetFieldFn = unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int;
type TiffGetFieldFn = unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int;
type TiffWriteScanlineFn = unsafe extern "C" fn(*mut c_void, *const c_void, u32, u16) -> c_int;
type TiffReadScanlineFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u16) -> c_int;
type TiffWriteEncodedStripFn =
    unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize;
type TiffReadEncodedStripFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
type TiffWriteEncodedTileFn = unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize;
type TiffReadEncodedTileFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
type TiffWriteDirectoryFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffCreateDirectoryFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffRewriteDirectoryFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffSetDirectoryFn = unsafe extern "C" fn(*mut c_void, u32) -> c_int;
type TiffNumberOfDirectoriesFn = unsafe extern "C" fn(*mut c_void) -> u32;
type TiffReadRgbaOrientedFn =
    unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int, c_int) -> c_int;
type TiffCreateExifDirFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffCreateCustomDirFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int;
type TiffWriteCustomDirFn = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
type TiffReadExifDirFn = unsafe extern "C" fn(*mut c_void, u64) -> c_int;
type TiffDeferStrileFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffForceStrileFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffWriteCheckFn = unsafe extern "C" fn(*mut c_void, c_int, *const c_char) -> c_int;
type TiffGetStrileValFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_int) -> u64;
type TiffMergeFieldInfoFn = unsafe extern "C" fn(*mut c_void, *const CTiffFieldInfo, u32) -> c_int;
type TiffExtendProc = unsafe extern "C" fn(*mut c_void);
type TiffSetTagExtenderFn = unsafe extern "C" fn(Option<TiffExtendProc>) -> Option<TiffExtendProc>;
type TiffIsTiledFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffIsBigTiffFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffIsBigEndianFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TiffNumberOfStripsFn = unsafe extern "C" fn(*mut c_void) -> u32;
type TiffNumberOfTilesFn = unsafe extern "C" fn(*mut c_void) -> u32;
type TiffStripSizeFn = unsafe extern "C" fn(*mut c_void) -> isize;
type TiffTileSizeFn = unsafe extern "C" fn(*mut c_void) -> isize;

struct TiffApi {
    lib: DynLibrary,
    open: TiffOpenFn,
    close: TiffCloseFn,
    set_field: TiffSetFieldFn,
    get_field: TiffGetFieldFn,
    write_scanline: TiffWriteScanlineFn,
    read_scanline: TiffReadScanlineFn,
    write_encoded_strip: TiffWriteEncodedStripFn,
    read_encoded_strip: TiffReadEncodedStripFn,
    write_encoded_tile: TiffWriteEncodedTileFn,
    read_encoded_tile: TiffReadEncodedTileFn,
    write_directory: TiffWriteDirectoryFn,
    create_directory: TiffCreateDirectoryFn,
    rewrite_directory: TiffRewriteDirectoryFn,
    set_directory: TiffSetDirectoryFn,
    number_of_directories: TiffNumberOfDirectoriesFn,
    read_rgba_oriented: TiffReadRgbaOrientedFn,
    create_exif_dir: TiffCreateExifDirFn,
    create_custom_dir: TiffCreateCustomDirFn,
    write_custom_dir: TiffWriteCustomDirFn,
    read_exif_dir: TiffReadExifDirFn,
    defer_strile: TiffDeferStrileFn,
    force_strile: TiffForceStrileFn,
    write_check: TiffWriteCheckFn,
    get_strile_offset: TiffGetStrileValFn,
    get_strile_byte_count: TiffGetStrileValFn,
    merge_field_info: TiffMergeFieldInfoFn,
    set_tag_extender: TiffSetTagExtenderFn,
    is_tiled: TiffIsTiledFn,
    is_bigtiff: TiffIsBigTiffFn,
    is_big_endian: TiffIsBigEndianFn,
    number_of_strips: TiffNumberOfStripsFn,
    number_of_tiles: TiffNumberOfTilesFn,
    strip_size: TiffStripSizeFn,
    tile_size: TiffTileSizeFn,
}

impl TiffApi {
    fn open_path(path: &str) -> Self {
        let lib = DynLibrary::open_first(&[path]).unwrap_or_else(|e| {
            panic!("failed to load {path}: {e}");
        });
        // SAFETY: All symbols match `<tiffio.h>` ABI signatures in LibTIFF 4.7.2.
        unsafe {
            Self {
                open: *lib.symbol("TIFFOpen").unwrap(),
                close: *lib.symbol("TIFFClose").unwrap(),
                set_field: *lib.symbol("TIFFSetField").unwrap(),
                get_field: *lib.symbol("TIFFGetField").unwrap(),
                write_scanline: *lib.symbol("TIFFWriteScanline").unwrap(),
                read_scanline: *lib.symbol("TIFFReadScanline").unwrap(),
                write_encoded_strip: *lib.symbol("TIFFWriteEncodedStrip").unwrap(),
                read_encoded_strip: *lib.symbol("TIFFReadEncodedStrip").unwrap(),
                write_encoded_tile: *lib.symbol("TIFFWriteEncodedTile").unwrap(),
                read_encoded_tile: *lib.symbol("TIFFReadEncodedTile").unwrap(),
                write_directory: *lib.symbol("TIFFWriteDirectory").unwrap(),
                create_directory: *lib.symbol("TIFFCreateDirectory").unwrap(),
                rewrite_directory: *lib.symbol("TIFFRewriteDirectory").unwrap(),
                set_directory: *lib.symbol("TIFFSetDirectory").unwrap(),
                number_of_directories: *lib.symbol("TIFFNumberOfDirectories").unwrap(),
                read_rgba_oriented: *lib.symbol("TIFFReadRGBAImageOriented").unwrap(),
                create_exif_dir: *lib.symbol("TIFFCreateEXIFDirectory").unwrap(),
                create_custom_dir: *lib.symbol("TIFFCreateCustomDirectory").unwrap(),
                write_custom_dir: *lib.symbol("TIFFWriteCustomDirectory").unwrap(),
                read_exif_dir: *lib.symbol("TIFFReadEXIFDirectory").unwrap(),
                defer_strile: *lib.symbol("TIFFDeferStrileArrayWriting").unwrap(),
                force_strile: *lib.symbol("TIFFForceStrileArrayWriting").unwrap(),
                write_check: *lib.symbol("TIFFWriteCheck").unwrap(),
                get_strile_offset: *lib.symbol("TIFFGetStrileOffsetWithErr").unwrap(),
                get_strile_byte_count: *lib.symbol("TIFFGetStrileByteCountWithErr").unwrap(),
                merge_field_info: *lib.symbol("TIFFMergeFieldInfo").unwrap(),
                set_tag_extender: *lib.symbol("TIFFSetTagExtender").unwrap(),
                is_tiled: *lib.symbol("TIFFIsTiled").unwrap(),
                is_bigtiff: *lib.symbol("TIFFIsBigTIFF").unwrap(),
                is_big_endian: *lib.symbol("TIFFIsBigEndian").unwrap(),
                number_of_strips: *lib.symbol("TIFFNumberOfStrips").unwrap(),
                number_of_tiles: *lib.symbol("TIFFNumberOfTiles").unwrap(),
                strip_size: *lib.symbol("TIFFStripSize").unwrap(),
                tile_size: *lib.symbol("TIFFTileSize").unwrap(),
                lib,
            }
        }
    }
}

fn cstr(path: &Path) -> CString {
    CString::new(path.to_str().expect("UTF-8 path")).expect("NUL-free path")
}

#[test]
fn stage1_soname_oracle_and_bug_registry_parity() {
    let rust_so = rust_soname_path();
    assert!(rust_so.exists(), "missing staged {}", rust_so.display());
    let reg = BugRegistry::load_from_workspace(&workspace_root()).expect("BUGS.md must load");
    for id in [
        "BUG-LIBTIFF-001",
        "BUG-LIBTIFF-002",
        "BUG-LIBTIFF-003",
        "BUG-LIBTIFF-004",
        "BUG-LIBTIFF-005",
        "BUG-CODEC-001",
        "BUG-CODEC-002",
        "BUG-CODEC-003",
        "BUG-CODEC-004",
        "BUG-CODEC-005",
    ] {
        assert!(reg.contains(id), "missing {id} in BUGS.md");
    }

    let c_oracle = LibTiffOracle::open_system().expect("system libtiff.so.6");
    let rs_oracle = LibTiffOracle::open_from_candidates(&[rust_so.to_str().unwrap()])
        .expect("rust soname libtiff.so.6");

    assert_eq!(
        rs_oracle.version(),
        "LIBTIFF, Version 4.7.2\nlibtiff-rs-experimental (Apache-2.0)"
    );
    assert!(c_oracle.version().contains("LIBTIFF, Version 4.7.2"));
    for dt in 0..=18 {
        assert_eq!(rs_oracle.data_width(dt), c_oracle.data_width(dt), "dt={dt}");
    }
    assert_eq!(rs_oracle.bit_rev_table(true), c_oracle.bit_rev_table(true));
    assert_eq!(
        rs_oracle.bit_rev_table(false),
        c_oracle.bit_rev_table(false)
    );
    assert_eq!(rs_oracle.bit_rev_table(true), *bit_rev_table(true));

    let mut b_c = vec![0x13u8, 0xA7, 0x5E, 0x90, 0x01, 0xFE, 0x42, 0x80];
    let mut b_r = b_c.clone();
    let mut b_s = b_c.clone();
    c_oracle.reverse_bits(&mut b_c);
    rs_oracle.reverse_bits(&mut b_r);
    reverse_bits(&mut b_s);
    assert_eq!(b_r, b_c);
    assert_eq!(b_s, b_c);

    let mut s_c = vec![0x1234u16, 0xABCD, 0x00FF];
    let mut s_r = s_c.clone();
    let mut s_s = s_c.clone();
    c_oracle.swab_short(&mut s_c);
    rs_oracle.swab_short(&mut s_r);
    swab_u16(&mut s_s);
    assert_eq!(s_r, s_c);
    assert_eq!(s_s, s_c);

    let mut l_c = vec![0x1234_5678u32, 0xDEAD_BEEF];
    let mut l_r = l_c.clone();
    let mut l_s = l_c.clone();
    c_oracle.swab_long(&mut l_c);
    rs_oracle.swab_long(&mut l_r);
    swab_u32(&mut l_s);
    assert_eq!(l_r, l_c);
    assert_eq!(l_s, l_c);

    let mut q_c = vec![0x0102_0304_0506_0708u64, 0xCAFE_BABE_1122_3344];
    let mut q_r = q_c.clone();
    let mut q_s = q_c.clone();
    c_oracle.swab_long8(&mut q_c);
    rs_oracle.swab_long8(&mut q_r);
    swab_u64(&mut q_s);
    assert_eq!(q_r, q_c);
    assert_eq!(q_s, q_c);

    let mut t_c = vec![1u8, 2, 3, 4, 5, 6];
    let mut t_r = t_c.clone();
    let mut t_s = t_c.clone();
    c_oracle.swab_triples(&mut t_c);
    rs_oracle.swab_triples(&mut t_r);
    swab_triples(&mut t_s);
    assert_eq!(t_r, t_c);
    assert_eq!(t_s, t_c);

    let mut luma = [0.299f32, 0.587, 0.114];
    let mut rbw = [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0];
    assert_eq!(
        rs_oracle.ycbcr_tables(&mut luma, &mut rbw),
        c_oracle.ycbcr_tables(&mut luma, &mut rbw)
    );
    let samples = [(16u8, 128u8, 128u8), (120, 90, 210), (235, 200, 75)];
    let c_rgb = c_oracle
        .ycbcr_to_rgb_batch(&mut luma, &mut rbw, &samples)
        .unwrap();
    let r_rgb = rs_oracle
        .ycbcr_to_rgb_batch(&mut luma, &mut rbw, &samples)
        .unwrap();
    assert_eq!(r_rgb, c_rgb);
    let mut simd_rgba = [0u8; 12];
    ycbcr_to_rgba_row(&[16, 128, 128, 120, 90, 210, 235, 200, 75], &mut simd_rgba).unwrap();
    assert_eq!([simd_rgba[4], simd_rgba[5], simd_rgba[6]], c_rgb[1]);
    let _ = SimdLevel::detect();
}

#[allow(clippy::cast_precision_loss)]
#[test]
fn stage1_cabi_cross_interop_containers_codecs_predictors_exif_defer_extender() {
    let rust_so = rust_soname_path();
    let c_api = TiffApi::open_path(SYSTEM_LIBTIFF_PATH);
    let r_api = TiffApi::open_path(rust_so.to_str().unwrap());
    let tmp = TempDirGuard::new("cabi");

    // 1. Classic LE/BE & BigTIFF LE/BE, strips & tiles, contig & separate, predictors 1/2/3, codecs.
    let cases = [
        Case {
            name: "classic_le_none",
            mode: "wl",
            w: 16,
            h: 8,
            bps: 8,
            spp: 3,
            photo: 2,
            planar: 1,
            scheme: 1,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "classic_be_lzw_pred2",
            mode: "wb",
            w: 16,
            h: 8,
            bps: 16,
            spp: 3,
            photo: 2,
            planar: 1,
            scheme: 5,
            predictor: 2,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "bigtiff_le_deflate_tile_sep",
            mode: "w8l",
            w: 32,
            h: 32,
            bps: 8,
            spp: 3,
            photo: 2,
            planar: 2,
            scheme: 8,
            predictor: 2,
            sample_fmt: 1,
            tiled: true,
        },
        Case {
            name: "bigtiff_be_zstd_pred3_fp32",
            mode: "w8b",
            w: 16,
            h: 8,
            bps: 32,
            spp: 1,
            photo: 1,
            planar: 1,
            scheme: 50000,
            predictor: 3,
            sample_fmt: 3,
            tiled: false,
        },
        Case {
            name: "packbits",
            mode: "w",
            w: 16,
            h: 8,
            bps: 8,
            spp: 1,
            photo: 1,
            planar: 1,
            scheme: 32773,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "lzma",
            mode: "w",
            w: 16,
            h: 8,
            bps: 8,
            spp: 1,
            photo: 1,
            planar: 1,
            scheme: 34925,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "lerc",
            mode: "w",
            w: 16,
            h: 8,
            bps: 8,
            spp: 1,
            photo: 1,
            planar: 1,
            scheme: 34887,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "webp_lossless",
            mode: "w",
            w: 16,
            h: 16,
            bps: 8,
            spp: 4,
            photo: 2,
            planar: 1,
            scheme: 50001,
            predictor: 1,
            sample_fmt: 1,
            tiled: true,
        },
        Case {
            name: "jpeg_rgb",
            mode: "w",
            w: 16,
            h: 16,
            bps: 8,
            spp: 3,
            photo: 2,
            planar: 1,
            scheme: 7,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "ccitt_g4",
            mode: "w",
            w: 32,
            h: 8,
            bps: 1,
            spp: 1,
            photo: 0,
            planar: 1,
            scheme: 4,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "ccitt_g3",
            mode: "w",
            w: 32,
            h: 8,
            bps: 1,
            spp: 1,
            photo: 0,
            planar: 1,
            scheme: 3,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
        Case {
            name: "ccitt_rle",
            mode: "w",
            w: 32,
            h: 8,
            bps: 1,
            spp: 1,
            photo: 0,
            planar: 1,
            scheme: 2,
            predictor: 1,
            sample_fmt: 1,
            tiled: false,
        },
    ];

    for case in &cases {
        for (writer_name, writer, reader) in
            [("C->Rust", &c_api, &r_api), ("Rust->C", &r_api, &c_api)]
        {
            let path = tmp
                .path()
                .join(format!("{}_{}.tif", case.name, writer_name));
            let c_path = cstr(&path);
            let c_mode = CString::new(case.mode).unwrap();
            let is_big_mode = case.mode.contains('8');
            let is_be_mode = case.mode.contains('b');

            // SAFETY: Valid C pointers and matching varargs per LibTIFF `TIFFSetField` ABI.
            let expected_units = unsafe {
                let tw = (writer.open)(c_path.as_ptr(), c_mode.as_ptr());
                assert!(!tw.is_null(), "open write failed for {}", case.name);
                assert_eq!((writer.is_bigtiff)(tw), c_int::from(is_big_mode));
                assert_eq!((writer.is_big_endian)(tw), c_int::from(is_be_mode));
                assert_eq!((writer.set_field)(tw, 256, case.w), 1);
                assert_eq!((writer.set_field)(tw, 257, case.h), 1);
                assert_eq!((writer.set_field)(tw, 258, c_uint::from(case.bps)), 1);
                assert_eq!((writer.set_field)(tw, 277, c_uint::from(case.spp)), 1);
                assert_eq!((writer.set_field)(tw, 262, c_uint::from(case.photo)), 1);
                assert_eq!((writer.set_field)(tw, 284, c_uint::from(case.planar)), 1);
                assert_eq!((writer.set_field)(tw, 259, c_uint::from(case.scheme)), 1);
                assert_eq!(
                    (writer.set_field)(tw, 339, c_uint::from(case.sample_fmt)),
                    1
                );
                if case.predictor != 1 {
                    assert_eq!((writer.set_field)(tw, 317, c_uint::from(case.predictor)), 1);
                }
                if case.scheme == 50001 {
                    assert_eq!((writer.set_field)(tw, 65569, 1 as c_int), 1); // WEBP_LOSSLESS
                }
                if case.scheme == 7 {
                    assert_eq!((writer.set_field)(tw, 65537, 95 as c_int), 1); // JPEGQUALITY
                }
                if case.tiled {
                    assert_eq!((writer.set_field)(tw, 322, 16u32), 1);
                    assert_eq!((writer.set_field)(tw, 323, 16u32), 1);
                    let n = (writer.number_of_tiles)(tw);
                    let tsz = (writer.tile_size)(tw) as usize;
                    let mut all = Vec::with_capacity(n as usize);
                    for t in 0..n {
                        let mut buf = vec![0u8; tsz];
                        if case.sample_fmt == 3 {
                            for (idx, chunk) in buf.chunks_exact_mut(4).enumerate() {
                                let v = (t as f32) * 1.5 + (idx as f32) * 0.25;
                                chunk.copy_from_slice(&v.to_ne_bytes());
                            }
                        } else {
                            for (idx, b) in buf.iter_mut().enumerate() {
                                *b = ((t as usize * 31 + idx * 17 + 5) & 0xFF) as u8;
                            }
                        }
                        assert_eq!(
                            (writer.write_encoded_tile)(tw, t, buf.as_ptr().cast(), tsz as isize),
                            tsz as isize
                        );
                        all.push(buf);
                    }
                    (writer.close)(tw);
                    all
                } else {
                    assert_eq!((writer.set_field)(tw, 278, case.h), 1);
                    let n = (writer.number_of_strips)(tw);
                    let ssz = (writer.strip_size)(tw) as usize;
                    let mut all = Vec::with_capacity(n as usize);
                    for s in 0..n {
                        let mut buf = vec![0u8; ssz];
                        if case.sample_fmt == 3 {
                            for (idx, chunk) in buf.chunks_exact_mut(4).enumerate() {
                                let v = (s as f32) * 2.0 + (idx as f32) * 0.125 - 4.0;
                                chunk.copy_from_slice(&v.to_ne_bytes());
                            }
                        } else {
                            for (idx, b) in buf.iter_mut().enumerate() {
                                *b = ((s as usize * 41 + idx * 13 + 3) & 0xFF) as u8;
                            }
                        }
                        assert_eq!(
                            (writer.write_encoded_strip)(tw, s, buf.as_ptr().cast(), ssz as isize),
                            ssz as isize
                        );
                        all.push(buf);
                    }
                    (writer.close)(tw);
                    all
                }
            };

            // SAFETY: Reading back from valid TIFF written above with matching API handle.
            unsafe {
                let tr = (reader.open)(c_path.as_ptr(), c"r".as_ptr());
                assert!(
                    !tr.is_null(),
                    "open read failed for {} ({writer_name})",
                    case.name
                );
                assert_eq!((reader.is_tiled)(tr), c_int::from(case.tiled));
                assert_eq!((reader.is_bigtiff)(tr), c_int::from(is_big_mode));
                assert_eq!((reader.is_big_endian)(tr), c_int::from(is_be_mode));
                if case.tiled {
                    let tsz = (reader.tile_size)(tr) as usize;
                    for (t, exp) in expected_units.iter().enumerate() {
                        let mut got = vec![0u8; tsz];
                        let nread = (reader.read_encoded_tile)(
                            tr,
                            t as u32,
                            got.as_mut_ptr().cast(),
                            tsz as isize,
                        );
                        assert_eq!(nread, tsz as isize);
                        assert_eq!(
                            &got, exp,
                            "tile {t} mismatch on {} ({writer_name})",
                            case.name
                        );
                    }
                } else {
                    let ssz = (reader.strip_size)(tr) as usize;
                    for (s, exp) in expected_units.iter().enumerate() {
                        let mut got = vec![0u8; ssz];
                        let nread = (reader.read_encoded_strip)(
                            tr,
                            s as u32,
                            got.as_mut_ptr().cast(),
                            ssz as isize,
                        );
                        assert_eq!(nread, ssz as isize);
                        if case.scheme != 7 {
                            assert_eq!(
                                &got, exp,
                                "strip {s} mismatch on {} ({writer_name})",
                                case.name
                            );
                        }
                    }
                }
                (reader.close)(tr);
            }
        }
    }

    // 2. Multi-IFD + EXIF + SubIFD + RGBA orientations 1..=8 + Defer Strile + Custom Tag Extender.
    let adv_path = tmp.path().join("advanced_c_rs.tif");
    let c_adv = cstr(&adv_path);

    // SAFETY: Valid C handles and pointers matching LibTIFF 4.7.2 C ABI.
    unsafe {
        let prev = (r_api.set_tag_extender)(Some(custom_extender));
        let tw = (r_api.open)(c_adv.as_ptr(), c"w".as_ptr());
        assert!(!tw.is_null());

        // EXIF dir
        assert_eq!((r_api.create_exif_dir)(tw), 0);
        assert_eq!((r_api.set_field)(tw, 36864, c"0231".as_ptr()), 1); // ExifVersion (4 bytes)
        let mut exif_off: u64 = 0;
        assert_eq!((r_api.write_custom_dir)(tw, &raw mut exif_off), 1);

        // SubIFD
        assert_eq!((r_api.create_custom_dir)(tw, core::ptr::null()), 0);
        assert_eq!((r_api.set_field)(tw, 256, 4u32), 1);
        assert_eq!((r_api.set_field)(tw, 257, 4u32), 1);
        let mut sub_off: u64 = 0;
        assert_eq!((r_api.write_custom_dir)(tw, &raw mut sub_off), 1);

        // Page 0: tiled with deferred strile writing + custom tag + EXIF + SubIFD
        assert_eq!((r_api.set_field)(tw, 256, 16u32), 1);
        assert_eq!((r_api.set_field)(tw, 257, 16u32), 1);
        assert_eq!((r_api.set_field)(tw, 322, 16u32), 1);
        assert_eq!((r_api.set_field)(tw, 323, 16u32), 1);
        assert_eq!((r_api.set_field)(tw, 258, 8u32), 1);
        assert_eq!((r_api.set_field)(tw, 277, 3u32), 1);
        assert_eq!((r_api.set_field)(tw, 262, 2u32), 1);
        assert_eq!((r_api.set_field)(tw, 284, 1u32), 1);
        assert_eq!((r_api.set_field)(tw, 274, 6u32), 1); // Orientation RightTop
        assert_eq!((r_api.set_field)(tw, 65050, 0x1234_5678u32), 1);
        assert_eq!((r_api.set_field)(tw, 34665, exif_off), 1);
        assert_eq!(
            (r_api.set_field)(tw, 330, 1u16 as c_uint, &raw const sub_off),
            1
        );
        assert_eq!((r_api.defer_strile)(tw), 1);
        assert_eq!((r_api.write_check)(tw, 1, c"adv".as_ptr()), 1);
        assert_eq!((r_api.write_directory)(tw), 1);
        assert_eq!((r_api.set_directory)(tw, 0), 1);
        let rgb_tile: Vec<u8> = (0..16 * 16 * 3).map(|i| (i * 11) as u8).collect();
        assert_eq!(
            (r_api.write_encoded_tile)(tw, 0, rgb_tile.as_ptr().cast(), rgb_tile.len() as isize),
            rgb_tile.len() as isize
        );
        assert_eq!((r_api.force_strile)(tw), 1);
        assert_eq!((r_api.create_directory)(tw), 0);

        // Page 1: stripped
        assert_eq!((r_api.set_field)(tw, 256, 8u32), 1);
        assert_eq!((r_api.set_field)(tw, 257, 4u32), 1);
        assert_eq!((r_api.set_field)(tw, 258, 8u32), 1);
        assert_eq!((r_api.set_field)(tw, 277, 1u32), 1);
        assert_eq!((r_api.set_field)(tw, 262, 1u32), 1);
        assert_eq!((r_api.set_field)(tw, 278, 4u32), 1);
        for y in 0..4u32 {
            let row = [y as u8 * 50; 8];
            assert_eq!((r_api.write_scanline)(tw, row.as_ptr().cast(), y, 0), 1);
        }
        assert_eq!((r_api.rewrite_directory)(tw), 1);
        (r_api.close)(tw);

        // Read back with BOTH C oracle and Rust soname while `custom_extender` is active!
        let cr = (c_api.open)(c_adv.as_ptr(), c"r".as_ptr());
        let rr = (r_api.open)(c_adv.as_ptr(), c"r".as_ptr());
        assert!(!cr.is_null() && !rr.is_null());
        assert_eq!((c_api.number_of_directories)(cr), 2);
        assert_eq!((r_api.number_of_directories)(rr), 2);

        let mut err_c = 0;
        let mut err_r = 0;
        assert_eq!(
            (r_api.get_strile_offset)(rr, 0, &raw mut err_r),
            (c_api.get_strile_offset)(cr, 0, &raw mut err_c)
        );
        assert_eq!(err_c, 0);
        assert_eq!(err_r, 0);
        assert_eq!(
            (r_api.get_strile_byte_count)(rr, 0, &raw mut err_r),
            (c_api.get_strile_byte_count)(cr, 0, &raw mut err_c)
        );

        let mut custom_val = 0u32;
        assert_eq!((r_api.get_field)(rr, 65050, &raw mut custom_val), 1);
        assert_eq!(custom_val, 0x1234_5678);
        (r_api.set_tag_extender)(prev);

        let pack_px = |idx: usize| -> u32 {
            u32::from_le_bytes([
                rgb_tile[idx * 3],
                rgb_tile[idx * 3 + 1],
                rgb_tile[idx * 3 + 2],
                255,
            ])
        };
        for orient in 1..=8i32 {
            let mut rgba_c = vec![0u32; 16 * 16];
            let mut rgba_r = vec![0u32; 16 * 16];
            assert_eq!(
                (c_api.read_rgba_oriented)(cr, 16, 16, rgba_c.as_mut_ptr(), orient, 1),
                1
            );
            assert_eq!(
                (r_api.read_rgba_oriented)(rr, 16, 16, rgba_r.as_mut_ptr(), orient, 1),
                1
            );
            // Match C libtiff flip-only orientation semantics for all orientations 1..=8.
            assert_eq!(rgba_r, rgba_c, "RGBA mismatch at orient={orient}");
            if orient == 1 {
                assert_eq!(rgba_r[0], pack_px(15));
                assert_eq!(rgba_r[15], pack_px(0));
                assert_eq!(rgba_r[240], pack_px(15 * 16 + 15));
                assert_eq!(rgba_r[255], pack_px(15 * 16));
            }
        }

        // Check EXIF directory in both
        let mut c_exif = 0u64;
        let mut r_exif = 0u64;
        assert_eq!((c_api.get_field)(cr, 34665, &raw mut c_exif), 1);
        assert_eq!((r_api.get_field)(rr, 34665, &raw mut r_exif), 1);
        assert_eq!(c_exif, r_exif);
        assert_eq!((c_api.read_exif_dir)(cr, c_exif), 1);
        assert_eq!((r_api.read_exif_dir)(rr, r_exif), 1);

        // Check page 1 scanlines and orientations 1..=4 against C oracle
        assert_eq!((c_api.set_directory)(cr, 1), 1);
        assert_eq!((r_api.set_directory)(rr, 1), 1);
        for y in 0..4u32 {
            let mut rc = [0u8; 8];
            let mut rr_buf = [0u8; 8];
            assert_eq!((c_api.read_scanline)(cr, rc.as_mut_ptr().cast(), y, 0), 1);
            assert_eq!(
                (r_api.read_scanline)(rr, rr_buf.as_mut_ptr().cast(), y, 0),
                1
            );
            assert_eq!(rr_buf, rc);
        }
        for orient in 1..=4i32 {
            let mut rgba_c = vec![0u32; 8 * 4];
            let mut rgba_r = vec![0u32; 8 * 4];
            assert_eq!(
                (c_api.read_rgba_oriented)(cr, 8, 4, rgba_c.as_mut_ptr(), orient, 1),
                1
            );
            assert_eq!(
                (r_api.read_rgba_oriented)(rr, 8, 4, rgba_r.as_mut_ptr(), orient, 1),
                1
            );
            assert_eq!(rgba_r, rgba_c, "page 1 RGBA mismatch at orient={orient}");
        }

        (c_api.close)(cr);
        (r_api.close)(rr);
    }

    let c_ver = c_api.lib.resolve_raw("TIFFGetVersion").unwrap();
    let r_ver = r_api.lib.resolve_raw("TIFFGetVersion").unwrap();
    assert!(!c_ver.is_null() && !r_ver.is_null());
}

fn run_cmd(bin: &str, args: &[&str], preload: Option<&Path>) -> (String, String) {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    cmd.env_remove("LD_LIBRARY_PATH");
    match preload {
        Some(so) => {
            cmd.env("LD_PRELOAD", so);
        }
        None => {
            cmd.env_remove("LD_PRELOAD");
        }
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin} {args:?}: {e}"));
    assert!(
        out.status.success(),
        "{bin} {args:?} (preload={preload:?}) failed with {}:\nstdout:{}\nstderr:{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn prepare_ld_preload_rasters(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let src_png = dir.join("src_rgb.png");
    let src_gray_png = dir.join("src_gray.png");
    let src_1bit_png = dir.join("src_1bit.png");
    let pil_prep = format!(
        "import PIL.Image as I\n\
         im = I.new('RGB', (32, 32))\n\
         px = [( (x*7)%256, (y*11)%256, ((x+y)*13)%256 ) for y in range(32) for x in range(32)]\n\
         im.putdata(px); im.save({:?})\n\
         im.convert('L').save({:?})\n\
         im.convert('1').save({:?})\n",
        src_png.to_str().unwrap(),
        src_gray_png.to_str().unwrap(),
        src_1bit_png.to_str().unwrap(),
    );
    run_cmd("python3", &["-c", &pil_prep], None);
    (src_png, src_gray_png, src_1bit_png)
}

#[test]
fn stage1_ld_preload_gdal_differential() {
    let rust_so = rust_soname_path();
    assert!(rust_so.exists(), "missing {}", rust_so.display());
    let tmp = TempDirGuard::new("ld_preload_gdal");
    let (src_png, src_gray_png, src_1bit_png) = prepare_ld_preload_rasters(tmp.path());

    // 1. GDAL (`gdal_translate` & `gdalinfo`): clean C vs `LD_PRELOAD` Rust across compressions, predictors, BigTIFF, tiled/separate.
    let gdal_cases: &[(&str, &[&str])] = &[
        ("none_strip", &["-co", "COMPRESS=NONE"]),
        ("lzw_pred2", &["-co", "COMPRESS=LZW", "-co", "PREDICTOR=2"]),
        ("packbits", &["-co", "COMPRESS=PACKBITS"]),
        (
            "deflate_tiled",
            &[
                "-co",
                "COMPRESS=DEFLATE",
                "-co",
                "TILED=YES",
                "-co",
                "BLOCKXSIZE=16",
                "-co",
                "BLOCKYSIZE=16",
            ],
        ),
        (
            "zstd_bigtiff_sep",
            &[
                "-co",
                "COMPRESS=ZSTD",
                "-co",
                "BIGTIFF=YES",
                "-co",
                "INTERLEAVE=BAND",
            ],
        ),
        ("lzma", &["-co", "COMPRESS=LZMA"]),
        (
            "webp_lossless",
            &["-co", "COMPRESS=WEBP", "-co", "WEBP_LOSSLESS=YES"],
        ),
        ("lerc", &["-co", "COMPRESS=LERC"]),
        ("jpeg", &["-co", "COMPRESS=JPEG"]),
    ];

    for (tag, opts) in gdal_cases {
        let out_c = tmp.path().join(format!("gdal_c_{tag}.tif"));
        let out_r = tmp.path().join(format!("gdal_r_{tag}.tif"));

        let mut args_c = vec!["-of", "GTiff"];
        args_c.extend_from_slice(opts);
        args_c.push(src_png.to_str().unwrap());
        args_c.push(out_c.to_str().unwrap());
        run_cmd("/usr/bin/gdal_translate", &args_c, None);

        let mut args_r = vec!["-of", "GTiff"];
        args_r.extend_from_slice(opts);
        args_r.push(src_png.to_str().unwrap());
        args_r.push(out_r.to_str().unwrap());
        run_cmd("/usr/bin/gdal_translate", &args_r, Some(&rust_so));

        let (info_cc, _) = run_cmd(
            "/usr/bin/gdalinfo",
            &["-checksum", out_c.to_str().unwrap()],
            None,
        );
        let (info_cr, _) = run_cmd(
            "/usr/bin/gdalinfo",
            &["-checksum", out_c.to_str().unwrap()],
            Some(&rust_so),
        );
        let (info_rc, _) = run_cmd(
            "/usr/bin/gdalinfo",
            &["-checksum", out_r.to_str().unwrap()],
            None,
        );

        let extract_checksums = |txt: &str| -> Vec<String> {
            txt.lines()
                .filter(|l| l.contains("Checksum="))
                .map(str::trim)
                .map(str::to_owned)
                .collect()
        };
        assert_eq!(
            extract_checksums(&info_cr),
            extract_checksums(&info_cc),
            "gdalinfo checksum mismatch reading C TIFF under LD_PRELOAD for {tag}"
        );
        if *tag != "jpeg" {
            assert_eq!(
                extract_checksums(&info_rc),
                extract_checksums(&info_cc),
                "gdal_translate Rust vs C pixel checksum mismatch for {tag}"
            );
        }
    }

    // GDAL Float32 Predictor=3 + CCITT G4 1-bit parity.
    let flt_c = tmp.path().join("flt_c.tif");
    let flt_r = tmp.path().join("flt_r.tif");
    let flt_opts = [
        "-of",
        "GTiff",
        "-ot",
        "Float32",
        "-co",
        "COMPRESS=DEFLATE",
        "-co",
        "PREDICTOR=3",
    ];
    run_cmd(
        "/usr/bin/gdal_translate",
        &[
            flt_opts[0],
            flt_opts[1],
            flt_opts[2],
            flt_opts[3],
            flt_opts[4],
            flt_opts[5],
            flt_opts[6],
            flt_opts[7],
            src_gray_png.to_str().unwrap(),
            flt_c.to_str().unwrap(),
        ],
        None,
    );
    run_cmd(
        "/usr/bin/gdal_translate",
        &[
            flt_opts[0],
            flt_opts[1],
            flt_opts[2],
            flt_opts[3],
            flt_opts[4],
            flt_opts[5],
            flt_opts[6],
            flt_opts[7],
            src_gray_png.to_str().unwrap(),
            flt_r.to_str().unwrap(),
        ],
        Some(&rust_so),
    );
    let (fc_txt, _) = run_cmd(
        "/usr/bin/gdalinfo",
        &["-checksum", flt_c.to_str().unwrap()],
        None,
    );
    let (fr_txt, _) = run_cmd(
        "/usr/bin/gdalinfo",
        &["-checksum", flt_r.to_str().unwrap()],
        Some(&rust_so),
    );
    assert_eq!(
        fc_txt.lines().find(|l| l.contains("Checksum=")),
        fr_txt.lines().find(|l| l.contains("Checksum=")),
        "Float32 Predictor=3 checksum mismatch"
    );

    let ccitt_c = tmp.path().join("ccitt_c.tif");
    let ccitt_r = tmp.path().join("ccitt_r.tif");
    run_cmd(
        "/usr/bin/gdal_translate",
        &[
            "-of",
            "GTiff",
            "-co",
            "COMPRESS=CCITTFAX4",
            src_1bit_png.to_str().unwrap(),
            ccitt_c.to_str().unwrap(),
        ],
        None,
    );
    run_cmd(
        "/usr/bin/gdal_translate",
        &[
            "-of",
            "GTiff",
            "-co",
            "COMPRESS=CCITTFAX4",
            src_1bit_png.to_str().unwrap(),
            ccitt_r.to_str().unwrap(),
        ],
        Some(&rust_so),
    );
    let (cc_txt, _) = run_cmd(
        "/usr/bin/gdalinfo",
        &["-checksum", ccitt_c.to_str().unwrap()],
        None,
    );
    let (cr_txt, _) = run_cmd(
        "/usr/bin/gdalinfo",
        &["-checksum", ccitt_c.to_str().unwrap()],
        Some(&rust_so),
    );
    let (rc_txt, _) = run_cmd(
        "/usr/bin/gdalinfo",
        &["-checksum", ccitt_r.to_str().unwrap()],
        None,
    );
    assert_eq!(
        cc_txt.lines().find(|l| l.contains("Checksum=")),
        cr_txt.lines().find(|l| l.contains("Checksum="))
    );
    assert_eq!(
        cc_txt.lines().find(|l| l.contains("Checksum=")),
        rc_txt.lines().find(|l| l.contains("Checksum="))
    );
}

#[test]
fn stage1_ld_preload_imagemagick_differential() {
    let rust_so = rust_soname_path();
    assert!(rust_so.exists(), "missing {}", rust_so.display());
    let tmp = TempDirGuard::new("ld_preload_im");
    let (src_png, _, _) = prepare_ld_preload_rasters(tmp.path());

    // 2. ImageMagick (`convert` & `identify`) clean C vs `LD_PRELOAD` Rust.
    let im_c = tmp.path().join("im_c.tif");
    let im_r = tmp.path().join("im_r.tif");
    let im_raw_c = tmp.path().join("im_c.rgb");
    let im_raw_r = tmp.path().join("im_r.rgb");
    run_cmd(
        "/usr/bin/convert",
        &[
            src_png.to_str().unwrap(),
            "-compress",
            "LZW",
            im_c.to_str().unwrap(),
        ],
        None,
    );
    run_cmd(
        "/usr/bin/convert",
        &[
            src_png.to_str().unwrap(),
            "-compress",
            "LZW",
            im_r.to_str().unwrap(),
        ],
        Some(&rust_so),
    );
    let (id_c, _) = run_cmd(
        "/usr/bin/identify",
        &["-format", "%w %h %m %[channels]\n", im_c.to_str().unwrap()],
        None,
    );
    let (id_r, _) = run_cmd(
        "/usr/bin/identify",
        &["-format", "%w %h %m %[channels]\n", im_c.to_str().unwrap()],
        Some(&rust_so),
    );
    assert_eq!(id_r, id_c);
    run_cmd(
        "/usr/bin/convert",
        &[
            im_r.to_str().unwrap(),
            format!("rgb:{}", im_raw_c.display()).as_str(),
        ],
        None,
    );
    run_cmd(
        "/usr/bin/convert",
        &[
            im_c.to_str().unwrap(),
            format!("rgb:{}", im_raw_r.display()).as_str(),
        ],
        Some(&rust_so),
    );
    assert_eq!(
        std::fs::read(&im_raw_c).unwrap(),
        std::fs::read(&im_raw_r).unwrap(),
        "ImageMagick convert pixel parity mismatch"
    );
}

#[test]
fn stage1_ld_preload_pil_differential() {
    let rust_so = rust_soname_path();
    assert!(rust_so.exists(), "missing {}", rust_so.display());
    let tmp = TempDirGuard::new("ld_preload_pil");
    let (src_png, _, _) = prepare_ld_preload_rasters(tmp.path());

    // 3. Python `PIL.Image`: confirm LD_PRELOAD loads `target/release/libtiff.so` and matches C byte-for-byte.
    let pil_script = format!(
        r"import PIL.Image as I, hashlib, os, sys
expect_preload = int(sys.argv[1])
maps = open('/proc/self/maps').read()
loaded = sorted(set(l.split()[-1] for l in maps.splitlines() if 'libtiff' in l))
if expect_preload:
    assert any('target/release/libtiff.so' in p for p in loaded), f'unexpected maps: {{loaded}}'
else:
    assert all('/usr/lib/' in p for p in loaded), f'unexpected clean maps: {{loaded}}'
img = I.open({:?})
results = []
for comp in ['raw', 'tiff_lzw', 'packbits', 'tiff_adobe_deflate', 'tiff_deflate', 'tiff_zstd', 'tiff_lzma']:
    outp = os.path.join({:?}, f'pil_{{expect_preload}}_{{comp}}.tif')
    img.save(outp, format='TIFF', compression=comp)
    r = I.open(outp)
    results.append((comp, r.size, hashlib.sha256(r.tobytes()).hexdigest()))
p2 = I.new('RGB', (16, 16), (9, 80, 200))
mp = os.path.join({:?}, f'pil_{{expect_preload}}_multi.tif')
img.save(mp, format='TIFF', save_all=True, append_images=[p2], compression='tiff_lzw')
rm = I.open(mp)
rm.seek(1)
results.append(('multi', rm.n_frames, rm.size, hashlib.sha256(rm.tobytes()).hexdigest()))
print(repr(results))
",
        src_png.to_str().unwrap(),
        tmp.path().to_str().unwrap(),
        tmp.path().to_str().unwrap(),
    );
    let (pil_c, _) = run_cmd("python3", &["-c", &pil_script, "0"], None);
    let (pil_r, _) = run_cmd("python3", &["-c", &pil_script, "1"], Some(&rust_so));
    assert_eq!(
        pil_r, pil_c,
        "PIL.Image TIFF parity mismatch under LD_PRELOAD"
    );
}
