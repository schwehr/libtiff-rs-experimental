// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential oracle parity tests against system `libgeotiff.so.5` and `libtiff.so.6`.

#![allow(
    unsafe_code,
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::too_many_arguments
)]

use core::ffi::{CStr, c_char, c_int, c_void};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::{DynLibrary, LibGeoTiffOracle, LibTiffOracle};
use libgeotiff_cli::BoxedIo;
use libgeotiff_cli::applygeo;
use libgeotiff_cli::geotifcp;
use libgeotiff_cli::host::install_metadata;
use libgeotiff_cli::host::tiff::{
    ContainerFormat, FileIo, OpenOptions, Photometric, PlanarConfig, TagValue, TiffFile,
    compression, tag_ids,
};
use libgeotiff_cli::listgeo;
use libgeotiff_cli::worldfile::WorldFile;
use libgeotiff_core::dict::{GeoKeyEntry, GeoTiffMetadata, GeoTiffVersion, key_ids};

const LIBGEOTIFF_SO: &str = "/usr/lib/x86_64-linux-gnu/libgeotiff.so.5";
const LIBTIFF_SO: &str = "/usr/lib/x86_64-linux-gnu/libtiff.so.6";

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
// SAFETY: Standard POSIX libc `fopen`/`fclose` for passing `FILE*` to system `libgeotiff.so.5` oracle.
unsafe extern "C" {
    fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
    fn fclose(stream: *mut c_void) -> c_int;
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "libgeotiff_diff_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp diff dir");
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

struct COracle {
    geotiff: DynLibrary,
    tiff: DynLibrary,
}

// SAFETY: C callback ABI matches `GTPrintMethod` in `libgeotiff.so.5`.
unsafe extern "C" fn capture_print_cb(s: *const c_char, aux: *mut c_void) -> c_int {
    if s.is_null() || aux.is_null() {
        return 0;
    }
    // SAFETY: `s` is NUL-terminated string from `GTIFPrint`; `aux` points to `&mut String`.
    unsafe {
        let out = &mut *aux.cast::<String>();
        let text = CStr::from_ptr(s).to_string_lossy();
        out.push_str(&text);
    }
    1
}

impl COracle {
    fn open() -> Self {
        let geotiff =
            DynLibrary::open_first(&[LIBGEOTIFF_SO]).expect("system libgeotiff.so.5 present");
        let tiff = DynLibrary::open_first(&[LIBTIFF_SO]).expect("system libtiff.so.6 present");
        Self { geotiff, tiff }
    }

    fn gtif_inspect(
        &self,
        path: &Path,
        defn_tmp: &Path,
    ) -> (String, String, String, Vec<(f64, f64)>) {
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let c_mode = CString::new("r").unwrap();

        type XtiffOpenFn = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
        type XtiffCloseFn = unsafe extern "C" fn(*mut c_void);
        type GtifNewFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
        type GtifFreeFn = unsafe extern "C" fn(*mut c_void);
        type GtifPrintCb = unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int;
        type GtifPrintFn = unsafe extern "C" fn(*mut c_void, GtifPrintCb, *mut c_void);
        type GtifAllocDefnFn = unsafe extern "C" fn() -> *mut c_void;
        type GtifFreeDefnFn = unsafe extern "C" fn(*mut c_void);
        type GtifGetDefnFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
        type GtifPrintDefnExFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void);
        type GtifGetProj4DefnFn = unsafe extern "C" fn(*mut c_void) -> *mut c_char;
        type GtifFreeMemFn = unsafe extern "C" fn(*mut c_char);
        type GtifImageToPcsFn = unsafe extern "C" fn(*mut c_void, *mut f64, *mut f64) -> c_int;

        // SAFETY: All symbol names, C ABI signatures, handles, and file pointers match `libgeotiff.so.5` and POSIX `FILE*`.
        unsafe {
            let xtiff_open = self.geotiff.symbol::<XtiffOpenFn>("XTIFFOpen").unwrap();
            let xtiff_close = self.geotiff.symbol::<XtiffCloseFn>("XTIFFClose").unwrap();
            let gtif_new = self.geotiff.symbol::<GtifNewFn>("GTIFNew").unwrap();
            let gtif_free = self.geotiff.symbol::<GtifFreeFn>("GTIFFree").unwrap();
            let gtif_print = self.geotiff.symbol::<GtifPrintFn>("GTIFPrint").unwrap();
            let alloc_defn = self
                .geotiff
                .symbol::<GtifAllocDefnFn>("GTIFAllocDefn")
                .unwrap();
            let free_defn = self
                .geotiff
                .symbol::<GtifFreeDefnFn>("GTIFFreeDefn")
                .unwrap();
            let get_defn = self.geotiff.symbol::<GtifGetDefnFn>("GTIFGetDefn").unwrap();
            let print_defn = self
                .geotiff
                .symbol::<GtifPrintDefnExFn>("GTIFPrintDefnEx")
                .unwrap();
            let get_proj4 = self
                .geotiff
                .symbol::<GtifGetProj4DefnFn>("GTIFGetProj4Defn")
                .unwrap();
            let free_mem = self
                .geotiff
                .symbol::<GtifFreeMemFn>("GTIFFreeMemory")
                .unwrap();
            let img_to_pcs = self
                .geotiff
                .symbol::<GtifImageToPcsFn>("GTIFImageToPCS")
                .unwrap();

            let tif = (*xtiff_open)(c_path.as_ptr(), c_mode.as_ptr());
            assert!(!tif.is_null(), "XTIFFOpen failed on {}", path.display());
            let gtif = (*gtif_new)(tif);
            assert!(!gtif.is_null(), "GTIFNew failed on {}", path.display());

            let mut print_str = String::new();
            (*gtif_print)(
                gtif,
                capture_print_cb,
                (&raw mut print_str).cast::<c_void>(),
            );

            let defn = (*alloc_defn)();
            assert!(!defn.is_null());
            let _ = (*get_defn)(gtif, defn);

            let c_defn_path = CString::new(defn_tmp.to_str().unwrap()).unwrap();
            let c_w = CString::new("w").unwrap();
            let fp = fopen(c_defn_path.as_ptr(), c_w.as_ptr());
            assert!(!fp.is_null());
            (*print_defn)(gtif, defn, fp);
            let _ = fclose(fp);

            let proj4_ptr = (*get_proj4)(defn);
            let proj4_str = if proj4_ptr.is_null() {
                String::new()
            } else {
                let s = CStr::from_ptr(proj4_ptr).to_string_lossy().into_owned();
                (*free_mem)(proj4_ptr);
                s
            };

            let mut pts = Vec::new();
            for (ix, iy) in [(0.0_f64, 0.0_f64), (0.5, 0.5), (1.5, 0.5), (0.5, 1.5)] {
                let (mut x, mut y) = (ix, iy);
                if (*img_to_pcs)(gtif, &raw mut x, &raw mut y) != 0 {
                    pts.push((x, y));
                }
            }

            (*free_defn)(defn);
            (*gtif_free)(gtif);
            (*xtiff_close)(tif);

            let defn_str = fs::read_to_string(defn_tmp).unwrap();
            (print_str, defn_str, proj4_str, pts)
        }
    }

    fn tiff_read_all_pixels(
        &self,
        path: &Path,
        expected_tiled: bool,
        expected_bigtiff: bool,
        expected_big_endian: bool,
        expected_compression: u16,
    ) -> Vec<u8> {
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let c_mode = CString::new("r").unwrap();

        type TiffOpenFn = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
        type TiffCloseFn = unsafe extern "C" fn(*mut c_void);
        type TiffQueryIntFn = unsafe extern "C" fn(*mut c_void) -> c_int;
        type TiffNumDirsFn = unsafe extern "C" fn(*mut c_void) -> u16;
        type TiffSizeFn = unsafe extern "C" fn(*mut c_void) -> isize;
        type TiffComputeTileFn = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u16) -> u32;
        type TiffReadScanlineFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u16) -> c_int;
        type TiffReadTileFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
        type TiffGetFieldU32Fn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> c_int;
        type TiffGetFieldU16Fn = unsafe extern "C" fn(*mut c_void, u32, *mut u16) -> c_int;

        // SAFETY: All symbol names, C ABI signatures, and TIFF handles match `libtiff.so.6`.
        unsafe {
            let tiff_open = self.tiff.symbol::<TiffOpenFn>("TIFFOpen").unwrap();
            let tiff_close = self.tiff.symbol::<TiffCloseFn>("TIFFClose").unwrap();
            let is_tiled = self.tiff.symbol::<TiffQueryIntFn>("TIFFIsTiled").unwrap();
            let is_bigtiff = self.tiff.symbol::<TiffQueryIntFn>("TIFFIsBigTIFF").unwrap();
            let is_be = self
                .tiff
                .symbol::<TiffQueryIntFn>("TIFFIsBigEndian")
                .unwrap();
            let num_dirs = self
                .tiff
                .symbol::<TiffNumDirsFn>("TIFFNumberOfDirectories")
                .unwrap();
            let scanline_sz = self.tiff.symbol::<TiffSizeFn>("TIFFScanlineSize").unwrap();
            let tile_sz = self.tiff.symbol::<TiffSizeFn>("TIFFTileSize").unwrap();
            let tile_row_sz = self.tiff.symbol::<TiffSizeFn>("TIFFTileRowSize").unwrap();
            let compute_tile = self
                .tiff
                .symbol::<TiffComputeTileFn>("TIFFComputeTile")
                .unwrap();
            let read_scanline = self
                .tiff
                .symbol::<TiffReadScanlineFn>("TIFFReadScanline")
                .unwrap();
            let read_encoded_tile = self
                .tiff
                .symbol::<TiffReadTileFn>("TIFFReadEncodedTile")
                .unwrap();
            let get_u32 = self
                .tiff
                .symbol::<TiffGetFieldU32Fn>("TIFFGetField")
                .unwrap();
            let get_u16 = self
                .tiff
                .symbol::<TiffGetFieldU16Fn>("TIFFGetField")
                .unwrap();

            let tif = (*tiff_open)(c_path.as_ptr(), c_mode.as_ptr());
            assert!(!tif.is_null(), "C TIFFOpen failed on {}", path.display());

            assert_eq!((*num_dirs)(tif), 1);
            assert_eq!((*is_tiled)(tif) != 0, expected_tiled);
            assert_eq!((*is_bigtiff)(tif) != 0, expected_bigtiff);
            assert_eq!((*is_be)(tif) != 0, expected_big_endian);

            let (mut width, mut height) = (0u32, 0u32);
            let (mut comp, mut spp, mut planar) = (0u16, 1u16, 1u16);
            assert_eq!((*get_u32)(tif, tag_ids::IMAGEWIDTH, &raw mut width), 1);
            assert_eq!((*get_u32)(tif, tag_ids::IMAGELENGTH, &raw mut height), 1);
            assert_eq!((*get_u16)(tif, tag_ids::COMPRESSION, &raw mut comp), 1);
            assert_eq!(comp, expected_compression);
            let _ = (*get_u16)(tif, tag_ids::SAMPLESPERPIXEL, &raw mut spp);
            let _ = (*get_u16)(tif, tag_ids::PLANARCONFIG, &raw mut planar);

            let mut out = vec![0u8; (width * height) as usize * spp as usize];
            if expected_tiled {
                let (mut tw, mut th) = (0u32, 0u32);
                assert_eq!((*get_u32)(tif, tag_ids::TILEWIDTH, &raw mut tw), 1);
                assert_eq!((*get_u32)(tif, tag_ids::TILELENGTH, &raw mut th), 1);
                let tsize = usize::try_from((*tile_sz)(tif)).unwrap();
                let trow = usize::try_from((*tile_row_sz)(tif)).unwrap();
                let mut tbuf = vec![0u8; tsize];
                if planar == 2 {
                    for plane in 0..spp {
                        for y in (0..height).step_by(th as usize) {
                            let rows = (height - y).min(th) as usize;
                            for x in (0..width).step_by(tw as usize) {
                                let cols = (width - x).min(tw) as usize;
                                let tile = (*compute_tile)(tif, x, y, 0, plane);
                                let got = (*read_encoded_tile)(
                                    tif,
                                    tile,
                                    tbuf.as_mut_ptr().cast::<c_void>(),
                                    tsize as isize,
                                );
                                assert!(got >= 0);
                                for r in 0..rows {
                                    for c in 0..cols {
                                        let idx = (((y as usize) + r) * (width as usize)
                                            + ((x as usize) + c))
                                            * (spp as usize)
                                            + usize::from(plane);
                                        out[idx] = tbuf[r * trow + c];
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for y in (0..height).step_by(th as usize) {
                        let rows = (height - y).min(th) as usize;
                        for x in (0..width).step_by(tw as usize) {
                            let cols = (width - x).min(tw) as usize;
                            let tile = (*compute_tile)(tif, x, y, 0, 0);
                            let got = (*read_encoded_tile)(
                                tif,
                                tile,
                                tbuf.as_mut_ptr().cast::<c_void>(),
                                tsize as isize,
                            );
                            assert!(got >= 0);
                            for r in 0..rows {
                                let dst_off = (((y as usize) + r) * (width as usize)
                                    + (x as usize))
                                    * (spp as usize);
                                let src_off = r * trow;
                                out[dst_off..dst_off + cols * (spp as usize)].copy_from_slice(
                                    &tbuf[src_off..src_off + cols * (spp as usize)],
                                );
                            }
                        }
                    }
                }
            } else {
                let rsize = usize::try_from((*scanline_sz)(tif)).unwrap();
                let mut rbuf = vec![0u8; rsize];
                if planar == 2 {
                    for plane in 0..spp {
                        for y in 0..height {
                            assert_eq!(
                                (*read_scanline)(tif, rbuf.as_mut_ptr().cast::<c_void>(), y, plane),
                                1
                            );
                            for x in 0..width {
                                out[((y * width + x) as usize) * usize::from(spp)
                                    + usize::from(plane)] = rbuf[x as usize];
                            }
                        }
                    }
                } else {
                    for y in 0..height {
                        assert_eq!(
                            (*read_scanline)(tif, rbuf.as_mut_ptr().cast::<c_void>(), y, 0),
                            1
                        );
                        let row_bytes = (width as usize) * usize::from(spp);
                        let dst_off = (y as usize) * row_bytes;
                        out[dst_off..dst_off + row_bytes].copy_from_slice(&rbuf[..row_bytes]);
                    }
                }
            }

            (*tiff_close)(tif);
            out
        }
    }
}

fn create_rgb_fixture(
    path: &Path,
    width: u32,
    height: u32,
    meta: Option<&GeoTiffMetadata>,
) -> Vec<u8> {
    let io = BoxedIo::new(FileIo::create(path).unwrap());
    let mut tif =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .unwrap();
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .unwrap();
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tif.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    tif.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Rgb as u16]),
    )
    .unwrap();
    tif.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .unwrap();
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
        .unwrap();
    if let Some(m) = meta {
        install_metadata(&mut tif, m).unwrap();
    }

    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        let mut row = Vec::with_capacity((width * 3) as usize);
        for x in 0..width {
            row.push(((x * 13 + y * 5) & 0xFF) as u8);
            row.push(((x * 3 + y * 17) & 0xFF) as u8);
            row.push(((x * 7 + y * 29 + 11) & 0xFF) as u8);
        }
        pixels.extend_from_slice(&row);
        tif.write_scanline(&row, y, 0).unwrap();
    }
    let _ = tif.write_directory().unwrap();
    let _ = tif.close().unwrap();
    pixels
}

#[test]
fn diff_oracle_listgeo_gtif_print_defn_proj4_and_tfw() {
    let base_tiff = LibTiffOracle::open_system().unwrap();
    let base_geotiff = LibGeoTiffOracle::open_system().unwrap();
    assert!(!base_tiff.version().is_empty());
    assert_eq!(base_geotiff.tag_name(33550), "ModelPixelScaleTag");

    let oracle = COracle::open();
    let dir = TempDir::new("gtif");

    let meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        pixel_scale: Some(vec![30.0, 30.0, 0.0]),
        tiepoints: Some(vec![0.0, 0.0, 0.0, 440_720.0, 3_751_320.0, 0.0]),
        transformation: None,
        keys: vec![
            GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1),
            GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 1),
            GeoKeyEntry::ascii(key_ids::GTCitationGeoKey, "Differential Oracle UTM 11N"),
            GeoKeyEntry::short(key_ids::ProjectedCSTypeGeoKey, 32611),
            GeoKeyEntry::short(key_ids::ProjLinearUnitsGeoKey, 9001),
        ],
    };
    let tif_path = dir.file("utm11.tif");
    let _ = create_rgb_fixture(&tif_path, 32, 24, Some(&meta));

    let (c_print, c_defn, c_proj4, c_pts) = oracle.gtif_inspect(&tif_path, &dir.file("c_defn.txt"));

    let mut rust_out_buf = Vec::new();
    listgeo::run(
        &["-proj4".into(), tif_path.to_str().unwrap().into()],
        &mut rust_out_buf,
    )
    .unwrap();
    let rust_out = String::from_utf8(rust_out_buf).unwrap();

    // Compare GTIFPrint block verbatim up to End_Of_Geotiff.
    let c_print_end = c_print.find("End_Of_Geotiff.").unwrap() + "End_Of_Geotiff.".len();
    let r_print_end = rust_out.find("End_Of_Geotiff.").unwrap() + "End_Of_Geotiff.".len();
    assert_eq!(rust_out[..r_print_end], c_print[..c_print_end]);

    // Compare normalized PROJ.4 definition against C GTIFGetProj4Defn
    let rust_proj4 = rust_out
        .lines()
        .find_map(|l| l.strip_prefix("PROJ.4 Definition: "))
        .expect("PROJ.4 line present")
        .trim();
    assert_eq!(rust_proj4, c_proj4.trim());

    // Compare PCS / GCS / Projection Linear Units lines against C GTIFPrintDefnEx
    for key_prefix in [
        "PCS = 32611",
        "GCS: 4326/",
        "Ellipsoid: 7030/",
        "Projection Linear Units: 9001/",
    ] {
        assert!(
            c_defn.contains(key_prefix),
            "expected '{key_prefix}' in C defn:\n{c_defn}"
        );
        assert!(
            rust_out.contains(key_prefix),
            "expected '{key_prefix}' in Rust output:\n{rust_out}"
        );
    }

    // Compare listgeo -tfw output against C GTIFImageToPCS
    listgeo::run(
        &[
            "-tfw".into(),
            "-no_norm".into(),
            tif_path.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let wf = WorldFile::from_file(&dir.file("utm11.tfw")).unwrap();
    let (x0, y0) = c_pts[1]; // (0.5, 0.5)
    let (x1, y1) = c_pts[2]; // (1.5, 0.5)
    let (x2, y2) = c_pts[3]; // (0.5, 1.5)
    assert!((wf.x0 - x0).abs() < 1e-9);
    assert!((wf.y0 - y0).abs() < 1e-9);
    assert!((wf.dx - (x1 - x0)).abs() < 1e-9);
    assert!((wf.rot_y - (y1 - y0)).abs() < 1e-9);
    assert!((wf.rot_x - (x2 - x0)).abs() < 1e-9);
    assert!((wf.dy - (y2 - y0)).abs() < 1e-9);
}

#[test]
fn diff_oracle_geotifcp_and_applygeo_verified_by_c_libtiff_and_libgeotiff() {
    let oracle = COracle::open();
    let dir = TempDir::new("cp_ag");

    let src = dir.file("src.tif");
    let src_pixels = create_rgb_fixture(&src, 45, 37, None);

    // 1. Apply orthogonal .tfw via applygeo and verify C libgeotiff GTIFImageToPCS + C libtiff pixels
    let ortho_tfw = dir.file("ortho.tfw");
    WorldFile::new(12.5, 0.0, 0.0, -12.5, 250_006.25, 4_500_006.25)
        .unwrap()
        .write_file(&ortho_tfw)
        .unwrap();
    let ortho_tif = dir.file("ortho.tif");
    fs::copy(&src, &ortho_tif).unwrap();
    applygeo::apply_file_to_tiff(&ortho_tfw, &ortho_tif).unwrap();
    assert_eq!(
        oracle.tiff_read_all_pixels(&ortho_tif, false, false, false, compression::NONE),
        src_pixels
    );
    let (_, _, _, ortho_pts) = oracle.gtif_inspect(&ortho_tif, &dir.file("ortho_defn.txt"));
    assert!((ortho_pts[1].0 - 250_006.25).abs() < 1e-6);
    assert!((ortho_pts[1].1 - 4_500_006.25).abs() < 1e-6);
    assert!((ortho_pts[0].0 - 250_000.0).abs() < 1e-6);
    assert!((ortho_pts[0].1 - 4_500_012.5).abs() < 1e-6);

    // 2. Apply rotated .tfw via applygeo -> verify C GTIFImageToPCS recovers pixel center & rotation
    let rot_tfw = dir.file("rot.tfw");
    WorldFile::new(10.0, 3.0, -4.0, -10.0, 500_000.0, 4_000_000.0)
        .unwrap()
        .write_file(&rot_tfw)
        .unwrap();
    applygeo::apply_file_to_tiff(&rot_tfw, &ortho_tif).unwrap();
    let (_, _, _, rot_pts) = oracle.gtif_inspect(&ortho_tif, &dir.file("rot_defn.txt"));
    assert!((rot_pts[1].0 - 500_000.0).abs() < 1e-6);
    assert!((rot_pts[1].1 - 4_000_000.0).abs() < 1e-6);
    assert!(((rot_pts[2].0 - rot_pts[1].0) - 10.0).abs() < 1e-6);
    assert!(((rot_pts[2].1 - rot_pts[1].1) + 4.0).abs() < 1e-6);
    assert!(((rot_pts[3].0 - rot_pts[1].0) - 3.0).abs() < 1e-6);
    assert!(((rot_pts[3].1 - rot_pts[1].1) + 10.0).abs() < 1e-6);

    // 3. Re-encode with geotifcp: tiled + separate + LZW:2 + BigTIFF (-8) + -4 + -e
    let out_tiled_big = dir.file("out_tiled_big.tif");
    let cp_status = Command::new(env!("CARGO_BIN_EXE_geotifcp"))
        .args([
            "-4",
            "+proj=utm +zone=18 +datum=WGS84",
            "-e",
            rot_tfw.to_str().unwrap(),
            "-c",
            "lzw:2",
            "-p",
            "separate",
            "-t",
            "16",
            "16",
            "-8",
            src.to_str().unwrap(),
            out_tiled_big.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(cp_status.success());

    assert_eq!(
        oracle.tiff_read_all_pixels(&out_tiled_big, true, true, false, compression::LZW),
        src_pixels
    );
    let (_, _, c_proj4_18, c_pts_18) =
        oracle.gtif_inspect(&out_tiled_big, &dir.file("out18_defn.txt"));
    let mut r_proj4_18_buf = Vec::new();
    listgeo::run(
        &["-proj4".into(), out_tiled_big.to_str().unwrap().into()],
        &mut r_proj4_18_buf,
    )
    .unwrap();
    let r_proj4_18 = String::from_utf8(r_proj4_18_buf)
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix("PROJ.4 Definition: "))
        .unwrap()
        .trim()
        .to_owned();
    assert!(c_proj4_18.contains("+proj=tmerc"));
    assert!(c_proj4_18.contains("+lon_0=-75.000000000"));
    assert!(r_proj4_18.contains("+proj=tmerc"));
    assert!(r_proj4_18.contains("+lon_0=-75.000000000"));
    assert!((c_pts_18[1].0 - 500_000.0).abs() < 1e-6);
    assert!((c_pts_18[1].1 - 4_000_000.0).abs() < 1e-6);

    // 4. Re-encode PackBits + big-endian + stripped + contig back from tiled BigTIFF
    let out_pack_be = dir.file("out_pack_be.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "packbits".into(),
            "-p".into(),
            "contig".into(),
            "-s".into(),
            "-r".into(),
            "12".into(),
            "-B".into(),
            out_tiled_big.to_str().unwrap().into(),
            out_pack_be.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(
        oracle.tiff_read_all_pixels(&out_pack_be, false, false, true, compression::PACKBITS),
        src_pixels
    );
}

#[test]
fn diff_oracle_pixel_is_point_parity_with_c_libgeotiff() {
    let oracle = COracle::open();
    let dir = TempDir::new("pixel_is_point");

    let meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        pixel_scale: Some(vec![30.0, 30.0, 0.0]),
        tiepoints: Some(vec![0.0, 0.0, 0.0, 440_720.0, 3_751_320.0, 0.0]),
        transformation: None,
        keys: vec![
            GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1),
            GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 2),
            GeoKeyEntry::short(key_ids::ProjectedCSTypeGeoKey, 32611),
            GeoKeyEntry::short(key_ids::ProjLinearUnitsGeoKey, 9001),
        ],
    };
    let tif = dir.file("point.tif");
    let _ = create_rgb_fixture(&tif, 12, 10, Some(&meta));

    // 1. listgeo -tfw & listgeo corners on PixelIsPoint must match C GTIFImageToPCS.
    let (_, _, _, c_pts) = oracle.gtif_inspect(&tif, &dir.file("pt_defn.txt"));
    listgeo::run(
        &["-tfw".into(), tif.to_str().unwrap().into()],
        &mut Vec::new(),
    )
    .unwrap();
    let wf = WorldFile::from_file(&dir.file("point.tfw")).unwrap();
    assert!((wf.x0 - c_pts[0].0).abs() < 1e-6);
    assert!((wf.y0 - c_pts[0].1).abs() < 1e-6);

    let mut lg_out = Vec::new();
    listgeo::run(&[tif.to_str().unwrap().into()], &mut lg_out).unwrap();
    let lg_str = String::from_utf8(lg_out).unwrap();
    // Upper Left corner is (-0.5, -0.5) relative to (0,0) center c_pts[0].
    let expected_ul_x = c_pts[0].0 - 0.5 * (c_pts[2].0 - c_pts[1].0);
    let expected_ul_y = c_pts[0].1 - 0.5 * (c_pts[3].1 - c_pts[1].1);
    assert!(
        lg_str.contains(&format!("{expected_ul_x:11.3},{expected_ul_y:11.3}")),
        "expected PixelIsPoint UL ({expected_ul_x:.3},{expected_ul_y:.3}) in:\n{lg_str}"
    );

    // 2. applygeo ortho .tfw on PixelIsPoint -> C GTIFImageToPCS(0,0) == (x0, y0).
    let ortho_tfw = dir.file("ortho.tfw");
    WorldFile::new(12.5, 0.0, 0.0, -12.5, 250_000.0, 4_500_000.0)
        .unwrap()
        .write_file(&ortho_tfw)
        .unwrap();
    applygeo::apply_file_to_tiff(&ortho_tfw, &tif).unwrap();
    let (_, _, _, ortho_pts) = oracle.gtif_inspect(&tif, &dir.file("ortho_pt_defn.txt"));
    assert!((ortho_pts[0].0 - 250_000.0).abs() < 1e-6);
    assert!((ortho_pts[0].1 - 4_500_000.0).abs() < 1e-6);
    assert!(((ortho_pts[2].0 - ortho_pts[1].0) - 12.5).abs() < 1e-6);
    assert!(((ortho_pts[3].1 - ortho_pts[1].1) + 12.5).abs() < 1e-6);

    // 3. applygeo rotated .tfw on PixelIsPoint -> C GTIFImageToPCS(0,0) == (500000, 4000000) + rotation.
    let rot_tfw = dir.file("rot.tfw");
    WorldFile::new(10.0, 3.0, -4.0, -10.0, 500_000.0, 4_000_000.0)
        .unwrap()
        .write_file(&rot_tfw)
        .unwrap();
    applygeo::apply_file_to_tiff(&rot_tfw, &tif).unwrap();
    let (_, _, _, rot_pts) = oracle.gtif_inspect(&tif, &dir.file("rot_pt_defn.txt"));
    assert!((rot_pts[0].0 - 500_000.0).abs() < 1e-6);
    assert!((rot_pts[0].1 - 4_000_000.0).abs() < 1e-6);
    assert!(((rot_pts[2].0 - rot_pts[1].0) - 10.0).abs() < 1e-6);
    assert!(((rot_pts[2].1 - rot_pts[1].1) + 4.0).abs() < 1e-6);
    assert!(((rot_pts[3].0 - rot_pts[1].0) - 3.0).abs() < 1e-6);
    assert!(((rot_pts[3].1 - rot_pts[1].1) + 10.0).abs() < 1e-6);
}
