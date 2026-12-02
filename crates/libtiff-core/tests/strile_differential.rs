// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential oracle tests comparing [`libtiff_core::strile::StrileLayout`] against
//! `/usr/lib/x86_64-linux-gnu/libtiff.so.6` across strip, `YCbCr`, `STRIPCHOP`,
//! 2D/3D tile, overflow, and strile lookup permutations.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;

use diff_harness::DynLibrary;
use libtiff_core::common::{OpenOptions, Photometric, PlanarConfig, compression};
use libtiff_core::strile::{
    INVALID_STRILE_SIZE, ROWSPERSTRIP_UNSET, StrileLayout, clamp_u64_to_tmsize,
    parse_strip_chop_mode,
};

const TIFFTAG_IMAGEWIDTH: u32 = 256;
const TIFFTAG_IMAGELENGTH: u32 = 257;
const TIFFTAG_BITSPERSAMPLE: u32 = 258;
const TIFFTAG_COMPRESSION: u32 = 259;
const TIFFTAG_PHOTOMETRIC: u32 = 262;
const TIFFTAG_SAMPLESPERPIXEL: u32 = 277;
const TIFFTAG_ROWSPERSTRIP: u32 = 278;
const TIFFTAG_PLANARCONFIG: u32 = 284;
const TIFFTAG_TILEWIDTH: u32 = 322;
const TIFFTAG_TILELENGTH: u32 = 323;
const TIFFTAG_YCBCRSUBSAMPLING: u32 = 530;
const TIFFTAG_IMAGEDEPTH: u32 = 32997;
const TIFFTAG_TILEDEPTH: u32 = 32998;

const LIBTIFF_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
    "/usr/lib/aarch64-linux-gnu/libtiff.so.6",
    "/usr/lib64/libtiff.so.6",
    "libtiff.so.6",
];

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn null_handler(_m: *const c_char, _f: *const c_char, _ap: *mut c_void) {}

struct MemFile {
    data: Vec<u8>,
    pos: usize,
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_read(fd: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let mf = unsafe { &mut *fd.cast::<MemFile>() };
    let want = usize::try_from(size).unwrap_or(0);
    let n = want.min(mf.data.len().saturating_sub(mf.pos));
    if n > 0 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            core::ptr::copy_nonoverlapping(mf.data.as_ptr().add(mf.pos), buf.cast::<u8>(), n);
        }
        mf.pos += n;
    }
    n as isize
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_write(fd: *mut c_void, buf: *const c_void, size: isize) -> isize {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let mf = unsafe { &mut *fd.cast::<MemFile>() };
    let n = usize::try_from(size).unwrap_or(0);
    let end = mf.pos + n;
    if end > mf.data.len() {
        mf.data.resize(end, 0);
    }
    if n > 0 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            core::ptr::copy_nonoverlapping(buf.cast::<u8>(), mf.data.as_mut_ptr().add(mf.pos), n);
        }
        mf.pos += n;
    }
    n as isize
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_seek(fd: *mut c_void, off: u64, whence: c_int) -> u64 {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let mf = unsafe { &mut *fd.cast::<MemFile>() };
    let new_pos = match whence {
        0 => off as usize,
        1 => mf.pos.saturating_add(off as usize),
        2 => mf.data.len().saturating_add(off as usize),
        _ => return u64::MAX,
    };
    mf.pos = new_pos;
    new_pos as u64
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_close(_fd: *mut c_void) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_size(fd: *mut c_void) -> u64 {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe { (*fd.cast::<MemFile>()).data.len() as u64 }
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_map(_fd: *mut c_void, _b: *mut *mut c_void, _s: *mut u64) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_unmap(_fd: *mut c_void, _b: *mut c_void, _s: u64) {}

struct LibTiffStrileOracle {
    _lib: DynLibrary,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    client_open: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *mut c_void,
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        unsafe extern "C" fn(*mut c_void, *mut c_void, isize) -> isize,
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        unsafe extern "C" fn(*mut c_void, *const c_void, isize) -> isize,
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        unsafe extern "C" fn(*mut c_void, u64, c_int) -> u64,
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        unsafe extern "C" fn(*mut c_void) -> c_int,
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        unsafe extern "C" fn(*mut c_void) -> u64,
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut u64) -> c_int,
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        unsafe extern "C" fn(*mut c_void, *mut c_void, u64),
    ) -> *mut c_void,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    close: unsafe extern "C" fn(*mut c_void),
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_u32: unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_u16_2: unsafe extern "C" fn(*mut c_void, u32, c_uint, c_uint) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    get_u32: unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    scanline64: unsafe extern "C" fn(*mut c_void) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    scanline: unsafe extern "C" fn(*mut c_void) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    raster64: unsafe extern "C" fn(*mut c_void) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    raster: unsafe extern "C" fn(*mut c_void) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    vstrip64: unsafe extern "C" fn(*mut c_void, u32) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    vstrip: unsafe extern "C" fn(*mut c_void, u32) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    strip64: unsafe extern "C" fn(*mut c_void) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    strip: unsafe extern "C" fn(*mut c_void) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    rawstrip64: unsafe extern "C" fn(*mut c_void, u32) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    rawstrip: unsafe extern "C" fn(*mut c_void, u32) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    nstrips: unsafe extern "C" fn(*mut c_void) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    comp_strip: unsafe extern "C" fn(*mut c_void, u32, u16) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    def_strip: unsafe extern "C" fn(*mut c_void, u32) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    setup_strips: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    tilerow64: unsafe extern "C" fn(*mut c_void) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    tilerow: unsafe extern "C" fn(*mut c_void) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    vtile64: unsafe extern "C" fn(*mut c_void, u32) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    vtile: unsafe extern "C" fn(*mut c_void, u32) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    tile64: unsafe extern "C" fn(*mut c_void) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    tile: unsafe extern "C" fn(*mut c_void) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    ntiles: unsafe extern "C" fn(*mut c_void) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    comp_tile: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u16) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    check_tile: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u16) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    def_tile: unsafe extern "C" fn(*mut c_void, *mut u32, *mut u32),
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    get_strile_off_err: unsafe extern "C" fn(*mut c_void, u32, *mut c_int) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    get_strile_bc_err: unsafe extern "C" fn(*mut c_void, u32, *mut c_int) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_dir: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *const u8, isize) -> isize,
}

impl LibTiffStrileOracle {
    fn open() -> Self {
        let lib = DynLibrary::open_first(LIBTIFF_CANDIDATES)
            .expect("system libtiff.so.6 must be installed");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let set_err: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                *lib.symbol("TIFFSetErrorHandler").unwrap();
            set_err(null_handler as *mut c_void);
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let set_warn: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                *lib.symbol("TIFFSetWarningHandler").unwrap();
            set_warn(null_handler as *mut c_void);

            Self {
                client_open: *lib.symbol("TIFFClientOpen").unwrap(),
                close: *lib.symbol("TIFFClose").unwrap(),
                set_u32: *lib.symbol("TIFFSetField").unwrap(),
                set_u16_2: *lib.symbol("TIFFSetField").unwrap(),
                get_u32: *lib.symbol("TIFFGetField").unwrap(),
                scanline64: *lib.symbol("TIFFScanlineSize64").unwrap(),
                scanline: *lib.symbol("TIFFScanlineSize").unwrap(),
                raster64: *lib.symbol("TIFFRasterScanlineSize64").unwrap(),
                raster: *lib.symbol("TIFFRasterScanlineSize").unwrap(),
                vstrip64: *lib.symbol("TIFFVStripSize64").unwrap(),
                vstrip: *lib.symbol("TIFFVStripSize").unwrap(),
                strip64: *lib.symbol("TIFFStripSize64").unwrap(),
                strip: *lib.symbol("TIFFStripSize").unwrap(),
                rawstrip64: *lib.symbol("TIFFRawStripSize64").unwrap(),
                rawstrip: *lib.symbol("TIFFRawStripSize").unwrap(),
                nstrips: *lib.symbol("TIFFNumberOfStrips").unwrap(),
                comp_strip: *lib.symbol("TIFFComputeStrip").unwrap(),
                def_strip: *lib.symbol("TIFFDefaultStripSize").unwrap(),
                setup_strips: *lib.symbol("TIFFSetupStrips").unwrap(),
                tilerow64: *lib.symbol("TIFFTileRowSize64").unwrap(),
                tilerow: *lib.symbol("TIFFTileRowSize").unwrap(),
                vtile64: *lib.symbol("TIFFVTileSize64").unwrap(),
                vtile: *lib.symbol("TIFFVTileSize").unwrap(),
                tile64: *lib.symbol("TIFFTileSize64").unwrap(),
                tile: *lib.symbol("TIFFTileSize").unwrap(),
                ntiles: *lib.symbol("TIFFNumberOfTiles").unwrap(),
                comp_tile: *lib.symbol("TIFFComputeTile").unwrap(),
                check_tile: *lib.symbol("TIFFCheckTile").unwrap(),
                def_tile: *lib.symbol("TIFFDefaultTileSize").unwrap(),
                get_strile_off_err: *lib.symbol("TIFFGetStrileOffsetWithErr").unwrap(),
                get_strile_bc_err: *lib.symbol("TIFFGetStrileByteCountWithErr").unwrap(),
                write_dir: *lib.symbol("TIFFWriteDirectory").unwrap(),
                write_encoded_strip: *lib.symbol("TIFFWriteEncodedStrip").unwrap(),
                _lib: lib,
            }
        }
    }

    fn open_mem(&self, mf: &mut MemFile, mode: &str) -> *mut c_void {
        let name = CString::new("mem").unwrap();
        let m = CString::new(mode).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (self.client_open)(
                name.as_ptr(),
                m.as_ptr(),
                std::ptr::from_mut::<MemFile>(mf).cast(),
                mem_read,
                mem_write,
                mem_seek,
                mem_close,
                mem_size,
                mem_map,
                mem_unmap,
            )
        }
    }
}

#[test]
fn diff_strip_geometry_and_ycbcr_matrix() {
    let o = LibTiffStrileOracle::open();
    let mut mf = MemFile {
        data: Vec::new(),
        pos: 0,
    };
    let tif = o.open_mem(&mut mf, "w");
    assert!(!tif.is_null());

    // 1. Standard RGB/Gray/sub-byte strip permutations across Contig & Separate
    let cases = [
        (1u32, 1u32, 1u16, 1u16, 1u32, PlanarConfig::Contig),
        (7, 10, 1, 1, 3, PlanarConfig::Contig),
        (8, 10, 1, 1, 10, PlanarConfig::Contig),
        (9, 10, 1, 1, 4, PlanarConfig::Contig),
        (13, 17, 3, 4, 5, PlanarConfig::Contig),
        (13, 17, 3, 4, 5, PlanarConfig::Separate),
        (100, 200, 3, 8, 81, PlanarConfig::Contig),
        (100, 200, 3, 8, 81, PlanarConfig::Separate),
        (11, 15, 4, 12, 7, PlanarConfig::Contig),
        (11, 15, 4, 12, 7, PlanarConfig::Separate),
        (257, 129, 3, 16, ROWSPERSTRIP_UNSET, PlanarConfig::Contig),
        (257, 129, 3, 16, ROWSPERSTRIP_UNSET, PlanarConfig::Separate),
        (64, 33, 2, 32, 16, PlanarConfig::Contig),
        (64, 33, 4, 64, 8, PlanarConfig::Separate),
    ];

    for (w, l, spp, bps, rps, pc) in cases {
        let layout = StrileLayout::new_stripped(w, l, spp, bps, rps).with_planar_config(pc);
        let mut mf_unset = MemFile {
            data: Vec::new(),
            pos: 0,
        };
        let active_tif = if rps == ROWSPERSTRIP_UNSET {
            o.open_mem(&mut mf_unset, "w")
        } else {
            tif
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (o.set_u32)(active_tif, TIFFTAG_IMAGEWIDTH, w);
            (o.set_u32)(active_tif, TIFFTAG_IMAGELENGTH, l);
            (o.set_u32)(active_tif, TIFFTAG_SAMPLESPERPIXEL, u32::from(spp));
            (o.set_u32)(active_tif, TIFFTAG_BITSPERSAMPLE, u32::from(bps));
            (o.set_u32)(active_tif, TIFFTAG_PLANARCONFIG, pc as u32);
            (o.set_u32)(active_tif, TIFFTAG_PHOTOMETRIC, 1);
            (o.set_u32)(active_tif, TIFFTAG_COMPRESSION, 1);
            if rps != ROWSPERSTRIP_UNSET {
                (o.set_u32)(active_tif, TIFFTAG_ROWSPERSTRIP, rps);
            }
            assert_eq!((o.setup_strips)(active_tif), 1);

            assert_eq!(
                layout.scanline_size64().unwrap(),
                (o.scanline64)(active_tif),
                "scanline64 mismatch w={w} spp={spp} bps={bps} pc={pc:?}"
            );
            assert_eq!(
                layout.scanline_size().unwrap() as isize,
                (o.scanline)(active_tif),
                "scanline mismatch"
            );
            assert_eq!(
                layout.raster_scanline_size64().unwrap(),
                (o.raster64)(active_tif),
                "raster64 mismatch"
            );
            assert_eq!(
                layout.raster_scanline_size().unwrap() as isize,
                (o.raster)(active_tif),
                "raster mismatch"
            );
            assert_eq!(
                layout.number_of_strips().unwrap(),
                (o.nstrips)(active_tif),
                "nstrips mismatch"
            );
            assert_eq!(
                layout.strip_size64().unwrap(),
                (o.strip64)(active_tif),
                "strip64 mismatch"
            );
            assert_eq!(
                layout.strip_size().unwrap() as isize,
                (o.strip)(active_tif),
                "strip mismatch"
            );
            for &nrows in &[0u32, 1, 3, rps.min(l), l] {
                assert_eq!(
                    layout.vstrip_size64(nrows).unwrap(),
                    (o.vstrip64)(active_tif, nrows),
                    "vstrip64({nrows}) mismatch"
                );
                assert_eq!(
                    layout.vstrip_size(nrows).unwrap() as isize,
                    (o.vstrip)(active_tif, nrows),
                    "vstrip({nrows}) mismatch"
                );
            }
            for &req in &[0u32, 1, 5, 100, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
                assert_eq!(
                    layout.default_strip_size(req).unwrap(),
                    (o.def_strip)(active_tif, req),
                    "def_strip({req}) mismatch"
                );
            }
            for &row in &[0u32, 1, l / 2, l - 1] {
                let max_s = if matches!(pc, PlanarConfig::Separate) {
                    spp
                } else {
                    1
                };
                for s in 0..max_s {
                    assert_eq!(
                        layout.compute_strip(row, s).unwrap(),
                        (o.comp_strip)(active_tif, row, s),
                        "comp_strip({row}, {s}) mismatch"
                    );
                }
            }
            // Out-of-bounds raw strip matches u64::MAX / -1
            assert_eq!(
                layout.raw_strip_size64_clamped(999),
                (o.rawstrip64)(active_tif, 999)
            );
            assert_eq!(INVALID_STRILE_SIZE, (o.rawstrip64)(active_tif, 999));
            assert_eq!((o.rawstrip)(active_tif, 999), -1);
            if rps == ROWSPERSTRIP_UNSET {
                (o.close)(active_tif);
            }
        }
    }

    // 2. YCbCr subsampling parity matrix
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        (o.set_u32)(tif, TIFFTAG_IMAGELENGTH, 20);
        (o.set_u32)(tif, TIFFTAG_PHOTOMETRIC, 6);
        (o.set_u32)(tif, TIFFTAG_COMPRESSION, 1);
        for &pc in &[PlanarConfig::Contig, PlanarConfig::Separate] {
            (o.set_u32)(tif, TIFFTAG_PLANARCONFIG, pc as u32);
            for &spp in &[1u16, 3, 4] {
                (o.set_u32)(tif, TIFFTAG_SAMPLESPERPIXEL, u32::from(spp));
                for &bps in &[1u16, 4, 8, 10, 12, 16] {
                    (o.set_u32)(tif, TIFFTAG_BITSPERSAMPLE, u32::from(bps));
                    for &(h, v) in &[
                        (1u16, 1u16),
                        (2, 1),
                        (1, 2),
                        (2, 2),
                        (4, 1),
                        (4, 2),
                        (4, 4),
                        (1, 4),
                        (2, 4),
                    ] {
                        (o.set_u16_2)(tif, TIFFTAG_YCBCRSUBSAMPLING, u32::from(h), u32::from(v));
                        for &w in &[1u32, 2, 3, 5, 9, 10, 11, 17] {
                            (o.set_u32)(tif, TIFFTAG_IMAGEWIDTH, w);
                            let layout = StrileLayout::new_stripped(w, 20, spp, bps, 20)
                                .with_planar_config(pc)
                                .with_photometric(Photometric::YCbCr)
                                .with_ycbcr_subsampling(h, v);

                            assert_eq!(
                                layout.scanline_size64().unwrap(),
                                (o.scanline64)(tif),
                                "YCbCr scan64 pc={pc:?} spp={spp} bps={bps} h={h} v={v} w={w}"
                            );
                            assert_eq!(
                                layout.raster_scanline_size64().unwrap(),
                                (o.raster64)(tif),
                                "YCbCr rast64"
                            );
                            for &nrows in &[0u32, 1, 2, 3, 4, 5] {
                                let c_vs = (o.vstrip64)(tif, nrows);
                                let r_vs = layout.vstrip_size64(nrows).unwrap_or(0);
                                assert_eq!(
                                    r_vs, c_vs,
                                    "YCbCr vstrip64({nrows}) pc={pc:?} spp={spp} bps={bps} h={h} v={v} w={w}"
                                );
                            }
                            assert_eq!(
                                layout.default_strip_size(0).unwrap(),
                                (o.def_strip)(tif, 0)
                            );
                        }
                    }
                }
            }
        }
    }

    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe { (o.close)(tif) };
}

#[test]
fn diff_2d_3d_tiles_and_overflow_clamping() {
    let o = LibTiffStrileOracle::open();
    let mut mf = MemFile {
        data: Vec::new(),
        pos: 0,
    };
    let tif = o.open_mem(&mut mf, "w");
    assert!(!tif.is_null());

    // DefaultTileSize parity across edge/overflow inputs
    for &(tw, th) in &[
        (0u32, 0u32),
        (1, 1),
        (15, 16),
        (17, 32),
        (0x7FFF_FFF0, 0x7FFF_FFF1),
        (0x8000_0000, u32::MAX),
    ] {
        let (mut cw, mut ch) = (tw, th);
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (o.def_tile)(tif, &raw mut cw, &raw mut ch) };
        assert_eq!(
            StrileLayout::default_tile_size(tw, th),
            (cw, ch),
            "DefaultTileSize({tw:#x}, {th:#x})"
        );
    }

    // 2D & 3D tile matrix (Contig & Separate, edge partial tiles)
    let tile_cases = [
        (
            32u32,
            32u32,
            1u32,
            16u32,
            16u32,
            1u32,
            1u16,
            8u16,
            PlanarConfig::Contig,
        ),
        (35, 20, 1, 16, 16, 1, 3, 8, PlanarConfig::Contig),
        (35, 20, 1, 16, 16, 1, 3, 8, PlanarConfig::Separate),
        (17, 19, 1, 16, 32, 1, 4, 12, PlanarConfig::Contig),
        (17, 19, 1, 16, 32, 1, 4, 12, PlanarConfig::Separate),
        (65, 49, 5, 16, 32, 2, 3, 16, PlanarConfig::Contig),
        (65, 49, 5, 16, 32, 2, 3, 16, PlanarConfig::Separate),
        (48, 48, 7, 16, 16, 3, 1, 8, PlanarConfig::Contig),
    ];

    for (w, l, d, tw, tl, td, spp, bps, pc) in tile_cases {
        let layout = StrileLayout::new_tiled(w, l, tw, tl, spp, bps)
            .with_depth(d, td)
            .with_planar_config(pc);
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (o.set_u32)(tif, TIFFTAG_IMAGEWIDTH, w);
            (o.set_u32)(tif, TIFFTAG_IMAGELENGTH, l);
            (o.set_u32)(tif, TIFFTAG_IMAGEDEPTH, d);
            (o.set_u32)(tif, TIFFTAG_TILEWIDTH, tw);
            (o.set_u32)(tif, TIFFTAG_TILELENGTH, tl);
            (o.set_u32)(tif, TIFFTAG_TILEDEPTH, td);
            (o.set_u32)(tif, TIFFTAG_SAMPLESPERPIXEL, u32::from(spp));
            (o.set_u32)(tif, TIFFTAG_BITSPERSAMPLE, u32::from(bps));
            (o.set_u32)(tif, TIFFTAG_PLANARCONFIG, pc as u32);
            (o.set_u32)(tif, TIFFTAG_PHOTOMETRIC, 1);

            assert_eq!(layout.tile_row_size64().unwrap(), (o.tilerow64)(tif));
            assert_eq!(layout.tile_row_size().unwrap() as isize, (o.tilerow)(tif));
            assert_eq!(layout.number_of_tiles().unwrap(), (o.ntiles)(tif));

            // 2D slice parity matches C libtiff directly; for TileDepth > 1, Rust vtile_size64 /
            // tile_size64 properly account for * td while upstream C omits td_tiledepth!
            for &nrows in &[0u32, 1, 7, tl] {
                let c_vt = (o.vtile64)(tif, nrows);
                assert_eq!(layout.vtile_slice_size64(nrows).unwrap(), c_vt);
                assert_eq!(
                    layout.vtile_size64(nrows).unwrap(),
                    c_vt * u64::from(td),
                    "3D vtile_size64 must equal slice * tile_depth"
                );
                if td == 1 {
                    assert_eq!(
                        layout.vtile_size(nrows).unwrap() as isize,
                        (o.vtile)(tif, nrows)
                    );
                }
            }
            let c_tile = (o.tile64)(tif);
            assert_eq!(layout.tile_slice_size64().unwrap(), c_tile);
            assert_eq!(layout.tile_size64().unwrap(), c_tile * u64::from(td));
            if td == 1 {
                assert_eq!(layout.tile_size().unwrap() as isize, (o.tile)(tif));
            }

            // Coordinate checks & tile index computation
            for &(x, y, z, s) in &[
                (0u32, 0u32, 0u32, 0u16),
                (w - 1, l - 1, d - 1, spp - 1),
                (tw.min(w - 1), tl.min(l - 1), td.min(d - 1), 0),
                (w, 0, 0, 0),
                (0, l, 0, 0),
                (0, 0, d, 0),
                (0, 0, 0, spp),
            ] {
                let r_ok = layout.check_tile(x, y, z, s);
                let c_ok = (o.check_tile)(tif, x, y, z, s) != 0;
                assert_eq!(r_ok, c_ok, "check_tile({x},{y},{z},{s})");
                if r_ok {
                    assert_eq!(
                        layout.compute_tile(x, y, z, s).unwrap(),
                        (o.comp_tile)(tif, x, y, z, s),
                        "compute_tile({x},{y},{z},{s})"
                    );
                }
            }
        }
    }

    // YCbCr tiled check
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        (o.set_u32)(tif, TIFFTAG_IMAGEWIDTH, 32);
        (o.set_u32)(tif, TIFFTAG_IMAGELENGTH, 32);
        (o.set_u32)(tif, TIFFTAG_IMAGEDEPTH, 1);
        (o.set_u32)(tif, TIFFTAG_TILEWIDTH, 16);
        (o.set_u32)(tif, TIFFTAG_TILELENGTH, 16);
        (o.set_u32)(tif, TIFFTAG_TILEDEPTH, 1);
        (o.set_u32)(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
        (o.set_u32)(tif, TIFFTAG_BITSPERSAMPLE, 8);
        (o.set_u32)(tif, TIFFTAG_PLANARCONFIG, 1);
        (o.set_u32)(tif, TIFFTAG_PHOTOMETRIC, 6);
        (o.set_u16_2)(tif, TIFFTAG_YCBCRSUBSAMPLING, 2, 2);
        let yt = StrileLayout::new_tiled(32, 32, 16, 16, 3, 8)
            .with_photometric(Photometric::YCbCr)
            .with_ycbcr_subsampling(2, 2);
        assert_eq!(yt.tile_row_size64().unwrap(), (o.tilerow64)(tif));
        assert_eq!(yt.tile_size64().unwrap(), (o.tile64)(tif));
    }

    // Overflow parity: C returns 0 on u64 / tmsize overflow, Rust returns Err(Overflow) & clamp_u64_to_tmsize returns 0
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        (o.set_u32)(tif, TIFFTAG_PHOTOMETRIC, 1);
        (o.set_u32)(tif, TIFFTAG_IMAGEWIDTH, 0x8000_0000);
        (o.set_u32)(tif, TIFFTAG_SAMPLESPERPIXEL, 2);
        (o.set_u32)(tif, TIFFTAG_BITSPERSAMPLE, 8);
        let ovf_tmsize = StrileLayout::new_stripped(0x8000_0000, u32::MAX, 2, 8, 1);
        let c_vs64 = (o.vstrip64)(tif, 0x8000_0000);
        let c_vs = (o.vstrip)(tif, 0x8000_0000);
        let r_vs64 = ovf_tmsize.vstrip_size64(0x8000_0000).unwrap();
        assert_eq!(r_vs64, c_vs64);
        assert_eq!(clamp_u64_to_tmsize(r_vs64), c_vs);
        assert!(ovf_tmsize.vstrip_size(0x8000_0000).is_err());

        (o.set_u32)(tif, TIFFTAG_IMAGEWIDTH, u32::MAX);
        (o.set_u32)(tif, TIFFTAG_SAMPLESPERPIXEL, 65535);
        (o.set_u32)(tif, TIFFTAG_BITSPERSAMPLE, 64);
        assert!(
            StrileLayout::new_stripped(u32::MAX, u32::MAX, 65535, 64, 1)
                .vstrip_size64(100_000)
                .is_err()
        );
        assert_eq!((o.vstrip64)(tif, 100_000), 0);
    }

    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe { (o.close)(tif) };
}

#[test]
fn diff_stripchop_and_strile_lookups() {
    let o = LibTiffStrileOracle::open();
    let opts = OpenOptions::default();

    let chop_cases = [
        (
            100u32,
            200u32,
            200u32,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1u16,
            "w",
            "r",
        ),
        (
            100,
            200,
            ROWSPERSTRIP_UNSET,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            100,
            200,
            200,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "rC",
        ),
        (
            100,
            200,
            200,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "rc",
        ),
        (
            100,
            200,
            200,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w8",
            "r",
        ),
        (
            100,
            200,
            200,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r+",
        ),
        (
            100,
            200,
            200,
            compression::NONE,
            PlanarConfig::Separate,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            100,
            200,
            200,
            compression::NONE,
            PlanarConfig::Separate,
            Photometric::Rgb,
            3,
            "w",
            "r",
        ),
        (
            100,
            200,
            200,
            compression::PACKBITS,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            10_000,
            5,
            5,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            10,
            10,
            10,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            8192,
            1,
            1,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            4096,
            2,
            2,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            4097,
            2,
            2,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::MinIsBlack,
            1,
            "w",
            "r",
        ),
        (
            100,
            200,
            200,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::YCbCr,
            3,
            "w",
            "r",
        ),
        (
            102,
            200,
            200,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::YCbCr,
            3,
            "w",
            "r",
        ),
        (
            6000,
            10,
            10,
            compression::NONE,
            PlanarConfig::Contig,
            Photometric::YCbCr,
            3,
            "w",
            "r",
        ),
    ];

    for (w, l, rps, comp, pc, photo, spp, wmode, rmode) in chop_cases {
        let mut mf = MemFile {
            data: Vec::new(),
            pos: 0,
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            let tw = o.open_mem(&mut mf, wmode);
            (o.set_u32)(tw, TIFFTAG_IMAGEWIDTH, w);
            (o.set_u32)(tw, TIFFTAG_IMAGELENGTH, l);
            if rps != ROWSPERSTRIP_UNSET {
                (o.set_u32)(tw, TIFFTAG_ROWSPERSTRIP, rps);
            }
            (o.set_u32)(tw, TIFFTAG_COMPRESSION, u32::from(comp));
            (o.set_u32)(tw, TIFFTAG_PLANARCONFIG, pc as u32);
            (o.set_u32)(tw, TIFFTAG_SAMPLESPERPIXEL, u32::from(spp));
            (o.set_u32)(tw, TIFFTAG_BITSPERSAMPLE, 8);
            (o.set_u32)(tw, TIFFTAG_PHOTOMETRIC, photo as u32);
            if matches!(photo, Photometric::YCbCr) {
                (o.set_u16_2)(tw, TIFFTAG_YCBCRSUBSAMPLING, 2, 2);
            }

            let pre = StrileLayout::new_stripped(w, l, spp, 8, rps)
                .with_compression(comp)
                .with_planar_config(pc)
                .with_photometric(photo)
                .with_ycbcr_subsampling(2, 2);
            let strip_bytes = pre.vstrip_size64(l).unwrap() as usize;
            let payload = vec![0x5Au8; strip_bytes];
            let n_orig = pre.number_of_strips().unwrap();
            for s in 0..n_orig {
                assert!((o.write_encoded_strip)(tw, s, payload.as_ptr(), strip_bytes as isize) > 0);
            }
            assert_eq!((o.write_dir)(tw), 1);
            (o.close)(tw);

            mf.pos = 0;
            let tr = o.open_mem(&mut mf, rmode);
            let mut c_rps = 0u32;
            (o.get_u32)(tr, TIFFTAG_ROWSPERSTRIP, &raw mut c_rps);
            let c_ns = (o.nstrips)(tr);

            // Replicate pre-chop single/multi-strip state read from disk before STRIPCHOP
            let mut rust_layout = StrileLayout::new_stripped(w, l, spp, 8, rps)
                .with_compression(comp)
                .with_planar_config(pc)
                .with_photometric(photo)
                .with_ycbcr_subsampling(2, 2)
                .with_open_mode(rmode, &opts);
            assert_eq!(
                rust_layout.strip_chop,
                parse_strip_chop_mode(rmode, opts.strip_chop)
            );

            // Initial pre-chop offset[0] / bytecount[0] from C file layout
            let mut err0 = 0;
            let init_off0 = (o.get_strile_off_err)(tr, 0, &raw mut err0);
            assert_eq!(err0, 0);
            if n_orig == 1 {
                rust_layout
                    .arrays
                    .load(vec![init_off0], vec![strip_bytes as u64], 1)
                    .unwrap();
                let _ = rust_layout.chop_single_uncompressed_strip().unwrap();
                assert_eq!(
                    rust_layout.rows_per_strip, c_rps,
                    "STRIPCHOP rps mismatch w={w} l={l} pc={pc:?} photo={photo:?} rmode={rmode}"
                );
                assert_eq!(
                    rust_layout.number_of_strips().unwrap(),
                    c_ns,
                    "STRIPCHOP nstrips mismatch w={w} l={l}"
                );
                for idx in 0..c_ns {
                    let mut ce_off = 0;
                    let mut ce_bc = 0;
                    let c_off = (o.get_strile_off_err)(tr, idx, &raw mut ce_off);
                    let c_bc = (o.get_strile_bc_err)(tr, idx, &raw mut ce_bc);
                    // Only compare byte counts & offsets when uncompressed (PackBits compressed size differs from payload len)
                    if comp == compression::NONE {
                        assert_eq!(
                            rust_layout.strile_offset_with_err(idx),
                            (c_off, ce_off != 0)
                        );
                        assert_eq!(
                            rust_layout.strile_bytecount_with_err(idx),
                            (c_bc, ce_bc != 0)
                        );
                        assert_eq!(
                            rust_layout.raw_strip_size64(idx).unwrap(),
                            (o.rawstrip64)(tr, idx)
                        );
                    }
                }
                // Out-of-bounds strile parity
                let mut ce_oob = 0;
                let c_oob = (o.get_strile_off_err)(tr, c_ns, &raw mut ce_oob);
                assert_eq!(
                    rust_layout.strile_offset_with_err(c_ns),
                    (c_oob, ce_oob != 0)
                );
                assert_eq!(
                    rust_layout.raw_strip_size64_clamped(c_ns),
                    (o.rawstrip64)(tr, c_ns)
                );
            } else {
                // Multi-strip original cannot be chopped
                rust_layout
                    .arrays
                    .load(
                        vec![init_off0; n_orig as usize],
                        vec![strip_bytes as u64; n_orig as usize],
                        1,
                    )
                    .unwrap();
                assert_eq!(rust_layout.chop_single_uncompressed_strip(), Ok(false));
                assert_eq!(rust_layout.number_of_strips().unwrap(), c_ns);
            }

            (o.close)(tr);
        }
    }
}
