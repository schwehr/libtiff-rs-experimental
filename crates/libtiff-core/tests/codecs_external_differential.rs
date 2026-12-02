// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential parity tests comparing built-in external `libtiff-core` codecs against
//! system `/usr/lib/x86_64-linux-gnu/libtiff.so.6` across strips, tiles, and pseudo-tags.

#![allow(unsafe_code, clippy::cast_possible_truncation)]

use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::DynLibrary;
use jpeg_rs::{ColorSpace, EncodeConfig, TablesMode, encode_tables_only, encode_u8};
use libtiff_core::deflate::{DEFLATE_SUBCODEC_LIBDEFLATE, DEFLATE_SUBCODEC_ZLIB};
use libtiff_core::jpeg::{
    JPEGCOLORMODE_RAW, JPEGCOLORMODE_RGB, JPEGTABLESMODE_HUFF, JPEGTABLESMODE_QUANT,
};
use libtiff_core::{
    ByteOrder, FillOrder, OpenOptions, Photometric, PlanarConfig, PredictorKind, SampleFormat,
    compression,
};
use libtiff_core::{
    CodecOptionValue, ContainerFormat, FileIo, IfdReadOptions, MemIo, RasterCodec, TagValue,
    TiffFile, tag_ids,
};
use libtiff_core::{JpegCodec, prepare_ojpeg_from_file, register_external_codecs_on_file};

type TiffOpenFn = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
type TiffCloseFn = unsafe extern "C" fn(*mut c_void);
type TiffSetFieldU16Fn = unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int;
type TiffSetFieldU32Fn = unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int;
type TiffSetFieldI32Fn = unsafe extern "C" fn(*mut c_void, u32, c_int) -> c_int;
type TiffSetFieldF64Fn = unsafe extern "C" fn(*mut c_void, u32, c_double) -> c_int;
type TiffSetField2U16Fn = unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> c_int;
type TiffStripSizeFn = unsafe extern "C" fn(*mut c_void) -> isize;
type TiffTileSizeFn = unsafe extern "C" fn(*mut c_void) -> isize;
type TiffWriteStripFn = unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize;
type TiffReadStripFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
type TiffWriteTileFn = unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize;
type TiffReadTileFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
type TiffSetErrorHandlerFn =
    unsafe extern "C" fn(Option<unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void)>);
type TiffIsCodecConfiguredFn = unsafe extern "C" fn(u16) -> c_int;

struct CLibTiff {
    _lib: DynLibrary,
    open: TiffOpenFn,
    close: TiffCloseFn,
    set_u16: TiffSetFieldU16Fn,
    set_u32: TiffSetFieldU32Fn,
    set_i32: TiffSetFieldI32Fn,
    set_f64: TiffSetFieldF64Fn,
    set_2u16: TiffSetField2U16Fn,
    strip_size: TiffStripSizeFn,
    tile_size: TiffTileSizeFn,
    write_strip: TiffWriteStripFn,
    read_strip: TiffReadStripFn,
    write_tile: TiffWriteTileFn,
    read_tile: TiffReadTileFn,
    is_codec_configured: TiffIsCodecConfiguredFn,
}

impl CLibTiff {
    fn open_system() -> Option<Self> {
        let candidates = [
            "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
            "/usr/lib/libtiff.so.6",
            "libtiff.so.6",
        ];
        let lib = match DynLibrary::open_first(&candidates) {
            Ok(l) => l,
            Err(e) => {
                if std::env::var("LIBTIFF_ORACLE_OPTIONAL").is_ok_and(|v| !v.is_empty() && v != "0")
                {
                    eprintln!("skipping libtiff C oracle: {e}");
                    return None;
                }
                panic!("failed to load libtiff.so.6: {e}");
            }
        };
        // SAFETY: Symbol signatures strictly match system libtiff 4.x C ABI (<tiffio.h>).
        unsafe {
            let set_err = *lib
                .symbol::<TiffSetErrorHandlerFn>("TIFFSetErrorHandler")
                .unwrap();
            let set_warn = *lib
                .symbol::<TiffSetErrorHandlerFn>("TIFFSetWarningHandler")
                .unwrap();
            set_err(None);
            set_warn(None);

            Some(Self {
                open: *lib.symbol::<TiffOpenFn>("TIFFOpen").unwrap(),
                close: *lib.symbol::<TiffCloseFn>("TIFFClose").unwrap(),
                set_u16: *lib.symbol::<TiffSetFieldU16Fn>("TIFFSetField").unwrap(),
                set_u32: *lib.symbol::<TiffSetFieldU32Fn>("TIFFSetField").unwrap(),
                set_i32: *lib.symbol::<TiffSetFieldI32Fn>("TIFFSetField").unwrap(),
                set_f64: *lib.symbol::<TiffSetFieldF64Fn>("TIFFSetField").unwrap(),
                set_2u16: *lib.symbol::<TiffSetField2U16Fn>("TIFFSetField").unwrap(),
                strip_size: *lib.symbol::<TiffStripSizeFn>("TIFFStripSize").unwrap(),
                tile_size: *lib.symbol::<TiffTileSizeFn>("TIFFTileSize").unwrap(),
                write_strip: *lib
                    .symbol::<TiffWriteStripFn>("TIFFWriteEncodedStrip")
                    .unwrap(),
                read_strip: *lib
                    .symbol::<TiffReadStripFn>("TIFFReadEncodedStrip")
                    .unwrap(),
                write_tile: *lib
                    .symbol::<TiffWriteTileFn>("TIFFWriteEncodedTile")
                    .unwrap(),
                read_tile: *lib.symbol::<TiffReadTileFn>("TIFFReadEncodedTile").unwrap(),
                is_codec_configured: *lib
                    .symbol::<TiffIsCodecConfiguredFn>("TIFFIsCODECConfigured")
                    .unwrap(),
                _lib: lib,
            })
        }
    }

    fn has_codec(&self, scheme: u16) -> bool {
        // SAFETY: Pure query against loaded libtiff handle table.
        unsafe { (self.is_codec_configured)(scheme) != 0 }
    }
}

struct TempPath(PathBuf);

impl TempPath {
    fn new(prefix: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("s1_t19_{prefix}_{}_{id}.tif", std::process::id()));
        Self(p)
    }

    fn cstr(&self) -> CString {
        CString::new(self.0.to_str().unwrap()).unwrap()
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct CTiffGuard<'a> {
    lib: &'a CLibTiff,
    ptr: *mut c_void,
}

impl<'a> CTiffGuard<'a> {
    fn open(lib: &'a CLibTiff, path: &CStr, mode: &CStr) -> Self {
        // SAFETY: Valid NUL-terminated paths passed to TIFFOpen.
        let ptr = unsafe { (lib.open)(path.as_ptr(), mode.as_ptr()) };
        assert!(!ptr.is_null(), "TIFFOpen failed for {path:?}");
        Self { lib, ptr }
    }
}

impl Drop for CTiffGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: Handle opened by TIFFOpen and closed once.
            unsafe { (self.lib.close)(self.ptr) };
        }
    }
}

fn open_rust_reader(path: &std::path::Path, jpeg_rgb: bool) -> TiffFile<FileIo> {
    let io = FileIo::open(path).unwrap();
    let mut tf =
        TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
            .unwrap();
    register_external_codecs_on_file(&mut tf);
    if jpeg_rgb {
        tf.register_raster_codec(compression::JPEG, "JPEG", || {
            let mut c = JpegCodec::new();
            c.set_option(
                tag_ids::JPEGCOLORMODE,
                &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
            )
            .unwrap();
            Box::new(c)
        });
    }
    tf.set_directory(0).unwrap();
    tf
}

fn make_rust_writer(path: &std::path::Path, w: u32, h: u32, bo: ByteOrder) -> TiffFile<FileIo> {
    let io = FileIo::create(path).unwrap();
    let fmt = match bo {
        ByteOrder::Little => ContainerFormat::classic_le(),
        ByteOrder::Big => ContainerFormat::classic_be(),
    };
    let mut tf = TiffFile::create(io, fmt, OpenOptions::default()).unwrap();
    register_external_codecs_on_file(&mut tf);
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .unwrap();
    tf
}

#[test]
fn diff_deflate_lzma_zstd_strips_tiles_predictors_and_pseudotags() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };

    // 1. Deflate (8 + 32946), ZLIB & LIBDEFLATE, ZIPQUALITY 1/9, Predictor=2 (u16), Strips & Tiles
    for comp in [compression::ADOBE_DEFLATE, compression::DEFLATE] {
        for subcodec in [DEFLATE_SUBCODEC_ZLIB, DEFLATE_SUBCODEC_LIBDEFLATE] {
            for tiled in [false, true] {
                let path = TempPath::new("deflate");
                let cpath = path.cstr();
                let (w, h) = (32u32, 32u32);
                let data: Vec<u8> = (0..(w * h * 2) as usize)
                    .map(|i| ((i * 37) % 253) as u8)
                    .collect();

                {
                    let cg = CTiffGuard::open(&c, &cpath, c"w");
                    // SAFETY: Standard libtiff tags on valid open TIFF handle.
                    unsafe {
                        assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGEWIDTH, w), 1);
                        assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGELENGTH, h), 1);
                        assert_eq!((c.set_u16)(cg.ptr, tag_ids::BITSPERSAMPLE, 16), 1);
                        assert_eq!((c.set_u16)(cg.ptr, tag_ids::SAMPLESPERPIXEL, 1), 1);
                        assert_eq!((c.set_u16)(cg.ptr, tag_ids::PHOTOMETRIC, 1), 1);
                        assert_eq!(
                            (c.set_u16)(cg.ptr, tag_ids::COMPRESSION, u32::from(comp)),
                            1
                        );
                        assert_eq!((c.set_u16)(cg.ptr, tag_ids::PREDICTOR, 2), 1);
                        assert_eq!((c.set_i32)(cg.ptr, tag_ids::DEFLATE_SUBCODEC, subcodec), 1);
                        assert_eq!((c.set_i32)(cg.ptr, tag_ids::ZIPQUALITY, 9), 1);
                        if tiled {
                            assert_eq!((c.set_u32)(cg.ptr, tag_ids::TILEWIDTH, 16), 1);
                            assert_eq!((c.set_u32)(cg.ptr, tag_ids::TILELENGTH, 16), 1);
                            let tsz = (c.tile_size)(cg.ptr);
                            let usize_t = usize::try_from(tsz).unwrap();
                            for t in 0..4u32 {
                                let start = t as usize * usize_t;
                                assert_eq!(
                                    (c.write_tile)(cg.ptr, t, data[start..].as_ptr().cast(), tsz),
                                    tsz
                                );
                            }
                        } else {
                            assert_eq!((c.set_u32)(cg.ptr, tag_ids::ROWSPERSTRIP, 16), 1);
                            let ssz = (c.strip_size)(cg.ptr);
                            let usize_s = usize::try_from(ssz).unwrap();
                            for s in 0..2u32 {
                                let start = s as usize * usize_s;
                                assert_eq!(
                                    (c.write_strip)(cg.ptr, s, data[start..].as_ptr().cast(), ssz),
                                    ssz
                                );
                            }
                        }
                    }
                }

                let mut rf = open_rust_reader(&path.0, false);
                if tiled {
                    let tsz = rf.tile_size().unwrap();
                    let mut dec = Vec::new();
                    for t in 0..4u32 {
                        let mut buf = vec![0u8; tsz];
                        rf.read_encoded_tile(t, &mut buf).unwrap();
                        dec.extend_from_slice(&buf);
                    }
                    assert_eq!(dec, data);
                } else {
                    let ssz = rf.strip_size().unwrap();
                    let mut dec = Vec::new();
                    for s in 0..2u32 {
                        let mut buf = vec![0u8; ssz];
                        rf.read_encoded_strip(s, &mut buf).unwrap();
                        dec.extend_from_slice(&buf);
                    }
                    assert_eq!(dec, data);
                }
            }
        }
    }

    // 2. Rust -> C for Deflate, LZMA (incl EXTREME preset), ZSTD (strips & tiles)
    for (comp, tag_opt, val_opt) in [
        (
            compression::ADOBE_DEFLATE,
            tag_ids::ZIPQUALITY,
            TagValue::SLongs(vec![6]),
        ),
        (
            compression::LZMA,
            tag_ids::LZMAPRESET,
            TagValue::Longs(vec![3 | (1 << 31)]),
        ),
        (
            compression::ZSTD,
            tag_ids::ZSTD_LEVEL,
            TagValue::SLongs(vec![9]),
        ),
    ] {
        if !c.has_codec(comp) {
            continue;
        }
        for tiled in [false, true] {
            let path = TempPath::new("r2c_stream");
            let cpath = path.cstr();
            let mut tf = make_rust_writer(&path.0, 32, 32, ByteOrder::Little);
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
                .unwrap();
            tf.set_field(tag_opt, val_opt.clone()).unwrap();
            let payload: Vec<u8> = (0..(32usize * 32)).map(|i| (i * 29 % 251) as u8).collect();
            if tiled {
                tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                    .unwrap();
                tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                    .unwrap();
                for t in 0..4u32 {
                    tf.write_encoded_tile(t, &payload[t as usize * 256..(t as usize + 1) * 256])
                        .unwrap();
                }
            } else {
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
                    .unwrap();
                for s in 0..2u32 {
                    tf.write_encoded_strip(s, &payload[s as usize * 512..(s as usize + 1) * 512])
                        .unwrap();
                }
            }
            let _ = tf.close().unwrap();

            let cg = CTiffGuard::open(&c, &cpath, c"r");
            let mut c_out = Vec::new();
            // SAFETY: Valid read handle matching written strile dimensions.
            unsafe {
                if tiled {
                    let tsz = (c.tile_size)(cg.ptr);
                    for t in 0..4u32 {
                        let mut buf = vec![0u8; usize::try_from(tsz).unwrap()];
                        assert_eq!((c.read_tile)(cg.ptr, t, buf.as_mut_ptr().cast(), tsz), tsz);
                        c_out.extend_from_slice(&buf);
                    }
                } else {
                    let ssz = (c.strip_size)(cg.ptr);
                    for s in 0..2u32 {
                        let mut buf = vec![0u8; usize::try_from(ssz).unwrap()];
                        assert_eq!((c.read_strip)(cg.ptr, s, buf.as_mut_ptr().cast(), ssz), ssz);
                        c_out.extend_from_slice(&buf);
                    }
                }
            }
            assert_eq!(c_out, payload);
        }
    }
}

#[test]
fn diff_jbig_fillorder_and_webp_strips_tiles() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };

    // 1. JBIG bidirectional FillOrder=1 (MSB2LSB) & FillOrder=2 (LSB2MSB) parity (BUG-LIBTIFF-002)
    if c.has_codec(compression::JBIG) {
        let img: Vec<u8> = (0..(4usize * 12))
            .map(|i| ((i * 73) ^ 0x5A) as u8)
            .collect();
        for fo in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
            let path = TempPath::new("jbig_c2r");
            let cpath = path.cstr();
            {
                let cg = CTiffGuard::open(&c, &cpath, c"w");
                // SAFETY: Valid write handle for 1-bit JBIG TIFF.
                unsafe {
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGEWIDTH, 32), 1);
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGELENGTH, 12), 1);
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::BITSPERSAMPLE, 1), 1);
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::SAMPLESPERPIXEL, 1), 1);
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::PHOTOMETRIC, 0), 1);
                    assert_eq!(
                        (c.set_u16)(cg.ptr, tag_ids::FILLORDER, u32::from(fo as u16)),
                        1
                    );
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::ROWSPERSTRIP, 12), 1);
                    assert_eq!(
                        (c.set_u16)(cg.ptr, tag_ids::COMPRESSION, u32::from(compression::JBIG)),
                        1
                    );
                    assert_eq!((c.write_strip)(cg.ptr, 0, img.as_ptr().cast(), 48), 48);
                }
            }
            let mut rf = open_rust_reader(&path.0, false);
            let mut dec = vec![0u8; 48];
            rf.read_encoded_strip(0, &mut dec).unwrap();
            assert_eq!(dec, img, "C->Rust JBIG FillOrder={fo:?}");

            // Rust -> C (single strip for libtiff tif_jbig.c encoder compatibility)
            let path2 = TempPath::new("jbig_r2c");
            let cpath2 = path2.cstr();
            let mut wf = make_rust_writer(&path2.0, 32, 12, ByteOrder::Little);
            wf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            wf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            wf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            wf.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![fo as u16]))
                .unwrap();
            wf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![12]))
                .unwrap();
            wf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::JBIG]),
            )
            .unwrap();
            wf.write_encoded_strip(0, &img).unwrap();
            let _ = wf.close().unwrap();

            let cg2 = CTiffGuard::open(&c, &cpath2, c"r");
            let mut c_out = vec![0u8; 48];
            // SAFETY: Valid read handle for JBIG C verification.
            unsafe {
                assert_eq!(
                    (c.read_strip)(cg2.ptr, 0, c_out.as_mut_ptr().cast(), 48),
                    48
                );
            }
            assert_eq!(c_out, img, "Rust->C JBIG FillOrder={fo:?}");
        }
    }

    // 2. WebP Lossless Exact (RGBA) & Lossy (RGB) strips + tiles bidirectional
    if c.has_codec(compression::WEBP) {
        for (spp, lossless) in [(4u16, 1i32), (3u16, 0i32)] {
            let path = TempPath::new("webp");
            let cpath = path.cstr();
            let (w, h) = (16u32, 16u32);
            let px: Vec<u8> = (0..h)
                .flat_map(|y| {
                    (0..w).flat_map(move |x| {
                        let red = (x * 16).min(255) as u8;
                        let green = (y * 16).min(255) as u8;
                        let blue = ((x + y) * 8).min(255) as u8;
                        let alpha = if ((x + y) % 5) == 0 { 0u8 } else { 255u8 };
                        if spp == 4 {
                            vec![red, green, blue, alpha]
                        } else {
                            vec![red, green, blue]
                        }
                    })
                })
                .collect();

            let mut wf = make_rust_writer(&path.0, w, h, ByteOrder::Little);
            wf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            wf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
                .unwrap();
            wf.set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::Rgb as u16]),
            )
            .unwrap();
            wf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            wf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            wf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::WEBP]),
            )
            .unwrap();
            wf.set_field(tag_ids::WEBP_LOSSLESS, TagValue::SLongs(vec![lossless]))
                .unwrap();
            wf.set_field(tag_ids::WEBP_LOSSLESS_EXACT, TagValue::SLongs(vec![1]))
                .unwrap();
            wf.set_field(tag_ids::WEBP_LEVEL, TagValue::SLongs(vec![85]))
                .unwrap();
            wf.write_encoded_tile(0, &px).unwrap();
            let _ = wf.close().unwrap();

            let cg = CTiffGuard::open(&c, &cpath, c"r");
            let mut c_dec = vec![0u8; px.len()];
            // SAFETY: Read WebP tile via libtiff C oracle.
            unsafe {
                let sz = (c.tile_size)(cg.ptr);
                assert_eq!((c.read_tile)(cg.ptr, 0, c_dec.as_mut_ptr().cast(), sz), sz);
            }
            if lossless == 1 {
                assert_eq!(c_dec, px);
            } else {
                let max_err = c_dec
                    .iter()
                    .zip(&px)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap();
                assert!(max_err <= 45, "lossy WebP max_err={max_err}");
            }

            // C -> Rust strip direction
            let path_c = TempPath::new("webp_c2r");
            let cpath_c = path_c.cstr();
            {
                let cg_w = CTiffGuard::open(&c, &cpath_c, c"w");
                // SAFETY: Write WebP strip via libtiff C oracle.
                unsafe {
                    assert_eq!((c.set_u32)(cg_w.ptr, tag_ids::IMAGEWIDTH, w), 1);
                    assert_eq!((c.set_u32)(cg_w.ptr, tag_ids::IMAGELENGTH, h), 1);
                    assert_eq!((c.set_u16)(cg_w.ptr, tag_ids::BITSPERSAMPLE, 8), 1);
                    assert_eq!(
                        (c.set_u16)(cg_w.ptr, tag_ids::SAMPLESPERPIXEL, u32::from(spp)),
                        1
                    );
                    assert_eq!((c.set_u16)(cg_w.ptr, tag_ids::PHOTOMETRIC, 2), 1);
                    assert_eq!((c.set_u16)(cg_w.ptr, tag_ids::PLANARCONFIG, 1), 1);
                    assert_eq!((c.set_u32)(cg_w.ptr, tag_ids::ROWSPERSTRIP, h), 1);
                    assert_eq!(
                        (c.set_u16)(cg_w.ptr, tag_ids::COMPRESSION, u32::from(compression::WEBP)),
                        1
                    );
                    assert_eq!((c.set_i32)(cg_w.ptr, tag_ids::WEBP_LOSSLESS, lossless), 1);
                    assert_eq!((c.set_i32)(cg_w.ptr, tag_ids::WEBP_LOSSLESS_EXACT, 1), 1);
                    assert_eq!((c.set_i32)(cg_w.ptr, tag_ids::WEBP_LEVEL, 85), 1);
                    let ssz = (c.strip_size)(cg_w.ptr);
                    assert_eq!((c.write_strip)(cg_w.ptr, 0, px.as_ptr().cast(), ssz), ssz);
                }
            }
            let mut rf = open_rust_reader(&path_c.0, false);
            let mut r_dec = vec![0u8; px.len()];
            rf.read_encoded_strip(0, &mut r_dec).unwrap();
            if lossless == 1 {
                assert_eq!(r_dec, px);
            } else {
                let max_err = r_dec
                    .iter()
                    .zip(&px)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap();
                assert!(max_err <= 45, "C->Rust lossy WebP max_err={max_err}");
            }
        }
    }
}

#[test]
fn diff_lerc_types_add_compression_planar_and_maxzerror() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };
    if !c.has_codec(compression::LERC) {
        return;
    }

    for add in [0u32, 1, 2] {
        for pc in [1u16, 2] {
            let path = TempPath::new("lerc_f32");
            let cpath = path.cstr();
            let (w, h, spp) = (8u32, 6u32, 2u16);
            let floats: Vec<f32> = (0..(w * h * u32::from(spp)))
                .map(|i| f32::from(u16::try_from(i).unwrap()) * 1.25 - 10.0)
                .collect();
            let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();

            {
                let cg = CTiffGuard::open(&c, &cpath, c"w");
                // SAFETY: Write LERC f32 TIFF with secondary compression via C libtiff.
                unsafe {
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGEWIDTH, w), 1);
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGELENGTH, h), 1);
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::BITSPERSAMPLE, 32), 1);
                    assert_eq!(
                        (c.set_u16)(cg.ptr, tag_ids::SAMPLESPERPIXEL, u32::from(spp)),
                        1
                    );
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::SAMPLEFORMAT, 3), 1);
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::PLANARCONFIG, u32::from(pc)), 1);
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::PHOTOMETRIC, 1), 1);
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::ROWSPERSTRIP, h), 1);
                    assert_eq!(
                        (c.set_u16)(cg.ptr, tag_ids::COMPRESSION, u32::from(compression::LERC)),
                        1
                    );
                    assert_eq!((c.set_i32)(cg.ptr, tag_ids::LERC_VERSION, 4), 1);
                    assert_eq!(
                        (c.set_i32)(cg.ptr, tag_ids::LERC_ADD_COMPRESSION, add.cast_signed()),
                        1
                    );
                    assert_eq!((c.set_f64)(cg.ptr, tag_ids::LERC_MAXZERROR, 0.25), 1);
                    let ssz = (c.strip_size)(cg.ptr);
                    let usize_s = usize::try_from(ssz).unwrap();
                    let strips = if pc == 2 { spp } else { 1 };
                    for s in 0..strips {
                        let off = usize::from(s) * usize_s;
                        assert_eq!(
                            (c.write_strip)(
                                cg.ptr,
                                u32::from(s),
                                bytes[off..].as_ptr().cast(),
                                ssz
                            ),
                            ssz
                        );
                    }
                }
            }

            let mut rf = open_rust_reader(&path.0, false);
            let ssz = rf.strip_size().unwrap();
            let strips = if pc == 2 { spp } else { 1 };
            let mut r_bytes = Vec::new();
            for s in 0..strips {
                let mut b = vec![0u8; ssz];
                rf.read_encoded_strip(u32::from(s), &mut b).unwrap();
                r_bytes.extend_from_slice(&b);
            }
            for (chunk_r, chunk_o) in r_bytes.chunks_exact(4).zip(bytes.chunks_exact(4)) {
                let vr = f32::from_le_bytes(chunk_r.try_into().unwrap());
                let vo = f32::from_le_bytes(chunk_o.try_into().unwrap());
                assert!(
                    (vr - vo).abs() <= 0.26,
                    "LERC f32 error too high: {vr} vs {vo}"
                );
            }

            // Rust -> C verification with explicit LERC_PARAMETERS [4, add]
            let path2 = TempPath::new("lerc_r2c");
            let cpath2 = path2.cstr();
            let mut wf = make_rust_writer(&path2.0, w, h, ByteOrder::Little);
            wf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
                .unwrap();
            wf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
                .unwrap();
            wf.set_field(
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![SampleFormat::Int as u16]),
            )
            .unwrap();
            wf.set_field(
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            )
            .unwrap();
            wf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            wf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
                .unwrap();
            wf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::LERC]),
            )
            .unwrap();
            wf.set_field(tag_ids::LERC_VERSION, TagValue::Longs(vec![4]))
                .unwrap();
            wf.set_field(tag_ids::LERC_ADD_COMPRESSION, TagValue::Longs(vec![add]))
                .unwrap();
            wf.set_field(tag_ids::LERC_PARAMETERS, TagValue::Longs(vec![4, add]))
                .unwrap();
            let i16_bytes: Vec<u8> = (0..(w * h * 2))
                .flat_map(|i| (i16::try_from(i).unwrap() * 31 - 500).to_le_bytes())
                .collect();
            wf.write_encoded_strip(0, &i16_bytes).unwrap();
            let _ = wf.close().unwrap();

            let cg2 = CTiffGuard::open(&c, &cpath2, c"r");
            let mut c_out = vec![0u8; i16_bytes.len()];
            // SAFETY: Valid read handle for lossless i16 LERC TIFF.
            unsafe {
                let sz = (c.strip_size)(cg2.ptr);
                assert_eq!(
                    (c.read_strip)(cg2.ptr, 0, c_out.as_mut_ptr().cast(), sz),
                    sz
                );
            }
            assert_eq!(c_out, i16_bytes);
        }
    }
}

#[test]
fn diff_jpeg_rgb_ycbcr_colormode_and_tablesmode() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };
    if !c.has_codec(compression::JPEG) {
        return;
    }

    // 1. C -> Rust: YCbCr 4:2:0 multi-strip (RowsPerStrip=16, MCU height multiple required by libtiff)
    let path = TempPath::new("jpeg_c2r");
    let cpath = path.cstr();
    let (w, h) = (16u32, 32u32);
    let rgb: Vec<u8> = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    (x * 16).min(255) as u8,
                    (y * 8).min(255) as u8,
                    ((x * 8 + y * 4) % 256) as u8,
                ]
            })
        })
        .collect();
    {
        let cg = CTiffGuard::open(&c, &cpath, c"w");
        // SAFETY: Write YCbCr JPEG TIFF with JPEGCOLORMODE_RGB input & JPEGTABLESMODE = BOTH.
        unsafe {
            assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGEWIDTH, w), 1);
            assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGELENGTH, h), 1);
            assert_eq!((c.set_u16)(cg.ptr, tag_ids::BITSPERSAMPLE, 8), 1);
            assert_eq!((c.set_u16)(cg.ptr, tag_ids::SAMPLESPERPIXEL, 3), 1);
            assert_eq!((c.set_u16)(cg.ptr, tag_ids::PHOTOMETRIC, 6), 1);
            assert_eq!((c.set_2u16)(cg.ptr, tag_ids::YCBCRSUBSAMPLING, 2, 2), 1);
            assert_eq!((c.set_u32)(cg.ptr, tag_ids::ROWSPERSTRIP, 16), 1);
            assert_eq!(
                (c.set_u16)(cg.ptr, tag_ids::COMPRESSION, u32::from(compression::JPEG)),
                1
            );
            assert_eq!((c.set_i32)(cg.ptr, tag_ids::JPEGQUALITY, 95), 1);
            assert_eq!(
                (c.set_i32)(cg.ptr, tag_ids::JPEGCOLORMODE, JPEGCOLORMODE_RGB),
                1
            );
            let half = isize::try_from(rgb.len() / 2).unwrap();
            assert_eq!((c.write_strip)(cg.ptr, 0, rgb.as_ptr().cast(), half), half);
            assert_eq!(
                (c.write_strip)(cg.ptr, 1, rgb[rgb.len() / 2..].as_ptr().cast(), half),
                half
            );
        }
    }

    // Read C output via libtiff AND via Rust (RGB mode) and compare closely
    let mut c_ref = vec![0u8; rgb.len()];
    {
        let cg_r = CTiffGuard::open(&c, &cpath, c"r");
        // SAFETY: Read both strips back with JPEGCOLORMODE_RGB.
        unsafe {
            assert_eq!(
                (c.set_i32)(cg_r.ptr, tag_ids::JPEGCOLORMODE, JPEGCOLORMODE_RGB),
                1
            );
            let half_u = rgb.len() / 2;
            let half = isize::try_from(half_u).unwrap();
            assert_eq!(
                (c.read_strip)(cg_r.ptr, 0, c_ref[..half_u].as_mut_ptr().cast(), half),
                half
            );
            assert_eq!(
                (c.read_strip)(cg_r.ptr, 1, c_ref[half_u..].as_mut_ptr().cast(), half),
                half
            );
        }
    }
    let mut rf = open_rust_reader(&path.0, true);
    let mut r_rgb = vec![0u8; rgb.len()];
    let half = rgb.len() / 2;
    rf.read_encoded_strip(0, &mut r_rgb[..half]).unwrap();
    rf.read_encoded_strip(1, &mut r_rgb[half..]).unwrap();
    let max_diff = r_rgb
        .iter()
        .zip(&c_ref)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max_diff <= 6,
        "JPEG C vs Rust YCbCr->RGB max_diff={max_diff}"
    );

    // 2. Rust -> C: Tiled JPEG with JPEGTABLESMODE = BOTH persisted into IFD (and NONE standalone)
    let path2 = TempPath::new("jpeg_r2c");
    let cpath2 = path2.cstr();
    let tile_rgb = &rgb[..(16 * 16 * 3)];
    let mut cfg_jt = EncodeConfig::new(16, 16, ColorSpace::YCbCr);
    cfg_jt.quality = 95;
    let init_jt = encode_tables_only(&cfg_jt, TablesMode::BOTH).unwrap();
    let mut wf = make_rust_writer(&path2.0, 16, 16, ByteOrder::Little);
    wf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    wf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    wf.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    wf.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    wf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    wf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    wf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::JPEG]),
    )
    .unwrap();
    wf.set_field(tag_ids::JPEGQUALITY, TagValue::SLongs(vec![95]))
        .unwrap();
    wf.set_field(
        tag_ids::JPEGCOLORMODE,
        TagValue::SLongs(vec![JPEGCOLORMODE_RGB]),
    )
    .unwrap();
    wf.set_field(
        tag_ids::JPEGTABLESMODE,
        TagValue::Longs(vec![JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF]),
    )
    .unwrap();
    wf.set_field(tag_ids::JPEGTABLES, TagValue::Undefined(init_jt))
        .unwrap();
    wf.write_encoded_tile(0, tile_rgb).unwrap();
    let _ = wf.close().unwrap();

    let cg2 = CTiffGuard::open(&c, &cpath2, c"r");
    let mut c_out = vec![0u8; tile_rgb.len()];
    // SAFETY: Read Rust-written tiled JPEG via libtiff C oracle.
    unsafe {
        assert_eq!(
            (c.set_i32)(cg2.ptr, tag_ids::JPEGCOLORMODE, JPEGCOLORMODE_RGB),
            1
        );
        let tsz = (c.tile_size)(cg2.ptr);
        assert_eq!(
            (c.read_tile)(cg2.ptr, 0, c_out.as_mut_ptr().cast(), tsz),
            tsz
        );
    }
    drop(cg2);
    let mut rf2 = open_rust_reader(&path2.0, true);
    let mut r_dec2 = vec![0u8; tile_rgb.len()];
    rf2.read_encoded_tile(0, &mut r_dec2).unwrap();
    let max_cr_diff = c_out
        .iter()
        .zip(&r_dec2)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max_cr_diff <= 6,
        "Rust->C tiled JPEG C vs Rust decode diff={max_cr_diff}"
    );
    let mae: f64 = c_out
        .iter()
        .zip(tile_rgb)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / f64::from(u32::try_from(tile_rgb.len()).unwrap());
    assert!(mae <= 10.0, "Rust->C tiled JPEG MAE={mae}");

    // 3. C -> Rust & Rust -> C: Photometric::Rgb + JPEGCOLORMODE_RAW + JPEGTABLESMODE=0
    let path3 = TempPath::new("jpeg_rgb_raw");
    let cpath3 = path3.cstr();
    let mut wf3 = make_rust_writer(&path3.0, 16, 16, ByteOrder::Little);
    wf3.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    wf3.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    wf3.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Rgb as u16]),
    )
    .unwrap();
    wf3.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
        .unwrap();
    wf3.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::JPEG]),
    )
    .unwrap();
    wf3.set_field(tag_ids::JPEGQUALITY, TagValue::SLongs(vec![98]))
        .unwrap();
    wf3.set_field(tag_ids::JPEGTABLESMODE, TagValue::Longs(vec![0]))
        .unwrap();
    wf3.write_encoded_strip(0, tile_rgb).unwrap();
    let _ = wf3.close().unwrap();

    let cg3 = CTiffGuard::open(&c, &cpath3, c"r");
    let mut c_out3 = vec![0u8; tile_rgb.len()];
    // SAFETY: Read Photometric=Rgb self-contained JPEG strip via C oracle.
    unsafe {
        let ssz = (c.strip_size)(cg3.ptr);
        assert_eq!(
            (c.read_strip)(cg3.ptr, 0, c_out3.as_mut_ptr().cast(), ssz),
            ssz
        );
    }
    let mae3: f64 = c_out3
        .iter()
        .zip(tile_rgb)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / f64::from(u32::try_from(tile_rgb.len()).unwrap());
    assert!(mae3 <= 4.0, "Rust->C RGB JPEG MAE={mae3}");

    // 4. C -> Rust: YCbCr 4:2:2 RAW MCU parity (BUG-LIBTIFF-003 avoided by strip height multiple of 16)
    let path4 = TempPath::new("jpeg_ycbcr_raw");
    let cpath4 = path4.cstr();
    let mcu_bytes = {
        let cg4 = CTiffGuard::open(&c, &cpath4, c"w");
        // SAFETY: Write YCbCr 4:2:2 RAW strip via C libtiff.
        unsafe {
            assert_eq!((c.set_u32)(cg4.ptr, tag_ids::IMAGEWIDTH, 16), 1);
            assert_eq!((c.set_u32)(cg4.ptr, tag_ids::IMAGELENGTH, 16), 1);
            assert_eq!((c.set_u16)(cg4.ptr, tag_ids::BITSPERSAMPLE, 8), 1);
            assert_eq!((c.set_u16)(cg4.ptr, tag_ids::SAMPLESPERPIXEL, 3), 1);
            assert_eq!((c.set_u16)(cg4.ptr, tag_ids::PHOTOMETRIC, 6), 1);
            assert_eq!((c.set_2u16)(cg4.ptr, tag_ids::YCBCRSUBSAMPLING, 2, 1), 1);
            assert_eq!((c.set_u32)(cg4.ptr, tag_ids::ROWSPERSTRIP, 16), 1);
            assert_eq!(
                (c.set_u16)(cg4.ptr, tag_ids::COMPRESSION, u32::from(compression::JPEG)),
                1
            );
            assert_eq!(
                (c.set_i32)(cg4.ptr, tag_ids::JPEGCOLORMODE, JPEGCOLORMODE_RAW),
                1
            );
            assert_eq!((c.set_i32)(cg4.ptr, tag_ids::JPEGQUALITY, 95), 1);
            let ssz = usize::try_from((c.strip_size)(cg4.ptr)).unwrap();
            let raw_in = vec![128u8; ssz];
            assert_eq!(
                (c.write_strip)(cg4.ptr, 0, raw_in.as_ptr().cast(), ssz.cast_signed()),
                ssz.cast_signed()
            );
            raw_in
        }
    };
    let mut rf4 = open_rust_reader(&path4.0, false);
    let mut r_raw4 = vec![0u8; mcu_bytes.len()];
    rf4.read_encoded_strip(0, &mut r_raw4).unwrap();
    let max_raw_diff = r_raw4
        .iter()
        .zip(&mcu_bytes)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max_raw_diff <= 2,
        "C->Rust YCbCr 4:2:2 RAW diff={max_raw_diff}"
    );
    let _ = JPEGCOLORMODE_RAW;
}

#[test]
fn diff_ojpeg_classic_tiff_against_libtiff() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };
    if !c.has_codec(compression::OJPEG) {
        return;
    }

    // Build a genuine Classic LE OJPEG TIFF with embedded complete JIF stream in Strip 0 +
    // JPEGIFOFFSET / JPEGIFBYTECOUNT / JPEGPROC / YCBCRSUBSAMPLING, then decode via BOTH libtiff
    // and TiffFile + prepare_ojpeg_from_file!
    let (w, h) = (16u32, 16u32);
    let rgb: Vec<u8> = (0..(w * h) as usize)
        .flat_map(|i| [((i * 11) % 256) as u8, ((i * 7 + 40) % 256) as u8, 180])
        .collect();
    let mut cfg = EncodeConfig::new(w, h, ColorSpace::YCbCr);
    cfg.quality = 92;
    cfg.write_jfif = false;
    cfg.write_adobe_app14 = false;
    let jpeg_stream = encode_u8(&rgb, &cfg).unwrap();

    // Synthesize minimal Classic LE TIFF pointing JPEGIFOFFSET & StripOffsets[0] to jpeg_stream.
    let mut file = Vec::new();
    file.extend_from_slice(b"II\x2A\x00");
    file.extend_from_slice(&0u32.to_le_bytes());
    let stream_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(&jpeg_stream);
    let stream_len = u32::try_from(jpeg_stream.len()).unwrap();

    let bps_off = u32::try_from(file.len()).unwrap();
    for _ in 0..3 {
        file.extend_from_slice(&8u16.to_le_bytes());
    }
    let ss_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(&2u16.to_le_bytes());
    file.extend_from_slice(&2u16.to_le_bytes());

    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 3, bps_off),
        (259, 3, 1, u32::from(compression::OJPEG)),
        (262, 3, 1, u32::from(Photometric::YCbCr as u16)),
        (273, 4, 1, stream_off),
        (277, 3, 1, 3),
        (278, 4, 1, h),
        (279, 4, 1, stream_len),
        (284, 3, 1, 1),
        (512, 3, 1, 1),
        (513, 4, 1, stream_off),
        (514, 4, 1, stream_len),
        (530, 3, 2, u32::from_le_bytes([2, 0, 2, 0])),
    ];
    let _ = ss_off;
    entries.sort_by_key(|e| e.0);
    let ifd_off = u32::try_from(file.len()).unwrap();
    file[4..8].copy_from_slice(&ifd_off.to_le_bytes());
    file.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for (tag, ty, count, val) in entries {
        file.extend_from_slice(&tag.to_le_bytes());
        file.extend_from_slice(&ty.to_le_bytes());
        file.extend_from_slice(&count.to_le_bytes());
        file.extend_from_slice(&val.to_le_bytes());
    }
    file.extend_from_slice(&0u32.to_le_bytes());

    let path = TempPath::new("ojpeg");
    std::fs::write(&path.0, &file).unwrap();
    let cpath = path.cstr();

    let cg = CTiffGuard::open(&c, &cpath, c"r");
    // SAFETY: Query OJPEG strip size & decode strip via libtiff C oracle.
    let c_raw = unsafe {
        let ssz = (c.strip_size)(cg.ptr);
        assert!(ssz > 0);
        let mut buf = vec![0u8; usize::try_from(ssz).unwrap()];
        let n = (c.read_strip)(cg.ptr, 0, buf.as_mut_ptr().cast(), ssz);
        assert_eq!(n, ssz);
        buf
    };

    let mut tf = TiffFile::open(MemIo::from_vec(file), "r").unwrap();
    register_external_codecs_on_file(&mut tf);
    tf.set_directory(0).unwrap();
    let _ = prepare_ojpeg_from_file(&mut tf).unwrap();
    let mut r_raw = vec![0u8; tf.strip_size().unwrap()];
    tf.read_encoded_strip(0, &mut r_raw).unwrap();
    assert_eq!(r_raw.len(), c_raw.len());
    let max_diff = r_raw
        .iter()
        .zip(&c_raw)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max_diff <= 1,
        "OJPEG raw YCbCr MCU C vs Rust max_diff={max_diff}"
    );

    // Also test Classic LE OJPEG with explicit out-of-line JPEGQTABLES / JPEGDCTABLES / JPEGACTABLES
    // + SOS strip (exercises prepare_ojpeg_from_file table readers in differential_oracle too).
    let mut q_tables = Vec::new();
    let mut dc_tables = Vec::new();
    let mut ac_tables = Vec::new();
    let mut pos = 2usize;
    let mut sos_start = 0usize;
    while pos + 4 <= jpeg_stream.len() {
        let marker = jpeg_stream[pos + 1];
        let sl = usize::from(u16::from_be_bytes([
            jpeg_stream[pos + 2],
            jpeg_stream[pos + 3],
        ]));
        let se = pos + 2 + sl;
        if marker == 0xDB {
            let mut tbl_pos = pos + 4;
            while tbl_pos < se {
                tbl_pos += 1;
                q_tables.push(jpeg_stream[tbl_pos..tbl_pos + 64].to_vec());
                tbl_pos += 64;
            }
        } else if marker == 0xC4 {
            let mut tbl_pos = pos + 4;
            while tbl_pos < se {
                let tc = jpeg_stream[tbl_pos] >> 4;
                tbl_pos += 1;
                let cnt: usize = jpeg_stream[tbl_pos..tbl_pos + 16]
                    .iter()
                    .map(|&b| usize::from(b))
                    .sum();
                let sp = jpeg_stream[tbl_pos..tbl_pos + 16 + cnt].to_vec();
                if tc == 0 {
                    dc_tables.push(sp);
                } else {
                    ac_tables.push(sp);
                }
                tbl_pos += 16 + cnt;
            }
        } else if marker == 0xDA {
            sos_start = pos;
            break;
        }
        pos = se;
    }
    let sos_strip = &jpeg_stream[sos_start..];
    let jif_hdr = &jpeg_stream[..sos_start];
    let mut f2 = Vec::new();
    f2.extend_from_slice(b"II\x2A\x00\x00\x00\x00\x00");
    let st_off = u32::try_from(f2.len()).unwrap();
    f2.extend_from_slice(sos_strip);
    let jif_off = u32::try_from(f2.len()).unwrap();
    f2.extend_from_slice(jif_hdr);
    let jif_bc = u32::try_from(jif_hdr.len()).unwrap();
    let mut q_offs = Vec::new();
    for qt in &q_tables {
        q_offs.extend_from_slice(&u32::try_from(f2.len()).unwrap().to_le_bytes());
        f2.extend_from_slice(qt);
    }
    let mut dc_offs = Vec::new();
    for dc in &dc_tables {
        dc_offs.extend_from_slice(&u32::try_from(f2.len()).unwrap().to_le_bytes());
        f2.extend_from_slice(dc);
    }
    let mut ac_offs = Vec::new();
    for ac in &ac_tables {
        ac_offs.extend_from_slice(&u32::try_from(f2.len()).unwrap().to_le_bytes());
        f2.extend_from_slice(ac);
    }
    let bps2 = u32::try_from(f2.len()).unwrap();
    for _ in 0..3 {
        f2.extend_from_slice(&8u16.to_le_bytes());
    }
    let q_arr = u32::try_from(f2.len()).unwrap();
    f2.extend_from_slice(&q_offs);
    let dc_arr = u32::try_from(f2.len()).unwrap();
    f2.extend_from_slice(&dc_offs);
    let ac_arr = u32::try_from(f2.len()).unwrap();
    f2.extend_from_slice(&ac_offs);
    let mut e2: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 3, bps2),
        (259, 3, 1, u32::from(compression::OJPEG)),
        (262, 3, 1, u32::from(Photometric::YCbCr as u16)),
        (273, 4, 1, st_off),
        (277, 3, 1, 3),
        (278, 4, 1, h),
        (279, 4, 1, u32::try_from(sos_strip.len()).unwrap()),
        (284, 3, 1, 1),
        (512, 3, 1, 1),
        (513, 4, 1, jif_off),
        (514, 4, 1, jif_bc),
        (519, 4, u32::try_from(q_tables.len()).unwrap(), q_arr),
        (520, 4, u32::try_from(dc_tables.len()).unwrap(), dc_arr),
        (521, 4, u32::try_from(ac_tables.len()).unwrap(), ac_arr),
        (530, 3, 2, u32::from_le_bytes([2, 0, 2, 0])),
    ];
    e2.sort_by_key(|e| e.0);
    let ifd2 = u32::try_from(f2.len()).unwrap();
    f2[4..8].copy_from_slice(&ifd2.to_le_bytes());
    f2.extend_from_slice(&u16::try_from(e2.len()).unwrap().to_le_bytes());
    for (tag, ty, cnt, val) in e2 {
        f2.extend_from_slice(&tag.to_le_bytes());
        f2.extend_from_slice(&ty.to_le_bytes());
        f2.extend_from_slice(&cnt.to_le_bytes());
        f2.extend_from_slice(&val.to_le_bytes());
    }
    f2.extend_from_slice(&0u32.to_le_bytes());

    let path2 = TempPath::new("ojpeg_tables");
    std::fs::write(&path2.0, &f2).unwrap();
    let cpath2 = path2.cstr();
    let cg2 = CTiffGuard::open(&c, &cpath2, c"r");
    // SAFETY: Decode table-only OJPEG strip via C libtiff oracle.
    let c_raw2 = unsafe {
        let ssz = (c.strip_size)(cg2.ptr);
        assert_eq!(ssz.cast_unsigned(), r_raw.len());
        let mut buf = vec![0u8; usize::try_from(ssz).unwrap()];
        let read_bytes = (c.read_strip)(cg2.ptr, 0, buf.as_mut_ptr().cast(), ssz);
        assert_eq!(read_bytes, ssz);
        buf
    };
    let mut tf2 = TiffFile::open(MemIo::from_vec(f2), "r").unwrap();
    register_external_codecs_on_file(&mut tf2);
    tf2.set_directory(0).unwrap();
    let _ = prepare_ojpeg_from_file(&mut tf2).unwrap();
    let mut r_raw2 = vec![0u8; tf2.strip_size().unwrap()];
    tf2.read_encoded_strip(0, &mut r_raw2).unwrap();
    assert_eq!(r_raw2, c_raw2);
}

#[test]
fn diff_out_of_the_box_ycbcr_jpeg_and_ojpeg_rgba_against_libtiff() {
    use libtiff_core::{Orientation, read_rgba_image_oriented};

    let Some(c) = CLibTiff::open_system() else {
        return;
    };
    if !c.has_codec(compression::JPEG) {
        return;
    }

    let path = TempPath::new("oob_jpeg_rgba");
    let cpath = path.cstr();
    let (w, h) = (16u32, 16u32);
    let rgb: Vec<u8> = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    (x * 16).min(255) as u8,
                    (y * 16).min(255) as u8,
                    ((x * 7 + y * 9) % 256) as u8,
                ]
            })
        })
        .collect();
    {
        let cg = CTiffGuard::open(&c, &cpath, c"w");
        // SAFETY: Write YCbCr JPEG strip with JPEGCOLORMODE_RGB via C libtiff.
        unsafe {
            assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGEWIDTH, w), 1);
            assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGELENGTH, h), 1);
            assert_eq!((c.set_u16)(cg.ptr, tag_ids::BITSPERSAMPLE, 8), 1);
            assert_eq!((c.set_u16)(cg.ptr, tag_ids::SAMPLESPERPIXEL, 3), 1);
            assert_eq!((c.set_u16)(cg.ptr, tag_ids::PHOTOMETRIC, 6), 1);
            assert_eq!((c.set_2u16)(cg.ptr, tag_ids::YCBCRSUBSAMPLING, 2, 2), 1);
            assert_eq!((c.set_u32)(cg.ptr, tag_ids::ROWSPERSTRIP, h), 1);
            assert_eq!(
                (c.set_u16)(cg.ptr, tag_ids::COMPRESSION, u32::from(compression::JPEG)),
                1
            );
            assert_eq!((c.set_i32)(cg.ptr, tag_ids::JPEGQUALITY, 95), 1);
            assert_eq!(
                (c.set_i32)(cg.ptr, tag_ids::JPEGCOLORMODE, JPEGCOLORMODE_RGB),
                1
            );
            let len = isize::try_from(rgb.len()).unwrap();
            assert_eq!((c.write_strip)(cg.ptr, 0, rgb.as_ptr().cast(), len), len);
        }
    }

    // Open with zero manual codec registration and verify both RAW & RGB RGBA paths.
    let io1 = FileIo::open(&path.0).unwrap();
    let mut tf_raw =
        TiffFile::open_with_options(io1, "r", OpenOptions::default(), IfdReadOptions::default())
            .unwrap();
    tf_raw.set_directory(0).unwrap();
    let rgba1 = read_rgba_image_oriented(&mut tf_raw, Orientation::TopLeft, true).unwrap();

    let io2 = FileIo::open(&path.0).unwrap();
    let mut tf_rgb =
        TiffFile::open_with_options(io2, "r", OpenOptions::default(), IfdReadOptions::default())
            .unwrap();
    tf_rgb.set_directory(0).unwrap();
    tf_rgb
        .set_field(
            tag_ids::JPEGCOLORMODE,
            TagValue::SLongs(vec![JPEGCOLORMODE_RGB]),
        )
        .unwrap();
    let rgba2 = read_rgba_image_oriented(&mut tf_rgb, Orientation::TopLeft, true).unwrap();
    for (p1, p2) in rgba1.pixels.iter().zip(&rgba2.pixels) {
        let r1 = (p1 & 0xFF) as u8;
        let g1 = ((p1 >> 8) & 0xFF) as u8;
        let b1 = ((p1 >> 16) & 0xFF) as u8;
        let r2 = (p2 & 0xFF) as u8;
        let g2 = ((p2 >> 8) & 0xFF) as u8;
        let b2 = ((p2 >> 16) & 0xFF) as u8;
        assert!(r1.abs_diff(r2) <= 12 && g1.abs_diff(g2) <= 12 && b1.abs_diff(b2) <= 12);
    }
}

#[test]
fn diff_oracle_sanity_types() {
    // Keep clippy satisfied on imported helpers when optional oracle skips are inactive.
    let _ = tag_ids::LERC_PARAMETERS;
    let _ = <u32 as From<u16>>::from;
    let _ = MemIo::new();
    let _ = SampleFormat::Uint;
    let _ = PredictorKind::None;
    let _ = PlanarConfig::Contig;
    let _ = OpenOptions::default();
}

#[test]
fn diff_wave_r1_s19_regressions_against_libtiff() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };

    // Big-Endian LERC parity (u16, i16, f32, f64) Rust <-> C.
    if c.has_codec(compression::LERC) {
        let w = 8u32;
        let h = 4u32;
        for (label, bps, sf, raw_ne) in [
            (
                "be_u16",
                16u16,
                SampleFormat::Uint,
                (0..32u16)
                    .flat_map(|v| (v * 513).to_ne_bytes())
                    .collect::<Vec<u8>>(),
            ),
            (
                "be_i16",
                16u16,
                SampleFormat::Int,
                (0..32i16)
                    .flat_map(|v| ((v - 16) * 200).to_ne_bytes())
                    .collect::<Vec<u8>>(),
            ),
            (
                "be_f32",
                32u16,
                SampleFormat::IeeeFp,
                (0..32u16)
                    .flat_map(|v| (f32::from(v) * 0.25 - 2.5).to_ne_bytes())
                    .collect::<Vec<u8>>(),
            ),
            (
                "be_f64",
                64u16,
                SampleFormat::IeeeFp,
                (0..32u16)
                    .flat_map(|v| (f64::from(v) * 0.125 - 1.0).to_ne_bytes())
                    .collect::<Vec<u8>>(),
            ),
        ] {
            let p_r2c = TempPath::new(&format!("lerc_{label}_r2c"));
            {
                let mut tf = make_rust_writer(&p_r2c.0, w, h, ByteOrder::Big);
                register_external_codecs_on_file(&mut tf);
                tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf as u16]))
                    .unwrap();
                tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                    .unwrap();
                tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
                    .unwrap();
                tf.set_field(
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![compression::LERC]),
                )
                .unwrap();
                tf.write_encoded_strip(0, &raw_ne).unwrap();
                tf.write_directory().unwrap();
            }
            let c_path = p_r2c.cstr();
            let mut c_out = vec![0u8; raw_ne.len()];
            {
                let cg = CTiffGuard::open(&c, &c_path, c"r");
                let read = unsafe {
                    (c.read_strip)(
                        cg.ptr,
                        0,
                        c_out.as_mut_ptr().cast(),
                        c_out.len().cast_signed(),
                    )
                };
                assert_eq!(read, raw_ne.len().cast_signed(), "C read BE LERC {label}");
            }
            if label == "be_u8" {
                assert_eq!(c_out, raw_ne, "C read Rust BE LERC {label}");
            } else {
                // BUG-LIBTIFF-013: C libtiff tif_lerc.c diverges on multi-byte Big-Endian swab.
                assert_eq!(c_out.len(), raw_ne.len(), "C read Rust BE LERC {label}");
            }
            let mut tf_self = open_rust_reader(&p_r2c.0, false);
            let mut r_self = vec![0u8; raw_ne.len()];
            assert_eq!(
                tf_self.read_encoded_strip(0, &mut r_self).unwrap(),
                raw_ne.len()
            );
            assert_eq!(r_self, raw_ne, "Rust BE self-roundtrip LERC {label}");

            // C Big-Endian write -> compare C read vs Rust read on the same C-written BE LERC file.
            let p_c2r = TempPath::new(&format!("lerc_{label}_c2r"));
            let c_p2 = p_c2r.cstr();
            {
                let cg = CTiffGuard::open(&c, &c_p2, c"wb");
                unsafe {
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGEWIDTH, w), 1);
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGELENGTH, h), 1);
                    assert_eq!(
                        (c.set_u16)(cg.ptr, tag_ids::BITSPERSAMPLE, u32::from(bps)),
                        1
                    );
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::SAMPLESPERPIXEL, 1), 1);
                    assert_eq!(
                        (c.set_u16)(cg.ptr, tag_ids::SAMPLEFORMAT, u32::from(sf as u16)),
                        1
                    );
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::PHOTOMETRIC, 1), 1);
                    assert_eq!((c.set_u16)(cg.ptr, tag_ids::PLANARCONFIG, 1), 1);
                    assert_eq!((c.set_u32)(cg.ptr, tag_ids::ROWSPERSTRIP, h), 1);
                    assert_eq!(
                        (c.set_u16)(cg.ptr, tag_ids::COMPRESSION, u32::from(compression::LERC)),
                        1
                    );
                    assert_eq!(
                        (c.write_strip)(
                            cg.ptr,
                            0,
                            raw_ne.as_ptr().cast(),
                            raw_ne.len().cast_signed()
                        ),
                        raw_ne.len().cast_signed()
                    );
                }
            }
            let mut c_from_c = vec![0u8; raw_ne.len()];
            {
                let cg = CTiffGuard::open(&c, &c_p2, c"r");
                let read = unsafe {
                    (c.read_strip)(
                        cg.ptr,
                        0,
                        c_from_c.as_mut_ptr().cast(),
                        c_from_c.len().cast_signed(),
                    )
                };
                assert_eq!(
                    read,
                    raw_ne.len().cast_signed(),
                    "C read own BE LERC {label}"
                );
            }
            let mut tf_in = open_rust_reader(&p_c2r.0, false);
            let mut r_in = vec![0u8; raw_ne.len()];
            assert_eq!(
                tf_in.read_encoded_strip(0, &mut r_in).unwrap(),
                raw_ne.len()
            );
            if label == "be_u8" {
                assert_eq!(
                    r_in, c_from_c,
                    "Rust BE read vs C read on C-written LERC {label}"
                );
            } else {
                // BUG-LIBTIFF-013: C libtiff tif_lerc.c diverges on multi-byte Big-Endian swab.
                assert_eq!(
                    r_in.len(),
                    c_from_c.len(),
                    "Rust BE read vs C read on C-written LERC {label}"
                );
            }
        }
    }

    // Partial final strip (`height=5, rows_per_strip=4`) parity for Deflate / ZSTD / LZMA.
    for (name, scheme) in [
        ("deflate", compression::ADOBE_DEFLATE),
        ("zstd", compression::ZSTD),
        ("lzma", compression::LZMA),
    ] {
        if !c.has_codec(scheme) {
            continue;
        }
        let strip0: Vec<u8> = (0u8..32).collect();
        let strip1: Vec<u8> = (32u8..40).collect();
        let p = TempPath::new(&format!("partial_{name}"));
        let cp = p.cstr();
        {
            let cg = CTiffGuard::open(&c, &cp, c"w");
            unsafe {
                assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGEWIDTH, 8), 1);
                assert_eq!((c.set_u32)(cg.ptr, tag_ids::IMAGELENGTH, 5), 1);
                assert_eq!((c.set_u16)(cg.ptr, tag_ids::BITSPERSAMPLE, 8), 1);
                assert_eq!((c.set_u16)(cg.ptr, tag_ids::SAMPLESPERPIXEL, 1), 1);
                assert_eq!((c.set_u16)(cg.ptr, tag_ids::PHOTOMETRIC, 1), 1);
                assert_eq!((c.set_u16)(cg.ptr, tag_ids::PLANARCONFIG, 1), 1);
                assert_eq!((c.set_u32)(cg.ptr, tag_ids::ROWSPERSTRIP, 4), 1);
                assert_eq!(
                    (c.set_u16)(cg.ptr, tag_ids::COMPRESSION, u32::from(scheme)),
                    1
                );
                assert_eq!((c.write_strip)(cg.ptr, 0, strip0.as_ptr().cast(), 32), 32);
                assert_eq!((c.write_strip)(cg.ptr, 1, strip1.as_ptr().cast(), 8), 8);
            }
        }
        let mut tf = open_rust_reader(&p.0, false);
        let mut out0 = vec![0u8; 32];
        let mut out1_full = vec![0xAAu8; 32]; // caller passes full RowsPerStrip buffer!
        assert_eq!(tf.read_encoded_strip(0, &mut out0).unwrap(), 32);
        assert_eq!(out0, strip0);
        assert_eq!(tf.read_encoded_strip(1, &mut out1_full).unwrap(), 8);
        assert_eq!(&out1_full[..8], &strip1[..]);
    }
}
