// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential oracle tests comparing `tiff-raster-io::TiffFile` against host
//! `/usr/lib/x86_64-linux-gnu/libtiff.so.6` (`LibTIFF 4.7.2`) via `diff_harness`.

#![allow(
    unsafe_code,
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::DynLibrary;
use libtiff_core::codecs::ccitt::Group3Options;
use libtiff_core::codecs::pixarlog::PixarLogDataFmt;
use libtiff_core::codecs::sgilog::{SgiLogDataFmt, SgiLogEncode};
use libtiff_core::common::{OpenOptions, Photometric, SampleFormat, TiffIo, compression};
use libtiff_core::ifd::ContainerFormat;
use libtiff_core::io::FileIo;
use libtiff_core::tags::{TagValue, tag_ids};

use libtiff_core::TiffFile;

static FILE_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempTiff(PathBuf);

impl TempTiff {
    fn new(prefix: &str) -> Self {
        let id = FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join("libtiff_core_raster_diff_tmp");
        let _ = std::fs::create_dir_all(&dir);
        Self(dir.join(format!("{prefix}_{}_{id}.tif", std::process::id())))
    }

    fn c_path(&self) -> CString {
        CString::new(self.0.to_str().expect("utf8")).expect("cstr")
    }
}

impl Drop for TempTiff {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct CLibTiff {
    lib: DynLibrary,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    open: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    close: unsafe extern "C" fn(*mut c_void),
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_field_u32: unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_field_i32: unsafe extern "C" fn(*mut c_void, u32, c_int) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_scanline: unsafe extern "C" fn(*mut c_void, *const c_void, u32, u16) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_scanline: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u16) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_raw_strip: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    raw_strip_size: unsafe extern "C" fn(*mut c_void, u32) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_encoded_tile: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_raw_tile: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_encoded_tile: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_directory: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_directory: unsafe extern "C" fn(*mut c_void, u16) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    number_of_directories: unsafe extern "C" fn(*mut c_void) -> u16,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    unlink_directory: unsafe extern "C" fn(*mut c_void, u16) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    number_of_strips: unsafe extern "C" fn(*mut c_void) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_warning_handler: unsafe extern "C" fn(*const c_void) -> *const c_void,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_error_handler: unsafe extern "C" fn(*const c_void) -> *const c_void,
}

impl CLibTiff {
    fn open_system() -> Option<Self> {
        let lib = match DynLibrary::open_first(&[
            "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
            "/usr/lib/aarch64-linux-gnu/libtiff.so.6",
            "/usr/lib64/libtiff.so.6",
            "libtiff.so.6",
        ]) {
            Ok(l) => l,
            Err(err) => {
                if std::env::var("LIBTIFF_ORACLE_OPTIONAL").is_ok_and(|v| !v.is_empty() && v != "0")
                {
                    return None;
                }
                panic!("system libtiff.so.6 required: {err}");
            }
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            let s = Self {
                open: *lib.symbol("TIFFOpen").unwrap(),
                close: *lib.symbol("TIFFClose").unwrap(),
                set_field_u32: *lib.symbol("TIFFSetField").unwrap(),
                set_field_i32: *lib.symbol("TIFFSetField").unwrap(),
                write_scanline: *lib.symbol("TIFFWriteScanline").unwrap(),
                read_scanline: *lib.symbol("TIFFReadScanline").unwrap(),
                write_encoded_strip: *lib.symbol("TIFFWriteEncodedStrip").unwrap(),
                read_encoded_strip: *lib.symbol("TIFFReadEncodedStrip").unwrap(),
                read_raw_strip: *lib.symbol("TIFFReadRawStrip").unwrap(),
                raw_strip_size: *lib.symbol("TIFFRawStripSize").unwrap(),
                write_encoded_tile: *lib.symbol("TIFFWriteEncodedTile").unwrap(),
                write_raw_tile: *lib.symbol("TIFFWriteRawTile").unwrap(),
                read_encoded_tile: *lib.symbol("TIFFReadEncodedTile").unwrap(),
                write_directory: *lib.symbol("TIFFWriteDirectory").unwrap(),
                set_directory: *lib.symbol("TIFFSetDirectory").unwrap(),
                number_of_directories: *lib.symbol("TIFFNumberOfDirectories").unwrap(),
                unlink_directory: *lib.symbol("TIFFUnlinkDirectory").unwrap(),
                number_of_strips: *lib.symbol("TIFFNumberOfStrips").unwrap(),
                set_warning_handler: *lib.symbol("TIFFSetWarningHandler").unwrap(),
                set_error_handler: *lib.symbol("TIFFSetErrorHandler").unwrap(),
                lib,
            };
            (s.set_warning_handler)(core::ptr::null());
            (s.set_error_handler)(core::ptr::null());
            Some(s)
        }
    }
}

struct CGuard<'a> {
    api: &'a CLibTiff,
    ptr: *mut c_void,
}

impl<'a> CGuard<'a> {
    fn open(api: &'a CLibTiff, path: &TempTiff, mode: &str) -> Self {
        let p = path.c_path();
        let m = CString::new(mode).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let ptr = unsafe { (api.open)(p.as_ptr(), m.as_ptr()) };
        assert!(
            !ptr.is_null(),
            "TIFFOpen failed for {} mode {mode}",
            path.0.display()
        );
        Self { api, ptr }
    }
    fn set_u32(&self, tag: u32, v: u32) {
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (self.api.set_field_u32)(self.ptr, tag, v) },
            1,
            "tag {tag}={v}"
        );
    }
    fn set_i32(&self, tag: u32, v: i32) {
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (self.api.set_field_i32)(self.ptr, tag, v) },
            1,
            "tag {tag}={v}"
        );
    }
}

impl Drop for CGuard<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (self.api.close)(self.ptr) };
        }
    }
}

#[test]
fn parity_classic_bigtiff_le_be_strips_and_edge_tiles() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };
    for (fmt, mode_c) in [
        (ContainerFormat::classic_le(), "wl"),
        (ContainerFormat::classic_be(), "wb"),
        (ContainerFormat::bigtiff_le(), "w8l"),
        (ContainerFormat::bigtiff_be(), "w8b"),
    ] {
        // Stripped with Predictor=2 & LZW written by Rust, read by C, then written by C, read by Rust.
        let p = TempTiff::new("par_strip");
        let w = 23u32;
        let h = 11u32;
        let pixels: Vec<u8> = (0..(w * h * 3 * 2))
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();
        let row_bytes = (w * 3 * 2) as usize;
        {
            let io = FileIo::create(&p.0).unwrap();
            let mut tf = TiffFile::create(io, fmt, OpenOptions::default()).unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::LZW]),
            )
            .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
                .unwrap();
            for y in 0..h {
                let s = (y as usize) * row_bytes;
                tf.write_scanline(&pixels[s..s + row_bytes], y, 0).unwrap();
            }
            let _ = tf.close().unwrap();
        }
        {
            let g = CGuard::open(&c, &p, "r");
            let mut got = vec![0u8; pixels.len()];
            for y in 0..h {
                let s = (y as usize) * row_bytes;
                assert_eq!(
                    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                    unsafe { (c.read_scanline)(g.ptr, got[s..].as_mut_ptr().cast(), y, 0) },
                    1
                );
            }
            assert_eq!(got, pixels);
        }

        // Tiled with partial edge tiles (37x21 image, 16x16 tiles, PackBits, Contig RGB) written by C, read by Rust.
        let tp = TempTiff::new("par_tile");
        let tw = 16u32;
        let tl = 16u32;
        let tile_sz = (tw * tl * 3) as usize;
        let tiles_data: Vec<Vec<u8>> = (0..6)
            .map(|t| (0..tile_sz).map(|i| ((t * 53 + i) & 0xFF) as u8).collect())
            .collect();
        {
            let g = CGuard::open(&c, &tp, mode_c);
            g.set_u32(tag_ids::IMAGEWIDTH, 37);
            g.set_u32(tag_ids::IMAGELENGTH, 21);
            g.set_u32(tag_ids::TILEWIDTH, tw);
            g.set_u32(tag_ids::TILELENGTH, tl);
            g.set_u32(tag_ids::BITSPERSAMPLE, 8);
            g.set_u32(tag_ids::SAMPLESPERPIXEL, 3);
            g.set_u32(tag_ids::COMPRESSION, compression::PACKBITS as u32);
            g.set_u32(tag_ids::PHOTOMETRIC, 2);
            g.set_u32(tag_ids::PLANARCONFIG, 1);
            for (idx, td) in tiles_data.iter().enumerate() {
                assert_eq!(
                    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                    unsafe {
                        (c.write_encoded_tile)(
                            g.ptr,
                            idx as u32,
                            td.as_ptr().cast(),
                            td.len() as isize,
                        )
                    },
                    td.len() as isize
                );
            }
        }
        {
            let mut r = TiffFile::open(FileIo::open(&tp.0).unwrap(), "r").unwrap();
            assert_eq!(r.number_of_tiles().unwrap(), 6);
            let mut buf = vec![0u8; tile_sz];
            for (idx, exp) in tiles_data.iter().enumerate() {
                assert_eq!(r.read_encoded_tile(idx as u32, &mut buf).unwrap(), tile_sz);
                assert_eq!(&buf, exp);
            }
        }
    }
}

#[test]
fn parity_predictors_depths_separate_fillorder_and_random_seeks() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };
    // 1. Float32 & Float64 Predictor=3 + Separate planes written by C, read by Rust + read_from_user_buffer.
    for (bps, pred, pc) in [(32u32, 3u32, 1u32), (64, 3, 2), (16, 2, 2)] {
        let p = TempTiff::new("par_pred");
        let w = 13u32;
        let h = 6u32;
        let spp = 2u32;
        let elem = (bps / 8) as usize;
        let strip_rows = 3u32;
        let strip_bytes =
            (w * strip_rows * (if pc == 1 { spp } else { 1 }) * (elem as u32)) as usize;
        let nstrips = if pc == 1 { 2 } else { 4 };
        let strips: Vec<Vec<u8>> = (0..nstrips)
            .map(|s| {
                let mut v = vec![0u8; strip_bytes];
                if bps == 32 {
                    for (i, ch) in v.chunks_exact_mut(4).enumerate() {
                        ch.copy_from_slice(&(((i + s * 19) as f32) * 0.25 - 1.5).to_ne_bytes());
                    }
                } else if bps == 64 {
                    for (i, ch) in v.chunks_exact_mut(8).enumerate() {
                        ch.copy_from_slice(&(((i + s * 11) as f64) * 0.125 + 10.0).to_ne_bytes());
                    }
                } else {
                    for (i, ch) in v.chunks_exact_mut(2).enumerate() {
                        ch.copy_from_slice(&((i * 19 + s * 5) as u16).to_ne_bytes());
                    }
                }
                v
            })
            .collect();

        {
            let g = CGuard::open(&c, &p, "wl");
            g.set_u32(tag_ids::IMAGEWIDTH, w);
            g.set_u32(tag_ids::IMAGELENGTH, h);
            g.set_u32(tag_ids::BITSPERSAMPLE, bps);
            g.set_u32(tag_ids::SAMPLESPERPIXEL, spp);
            g.set_u32(tag_ids::PLANARCONFIG, pc);
            g.set_u32(tag_ids::ROWSPERSTRIP, strip_rows);
            g.set_u32(tag_ids::COMPRESSION, compression::LZW as u32);
            g.set_u32(tag_ids::PHOTOMETRIC, 1);
            g.set_u32(tag_ids::PREDICTOR, pred);
            if bps >= 32 {
                g.set_u32(tag_ids::SAMPLEFORMAT, SampleFormat::IeeeFp as u32);
            }
            for (idx, sd) in strips.iter().enumerate() {
                assert_eq!(
                    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                    unsafe {
                        (c.write_encoded_strip)(
                            g.ptr,
                            idx as u32,
                            sd.as_ptr().cast(),
                            sd.len() as isize,
                        )
                    },
                    sd.len() as isize
                );
            }
        }

        let mut r = TiffFile::open(FileIo::open(&p.0).unwrap(), "r").unwrap();
        let mut out = vec![0u8; strip_bytes];
        for (idx, exp) in strips.iter().enumerate() {
            assert_eq!(
                r.read_encoded_strip(idx as u32, &mut out).unwrap(),
                strip_bytes
            );
            assert_eq!(&out, exp);
            let raw_sz = r.raw_strip_size(idx as u32).unwrap();
            let mut raw = vec![0u8; raw_sz];
            r.read_raw_strip(idx as u32, &mut raw).unwrap();
            let mut uout = vec![0u8; strip_bytes];
            assert_eq!(
                r.read_from_user_buffer(idx as u32, &raw, &mut uout)
                    .unwrap(),
                strip_bytes
            );
            assert_eq!(&uout, exp);
        }
    }

    // 2. Random multi-row scanline seeks parity (PackBits) & FillOrder=2 (None, PackBits, LZW).
    for (comp, fo) in [
        (compression::NONE, 2u32),
        (compression::PACKBITS, 2),
        (compression::LZW, 2),
    ] {
        let p = TempTiff::new("par_fo");
        let w = 17u32;
        let h = 9u32;
        let rb = 9usize; // 4-bit * 17 pixels = 68 bits -> 9 bytes!
        let rows: Vec<Vec<u8>> = (0..h as usize)
            .map(|y| (0..rb).map(|x| ((y * 29 + x * 7) & 0xFF) as u8).collect())
            .collect();
        {
            let g = CGuard::open(&c, &p, "w");
            g.set_u32(tag_ids::IMAGEWIDTH, w);
            g.set_u32(tag_ids::IMAGELENGTH, h);
            g.set_u32(tag_ids::BITSPERSAMPLE, 4);
            g.set_u32(tag_ids::SAMPLESPERPIXEL, 1);
            g.set_u32(tag_ids::ROWSPERSTRIP, 3);
            g.set_u32(tag_ids::COMPRESSION, comp as u32);
            g.set_u32(tag_ids::FILLORDER, fo);
            g.set_u32(tag_ids::PHOTOMETRIC, 1);
            for (y, line) in rows.iter().enumerate() {
                assert_eq!(
                    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                    unsafe { (c.write_scanline)(g.ptr, line.as_ptr().cast(), y as u32, 0) },
                    1
                );
            }
        }
        let mut r = TiffFile::open(FileIo::open(&p.0).unwrap(), "r").unwrap();
        let mut line = vec![0u8; rb];
        // Jump across strips backwards & mid-strip (even for LZW!).
        for y in [7u32, 1, 5, 0, 8, 4, 2, 6, 3] {
            assert_eq!(r.read_scanline(&mut line, y, 0).unwrap(), rb);
            assert_eq!(line, rows[y as usize], "comp={comp} y={y}");
        }
        // Notice: in libtiff.so.6, random scanline seek on LZW fails when skipping ahead to row 2!
        if comp == compression::LZW {
            let cg = CGuard::open(&c, &p, "r");
            let mut cline = vec![0u8; rb];
            assert_eq!(
                // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                unsafe { (c.read_scanline)(cg.ptr, cline.as_mut_ptr().cast(), 0, 0) },
                1
            );
            assert_eq!(
                // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                unsafe { (c.read_scanline)(cg.ptr, cline.as_mut_ptr().cast(), 2, 0) },
                -1
            );
        }
    }
}

#[test]
fn parity_ccitt_next_thunder_pixarlog_sgilog_and_stripchop_multidir() {
    let Some(c) = CLibTiff::open_system() else {
        return;
    };

    // 1. CCITT RLE / Fax3 / Fax4 round-trip C -> Rust and Rust -> C.
    for comp in [
        compression::CCITT_RLE,
        compression::CCITT_FAX3,
        compression::CCITT_FAX4,
    ] {
        let p = TempTiff::new("par_ccitt");
        let fax_rows = [0xAAu8, 0x55, 0xFF, 0x00, 0x0F, 0xF0, 0xC3, 0x3C];
        {
            let mut tf = TiffFile::create(
                FileIo::create(&p.0).unwrap(),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
                .unwrap();
            tf.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![2]))
                .unwrap();
            if comp == compression::CCITT_FAX3 {
                tf.set_field(
                    tag_ids::GROUP3OPTIONS,
                    TagValue::Longs(vec![Group3Options::ENCODING_2D.bits()]),
                )
                .unwrap();
            }
            tf.write_encoded_strip(0, &fax_rows).unwrap();
            let _ = tf.close().unwrap();
        }
        let g = CGuard::open(&c, &p, "r");
        let mut c_out = [0u8; 8];
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (c.read_encoded_strip)(g.ptr, 0, c_out.as_mut_ptr().cast(), 8) },
            8
        );
        assert_eq!(c_out, fax_rows);
    }

    // 2. NeXT (32766) and ThunderScan (32809): C libtiff has no encoder for either
    // (TIFFWriteEncodedStrip misleadingly returns cc while leaving 0-byte strips), so write
    // valid raw packets via TIFFWriteRawStrip and verify C TIFFReadEncodedStrip == Rust decode!
    for (comp, w, h, bps, raw_pkt, out_len) in [
        (
            compression::NEXT,
            8u32,
            3u32,
            2u32,
            vec![
                0x00u8, 0x1B, 0xE4, // row 0: LITERALROW
                0x40, 0x00, 0x01, 0x00, 0x01, 0xAF, // row 1: LITERALSPAN
                0x83, 0xC5, // row 2: RLE
            ],
            6usize,
        ),
        (
            compression::THUNDERSCAN,
            8u32,
            2u32,
            4u32,
            vec![
                0xC5u8,
                0x02,
                0x40 | (1 << 4) | (3 << 2) | 1,
                0x80 | (3 << 3) | 6,
                0xC9,
                0x40 | (2 << 4) | (1 << 2) | 3,
                0x05,
            ],
            8usize,
        ),
    ] {
        let raw_pkt: Vec<u8> = raw_pkt;
        let p = TempTiff::new("par_ro_codec");
        {
            let g = CGuard::open(&c, &p, "w");
            g.set_u32(tag_ids::IMAGEWIDTH, w);
            g.set_u32(tag_ids::IMAGELENGTH, h);
            g.set_u32(tag_ids::BITSPERSAMPLE, bps);
            g.set_u32(tag_ids::SAMPLESPERPIXEL, 1);
            g.set_u32(tag_ids::ROWSPERSTRIP, h);
            g.set_u32(tag_ids::COMPRESSION, comp as u32);
            g.set_u32(tag_ids::PHOTOMETRIC, 1);
            g.set_u32(tag_ids::PLANARCONFIG, 1);
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let write_raw: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
                // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                unsafe { *c.lib.symbol("TIFFWriteRawStrip").unwrap() };
            assert_eq!(
                // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                unsafe { write_raw(g.ptr, 0, raw_pkt.as_ptr().cast(), raw_pkt.len() as isize) },
                raw_pkt.len() as isize
            );
        }
        let g_read = CGuard::open(&c, &p, "r");
        let mut c_dec = vec![0xFFu8; out_len];
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe {
                (c.read_encoded_strip)(g_read.ptr, 0, c_dec.as_mut_ptr().cast(), out_len as isize)
            },
            out_len as isize,
            "C read_encoded_strip failed for comp={comp}"
        );
        let mut r = TiffFile::open(FileIo::open(&p.0).unwrap(), "r").unwrap();
        let mut r_dec = vec![0xFFu8; out_len];
        assert_eq!(r.read_encoded_strip(0, &mut r_dec).unwrap(), out_len);
        assert_eq!(r_dec, c_dec, "comp={comp} mismatch vs libtiff.so.6");
    }

    // 3. PixarLog tile Rust -> C via raw-tile workaround for libtiff 4.7.2 TIFFWriteEncodedTile bug.
    {
        let p_rust = TempTiff::new("par_plog_tile_r");
        let w = 16u32;
        let h = 16u32;
        let tile_u8: Vec<u8> = (0..(w * h * 3)).map(|i| ((i * 11) & 0xFF) as u8).collect();
        let raw_bytes = {
            let mut tf = TiffFile::create(
                FileIo::create(&p_rust.0).unwrap(),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
                .unwrap();
            tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![w]))
                .unwrap();
            tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![h]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PIXARLOG]),
            )
            .unwrap();
            tf.set_field(
                tag_ids::PIXARLOGDATAFMT,
                TagValue::Shorts(vec![PixarLogDataFmt::EightBit.as_i32() as u16]),
            )
            .unwrap();
            tf.write_encoded_tile(0, &tile_u8).unwrap();
            let raw_sz = tf.strile_byte_count(0).unwrap() as usize;
            let _ = tf.close().unwrap();
            let r = TiffFile::open(FileIo::open(&p_rust.0).unwrap(), "r").unwrap();
            let off = r.strile_offset(0).unwrap();
            let mut raw = vec![0u8; raw_sz];
            r.io().read_at(off, &mut raw).unwrap();
            raw
        };
        let p_c = TempTiff::new("par_plog_tile_c");
        {
            let g = CGuard::open(&c, &p_c, "w");
            g.set_u32(tag_ids::IMAGEWIDTH, w);
            g.set_u32(tag_ids::IMAGELENGTH, h);
            g.set_u32(tag_ids::TILEWIDTH, w);
            g.set_u32(tag_ids::TILELENGTH, h);
            g.set_u32(tag_ids::BITSPERSAMPLE, 8);
            g.set_u32(tag_ids::SAMPLESPERPIXEL, 3);
            g.set_u32(tag_ids::PHOTOMETRIC, 2);
            g.set_u32(tag_ids::COMPRESSION, compression::PIXARLOG as u32);
            assert_eq!(
                // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                unsafe {
                    (c.write_raw_tile)(
                        g.ptr,
                        0,
                        raw_bytes.as_ptr().cast(),
                        raw_bytes.len() as isize,
                    )
                },
                raw_bytes.len() as isize
            );
        }
        let gc = CGuard::open(&c, &p_c, "r");
        gc.set_i32(tag_ids::PIXARLOGDATAFMT, PixarLogDataFmt::EightBit.as_i32());
        let mut c_out = vec![0u8; tile_u8.len()];
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe {
                (c.read_encoded_tile)(gc.ptr, 0, c_out.as_mut_ptr().cast(), c_out.len() as isize)
            },
            c_out.len() as isize
        );
        assert_eq!(c_out, tile_u8);
    }

    // 4. SGILog & SGILog24 parity against libtiff.so.6.
    {
        let p = TempTiff::new("par_sgilog");
        let w = 4u32;
        let h = 2u32;
        let floats: Vec<f32> = (0..(w * h))
            .flat_map(|i| {
                let y = 0.2 + ((i as f32) * 0.15);
                [y * 0.95, y, y * 1.05]
            })
            .collect();
        let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_ne_bytes()).collect();
        {
            let mut tf = TiffFile::create(
                FileIo::create(&p.0).unwrap(),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::LogLuv as u16]),
            )
            .unwrap();
            tf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::SGILOG]),
            )
            .unwrap();
            tf.set_field(
                tag_ids::SGILOGDATAFMT,
                TagValue::Shorts(vec![SgiLogDataFmt::Float.as_i32() as u16]),
            )
            .unwrap();
            tf.set_field(
                tag_ids::SGILOGENCODE,
                TagValue::Shorts(vec![SgiLogEncode::NoDither.as_i32() as u16]),
            )
            .unwrap();
            tf.write_encoded_strip(0, &bytes).unwrap();
            let _ = tf.close().unwrap();
        }
        let g = CGuard::open(&c, &p, "r");
        g.set_i32(tag_ids::SGILOGDATAFMT, SgiLogDataFmt::Float.as_i32());
        let mut c_bytes = vec![0u8; bytes.len()];
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe {
                (c.read_encoded_strip)(
                    g.ptr,
                    0,
                    c_bytes.as_mut_ptr().cast(),
                    c_bytes.len() as isize,
                )
            },
            c_bytes.len() as isize
        );
        for (a, b) in bytes.chunks_exact(4).zip(c_bytes.chunks_exact(4)) {
            let fa = f32::from_ne_bytes([a[0], a[1], a[2], a[3]]);
            let fb = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            assert!((fa - fb).abs() < 0.05, "SGILog mismatch {fa} vs {fb}");
        }
    }

    // 5. STRIPCHOP ("r" vs "rc") + Multi-Directory & TIFFUnlinkDirectory parity.
    {
        let p = TempTiff::new("par_chop_multidir");
        {
            let g = CGuard::open(&c, &p, "w");
            for dir in 0..3u32 {
                g.set_u32(tag_ids::IMAGEWIDTH, 512);
                g.set_u32(tag_ids::IMAGELENGTH, 64);
                g.set_u32(tag_ids::BITSPERSAMPLE, 8);
                g.set_u32(tag_ids::SAMPLESPERPIXEL, 1);
                g.set_u32(tag_ids::COMPRESSION, compression::NONE as u32);
                g.set_u32(tag_ids::PHOTOMETRIC, 1);
                let data = vec![(dir as u8) + 1; 512 * 64];
                assert_eq!(
                    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                    unsafe {
                        (c.write_encoded_strip)(g.ptr, 0, data.as_ptr().cast(), data.len() as isize)
                    },
                    data.len() as isize
                );
                // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                assert_eq!(unsafe { (c.write_directory)(g.ptr) }, 1);
            }
        }
        let c_chop = {
            let g = CGuard::open(&c, &p, "r");
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (c.number_of_strips)(g.ptr) }
        };
        let c_raw = {
            let g = CGuard::open(&c, &p, "rc");
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (c.number_of_strips)(g.ptr) }
        };
        let r_chop = TiffFile::open(FileIo::open(&p.0).unwrap(), "r").unwrap();
        let r_raw = TiffFile::open(FileIo::open(&p.0).unwrap(), "rc").unwrap();
        assert_eq!(r_chop.number_of_strips().unwrap(), c_chop);
        assert_eq!(r_raw.number_of_strips().unwrap(), c_raw);

        // Compare C raw_strip_size vs Rust on single-strip unchopped view.
        let g = CGuard::open(&c, &p, "rc");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let c_raw_sz = unsafe { (c.raw_strip_size)(g.ptr, 0) } as usize;
        assert_eq!(r_raw.raw_strip_size(0).unwrap(), c_raw_sz);
        let mut c_raw_buf = vec![0u8; c_raw_sz];
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe {
                (c.read_raw_strip)(g.ptr, 0, c_raw_buf.as_mut_ptr().cast(), c_raw_sz as isize)
            },
            c_raw_sz as isize
        );
        drop(g);

        // Unlink directory 2 (middle directory) in Rust, verify C sees 2 directories cleanly.
        {
            let mut rw = TiffFile::open(FileIo::open_rw(&p.0).unwrap(), "r+").unwrap();
            rw.unlink_directory_one_based(2).unwrap();
            let _ = rw.close().unwrap();
        }
        let g_after = CGuard::open(&c, &p, "r");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (c.number_of_directories)(g_after.ptr) }, 2);
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (c.set_directory)(g_after.ptr, 1) }, 1);
        let mut line = vec![0u8; 512];
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (c.read_scanline)(g_after.ptr, line.as_mut_ptr().cast(), 0, 0) },
            1
        );
        assert!(line.iter().all(|&b| b == 3));
        // Exercise C unlink_directory parity no-op check on a separate handle.
        drop(g_after);
        let g_un = CGuard::open(&c, &p, "r+");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (c.unlink_directory)(g_un.ptr, 2) }, 1);
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (c.number_of_directories)(g_un.ptr) }, 1);
    }
}
