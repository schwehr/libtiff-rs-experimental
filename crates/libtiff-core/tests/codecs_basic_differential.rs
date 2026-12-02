// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential tests comparing `s1-t15-t16-codecs` against `/usr/lib/x86_64-linux-gnu/libtiff.so.6`
//! loaded via `diff_harness::DynLibrary`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::ffi::{CStr, c_char, c_int, c_void};
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::DynLibrary;
use libtiff_core::codecs::registry::BUILTIN_SCHEMES;
use libtiff_core::codecs::{
    Codec, CodecParams, CodecRegistry, DumpModeCodec, LzwCodec, NextCodec, PackBitsCodec,
    ThunderScanCodec,
};
use libtiff_core::common::compression;

#[repr(C)]
struct CTiffCodec {
    name: *mut c_char,
    scheme: u16,
    init: *mut c_void,
}

const TIFFTAG_IMAGEWIDTH: u32 = 256;
const TIFFTAG_IMAGELENGTH: u32 = 257;
const TIFFTAG_BITSPERSAMPLE: u32 = 258;
const TIFFTAG_COMPRESSION: u32 = 259;
const TIFFTAG_PHOTOMETRIC: u32 = 262;
const TIFFTAG_SAMPLESPERPIXEL: u32 = 277;
const TIFFTAG_ROWSPERSTRIP: u32 = 278;
const TIFFTAG_STRIPBYTECOUNTS: u32 = 279;
const TIFFTAG_PLANARCONFIG: u32 = 284;
const TIFFTAG_PREDICTOR: u32 = 317;
const TIFFTAG_TILEWIDTH: u32 = 322;
const TIFFTAG_TILELENGTH: u32 = 323;
const TIFFTAG_TILEBYTECOUNTS: u32 = 325;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

fn temp_tiff_path(tag: &str) -> PathBuf {
    let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("s1_t15_t16_diff_{pid}_{id}_{tag}.tif"))
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct CLibTiff {
    lib: DynLibrary,
}

impl CLibTiff {
    fn open() -> Self {
        let lib = DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libtiff.so.6"])
            .expect("system libtiff.so.6 must be installed");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let set_err: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                *lib.symbol("TIFFSetErrorHandler").unwrap();
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let set_warn: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                *lib.symbol("TIFFSetWarningHandler").unwrap();
            set_err(core::ptr::null_mut());
            set_warn(core::ptr::null_mut());
        }
        Self { lib }
    }

    fn tiff_open(&self, path: &std::path::Path, mode: &str) -> *mut c_void {
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let c_mode = CString::new(mode).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void =
                *self.lib.symbol("TIFFOpen").unwrap();
            f(c_path.as_ptr(), c_mode.as_ptr())
        }
    }

    fn tiff_close(&self, tif: *mut c_void) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void) = *self.lib.symbol("TIFFClose").unwrap();
            f(tif);
        }
    }

    fn set_field_u32(&self, tif: *mut c_void, tag: u32, val: u32) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int =
                *self.lib.symbol("TIFFSetField").unwrap();
            assert_eq!(f(tif, tag, val), 1, "TIFFSetField({tag}, {val}) failed");
        }
    }

    fn get_strip_bytecounts(&self, tif: *mut c_void) -> Vec<u64> {
        let mut ptr: *mut u64 = core::ptr::null_mut();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let nstrips_fn: unsafe extern "C" fn(*mut c_void) -> u32 =
                *self.lib.symbol("TIFFNumberOfStrips").unwrap();
            let n = nstrips_fn(tif) as usize;
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int =
                *self.lib.symbol("TIFFGetField").unwrap();
            assert_eq!(f(tif, TIFFTAG_STRIPBYTECOUNTS, &raw mut ptr), 1);
            core::slice::from_raw_parts(ptr, n).to_vec()
        }
    }

    fn get_tile_bytecounts(&self, tif: *mut c_void) -> Vec<u64> {
        let mut ptr: *mut u64 = core::ptr::null_mut();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let ntiles_fn: unsafe extern "C" fn(*mut c_void) -> u32 =
                *self.lib.symbol("TIFFNumberOfTiles").unwrap();
            let n = ntiles_fn(tif) as usize;
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int =
                *self.lib.symbol("TIFFGetField").unwrap();
            assert_eq!(f(tif, TIFFTAG_TILEBYTECOUNTS, &raw mut ptr), 1);
            core::slice::from_raw_parts(ptr, n).to_vec()
        }
    }

    fn write_encoded_strip(&self, tif: *mut c_void, strip: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
                *self.lib.symbol("TIFFWriteEncodedStrip").unwrap();
            let rc = f(tif, strip, data.as_ptr().cast(), data.len() as isize);
            assert_eq!(rc, data.len() as isize, "TIFFWriteEncodedStrip failed");
        }
    }

    fn write_raw_strip(&self, tif: *mut c_void, strip: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
                *self.lib.symbol("TIFFWriteRawStrip").unwrap();
            let rc = f(tif, strip, data.as_ptr().cast(), data.len() as isize);
            assert_eq!(rc, data.len() as isize, "TIFFWriteRawStrip failed");
        }
    }

    fn read_encoded_strip(&self, tif: *mut c_void, strip: u32, out: &mut [u8]) -> isize {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize =
                *self.lib.symbol("TIFFReadEncodedStrip").unwrap();
            f(tif, strip, out.as_mut_ptr().cast(), out.len() as isize)
        }
    }

    fn read_raw_strip(&self, tif: *mut c_void, strip: u32, out: &mut [u8]) -> isize {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize =
                *self.lib.symbol("TIFFReadRawStrip").unwrap();
            f(tif, strip, out.as_mut_ptr().cast(), out.len() as isize)
        }
    }

    fn write_encoded_tile(&self, tif: *mut c_void, tile: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
                *self.lib.symbol("TIFFWriteEncodedTile").unwrap();
            let rc = f(tif, tile, data.as_ptr().cast(), data.len() as isize);
            assert_eq!(rc, data.len() as isize, "TIFFWriteEncodedTile failed");
        }
    }

    fn read_raw_tile(&self, tif: *mut c_void, tile: u32, out: &mut [u8]) -> isize {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize =
                *self.lib.symbol("TIFFReadRawTile").unwrap();
            f(tif, tile, out.as_mut_ptr().cast(), out.len() as isize)
        }
    }

    fn read_encoded_tile(&self, tif: *mut c_void, tile: u32, out: &mut [u8]) -> isize {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize =
                *self.lib.symbol("TIFFReadEncodedTile").unwrap();
            f(tif, tile, out.as_mut_ptr().cast(), out.len() as isize)
        }
    }

    fn write_raw_tile(&self, tif: *mut c_void, tile: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
                *self.lib.symbol("TIFFWriteRawTile").unwrap();
            let rc = f(tif, tile, data.as_ptr().cast(), data.len() as isize);
            assert_eq!(rc, data.len() as isize, "TIFFWriteRawTile failed");
        }
    }

    fn find_codec(&self, scheme: u16) -> Option<String> {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(u16) -> *const CTiffCodec =
                *self.lib.symbol("TIFFFindCODEC").unwrap();
            let p = f(scheme);
            if p.is_null() {
                None
            } else {
                Some(CStr::from_ptr((*p).name).to_string_lossy().into_owned())
            }
        }
    }

    fn is_codec_configured(&self, scheme: u16) -> bool {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let f: unsafe extern "C" fn(u16) -> c_int =
                *self.lib.symbol("TIFFIsCODECConfigured").unwrap();
            f(scheme) != 0
        }
    }
}

fn c_encode_strip(c: &CLibTiff, params: &CodecParams, raw_pixels: &[u8]) -> Vec<u8> {
    let path = temp_tiff_path("enc_strip");
    let _guard = TempFileGuard(path.clone());
    let tif = c.tiff_open(&path, "w");
    assert!(!tif.is_null());
    c.set_field_u32(tif, TIFFTAG_IMAGEWIDTH, params.image_width);
    c.set_field_u32(tif, TIFFTAG_IMAGELENGTH, params.image_length);
    c.set_field_u32(
        tif,
        TIFFTAG_BITSPERSAMPLE,
        u32::from(params.bits_per_sample),
    );
    c.set_field_u32(
        tif,
        TIFFTAG_SAMPLESPERPIXEL,
        u32::from(params.samples_per_pixel),
    );
    c.set_field_u32(tif, TIFFTAG_ROWSPERSTRIP, params.image_length);
    c.set_field_u32(tif, TIFFTAG_COMPRESSION, u32::from(params.compression));
    c.set_field_u32(tif, TIFFTAG_PHOTOMETRIC, 1);
    c.set_field_u32(tif, TIFFTAG_PLANARCONFIG, 1);
    c.write_encoded_strip(tif, 0, raw_pixels);
    c.tiff_close(tif);

    let rtif = c.tiff_open(&path, "r");
    assert!(!rtif.is_null());
    let counts = c.get_strip_bytecounts(rtif);
    let mut raw = vec![0u8; counts[0] as usize];
    let n = c.read_raw_strip(rtif, 0, &mut raw);
    assert_eq!(n, raw.len() as isize);
    c.tiff_close(rtif);
    raw
}

fn c_decode_raw_strip(
    c: &CLibTiff,
    params: &CodecParams,
    compressed: &[u8],
    expected_out_len: usize,
) -> Result<Vec<u8>, ()> {
    let path = temp_tiff_path("dec_strip");
    let _guard = TempFileGuard(path.clone());
    let tif = c.tiff_open(&path, "w");
    assert!(!tif.is_null());
    c.set_field_u32(tif, TIFFTAG_IMAGEWIDTH, params.image_width);
    c.set_field_u32(tif, TIFFTAG_IMAGELENGTH, params.image_length);
    c.set_field_u32(
        tif,
        TIFFTAG_BITSPERSAMPLE,
        u32::from(params.bits_per_sample),
    );
    c.set_field_u32(
        tif,
        TIFFTAG_SAMPLESPERPIXEL,
        u32::from(params.samples_per_pixel),
    );
    c.set_field_u32(tif, TIFFTAG_ROWSPERSTRIP, params.image_length);
    c.set_field_u32(tif, TIFFTAG_COMPRESSION, u32::from(params.compression));
    c.set_field_u32(tif, TIFFTAG_PHOTOMETRIC, 1);
    c.set_field_u32(tif, TIFFTAG_PLANARCONFIG, 1);
    c.write_raw_strip(tif, 0, compressed);
    c.tiff_close(tif);

    let rtif = c.tiff_open(&path, "r");
    assert!(!rtif.is_null());
    let mut out = vec![0u8; expected_out_len];
    let n = c.read_encoded_strip(rtif, 0, &mut out);
    c.tiff_close(rtif);
    if n == expected_out_len as isize {
        Ok(out)
    } else {
        Err(())
    }
}

fn rust_encode(codec: &mut dyn Codec, params: &CodecParams, raw: &[u8]) -> Vec<u8> {
    codec.setup_encode(params).unwrap();
    codec.pre_encode(params, 0).unwrap();
    let mut out = Vec::new();
    codec.encode_strip_or_tile(params, raw, &mut out).unwrap();
    codec.post_encode(params, &mut out).unwrap();
    out
}

fn rust_decode(
    codec: &mut dyn Codec,
    params: &CodecParams,
    comp: &[u8],
    out_len: usize,
) -> Vec<u8> {
    codec.setup_decode(params).unwrap();
    codec.pre_decode(params, 0).unwrap();
    let mut out = vec![0u8; out_len];
    let n = codec.decode_strip_or_tile(params, comp, &mut out).unwrap();
    assert_eq!(n, out_len);
    out
}

fn prng_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push((s >> 56) as u8);
    }
    out
}

#[test]
fn diff_builtin_codec_names_against_libtiff() {
    let c = CLibTiff::open();
    let reg = CodecRegistry::with_builtins();
    for &(scheme, rust_name) in BUILTIN_SCHEMES {
        let c_name = c
            .find_codec(scheme)
            .unwrap_or_else(|| panic!("libtiff missing scheme {scheme}"));
        assert_eq!(
            c_name, rust_name,
            "scheme {scheme} name mismatch: C={c_name:?} Rust={rust_name:?}"
        );
        assert_eq!(reg.find_codec(scheme).unwrap().name, c_name);
    }
    assert!(c.is_codec_configured(compression::NONE));
    assert!(c.is_codec_configured(compression::PACKBITS));
    assert!(c.is_codec_configured(compression::LZW));
    assert!(c.is_codec_configured(compression::NEXT));
    assert!(c.is_codec_configured(compression::THUNDERSCAN));
}

#[test]
fn diff_none_and_packbits_cross_encode_decode() {
    let c = CLibTiff::open();
    let datasets = [
        ("zeros", 64u32, 32u32, 8u16, 1u16, vec![0u8; 64 * 32]),
        (
            "ramp",
            97,
            19,
            8,
            3,
            (0..97 * 19 * 3).map(|i| (i * 13) as u8).collect(),
        ),
        ("random", 128, 64, 8, 1, prng_bytes(0xCAFE_BABE, 128 * 64)),
        (
            "mixed_runs",
            80,
            24,
            8,
            1,
            (0..80 * 24)
                .map(|i| {
                    if (i / 17) % 2 == 0 {
                        0xAA
                    } else {
                        (i * 7) as u8
                    }
                })
                .collect(),
        ),
        (
            "1bit_packed",
            53,
            15,
            1,
            1,
            prng_bytes(0x1122, 53_usize.div_ceil(8) * 15),
        ),
        (
            "16bit_rgb",
            40,
            12,
            16,
            3,
            prng_bytes(0x3344, 40 * 12 * 3 * 2),
        ),
    ];

    for (label, w, h, bps, spp, raw) in &datasets {
        for scheme in [compression::NONE, compression::PACKBITS] {
            let params = CodecParams::for_strip(scheme, *w, *h, *bps, *spp).unwrap();
            let c_comp = c_encode_strip(&c, &params, raw);
            let mut r_codec: Box<dyn Codec> = if scheme == compression::NONE {
                Box::new(DumpModeCodec::new())
            } else {
                Box::new(PackBitsCodec::new())
            };

            let r_dec_from_c = rust_decode(&mut *r_codec, &params, &c_comp, raw.len());
            assert_eq!(&r_dec_from_c, raw, "{label} scheme={scheme} C->Rust failed");

            let r_comp = rust_encode(&mut *r_codec, &params, raw);
            let c_dec_from_r = c_decode_raw_strip(&c, &params, &r_comp, raw.len())
                .unwrap_or_else(|()| panic!("{label} scheme={scheme} Rust->C decode failed"));
            assert_eq!(
                &c_dec_from_r, raw,
                "{label} scheme={scheme} Rust->C mismatch"
            );
        }
    }
}

#[test]
fn diff_lzw_cross_encode_decode_large_and_tiled() {
    let c = CLibTiff::open();

    // Cross-test across sizes forcing 9->10->11->12 bit transitions and 4096-entry resets!
    let cases = [
        ("tiny_1b", 13u32, 3u32, 8u16, 1u16, vec![42u8; 39]),
        ("511_boundary", 512, 2, 8, 1, prng_bytes(1, 1024)),
        ("random_32k", 256, 128, 8, 1, prng_bytes(0xDEAD_BEEF, 32768)),
        (
            "raster_gradient_24k",
            128,
            64,
            8,
            3,
            (0..128 * 64 * 3)
                .map(|i| ((i / 3) ^ (i % 19)) as u8)
                .collect(),
        ),
        ("repeated_runs_16k", 128, 128, 8, 1, vec![0x5A; 16384]),
        (
            "1bit_lzw",
            101,
            40,
            1,
            1,
            prng_bytes(0x55AA, 101_usize.div_ceil(8) * 40),
        ),
        ("32bit_lzw", 32, 32, 32, 1, prng_bytes(0x9988, 32 * 32 * 4)),
        ("64bit_lzw", 16, 16, 64, 1, prng_bytes(0x7766, 16 * 16 * 8)),
    ];

    for (label, w, h, bps, spp, raw) in &cases {
        let params = CodecParams::for_strip(compression::LZW, *w, *h, *bps, *spp).unwrap();
        let c_comp = c_encode_strip(&c, &params, raw);
        let mut codec = LzwCodec::new();

        let r_from_c = rust_decode(&mut codec, &params, &c_comp, raw.len());
        assert_eq!(&r_from_c, raw, "LZW C->Rust failed for {label}");

        let r_comp = rust_encode(&mut codec, &params, raw);
        let c_from_r = c_decode_raw_strip(&c, &params, &r_comp, raw.len())
            .unwrap_or_else(|()| panic!("LZW Rust->C failed for {label}"));
        assert_eq!(&c_from_r, raw, "LZW Rust->C mismatch for {label}");
    }

    // Tile round-trip (16x16 tiles, 32x32 image, RGB 8-bit)
    let tile_raw = prng_bytes(0xABCD_1234, 16 * 16 * 3);
    let tile_params = CodecParams::for_tile(compression::LZW, 16, 16, 8, 3).unwrap();
    let mut codec = LzwCodec::new();
    let r_tile_comp = rust_encode(&mut codec, &tile_params, &tile_raw);

    let path = temp_tiff_path("lzw_tile");
    let _guard = TempFileGuard(path.clone());
    let tif = c.tiff_open(&path, "w");
    c.set_field_u32(tif, TIFFTAG_IMAGEWIDTH, 16);
    c.set_field_u32(tif, TIFFTAG_IMAGELENGTH, 16);
    c.set_field_u32(tif, TIFFTAG_TILEWIDTH, 16);
    c.set_field_u32(tif, TIFFTAG_TILELENGTH, 16);
    c.set_field_u32(tif, TIFFTAG_BITSPERSAMPLE, 8);
    c.set_field_u32(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
    c.set_field_u32(tif, TIFFTAG_COMPRESSION, u32::from(compression::LZW));
    c.set_field_u32(tif, TIFFTAG_PHOTOMETRIC, 2);
    c.set_field_u32(tif, TIFFTAG_PLANARCONFIG, 1);
    c.write_raw_tile(tif, 0, &r_tile_comp);
    c.tiff_close(tif);

    let rtif = c.tiff_open(&path, "r");
    let mut c_tile_out = vec![0u8; tile_raw.len()];
    assert_eq!(
        c.read_encoded_tile(rtif, 0, &mut c_tile_out),
        tile_raw.len() as isize
    );
    c.tiff_close(rtif);
    assert_eq!(c_tile_out, tile_raw);

    // Also C encode tile -> Rust decode tile
    let path2 = temp_tiff_path("lzw_tile_c2r");
    let _guard2 = TempFileGuard(path2.clone());
    let tif2 = c.tiff_open(&path2, "w");
    c.set_field_u32(tif2, TIFFTAG_IMAGEWIDTH, 16);
    c.set_field_u32(tif2, TIFFTAG_IMAGELENGTH, 16);
    c.set_field_u32(tif2, TIFFTAG_TILEWIDTH, 16);
    c.set_field_u32(tif2, TIFFTAG_TILELENGTH, 16);
    c.set_field_u32(tif2, TIFFTAG_BITSPERSAMPLE, 8);
    c.set_field_u32(tif2, TIFFTAG_SAMPLESPERPIXEL, 3);
    c.set_field_u32(tif2, TIFFTAG_COMPRESSION, u32::from(compression::LZW));
    c.set_field_u32(tif2, TIFFTAG_PHOTOMETRIC, 2);
    c.set_field_u32(tif2, TIFFTAG_PLANARCONFIG, 1);
    c.write_encoded_tile(tif2, 0, &tile_raw);
    c.tiff_close(tif2);

    let rtif2 = c.tiff_open(&path2, "r");
    let tcounts = c.get_tile_bytecounts(rtif2);
    let mut c_tile_raw = vec![0u8; tcounts[0] as usize];
    assert_eq!(
        c.read_raw_tile(rtif2, 0, &mut c_tile_raw),
        c_tile_raw.len() as isize
    );
    c.tiff_close(rtif2);
    let r_tile_dec = rust_decode(&mut codec, &tile_params, &c_tile_raw, tile_raw.len());
    assert_eq!(r_tile_dec, tile_raw);

    // Ensure TIFFTAG_PREDICTOR constant isn't flagged dead
    assert_eq!(TIFFTAG_PREDICTOR, 317);
}

fn encode_lzw_variant(data: &[u8], lsb: bool, early_change: bool) -> Vec<u8> {
    use std::collections::HashMap;
    let mut out = Vec::new();
    let mut bit_buf: u32 = 0;
    let mut bits: u8 = 0;
    let mut write_code = |code: u16, nbits: u8| {
        if lsb {
            bit_buf |= u32::from(code) << bits;
            bits += nbits;
            while bits >= 8 {
                out.push((bit_buf & 0xff) as u8);
                bit_buf >>= 8;
                bits -= 8;
            }
        } else {
            bit_buf = (bit_buf << nbits) | u32::from(code);
            bits += nbits;
            while bits >= 8 {
                bits -= 8;
                out.push(((bit_buf >> bits) & 0xff) as u8);
                bit_buf &= (1u32 << bits) - 1;
            }
        }
    };
    let mut table: HashMap<(u16, u8), u16> = HashMap::new();
    let mut nbits = 9u8;
    let mut maxcode = (1u16 << nbits) - 1;
    let mut free_ent = 258u16;
    write_code(256, nbits);
    let mut ent = u16::from(data[0]);
    for &b in &data[1..] {
        if let Some(&c) = table.get(&(ent, b)) {
            ent = c;
        } else {
            write_code(ent, nbits);
            if free_ent < 4095 {
                table.insert((ent, b), free_ent);
                free_ent += 1;
                let thresh = if early_change { maxcode } else { maxcode + 1 };
                if free_ent > thresh && nbits < 12 {
                    nbits += 1;
                    maxcode = (1u16 << nbits) - 1;
                }
            } else {
                write_code(256, nbits);
                table.clear();
                nbits = 9;
                maxcode = 511;
                free_ent = 258;
            }
            ent = u16::from(b);
        }
    }
    write_code(ent, nbits);
    write_code(257, nbits);
    if bits > 0 {
        if lsb {
            out.push((bit_buf & 0xff) as u8);
        } else {
            out.push(((bit_buf << (8 - bits)) & 0xff) as u8);
        }
    }
    out
}

#[test]
fn diff_lzw_legacy_quirks_and_corrupt_streams_against_libtiff() {
    let c = CLibTiff::open();

    // Verify all 21 configured codecs in C match our BUILTIN_SCHEMES
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        let f: unsafe extern "C" fn() -> *const CTiffCodec =
            *c.lib.symbol("TIFFGetConfiguredCODECs").unwrap();
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        let free_fn: unsafe extern "C" fn(*mut c_void) = *c.lib.symbol("_TIFFfree").unwrap();
        let base = f();
        let mut p = base;
        let mut count = 0usize;
        while !p.is_null() && !(*p).name.is_null() {
            let c_name = CStr::from_ptr((*p).name).to_string_lossy().into_owned();
            let scheme = (*p).scheme;
            assert!(
                BUILTIN_SCHEMES
                    .iter()
                    .any(|&(s, n)| s == scheme && n == c_name),
                "unexpected configured codec ({scheme}, {c_name})"
            );
            count += 1;
            p = p.add(1);
        }
        assert_eq!(count, 21);
        free_fn(base.cast_mut().cast());
    }

    // Generate 8 KiB mixed raster crossing 511/1023/2047/4095 boundaries and CLEAR resets
    let raw = prng_bytes(0xFEED_FACE, 8192);
    let p = CodecParams::for_strip(compression::LZW, 256, 32, 8, 1).unwrap();

    // 1. Standard MSB-first early-change: both C and Rust accept and match byte-for-byte
    let std_stream = encode_lzw_variant(&raw, false, true);
    let c_std = c_decode_raw_strip(&c, &p, &std_stream, raw.len()).unwrap();
    let mut codec = LzwCodec::new();
    let r_std = rust_decode(&mut codec, &p, &std_stream, raw.len());
    assert_eq!(r_std, c_std);
    assert_eq!(r_std, raw);

    // 2. Legacy LSB-first no-early-change (LZWDecodeCompat): both C and Rust accept!
    let lsb_compat = encode_lzw_variant(&raw, true, false);
    assert_eq!(lsb_compat[0], 0x00);
    assert_ne!(lsb_compat[1] & 0x01, 0);
    let c_lsb = c_decode_raw_strip(&c, &p, &lsb_compat, raw.len()).unwrap();
    let r_lsb = rust_decode(&mut codec, &p, &lsb_compat, raw.len());
    assert_eq!(r_lsb, c_lsb);
    assert_eq!(r_lsb, raw);

    // 3. Legacy MSB-first no-early-change: Auto rejects (like C), LegacyMsbNoEarlyChange accepts.
    let msb_no_ec = encode_lzw_variant(&raw, false, false);
    assert!(c_decode_raw_strip(&c, &p, &msb_no_ec, raw.len()).is_err());
    let mut msb_auto_err = [0u8; 8192];
    codec.setup_decode(&p).unwrap();
    assert!(
        codec
            .decode_strip_or_tile(&p, &msb_no_ec, &mut msb_auto_err)
            .is_err()
    );
    let mut legacy_msb_codec =
        LzwCodec::with_decode_mode(libtiff_core::codecs::LzwDecodeMode::LegacyMsbNoEarlyChange);
    let r_msb_no_ec = rust_decode(&mut legacy_msb_codec, &p, &msb_no_ec, raw.len());
    assert_eq!(r_msb_no_ec, raw);

    // 4. Corrupt streams rejected by BOTH C and Rust:
    // - LZW truncated stream, premature EOI, out-of-range code
    let p_small = CodecParams::for_strip(compression::LZW, 8, 1, 8, 1).unwrap();
    codec.setup_decode(&p_small).unwrap();
    for bad in [
        &[0x80u8, 0x00][..],
        &[0x80, 0x20, 0x80, 0x40],
        &[0x80, 0x20, 0x96, 0x00],
    ] {
        assert!(c_decode_raw_strip(&c, &p_small, bad, 8).is_err());
        assert!(
            codec
                .decode_strip_or_tile(&p_small, bad, &mut [0u8; 8])
                .is_err()
        );
    }

    // - PackBits truncated streams rejected by both C and Rust
    let pb_p = CodecParams::for_strip(compression::PACKBITS, 8, 1, 8, 1).unwrap();
    let mut pb = PackBitsCodec::new();
    pb.setup_decode(&pb_p).unwrap();
    for bad_pb in [&[0x05u8, 1, 2][..], &[0xFE]] {
        assert!(c_decode_raw_strip(&c, &pb_p, bad_pb, 8).is_err());
        assert!(
            pb.decode_strip_or_tile(&pb_p, bad_pb, &mut [0u8; 8])
                .is_err()
        );
    }

    // - ThunderScan overflow rejected by both C and Rust
    let ts_p = CodecParams::for_strip(compression::THUNDERSCAN, 8, 1, 4, 1).unwrap();
    let mut ts = ThunderScanCodec::new();
    ts.setup_decode(&ts_p).unwrap();
    assert!(c_decode_raw_strip(&c, &ts_p, &[0xC5, 0x0F], 4).is_err());
    assert!(
        ts.decode_strip_or_tile(&ts_p, &[0xC5, 0x0F], &mut [0u8; 4])
            .is_err()
    );

    // - NeXT truncated stream rejected by both C and Rust
    let nx_p = CodecParams::for_strip(compression::NEXT, 8, 1, 2, 1).unwrap();
    let mut nx = NextCodec::new();
    nx.setup_decode(&nx_p).unwrap();
    assert!(c_decode_raw_strip(&c, &nx_p, &[0x82, 0x00], 2).is_err());
    assert!(
        nx.decode_strip_or_tile(&nx_p, &[0x82, 0x00], &mut [0u8; 2])
            .is_err()
    );
}

#[test]
fn diff_next_and_thunderscan_against_libtiff() {
    let c = CLibTiff::open();

    // NeXT: 8x3 2-bit image (row_bytes = 2)
    // Row 0: LITERALROW (0x00, 0x1B, 0xE4)
    // Row 1: LITERALSPAN (0x40, off=0x0001, len=0x0001, 0xAF) -> [0x00, 0xAF]
    // Row 2: RLE: grey=2 run=3 (0x83), grey=3 run=5 (0xC5) -> pixels [2,2,2,3, 3,3,3,3] -> [0xAB, 0xFF]
    let next_stream = [
        0x00, 0x1B, 0xE4, // row 0
        0x40, 0x00, 0x01, 0x00, 0x01, 0xAF, // row 1
        0x83, 0xC5, // row 2
    ];
    let next_params = CodecParams::for_strip(compression::NEXT, 8, 3, 2, 1).unwrap();
    let c_next =
        c_decode_raw_strip(&c, &next_params, &next_stream, 6).expect("C NeXT decode failed");
    let mut next_codec = NextCodec::new();
    let r_next = rust_decode(&mut next_codec, &next_params, &next_stream, 6);
    assert_eq!(r_next, c_next);

    // Also test NeXT odd pixel width (5 pixels => 2 bytes/row) + zero-tail / RLE
    let next_odd = [0x82, 0xC3]; // 2 of grey=2, 3 of grey=3 -> 5 pixels
    let next_odd_params = CodecParams::for_strip(compression::NEXT, 5, 1, 2, 1).unwrap();
    let c_next_odd =
        c_decode_raw_strip(&c, &next_odd_params, &next_odd, 2).expect("C NeXT odd decode failed");
    let r_next_odd = rust_decode(&mut next_codec, &next_odd_params, &next_odd, 2);
    assert_eq!(r_next_odd, c_next_odd);

    // ThunderScan: 8x2 4-bit image (row_bytes = 4)
    // Row 0: RAW(5), RUN(2), 2BITDELTAS(+1, -1, +1), 3BITDELTAS(+3, -2) -> 1+2+3+2 = 8 pixels
    // Row 1: RAW(9), 2BITDELTAS(SKIP, +1, -1), RUN(6) -> check how C handles DELTA_SKIP!
    let thunder_stream = [
        0xC5,
        0x02,
        0x40 | (1 << 4) | (3 << 2) | 1,
        0x80 | (3 << 3) | 6,
        0xC9,
        0x40 | (2 << 4) | (1 << 2) | 3,
        0x05,
    ];
    let t_params = CodecParams::for_strip(compression::THUNDERSCAN, 8, 2, 4, 1).unwrap();
    let c_thunder =
        c_decode_raw_strip(&c, &t_params, &thunder_stream, 8).expect("C ThunderScan decode failed");
    let mut t_codec = ThunderScanCodec::new();
    let r_thunder = rust_decode(&mut t_codec, &t_params, &thunder_stream, 8);
    assert_eq!(r_thunder, c_thunder);
}

#[test]
fn diff_wave_r1_s15_s16_byte_exact_against_libtiff() {
    let c = CLibTiff::open();

    // PackBits exact byte-for-byte parity with libtiff PackBitsEncode.
    for raw in [
        b"AABAA".to_vec(),
        vec![1, 2, 3, 3, 3, 4, 4, 5],
        vec![7u8; 300],
    ] {
        let p = CodecParams::for_strip(
            compression::PACKBITS,
            u32::try_from(raw.len()).unwrap(),
            1,
            8,
            1,
        )
        .unwrap();
        let c_enc = c_encode_strip(&c, &p, &raw);
        let mut pb = PackBitsCodec::new();
        let r_enc = rust_encode(&mut pb, &p, &raw);
        assert_eq!(r_enc, c_enc, "PackBits encode mismatch vs C");
    }

    // ThunderScan width=5 bps=4 extra deltas parity against libtiff.
    let ts_p = CodecParams::for_strip(compression::THUNDERSCAN, 5, 1, 4, 1).unwrap();
    let ts_raw = [0xC1u8, 0x55, 0x55];
    let c_ts = c_decode_raw_strip(&c, &ts_p, &ts_raw, 3).expect("C ThunderScan w=5 decode failed");
    let mut ts_codec = ThunderScanCodec::new();
    let r_ts = rust_decode(&mut ts_codec, &ts_p, &ts_raw, 3);
    assert_eq!(r_ts, c_ts);

    // LZW byte-for-byte parity across 5000 & 12000 pseudo-random bytes (exercises 4094 CLEAR & EOI bump).
    for (seed, len) in [(0xFEED_1234u64, 5000usize), (0xCAFE_BEEFu64, 12_000usize)] {
        let raw = prng_bytes(seed, len);
        let p = CodecParams::for_strip(compression::LZW, 100, (len / 100) as u32, 8, 1).unwrap();
        let c_enc = c_encode_strip(&c, &p, &raw);
        let mut lzw = LzwCodec::new();
        let r_enc = rust_encode(&mut lzw, &p, &raw);
        assert_eq!(r_enc, c_enc, "LZW byte-exact encode mismatch for len={len}");
        let c_dec = c_decode_raw_strip(&c, &p, &r_enc, raw.len()).unwrap();
        assert_eq!(c_dec, raw);
    }
}
