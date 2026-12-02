// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential verification against Debian system `libjpeg.so.62` (libjpeg-turbo 3.x with
//! 8-bit, 12-bit, Progressive, Lossless, raw YCbCr, and `jpeg_write_tables`) AND system
//! `libtiff.so.6` (`COMPRESSION_JPEG = 7`, strips/tiles, `JPEGTABLESMODE`, 8-bit & 12-bit),
//! plus a throughput benchmark comparison.

#![allow(
    unsafe_code,
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::items_after_statements,
    clippy::too_many_arguments
)]

use core::ffi::{CStr, c_char, c_int, c_uchar, c_uint, c_ulong, c_void};
use std::ffi::CString;
use std::time::Instant;

use diff_harness::{DynError, DynLibrary};
use jpeg_rs::{
    ColorSpace, DecodeOptions, EncodeConfig, EncodingMode, Subsampling, TablesMode, decode,
    decode_raw_mcu, decode_raw_planar, decode_with_tables, decode_with_tables_bytes,
    encode_raw_mcu_u8, encode_tables_only, encode_u8, encode_u16, encode_with_tables_u8,
    encode_with_tables_u16,
};

const JPEG_LIB_VERSION: c_int = 62;
const JCS_GRAYSCALE: c_int = 1;
const JCS_RGB: c_int = 2;
const JCS_YCBCR: c_int = 3;
const JCS_CMYK: c_int = 4;
const JCS_YCCK: c_int = 5;
const JPEG_HEADER_TABLES_ONLY: c_int = 2;

const SIZEOF_COMPRESS: usize = 520;
const SIZEOF_DECOMPRESS: usize = 632;
const SIZEOF_ERR_MGR: usize = 168;
const SIZEOF_COMP_INFO: usize = 96;

#[repr(C, align(8))]
struct CErrorMgr {
    bytes: [u8; SIZEOF_ERR_MGR],
}

#[repr(C, align(8))]
struct CCompress {
    bytes: [u8; SIZEOF_COMPRESS],
}

#[repr(C, align(8))]
struct CDecompress {
    bytes: [u8; SIZEOF_DECOMPRESS],
}

impl CCompress {
    fn new() -> Self {
        Self {
            bytes: [0u8; SIZEOF_COMPRESS],
        }
    }

    unsafe fn write_i32(&mut self, off: usize, val: i32) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(off)
                .cast::<i32>()
                .write_unaligned(val);
        }
    }

    unsafe fn write_u32(&mut self, off: usize, val: u32) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(off)
                .cast::<u32>()
                .write_unaligned(val);
        }
    }

    unsafe fn write_ptr<T>(&mut self, off: usize, val: *mut T) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(off)
                .cast::<*mut T>()
                .write_unaligned(val);
        }
    }

    unsafe fn read_ptr<T>(&self, off: usize) -> *mut T {
        unsafe {
            self.bytes
                .as_ptr()
                .add(off)
                .cast::<*mut T>()
                .read_unaligned()
        }
    }

    unsafe fn read_u32(&self, off: usize) -> u32 {
        unsafe { self.bytes.as_ptr().add(off).cast::<u32>().read_unaligned() }
    }
}

impl CDecompress {
    fn new() -> Self {
        Self {
            bytes: [0u8; SIZEOF_DECOMPRESS],
        }
    }

    unsafe fn write_i32(&mut self, off: usize, val: i32) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(off)
                .cast::<i32>()
                .write_unaligned(val);
        }
    }

    unsafe fn write_ptr<T>(&mut self, off: usize, val: *mut T) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(off)
                .cast::<*mut T>()
                .write_unaligned(val);
        }
    }

    unsafe fn read_i32(&self, off: usize) -> i32 {
        unsafe { self.bytes.as_ptr().add(off).cast::<i32>().read_unaligned() }
    }

    unsafe fn read_u32(&self, off: usize) -> u32 {
        unsafe { self.bytes.as_ptr().add(off).cast::<u32>().read_unaligned() }
    }

    unsafe fn read_ptr<T>(&self, off: usize) -> *mut T {
        unsafe {
            self.bytes
                .as_ptr()
                .add(off)
                .cast::<*mut T>()
                .read_unaligned()
        }
    }
}

fn open_optional<T>(res: Result<T, DynError>, name: &str) -> Option<T> {
    match res {
        Ok(v) => Some(v),
        Err(err)
            if std::env::var("LIBTIFF_ORACLE_OPTIONAL")
                .is_ok_and(|v| !v.is_empty() && v != "0") =>
        {
            eprintln!("Skipping optional system {name} oracle: {err}");
            None
        }
        Err(err) => {
            panic!("system {name} must be installed (or set LIBTIFF_ORACLE_OPTIONAL=1): {err}")
        }
    }
}

struct LibJpegOracle {
    lib: DynLibrary,
}

impl LibJpegOracle {
    fn open() -> Option<Self> {
        let lib = open_optional(
            DynLibrary::open_first(&[
                "/usr/lib/x86_64-linux-gnu/libjpeg.so.62",
                "/usr/lib/aarch64-linux-gnu/libjpeg.so.62",
                "libjpeg.so.62",
            ]),
            "libjpeg.so.62",
        )?;
        Some(Self { lib })
    }

    unsafe fn encode_8bit(
        &self,
        w: u32,
        h: u32,
        in_cs: c_int,
        jpeg_cs: Option<c_int>,
        in_comp: c_int,
        quality: c_int,
        progressive: bool,
        lossless_psv: Option<(c_int, c_int)>,
        subsampling: Option<(c_int, c_int)>,
        restart_interval: c_uint,
        pixels: &[u8],
    ) -> Vec<u8> {
        unsafe {
            let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
                *self.lib.symbol("jpeg_std_error").unwrap();
            let create_c: unsafe extern "C" fn(*mut CCompress, c_int, usize) =
                *self.lib.symbol("jpeg_CreateCompress").unwrap();
            let destroy_c: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_destroy_compress").unwrap();
            let mem_dest: unsafe extern "C" fn(*mut CCompress, *mut *mut c_uchar, *mut c_ulong) =
                *self.lib.symbol("jpeg_mem_dest").unwrap();
            let set_defaults: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_set_defaults").unwrap();
            let set_colorspace: unsafe extern "C" fn(*mut CCompress, c_int) =
                *self.lib.symbol("jpeg_set_colorspace").unwrap();
            let set_quality: unsafe extern "C" fn(*mut CCompress, c_int, c_int) =
                *self.lib.symbol("jpeg_set_quality").unwrap();
            let simple_prog: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_simple_progression").unwrap();
            let enable_lossless: unsafe extern "C" fn(*mut CCompress, c_int, c_int) =
                *self.lib.symbol("jpeg_enable_lossless").unwrap();
            let start_c: unsafe extern "C" fn(*mut CCompress, c_int) =
                *self.lib.symbol("jpeg_start_compress").unwrap();
            let write_scanlines: unsafe extern "C" fn(
                *mut CCompress,
                *mut *const u8,
                c_uint,
            ) -> c_uint = *self.lib.symbol("jpeg_write_scanlines").unwrap();
            let finish_c: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_finish_compress").unwrap();

            let mut jerr = CErrorMgr {
                bytes: [0u8; SIZEOF_ERR_MGR],
            };
            let mut cinfo = CCompress::new();
            cinfo.write_ptr(0, std_err(&raw mut jerr));
            create_c(&raw mut cinfo, JPEG_LIB_VERSION, SIZEOF_COMPRESS);

            let mut out_ptr: *mut c_uchar = core::ptr::null_mut();
            let mut out_size: c_ulong = 0;
            mem_dest(&raw mut cinfo, &raw mut out_ptr, &raw mut out_size);

            cinfo.write_u32(48, w);
            cinfo.write_u32(52, h);
            cinfo.write_i32(56, in_comp);
            cinfo.write_i32(60, in_cs);
            set_defaults(&raw mut cinfo);
            if let Some(jcs) = jpeg_cs {
                set_colorspace(&raw mut cinfo, jcs);
            }
            cinfo.write_u32(280, restart_interval);
            cinfo.write_i32(264, 1); // optimize_coding = TRUE

            if let Some((psv, pt)) = lossless_psv {
                enable_lossless(&raw mut cinfo, psv, pt);
            } else {
                set_quality(&raw mut cinfo, quality, 1);
                if progressive {
                    simple_prog(&raw mut cinfo);
                }
                if let Some((hs, vs)) = subsampling {
                    let comp_info: *mut u8 = cinfo.read_ptr(88);
                    comp_info.add(8).cast::<i32>().write_unaligned(hs);
                    comp_info.add(12).cast::<i32>().write_unaligned(vs);
                    for idx in 1..in_comp as usize {
                        let c = comp_info.add(idx * SIZEOF_COMP_INFO);
                        c.add(8).cast::<i32>().write_unaligned(1);
                        c.add(12).cast::<i32>().write_unaligned(1);
                    }
                }
            }

            start_c(&raw mut cinfo, 1);
            let stride = (w as usize) * (in_comp as usize);
            while cinfo.read_u32(304) < h {
                let row_idx = cinfo.read_u32(304) as usize;
                let row_ptr = pixels.as_ptr().add(row_idx * stride);
                let mut rows = [row_ptr];
                write_scanlines(&raw mut cinfo, rows.as_mut_ptr(), 1);
            }
            finish_c(&raw mut cinfo);
            let out = core::slice::from_raw_parts(out_ptr, out_size as usize).to_vec();
            destroy_c(&raw mut cinfo);
            out
        }
    }

    unsafe fn encode_12bit(
        &self,
        w: u32,
        h: u32,
        in_cs: c_int,
        in_comp: c_int,
        quality: c_int,
        progressive: bool,
        lossless_psv: Option<(c_int, c_int)>,
        pixels: &[u16],
    ) -> Vec<u8> {
        unsafe {
            self.encode_12bit_subsampled(
                w,
                h,
                in_cs,
                in_comp,
                quality,
                progressive,
                lossless_psv,
                None,
                pixels,
            )
        }
    }

    unsafe fn encode_12bit_subsampled(
        &self,
        w: u32,
        h: u32,
        in_cs: c_int,
        in_comp: c_int,
        quality: c_int,
        progressive: bool,
        lossless_psv: Option<(c_int, c_int)>,
        subsampling: Option<(c_int, c_int)>,
        pixels: &[u16],
    ) -> Vec<u8> {
        unsafe {
            let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
                *self.lib.symbol("jpeg_std_error").unwrap();
            let create_c: unsafe extern "C" fn(*mut CCompress, c_int, usize) =
                *self.lib.symbol("jpeg_CreateCompress").unwrap();
            let destroy_c: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_destroy_compress").unwrap();
            let mem_dest: unsafe extern "C" fn(*mut CCompress, *mut *mut c_uchar, *mut c_ulong) =
                *self.lib.symbol("jpeg_mem_dest").unwrap();
            let set_defaults: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_set_defaults").unwrap();
            let set_quality: unsafe extern "C" fn(*mut CCompress, c_int, c_int) =
                *self.lib.symbol("jpeg_set_quality").unwrap();
            let simple_prog: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_simple_progression").unwrap();
            let enable_lossless: unsafe extern "C" fn(*mut CCompress, c_int, c_int) =
                *self.lib.symbol("jpeg_enable_lossless").unwrap();
            let start_c: unsafe extern "C" fn(*mut CCompress, c_int) =
                *self.lib.symbol("jpeg_start_compress").unwrap();
            let write12: unsafe extern "C" fn(*mut CCompress, *mut *const i16, c_uint) -> c_uint =
                *self.lib.symbol("jpeg12_write_scanlines").unwrap();
            let finish_c: unsafe extern "C" fn(*mut CCompress) =
                *self.lib.symbol("jpeg_finish_compress").unwrap();

            let mut jerr = CErrorMgr {
                bytes: [0u8; SIZEOF_ERR_MGR],
            };
            let mut cinfo = CCompress::new();
            cinfo.write_ptr(0, std_err(&raw mut jerr));
            create_c(&raw mut cinfo, JPEG_LIB_VERSION, SIZEOF_COMPRESS);

            let mut out_ptr: *mut c_uchar = core::ptr::null_mut();
            let mut out_size: c_ulong = 0;
            mem_dest(&raw mut cinfo, &raw mut out_ptr, &raw mut out_size);

            cinfo.write_u32(48, w);
            cinfo.write_u32(52, h);
            cinfo.write_i32(56, in_comp);
            cinfo.write_i32(60, in_cs);
            set_defaults(&raw mut cinfo);
            cinfo.write_i32(72, 12); // data_precision = 12
            cinfo.write_i32(264, 1);

            if let Some((psv, pt)) = lossless_psv {
                enable_lossless(&raw mut cinfo, psv, pt);
            } else {
                set_quality(&raw mut cinfo, quality, 0);
                if progressive {
                    simple_prog(&raw mut cinfo);
                }
                if let Some((hs, vs)) = subsampling {
                    let comp_info: *mut u8 = cinfo.read_ptr(88);
                    comp_info.add(8).cast::<i32>().write_unaligned(hs);
                    comp_info.add(12).cast::<i32>().write_unaligned(vs);
                    for idx in 1..in_comp as usize {
                        let c = comp_info.add(idx * SIZEOF_COMP_INFO);
                        c.add(8).cast::<i32>().write_unaligned(1);
                        c.add(12).cast::<i32>().write_unaligned(1);
                    }
                }
            }

            start_c(&raw mut cinfo, 1);
            let stride = (w as usize) * (in_comp as usize);
            while cinfo.read_u32(304) < h {
                let row_idx = cinfo.read_u32(304) as usize;
                let row_ptr = pixels.as_ptr().add(row_idx * stride).cast::<i16>();
                let mut rows = [row_ptr];
                write12(&raw mut cinfo, rows.as_mut_ptr(), 1);
            }
            finish_c(&raw mut cinfo);
            let out = core::slice::from_raw_parts(out_ptr, out_size as usize).to_vec();
            destroy_c(&raw mut cinfo);
            out
        }
    }

    unsafe fn decode_8bit(&self, jpg: &[u8]) -> (u32, u32, c_int, Vec<u8>) {
        unsafe {
            let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
                *self.lib.symbol("jpeg_std_error").unwrap();
            let create_d: unsafe extern "C" fn(*mut CDecompress, c_int, usize) =
                *self.lib.symbol("jpeg_CreateDecompress").unwrap();
            let destroy_d: unsafe extern "C" fn(*mut CDecompress) =
                *self.lib.symbol("jpeg_destroy_decompress").unwrap();
            let mem_src: unsafe extern "C" fn(*mut CDecompress, *const c_uchar, c_ulong) =
                *self.lib.symbol("jpeg_mem_src").unwrap();
            let read_hdr: unsafe extern "C" fn(*mut CDecompress, c_int) -> c_int =
                *self.lib.symbol("jpeg_read_header").unwrap();
            let start_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *self.lib.symbol("jpeg_start_decompress").unwrap();
            let read_scanlines: unsafe extern "C" fn(
                *mut CDecompress,
                *mut *mut u8,
                c_uint,
            ) -> c_uint = *self.lib.symbol("jpeg_read_scanlines").unwrap();
            let finish_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *self.lib.symbol("jpeg_finish_decompress").unwrap();

            let mut jerr = CErrorMgr {
                bytes: [0u8; SIZEOF_ERR_MGR],
            };
            let mut dinfo = CDecompress::new();
            dinfo.write_ptr(0, std_err(&raw mut jerr));
            create_d(&raw mut dinfo, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
            mem_src(&raw mut dinfo, jpg.as_ptr(), jpg.len() as c_ulong);
            assert_eq!(read_hdr(&raw mut dinfo, 1), 1);
            assert_ne!(start_d(&raw mut dinfo), 0);

            let w = dinfo.read_u32(136);
            let h = dinfo.read_u32(140);
            let c = dinfo.read_i32(148);
            let stride = (w as usize) * (c as usize);
            let mut out = vec![0u8; stride * (h as usize)];
            while dinfo.read_u32(168) < h {
                let row_idx = dinfo.read_u32(168) as usize;
                let row_ptr = out.as_mut_ptr().add(row_idx * stride);
                let mut rows = [row_ptr];
                read_scanlines(&raw mut dinfo, rows.as_mut_ptr(), 1);
            }
            finish_d(&raw mut dinfo);
            destroy_d(&raw mut dinfo);
            (w, h, c, out)
        }
    }

    unsafe fn decode_12bit(&self, jpg: &[u8]) -> (u32, u32, c_int, Vec<u16>) {
        unsafe {
            let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
                *self.lib.symbol("jpeg_std_error").unwrap();
            let create_d: unsafe extern "C" fn(*mut CDecompress, c_int, usize) =
                *self.lib.symbol("jpeg_CreateDecompress").unwrap();
            let destroy_d: unsafe extern "C" fn(*mut CDecompress) =
                *self.lib.symbol("jpeg_destroy_decompress").unwrap();
            let mem_src: unsafe extern "C" fn(*mut CDecompress, *const c_uchar, c_ulong) =
                *self.lib.symbol("jpeg_mem_src").unwrap();
            let read_hdr: unsafe extern "C" fn(*mut CDecompress, c_int) -> c_int =
                *self.lib.symbol("jpeg_read_header").unwrap();
            let start_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *self.lib.symbol("jpeg_start_decompress").unwrap();
            let read12: unsafe extern "C" fn(*mut CDecompress, *mut *mut i16, c_uint) -> c_uint =
                *self.lib.symbol("jpeg12_read_scanlines").unwrap();
            let finish_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *self.lib.symbol("jpeg_finish_decompress").unwrap();

            let mut jerr = CErrorMgr {
                bytes: [0u8; SIZEOF_ERR_MGR],
            };
            let mut dinfo = CDecompress::new();
            dinfo.write_ptr(0, std_err(&raw mut jerr));
            create_d(&raw mut dinfo, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
            mem_src(&raw mut dinfo, jpg.as_ptr(), jpg.len() as c_ulong);
            assert_eq!(read_hdr(&raw mut dinfo, 1), 1);
            assert_eq!(dinfo.read_i32(296), 12);
            assert_ne!(start_d(&raw mut dinfo), 0);

            let w = dinfo.read_u32(136);
            let h = dinfo.read_u32(140);
            let c = dinfo.read_i32(148);
            let stride = (w as usize) * (c as usize);
            let mut out = vec![0u16; stride * (h as usize)];
            while dinfo.read_u32(168) < h {
                let row_idx = dinfo.read_u32(168) as usize;
                let row_ptr = out.as_mut_ptr().add(row_idx * stride).cast::<i16>();
                let mut rows = [row_ptr];
                read12(&raw mut dinfo, rows.as_mut_ptr(), 1);
            }
            finish_d(&raw mut dinfo);
            destroy_d(&raw mut dinfo);
            (w, h, c, out)
        }
    }

    unsafe fn decode_16bit(&self, jpg: &[u8]) -> (u32, u32, c_int, Vec<u16>) {
        unsafe {
            let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
                *self.lib.symbol("jpeg_std_error").unwrap();
            let create_d: unsafe extern "C" fn(*mut CDecompress, c_int, usize) =
                *self.lib.symbol("jpeg_CreateDecompress").unwrap();
            let destroy_d: unsafe extern "C" fn(*mut CDecompress) =
                *self.lib.symbol("jpeg_destroy_decompress").unwrap();
            let mem_src: unsafe extern "C" fn(*mut CDecompress, *const c_uchar, c_ulong) =
                *self.lib.symbol("jpeg_mem_src").unwrap();
            let read_hdr: unsafe extern "C" fn(*mut CDecompress, c_int) -> c_int =
                *self.lib.symbol("jpeg_read_header").unwrap();
            let start_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *self.lib.symbol("jpeg_start_decompress").unwrap();
            let read16: unsafe extern "C" fn(*mut CDecompress, *mut *mut u16, c_uint) -> c_uint =
                *self.lib.symbol("jpeg16_read_scanlines").unwrap();
            let finish_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *self.lib.symbol("jpeg_finish_decompress").unwrap();

            let mut jerr = CErrorMgr {
                bytes: [0u8; SIZEOF_ERR_MGR],
            };
            let mut dinfo = CDecompress::new();
            dinfo.write_ptr(0, std_err(&raw mut jerr));
            create_d(&raw mut dinfo, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
            mem_src(&raw mut dinfo, jpg.as_ptr(), jpg.len() as c_ulong);
            assert_eq!(read_hdr(&raw mut dinfo, 1), 1);
            assert_eq!(dinfo.read_i32(296), 16);
            assert_ne!(start_d(&raw mut dinfo), 0);

            let w = dinfo.read_u32(136);
            let h = dinfo.read_u32(140);
            let c = dinfo.read_i32(148);
            let stride = (w as usize) * (c as usize);
            let mut out = vec![0u16; stride * (h as usize)];
            while dinfo.read_u32(168) < h {
                let row_idx = dinfo.read_u32(168) as usize;
                let row_ptr = out.as_mut_ptr().add(row_idx * stride);
                let mut rows = [row_ptr];
                read16(&raw mut dinfo, rows.as_mut_ptr(), 1);
            }
            finish_d(&raw mut dinfo);
            destroy_d(&raw mut dinfo);
            (w, h, c, out)
        }
    }
}

fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / (a.len() as f64);
    if mse == 0.0 {
        99.0
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    }
}

fn max_abs_diff_u8(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn fold_u8(v: usize) -> u8 {
    let m = v % 510;
    if m <= 255 { m as u8 } else { (510 - m) as u8 }
}

fn fold_12(v: usize) -> u16 {
    let m = v % 8190;
    if m <= 4095 {
        m as u16
    } else {
        (8190 - m) as u16
    }
}

#[test]
fn differential_vs_libjpeg_8bit_12bit_progressive_lossless_and_raw() {
    let Some(oracle) = LibJpegOracle::open() else {
        return;
    };

    let w = 47usize;
    let h = 35usize;
    let mut rgb8 = Vec::with_capacity(w * h * 3);
    let mut gray8 = Vec::with_capacity(w * h);
    let mut cmyk8 = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let r = fold_u8(x * 7 + y * 3);
            let g = fold_u8(x * 5 + y * 11 + 40);
            let b = fold_u8(x * 13 + y * 2 + 100);
            rgb8.extend_from_slice(&[r, g, b]);
            gray8.push(g);
            cmyk8.extend_from_slice(&[r, g, b, fold_u8(x + y) / 2]);
        }
    }

    unsafe {
        // 1. Baseline 8-bit: Gray, RGB->YCbCr (4:4:4, 4:2:2, 4:2:0), RGB direct, CMYK, YCCK
        for &(sub_opt, sub_rs) in &[
            (Some((1, 1)), Subsampling::S444),
            (Some((2, 1)), Subsampling::S422),
            (Some((2, 2)), Subsampling::S420),
        ] {
            let c_jpg = oracle.encode_8bit(
                w as u32, h as u32, JCS_RGB, None, 3, 92, false, None, sub_opt, 4, &rgb8,
            );
            let rs_dec = decode(&c_jpg).unwrap();
            let (_, _, _, c_dec) = oracle.decode_8bit(&c_jpg);
            // Bit-exact parity with libjpeg-turbo across all subsamplings!
            assert_eq!(rs_dec.samples.as_u8().unwrap(), c_dec.as_slice());

            let rs_jpg = encode_u8(
                &rgb8,
                &EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr)
                    .with_subsampling(sub_rs)
                    .with_quality(92)
                    .with_restart_interval(4),
            )
            .unwrap();
            let (cw, ch, cc, c_dec2) = oracle.decode_8bit(&rs_jpg);
            assert_eq!((cw as usize, ch as usize, cc), (w, h, 3));
            let p = psnr_u8(&rgb8, &c_dec2);
            assert!(
                p > 27.0,
                "libjpeg decode of jpeg-rs {sub_rs:?} PSNR={p:.2}, in={:?}, out={:?}",
                &rgb8[..12],
                &c_dec2[..12]
            );
        }

        // Grayscale & CMYK & YCCK
        let c_gray = oracle.encode_8bit(
            w as u32,
            h as u32,
            JCS_GRAYSCALE,
            None,
            1,
            90,
            false,
            None,
            None,
            0,
            &gray8,
        );
        let rs_gray = decode(&c_gray).unwrap();
        let (_, _, _, c_gray_dec) = oracle.decode_8bit(&c_gray);
        assert_eq!(rs_gray.samples.as_u8().unwrap(), c_gray_dec.as_slice());

        for &(jcs, cs_rs) in &[(JCS_CMYK, ColorSpace::Cmyk), (JCS_YCCK, ColorSpace::Ycck)] {
            let c_cmyk = oracle.encode_8bit(
                w as u32,
                h as u32,
                JCS_CMYK,
                Some(jcs),
                4,
                92,
                false,
                None,
                None,
                0,
                &cmyk8,
            );
            let rs_cmyk = decode(&c_cmyk).unwrap();
            assert_eq!(rs_cmyk.color_space, ColorSpace::Cmyk);
            assert!(psnr_u8(&cmyk8, rs_cmyk.samples.as_u8().unwrap()) > 27.0);

            let rs_enc = encode_u8(
                &cmyk8,
                &EncodeConfig::new(w as u32, h as u32, cs_rs).with_quality(92),
            )
            .unwrap();
            let (_, _, _, c_dec_cmyk) = oracle.decode_8bit(&rs_enc);
            assert!(psnr_u8(&cmyk8, &c_dec_cmyk) > 27.0);
        }

        // 2. Progressive 8-bit both directions
        let c_prog = oracle.encode_8bit(
            w as u32,
            h as u32,
            JCS_RGB,
            None,
            3,
            90,
            true,
            None,
            Some((2, 2)),
            0,
            &rgb8,
        );
        let rs_prog = decode(&c_prog).unwrap();
        let (_, _, _, c_prog_dec) = oracle.decode_8bit(&c_prog);
        assert_eq!(rs_prog.samples.as_u8().unwrap(), c_prog_dec.as_slice());

        let rs_prog_enc = encode_u8(
            &rgb8,
            &EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr)
                .with_mode(EncodingMode::Progressive)
                .with_subsampling(Subsampling::S420)
                .with_quality(90),
        )
        .unwrap();
        let (_, _, _, c_from_rs_prog) = oracle.decode_8bit(&rs_prog_enc);
        assert!(psnr_u8(&rgb8, &c_from_rs_prog) > 28.0);

        // 3. Lossless SOF3 8-bit predictors 1..=7 bit-exact!
        for psv in 1..=7 {
            let c_ll = oracle.encode_8bit(
                w as u32,
                h as u32,
                JCS_RGB,
                None,
                3,
                0,
                false,
                Some((psv, 0)),
                None,
                0,
                &rgb8,
            );
            let rs_ll = decode(&c_ll).unwrap();
            assert_eq!(rs_ll.samples.as_u8().unwrap(), rgb8.as_slice());

            let rs_ll_enc = encode_u8(
                &rgb8,
                &EncodeConfig::new(w as u32, h as u32, ColorSpace::Rgb).with_mode(
                    EncodingMode::Lossless {
                        predictor: psv as u8,
                        point_transform: 0,
                    },
                ),
            )
            .unwrap();
            let (_, _, _, c_ll_dec) = oracle.decode_8bit(&rs_ll_enc);
            assert_eq!(c_ll_dec, rgb8);
        }

        // 4. 12-bit Extended Sequential + Progressive + Lossless SOF3 (both directions!)
        let mut rgb12 = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                rgb12.push(fold_12(x * 89 + y * 47));
                rgb12.push(fold_12(x * 37 + y * 101 + 400));
                rgb12.push(fold_12(x * 131 + y * 19 + 900));
            }
        }
        for &prog in &[false, true] {
            let c_12 = oracle.encode_12bit(w as u32, h as u32, JCS_RGB, 3, 95, prog, None, &rgb12);
            let rs_12 = decode(&c_12).unwrap();
            assert_eq!(rs_12.precision, 12);
            let (_, _, _, c_12_dec) = oracle.decode_12bit(&c_12);
            assert_eq!(rs_12.samples.as_u16().unwrap(), c_12_dec.as_slice());

            let mode = if prog {
                EncodingMode::Progressive
            } else {
                EncodingMode::ExtendedSequential
            };
            let rs_12_enc = encode_u16(
                &rgb12,
                &EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr)
                    .with_precision(12)
                    .with_mode(mode)
                    .with_quality(95),
            )
            .unwrap();
            let rs_12_self = decode(&rs_12_enc).unwrap();
            let (_, _, _, c_12_from_rs) = oracle.decode_12bit(&rs_12_enc);
            assert_eq!(
                rs_12_self.samples.as_u16().unwrap(),
                c_12_from_rs.as_slice()
            );

            // Also verify 12-bit S440 (1x2 vertical), S422 (2x1), S420 (2x2), and tiny comp_w<=2/comp_h<=2 fallback!
            for &(hs, vs) in &[(1, 2), (2, 1), (2, 2)] {
                for &(tw, th) in &[(w, h), (3, 8), (4, 3), (2, 5)] {
                    let mut p_rgb12 = Vec::with_capacity(tw * th * 3);
                    for yy in 0..th {
                        for xx in 0..tw {
                            p_rgb12.push(fold_12(xx * 97 + yy * 53));
                            p_rgb12.push(fold_12(xx * 41 + yy * 113 + 300));
                            p_rgb12.push(fold_12(xx * 139 + yy * 17 + 800));
                        }
                    }
                    let c_sub = oracle.encode_12bit_subsampled(
                        tw as u32,
                        th as u32,
                        JCS_RGB,
                        3,
                        90,
                        prog,
                        None,
                        Some((hs, vs)),
                        &p_rgb12,
                    );
                    let rs_sub = decode(&c_sub).unwrap();
                    let (_, _, _, c_sub_dec) = oracle.decode_12bit(&c_sub);
                    assert_eq!(
                        rs_sub.samples.as_u16().unwrap(),
                        c_sub_dec.as_slice(),
                        "12-bit bit-exact parity failed for {tw}x{th} {hs}x{vs} prog={prog}"
                    );
                }
            }
        }

        // 12-bit and 16-bit Lossless SOF3 cross-check
        let c_ll12 = oracle.encode_12bit(
            w as u32,
            h as u32,
            JCS_RGB,
            3,
            0,
            false,
            Some((4, 0)),
            &rgb12,
        );
        let rs_ll12 = decode(&c_ll12).unwrap();
        assert_eq!(rs_ll12.samples.as_u16().unwrap(), rgb12.as_slice());

        let rs_ll16_enc = encode_u16(
            &rgb12,
            &EncodeConfig::new(w as u32, h as u32, ColorSpace::Rgb)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: 5,
                    point_transform: 0,
                }),
        )
        .unwrap();
        let (_, _, _, c_16_dec) = oracle.decode_16bit(&rs_ll16_enc);
        assert_eq!(c_16_dec, rgb12);

        // 5. Abbreviated JPEGTables parity (jpeg_write_tables -> jpeg-rs, and jpeg-rs -> libjpeg)
        let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
            *oracle.lib.symbol("jpeg_std_error").unwrap();
        let create_c: unsafe extern "C" fn(*mut CCompress, c_int, usize) =
            *oracle.lib.symbol("jpeg_CreateCompress").unwrap();
        let destroy_c: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_destroy_compress").unwrap();
        let mem_dest: unsafe extern "C" fn(*mut CCompress, *mut *mut c_uchar, *mut c_ulong) =
            *oracle.lib.symbol("jpeg_mem_dest").unwrap();
        let set_defaults: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_set_defaults").unwrap();
        let write_tables: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_write_tables").unwrap();

        let mut jerr = CErrorMgr {
            bytes: [0u8; SIZEOF_ERR_MGR],
        };
        let mut cinfo = CCompress::new();
        cinfo.write_ptr(0, std_err(&raw mut jerr));
        create_c(&raw mut cinfo, JPEG_LIB_VERSION, SIZEOF_COMPRESS);
        let mut tbl_ptr: *mut c_uchar = core::ptr::null_mut();
        let mut tbl_len: c_ulong = 0;
        mem_dest(&raw mut cinfo, &raw mut tbl_ptr, &raw mut tbl_len);
        cinfo.write_i32(56, 3);
        cinfo.write_i32(60, JCS_RGB);
        set_defaults(&raw mut cinfo);
        write_tables(&raw mut cinfo);
        let c_jtables = core::slice::from_raw_parts(tbl_ptr, tbl_len as usize).to_vec();
        destroy_c(&raw mut cinfo);

        // Parse libjpeg's JPEGTables, encode an abbreviated strip with jpeg-rs, and decode back in libjpeg!
        let parsed_c_tbls = jpeg_rs::parse_tables_stream(&c_jtables).unwrap();
        let cfg_abbr = EncodeConfig::new(32, 32, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_optimize_huffman(false);
        let rgb32 = vec![140u8; 32 * 32 * 3];
        let strip_abbr =
            encode_with_tables_u8(&rgb32, &cfg_abbr, Some(&parsed_c_tbls), TablesMode::NONE)
                .unwrap();

        let create_d: unsafe extern "C" fn(*mut CDecompress, c_int, usize) =
            *oracle.lib.symbol("jpeg_CreateDecompress").unwrap();
        let destroy_d: unsafe extern "C" fn(*mut CDecompress) =
            *oracle.lib.symbol("jpeg_destroy_decompress").unwrap();
        let mem_src: unsafe extern "C" fn(*mut CDecompress, *const c_uchar, c_ulong) =
            *oracle.lib.symbol("jpeg_mem_src").unwrap();
        let read_hdr: unsafe extern "C" fn(*mut CDecompress, c_int) -> c_int =
            *oracle.lib.symbol("jpeg_read_header").unwrap();
        let start_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
            *oracle.lib.symbol("jpeg_start_decompress").unwrap();
        let read_scanlines: unsafe extern "C" fn(*mut CDecompress, *mut *mut u8, c_uint) -> c_uint =
            *oracle.lib.symbol("jpeg_read_scanlines").unwrap();
        let finish_d: unsafe extern "C" fn(*mut CDecompress) -> c_int =
            *oracle.lib.symbol("jpeg_finish_decompress").unwrap();

        let mut dinfo = CDecompress::new();
        dinfo.write_ptr(0, std_err(&raw mut jerr));
        create_d(&raw mut dinfo, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
        // Feed jpeg-rs's own encode_tables_only first, then abbreviated strip!
        let rs_jtables = encode_tables_only(&cfg_abbr, TablesMode::BOTH).unwrap();
        mem_src(
            &raw mut dinfo,
            rs_jtables.as_ptr(),
            rs_jtables.len() as c_ulong,
        );
        assert_eq!(read_hdr(&raw mut dinfo, 0), JPEG_HEADER_TABLES_ONLY);
        mem_src(
            &raw mut dinfo,
            strip_abbr.as_ptr(),
            strip_abbr.len() as c_ulong,
        );
        assert_eq!(read_hdr(&raw mut dinfo, 1), 1);
        assert_ne!(start_d(&raw mut dinfo), 0);
        let mut row = vec![0u8; 32 * 3];
        while dinfo.read_u32(168) < 32 {
            let mut ptr = row.as_mut_ptr();
            read_scanlines(&raw mut dinfo, &raw mut ptr, 1);
        }
        finish_d(&raw mut dinfo);
        destroy_d(&raw mut dinfo);
        assert!(psnr_u8(&rgb32[..96], &row) > 35.0);

        // 5c. 12-bit JPEGTables + abbreviated strip verification via libjpeg jpeg12_read_scanlines
        let read12_scan: unsafe extern "C" fn(*mut CDecompress, *mut *mut i16, c_uint) -> c_uint =
            *oracle.lib.symbol("jpeg12_read_scanlines").unwrap();
        for &(cs, sub) in &[
            (ColorSpace::Grayscale, Subsampling::S444),
            (ColorSpace::YCbCr, Subsampling::S420),
        ] {
            let cfg12 = EncodeConfig::new(17, 13, cs)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(sub)
                .with_optimize_huffman(false)
                .with_quality(85);
            let jt12 = encode_tables_only(&cfg12, TablesMode::BOTH).unwrap();
            let jt12_parsed = jpeg_rs::parse_tables_stream(&jt12).unwrap();
            let nc12 = cs.num_components();
            let pix12: Vec<u16> = (0..17 * 13 * nc12).map(|k| fold_12(k * 73 + 17)).collect();
            let strip12 =
                encode_with_tables_u16(&pix12, &cfg12, Some(&jt12_parsed), TablesMode::NONE)
                    .unwrap();
            assert!(
                !strip12
                    .windows(2)
                    .any(|w| w == [0xFF, 0xC4] || w == [0xFF, 0xDB])
            );
            let rs_dec12 =
                decode_with_tables(&strip12, &jt12_parsed, &DecodeOptions::default()).unwrap();

            let mut d12 = CDecompress::new();
            d12.write_ptr(0, std_err(&raw mut jerr));
            create_d(&raw mut d12, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
            mem_src(&raw mut d12, jt12.as_ptr(), jt12.len() as c_ulong);
            assert_eq!(read_hdr(&raw mut d12, 0), JPEG_HEADER_TABLES_ONLY);
            mem_src(&raw mut d12, strip12.as_ptr(), strip12.len() as c_ulong);
            assert_eq!(read_hdr(&raw mut d12, 1), 1);
            assert_eq!(d12.read_i32(296), 12);
            assert_ne!(start_d(&raw mut d12), 0);
            let mut c12_out = vec![0u16; 17 * 13 * nc12];
            while d12.read_u32(168) < 13 {
                let row_idx = d12.read_u32(168) as usize;
                let ptr = c12_out.as_mut_ptr().add(row_idx * 17 * nc12).cast::<i16>();
                let mut rows = [ptr];
                read12_scan(&raw mut d12, rows.as_mut_ptr(), 1);
            }
            finish_d(&raw mut d12);
            destroy_d(&raw mut d12);
            assert_eq!(rs_dec12.samples.as_u16().unwrap(), c12_out.as_slice());
        }

        // 5b. Raw downsampled YCbCr 4:2:0 planar differential check via jpeg_write_raw_data & jpeg_read_raw_data
        let write_raw_data: unsafe extern "C" fn(
            *mut CCompress,
            *mut *mut *mut u8,
            c_uint,
        ) -> c_uint = *oracle.lib.symbol("jpeg_write_raw_data").unwrap();
        let read_raw_data: unsafe extern "C" fn(
            *mut CDecompress,
            *mut *mut *mut u8,
            c_uint,
        ) -> c_uint = *oracle.lib.symbol("jpeg_read_raw_data").unwrap();
        let start_c: unsafe extern "C" fn(*mut CCompress, c_int) =
            *oracle.lib.symbol("jpeg_start_compress").unwrap();
        let finish_c: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_finish_compress").unwrap();
        let set_quality: unsafe extern "C" fn(*mut CCompress, c_int, c_int) =
            *oracle.lib.symbol("jpeg_set_quality").unwrap();

        let mut raw_c = CCompress::new();
        raw_c.write_ptr(0, std_err(&raw mut jerr));
        create_c(&raw mut raw_c, JPEG_LIB_VERSION, SIZEOF_COMPRESS);
        let mut raw_out_ptr: *mut c_uchar = core::ptr::null_mut();
        let mut raw_out_len: c_ulong = 0;
        mem_dest(&raw mut raw_c, &raw mut raw_out_ptr, &raw mut raw_out_len);
        raw_c.write_u32(48, 16);
        raw_c.write_u32(52, 16);
        raw_c.write_i32(56, 3);
        raw_c.write_i32(60, JCS_YCBCR);
        set_defaults(&raw mut raw_c);
        set_quality(&raw mut raw_c, 95, 1);
        raw_c.write_i32(256, 1); // raw_data_in = TRUE
        start_c(&raw mut raw_c, 1);

        let mut y_in = [0u8; 256];
        for (i, dst) in y_in.iter_mut().enumerate() {
            *dst = ((i * 3) % 256) as u8;
        }
        let cb_in = [110u8; 8 * 8];
        let cr_in = [145u8; 8 * 8];
        let mut y_ptrs: Vec<*mut u8> = (0..16).map(|r| y_in.as_mut_ptr().add(r * 16)).collect();
        let mut cb_ptrs: Vec<*mut u8> = (0..8)
            .map(|r| cb_in.as_ptr().add(r * 8).cast_mut())
            .collect();
        let mut cr_ptrs: Vec<*mut u8> = (0..8)
            .map(|r| cr_in.as_ptr().add(r * 8).cast_mut())
            .collect();
        let mut samp_img = [
            y_ptrs.as_mut_ptr(),
            cb_ptrs.as_mut_ptr(),
            cr_ptrs.as_mut_ptr(),
        ];
        assert_eq!(
            write_raw_data(&raw mut raw_c, samp_img.as_mut_ptr(), 16),
            16
        );
        finish_c(&raw mut raw_c);
        let c_raw_jpg = core::slice::from_raw_parts(raw_out_ptr, raw_out_len as usize).to_vec();
        destroy_c(&raw mut raw_c);

        // Decode with jpeg-rs decode_raw_planar and compare against jpeg_read_raw_data!
        let rs_raw_p = decode_raw_planar(&c_raw_jpg, None, &DecodeOptions::default()).unwrap();
        let mut raw_d = CDecompress::new();
        raw_d.write_ptr(0, std_err(&raw mut jerr));
        create_d(&raw mut raw_d, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
        mem_src(
            &raw mut raw_d,
            c_raw_jpg.as_ptr(),
            c_raw_jpg.len() as c_ulong,
        );
        assert_eq!(read_hdr(&raw mut raw_d, 1), 1);
        raw_d.write_i32(92, 1); // raw_data_out = TRUE
        assert_ne!(start_d(&raw mut raw_d), 0);
        let mut cy_out = vec![0u8; 16 * 16];
        let mut ccb_out = vec![0u8; 8 * 8];
        let mut ccr_out = vec![0u8; 8 * 8];
        let mut y_op: Vec<*mut u8> = (0..16).map(|r| cy_out.as_mut_ptr().add(r * 16)).collect();
        let mut cb_op: Vec<*mut u8> = (0..8).map(|r| ccb_out.as_mut_ptr().add(r * 8)).collect();
        let mut cr_op: Vec<*mut u8> = (0..8).map(|r| ccr_out.as_mut_ptr().add(r * 8)).collect();
        let mut out_img = [y_op.as_mut_ptr(), cb_op.as_mut_ptr(), cr_op.as_mut_ptr()];
        assert_eq!(read_raw_data(&raw mut raw_d, out_img.as_mut_ptr(), 16), 16);
        finish_d(&raw mut raw_d);
        destroy_d(&raw mut raw_d);
        assert_eq!(
            max_abs_diff_u8(rs_raw_p.planes[0].as_u8().unwrap(), &cy_out),
            0
        );
        assert_eq!(
            max_abs_diff_u8(rs_raw_p.planes[1].as_u8().unwrap(), &ccb_out),
            0
        );
        assert_eq!(
            max_abs_diff_u8(rs_raw_p.planes[2].as_u8().unwrap(), &ccr_out),
            0
        );

        // 5c. Mixed chroma sampling (S1-T05-CONF-R2-001) & lenient truncated SOF0 parity (S1-T05-CONF-R2-003)
        let mixed_cases = [
            ([(2, 2), (1, 2), (1, 1)], 31usize, 19usize),
            ([(2, 2), (2, 1), (1, 1)], 33usize, 21usize),
            ([(2, 2), (1, 1), (1, 2)], 29usize, 17usize),
        ];
        for (samp, mw, mh) in mixed_cases {
            let mut mrgb = Vec::with_capacity(mw * mh * 3);
            for y in 0..mh {
                for x in 0..mw {
                    mrgb.push(fold_u8(x * 11 + y * 5));
                    mrgb.push(fold_u8(x * 7 + y * 13 + 30));
                    mrgb.push(fold_u8(x * 3 + y * 17 + 90));
                }
            }
            let mut mc = CCompress::new();
            mc.write_ptr(0, std_err(&raw mut jerr));
            create_c(&raw mut mc, JPEG_LIB_VERSION, SIZEOF_COMPRESS);
            let mut m_ptr: *mut c_uchar = core::ptr::null_mut();
            let mut m_len: c_ulong = 0;
            mem_dest(&raw mut mc, &raw mut m_ptr, &raw mut m_len);
            mc.write_u32(48, mw as u32);
            mc.write_u32(52, mh as u32);
            mc.write_i32(56, 3);
            mc.write_i32(60, JCS_RGB);
            set_defaults(&raw mut mc);
            set_quality(&raw mut mc, 90, 1);
            let comp_info: *mut u8 = mc.read_ptr(88);
            for (ci, &(hs, vs)) in samp.iter().enumerate() {
                let comp = comp_info.add(ci * SIZEOF_COMP_INFO);
                comp.add(8).cast::<i32>().write_unaligned(hs);
                comp.add(12).cast::<i32>().write_unaligned(vs);
            }
            start_c(&raw mut mc, 1);
            let write_scanlines_m: unsafe extern "C" fn(
                *mut CCompress,
                *mut *const u8,
                c_uint,
            ) -> c_uint = *oracle.lib.symbol("jpeg_write_scanlines").unwrap();
            while mc.read_u32(304) < mh as u32 {
                let r = mc.read_u32(304) as usize;
                let p = mrgb.as_ptr().add(r * mw * 3);
                let mut rows = [p];
                write_scanlines_m(&raw mut mc, rows.as_mut_ptr(), 1);
            }
            finish_c(&raw mut mc);
            let c_mixed = core::slice::from_raw_parts(m_ptr, m_len as usize).to_vec();
            destroy_c(&raw mut mc);

            let rs_mixed = decode(&c_mixed).unwrap();
            let (_, _, _, c_mixed_dec) = oracle.decode_8bit(&c_mixed);
            assert_eq!(rs_mixed.samples.as_u8().unwrap(), c_mixed_dec.as_slice());

            let rs_mixed_enc = encode_u8(
                &mrgb,
                &EncodeConfig::new(mw as u32, mh as u32, ColorSpace::YCbCr)
                    .with_subsampling(Subsampling::Custom([
                        (samp[0].0 as u8, samp[0].1 as u8),
                        (samp[1].0 as u8, samp[1].1 as u8),
                        (samp[2].0 as u8, samp[2].1 as u8),
                        (1, 1),
                    ]))
                    .with_quality(90),
            )
            .unwrap();
            let rs_mixed_rt = decode(&rs_mixed_enc).unwrap();
            let (_, _, _, c_mixed_rt) = oracle.decode_8bit(&rs_mixed_enc);
            assert_eq!(rs_mixed_rt.samples.as_u8().unwrap(), c_mixed_rt.as_slice());
        }

        // Verify lenient decode parity with libjpeg on truncated sequential stream (keep valid bitstream prefix)
        let trunc_src = oracle.encode_8bit(
            32,
            32,
            JCS_GRAYSCALE,
            None,
            1,
            80,
            false,
            None,
            None,
            0,
            &vec![160u8; 32 * 32],
        );
        let trunc_slice = &trunc_src[..trunc_src.len() - 6];
        let mut td = CDecompress::new();
        td.write_ptr(0, std_err(&raw mut jerr));
        create_d(&raw mut td, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
        mem_src(
            &raw mut td,
            trunc_slice.as_ptr(),
            trunc_slice.len() as c_ulong,
        );
        assert_eq!(read_hdr(&raw mut td, 1), 1);
        assert_ne!(start_d(&raw mut td), 0);
        let mut c_trunc = vec![0u8; 32 * 32];
        while td.read_u32(168) < 32 {
            let r = td.read_u32(168) as usize;
            let p = c_trunc.as_mut_ptr().add(r * 32);
            let mut rows = [p];
            read_scanlines(&raw mut td, rows.as_mut_ptr(), 1);
        }
        destroy_d(&raw mut td);
        let rs_trunc = jpeg_rs::decode_with_options(
            trunc_slice,
            &DecodeOptions {
                strict: false,
                ..DecodeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(rs_trunc.samples.as_u8().unwrap(), c_trunc.as_slice());
        assert!(
            jpeg_rs::decode_with_options(
                trunc_slice,
                &DecodeOptions {
                    strict: true,
                    ..DecodeOptions::default()
                },
            )
            .is_err()
        );

        // 6. Benchmark comparison on 512x512 RGB encode+decode
        let bw = 512usize;
        let bh = 512usize;
        let mut bench_rgb = vec![0u8; bw * bh * 3];
        for (i, b) in bench_rgb.iter_mut().enumerate() {
            *b = ((i * 17 + 31) % 256) as u8;
        }
        let bcfg = EncodeConfig::new(bw as u32, bh as u32, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_optimize_huffman(false)
            .with_quality(85);
        let t0 = Instant::now();
        let rs_b = encode_u8(&bench_rgb, &bcfg).unwrap();
        let rs_enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let _ = decode(&rs_b).unwrap();
        let rs_dec_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let c_b = oracle.encode_8bit(
            bw as u32,
            bh as u32,
            JCS_RGB,
            None,
            3,
            85,
            false,
            None,
            Some((2, 2)),
            0,
            &bench_rgb,
        );
        let c_enc_ms = t2.elapsed().as_secs_f64() * 1000.0;
        let t3 = Instant::now();
        let _ = oracle.decode_8bit(&c_b);
        let c_dec_ms = t3.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "BENCH 512x512 RGB: jpeg-rs enc={rs_enc_ms:.2}ms dec={rs_dec_ms:.2}ms | libjpeg enc={c_enc_ms:.2}ms dec={c_dec_ms:.2}ms"
        );
    }
}

#[test]
fn differential_vs_libtiff_jpeg_strips_tiles_jpegtables_and_raw_ycbcr() {
    let Some(tiff_lib) = open_optional(
        DynLibrary::open_first(&[
            "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
            "/usr/lib/aarch64-linux-gnu/libtiff.so.6",
            "libtiff.so.6",
        ]),
        "libtiff.so.6",
    ) else {
        return;
    };

    unsafe {
        let tiff_open: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void =
            *tiff_lib.symbol("TIFFOpen").unwrap();
        let tiff_close: unsafe extern "C" fn(*mut c_void) = *tiff_lib.symbol("TIFFClose").unwrap();
        let set_field_u32: unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int =
            *tiff_lib.symbol("TIFFSetField").unwrap();
        let set_field_u16_pair: unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> c_int =
            *tiff_lib.symbol("TIFFSetField").unwrap();
        let set_field_bytes: unsafe extern "C" fn(*mut c_void, u32, u32, *const u8) -> c_int =
            *tiff_lib.symbol("TIFFSetField").unwrap();
        let get_field_bytes: unsafe extern "C" fn(
            *mut c_void,
            u32,
            *mut u32,
            *mut *const u8,
        ) -> c_int = *tiff_lib.symbol("TIFFGetField").unwrap();
        let write_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *const u8, isize) -> isize =
            *tiff_lib.symbol("TIFFWriteEncodedStrip").unwrap();
        let write_raw_strip: unsafe extern "C" fn(*mut c_void, u32, *const u8, isize) -> isize =
            *tiff_lib.symbol("TIFFWriteRawStrip").unwrap();
        let read_raw_strip: unsafe extern "C" fn(*mut c_void, u32, *mut u8, isize) -> isize =
            *tiff_lib.symbol("TIFFReadRawStrip").unwrap();
        let raw_strip_size: unsafe extern "C" fn(*mut c_void, u32) -> isize =
            *tiff_lib.symbol("TIFFRawStripSize").unwrap();
        let read_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *mut u8, isize) -> isize =
            *tiff_lib.symbol("TIFFReadEncodedStrip").unwrap();
        let write_encoded_tile: unsafe extern "C" fn(*mut c_void, u32, *const u8, isize) -> isize =
            *tiff_lib.symbol("TIFFWriteEncodedTile").unwrap();
        let read_raw_tile: unsafe extern "C" fn(*mut c_void, u32, *mut u8, isize) -> isize =
            *tiff_lib.symbol("TIFFReadRawTile").unwrap();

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
        const TIFFTAG_JPEGTABLES: u32 = 347;
        const TIFFTAG_YCBCRSUBSAMPLING: u32 = 530;
        const TIFFTAG_JPEGQUALITY: u32 = 65537;
        const TIFFTAG_JPEGCOLORMODE: u32 = 65538;
        const TIFFTAG_JPEGTABLESMODE: u32 = 65539;

        // 1. Write 8-bit RGB JPEG-compressed TIFF strip with libtiff (JPEGTABLESMODE_QUANT | HUFF),
        //    then extract JPEGTables + raw strip bytes and decode in jpeg-rs!
        let path1 =
            std::env::temp_dir().join(format!("jpeg_rs_diff_strip_{}.tiff", std::process::id()));
        let c_path1 = CString::new(path1.to_str().unwrap()).unwrap();
        let c_w = CString::new("w").unwrap();
        let c_r = CString::new("r").unwrap();

        let w = 32u32;
        let h = 16u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 3;
                rgb[idx] = fold_u8(x * 7 + y * 5);
                rgb[idx + 1] = fold_u8(x * 3 + y * 13 + 50);
                rgb[idx + 2] = fold_u8(x * 11 + y * 2 + 120);
            }
        }

        let tif = tiff_open(c_path1.as_ptr(), c_w.as_ptr());
        assert!(!tif.is_null());
        assert_eq!(set_field_u32(tif, TIFFTAG_IMAGEWIDTH, w), 1);
        assert_eq!(set_field_u32(tif, TIFFTAG_IMAGELENGTH, h), 1);
        assert_eq!(set_field_u32(tif, TIFFTAG_SAMPLESPERPIXEL, 3), 1);
        assert_eq!(set_field_u32(tif, TIFFTAG_BITSPERSAMPLE, 8), 1);
        assert_eq!(set_field_u32(tif, TIFFTAG_PLANARCONFIG, 1), 1);
        assert_eq!(set_field_u32(tif, TIFFTAG_PHOTOMETRIC, 2), 1); // RGB
        assert_eq!(set_field_u32(tif, TIFFTAG_COMPRESSION, 7), 1); // COMPRESSION_JPEG
        assert_eq!(set_field_u32(tif, TIFFTAG_ROWSPERSTRIP, h), 1);
        assert_eq!(set_field_u32(tif, TIFFTAG_JPEGQUALITY, 90), 1);
        assert_eq!(set_field_u32(tif, TIFFTAG_JPEGCOLORMODE, 1), 1); // JPEGCOLORMODE_RGB
        assert_eq!(set_field_u32(tif, TIFFTAG_JPEGTABLESMODE, 3), 1); // QUANT | HUFF
        assert!(write_encoded_strip(tif, 0, rgb.as_ptr(), rgb.len() as isize) > 0);
        tiff_close(tif);

        let tif_r = tiff_open(c_path1.as_ptr(), c_r.as_ptr());
        assert!(!tif_r.is_null());
        let mut jt_len: u32 = 0;
        let mut jt_ptr: *const u8 = core::ptr::null();
        assert_eq!(
            get_field_bytes(tif_r, TIFFTAG_JPEGTABLES, &raw mut jt_len, &raw mut jt_ptr),
            1
        );
        let jtables = core::slice::from_raw_parts(jt_ptr, jt_len as usize).to_vec();
        let raw_sz = raw_strip_size(tif_r, 0);
        let mut strip_bytes = vec![0u8; raw_sz as usize];
        assert_eq!(
            read_raw_strip(tif_r, 0, strip_bytes.as_mut_ptr(), raw_sz),
            raw_sz
        );
        tiff_close(tif_r);
        let _ = std::fs::remove_file(&path1);

        let dec_from_tiff =
            decode_with_tables_bytes(&strip_bytes, &jtables, &DecodeOptions::default()).unwrap();
        assert!(psnr_u8(&rgb, dec_from_tiff.samples.as_u8().unwrap()) > 27.0);

        // 2. Write jpeg-rs JPEGTables + raw strip into a TIFF via libtiff, then read back via TIFFReadEncodedStrip!
        let path2 =
            std::env::temp_dir().join(format!("jpeg_rs_diff_write_{}.tiff", std::process::id()));
        let c_path2 = CString::new(path2.to_str().unwrap()).unwrap();
        let cfg_t = EncodeConfig::new(w, h, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_quality(90)
            .with_optimize_huffman(false);
        let rs_jt = encode_tables_only(&cfg_t, TablesMode::BOTH).unwrap();
        let rs_parsed_jt = jpeg_rs::parse_tables_stream(&rs_jt).unwrap();
        let rs_strip =
            encode_with_tables_u8(&rgb, &cfg_t, Some(&rs_parsed_jt), TablesMode::NONE).unwrap();

        let tif_w2 = tiff_open(c_path2.as_ptr(), c_w.as_ptr());
        assert!(!tif_w2.is_null());
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_IMAGEWIDTH, w), 1);
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_IMAGELENGTH, h), 1);
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_SAMPLESPERPIXEL, 3), 1);
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_BITSPERSAMPLE, 8), 1);
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_PLANARCONFIG, 1), 1);
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_PHOTOMETRIC, 6), 1); // YCBCR
        assert_eq!(
            set_field_u16_pair(tif_w2, TIFFTAG_YCBCRSUBSAMPLING, 2, 2),
            1
        );
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_COMPRESSION, 7), 1);
        assert_eq!(set_field_u32(tif_w2, TIFFTAG_ROWSPERSTRIP, h), 1);
        assert_eq!(
            set_field_bytes(
                tif_w2,
                TIFFTAG_JPEGTABLES,
                rs_jt.len() as u32,
                rs_jt.as_ptr()
            ),
            1
        );
        assert!(write_raw_strip(tif_w2, 0, rs_strip.as_ptr(), rs_strip.len() as isize) > 0);
        tiff_close(tif_w2);

        let tif_r2 = tiff_open(c_path2.as_ptr(), c_r.as_ptr());
        assert!(!tif_r2.is_null());
        assert_eq!(set_field_u32(tif_r2, TIFFTAG_JPEGCOLORMODE, 1), 1); // convert YCbCr->RGB on read
        let mut c_out_rgb = vec![0u8; rgb.len()];
        assert_eq!(
            read_encoded_strip(tif_r2, 0, c_out_rgb.as_mut_ptr(), c_out_rgb.len() as isize),
            c_out_rgb.len() as isize
        );
        tiff_close(tif_r2);
        let _ = std::fs::remove_file(&path2);
        assert!(psnr_u8(&rgb, &c_out_rgb) > 27.0);

        // 3. Verify TIFF raw YCbCr MCU (4:2:0) tile byte compatibility between libtiff and jpeg-rs
        let path3 =
            std::env::temp_dir().join(format!("jpeg_rs_diff_tile_{}.tiff", std::process::id()));
        let c_path3 = CString::new(path3.to_str().unwrap()).unwrap();
        let tif_w3 = tiff_open(c_path3.as_ptr(), c_w.as_ptr());
        assert!(!tif_w3.is_null());
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_IMAGEWIDTH, 32), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_IMAGELENGTH, 32), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_SAMPLESPERPIXEL, 3), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_BITSPERSAMPLE, 8), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_PLANARCONFIG, 1), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_PHOTOMETRIC, 6), 1);
        assert_eq!(
            set_field_u16_pair(tif_w3, TIFFTAG_YCBCRSUBSAMPLING, 2, 2),
            1
        );
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_COMPRESSION, 7), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_TILEWIDTH, 16), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_TILELENGTH, 16), 1);
        assert_eq!(set_field_u32(tif_w3, TIFFTAG_JPEGTABLESMODE, 0), 1); // Standalone tiles
        let tile_mcu = vec![128u8; jpeg_rs::raw_mcu_buffer_len(16, 16, 2, 2).unwrap()];
        for t in 0..4u32 {
            assert!(write_encoded_tile(tif_w3, t, tile_mcu.as_ptr(), tile_mcu.len() as isize) > 0);
        }
        tiff_close(tif_w3);

        let tif_r3 = tiff_open(c_path3.as_ptr(), c_r.as_ptr());
        assert!(!tif_r3.is_null());
        let mut raw_tile = vec![0u8; 4096];
        let n = read_raw_tile(tif_r3, 0, raw_tile.as_mut_ptr(), raw_tile.len() as isize);
        assert!(n > 0);
        raw_tile.truncate(n as usize);
        tiff_close(tif_r3);
        let _ = std::fs::remove_file(&path3);

        let dec_tile_mcu = decode_raw_mcu(&raw_tile, None, &DecodeOptions::default()).unwrap();
        assert_eq!(dec_tile_mcu.h_samp, 2);
        assert_eq!(dec_tile_mcu.v_samp, 2);
        assert_eq!(dec_tile_mcu.samples.as_u8().unwrap().len(), tile_mcu.len());

        // Re-encode with jpeg-rs encode_raw_mcu_u8 and verify raw planar decode
        let re_tile = encode_raw_mcu_u8(
            &tile_mcu,
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
            None,
            TablesMode::BOTH,
        )
        .unwrap();
        let dec_p = decode_raw_planar(&re_tile, None, &DecodeOptions::default()).unwrap();
        assert_eq!(dec_p.plane_dims[0], (16, 16));
        assert_eq!(dec_p.plane_dims[1], (8, 8));

        // 4. Verify 12-bit JPEG-in-TIFF JPEGTables + raw strip container round-trip unconditionally
        //    between libtiff (container tags/strip I/O), jpeg-rs, and libjpeg.so.62 12-bit!
        let path4 =
            std::env::temp_dir().join(format!("jpeg_rs_diff_12bit_{}.tiff", std::process::id()));
        let c_path4 = CString::new(path4.to_str().unwrap()).unwrap();
        let cfg12_tiff = EncodeConfig::new(17, 13, ColorSpace::YCbCr)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_precision(12)
            .with_subsampling(Subsampling::S420)
            .with_quality(95)
            .with_optimize_huffman(false);
        let rs_jt12 = encode_tables_only(&cfg12_tiff, TablesMode::BOTH).unwrap();
        let rs_parsed_jt12 = jpeg_rs::parse_tables_stream(&rs_jt12).unwrap();
        let mut rgb12_tiff = Vec::with_capacity(17 * 13 * 3);
        for yy in 0..13 {
            for xx in 0..17 {
                rgb12_tiff.push(fold_12(xx * 97 + yy * 53));
                rgb12_tiff.push(fold_12(xx * 41 + yy * 113 + 300));
                rgb12_tiff.push(fold_12(xx * 139 + yy * 17 + 800));
            }
        }
        let rs_strip12 = encode_with_tables_u16(
            &rgb12_tiff,
            &cfg12_tiff,
            Some(&rs_parsed_jt12),
            TablesMode::NONE,
        )
        .unwrap();

        let tif_w4 = tiff_open(c_path4.as_ptr(), c_w.as_ptr());
        assert!(!tif_w4.is_null());
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_IMAGEWIDTH, 17), 1);
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_IMAGELENGTH, 13), 1);
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_SAMPLESPERPIXEL, 3), 1);
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_BITSPERSAMPLE, 12), 1);
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_PLANARCONFIG, 1), 1);
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_PHOTOMETRIC, 6), 1);
        assert_eq!(
            set_field_u16_pair(tif_w4, TIFFTAG_YCBCRSUBSAMPLING, 2, 2),
            1
        );
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_COMPRESSION, 7), 1);
        assert_eq!(set_field_u32(tif_w4, TIFFTAG_ROWSPERSTRIP, 13), 1);
        assert_eq!(
            set_field_bytes(
                tif_w4,
                TIFFTAG_JPEGTABLES,
                rs_jt12.len() as u32,
                rs_jt12.as_ptr(),
            ),
            1
        );
        assert_eq!(
            write_raw_strip(tif_w4, 0, rs_strip12.as_ptr(), rs_strip12.len() as isize),
            rs_strip12.len() as isize
        );
        tiff_close(tif_w4);

        let tif_r4 = tiff_open(c_path4.as_ptr(), c_r.as_ptr());
        assert!(!tif_r4.is_null());
        let mut jt12_len: u32 = 0;
        let mut jt12_ptr: *const u8 = core::ptr::null();
        assert_eq!(
            get_field_bytes(
                tif_r4,
                TIFFTAG_JPEGTABLES,
                &raw mut jt12_len,
                &raw mut jt12_ptr
            ),
            1
        );
        let read_jt12 = core::slice::from_raw_parts(jt12_ptr, jt12_len as usize).to_vec();
        let sz4 = raw_strip_size(tif_r4, 0);
        assert_eq!(sz4, rs_strip12.len() as isize);
        let mut raw12 = vec![0u8; sz4 as usize];
        assert_eq!(read_raw_strip(tif_r4, 0, raw12.as_mut_ptr(), sz4), sz4);
        tiff_close(tif_r4);
        let _ = std::fs::remove_file(&path4);

        let dec12_rs =
            decode_with_tables_bytes(&raw12, &read_jt12, &DecodeOptions::default()).unwrap();
        assert_eq!(dec12_rs.precision, 12);
        if let Some(oracle) = LibJpegOracle::open() {
            let mut d12_c = CDecompress::new();
            let mut jerr12 = CErrorMgr {
                bytes: [0u8; SIZEOF_ERR_MGR],
            };
            let std_err12: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
                *oracle.lib.symbol("jpeg_std_error").unwrap();
            let create_d12: unsafe extern "C" fn(*mut CDecompress, c_int, usize) =
                *oracle.lib.symbol("jpeg_CreateDecompress").unwrap();
            let destroy_d12: unsafe extern "C" fn(*mut CDecompress) =
                *oracle.lib.symbol("jpeg_destroy_decompress").unwrap();
            let mem_src12: unsafe extern "C" fn(*mut CDecompress, *const c_uchar, c_ulong) =
                *oracle.lib.symbol("jpeg_mem_src").unwrap();
            let read_hdr12: unsafe extern "C" fn(*mut CDecompress, c_int) -> c_int =
                *oracle.lib.symbol("jpeg_read_header").unwrap();
            let start_d12: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *oracle.lib.symbol("jpeg_start_decompress").unwrap();
            let read12_scan: unsafe extern "C" fn(
                *mut CDecompress,
                *mut *mut i16,
                c_uint,
            ) -> c_uint = *oracle.lib.symbol("jpeg12_read_scanlines").unwrap();
            let finish_d12: unsafe extern "C" fn(*mut CDecompress) -> c_int =
                *oracle.lib.symbol("jpeg_finish_decompress").unwrap();
            d12_c.write_ptr(0, std_err12(&raw mut jerr12));
            create_d12(&raw mut d12_c, JPEG_LIB_VERSION, SIZEOF_DECOMPRESS);
            mem_src12(
                &raw mut d12_c,
                read_jt12.as_ptr(),
                read_jt12.len() as c_ulong,
            );
            assert_eq!(read_hdr12(&raw mut d12_c, 0), JPEG_HEADER_TABLES_ONLY);
            mem_src12(&raw mut d12_c, raw12.as_ptr(), raw12.len() as c_ulong);
            assert_eq!(read_hdr12(&raw mut d12_c, 1), 1);
            assert_eq!(d12_c.read_i32(296), 12);
            assert_ne!(start_d12(&raw mut d12_c), 0);
            let mut dec12_c = vec![0u16; 17 * 13 * 3];
            while d12_c.read_u32(168) < 13 {
                let row_idx = d12_c.read_u32(168) as usize;
                let row_ptr = dec12_c.as_mut_ptr().add(row_idx * 17 * 3).cast::<i16>();
                let mut rows = [row_ptr];
                read12_scan(&raw mut d12_c, rows.as_mut_ptr(), 1);
            }
            finish_d12(&raw mut d12_c);
            destroy_d12(&raw mut d12_c);
            assert_eq!(dec12_rs.samples.as_u16().unwrap(), dec12_c.as_slice());
        }
        let _ = write_encoded_strip;
        let _ = CStr::from_ptr;
    }
}

#[test]
fn verify_bug_libtiff_003_raw_ycbcr_v2_half_stride() {
    let Some(tiff_lib) = open_optional(
        DynLibrary::open_first(&[
            "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
            "/usr/lib/aarch64-linux-gnu/libtiff.so.6",
            "libtiff.so.6",
        ]),
        "libtiff.so.6",
    ) else {
        return;
    };

    unsafe {
        let tiff_open: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void =
            *tiff_lib.symbol("TIFFOpen").unwrap();
        let tiff_close: unsafe extern "C" fn(*mut c_void) = *tiff_lib.symbol("TIFFClose").unwrap();
        let set_field_u32: unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int =
            *tiff_lib.symbol("TIFFSetField").unwrap();
        let set_field_u16_pair: unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> c_int =
            *tiff_lib.symbol("TIFFSetField").unwrap();
        let get_field_bytes: unsafe extern "C" fn(
            *mut c_void,
            u32,
            *mut u32,
            *mut *const u8,
        ) -> c_int = *tiff_lib.symbol("TIFFGetField").unwrap();
        let scanline_size: unsafe extern "C" fn(*mut c_void) -> isize =
            *tiff_lib.symbol("TIFFScanlineSize").unwrap();
        let vstrip_size: unsafe extern "C" fn(*mut c_void, u32) -> isize =
            *tiff_lib.symbol("TIFFVStripSize").unwrap();
        let write_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *const u8, isize) -> isize =
            *tiff_lib.symbol("TIFFWriteEncodedStrip").unwrap();
        let read_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *mut u8, isize) -> isize =
            *tiff_lib.symbol("TIFFReadEncodedStrip").unwrap();
        let read_raw_strip: unsafe extern "C" fn(*mut c_void, u32, *mut u8, isize) -> isize =
            *tiff_lib.symbol("TIFFReadRawStrip").unwrap();
        let raw_strip_size: unsafe extern "C" fn(*mut c_void, u32) -> isize =
            *tiff_lib.symbol("TIFFRawStripSize").unwrap();

        let w = 20u32;
        let h = 6u32;
        // 20x6 with 2x2 subsampling: 10 units/row * 3 MCU rows * 6 bytes/unit = 180 bytes (60/MCU row).
        let pix: Vec<u8> = (0..180u32).map(|i| ((i * 7 + 13) & 0xff) as u8).collect();
        let path =
            std::env::temp_dir().join(format!("bug_libtiff_003_{}.tiff", std::process::id()));
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let c_w = CString::new("w").unwrap();
        let c_r = CString::new("r").unwrap();

        let tif_w = tiff_open(c_path.as_ptr(), c_w.as_ptr());
        assert!(!tif_w.is_null());
        for (tag, val) in [
            (256u32, w),
            (257, h),
            (277, 3),     // SamplesPerPixel
            (258, 8),     // BitsPerSample
            (284, 1),     // PlanarConfig = Contig
            (262, 6),     // Photometric = YCbCr
            (259, 7),     // Compression = JPEG
            (278, h),     // RowsPerStrip
            (65537, 100), // JPEGQuality = 100
        ] {
            assert_eq!(set_field_u32(tif_w, tag, val), 1);
        }
        assert_eq!(set_field_u16_pair(tif_w, 530, 2, 2), 1); // YCbCrSubSampling = 2x2
        assert_eq!(set_field_u32(tif_w, 65538, 0), 1); // JPEGCOLORMODE_RAW
        assert_eq!(vstrip_size(tif_w, h), 180);
        assert_eq!(scanline_size(tif_w), 30); // half of 60-byte MCU row
        assert_eq!(
            write_encoded_strip(tif_w, 0, pix.as_ptr(), pix.len() as isize),
            180
        );
        tiff_close(tif_w);

        let tif_r = tiff_open(c_path.as_ptr(), c_r.as_ptr());
        assert!(!tif_r.is_null());
        let mut jt_len: u32 = 0;
        let mut jt_ptr: *const u8 = core::ptr::null();
        let jtables = if get_field_bytes(tif_r, 347, &raw mut jt_len, &raw mut jt_ptr) == 1
            && !jt_ptr.is_null()
        {
            Some(
                jpeg_rs::parse_tables_stream(core::slice::from_raw_parts(jt_ptr, jt_len as usize))
                    .unwrap(),
            )
        } else {
            None
        };
        let raw_sz = raw_strip_size(tif_r, 0);
        let mut raw = vec![0u8; raw_sz as usize];
        assert_eq!(read_raw_strip(tif_r, 0, raw.as_mut_ptr(), raw_sz), raw_sz);

        let mut c_out = vec![0xAAu8; 180];
        let n_read = read_encoded_strip(tif_r, 0, c_out.as_mut_ptr(), 180);
        tiff_close(tif_r);
        let _ = std::fs::remove_file(&path);

        assert_eq!(n_read, 180);
        // Verify jpeg-rs decodes all 3 MCU rows cleanly across the full 180 bytes.
        let dec = decode_raw_mcu(&raw, jtables.as_ref(), &DecodeOptions::default()).unwrap();
        let rs_out = dec.samples.as_u8().unwrap();
        assert_eq!(rs_out.len(), 180);
        let max_rs_err = rs_out
            .iter()
            .zip(&pix)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(
            max_rs_err <= 8,
            "jpeg-rs decoded raw MCU max err {max_rs_err}"
        );

        // Reproduce BUG-LIBTIFF-003 in upstream libtiff 4.7.2: MCU rows advance by 30 bytes
        // instead of 60, overwriting [30..60] with MCU row 1, writing MCU row 2 at [60..120],
        // and zero-filling the trailing [120..180] bytes despite prefill 0xAA.
        assert!(c_out[120..180].iter().all(|&b| b == 0));
        let row1_half_err = c_out[30..60]
            .iter()
            .zip(&pix[60..90])
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(
            row1_half_err <= 8,
            "expected MCU row 1 overwritten at half-stride offset 30, got err {row1_half_err}"
        );
        let row2_tail_err = c_out[90..120]
            .iter()
            .zip(&pix[150..180])
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(
            row2_tail_err <= 8,
            "expected MCU row 2 tail at [90..120], got err {row2_tail_err}"
        );
    }
}

// SAFETY: Caller passes valid `LibJpegOracle` handle, valid `sampling` slice within `MAX_COMPS_IN_SCAN`, and `pixels` covering `w * h * in_comp` bytes.
unsafe fn c_encode_custom_8bit(
    oracle: &LibJpegOracle,
    w: u32,
    h: u32,
    in_cs: c_int,
    in_comp: c_int,
    quality: c_int,
    optimize: bool,
    restart_interval: u32,
    sampling: &[(u8, u8)],
    pixels: &[u8],
) -> Vec<u8> {
    // SAFETY: Invokes `libjpeg` 8-bit compression FFI symbols with initialized `CErrorMgr`/`CCompress` structs, valid row pointers bounded by `pixels`, and cleans up with `jpeg_destroy_compress`.
    unsafe {
        let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
            *oracle.lib.symbol("jpeg_std_error").unwrap();
        let create_c: unsafe extern "C" fn(*mut CCompress, c_int, usize) =
            *oracle.lib.symbol("jpeg_CreateCompress").unwrap();
        let destroy_c: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_destroy_compress").unwrap();
        let mem_dest: unsafe extern "C" fn(*mut CCompress, *mut *mut c_uchar, *mut c_ulong) =
            *oracle.lib.symbol("jpeg_mem_dest").unwrap();
        let set_defaults: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_set_defaults").unwrap();
        let set_quality: unsafe extern "C" fn(*mut CCompress, c_int, c_int) =
            *oracle.lib.symbol("jpeg_set_quality").unwrap();
        let start_compress: unsafe extern "C" fn(*mut CCompress, c_int) =
            *oracle.lib.symbol("jpeg_start_compress").unwrap();
        let write_scanlines: unsafe extern "C" fn(*mut CCompress, *mut *mut u8, c_uint) -> c_uint =
            *oracle.lib.symbol("jpeg_write_scanlines").unwrap();
        let finish_compress: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_finish_compress").unwrap();

        let mut jerr = CErrorMgr {
            bytes: [0u8; SIZEOF_ERR_MGR],
        };
        let mut cinfo = CCompress::new();
        cinfo.write_ptr(0, std_err(&raw mut jerr));
        create_c(&raw mut cinfo, JPEG_LIB_VERSION, SIZEOF_COMPRESS);

        let mut out_ptr: *mut c_uchar = core::ptr::null_mut();
        let mut out_len: c_ulong = 0;
        mem_dest(&raw mut cinfo, &raw mut out_ptr, &raw mut out_len);

        cinfo.write_u32(48, w);
        cinfo.write_u32(52, h);
        cinfo.write_i32(56, in_comp);
        cinfo.write_i32(60, in_cs);
        set_defaults(&raw mut cinfo);
        set_quality(&raw mut cinfo, quality, 1);
        cinfo.write_i32(264, i32::from(optimize));
        cinfo.write_u32(280, restart_interval);

        let comp_info: *mut u8 = cinfo.read_ptr(88);
        for (idx, &(hs, vs)) in sampling.iter().enumerate() {
            let c = comp_info.add(idx * SIZEOF_COMP_INFO);
            c.add(8).cast::<i32>().write_unaligned(i32::from(hs));
            c.add(12).cast::<i32>().write_unaligned(i32::from(vs));
        }

        start_compress(&raw mut cinfo, 1);
        let row_stride = w as usize * in_comp as usize;
        while cinfo.read_u32(304) < h {
            let y = cinfo.read_u32(304) as usize;
            let mut ptr = pixels[y * row_stride..].as_ptr().cast_mut();
            write_scanlines(&raw mut cinfo, &raw mut ptr, 1);
        }
        finish_compress(&raw mut cinfo);
        let bytes = core::slice::from_raw_parts(out_ptr, out_len as usize).to_vec();
        destroy_c(&raw mut cinfo);
        bytes
    }
}

// SAFETY: Caller passes valid 12-bit `LibJpegOracle` handle, valid `sampling` slice, and `pixels` covering `w * h * in_comp` `u16` samples.
unsafe fn c_encode_custom_12bit(
    oracle: &LibJpegOracle,
    w: u32,
    h: u32,
    in_cs: c_int,
    in_comp: c_int,
    quality: c_int,
    optimize: bool,
    restart_interval: u32,
    sampling: &[(u8, u8)],
    pixels: &[u16],
) -> Vec<u8> {
    // SAFETY: Invokes `libjpeg` 12-bit compression FFI symbols with initialized `CErrorMgr`/`CCompress` structs, valid `i16` row pointers, and destroys `cinfo` before returning.
    unsafe {
        let std_err: unsafe extern "C" fn(*mut CErrorMgr) -> *mut CErrorMgr =
            *oracle.lib.symbol("jpeg_std_error").unwrap();
        let create_c: unsafe extern "C" fn(*mut CCompress, c_int, usize) =
            *oracle.lib.symbol("jpeg_CreateCompress").unwrap();
        let destroy_c: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_destroy_compress").unwrap();
        let mem_dest: unsafe extern "C" fn(*mut CCompress, *mut *mut c_uchar, *mut c_ulong) =
            *oracle.lib.symbol("jpeg_mem_dest").unwrap();
        let set_defaults: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_set_defaults").unwrap();
        let set_quality: unsafe extern "C" fn(*mut CCompress, c_int, c_int) =
            *oracle.lib.symbol("jpeg_set_quality").unwrap();
        let start_compress: unsafe extern "C" fn(*mut CCompress, c_int) =
            *oracle.lib.symbol("jpeg_start_compress").unwrap();
        let write12: unsafe extern "C" fn(*mut CCompress, *mut *mut i16, c_uint) -> c_uint =
            *oracle.lib.symbol("jpeg12_write_scanlines").unwrap();
        let finish_compress: unsafe extern "C" fn(*mut CCompress) =
            *oracle.lib.symbol("jpeg_finish_compress").unwrap();

        let mut jerr = CErrorMgr {
            bytes: [0u8; SIZEOF_ERR_MGR],
        };
        let mut cinfo = CCompress::new();
        cinfo.write_ptr(0, std_err(&raw mut jerr));
        create_c(&raw mut cinfo, JPEG_LIB_VERSION, SIZEOF_COMPRESS);

        let mut out_ptr: *mut c_uchar = core::ptr::null_mut();
        let mut out_len: c_ulong = 0;
        mem_dest(&raw mut cinfo, &raw mut out_ptr, &raw mut out_len);

        cinfo.write_u32(48, w);
        cinfo.write_u32(52, h);
        cinfo.write_i32(56, in_comp);
        cinfo.write_i32(60, in_cs);
        set_defaults(&raw mut cinfo);
        cinfo.write_i32(72, 12);
        set_quality(&raw mut cinfo, quality, 1);
        cinfo.write_i32(264, i32::from(optimize));
        cinfo.write_u32(280, restart_interval);

        let comp_info: *mut u8 = cinfo.read_ptr(88);
        for (idx, &(hs, vs)) in sampling.iter().enumerate() {
            let c = comp_info.add(idx * SIZEOF_COMP_INFO);
            c.add(8).cast::<i32>().write_unaligned(i32::from(hs));
            c.add(12).cast::<i32>().write_unaligned(i32::from(vs));
        }

        start_compress(&raw mut cinfo, 1);
        let row_stride = w as usize * in_comp as usize;
        while cinfo.read_u32(304) < h {
            let y = cinfo.read_u32(304) as usize;
            let mut ptr = pixels[y * row_stride..].as_ptr().cast::<i16>().cast_mut();
            write12(&raw mut cinfo, &raw mut ptr, 1);
        }
        finish_compress(&raw mut cinfo);
        let bytes = core::slice::from_raw_parts(out_ptr, out_len as usize).to_vec();
        destroy_c(&raw mut cinfo);
        bytes
    }
}

#[test]
fn differential_round3_12bit_mixed_sampling_narrow_widths() {
    let Some(oracle) = LibJpegOracle::open() else {
        return;
    };
    let patterns: [[(u8, u8); 3]; 5] = [
        [(1, 1), (4, 1), (1, 2)],
        [(2, 2), (2, 1), (1, 1)],
        [(1, 2), (2, 1), (1, 1)],
        [(1, 1), (1, 2), (2, 1)],
        [(2, 2), (1, 1), (1, 1)],
    ];
    for &pat in &patterns {
        let sub = Subsampling::Custom([pat[0], pat[1], pat[2], (1, 1)]);
        for w in 1..=16u32 {
            for &h in &[17u32, 24u32] {
                let mut rgb12 = Vec::with_capacity((w * h * 3) as usize);
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        rgb12.push(fold_12(x * 137 + y * 61));
                        rgb12.push(fold_12(x * 53 + y * 149 + 600));
                        rgb12.push(fold_12(x * 181 + y * 37 + 1500));
                    }
                }

                // 1. C -> Rust bit-exact decode of 12-bit SOF1 mixed sampling (fancy upsampling)
                // SAFETY: `rgb12` has exact length `w * h * 3` matching `JCS_RGB` and `oracle` is open.
                let c_jpg = unsafe {
                    c_encode_custom_12bit(&oracle, w, h, JCS_RGB, 3, 90, false, 0, &pat, &rgb12)
                };
                let rs_dec = decode(&c_jpg).unwrap();
                assert_eq!(rs_dec.precision, 12);
                // SAFETY: `c_jpg` is a complete 12-bit JPEG bitstream produced above for live `oracle`.
                let (_, _, _, c_dec) = unsafe { oracle.decode_12bit(&c_jpg) };
                assert_eq!(
                    rs_dec.samples.as_u16().unwrap(),
                    c_dec.as_slice(),
                    "C->Rust 12-bit mixed sampling mismatch for {w}x{h} pat={pat:?}"
                );

                // Box upsampling smoke + bounds check
                let rs_box = jpeg_rs::decode_with_options(
                    &c_jpg,
                    &DecodeOptions {
                        fancy_upsampling: false,
                        ..DecodeOptions::default()
                    },
                )
                .unwrap();
                assert_eq!(rs_box.samples.as_u16().unwrap().len(), (w * h * 3) as usize);

                // 2. Rust -> C encode & bit-exact decode parity
                let rs_jpg = encode_u16(
                    &rgb12,
                    &EncodeConfig::new(w, h, ColorSpace::YCbCr)
                        .with_precision(12)
                        .with_mode(EncodingMode::ExtendedSequential)
                        .with_subsampling(sub)
                        .with_quality(90),
                )
                .unwrap();
                let rs_self = decode(&rs_jpg).unwrap();
                // SAFETY: `rs_jpg` is a valid 12-bit JPEG bitstream encoded by `jpeg-rs` for live `oracle`.
                let (_, _, _, c_from_rs) = unsafe { oracle.decode_12bit(&rs_jpg) };
                assert_eq!(
                    rs_self.samples.as_u16().unwrap(),
                    c_from_rs.as_slice(),
                    "Rust->C 12-bit mixed sampling mismatch for {w}x{h} pat={pat:?}"
                );
            }
        }
    }
}

#[test]
fn differential_round3_subsampled_grayscale_non_interleaved() {
    let Some(oracle) = LibJpegOracle::open() else {
        return;
    };
    let samplings = [(2u8, 1u8), (1, 2), (2, 2), (3, 1), (4, 2)];
    let dims = [(16u32, 16u32), (24, 24), (19, 25), (37, 29), (9, 17)];
    let restart_intervals = [0u16, 1, 3, 8];

    for &(hs, vs) in &samplings {
        let sub = Subsampling::Custom([(hs, vs), (1, 1), (1, 1), (1, 1)]);
        for &(w, h) in &dims {
            let wu = w as usize;
            let hu = h as usize;
            let gray8: Vec<u8> = (0..wu * hu)
                .map(|i| fold_u8((i % wu) * 13 + (i / wu) * 7 + 19))
                .collect();
            let gray12: Vec<u16> = (0..wu * hu)
                .map(|i| fold_12((i % wu) * 197 + (i / wu) * 89 + 300))
                .collect();

            for &ri in &restart_intervals {
                for &opt in &[false, true] {
                    // --- 8-bit C -> Rust (sequential + raw planar + restarts) ---
                    // SAFETY: `gray8` has `w * h` bytes matching `JCS_GRAYSCALE` (1 component) and `oracle` is live.
                    let c_jpg8 = unsafe {
                        c_encode_custom_8bit(
                            &oracle,
                            w,
                            h,
                            JCS_GRAYSCALE,
                            1,
                            85,
                            opt,
                            u32::from(ri),
                            &[(hs, vs)],
                            &gray8,
                        )
                    };
                    // SAFETY: `c_jpg8` is a complete 8-bit JPEG bitstream and `oracle` is live.
                    let (_, _, _, c_dec8) = unsafe { oracle.decode_8bit(&c_jpg8) };
                    let rs_dec8 = decode(&c_jpg8).unwrap();
                    assert_eq!(
                        rs_dec8.samples.as_u8().unwrap(),
                        c_dec8.as_slice(),
                        "8b C->Rust gray {w}x{h} {hs}x{vs} ri={ri} opt={opt}"
                    );
                    let rs_raw8 =
                        decode_raw_planar(&c_jpg8, None, &DecodeOptions::default()).unwrap();
                    assert_eq!(rs_raw8.plane_dims, vec![(wu, hu)]);
                    assert_eq!(rs_raw8.planes[0].as_u8().unwrap(), c_dec8.as_slice());

                    // --- 8-bit Rust -> C (Baseline + Progressive + encode_raw_planar_u8) ---
                    for &mode in &[EncodingMode::Baseline, EncodingMode::Progressive] {
                        let cfg8 = EncodeConfig::new(w, h, ColorSpace::Grayscale)
                            .with_subsampling(sub)
                            .with_mode(mode)
                            .with_restart_interval(ri)
                            .with_optimize_huffman(opt)
                            .with_quality(85);
                        let rs_jpg8 = encode_u8(&gray8, &cfg8).unwrap();
                        let rs_self8 = decode(&rs_jpg8).unwrap();
                        // SAFETY: `rs_jpg8` is a valid 8-bit JPEG bitstream encoded by `jpeg-rs` for live `oracle`.
                        let (_, _, _, c_from_rs8) = unsafe { oracle.decode_8bit(&rs_jpg8) };
                        assert_eq!(
                            rs_self8.samples.as_u8().unwrap(),
                            c_from_rs8.as_slice(),
                            "8b Rust->C gray {w}x{h} {hs}x{vs} {mode:?} ri={ri} opt={opt}"
                        );
                        assert!(psnr_u8(&gray8, &c_from_rs8) > 25.0);

                        let raw_jpg8 =
                            jpeg_rs::encode_raw_planar_u8(&[&gray8], &cfg8, None, TablesMode::BOTH)
                                .unwrap();
                        // SAFETY: `raw_jpg8` is a valid 8-bit JPEG bitstream encoded by `jpeg-rs` for live `oracle`.
                        let (_, _, _, c_from_raw8) = unsafe { oracle.decode_8bit(&raw_jpg8) };
                        assert_eq!(c_from_raw8, c_from_rs8);
                    }

                    // --- 12-bit C -> Rust & Rust -> C ---
                    // SAFETY: `gray12` has `w * h` `u16` samples matching `JCS_GRAYSCALE` (1 component) and `oracle` is live.
                    let c_jpg12 = unsafe {
                        c_encode_custom_12bit(
                            &oracle,
                            w,
                            h,
                            JCS_GRAYSCALE,
                            1,
                            90,
                            opt,
                            u32::from(ri),
                            &[(hs, vs)],
                            &gray12,
                        )
                    };
                    // SAFETY: `c_jpg12` is a complete 12-bit JPEG bitstream and `oracle` is live.
                    let (_, _, _, c_dec12) = unsafe { oracle.decode_12bit(&c_jpg12) };
                    let rs_dec12 = decode(&c_jpg12).unwrap();
                    assert_eq!(
                        rs_dec12.samples.as_u16().unwrap(),
                        c_dec12.as_slice(),
                        "12b C->Rust gray {w}x{h} {hs}x{vs} ri={ri} opt={opt}"
                    );
                    let rs_raw12 =
                        decode_raw_planar(&c_jpg12, None, &DecodeOptions::default()).unwrap();
                    assert_eq!(rs_raw12.plane_dims, vec![(wu, hu)]);
                    assert_eq!(rs_raw12.planes[0].as_u16().unwrap(), c_dec12.as_slice());

                    for &mode in &[EncodingMode::ExtendedSequential, EncodingMode::Progressive] {
                        let cfg12 = EncodeConfig::new(w, h, ColorSpace::Grayscale)
                            .with_precision(12)
                            .with_subsampling(sub)
                            .with_mode(mode)
                            .with_restart_interval(ri)
                            .with_optimize_huffman(opt)
                            .with_quality(90);
                        let rs_jpg12 = encode_u16(&gray12, &cfg12).unwrap();
                        let rs_self12 = decode(&rs_jpg12).unwrap();
                        // SAFETY: `rs_jpg12` is a valid 12-bit JPEG bitstream encoded by `jpeg-rs` for live `oracle`.
                        let (_, _, _, c_from_rs12) = unsafe { oracle.decode_12bit(&rs_jpg12) };
                        assert_eq!(
                            rs_self12.samples.as_u16().unwrap(),
                            c_from_rs12.as_slice(),
                            "12b Rust->C gray {w}x{h} {hs}x{vs} {mode:?} ri={ri} opt={opt}"
                        );

                        let raw_jpg12 = jpeg_rs::encode_raw_planar_u16(
                            &[&gray12],
                            &cfg12,
                            None,
                            TablesMode::BOTH,
                        )
                        .unwrap();
                        // SAFETY: `raw_jpg12` is a valid 12-bit JPEG bitstream encoded by `jpeg-rs` for live `oracle`.
                        let (_, _, _, c_from_raw12) = unsafe { oracle.decode_12bit(&raw_jpg12) };
                        assert_eq!(c_from_raw12, c_from_rs12);
                    }
                }
            }
        }
    }
}
