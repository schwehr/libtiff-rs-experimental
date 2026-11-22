// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential interoperability and performance parity tests against system
//! `libz.so.1` and `libdeflate.so.0`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use core::cell::Cell;
use core::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
use core::mem::size_of;
use core::ptr;
use std::alloc::{GlobalAlloc, Layout, System};
use std::time::Instant;

use deflate_rs::gzip::GzipHeader;
use deflate_rs::{
    DecoderFormat, Flush, LibdeflateCompressor, LibdeflateDecompressor, Strategy, StreamStatus,
    ZlibDecoder, ZlibEncoder, adler32, crc32, deflate_decompress, gzip_compress_with_header,
    gzip_decompress,
};
use diff_harness::{BugRegistry, DynError, DynLibrary, KnownDivergence};

std::thread_local! {
    static TRACK_ALLOC: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOC.with(|active| {
            if active.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOC.with(|a| a.set(true));
    let res = f();
    TRACK_ALLOC.with(|a| a.set(false));
    (res, ALLOC_COUNT.with(Cell::get))
}

const Z_PARTIAL_FLUSH: c_int = 1;
const Z_SYNC_FLUSH: c_int = 2;
const Z_FULL_FLUSH: c_int = 3;
const Z_FINISH: c_int = 4;
const Z_OK: c_int = 0;
const Z_STREAM_END: c_int = 1;
const Z_NEED_DICT: c_int = 2;
const Z_DEFLATED: c_int = 8;

type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnAdler32 = unsafe extern "C" fn(c_ulong, *const u8, c_uint) -> c_ulong;
type FnCrc32 = unsafe extern "C" fn(c_ulong, *const u8, c_uint) -> c_ulong;
type FnDeflateInit2 = unsafe extern "C" fn(
    *mut ZStream,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_char,
    c_int,
) -> c_int;
type FnDeflate = unsafe extern "C" fn(*mut ZStream, c_int) -> c_int;
type FnDeflateParams = unsafe extern "C" fn(*mut ZStream, c_int, c_int) -> c_int;
type FnDeflateEnd = unsafe extern "C" fn(*mut ZStream) -> c_int;
type FnInflateInit2 = unsafe extern "C" fn(*mut ZStream, c_int, *const c_char, c_int) -> c_int;
type FnInflate = unsafe extern "C" fn(*mut ZStream, c_int) -> c_int;
type FnInflateSetDict = unsafe extern "C" fn(*mut ZStream, *const u8, c_uint) -> c_int;
type FnInflateEnd = unsafe extern "C" fn(*mut ZStream) -> c_int;

type FnAllocComp = unsafe extern "C" fn(c_int) -> *mut c_void;
type FnFreeComp = unsafe extern "C" fn(*mut c_void);
type FnComp = unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut u8, usize) -> usize;
type FnAllocDecomp = unsafe extern "C" fn() -> *mut c_void;
type FnFreeDecomp = unsafe extern "C" fn(*mut c_void);
type FnDecompEx = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    usize,
    *mut u8,
    usize,
    *mut usize,
    *mut usize,
) -> c_int;

#[repr(C)]
struct ZStream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: Option<extern "C" fn(*mut c_void, c_uint, c_uint) -> *mut c_void>,
    zfree: Option<extern "C" fn(*mut c_void, *mut c_void)>,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

impl Default for ZStream {
    fn default() -> Self {
        Self {
            next_in: ptr::null(),
            avail_in: 0,
            total_in: 0,
            next_out: ptr::null_mut(),
            avail_out: 0,
            total_out: 0,
            msg: ptr::null(),
            state: ptr::null_mut(),
            zalloc: None,
            zfree: None,
            opaque: ptr::null_mut(),
            data_type: 0,
            adler: 0,
            reserved: 0,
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
            eprintln!("Skipping optional system {name} probe: {err}");
            None
        }
        Err(err) => panic!("system {name} must be installed: {err}"),
    }
}

fn open_system_zlib() -> Option<DynLibrary> {
    open_optional(
        DynLibrary::open_first(&[
            "/usr/lib/x86_64-linux-gnu/libz.so.1",
            "/usr/lib/aarch64-linux-gnu/libz.so.1",
            "libz.so.1",
            "libz.1.dylib",
            "zlib1.dll",
        ]),
        "libz",
    )
}

fn open_system_libdeflate() -> Option<DynLibrary> {
    open_optional(
        DynLibrary::open_first(&[
            "/usr/lib/x86_64-linux-gnu/libdeflate.so.0",
            "/usr/lib/aarch64-linux-gnu/libdeflate.so.0",
            "libdeflate.so.0",
            "libdeflate.0.dylib",
            "libdeflate.dll",
        ]),
        "libdeflate",
    )
}

fn make_tiff_raster_1mib() -> Vec<u8> {
    let mut out = vec![0u8; 1024 * 1024];
    for (idx, byte) in out.iter_mut().enumerate() {
        let y = idx / 1024;
        let x = idx % 1024;
        *byte = match (y / 128) % 4 {
            0 => ((x + y * 3) & 0xFF) as u8,
            1 => ((x / 16) * 19) as u8,
            2 => 0x7F,
            _ => {
                let mut v = (idx as u32).wrapping_mul(0x9E37_79B9);
                v ^= v >> 15;
                ((v >> 25) & 0x7F) as u8
            }
        };
    }
    out
}

#[test]
fn test_differential_against_system_zlib() {
    let Some(zlib) = open_system_zlib() else {
        return;
    };

    let zlib_version: FnVersion = *unsafe { zlib.symbol("zlibVersion").unwrap() };
    let c_adler32: FnAdler32 = *unsafe { zlib.symbol("adler32").unwrap() };
    let c_crc32: FnCrc32 = *unsafe { zlib.symbol("crc32").unwrap() };
    let c_deflate_init2: FnDeflateInit2 = *unsafe { zlib.symbol("deflateInit2_").unwrap() };
    let c_deflate: FnDeflate = *unsafe { zlib.symbol("deflate").unwrap() };
    let c_deflate_params: FnDeflateParams = *unsafe { zlib.symbol("deflateParams").unwrap() };
    let c_deflate_end: FnDeflateEnd = *unsafe { zlib.symbol("deflateEnd").unwrap() };
    let c_inflate_init2: FnInflateInit2 = *unsafe { zlib.symbol("inflateInit2_").unwrap() };
    let c_inflate: FnInflate = *unsafe { zlib.symbol("inflate").unwrap() };
    let c_inflate_set_dict: FnInflateSetDict =
        *unsafe { zlib.symbol("inflateSetDictionary").unwrap() };
    let c_inflate_end: FnInflateEnd = *unsafe { zlib.symbol("inflateEnd").unwrap() };

    let ver_ptr = unsafe { zlib_version() };
    let ver_cstr = unsafe { CStr::from_ptr(ver_ptr) };

    let c_zlib_decode = |input: &[u8], window_bits: c_int, dict: Option<&[u8]>| -> Vec<u8> {
        let mut strm = ZStream::default();
        assert_eq!(
            unsafe {
                c_inflate_init2(
                    &raw mut strm,
                    window_bits,
                    ver_ptr,
                    size_of::<ZStream>() as c_int,
                )
            },
            Z_OK
        );
        if let Some(d) = dict
            && window_bits < 0
        {
            assert_eq!(
                unsafe { c_inflate_set_dict(&raw mut strm, d.as_ptr(), d.len() as c_uint) },
                Z_OK
            );
        }
        let mut out = vec![0u8; 256 * 1024];
        strm.next_in = input.as_ptr();
        strm.avail_in = input.len() as c_uint;
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = out.len() as c_uint;
        loop {
            let rc = unsafe { c_inflate(&raw mut strm, Z_FINISH) };
            if rc == Z_STREAM_END {
                break;
            }
            if rc == Z_NEED_DICT {
                let d = dict.expect("dictionary required");
                assert_eq!(
                    unsafe { c_inflate_set_dict(&raw mut strm, d.as_ptr(), d.len() as c_uint) },
                    Z_OK
                );
                continue;
            }
            assert_eq!(
                rc,
                Z_OK,
                "zlib inflate failed ({})",
                ver_cstr.to_string_lossy()
            );
        }
        let total = strm.total_out as usize;
        assert_eq!(unsafe { c_inflate_end(&raw mut strm) }, Z_OK);
        out.truncate(total);
        out
    };

    let c_zlib_encode =
        |input: &[u8], level: c_int, window_bits: c_int, strategy: c_int| -> Vec<u8> {
            let mut strm = ZStream::default();
            assert_eq!(
                unsafe {
                    c_deflate_init2(
                        &raw mut strm,
                        level,
                        Z_DEFLATED,
                        window_bits,
                        8,
                        strategy,
                        ver_ptr,
                        size_of::<ZStream>() as c_int,
                    )
                },
                Z_OK
            );
            let mut out = vec![0u8; input.len() + 4096];
            strm.next_in = input.as_ptr();
            strm.avail_in = input.len() as c_uint;
            strm.next_out = out.as_mut_ptr();
            strm.avail_out = out.len() as c_uint;
            assert_eq!(unsafe { c_deflate(&raw mut strm, Z_FINISH) }, Z_STREAM_END);
            let total = strm.total_out as usize;
            assert_eq!(unsafe { c_deflate_end(&raw mut strm) }, Z_OK);
            out.truncate(total);
            out
        };

    // Checksums across lengths 0..=4099.
    for len in [0usize, 1, 15, 16, 31, 32, 63, 255, 1024, 4099] {
        let buf: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let c_a = unsafe { c_adler32(1, buf.as_ptr(), buf.len() as c_uint) } as u32;
        let c_c = unsafe { c_crc32(0, buf.as_ptr(), buf.len() as c_uint) } as u32;
        assert_eq!(adler32(1, &buf), c_a);
        assert_eq!(crc32(0, &buf), c_c);
    }

    let patterns: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![42],
        b"Hello, libtiff-rs DEFLATE/zlib/gzip parity test!".to_vec(),
        vec![0x55; 10_000],
        make_tiff_raster_1mib()[..65_536].to_vec(),
    ];

    for data in &patterns {
        for level in [-1, 0, 1, 4, 6, 9] {
            for (strat, c_strat) in [
                (Strategy::Default, 0),
                (Strategy::Filtered, 1),
                (Strategy::HuffmanOnly, 2),
                (Strategy::Rle, 3),
                (Strategy::Fixed, 4),
            ] {
                // Rust -> C zlib, raw, gzip.
                let mut r_zl = ZlibEncoder::with_strategy(level, strat).unwrap();
                let r_zl_bytes = r_zl.compress_to_vec(data).unwrap();
                assert_eq!(c_zlib_decode(&r_zl_bytes, 15, None), *data);

                let mut r_raw =
                    ZlibEncoder::with_options(level, deflate_rs::WrapperFormat::Raw, 15, strat)
                        .unwrap();
                let r_raw_bytes = r_raw.compress_to_vec(data).unwrap();
                assert_eq!(c_zlib_decode(&r_raw_bytes, -15, None), *data);

                let mut r_gz =
                    ZlibEncoder::with_options(level, deflate_rs::WrapperFormat::Gzip, 15, strat)
                        .unwrap();
                let r_gz_bytes = r_gz.compress_to_vec(data).unwrap();
                assert_eq!(c_zlib_decode(&r_gz_bytes, 16 + 15, None), *data);

                // C -> Rust zlib, raw, gzip.
                let c_zl_bytes = c_zlib_encode(data, level, 15, c_strat);
                assert_eq!(deflate_rs::zlib_decompress(&c_zl_bytes).unwrap(), *data);

                let c_raw_bytes = c_zlib_encode(data, level, -15, c_strat);
                assert_eq!(deflate_rs::deflate_decompress(&c_raw_bytes).unwrap(), *data);

                let c_gz_bytes = c_zlib_encode(data, level, 16 + 15, c_strat);
                assert_eq!(deflate_rs::gzip_decompress(&c_gz_bytes).unwrap(), *data);
            }
        }
    }

    // Dynamic deflateParams parity (Rust -> C and C -> Rust).
    let mut r_dyn = ZlibEncoder::new(1).unwrap();
    let mut r_stream = Vec::new();
    let mut scratch = vec![0u8; 65536];
    let seg1 = b"First segment compressed at level 1 default strategy! ".repeat(50);
    let seg2 = b"Second segment switched via deflateParams to level 0 stored!".repeat(40);
    let seg3 = b"Third segment switched to level 9 RLE! ZZZZZZZZZZZZZZZZZZZ".repeat(40);
    let p = r_dyn.compress(&seg1, &mut scratch, Flush::Block).unwrap();
    r_stream.extend_from_slice(&scratch[..p.produced]);
    let p = r_dyn
        .deflate_params(0, Strategy::Default, &mut scratch)
        .unwrap();
    r_stream.extend_from_slice(&scratch[..p.produced]);
    let p = r_dyn.compress(&seg2, &mut scratch, Flush::Block).unwrap();
    r_stream.extend_from_slice(&scratch[..p.produced]);
    let p = r_dyn
        .deflate_params(9, Strategy::Rle, &mut scratch)
        .unwrap();
    r_stream.extend_from_slice(&scratch[..p.produced]);
    let p = r_dyn.compress(&seg3, &mut scratch, Flush::Finish).unwrap();
    assert_eq!(p.status, StreamStatus::StreamEnd);
    r_stream.extend_from_slice(&scratch[..p.produced]);

    let mut expected_concat = Vec::new();
    expected_concat.extend_from_slice(&seg1);
    expected_concat.extend_from_slice(&seg2);
    expected_concat.extend_from_slice(&seg3);
    assert_eq!(c_zlib_decode(&r_stream, 15, None), expected_concat);

    // C deflateParams + Partial/Sync/Full flushes -> Rust ZlibDecoder.
    let mut c_strm = ZStream::default();
    assert_eq!(
        unsafe {
            c_deflate_init2(
                &raw mut c_strm,
                1,
                Z_DEFLATED,
                15,
                8,
                0,
                ver_ptr,
                size_of::<ZStream>() as c_int,
            )
        },
        Z_OK
    );
    let mut c_out = vec![0u8; 65536];
    c_strm.next_out = c_out.as_mut_ptr();
    c_strm.avail_out = c_out.len() as c_uint;
    c_strm.next_in = seg1.as_ptr();
    c_strm.avail_in = seg1.len() as c_uint;
    assert_eq!(unsafe { c_deflate(&raw mut c_strm, Z_PARTIAL_FLUSH) }, Z_OK);
    assert_eq!(unsafe { c_deflate_params(&raw mut c_strm, 0, 0) }, Z_OK);
    c_strm.next_in = seg2.as_ptr();
    c_strm.avail_in = seg2.len() as c_uint;
    assert_eq!(unsafe { c_deflate(&raw mut c_strm, Z_SYNC_FLUSH) }, Z_OK);
    assert_eq!(unsafe { c_deflate_params(&raw mut c_strm, 9, 3) }, Z_OK);
    c_strm.next_in = seg3.as_ptr();
    c_strm.avail_in = seg3.len() as c_uint;
    assert_eq!(unsafe { c_deflate(&raw mut c_strm, Z_FULL_FLUSH) }, Z_OK);
    c_strm.next_in = ptr::null();
    c_strm.avail_in = 0;
    assert_eq!(
        unsafe { c_deflate(&raw mut c_strm, Z_FINISH) },
        Z_STREAM_END
    );
    let c_len = c_strm.total_out as usize;
    assert_eq!(unsafe { c_deflate_end(&raw mut c_strm) }, Z_OK);
    assert_eq!(
        deflate_rs::zlib_decompress(&c_out[..c_len]).unwrap(),
        expected_concat
    );

    // Preset dictionary Rust -> C zlib.
    let dict = b"shared TIFF preset dictionary 0123456789abcdef";
    let mut d_enc = ZlibEncoder::new(6).unwrap();
    d_enc.set_dictionary(dict).unwrap();
    let d_bytes = d_enc
        .compress_to_vec(b"shared TIFF preset dictionary payload")
        .unwrap();
    assert_eq!(
        c_zlib_decode(&d_bytes, 15, Some(dict)),
        b"shared TIFF preset dictionary payload"
    );

    // 1 MiB raster benchmark comparing Rust ZlibEncoder vs C libz at levels 1, 6, 9.
    let raster = make_tiff_raster_1mib();
    for level in [1, 6, 9] {
        let mut r_enc = ZlibEncoder::new(level).unwrap();
        let mut r_dec = deflate_rs::ZlibDecoder::new();
        let mut r_out = vec![0u8; r_enc.compress_bound(raster.len())];
        let mut dec_out = vec![0u8; raster.len()];

        // Warm up ZlibEncoder writer buffer, then time steady-state.
        let _ = r_enc.compress(&raster, &mut r_out, Flush::Finish).unwrap();
        r_enc.reset();

        let t_r_enc = Instant::now();
        let p_e = r_enc.compress(&raster, &mut r_out, Flush::Finish).unwrap();
        let r_enc_ms = t_r_enc.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(p_e.status, StreamStatus::StreamEnd);

        let t_c_enc = Instant::now();
        let c_bytes = c_zlib_encode(&raster, level, 15, 0);
        let c_enc_ms = t_c_enc.elapsed().as_secs_f64() * 1000.0;

        let t_r_dec = Instant::now();
        let p_d = r_dec
            .decompress(&r_out[..p_e.produced], &mut dec_out)
            .unwrap();
        let r_dec_ms = t_r_dec.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(p_d.status, StreamStatus::StreamEnd);
        assert_eq!(p_d.produced, raster.len());

        let t_c_dec = Instant::now();
        let mut dec_strm = ZStream::default();
        assert_eq!(
            unsafe {
                c_inflate_init2(
                    &raw mut dec_strm,
                    15,
                    ver_ptr,
                    size_of::<ZStream>() as c_int,
                )
            },
            Z_OK
        );
        dec_strm.next_in = c_bytes.as_ptr();
        dec_strm.avail_in = c_bytes.len() as c_uint;
        dec_strm.next_out = dec_out.as_mut_ptr();
        dec_strm.avail_out = dec_out.len() as c_uint;
        assert_eq!(
            unsafe { c_inflate(&raw mut dec_strm, Z_FINISH) },
            Z_STREAM_END
        );
        assert_eq!(unsafe { c_inflate_end(&raw mut dec_strm) }, Z_OK);
        let c_dec_ms = t_c_dec.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "BENCH ZLIB 1MiB L{level}: rust_size={}B c_size={}B | enc rust={r_enc_ms:.2}ms c={c_enc_ms:.2}ms | dec rust={r_dec_ms:.2}ms c={c_dec_ms:.2}ms",
            p_e.produced,
            c_bytes.len(),
        );
    }
}

#[test]
fn test_differential_and_benchmark_against_system_libdeflate() {
    let Some(ld) = open_system_libdeflate() else {
        return;
    };

    let alloc_comp: FnAllocComp = *unsafe { ld.symbol("libdeflate_alloc_compressor").unwrap() };
    let free_comp: FnFreeComp = *unsafe { ld.symbol("libdeflate_free_compressor").unwrap() };
    let c_def_comp: FnComp = *unsafe { ld.symbol("libdeflate_deflate_compress").unwrap() };
    let c_zl_comp: FnComp = *unsafe { ld.symbol("libdeflate_zlib_compress").unwrap() };
    let c_gz_comp: FnComp = *unsafe { ld.symbol("libdeflate_gzip_compress").unwrap() };
    let alloc_decomp: FnAllocDecomp =
        *unsafe { ld.symbol("libdeflate_alloc_decompressor").unwrap() };
    let free_decomp: FnFreeDecomp = *unsafe { ld.symbol("libdeflate_free_decompressor").unwrap() };
    let c_def_decomp: FnDecompEx =
        *unsafe { ld.symbol("libdeflate_deflate_decompress_ex").unwrap() };
    let c_zl_decomp: FnDecompEx = *unsafe { ld.symbol("libdeflate_zlib_decompress_ex").unwrap() };
    let c_gz_decomp: FnDecompEx = *unsafe { ld.symbol("libdeflate_gzip_decompress_ex").unwrap() };

    let raster = make_tiff_raster_1mib();
    let sample = &raster[..128 * 1024];

    let c_dec = unsafe { alloc_decomp() };
    assert!(!c_dec.is_null());
    let mut r_dec = LibdeflateDecompressor::new();

    for level in [0, 1, 4, 6, 9, 12] {
        let c_comp = unsafe { alloc_comp(level) };
        assert!(!c_comp.is_null());
        let mut r_comp = LibdeflateCompressor::new(level).unwrap();

        let mut r_buf = vec![0u8; sample.len() + 1024];
        let mut c_buf = vec![0u8; sample.len() + 1024];
        let mut out = vec![0u8; sample.len()];

        // Raw DEFLATE both ways.
        let r_len = r_comp.deflate_compress(sample, &mut r_buf).unwrap();
        let mut actual_in = 0usize;
        let mut actual_out = 0usize;
        let rc = unsafe {
            c_def_decomp(
                c_dec,
                r_buf.as_ptr(),
                r_len,
                out.as_mut_ptr(),
                out.len(),
                &raw mut actual_in,
                &raw mut actual_out,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(actual_in, r_len);
        assert_eq!(actual_out, sample.len());
        assert_eq!(out, sample);

        let c_len = unsafe {
            c_def_comp(
                c_comp,
                sample.as_ptr(),
                sample.len(),
                c_buf.as_mut_ptr(),
                c_buf.len(),
            )
        };
        assert!(c_len > 0);
        let res = r_dec
            .deflate_decompress_ex(&c_buf[..c_len], &mut out)
            .unwrap();
        assert_eq!(res.bytes_read, c_len);
        assert_eq!(res.bytes_written, sample.len());
        assert_eq!(out, sample);

        // Zlib both ways.
        let r_zlen = r_comp.zlib_compress(sample, &mut r_buf).unwrap();
        let rc_z = unsafe {
            c_zl_decomp(
                c_dec,
                r_buf.as_ptr(),
                r_zlen,
                out.as_mut_ptr(),
                out.len(),
                &raw mut actual_in,
                &raw mut actual_out,
            )
        };
        assert_eq!(rc_z, 0);
        assert_eq!(actual_in, r_zlen);
        assert_eq!(out, sample);

        let c_zlen = unsafe {
            c_zl_comp(
                c_comp,
                sample.as_ptr(),
                sample.len(),
                c_buf.as_mut_ptr(),
                c_buf.len(),
            )
        };
        assert!(c_zlen > 0);
        let res_z = r_dec
            .zlib_decompress_ex(&c_buf[..c_zlen], &mut out)
            .unwrap();
        assert_eq!(res_z.bytes_read, c_zlen);
        assert_eq!(out, sample);

        // Gzip both ways.
        let r_glen = r_comp.gzip_compress(sample, &mut r_buf).unwrap();
        let rc_g = unsafe {
            c_gz_decomp(
                c_dec,
                r_buf.as_ptr(),
                r_glen,
                out.as_mut_ptr(),
                out.len(),
                &raw mut actual_in,
                &raw mut actual_out,
            )
        };
        assert_eq!(rc_g, 0);
        assert_eq!(actual_in, r_glen);
        assert_eq!(out, sample);

        let c_glen = unsafe {
            c_gz_comp(
                c_comp,
                sample.as_ptr(),
                sample.len(),
                c_buf.as_mut_ptr(),
                c_buf.len(),
            )
        };
        assert!(c_glen > 0);
        let res_g = r_dec
            .gzip_decompress_ex(&c_buf[..c_glen], &mut out)
            .unwrap();
        assert_eq!(res_g.bytes_read, c_glen);
        assert_eq!(out, sample);

        unsafe { free_comp(c_comp) };
    }

    // 1 MiB raster benchmark summary at levels 1, 6, 9 (C libdeflate vs Rust Libdeflate).
    for level in [1, 6, 9] {
        let c_comp = unsafe { alloc_comp(level) };
        let mut r_comp = LibdeflateCompressor::new(level).unwrap();
        let mut r_out = vec![0u8; r_comp.zlib_compress_bound(raster.len())];
        let mut c_out = vec![0u8; r_out.len()];
        let mut dec_out = vec![0u8; raster.len()];

        // Warm up reusable compressor/decompressor buffers, then verify zero steady-state allocations.
        let _ = r_comp.zlib_compress(&raster, &mut r_out).unwrap();
        let (r_len_res, enc_allocs) = count_allocs(|| r_comp.zlib_compress(&raster, &mut r_out));
        let r_len = r_len_res.unwrap();
        assert_eq!(
            enc_allocs, 0,
            "expected zero steady-state encode allocations"
        );

        let t_r_enc = Instant::now();
        let r_len2 = r_comp.zlib_compress(&raster, &mut r_out).unwrap();
        let r_enc_ms = t_r_enc.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(r_len, r_len2);

        let t_c_enc = Instant::now();
        let c_len = unsafe {
            c_zl_comp(
                c_comp,
                raster.as_ptr(),
                raster.len(),
                c_out.as_mut_ptr(),
                c_out.len(),
            )
        };
        let c_enc_ms = t_c_enc.elapsed().as_secs_f64() * 1000.0;

        let (r_dec_res, dec_allocs) =
            count_allocs(|| r_dec.zlib_decompress(&r_out[..r_len], &mut dec_out));
        assert_eq!(r_dec_res.unwrap(), raster.len());
        assert_eq!(
            dec_allocs, 0,
            "expected zero steady-state decode allocations"
        );

        let t_r_dec = Instant::now();
        let r_dec_n = r_dec
            .zlib_decompress(&r_out[..r_len], &mut dec_out)
            .unwrap();
        let r_dec_ms = t_r_dec.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(r_dec_n, raster.len());

        let t_c_dec = Instant::now();
        let rc_c = unsafe {
            c_zl_decomp(
                c_dec,
                c_out.as_ptr(),
                c_len,
                dec_out.as_mut_ptr(),
                dec_out.len(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        let c_dec_ms = t_c_dec.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rc_c, 0);

        eprintln!(
            "BENCH 1MiB L{level}: rust_size={r_len}B c_size={c_len}B | enc rust={r_enc_ms:.2}ms c={c_enc_ms:.2}ms | dec rust={r_dec_ms:.2}ms c={c_dec_ms:.2}ms"
        );
        unsafe { free_comp(c_comp) };
    }

    unsafe { free_decomp(c_dec) };
}

#[test]
fn verify_bug_codec_003_libdeflate_fixed_huffman_286_287_and_fhcrc() {
    let Some(ld) = open_system_libdeflate() else {
        return;
    };
    let Some(zlib) = open_system_zlib() else {
        return;
    };

    let alloc_decomp: FnAllocDecomp =
        *unsafe { ld.symbol("libdeflate_alloc_decompressor").unwrap() };
    let free_decomp: FnFreeDecomp = *unsafe { ld.symbol("libdeflate_free_decompressor").unwrap() };
    let c_def_decomp: FnDecompEx =
        *unsafe { ld.symbol("libdeflate_deflate_decompress_ex").unwrap() };
    let c_gz_decomp: FnDecompEx = *unsafe { ld.symbol("libdeflate_gzip_decompress_ex").unwrap() };

    let zlib_version: FnVersion = *unsafe { zlib.symbol("zlibVersion").unwrap() };
    let c_inflate_init2: FnInflateInit2 = *unsafe { zlib.symbol("inflateInit2_").unwrap() };
    let c_inflate: FnInflate = *unsafe { zlib.symbol("inflate").unwrap() };
    let c_inflate_end: FnInflateEnd = *unsafe { zlib.symbol("inflateEnd").unwrap() };
    let ver_ptr = unsafe { zlib_version() };

    let c_zlib_try_inflate = |input: &[u8], window_bits: c_int| -> c_int {
        let mut strm = ZStream::default();
        assert_eq!(
            unsafe {
                c_inflate_init2(
                    &raw mut strm,
                    window_bits,
                    ver_ptr,
                    size_of::<ZStream>() as c_int,
                )
            },
            Z_OK
        );
        let mut out = vec![0u8; 4096];
        strm.next_in = input.as_ptr();
        strm.avail_in = input.len() as c_uint;
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = out.len() as c_uint;
        let rc = unsafe { c_inflate(&raw mut strm, Z_FINISH) };
        let _ = unsafe { c_inflate_end(&raw mut strm) };
        rc
    };

    let ws_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let registry = BugRegistry::load_from_workspace(ws_root).unwrap();

    let c_dec = unsafe { alloc_decomp() };
    assert!(!c_dec.is_null());
    let mut r_dec = LibdeflateDecompressor::new();
    let mut out = vec![0u8; 4096];

    // 1. RFC 1951 section 3.2.6 illegal fixed-Huffman length symbols 286 and 287.
    for raw_payload in [
        [0x4Bu8, 0x1C, 0x03, 0x00],
        [0x73u8, 0x1C, 0x03, 0x00], // 'A' + sym 286 + dist 1 + EOB
        [0x73u8, 0x1C, 0x07, 0x00], // 'A' + sym 287 + dist 1 + EOB
    ] {
        let mut actual_in = 0usize;
        let mut actual_out = 0usize;
        let c_ld_rc = unsafe {
            c_def_decomp(
                c_dec,
                raw_payload.as_ptr(),
                raw_payload.len(),
                out.as_mut_ptr(),
                out.len(),
                &raw mut actual_in,
                &raw mut actual_out,
            )
        };
        assert_eq!(c_ld_rc, 0, "libdeflate.so.0 expected to accept sym 286/287");
        assert_eq!(c_zlib_try_inflate(&raw_payload, -15), -3); // Z_DATA_ERROR

        let rust_ld_ok = r_dec.deflate_decompress_ex(&raw_payload, &mut out).is_ok();
        let rust_raw_ok = deflate_decompress(&raw_payload).is_ok();
        assert!(!rust_ld_ok);
        assert!(!rust_raw_ok);

        let div = KnownDivergence {
            bug_id: "BUG-CODEC-003",
            summary: "libdeflate.so.0 accepts RFC 1951 illegal fixed-Huffman codes 286/287 while deflate-rs and zlib reject them",
        };
        registry
            .assert_or_divergent(&rust_ld_ok, &(c_ld_rc == 0), Some(&div))
            .unwrap();
    }

    // 2. RFC 1952 gzip FHCRC verification: corrupt FHCRC byte (offset 10 in minimal 12-byte header).
    let mut gz_bad_fhcrc = gzip_compress_with_header(
        b"hello fhcrc",
        6,
        &GzipHeader {
            hcrc: true,
            ..GzipHeader::default()
        },
    )
    .unwrap();
    gz_bad_fhcrc[10] ^= 0xFF;

    let mut actual_in = 0usize;
    let mut actual_out = 0usize;
    let c_ld_gz_rc = unsafe {
        c_gz_decomp(
            c_dec,
            gz_bad_fhcrc.as_ptr(),
            gz_bad_fhcrc.len(),
            out.as_mut_ptr(),
            out.len(),
            &raw mut actual_in,
            &raw mut actual_out,
        )
    };
    assert_eq!(
        c_ld_gz_rc, 0,
        "libdeflate.so.0 expected to skip gzip FHCRC check"
    );
    assert_eq!(c_zlib_try_inflate(&gz_bad_fhcrc, 16 + 15), -3); // Z_DATA_ERROR

    let rust_ld_gz_ok = r_dec.gzip_decompress_ex(&gz_bad_fhcrc, &mut out).is_ok();
    let rust_gz_ok = gzip_decompress(&gz_bad_fhcrc).is_ok();
    let rust_stream_gz_ok = ZlibDecoder::new_gzip()
        .unwrap()
        .decompress_to_vec(&gz_bad_fhcrc)
        .is_ok();
    let rust_auto_gz_ok = ZlibDecoder::with_options(DecoderFormat::Auto, 15)
        .unwrap()
        .decompress_to_vec(&gz_bad_fhcrc)
        .is_ok();
    assert!(!rust_ld_gz_ok);
    assert!(!rust_gz_ok);
    assert!(!rust_stream_gz_ok);
    assert!(!rust_auto_gz_ok);

    let div_fhcrc = KnownDivergence {
        bug_id: "BUG-CODEC-003",
        summary: "libdeflate.so.0 ignores corrupted gzip FHCRC while deflate-rs and zlib reject it",
    };
    registry
        .assert_or_divergent(&rust_ld_gz_ok, &(c_ld_gz_rc == 0), Some(&div_fhcrc))
        .unwrap();

    unsafe { free_decomp(c_dec) };
}

#[test]
fn test_round2_multimegabyte_all_levels_oracle() {
    let Some(zlib) = open_system_zlib() else {
        return;
    };
    let Some(ld) = open_system_libdeflate() else {
        return;
    };

    let zlib_version: FnVersion = *unsafe { zlib.symbol("zlibVersion").unwrap() };
    let c_inflate_init2: FnInflateInit2 = *unsafe { zlib.symbol("inflateInit2_").unwrap() };
    let c_inflate: FnInflate = *unsafe { zlib.symbol("inflate").unwrap() };
    let c_inflate_end: FnInflateEnd = *unsafe { zlib.symbol("inflateEnd").unwrap() };
    let ver_ptr = unsafe { zlib_version() };

    let alloc_comp: FnAllocComp = *unsafe { ld.symbol("libdeflate_alloc_compressor").unwrap() };
    let free_comp: FnFreeComp = *unsafe { ld.symbol("libdeflate_free_compressor").unwrap() };
    let c_zl_comp: FnComp = *unsafe { ld.symbol("libdeflate_zlib_compress").unwrap() };
    let alloc_decomp: FnAllocDecomp =
        *unsafe { ld.symbol("libdeflate_alloc_decompressor").unwrap() };
    let free_decomp: FnFreeDecomp = *unsafe { ld.symbol("libdeflate_free_decompressor").unwrap() };
    let c_zl_decomp: FnDecompEx = *unsafe { ld.symbol("libdeflate_zlib_decompress_ex").unwrap() };

    let c_zlib_check = |compressed: &[u8], expected: &[u8]| {
        let mut strm = ZStream::default();
        assert_eq!(
            unsafe { c_inflate_init2(&raw mut strm, 15, ver_ptr, size_of::<ZStream>() as c_int) },
            Z_OK
        );
        let mut out = vec![0u8; expected.len() + 64];
        strm.next_in = compressed.as_ptr();
        strm.avail_in = compressed.len() as c_uint;
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = out.len() as c_uint;
        let rc = unsafe { c_inflate(&raw mut strm, Z_FINISH) };
        assert_eq!(rc, Z_STREAM_END, "zlib inflate rc={rc}");
        let got = strm.total_out as usize;
        assert_eq!(unsafe { c_inflate_end(&raw mut strm) }, Z_OK);
        assert_eq!(got, expected.len());
        assert_eq!(&out[..got], expected);
    };

    // >2 MiB multi-megabyte inputs crossing `rebase_bt()` (`base_w` wrap at `2 MiB`).
    let mut waves_2m = vec![0u8; 2_300_000];
    let mut xs = 0xCAFE_BABE_1234_5679u64;
    for (i, b) in waves_2m.iter_mut().enumerate() {
        xs = xs.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = if i % 997 == 0 {
            ((xs >> 56) & 0x0F) as u8
        } else if i % 43 == 0 {
            1
        } else if i % 67 == 0 {
            0xFF
        } else {
            0
        };
    }

    let mut art_2m = vec![0u8; 2_250_000];
    for (i, b) in art_2m.iter_mut().enumerate() {
        xs = xs.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = if (i / 96) % 5 == 0 {
            ((i % 3) as u8) * 17
        } else if i % 19 == 0 {
            ((xs >> 56) & 0x1F) as u8
        } else {
            0
        };
    }

    let mut f32_2m = vec![0u8; 2_200_000];
    for (i, b) in f32_2m.iter_mut().enumerate() {
        xs = xs.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = match i % 4 {
            0 => 0x3F + ((i / 1024) & 3) as u8,
            1 => ((i / 4) & 0x07) as u8,
            2 => 0,
            _ => (xs >> 56) as u8,
        };
    }

    let mut rand_2m = vec![0u8; 2_097_152];
    for b in &mut rand_2m {
        xs = xs.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = (xs >> 56) as u8;
    }

    let c_dec = unsafe { alloc_decomp() };
    assert!(!c_dec.is_null());
    let mut r_dec = LibdeflateDecompressor::new();

    for (name, data) in [
        ("waves_2m", &waves_2m),
        ("art_2m", &art_2m),
        ("f32_2m", &f32_2m),
    ] {
        let mut r_buf = vec![0u8; LibdeflateCompressor::zlib_bound(data.len())];
        let mut c_out = vec![0u8; data.len() + 64];
        let mut r_out = vec![0u8; data.len()];
        for level in 0..=12 {
            let mut r_comp = LibdeflateCompressor::new(level).unwrap();
            let r_len = r_comp.zlib_compress(data, &mut r_buf).unwrap();

            let mut actual_in = 0usize;
            let mut actual_out = 0usize;
            let rc = unsafe {
                c_zl_decomp(
                    c_dec,
                    r_buf.as_ptr(),
                    r_len,
                    c_out.as_mut_ptr(),
                    data.len(),
                    &raw mut actual_in,
                    &raw mut actual_out,
                )
            };
            assert_eq!(rc, 0, "libdeflate decode failed on {name} level {level}");
            assert_eq!(actual_in, r_len);
            assert_eq!(actual_out, data.len());
            assert_eq!(&c_out[..data.len()], data.as_slice());

            c_zlib_check(&r_buf[..r_len], data);
            assert_eq!(deflate_rs::zlib_decompress(&r_buf[..r_len]).unwrap(), *data);
            assert_eq!(
                r_dec.zlib_decompress(&r_buf[..r_len], &mut r_out).unwrap(),
                data.len()
            );
            assert_eq!(r_out, *data);

            if name == "waves_2m" && matches!(level, 6 | 9 | 12) {
                let cc = unsafe { alloc_comp(level) };
                let mut cb = vec![0u8; r_buf.len()];
                let c_len =
                    unsafe { c_zl_comp(cc, data.as_ptr(), data.len(), cb.as_mut_ptr(), cb.len()) };
                unsafe { free_comp(cc) };
                assert!(
                    r_len * 100 <= c_len * 108,
                    "{name} level {level} size bloat: rust={r_len} c={c_len}"
                );
            }
        }
    }

    // Incompressible `rand_2m` early detection at levels 6, 9, 12 (minimal stored expansion).
    let mut r_buf = vec![0u8; LibdeflateCompressor::zlib_bound(rand_2m.len())];
    for level in [1, 6, 9, 12] {
        let mut r_comp = LibdeflateCompressor::new(level).unwrap();
        let r_len = r_comp.zlib_compress(&rand_2m, &mut r_buf).unwrap();
        assert!(
            r_len <= rand_2m.len() + 1024,
            "rand_2m L{level} expanded unexpectedly: {r_len}"
        );
        c_zlib_check(&r_buf[..r_len], &rand_2m);
    }

    unsafe { free_decomp(c_dec) };
}
