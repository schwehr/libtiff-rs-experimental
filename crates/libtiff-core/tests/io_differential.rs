// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential parity tests comparing `s1-t08-io` header serialization,
//! open error behavior, byte-order flags, and checked arithmetic against system
//! `/usr/lib/x86_64-linux-gnu/libtiff.so.6`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::ffi::{CStr, c_char, c_int, c_void};
use std::ffi::CString;
use std::sync::Mutex;

use diff_harness::DynLibrary;
use libtiff_core::{
    ByteOrder, CustomIo, FaultTrigger, FaultyIo, FileIo, HeaderKind, MemIo, TiffHeader, TiffIo,
    add_ssize, add64, cast_u64_to_isize, cast_u64_to_u32, clamp_f64_to_u32, compute_bit_offset,
    compute_row_offset, compute_row_size64, multiply_ssize, multiply32, multiply64,
};

const LIBTIFF_PATH: &str = "/usr/lib/x86_64-linux-gnu/libtiff.so.6";

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffReadWriteProc = unsafe extern "C" fn(*mut c_void, *mut c_void, isize) -> isize;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffSeekProc = unsafe extern "C" fn(*mut c_void, u64, c_int) -> u64;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffCloseProc = unsafe extern "C" fn(*mut c_void) -> c_int;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffSizeProc = unsafe extern "C" fn(*mut c_void) -> u64;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffMapFileProc = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut u64) -> c_int;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffUnmapFileProc = unsafe extern "C" fn(*mut c_void, *mut c_void, u64);
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffErrorHandlerExtR = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_char,
    *const c_char,
    *mut c_void,
) -> c_int;

struct ClientStream {
    io: Box<dyn TiffIo>,
    pos: u64,
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn rust_read_proc(handle: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    if handle.is_null() || size < 0 {
        return -1;
    }
    if size == 0 {
        return 0;
    }
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let state = unsafe { &mut *handle.cast::<ClientStream>() };
    let Ok(total_len) = state.io.len() else {
        return -1;
    };
    if state.pos >= total_len {
        return 0;
    }
    let want = (size as u64).min(total_len - state.pos) as usize;
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let dst = unsafe { core::slice::from_raw_parts_mut(buf.cast::<u8>(), want) };
    if state.io.read_at(state.pos, dst).is_err() {
        return -1;
    }
    state.pos += want as u64;
    want as isize
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn rust_write_proc(handle: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    if handle.is_null() || size < 0 {
        return -1;
    }
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let state = unsafe { &mut *handle.cast::<ClientStream>() };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let src = unsafe { core::slice::from_raw_parts(buf.cast::<u8>(), size as usize) };
    if state.io.write_at(state.pos, src).is_err() {
        return -1;
    }
    state.pos += src.len() as u64;
    size
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn rust_seek_proc(handle: *mut c_void, offset: u64, whence: c_int) -> u64 {
    if handle.is_null() {
        return u64::MAX;
    }
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let state = unsafe { &mut *handle.cast::<ClientStream>() };
    let base: i128 = match whence {
        0 => 0,                                       // SEEK_SET
        1 => i128::from(state.pos),                   // SEEK_CUR
        2 => i128::from(state.io.len().unwrap_or(0)), // SEEK_END
        _ => return u64::MAX,
    };
    let next = base + i128::from(offset.cast_signed());
    let Ok(new_pos) = u64::try_from(next) else {
        return u64::MAX;
    };
    state.pos = new_pos;
    new_pos
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn rust_close_proc(_handle: *mut c_void) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn rust_size_proc(handle: *mut c_void) -> u64 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let state = unsafe { &*handle.cast::<ClientStream>() };
    state.io.len().unwrap_or(0)
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn rust_map_proc(
    _handle: *mut c_void,
    _base: *mut *mut c_void,
    _size: *mut u64,
) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn rust_unmap_proc(_handle: *mut c_void, _base: *mut c_void, _size: u64) {}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn capture_err_handler(
    _tif: *mut c_void,
    user_data: *mut c_void,
    _module: *const c_char,
    fmt: *const c_char,
    _ap: *mut c_void,
) -> c_int {
    if !user_data.is_null() && !fmt.is_null() {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let log = unsafe { &*user_data.cast::<Mutex<Vec<String>>>() };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let fmt_str = unsafe { CStr::from_ptr(fmt) }
            .to_string_lossy()
            .into_owned();
        if let Ok(mut guard) = log.lock() {
            guard.push(fmt_str);
        }
    }
    1
}

struct OpenedTiff {
    tif: *mut c_void,
    stream: Option<Box<ClientStream>>,
    _errs: Box<Mutex<Vec<String>>>,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    close: unsafe extern "C" fn(*mut c_void),
}

impl OpenedTiff {
    fn close_and_into_io(mut self) -> Box<dyn TiffIo> {
        if !self.tif.is_null() {
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (self.close)(self.tif) };
            self.tif = core::ptr::null_mut();
        }
        self.stream.take().unwrap().io
    }
}

impl Drop for OpenedTiff {
    fn drop(&mut self) {
        if !self.tif.is_null() {
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (self.close)(self.tif) };
            self.tif = core::ptr::null_mut();
        }
    }
}

struct LibTiffApi {
    _lib: DynLibrary,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    client_open: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *mut c_void,
        TiffReadWriteProc,
        TiffReadWriteProc,
        TiffSeekProc,
        TiffCloseProc,
        TiffSizeProc,
        TiffMapFileProc,
        TiffUnmapFileProc,
    ) -> *mut c_void,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    client_open_ext: unsafe extern "C" fn(
        *const c_char,
        *const c_char,
        *mut c_void,
        TiffReadWriteProc,
        TiffReadWriteProc,
        TiffSeekProc,
        TiffCloseProc,
        TiffSizeProc,
        TiffMapFileProc,
        TiffUnmapFileProc,
        *mut c_void,
    ) -> *mut c_void,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    close: unsafe extern "C" fn(*mut c_void),
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    is_bigtiff: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    is_big_endian: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    is_byte_swapped: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    current_dir_offset: unsafe extern "C" fn(*mut c_void) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    opts_alloc: unsafe extern "C" fn() -> *mut c_void,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    opts_free: unsafe extern "C" fn(*mut c_void),
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    opts_set_err: unsafe extern "C" fn(*mut c_void, TiffErrorHandlerExtR, *mut c_void),
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    mul32: unsafe extern "C" fn(*mut c_void, u32, u32, *const c_char) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    mul64: unsafe extern "C" fn(*mut c_void, u64, u64, *const c_char) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    add64: unsafe extern "C" fn(*mut c_void, u64, u64, *const c_char) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    mul_ssize: unsafe extern "C" fn(*mut c_void, isize, isize, *const c_char) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    add_ssize: unsafe extern "C" fn(*mut c_void, isize, isize, *const c_char) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    cast_u64_ssize: unsafe extern "C" fn(*mut c_void, u64, *const c_char) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    cast_u64_u32: unsafe extern "C" fn(*mut c_void, u64, *const c_char) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    compute_row_size64: unsafe extern "C" fn(*mut c_void, u32, u16, u16, *const c_char) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    compute_bit_offset: unsafe extern "C" fn(*mut c_void, u32, u16, u16, *const c_char) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    compute_row_offset: unsafe extern "C" fn(*mut c_void, u32, isize, *const c_char) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    clamp_double_u32: unsafe extern "C" fn(f64) -> u32,
}

impl LibTiffApi {
    fn open() -> Self {
        let lib = DynLibrary::open_first(&[LIBTIFF_PATH]).expect("system libtiff.so.6 must exist");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            Self {
                client_open: *lib.symbol("TIFFClientOpen").unwrap(),
                client_open_ext: *lib.symbol("TIFFClientOpenExt").unwrap(),
                close: *lib.symbol("TIFFClose").unwrap(),
                is_bigtiff: *lib.symbol("TIFFIsBigTIFF").unwrap(),
                is_big_endian: *lib.symbol("TIFFIsBigEndian").unwrap(),
                is_byte_swapped: *lib.symbol("TIFFIsByteSwapped").unwrap(),
                current_dir_offset: *lib.symbol("TIFFCurrentDirOffset").unwrap(),
                opts_alloc: *lib.symbol("TIFFOpenOptionsAlloc").unwrap(),
                opts_free: *lib.symbol("TIFFOpenOptionsFree").unwrap(),
                opts_set_err: *lib.symbol("TIFFOpenOptionsSetErrorHandlerExtR").unwrap(),
                mul32: *lib.symbol("_TIFFMultiply32").unwrap(),
                mul64: *lib.symbol("_TIFFMultiply64").unwrap(),
                add64: *lib.symbol("_TIFFAdd64").unwrap(),
                mul_ssize: *lib.symbol("_TIFFMultiplySSize").unwrap(),
                add_ssize: *lib.symbol("_TIFFAddSSize").unwrap(),
                cast_u64_ssize: *lib.symbol("_TIFFCastUInt64ToSSize").unwrap(),
                cast_u64_u32: *lib.symbol("_TIFFCastUInt64ToUInt32").unwrap(),
                compute_row_size64: *lib.symbol("_TIFFComputeRowSize64").unwrap(),
                compute_bit_offset: *lib.symbol("_TIFFComputeBitOffset").unwrap(),
                compute_row_offset: *lib.symbol("_TIFFComputeRowOffset").unwrap(),
                clamp_double_u32: *lib.symbol("_TIFFClampDoubleToUInt32").unwrap(),
                _lib: lib,
            }
        }
    }

    fn open_stream(
        &self,
        io: Box<dyn TiffIo>,
        mode: &str,
        use_ext: bool,
    ) -> (Option<OpenedTiff>, Vec<String>) {
        let name = CString::new("mem.tif").unwrap();
        let cmode = CString::new(mode).unwrap();
        let errs = Box::new(Mutex::new(Vec::new()));
        let mut stream = Box::new(ClientStream { io, pos: 0 });
        let handle_ptr = (&raw mut *stream).cast::<c_void>();
        let err_ptr = (&raw const *errs).cast_mut().cast::<c_void>();

        let tif = if use_ext {
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe {
                let opts = (self.opts_alloc)();
                assert!(!opts.is_null());
                (self.opts_set_err)(opts, capture_err_handler, err_ptr);
                let tif = (self.client_open_ext)(
                    name.as_ptr(),
                    cmode.as_ptr(),
                    handle_ptr,
                    rust_read_proc,
                    rust_write_proc,
                    rust_seek_proc,
                    rust_close_proc,
                    rust_size_proc,
                    rust_map_proc,
                    rust_unmap_proc,
                    opts,
                );
                (self.opts_free)(opts);
                tif
            }
        } else {
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe {
                (self.client_open)(
                    name.as_ptr(),
                    cmode.as_ptr(),
                    handle_ptr,
                    rust_read_proc,
                    rust_write_proc,
                    rust_seek_proc,
                    rust_close_proc,
                    rust_size_proc,
                    rust_map_proc,
                    rust_unmap_proc,
                )
            }
        };

        let captured = errs.lock().unwrap().clone();
        if tif.is_null() {
            (None, captured)
        } else {
            (
                Some(OpenedTiff {
                    tif,
                    stream: Some(stream),
                    _errs: errs,
                    close: self.close,
                }),
                captured,
            )
        }
    }
}

#[test]
fn differential_header_serialization_and_byte_order_parity() {
    let api = LibTiffApi::open();

    // 1. Rust -> C parity across Classic (II/MM), BigTIFF (II/MM), and MDI (EP)
    let cases = [
        (TiffHeader::classic(ByteOrder::Little, 0), true),
        (TiffHeader::classic(ByteOrder::Big, 0), false),
        (TiffHeader::bigtiff(ByteOrder::Little, 0), true),
        (TiffHeader::bigtiff(ByteOrder::Big, 0), true),
        (TiffHeader::mdi(ByteOrder::Little, 0), true),
    ];

    for (idx, (hdr, use_ext)) in cases.into_iter().enumerate() {
        let mut mem = MemIo::new();
        hdr.write_to(&mut mem).unwrap();
        let bytes = mem.into_vec();

        // Verify via MemIo, CustomIo, and FileIo adapters
        let stream_box: Box<dyn TiffIo> = match idx % 3 {
            0 => Box::new(MemIo::read_only(bytes)),
            1 => Box::new(CustomIo::from_reader(std::io::Cursor::new(bytes))),
            _ => {
                let p = std::env::temp_dir()
                    .join(format!("s1_t08_diff_{}_{idx}.tif", std::process::id()));
                let mut fio = FileIo::create(&p).unwrap();
                fio.write_at(0, &bytes).unwrap();
                drop(fio);
                let ro = FileIo::open(&p).unwrap();
                let _ = std::fs::remove_file(&p);
                Box::new(ro)
            }
        };

        let (opened, errs) = api.open_stream(stream_box, "rh", use_ext);
        let handle = opened.unwrap_or_else(|| {
            panic!("C libtiff rejected valid header {hdr:?}: {errs:?}");
        });
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            assert_eq!((api.is_bigtiff)(handle.tif), c_int::from(hdr.is_bigtiff()));
            assert_eq!(
                (api.is_big_endian)(handle.tif),
                c_int::from(hdr.is_big_endian())
            );
            assert_eq!(
                (api.is_byte_swapped)(handle.tif),
                c_int::from(hdr.is_byte_swapped())
            );
            assert_eq!((api.current_dir_offset)(handle.tif), hdr.first_ifd_offset);
        }
        drop(handle);
    }

    // 2. C write -> Rust parse parity across Classic & BigTIFF LE/BE
    for (mode, expected_kind, expected_order) in [
        ("wl", HeaderKind::Classic, ByteOrder::Little),
        ("wb", HeaderKind::Classic, ByteOrder::Big),
        ("w8l", HeaderKind::BigTiff, ByteOrder::Little),
        ("w8b", HeaderKind::BigTiff, ByteOrder::Big),
    ] {
        let (opened, errs) = api.open_stream(Box::new(MemIo::new()), mode, true);
        let handle = opened.unwrap_or_else(|| panic!("mode {mode} failed: {errs:?}"));
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            assert_eq!(
                (api.is_bigtiff)(handle.tif),
                c_int::from(expected_kind.is_bigtiff())
            );
            assert_eq!(
                (api.is_big_endian)(handle.tif),
                c_int::from(expected_order == ByteOrder::Big)
            );
        }
        let written_io = handle.close_and_into_io();
        let parsed = TiffHeader::read_from(written_io.as_ref()).unwrap();
        assert_eq!(parsed.kind, expected_kind);
        assert_eq!(parsed.byte_order, expected_order);
        assert_eq!(parsed.first_ifd_offset, 0);
        assert_eq!(written_io.len().unwrap(), parsed.header_len() as u64);
    }
}

#[test]
fn differential_open_error_and_upstream_mdi_divergence() {
    let api = LibTiffApi::open();

    // Error parity: every invalid/truncated/faulted input rejected by BOTH Rust and C
    let invalid_inputs: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("trunc_classic_7", b"II\x2a\x00\x00\x00\x00".to_vec()),
        ("bad_magic_xx", b"XX\x2a\x00\x00\x00\x00\x00".to_vec()),
        ("bad_version_44", b"II\x2c\x00\x00\x00\x00\x00".to_vec()),
        ("bad_version_be_41", b"MM\x00\x29\x00\x00\x00\x00".to_vec()),
        (
            "trunc_bigtiff_15",
            b"II\x2b\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
        ),
        (
            "bigtiff_bad_offsetsize",
            b"II\x2b\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
        ),
        (
            "bigtiff_nonzero_reserved",
            b"MM\x00\x2b\x00\x08\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
        ),
    ];

    for (label, bytes) in invalid_inputs {
        let rust_res = TiffHeader::read_from(&MemIo::read_only(bytes.clone()));
        assert!(rust_res.is_err(), "Rust unexpectedly accepted {label}");

        let (c_res, c_errs) = api.open_stream(Box::new(MemIo::read_only(bytes)), "rh", true);
        if let Some(handle) = c_res {
            drop(handle);
            panic!("C libtiff unexpectedly accepted {label}");
        }
        assert!(!c_errs.is_empty(), "expected C diagnostic for {label}");
    }

    // FaultyIo read failure & truncated EOF rejected by both Rust and C
    let faulty_eof =
        FaultyIo::new(MemIo::from_vec(b"II\x2a\x00\x00\x00\x00\x00".to_vec())).with_eof_at(4);
    assert!(TiffHeader::read_from(&faulty_eof).is_err());
    let (c_fault, _) = api.open_stream(Box::new(faulty_eof), "rh", true);
    assert!(c_fault.is_none());

    let faulty_err = FaultyIo::new(MemIo::from_vec(b"II\x2a\x00\x00\x00\x00\x00".to_vec()))
        .with_read_op_fault(FaultTrigger::AtOp(0));
    assert!(TiffHeader::read_from(&faulty_err).is_err());
    let (c_err, _) = api.open_stream(
        Box::new(
            FaultyIo::new(MemIo::from_vec(b"II\x2a\x00\x00\x00\x00\x00".to_vec()))
                .with_read_op_fault(FaultTrigger::AtOp(0)),
        ),
        "rh",
        true,
    );
    assert!(c_err.is_none());

    // FaultyIo write failure during C "w" open/close AND mapped_slice/flush/truncate coverage
    let mut faulty_mem = FaultyIo::new(MemIo::new())
        .with_mapped_slice_enabled(true)
        .with_write_op_fault(FaultTrigger::FromOp(0));
    let _ = faulty_mem.mapped_slice(0, 0);
    let _ = faulty_mem.truncate(0);
    let _ = faulty_mem.flush();
    let (c_wfail, _) = api.open_stream(Box::new(faulty_mem), "wl", true);
    drop(c_wfail);

    // Documented upstream C libtiff 4.7.2 divergences on MDI:
    // 1) tiff.h defines MDI_BIGENDIAN 0x4550 ("PE" on LE), yet tif_open.c rejects "PE".
    let mdi_be = TiffHeader::mdi(ByteOrder::Big, 0);
    let mdi_be_bytes = mdi_be.to_vec().unwrap();
    assert_eq!(TiffHeader::parse_slice(&mdi_be_bytes), Ok(mdi_be));
    let (c_mdi_be, c_mdi_errs) =
        api.open_stream(Box::new(MemIo::read_only(mdi_be_bytes)), "rh", true);
    assert!(c_mdi_be.is_none());
    assert!(c_mdi_errs.iter().any(|s| s.contains("bad magic")));

    // 2) Upstream libtiff 4.7.2 accepts EP (MDI) + version 43 (BigTIFF), whereas MDI is version 42 only.
    let ep_bigtiff = b"EP\x2b\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec();
    assert!(TiffHeader::parse_slice(&ep_bigtiff).is_err());
    let (c_ep43, _) = api.open_stream(Box::new(MemIo::read_only(ep_bigtiff)), "rh", true);
    if let Some(handle) = c_ep43 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            assert_eq!((api.is_bigtiff)(handle.tif), 1);
        }
    }
}

#[test]
fn differential_checked_arithmetic_parity() {
    let api = LibTiffApi::open();
    // Open a quiet handle so C _TIFF* overflow errors route cleanly to its per-handle handler.
    let (opened, _) = api.open_stream(
        Box::new(MemIo::read_only(
            TiffHeader::classic(ByteOrder::Little, 0).to_vec().unwrap(),
        )),
        "rh",
        true,
    );
    let handle = opened.unwrap();
    let tif = handle.tif;
    let tag = CString::new("diff").unwrap();

    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        // _TIFFMultiply32
        assert_eq!(
            (api.mul32)(tif, 123, 456, tag.as_ptr()),
            multiply32(123, 456).unwrap()
        );
        assert_eq!((api.mul32)(tif, u32::MAX, 2, tag.as_ptr()), 0);
        assert!(multiply32(u32::MAX, 2).is_err());

        // _TIFFMultiply64 & _TIFFAdd64
        for (a, b) in [
            (0u64, u64::MAX),
            (7, 9),
            (1 << 20, 1 << 20),
            (1 << 40, 1 << 40),
        ] {
            let c_mul = (api.mul64)(tif, a, b, tag.as_ptr());
            match multiply64(a, b) {
                Ok(v) => assert_eq!(c_mul, v),
                Err(_) => assert_eq!(c_mul, 0),
            }
        }
        for (a, b) in [(0u64, 0), (u64::MAX - 1, 1), (u64::MAX, 1)] {
            let c_add = (api.add64)(tif, a, b, tag.as_ptr());
            match add64(a, b) {
                Ok(v) => assert_eq!(c_add, v),
                Err(_) => assert_eq!(c_add, 0),
            }
        }

        // _TIFFMultiplySSize & _TIFFAddSSize
        for (a, b) in [(1isize, 1), (1024, 4096), (isize::MAX, 2), (-1, 5)] {
            let c_ms = (api.mul_ssize)(tif, a, b, tag.as_ptr());
            match multiply_ssize(a, b) {
                Ok(v) => assert_eq!(c_ms, v),
                Err(_) => assert_eq!(c_ms, 0),
            }
        }
        for (a, b) in [(0isize, 5), (isize::MAX - 1, 1), (isize::MAX, 1), (-1, 5)] {
            let c_as = (api.add_ssize)(tif, a, b, tag.as_ptr());
            match add_ssize(a, b) {
                Ok(v) => assert_eq!(c_as, v),
                Err(_) => assert_eq!(c_as, 0),
            }
        }

        // Casts
        assert_eq!(
            (api.cast_u64_ssize)(tif, isize::MAX as u64, tag.as_ptr()),
            cast_u64_to_isize(isize::MAX as u64).unwrap()
        );
        assert_eq!(
            (api.cast_u64_ssize)(tif, (isize::MAX as u64) + 1, tag.as_ptr()),
            0
        );
        assert!(cast_u64_to_isize((isize::MAX as u64) + 1).is_err());

        assert_eq!(
            (api.cast_u64_u32)(tif, u64::from(u32::MAX), tag.as_ptr()),
            cast_u64_to_u32(u64::from(u32::MAX)).unwrap()
        );
        assert_eq!(
            (api.cast_u64_u32)(tif, u64::from(u32::MAX) + 1, tag.as_ptr()),
            0
        );
        assert!(cast_u64_to_u32(u64::from(u32::MAX) + 1).is_err());

        // _TIFFComputeRowSize64, _TIFFComputeBitOffset, _TIFFComputeRowOffset
        for (w, spp, bps) in [
            (0u32, 3u16, 8u16),
            (1, 1, 1),
            (9, 1, 1),
            (10, 3, 12),
            (4096, 4, 16),
            (0x1FFF_FFFF, 0xFFFF, 0x8000),
            (u32::MAX, u16::MAX, u16::MAX),
        ] {
            let c_row = (api.compute_row_size64)(tif, w, spp, bps, tag.as_ptr());
            match compute_row_size64(u64::from(w), u32::from(spp), bps) {
                Ok(v) => assert_eq!(c_row, v, "row_size64 mismatch for ({w}, {spp}, {bps})"),
                Err(_) => assert_eq!(c_row, 0),
            }
            let c_bits = (api.compute_bit_offset)(tif, w, spp, bps, tag.as_ptr());
            match compute_bit_offset(u64::from(w), u32::from(spp), bps) {
                Ok(v) => assert_eq!(c_bits, v),
                Err(_) => assert_eq!(c_bits, 0),
            }
        }

        for (row, rsz) in [(0u32, 128isize), (5, 1024), (u32::MAX, isize::MAX)] {
            let c_ro = (api.compute_row_offset)(tif, row, rsz, tag.as_ptr());
            match compute_row_offset(row, rsz) {
                Ok(v) => assert_eq!(c_ro, v),
                Err(_) => assert_eq!(c_ro, 0),
            }
        }

        // _TIFFClampDoubleToUInt32 (including NaN and infinities)
        for v in [
            -10.0,
            0.0,
            42.75,
            f64::from(u32::MAX),
            1e20,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert_eq!((api.clamp_double_u32)(v), clamp_f64_to_u32(v));
        }
    }
    drop(handle);
}
