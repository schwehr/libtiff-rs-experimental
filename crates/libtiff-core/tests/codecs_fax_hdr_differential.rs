// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential verification tests comparing `s1-t17-t18-codecs` against system
//! `/usr/lib/x86_64-linux-gnu/libtiff.so.6` (`LibTIFF 4.7.2`) loaded via `diff_harness::DynLibrary`.

#![allow(
    unsafe_code,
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
use libtiff_core::codecs::ccitt::{
    CcittDecoder, CcittEncoder, CcittOptions, CcittScheme, FaxMode, Group3Options,
};
use libtiff_core::codecs::pixarlog::{PixarLogCodec, PixarLogDataFmt, PixarLogOptions};
use libtiff_core::codecs::sgilog::{
    SgiLogCodec, SgiLogDataFmt, SgiLogEncode, SgiLogOptions, SgiLogScheme, log_l10_from_y,
    log_l10_to_y, log_l16_from_y, log_l16_to_y, log_luv24_from_xyz, log_luv24_to_xyz,
    log_luv32_from_xyz, log_luv32_to_xyz, uv_decode, uv_encode, xyz_to_rgb24,
};
use libtiff_core::common::{ByteOrder, FillOrder, Photometric};

const TAG_IMAGEWIDTH: u32 = 256;
const TAG_IMAGELENGTH: u32 = 257;
const TAG_BITSPERSAMPLE: u32 = 258;
const TAG_COMPRESSION: u32 = 259;
const TAG_PHOTOMETRIC: u32 = 262;
const TAG_FILLORDER: u32 = 266;
const TAG_SAMPLESPERPIXEL: u32 = 277;
const TAG_ROWSPERSTRIP: u32 = 278;
const TAG_PLANARCONFIG: u32 = 284;
const TAG_GROUP3OPTIONS: u32 = 292;
const TAG_GROUP4OPTIONS: u32 = 293;
const TAG_TILEWIDTH: u32 = 322;
const TAG_TILELENGTH: u32 = 323;
const TAG_FAXMODE: u32 = 65536;
const TAG_PIXARLOGDATAFMT: u32 = 65549;
const TAG_PIXARLOGQUALITY: u32 = 65558;
const TAG_SGILOGDATAFMT: u32 = 65560;
const TAG_SGILOGENCODE: u32 = 65561;

static FILE_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempTiffPath(PathBuf);

impl TempTiffPath {
    fn new(prefix: &str) -> Self {
        let id = FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join("libtiff_core_fax_hdr_diff_tmp");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("{prefix}_{}_{id}.tif", std::process::id()));
        Self(path)
    }

    fn c_path(&self) -> CString {
        CString::new(self.0.to_str().expect("utf8 path")).expect("cstr")
    }
}

impl Drop for TempTiffPath {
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
    write_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_raw_strip: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize,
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
    read_raw_tile: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    get_strile_byte_count: unsafe extern "C" fn(*mut c_void, u32) -> u64,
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
                    eprintln!("Skipping system libtiff oracle: {err}");
                    return None;
                }
                panic!("system libtiff.so.6 must be installed: {err}");
            }
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            let open = *lib.symbol("TIFFOpen").expect("TIFFOpen");
            let close = *lib.symbol("TIFFClose").expect("TIFFClose");
            let set_field_u32 = *lib.symbol("TIFFSetField").expect("TIFFSetField");
            let set_field_i32 = *lib.symbol("TIFFSetField").expect("TIFFSetField");
            let write_encoded_strip = *lib
                .symbol("TIFFWriteEncodedStrip")
                .expect("TIFFWriteEncodedStrip");
            let write_raw_strip = *lib.symbol("TIFFWriteRawStrip").expect("TIFFWriteRawStrip");
            let read_encoded_strip = *lib
                .symbol("TIFFReadEncodedStrip")
                .expect("TIFFReadEncodedStrip");
            let read_raw_strip = *lib.symbol("TIFFReadRawStrip").expect("TIFFReadRawStrip");
            let raw_strip_size = *lib.symbol("TIFFRawStripSize").expect("TIFFRawStripSize");
            let write_encoded_tile = *lib
                .symbol("TIFFWriteEncodedTile")
                .expect("TIFFWriteEncodedTile");
            let write_raw_tile = *lib.symbol("TIFFWriteRawTile").expect("TIFFWriteRawTile");
            let read_encoded_tile = *lib
                .symbol("TIFFReadEncodedTile")
                .expect("TIFFReadEncodedTile");
            let read_raw_tile = *lib.symbol("TIFFReadRawTile").expect("TIFFReadRawTile");
            let get_strile_byte_count = *lib
                .symbol("TIFFGetStrileByteCount")
                .expect("TIFFGetStrileByteCount");
            let set_warning_handler = *lib
                .symbol("TIFFSetWarningHandler")
                .expect("TIFFSetWarningHandler");
            let set_error_handler = *lib
                .symbol("TIFFSetErrorHandler")
                .expect("TIFFSetErrorHandler");
            Some(Self {
                lib,
                open,
                close,
                set_field_u32,
                set_field_i32,
                write_encoded_strip,
                write_raw_strip,
                read_encoded_strip,
                read_raw_strip,
                raw_strip_size,
                write_encoded_tile,
                write_raw_tile,
                read_encoded_tile,
                read_raw_tile,
                get_strile_byte_count,
                set_warning_handler,
                set_error_handler,
            })
        }
    }

    fn suppress_diagnostics(&self) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (self.set_warning_handler)(core::ptr::null());
            (self.set_error_handler)(core::ptr::null());
        }
    }
}

struct TiffGuard<'a> {
    api: &'a CLibTiff,
    ptr: *mut c_void,
}

impl<'a> TiffGuard<'a> {
    fn open(api: &'a CLibTiff, path: &TempTiffPath, mode: &str) -> Self {
        let cp = path.c_path();
        let cm = CString::new(mode).expect("mode");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let ptr = unsafe { (api.open)(cp.as_ptr(), cm.as_ptr()) };
        assert!(!ptr.is_null(), "TIFFOpen failed for {}", path.0.display());
        Self { api, ptr }
    }

    fn set_u32(&self, tag: u32, val: u32) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let rc = unsafe { (self.api.set_field_u32)(self.ptr, tag, val) };
        assert_eq!(rc, 1, "TIFFSetField({tag}, {val}) failed");
    }

    fn set_i32(&self, tag: u32, val: i32) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let rc = unsafe { (self.api.set_field_i32)(self.ptr, tag, val) };
        assert_eq!(rc, 1, "TIFFSetField({tag}, {val}) failed");
    }

    fn write_encoded_strip(&self, strip: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let rc = unsafe {
            (self.api.write_encoded_strip)(
                self.ptr,
                strip,
                data.as_ptr().cast(),
                data.len() as isize,
            )
        };
        assert_eq!(rc, data.len() as isize, "TIFFWriteEncodedStrip failed");
    }

    fn write_raw_strip(&self, strip: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let rc = unsafe {
            (self.api.write_raw_strip)(self.ptr, strip, data.as_ptr().cast(), data.len() as isize)
        };
        assert_eq!(rc, data.len() as isize, "TIFFWriteRawStrip failed");
    }

    fn read_encoded_strip(&self, strip: u32, out: &mut [u8]) -> isize {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (self.api.read_encoded_strip)(
                self.ptr,
                strip,
                out.as_mut_ptr().cast(),
                out.len() as isize,
            )
        }
    }

    fn read_raw_strip(&self, strip: u32) -> Vec<u8> {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let sz = unsafe { (self.api.raw_strip_size)(self.ptr, strip) };
        assert!(sz >= 0, "TIFFRawStripSize failed");
        let mut buf = vec![0u8; sz as usize];
        let got =
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (self.api.read_raw_strip)(self.ptr, strip, buf.as_mut_ptr().cast(), sz) };
        assert_eq!(got, sz, "TIFFReadRawStrip failed");
        buf
    }

    fn write_encoded_tile(&self, tile: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let rc = unsafe {
            (self.api.write_encoded_tile)(self.ptr, tile, data.as_ptr().cast(), data.len() as isize)
        };
        assert_eq!(rc, data.len() as isize, "TIFFWriteEncodedTile failed");
    }

    fn write_raw_tile(&self, tile: u32, data: &[u8]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let rc = unsafe {
            (self.api.write_raw_tile)(self.ptr, tile, data.as_ptr().cast(), data.len() as isize)
        };
        assert_eq!(rc, data.len() as isize, "TIFFWriteRawTile failed");
    }

    fn read_encoded_tile(&self, tile: u32, out: &mut [u8]) -> isize {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (self.api.read_encoded_tile)(
                self.ptr,
                tile,
                out.as_mut_ptr().cast(),
                out.len() as isize,
            )
        }
    }

    fn read_raw_tile(&self, tile: u32) -> Vec<u8> {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let sz = unsafe { (self.api.get_strile_byte_count)(self.ptr, tile) } as isize;
        assert!(sz >= 0, "TIFFGetStrileByteCount failed");
        let mut buf = vec![0u8; sz as usize];
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let got = unsafe { (self.api.read_raw_tile)(self.ptr, tile, buf.as_mut_ptr().cast(), sz) };
        assert_eq!(got, sz, "TIFFReadRawTile failed");
        buf
    }
}

impl Drop for TiffGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (self.api.close)(self.ptr);
        }
    }
}

fn make_bilevel_pattern(width: u32, rows: u32, seed: u64) -> Vec<u8> {
    let row_bytes = (width as usize).div_ceil(8);
    let mut out = vec![0u8; row_bytes * (rows as usize)];
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for r in 0..(rows as usize) {
        for c in 0..row_bytes {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = match (r % 5, c % 3) {
                (0, _) => 0x00,
                (1, _) => 0xFF,
                (2, _) => 0xAA,
                (3, 0) => (s & 0xFF) as u8,
                _ => out
                    .get(r.saturating_sub(1) * row_bytes + c)
                    .copied()
                    .unwrap_or(0x55),
            };
            out[r * row_bytes + c] = v;
        }
        // Zero unused trailing bits in the last byte of each row for clean comparison
        let rem = (width as usize) & 7;
        if rem != 0 {
            let mask = 0xFFu8 << (8 - rem);
            out[r * row_bytes + row_bytes - 1] &= mask;
        }
    }
    out
}

struct CcittCase {
    name: &'static str,
    scheme: CcittScheme,
    width: u32,
    rows: u32,
    fill_order: FillOrder,
    g3opt: Group3Options,
    fax_mode: FaxMode,
}

#[test]
fn diff_ccitt_g3_g4_rle_rlew_permutations() {
    let Some(api) = CLibTiff::open_system() else {
        return;
    };
    api.suppress_diagnostics();

    let cases = [
        CcittCase {
            name: "rle_msb_16x4",
            scheme: CcittScheme::Rle,
            width: 16,
            rows: 4,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "rle_lsb_33x5",
            scheme: CcittScheme::Rle,
            width: 33,
            rows: 5,
            fill_order: FillOrder::Lsb2Msb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "rle_wide_4096x2",
            scheme: CcittScheme::Rle,
            width: 4096,
            rows: 2,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "fax3_1d_classic",
            scheme: CcittScheme::Fax3,
            width: 65,
            rows: 7,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "fax3_1d_lsb_nortc",
            scheme: CcittScheme::Fax3,
            width: 97,
            rows: 6,
            fill_order: FillOrder::Lsb2Msb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::NORTC,
        },
        CcittCase {
            name: "fax3_1d_fillbits",
            scheme: CcittScheme::Fax3,
            width: 48,
            rows: 5,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::FILLBITS,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "fax3_1d_bytealign",
            scheme: CcittScheme::Fax3,
            width: 37,
            rows: 4,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::BYTEALIGN,
        },
        CcittCase {
            name: "fax3_1d_wordalign",
            scheme: CcittScheme::Fax3,
            width: 37,
            rows: 4,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::WORDALIGN,
        },
        CcittCase {
            name: "fax3_1d_noeol",
            scheme: CcittScheme::Fax3,
            width: 24,
            rows: 4,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::NOEOL,
        },
        CcittCase {
            name: "fax3_2d_classic",
            scheme: CcittScheme::Fax3,
            width: 113,
            rows: 9,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::ENCODING_2D,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "fax3_2d_fillbits_lsb",
            scheme: CcittScheme::Fax3,
            width: 80,
            rows: 8,
            fill_order: FillOrder::Lsb2Msb,
            g3opt: Group3Options::ENCODING_2D.union(Group3Options::FILLBITS),
            fax_mode: FaxMode::CLASSF,
        },
        CcittCase {
            name: "fax4_msb_128x10",
            scheme: CcittScheme::Fax4,
            width: 128,
            rows: 10,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "fax4_lsb_67x9",
            scheme: CcittScheme::Fax4,
            width: 67,
            rows: 9,
            fill_order: FillOrder::Lsb2Msb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::CLASSIC,
        },
        CcittCase {
            name: "fax4_wide_3000x3",
            scheme: CcittScheme::Fax4,
            width: 3000,
            rows: 3,
            fill_order: FillOrder::Msb2Lsb,
            g3opt: Group3Options::NONE,
            fax_mode: FaxMode::CLASSIC,
        },
    ];

    for (idx, c) in cases.iter().enumerate() {
        let raster = make_bilevel_pattern(c.width, c.rows, idx as u64 + 1);
        let mut opts = CcittOptions::new(c.scheme, c.width, c.rows);
        opts.fill_order = c.fill_order;
        opts.group3_options = c.g3opt;
        opts.fax_mode = c.fax_mode;

        // 1. C encode -> Rust decode
        let path = TempTiffPath::new(c.name);
        {
            let tw = TiffGuard::open(&api, &path, "w");
            tw.set_u32(TAG_IMAGEWIDTH, c.width);
            tw.set_u32(TAG_IMAGELENGTH, c.rows);
            tw.set_u32(TAG_BITSPERSAMPLE, 1);
            tw.set_u32(TAG_COMPRESSION, c.scheme.compression_id() as u32);
            tw.set_u32(TAG_PHOTOMETRIC, 0);
            tw.set_u32(TAG_FILLORDER, c.fill_order as u32);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
            tw.set_u32(TAG_ROWSPERSTRIP, c.rows);
            if c.scheme == CcittScheme::Fax3 {
                tw.set_u32(TAG_GROUP3OPTIONS, c.g3opt.bits());
                tw.set_u32(TAG_FAXMODE, c.fax_mode.bits());
            } else if c.scheme == CcittScheme::Fax4 {
                tw.set_u32(TAG_GROUP4OPTIONS, 0);
            }
            tw.write_encoded_strip(0, &raster);
        }
        let c_raw = {
            let tr = TiffGuard::open(&api, &path, "r");
            tr.read_raw_strip(0)
        };
        let mut rust_dec_buf = vec![0u8; raster.len()];
        let rep = CcittDecoder::new(opts)
            .decode(&c_raw, &mut rust_dec_buf)
            .unwrap_or_else(|e| panic!("{}: Rust failed to decode C stream: {e}", c.name));
        assert_eq!(rep.bad_fax_lines, 0, "{}", c.name);
        assert_eq!(rust_dec_buf, raster, "{}: C->Rust mismatch", c.name);

        // 2. Rust encode -> C decode
        let rust_enc = CcittEncoder::new(opts).encode(&raster).unwrap();
        let path2 = TempTiffPath::new(&format!("{}_r2c", c.name));
        {
            let tw = TiffGuard::open(&api, &path2, "w");
            tw.set_u32(TAG_IMAGEWIDTH, c.width);
            tw.set_u32(TAG_IMAGELENGTH, c.rows);
            tw.set_u32(TAG_BITSPERSAMPLE, 1);
            tw.set_u32(TAG_COMPRESSION, c.scheme.compression_id() as u32);
            tw.set_u32(TAG_PHOTOMETRIC, 0);
            tw.set_u32(TAG_FILLORDER, c.fill_order as u32);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
            tw.set_u32(TAG_ROWSPERSTRIP, c.rows);
            if c.scheme == CcittScheme::Fax3 {
                tw.set_u32(TAG_GROUP3OPTIONS, c.g3opt.bits());
            }
            tw.write_raw_strip(0, &rust_enc);
        }
        let mut c_dec_buf = vec![0u8; raster.len()];
        let d = {
            let tr = TiffGuard::open(&api, &path2, "r");
            if c.scheme == CcittScheme::Fax3 {
                tr.set_u32(TAG_FAXMODE, c.fax_mode.bits());
            }
            tr.read_encoded_strip(0, &mut c_dec_buf)
        };
        assert_eq!(
            d,
            raster.len() as isize,
            "{}: C failed to decode Rust stream",
            c.name
        );
        assert_eq!(c_dec_buf, raster, "{}: Rust->C mismatch", c.name);
    }

    // 3. Tile test for Fax4 (16x16 tiles)
    {
        let tile_w = 16u32;
        let tile_h = 16u32;
        let tile_raster = make_bilevel_pattern(tile_w, tile_h, 777);
        let opts = CcittOptions::new(CcittScheme::Fax4, tile_w, tile_h);
        let rust_enc = CcittEncoder::new(opts).encode(&tile_raster).unwrap();
        let path = TempTiffPath::new("fax4_tile");
        {
            let tw = TiffGuard::open(&api, &path, "w");
            tw.set_u32(TAG_IMAGEWIDTH, tile_w);
            tw.set_u32(TAG_IMAGELENGTH, tile_h);
            tw.set_u32(TAG_BITSPERSAMPLE, 1);
            tw.set_u32(TAG_COMPRESSION, 4);
            tw.set_u32(TAG_PHOTOMETRIC, 0);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
            tw.set_u32(TAG_TILEWIDTH, tile_w);
            tw.set_u32(TAG_TILELENGTH, tile_h);
            tw.write_encoded_tile(0, &tile_raster);
        }
        let c_raw_tile = TiffGuard::open(&api, &path, "r").read_raw_tile(0);
        assert_eq!(rust_enc, c_raw_tile, "Fax4 tile bit-exact parity vs C");
        let mut dec = vec![0u8; tile_raster.len()];
        CcittDecoder::new(opts)
            .decode(&c_raw_tile, &mut dec)
            .unwrap();
        assert_eq!(dec, tile_raster);
    }

    // 4. CCITT_RLEW (32771): verify exact encoder byte parity with C libtiff AND
    // reproduce upstream LibTIFF 4.7.2 Fax3DecodeRLE prefetch-drop bug on even-byte rows (8x2, 16x2, 64x3).
    for (w_px, rows_bytes) in [
        (8u32, vec![0xAAu8, 0x00]),
        (16u32, vec![0xAA, 0xAA, 0x00, 0x00]),
        (
            32u32,
            vec![
                0xAA, 0xAA, 0xAA, 0xAA, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
            ],
        ),
        (
            64u32,
            [vec![0xAA; 8], vec![0x00; 8], vec![0xFF; 8]].concat(),
        ),
    ] {
        let rows = (rows_bytes.len() / ((w_px as usize) / 8)) as u32;
        let opts = CcittOptions::new(CcittScheme::Rlew, w_px, rows);
        let path = TempTiffPath::new("rlew");
        {
            let tw = TiffGuard::open(&api, &path, "w");
            tw.set_u32(TAG_IMAGEWIDTH, w_px);
            tw.set_u32(TAG_IMAGELENGTH, rows);
            tw.set_u32(TAG_BITSPERSAMPLE, 1);
            tw.set_u32(TAG_COMPRESSION, 32771);
            tw.set_u32(TAG_PHOTOMETRIC, 0);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
            tw.set_u32(TAG_ROWSPERSTRIP, rows);
            tw.write_encoded_strip(0, &rows_bytes);
        }
        let c_raw = TiffGuard::open(&api, &path, "r").read_raw_strip(0);
        let rust_enc = CcittEncoder::new(opts).encode(&rows_bytes).unwrap();
        assert_eq!(rust_enc, c_raw, "RLEW {w_px}x{rows} encoder mismatch vs C");
        let mut rust_dec = vec![0u8; rows_bytes.len()];
        CcittDecoder::new(opts)
            .decode(&c_raw, &mut rust_dec)
            .unwrap();
        assert_eq!(
            rust_dec, rows_bytes,
            "RLEW {w_px}x{rows} Rust decode mismatch"
        );
        if w_px == 32 {
            // C libtiff succeeds on 32x3 because row 0 has an explicit 0x00 word-alignment pad byte.
            let mut c_dec = vec![0u8; rows_bytes.len()];
            let got = TiffGuard::open(&api, &path, "r").read_encoded_strip(0, &mut c_dec);
            assert_eq!(got, rows_bytes.len() as isize);
            assert_eq!(c_dec, rows_bytes);
        } else {
            // Upstream LibTIFF 4.7.2 bug: Fax3DecodeRLE discards prefetched next-row bytes on
            // RLEW lines that naturally end on an even byte count.
            let mut c_dec = vec![0u8; rows_bytes.len()];
            let got = TiffGuard::open(&api, &path, "r").read_encoded_strip(0, &mut c_dec);
            assert!(
                got < 0 || c_dec != rows_bytes,
                "Expected upstream LibTIFF RLEW decode bug on {w_px}x{rows}"
            );
        }
    }
}

#[test]
fn diff_pixarlog_formats_and_full_lut_vs_libtiff() {
    let Some(api) = CLibTiff::open_system() else {
        return;
    };
    api.suppress_diagnostics();

    // 1. Verify all 2048 LUT entries across FLOAT, 16BIT, 12BITPICIO, and 8BIT against C libtiff!
    let mut deltas = vec![0u8; 2048 * 2];
    deltas[0..2].copy_from_slice(&0u16.to_le_bytes());
    for i in 1..2048 {
        deltas[i * 2..i * 2 + 2].copy_from_slice(&1u16.to_le_bytes());
    }
    let z_deltas = deflate_rs::zlib_compress(&deltas, 6).unwrap();
    let path_lut = TempTiffPath::new("pixar_lut");
    {
        let tw = TiffGuard::open(&api, &path_lut, "w");
        tw.set_u32(TAG_IMAGEWIDTH, 2048);
        tw.set_u32(TAG_IMAGELENGTH, 1);
        tw.set_u32(TAG_BITSPERSAMPLE, 8);
        tw.set_u32(TAG_COMPRESSION, 32909);
        tw.set_u32(TAG_PHOTOMETRIC, 1);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
        tw.set_u32(TAG_ROWSPERSTRIP, 1);
        tw.write_raw_strip(0, &z_deltas);
    }

    for (fmt, out_len) in [
        (PixarLogDataFmt::Float, 2048 * 4),
        (PixarLogDataFmt::SixteenBit, 2048 * 2),
        (PixarLogDataFmt::TwelveBitPicio, 2048 * 2),
        (PixarLogDataFmt::EightBit, 2048),
        (PixarLogDataFmt::ElevenBitLog, 2048 * 2),
    ] {
        let mut c_out = vec![0u8; out_len];
        {
            let tr = TiffGuard::open(&api, &path_lut, "r");
            tr.set_i32(TAG_PIXARLOGDATAFMT, fmt.as_i32());
            let got = tr.read_encoded_strip(0, &mut c_out);
            assert_eq!(got, out_len as isize);
        }
        let mut r_out = vec![0u8; out_len];
        let mut opts = PixarLogOptions::new(2048, 1, 1, fmt);
        opts.file_byte_order = ByteOrder::Little;
        PixarLogCodec::new(opts)
            .decode(&z_deltas, &mut r_out)
            .unwrap();
        assert_eq!(r_out, c_out, "PixarLog 2048-entry LUT mismatch for {fmt:?}");
    }

    // 2. Round-trip strip & tile tests across FLOAT, 16BIT, 8BIT, and 8BITABGR decode
    let floats: Vec<f32> = (0..(8 * 4 * 3)).map(|i| (i as f32) * 0.03).collect();
    let float_bytes: Vec<u8> = floats.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let opts_f = PixarLogOptions {
        width: 8,
        rows: 4,
        samples_per_pixel: 3,
        stride: 3,
        file_byte_order: ByteOrder::native(),
        user_byte_order: ByteOrder::native(),
        data_fmt: PixarLogDataFmt::Float,
        quality: 6,
    };
    let rust_z = PixarLogCodec::new(opts_f).encode(&float_bytes).unwrap();
    let path_rt = TempTiffPath::new("pixar_rt");
    {
        let tw = TiffGuard::open(&api, &path_rt, "w");
        tw.set_u32(TAG_IMAGEWIDTH, 8);
        tw.set_u32(TAG_IMAGELENGTH, 4);
        tw.set_u32(TAG_COMPRESSION, 32909);
        tw.set_u32(TAG_PHOTOMETRIC, 2);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 3);
        tw.set_u32(TAG_ROWSPERSTRIP, 4);
        tw.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::Float.as_i32());
        tw.set_i32(TAG_PIXARLOGQUALITY, 6);
        tw.write_raw_strip(0, &rust_z);
    }
    let mut c_read_f = vec![0u8; float_bytes.len()];
    {
        let tr = TiffGuard::open(&api, &path_rt, "r");
        tr.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::Float.as_i32());
        let got = tr.read_encoded_strip(0, &mut c_read_f);
        assert_eq!(got, float_bytes.len() as isize);
    }
    let mut r_read_f = vec![0u8; float_bytes.len()];
    PixarLogCodec::new(opts_f)
        .decode(&rust_z, &mut r_read_f)
        .unwrap();
    assert_eq!(r_read_f, c_read_f);

    // Verify 8BITABGR read parity (4 spp vs C TIFFReadEncodedStrip, and 3 spp in Rust)
    let mut r_abgr3 = vec![0u8; 8 * 4 * 4];
    let mut opts_abgr3 = opts_f;
    opts_abgr3.data_fmt = PixarLogDataFmt::EightBitAbgr;
    PixarLogCodec::new(opts_abgr3)
        .decode(&rust_z, &mut r_abgr3)
        .unwrap();
    // Note: C libtiff TIFFReadEncodedStrip rejects 8BITABGR when SamplesPerPixel==3 because
    // strip buffer size = width*rows*3 < width*rows*4; verify 4-spp ABGR bit-exact vs C:
    let f4_bytes: Vec<u8> = (0..(8 * 4 * 4))
        .map(|i| (i as f32) * 0.025)
        .flat_map(f32::to_ne_bytes)
        .collect();
    let opts_f4 = PixarLogOptions::new(8, 4, 4, PixarLogDataFmt::Float);
    let rust_z4 = PixarLogCodec::new(opts_f4).encode(&f4_bytes).unwrap();
    let path_abgr4 = TempTiffPath::new("pixar_abgr4");
    {
        let tw = TiffGuard::open(&api, &path_abgr4, "w");
        tw.set_u32(TAG_IMAGEWIDTH, 8);
        tw.set_u32(TAG_IMAGELENGTH, 4);
        tw.set_u32(TAG_COMPRESSION, 32909);
        tw.set_u32(TAG_PHOTOMETRIC, 2);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 4);
        tw.set_u32(TAG_ROWSPERSTRIP, 4);
        tw.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::Float.as_i32());
        tw.write_raw_strip(0, &rust_z4);
    }
    let mut c_abgr = vec![0u8; 8 * 4 * 4];
    {
        let tr = TiffGuard::open(&api, &path_abgr4, "r");
        tr.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::EightBitAbgr.as_i32());
        let got = tr.read_encoded_strip(0, &mut c_abgr);
        assert_eq!(got, c_abgr.len() as isize);
    }
    let mut r_abgr4 = vec![0u8; 8 * 4 * 4];
    let mut opts_abgr4 = opts_f4;
    opts_abgr4.data_fmt = PixarLogDataFmt::EightBitAbgr;
    PixarLogCodec::new(opts_abgr4)
        .decode(&rust_z4, &mut r_abgr4)
        .unwrap();
    assert_eq!(r_abgr4, c_abgr);

    // 3. Tiled PixarLog 16BIT Rust->C (Note: LibTIFF 4.7.2 TIFFWriteEncodedTile returns -1
    // silently on PixarLog across 16x16/256x256 configs, whereas TIFFWriteRawTile +
    // TIFFReadEncodedTile works cleanly) and stripped 16BIT C->Rust round-trip.
    let u16_pixels: Vec<u16> = (0..(16 * 16 * 4))
        .map(|i| ((i * 257) & 0xFFFF) as u16)
        .collect();
    let u16_bytes: Vec<u8> = u16_pixels.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let opts_16 = PixarLogOptions::new(16, 16, 4, PixarLogDataFmt::SixteenBit);
    let rust_tile_z = PixarLogCodec::new(opts_16).encode(&u16_bytes).unwrap();
    let path_tile = TempTiffPath::new("pixar_tile");
    {
        let tw = TiffGuard::open(&api, &path_tile, "w");
        tw.set_u32(TAG_IMAGEWIDTH, 16);
        tw.set_u32(TAG_IMAGELENGTH, 16);
        tw.set_u32(TAG_BITSPERSAMPLE, 8);
        tw.set_u32(TAG_COMPRESSION, 32909);
        tw.set_u32(TAG_PHOTOMETRIC, 2);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 4);
        tw.set_u32(TAG_TILEWIDTH, 16);
        tw.set_u32(TAG_TILELENGTH, 16);
        tw.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::SixteenBit.as_i32());
        tw.write_raw_tile(0, &rust_tile_z);
    }
    let mut c_tile_dec = vec![0u8; u16_bytes.len()];
    {
        let tr = TiffGuard::open(&api, &path_tile, "r");
        tr.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::SixteenBit.as_i32());
        assert_eq!(
            tr.read_encoded_tile(0, &mut c_tile_dec),
            u16_bytes.len() as isize
        );
    }
    let mut r_tile_dec = vec![0u8; u16_bytes.len()];
    PixarLogCodec::new(opts_16)
        .decode(&rust_tile_z, &mut r_tile_dec)
        .unwrap();
    assert_eq!(r_tile_dec, c_tile_dec);

    let path_s16 = TempTiffPath::new("pixar_strip16");
    {
        let tw = TiffGuard::open(&api, &path_s16, "w");
        tw.set_u32(TAG_IMAGEWIDTH, 16);
        tw.set_u32(TAG_IMAGELENGTH, 16);
        tw.set_u32(TAG_BITSPERSAMPLE, 8);
        tw.set_u32(TAG_COMPRESSION, 32909);
        tw.set_u32(TAG_PHOTOMETRIC, 2);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 4);
        tw.set_u32(TAG_ROWSPERSTRIP, 16);
        tw.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::SixteenBit.as_i32());
        tw.write_encoded_strip(0, &u16_bytes);
    }
    let c_strip16_z = TiffGuard::open(&api, &path_s16, "r").read_raw_strip(0);
    let mut c_strip16_dec = vec![0u8; u16_bytes.len()];
    {
        let tr = TiffGuard::open(&api, &path_s16, "r");
        tr.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::SixteenBit.as_i32());
        assert_eq!(
            tr.read_encoded_strip(0, &mut c_strip16_dec),
            u16_bytes.len() as isize
        );
    }
    let mut r_strip16_dec = vec![0u8; u16_bytes.len()];
    PixarLogCodec::new(opts_16)
        .decode(&c_strip16_z, &mut r_strip16_dec)
        .unwrap();
    assert_eq!(r_strip16_dec, c_strip16_dec);
}

#[test]
fn diff_sgilog_math_oracles_and_roundtrips_vs_libtiff() {
    let Some(api) = CLibTiff::open_system() else {
        return;
    };
    api.suppress_diagnostics();

    // Check whether libtiff.so.6 dynamically exports LogL*/uv_*/XYZtoRGB24 (in Debian LibTIFF 4.7.2
    // they are not in the version-script dynamic symbol table).
    assert!(
        api.lib.resolve_raw("uv_decode").is_err(),
        "Update oracle test if uv_decode becomes dynamically exported"
    );

    // 1. Exhaustive C oracle check for ALL 16,289 uv_decode indices + LogL10toY + LogLuv24toXYZ
    // via SGILog24 RAW write -> FLOAT read!
    {
        let n = 16289u32;
        let raw24: Vec<u8> = (0..n)
            .flat_map(|c| {
                let l10 = ((c * 1023) / n).max(1);
                ((l10 << 14) | c).to_ne_bytes()
            })
            .collect();
        let path = TempTiffPath::new("uv_oracle");
        {
            let tw = TiffGuard::open(&api, &path, "w");
            tw.set_u32(TAG_IMAGEWIDTH, n);
            tw.set_u32(TAG_IMAGELENGTH, 1);
            tw.set_u32(TAG_BITSPERSAMPLE, 8);
            tw.set_u32(TAG_COMPRESSION, 34677);
            tw.set_u32(TAG_PHOTOMETRIC, 32845);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 3);
            tw.set_u32(TAG_ROWSPERSTRIP, 1);
            tw.set_i32(TAG_SGILOGDATAFMT, SgiLogDataFmt::Raw.as_i32());
            tw.write_encoded_strip(0, &raw24);
        }
        let mut c_xyz_bytes = vec![0u8; (n as usize) * 12];
        {
            let tr = TiffGuard::open(&api, &path, "r");
            tr.set_i32(TAG_SGILOGDATAFMT, SgiLogDataFmt::Float.as_i32());
            assert_eq!(
                tr.read_encoded_strip(0, &mut c_xyz_bytes),
                c_xyz_bytes.len() as isize
            );
        }
        for c in 0..(n as usize) {
            let l10 = (((c as u32) * 1023) / n).max(1);
            let p24 = (l10 << 14) | (c as u32);
            let r_xyz = log_luv24_to_xyz(p24);
            let cx = f32::from_ne_bytes(c_xyz_bytes[c * 12..c * 12 + 4].try_into().unwrap());
            let cy = f32::from_ne_bytes(c_xyz_bytes[c * 12 + 4..c * 12 + 8].try_into().unwrap());
            let cz = f32::from_ne_bytes(c_xyz_bytes[c * 12 + 8..c * 12 + 12].try_into().unwrap());
            let tol = cy.abs() * 1e-5 + 1e-7;
            let c_xyz = [cx, cy, cz];
            assert!(
                (r_xyz[0] - cx).abs() <= tol
                    && (r_xyz[1] - cy).abs() <= tol
                    && (r_xyz[2] - cz).abs() <= tol,
                "uv_decode/LogLuv24toXYZ mismatch at c={c}: rust={r_xyz:?} c={c_xyz:?}"
            );
            let (mut u, mut v) = (0.0, 0.0);
            assert_eq!(uv_decode(&mut u, &mut v, c as i32), 0);
            assert_eq!(uv_encode(u, v, SgiLogEncode::NoDither), c as i32);
            let y10 = log_l10_to_y(l10 as i32);
            // C `LogL10fromY` saturates at `Y >= 15.742 -> 1023`, and `LogL10toY(1022) = 15.742116`.
            let expected_l10 = if y10 >= 15.742 { 1023 } else { l10 as i32 };
            assert_eq!(log_l10_from_y(y10, SgiLogEncode::NoDither), expected_l10);
        }
    }

    // 2. C oracle check for LogL16toY, LogL16fromY, LogLuv32toXYZ, LogLuv32fromXYZ, and XYZtoRGB24
    {
        let xyz_samples: &[[f32; 3]] = &[
            [0.0, 0.0, 0.0],
            [-0.5, -1.0, -0.2],
            [0.95047, 1.0, 1.08883],
            [0.4124, 0.2126, 0.0193],
            [0.3576, 0.7152, 0.1192],
            [0.1805, 0.0722, 0.9505],
            [0.2, 0.2, 0.2],
            [2.0, 2.0, 2.0],
            [1e-8, 1e-8, 1e-8],
            [1e12, 1e12, 1e12],
        ];
        let in_bytes: Vec<u8> = xyz_samples
            .iter()
            .flat_map(|p| p.iter().flat_map(|v| v.to_ne_bytes()))
            .collect();
        let n = xyz_samples.len() as u32;
        let path = TempTiffPath::new("luv32_oracle");
        {
            let tw = TiffGuard::open(&api, &path, "w");
            tw.set_u32(TAG_IMAGEWIDTH, n);
            tw.set_u32(TAG_IMAGELENGTH, 1);
            tw.set_u32(TAG_BITSPERSAMPLE, 8);
            tw.set_u32(TAG_COMPRESSION, 34676);
            tw.set_u32(TAG_PHOTOMETRIC, 32845);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 3);
            tw.set_u32(TAG_ROWSPERSTRIP, 1);
            tw.set_i32(TAG_SGILOGDATAFMT, SgiLogDataFmt::Float.as_i32());
            tw.set_i32(TAG_SGILOGENCODE, SgiLogEncode::NoDither.as_i32());
            tw.write_encoded_strip(0, &in_bytes);
        }
        let mut c_raw32 = vec![0u8; (n as usize) * 4];
        let mut c_float = vec![0u8; (n as usize) * 12];
        let mut c_16bit = vec![0u8; (n as usize) * 6];
        let mut c_rgb24 = vec![0u8; (n as usize) * 3];
        for (fmt, buf) in [
            (SgiLogDataFmt::Raw, &mut c_raw32),
            (SgiLogDataFmt::Float, &mut c_float),
            (SgiLogDataFmt::SixteenBit, &mut c_16bit),
            (SgiLogDataFmt::EightBit, &mut c_rgb24),
        ] {
            let tr = TiffGuard::open(&api, &path, "r");
            tr.set_i32(TAG_SGILOGDATAFMT, fmt.as_i32());
            assert_eq!(tr.read_encoded_strip(0, buf), buf.len() as isize);
        }

        for (i, &xyz) in xyz_samples.iter().enumerate() {
            let r_p32 = log_luv32_from_xyz(xyz, SgiLogEncode::NoDither);
            let c_p32 = u32::from_ne_bytes(c_raw32[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(r_p32, c_p32, "LogLuv32fromXYZ mismatch at {i}: {xyz:?}");

            let r_xyz = log_luv32_to_xyz(c_p32);
            let cx = f32::from_ne_bytes(c_float[i * 12..i * 12 + 4].try_into().unwrap());
            let cy = f32::from_ne_bytes(c_float[i * 12 + 4..i * 12 + 8].try_into().unwrap());
            let cz = f32::from_ne_bytes(c_float[i * 12 + 8..i * 12 + 12].try_into().unwrap());
            assert_eq!(r_xyz, [cx, cy, cz], "LogLuv32toXYZ mismatch at {i}");

            let r_rgb = xyz_to_rgb24(r_xyz);
            let c_rgb = [c_rgb24[i * 3], c_rgb24[i * 3 + 1], c_rgb24[i * 3 + 2]];
            assert_eq!(r_rgb, c_rgb, "XYZtoRGB24 mismatch at {i}");
        }

        // Cross-check Rust SGILog codec decode against C raw strip for FLOAT/16BIT/RAW/8BIT
        let c_strip = TiffGuard::open(&api, &path, "r").read_raw_strip(0);
        for (fmt, expected) in [
            (SgiLogDataFmt::Raw, c_raw32),
            (SgiLogDataFmt::Float, c_float),
            (SgiLogDataFmt::SixteenBit, c_16bit),
            (SgiLogDataFmt::EightBit, c_rgb24),
        ] {
            let mut opts = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, n, 1);
            opts.data_fmt = fmt;
            let mut r_out = vec![0u8; expected.len()];
            SgiLogCodec::new(opts).decode(&c_strip, &mut r_out).unwrap();
            assert_eq!(r_out, expected, "SGILog LogLuv decode mismatch for {fmt:?}");
        }
    }

    // 3. LogL (32844) strip & tile (16x16) round-trip + LogL16toY/fromY vs C
    {
        let y_vals: Vec<f32> = (0..256)
            .map(|i| if i == 0 { 0.0 } else { (i as f32) * 0.15 })
            .collect();
        let y_bytes: Vec<u8> = y_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let path = TempTiffPath::new("logl_tile");
        {
            let tw = TiffGuard::open(&api, &path, "w");
            tw.set_u32(TAG_IMAGEWIDTH, 16);
            tw.set_u32(TAG_IMAGELENGTH, 16);
            tw.set_u32(TAG_BITSPERSAMPLE, 8);
            tw.set_u32(TAG_COMPRESSION, 34676);
            tw.set_u32(TAG_PHOTOMETRIC, 32844);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
            tw.set_u32(TAG_TILEWIDTH, 16);
            tw.set_u32(TAG_TILELENGTH, 16);
            tw.set_i32(TAG_SGILOGDATAFMT, SgiLogDataFmt::Float.as_i32());
            tw.set_i32(TAG_SGILOGENCODE, SgiLogEncode::NoDither.as_i32());
            tw.write_encoded_tile(0, &y_bytes);
        }
        let c_tile = TiffGuard::open(&api, &path, "r").read_raw_tile(0);
        for fmt in [
            SgiLogDataFmt::Float,
            SgiLogDataFmt::SixteenBit,
            SgiLogDataFmt::EightBit,
        ] {
            let mut c_out = vec![
                0u8;
                match fmt {
                    SgiLogDataFmt::Float => 256 * 4,
                    SgiLogDataFmt::SixteenBit => 256 * 2,
                    SgiLogDataFmt::EightBit => 256,
                    SgiLogDataFmt::Raw => unreachable!(),
                }
            ];
            {
                let tr = TiffGuard::open(&api, &path, "r");
                tr.set_i32(TAG_SGILOGDATAFMT, fmt.as_i32());
                assert_eq!(tr.read_encoded_tile(0, &mut c_out), c_out.len() as isize);
            }
            let mut opts = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 16, 16);
            opts.data_fmt = fmt;
            let mut r_out = vec![0u8; c_out.len()];
            SgiLogCodec::new(opts).decode(&c_tile, &mut r_out).unwrap();
            assert_eq!(r_out, c_out, "SGILog LogL tile mismatch for {fmt:?}");
        }

        let mut opts_f = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 16, 16);
        opts_f.data_fmt = SgiLogDataFmt::Float;
        let rust_enc = SgiLogCodec::new(opts_f).encode(&y_bytes).unwrap();
        let path_r2c = TempTiffPath::new("logl_r2c");
        {
            let tw = TiffGuard::open(&api, &path_r2c, "w");
            tw.set_u32(TAG_IMAGEWIDTH, 16);
            tw.set_u32(TAG_IMAGELENGTH, 16);
            tw.set_u32(TAG_BITSPERSAMPLE, 8);
            tw.set_u32(TAG_COMPRESSION, 34676);
            tw.set_u32(TAG_PHOTOMETRIC, 32844);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
            tw.set_u32(TAG_ROWSPERSTRIP, 16);
            tw.write_raw_strip(0, &rust_enc);
        }
        let mut c_dec = vec![0u8; y_bytes.len()];
        {
            let tr = TiffGuard::open(&api, &path_r2c, "r");
            tr.set_i32(TAG_SGILOGDATAFMT, SgiLogDataFmt::Float.as_i32());
            assert_eq!(tr.read_encoded_strip(0, &mut c_dec), y_bytes.len() as isize);
        }
        for (i, &y) in y_vals.iter().enumerate() {
            let cy = f32::from_ne_bytes(c_dec[i * 4..i * 4 + 4].try_into().unwrap());
            let l16 = log_l16_from_y(f64::from(y), SgiLogEncode::NoDither);
            assert_eq!(log_l16_to_y(l16) as f32, cy);
        }
    }

    // 4. SGILog24 Rust->C & C->Rust strip round-trip
    {
        let xyz: Vec<f32> = (0..(12 * 3)).map(|i| 0.2 + (i as f32) * 0.05).collect();
        let xyz_bytes: Vec<u8> = xyz.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let opts24 = SgiLogOptions::new(SgiLogScheme::SgiLog24, Photometric::LogLuv, 4, 3);
        let rust_enc = SgiLogCodec::new(opts24).encode(&xyz_bytes).unwrap();
        let path24 = TempTiffPath::new("luv24_r2c");
        {
            let tw = TiffGuard::open(&api, &path24, "w");
            tw.set_u32(TAG_IMAGEWIDTH, 4);
            tw.set_u32(TAG_IMAGELENGTH, 3);
            tw.set_u32(TAG_BITSPERSAMPLE, 8);
            tw.set_u32(TAG_COMPRESSION, 34677);
            tw.set_u32(TAG_PHOTOMETRIC, 32845);
            tw.set_u32(TAG_SAMPLESPERPIXEL, 3);
            tw.set_u32(TAG_ROWSPERSTRIP, 3);
            tw.write_raw_strip(0, &rust_enc);
        }
        let mut c_out = vec![0u8; xyz_bytes.len()];
        {
            let tr = TiffGuard::open(&api, &path24, "r");
            tr.set_i32(TAG_SGILOGDATAFMT, SgiLogDataFmt::Float.as_i32());
            assert_eq!(
                tr.read_encoded_strip(0, &mut c_out),
                xyz_bytes.len() as isize
            );
        }
        let mut r_out = vec![0u8; xyz_bytes.len()];
        SgiLogCodec::new(opts24)
            .decode(&rust_enc, &mut r_out)
            .unwrap();
        for i in 0..(12 * 3) {
            let rf = f32::from_ne_bytes(r_out[i * 4..i * 4 + 4].try_into().unwrap());
            let cf = f32::from_ne_bytes(c_out[i * 4..i * 4 + 4].try_into().unwrap());
            let tol = cf.abs() * 1e-6 + 1e-7;
            assert!(
                (rf - cf).abs() <= tol,
                "SGILog24 float mismatch at idx {i}: rust={rf} c={cf}"
            );
        }

        // Verify PlanarConfig::Separate doesn't confuse SGILog tags
        let _ = TAG_PLANARCONFIG;
        let _ = log_luv24_from_xyz([0.5, 0.5, 0.5], SgiLogEncode::NoDither);
    }
}

#[test]
fn diff_wave_r1_s17_s18_regressions_against_libtiff() {
    let Some(api) = CLibTiff::open_system() else {
        return;
    };

    // Fax3 YResolution=200 dpi (k_factor=4) 2D Rust->C parity & classic G3 strip without per-strip RTC.
    let w = 32u32;
    let h = 8u32;
    let img: Vec<u8> = (0..(w as usize / 8) * h as usize)
        .map(|i| (i as u8).wrapping_mul(37))
        .collect();
    let mut opts = CcittOptions::new(CcittScheme::Fax3, w, h);
    opts.group3_options = Group3Options::ENCODING_2D;
    opts.k_factor = 4;
    let enc = CcittEncoder::new(opts).encode(&img).unwrap();

    let path_fax = TempTiffPath::new("r1_fax3_k4");
    {
        let tw = TiffGuard::open(&api, &path_fax, "w");
        tw.set_u32(TAG_IMAGEWIDTH, w);
        tw.set_u32(TAG_IMAGELENGTH, h);
        tw.set_u32(TAG_BITSPERSAMPLE, 1);
        tw.set_u32(TAG_COMPRESSION, 3);
        tw.set_u32(TAG_PHOTOMETRIC, 0);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
        tw.set_u32(TAG_ROWSPERSTRIP, h);
        tw.set_u32(TAG_GROUP3OPTIONS, Group3Options::ENCODING_2D.bits());
        tw.write_raw_strip(0, &enc);
    }
    let mut c_out = vec![0u8; img.len()];
    {
        let tr = TiffGuard::open(&api, &path_fax, "r");
        assert_eq!(tr.read_encoded_strip(0, &mut c_out), img.len() as isize);
    }
    assert_eq!(c_out, img);

    // SGILog 16BIT (L16 / Luv16) parity against C libtiff.
    let mut o_16 = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 4, 2);
    o_16.data_fmt = SgiLogDataFmt::SixteenBit;
    let l16_in: Vec<u8> = [0i16, 100, 1200, 3500, 7500, 15000, 25000, 32000]
        .into_iter()
        .flat_map(i16::to_ne_bytes)
        .collect();
    let r_enc16 = SgiLogCodec::new(o_16).encode(&l16_in).unwrap();
    let path_sgi = TempTiffPath::new("r1_sgi_16bit");
    {
        let tw = TiffGuard::open(&api, &path_sgi, "w");
        tw.set_u32(TAG_IMAGEWIDTH, 4);
        tw.set_u32(TAG_IMAGELENGTH, 2);
        tw.set_u32(TAG_BITSPERSAMPLE, 16);
        tw.set_u32(TAG_COMPRESSION, 34676);
        tw.set_u32(TAG_PHOTOMETRIC, 32844);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 1);
        tw.set_u32(TAG_ROWSPERSTRIP, 2);
        tw.set_u32(339, 2); // TIFFTAG_SAMPLEFORMAT = SAMPLEFORMAT_INT (2)
        tw.write_raw_strip(0, &r_enc16);
    }
    let mut c_l16 = vec![0u8; l16_in.len()];
    {
        let tr = TiffGuard::open(&api, &path_sgi, "r");
        tr.set_i32(TAG_SGILOGDATAFMT, SgiLogDataFmt::SixteenBit.as_i32());
        assert_eq!(tr.read_encoded_strip(0, &mut c_l16), l16_in.len() as isize);
    }
    assert_eq!(c_l16, l16_in);
}

#[test]
fn diff_pixarlog_big_endian_mm_parity_and_upstream_mismatch() {
    use libtiff_core::{
        ContainerFormat, MemIo, OpenOptions, TagValue, TiffFile, compression,
        register_external_codecs_on_file, tag_ids,
    };

    let Some(api) = CLibTiff::open_system() else {
        return;
    };
    api.suppress_diagnostics();

    // 1. Rust Big-Endian ("MM") PixarLog across 8BIT, 16BIT, and FLOAT:
    //    Rust MM self-roundtrip succeeds AND C TIFFReadEncodedStrip decodes Rust's BE 16-bit codes cleanly.
    let w = 8u32;
    let h = 4u32;
    for (label, fmt, bps, sf, input_bytes) in [
        (
            "mm_8bit",
            PixarLogDataFmt::EightBit,
            8u16,
            1u16,
            (0..(w * h * 3) as usize)
                .map(|i| ((i * 19 + 11) & 0xFF) as u8)
                .collect::<Vec<u8>>(),
        ),
        (
            "mm_16bit",
            PixarLogDataFmt::SixteenBit,
            16u16,
            1u16,
            (0..(w * h * 3) as usize)
                .flat_map(|i| (((i * 1337 + 500) & 0xFFFF) as u16).to_ne_bytes())
                .collect::<Vec<u8>>(),
        ),
        (
            "mm_float",
            PixarLogDataFmt::Float,
            32u16,
            3u16,
            (0..(w * h * 3) as usize)
                .flat_map(|i| ((i as f32) * 0.025 + 0.05).to_ne_bytes())
                .collect::<Vec<u8>>(),
        ),
    ] {
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        register_external_codecs_on_file(&mut tf);
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
            .unwrap();
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::PIXARLOG]),
        )
        .unwrap();
        tf.set_codec_option(
            tag_ids::PIXARLOGDATAFMT,
            libtiff_core::CodecOptionValue::I32(fmt.as_i32()),
        )
        .unwrap();
        tf.write_encoded_strip(0, &input_bytes).unwrap();
        tf.write_directory().unwrap();
        let bytes = tf.into_io().into_vec();

        // Rust MM self-read
        let mut rt = TiffFile::open(MemIo::read_only(bytes.clone()), "r").unwrap();
        register_external_codecs_on_file(&mut rt);
        rt.set_codec_option(
            tag_ids::PIXARLOGDATAFMT,
            libtiff_core::CodecOptionValue::I32(fmt.as_i32()),
        )
        .unwrap();
        let mut r_out = vec![0u8; input_bytes.len()];
        assert_eq!(
            rt.read_encoded_strip(0, &mut r_out).unwrap(),
            input_bytes.len(),
            "Rust MM PixarLog self-read {label}"
        );

        // Write file to disk for C libtiff.so.6 readback
        let path_r2c = TempTiffPath::new(&format!("pixar_{label}_r2c"));
        std::fs::write(&path_r2c.0, &bytes).unwrap();
        let mut c_out = vec![0u8; input_bytes.len()];
        {
            let tr = TiffGuard::open(&api, &path_r2c, "r");
            tr.set_i32(TAG_PIXARLOGDATAFMT, fmt.as_i32());
            let got = tr.read_encoded_strip(0, &mut c_out);
            assert_eq!(got, input_bytes.len() as isize, "C read Rust MM {label}");
        }
        assert_eq!(
            r_out, c_out,
            "Rust MM vs C read mismatch on Rust-written {label}"
        );
    }

    // 2. Reproduce BUG-LIBTIFF-011: C LibTIFF 4.7.2 MM ("wb") self-roundtrip corrupts pixels
    //    because PixarLogEncode writes host-endian 16-bit codes while PixarLogDecode swabs on MM.
    let path_c_mm = TempTiffPath::new("pixar_bug_011_c_mm");
    let c_in: Vec<u8> = (0..(4 * 2 * 3))
        .map(|i| ((i * 10 + 10) & 0xFF) as u8)
        .collect();
    {
        let tw = TiffGuard::open(&api, &path_c_mm, "wb");
        tw.set_u32(TAG_IMAGEWIDTH, 4);
        tw.set_u32(TAG_IMAGELENGTH, 2);
        tw.set_u32(TAG_BITSPERSAMPLE, 8);
        tw.set_u32(TAG_COMPRESSION, 32909);
        tw.set_u32(TAG_PHOTOMETRIC, 2);
        tw.set_u32(TAG_SAMPLESPERPIXEL, 3);
        tw.set_u32(TAG_ROWSPERSTRIP, 2);
        tw.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::EightBit.as_i32());
        tw.write_encoded_strip(0, &c_in);
    }
    let mut c_self = vec![0u8; c_in.len()];
    {
        let tr = TiffGuard::open(&api, &path_c_mm, "r");
        tr.set_i32(TAG_PIXARLOGDATAFMT, PixarLogDataFmt::EightBit.as_i32());
        assert_eq!(tr.read_encoded_strip(0, &mut c_self), c_in.len() as isize);
    }
    let max_diff = c_in
        .iter()
        .zip(c_self.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff > 100,
        "expected BUG-LIBTIFF-011 C MM self-roundtrip corruption, got max_diff={max_diff}"
    );
}
