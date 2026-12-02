// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential verification comparing `libtiff-cabi` exports directly against system
//! `/usr/lib/x86_64-linux-gnu/libtiff.so.6`.

#![allow(unsafe_code, clippy::cast_possible_truncation)]

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use diff_harness::DynLibrary;
use tiff::abi_types::{
    Tiff, TiffCieLabToRgb, TiffDataTypeRaw, TiffDisplay, TiffYCbCrToRgb, TmsizeT,
};
use tiff::*;

static DIFF_CNT: AtomicUsize = AtomicUsize::new(0);

fn load_system_libtiff() -> Option<DynLibrary> {
    DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libtiff.so.6", "libtiff.so.6"]).ok()
}

fn temp_pair(tag: &str) -> ((std::path::PathBuf, CString), (std::path::PathBuf, CString)) {
    let dir = std::env::temp_dir().join("libtiff_cabi_diff_tests");
    let _ = std::fs::create_dir_all(&dir);
    let n = DIFF_CNT.fetch_add(1, Ordering::Relaxed);
    let p_rs = dir.join(format!("{}_{tag}_rs_{n}.tif", std::process::id()));
    let p_c = dir.join(format!("{}_{tag}_c_{n}.tif", std::process::id()));
    let _ = std::fs::remove_file(&p_rs);
    let _ = std::fs::remove_file(&p_c);
    let crs = CString::new(p_rs.to_str().unwrap()).unwrap();
    let cc = CString::new(p_c.to_str().unwrap()).unwrap();
    ((p_rs, crs), (p_c, cc))
}

#[test]
fn differential_datawidth_math_and_colorimetry() {
    let Some(sys) = load_system_libtiff() else {
        return;
    };

    // SAFETY: Symbols resolved from system `libtiff.so.6` match `<tiffio.h>` signatures.
    unsafe {
        let c_data_width: extern "C" fn(c_int) -> c_int = *sys.symbol("TIFFDataWidth").unwrap();
        let c_clamp: extern "C" fn(f64) -> u32 = *sys.symbol("_TIFFClampDoubleToUInt32").unwrap();
        let c_mul32: unsafe extern "C" fn(*mut Tiff, u32, u32, *const c_char) -> u32 =
            *sys.symbol("_TIFFMultiply32").unwrap();
        let c_mul64: unsafe extern "C" fn(*mut Tiff, u64, u64, *const c_char) -> u64 =
            *sys.symbol("_TIFFMultiply64").unwrap();
        let c_row64: unsafe extern "C" fn(*mut Tiff, u32, u16, u16, *const c_char) -> u64 =
            *sys.symbol("_TIFFComputeRowSize64").unwrap();

        for dt in 0..=20i32 {
            assert_eq!(
                TIFFDataWidth(TiffDataTypeRaw(dt.cast_unsigned())),
                c_data_width(dt),
                "dt={dt}"
            );
        }
        for &val in &[-10.5, 0.0, 42.9, f64::from(u32::MAX), 1e20, f64::NAN] {
            assert_eq!(_TIFFClampDoubleToUInt32(val), c_clamp(val), "val={val:?}");
        }
        assert_eq!(
            _TIFFMultiply32(ptr::null_mut(), 123, 456, c"d".as_ptr()),
            c_mul32(ptr::null_mut(), 123, 456, c"d".as_ptr())
        );
        assert_eq!(
            _TIFFMultiply64(ptr::null_mut(), 1u64 << 20, 1u64 << 20, c"d".as_ptr()),
            c_mul64(ptr::null_mut(), 1u64 << 20, 1u64 << 20, c"d".as_ptr())
        );
        for (w, spp, bps) in [(1, 1, 1), (10, 1, 1), (13, 3, 8), (17, 4, 16)] {
            assert_eq!(
                _TIFFComputeRowSize64(ptr::null_mut(), w, spp, bps, c"d".as_ptr()),
                c_row64(ptr::null_mut(), w, spp, bps, c"d".as_ptr())
            );
        }

        // YCbCr Init + Pixel parity
        let c_yinit: unsafe extern "C" fn(*mut TiffYCbCrToRgb, *const f32, *const f32) -> c_int =
            *sys.symbol("TIFFYCbCrToRGBInit").unwrap();
        let c_yconv: unsafe extern "C" fn(
            *mut TiffYCbCrToRgb,
            u32,
            i32,
            i32,
            *mut u32,
            *mut u32,
            *mut u32,
        ) = *sys.symbol("TIFFYCbCrtoRGB").unwrap();
        let sz = TiffYCbCrToRgb::required_single_buffer_bytes();
        let mut buf_rs = vec![0u64; sz.div_ceil(8)];
        let mut buf_c = vec![0u64; sz.div_ceil(8)];
        let luma = [0.299f32, 0.587, 0.114];
        let rbw = [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0];
        assert_eq!(
            TIFFYCbCrToRGBInit(buf_rs.as_mut_ptr().cast(), luma.as_ptr(), rbw.as_ptr()),
            c_yinit(buf_c.as_mut_ptr().cast(), luma.as_ptr(), rbw.as_ptr())
        );
        for &(y, cb, cr) in &[
            (0u32, 128i32, 128i32),
            (128, 128, 128),
            (200, 100, 180),
            (255, 0, 255),
        ] {
            let (mut r1, mut g1, mut b1) = (0u32, 0u32, 0u32);
            let (mut r2, mut g2, mut b2) = (0u32, 0u32, 0u32);
            TIFFYCbCrtoRGB(
                buf_rs.as_mut_ptr().cast(),
                y,
                cb,
                cr,
                &raw mut r1,
                &raw mut g1,
                &raw mut b1,
            );
            c_yconv(
                buf_c.as_mut_ptr().cast(),
                y,
                cb,
                cr,
                &raw mut r2,
                &raw mut g2,
                &raw mut b2,
            );
            assert_eq!((r1, g1, b1), (r2, g2, b2));
        }

        // CIELab parity
        let c_lab_init: unsafe extern "C" fn(
            *mut TiffCieLabToRgb,
            *const TiffDisplay,
            *mut f32,
        ) -> c_int = *sys.symbol("TIFFCIELabToRGBInit").unwrap();
        let c_lab_xyz: unsafe extern "C" fn(
            *mut TiffCieLabToRgb,
            u32,
            i32,
            i32,
            *mut f32,
            *mut f32,
            *mut f32,
        ) = *sys.symbol("TIFFCIELabToXYZ").unwrap();
        let c_xyz_rgb: unsafe extern "C" fn(
            *mut TiffCieLabToRgb,
            f32,
            f32,
            f32,
            *mut u32,
            *mut u32,
            *mut u32,
        ) = *sys.symbol("TIFFXYZToRGB").unwrap();
        let disp = TiffDisplay {
            d_mat: [
                [3.241, -1.5374, -0.4986],
                [-0.9692, 1.876, 0.0416],
                [0.0556, -0.204, 1.057],
            ],
            d_ycr: 100.0,
            d_ycg: 100.0,
            d_ycb: 100.0,
            d_vrwr: 255,
            d_vrwg: 255,
            d_vrwb: 255,
            d_y0r: 1.0,
            d_y0g: 1.0,
            d_y0b: 1.0,
            d_gamma_r: 2.4,
            d_gamma_g: 2.4,
            d_gamma_b: 2.4,
        };
        let mut rw = [96.4250f32, 100.0, 82.4680];
        let mut lab_rs = std::mem::MaybeUninit::<TiffCieLabToRgb>::zeroed();
        let mut lab_c = std::mem::MaybeUninit::<TiffCieLabToRgb>::zeroed();
        assert_eq!(
            TIFFCIELabToRGBInit(lab_rs.as_mut_ptr(), &raw const disp, rw.as_mut_ptr()),
            0
        );
        assert_eq!(
            c_lab_init(lab_c.as_mut_ptr(), &raw const disp, rw.as_mut_ptr()),
            0
        );
        let (mut x1, mut y1, mut z1) = (0.0f32, 0.0f32, 0.0f32);
        let (mut x2, mut y2, mut z2) = (0.0f32, 0.0f32, 0.0f32);
        TIFFCIELabToXYZ(
            lab_rs.as_mut_ptr(),
            150,
            20,
            -15,
            &raw mut x1,
            &raw mut y1,
            &raw mut z1,
        );
        c_lab_xyz(
            lab_c.as_mut_ptr(),
            150,
            20,
            -15,
            &raw mut x2,
            &raw mut y2,
            &raw mut z2,
        );
        assert!((x1 - x2).abs() < 1e-4 && (y1 - y2).abs() < 1e-4 && (z1 - z2).abs() < 1e-4);
        let (mut r1, mut g1, mut b1) = (0u32, 0u32, 0u32);
        let (mut r2, mut g2, mut b2) = (0u32, 0u32, 0u32);
        TIFFXYZToRGB(
            lab_rs.as_mut_ptr(),
            x1,
            y1,
            z1,
            &raw mut r1,
            &raw mut g1,
            &raw mut b1,
        );
        c_xyz_rgb(
            lab_c.as_mut_ptr(),
            x2,
            y2,
            z2,
            &raw mut r2,
            &raw mut g2,
            &raw mut b2,
        );
        assert_eq!((r1, g1, b1), (r2, g2, b2));
    }
}

#[test]
fn differential_write_read_rgba_cross_interoperability() {
    let Some(sys) = load_system_libtiff() else {
        return;
    };
    let ((p_rs, c_rs), (p_c, c_c)) = temp_pair("interop");

    // SAFETY: Cross-reads files produced by C `libtiff.so.6` with Rust `libtiff-cabi` and vice versa.
    unsafe {
        let c_open: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut Tiff =
            *sys.symbol("TIFFOpen").unwrap();
        let c_close: unsafe extern "C" fn(*mut Tiff) = *sys.symbol("TIFFClose").unwrap();
        let c_set: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            *sys.symbol("TIFFSetField").unwrap();
        let c_get: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            *sys.symbol("TIFFGetField").unwrap();
        let c_write_scan: unsafe extern "C" fn(*mut Tiff, *mut c_void, u32, u16) -> c_int =
            *sys.symbol("TIFFWriteScanline").unwrap();
        let c_read_rgba: unsafe extern "C" fn(*mut Tiff, u32, u32, *mut u32, c_int) -> c_int =
            *sys.symbol("TIFFReadRGBAImage").unwrap();

        let rs_set: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFSetField);
        let rs_get: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFGetField);

        // 1) Rust writes LZW RGB TIFF -> C reads and converts RGBA
        let tr = TIFFOpen(c_rs.as_ptr(), c"w".as_ptr());
        assert!(!tr.is_null());
        rs_set(tr, 256, 8u32);
        rs_set(tr, 257, 4u32);
        rs_set(tr, 258, 8u32);
        rs_set(tr, 277, 3u32);
        rs_set(tr, 262, 2u32);
        rs_set(tr, 284, 1u32);
        rs_set(tr, 259, 5u32);
        rs_set(tr, 278, 2u32);
        for y in 0..4u32 {
            let mut row = [0u8; 24];
            for (i, b) in row.iter_mut().enumerate() {
                *b = ((y * 19 + i as u32 * 7) & 0xFF) as u8;
            }
            assert_eq!(TIFFWriteScanline(tr, row.as_mut_ptr().cast(), y, 0), 1);
        }
        TIFFClose(tr);

        let cr = c_open(c_rs.as_ptr(), c"r".as_ptr());
        assert!(!cr.is_null());
        let mut rgba_by_c = vec![0u32; 32];
        assert_eq!(c_read_rgba(cr, 8, 4, rgba_by_c.as_mut_ptr(), 1), 1);
        c_close(cr);

        let rr = TIFFOpen(c_rs.as_ptr(), c"r".as_ptr());
        let mut rgba_by_rs = vec![0u32; 32];
        assert_eq!(TIFFReadRGBAImage(rr, 8, 4, rgba_by_rs.as_mut_ptr(), 1), 1);
        TIFFClose(rr);
        assert_eq!(rgba_by_rs, rgba_by_c);

        // 2) C writes PackBits Gray TIFF -> Rust reads and checks tags & pixels
        let tw = c_open(c_c.as_ptr(), c"w".as_ptr());
        assert!(!tw.is_null());
        c_set(tw, 256, 8u32);
        c_set(tw, 257, 4u32);
        c_set(tw, 258, 8u32);
        c_set(tw, 277, 1u32);
        c_set(tw, 262, 1u32);
        c_set(tw, 259, 32773u32);
        c_set(tw, 270, c"FromC".as_ptr());
        for y in 0..4u32 {
            let mut row = [0u8; 8];
            for (i, b) in row.iter_mut().enumerate() {
                *b = (y as u8) * 40 + (i as u8) * 5;
            }
            assert_eq!(c_write_scan(tw, row.as_mut_ptr().cast(), y, 0), 1);
        }
        c_close(tw);

        let rr2 = TIFFOpen(c_c.as_ptr(), c"r".as_ptr());
        let cr2 = c_open(c_c.as_ptr(), c"r".as_ptr());
        assert!(!rr2.is_null() && !cr2.is_null());
        let mut desc_rs: *const c_char = ptr::null();
        let mut desc_c: *const c_char = ptr::null();
        assert_eq!(rs_get(rr2, 270, &raw mut desc_rs), 1);
        assert_eq!(c_get(cr2, 270, &raw mut desc_c), 1);
        assert_eq!(CStr::from_ptr(desc_rs), CStr::from_ptr(desc_c));
        let mut g_rs = vec![0u32; 32];
        let mut g_c = vec![0u32; 32];
        assert_eq!(TIFFReadRGBAImage(rr2, 8, 4, g_rs.as_mut_ptr(), 1), 1);
        assert_eq!(c_read_rgba(cr2, 8, 4, g_c.as_mut_ptr(), 1), 1);
        assert_eq!(g_rs, g_c);
        assert_eq!(TIFFScanlineSize(rr2), 8 as TmsizeT);
        TIFFClose(rr2);
        c_close(cr2);
    }

    let _ = std::fs::remove_file(p_rs);
    let _ = std::fs::remove_file(p_c);
}

#[test]
fn differential_wave3b_cabi_parity() {
    let Some(sys) = load_system_libtiff() else {
        return;
    };
    let ((p_rs, c_rs), (p_c, c_c)) = temp_pair("wave3b_parity");

    // SAFETY: Compares C `libtiff.so.6` and Rust `libtiff-cabi` side by side on Wave 3B behaviors.
    unsafe {
        let c_open: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut Tiff =
            *sys.symbol("TIFFOpen").unwrap();
        let c_close: unsafe extern "C" fn(*mut Tiff) = *sys.symbol("TIFFClose").unwrap();
        let c_set: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            *sys.symbol("TIFFSetField").unwrap();
        let c_get: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            *sys.symbol("TIFFGetField").unwrap();
        let c_unset: unsafe extern "C" fn(*mut Tiff, u32) -> c_int =
            *sys.symbol("TIFFUnsetField").unwrap();
        let c_write_scan: unsafe extern "C" fn(*mut Tiff, *mut c_void, u32, u16) -> c_int =
            *sys.symbol("TIFFWriteScanline").unwrap();
        let c_read_scan: unsafe extern "C" fn(*mut Tiff, *mut c_void, u32, u16) -> c_int =
            *sys.symbol("TIFFReadScanline").unwrap();
        let c_write_dir: unsafe extern "C" fn(*mut Tiff) -> c_int =
            *sys.symbol("TIFFWriteDirectory").unwrap();
        let c_set_subdir: unsafe extern "C" fn(*mut Tiff, u64) -> c_int =
            *sys.symbol("TIFFSetSubDirectory").unwrap();
        let c_msb: unsafe extern "C" fn(*mut Tiff) -> c_int = *sys.symbol("TIFFIsMSB2LSB").unwrap();
        let c_tag_cnt: unsafe extern "C" fn(*mut Tiff) -> c_int =
            *sys.symbol("TIFFGetTagListCount").unwrap();
        let c_rgba_ok: unsafe extern "C" fn(*mut Tiff, *mut c_char) -> c_int =
            *sys.symbol("TIFFRGBAImageOK").unwrap();
        let c_rgba_begin: unsafe extern "C" fn(
            *mut tiff::abi_types::TiffRgbaImage,
            *mut Tiff,
            c_int,
            *mut c_char,
        ) -> c_int = *sys.symbol("TIFFRGBAImageBegin").unwrap();
        let c_rgba_end: unsafe extern "C" fn(*mut tiff::abi_types::TiffRgbaImage) =
            *sys.symbol("TIFFRGBAImageEnd").unwrap();
        let c_rgba_orient: unsafe extern "C" fn(
            *mut Tiff,
            u32,
            u32,
            *mut u32,
            c_int,
            c_int,
        ) -> c_int = *sys.symbol("TIFFReadRGBAImageOriented").unwrap();

        let c_is_configured: extern "C" fn(u16) -> c_int =
            *sys.symbol("TIFFIsCODECConfigured").unwrap();
        let c_find_codec: unsafe extern "C" fn(u16) -> *const tiff::abi_types::TiffCodec =
            *sys.symbol("TIFFFindCODEC").unwrap();

        let rs_set: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFSetField);
        let rs_get: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFGetField);

        // 1) NeXT codec ID parity & mode flags L/B/H + UnsetField + TagListCount
        assert_eq!(TIFFIsCODECConfigured(32766), c_is_configured(32766));
        assert_eq!(TIFFIsCODECConfigured(9), c_is_configured(9));
        let rs_next = TIFFFindCODEC(32766);
        let c_next = c_find_codec(32766);
        assert!(!rs_next.is_null() && !c_next.is_null());
        assert_eq!(
            CStr::from_ptr((*rs_next).name),
            CStr::from_ptr((*c_next).name)
        );
        let ((p_lsb_rs, c_lsb_rs), (p_lsb_c, c_lsb_c)) = temp_pair("wave3b_lsb");
        for &(mode, exp_msb) in &[
            (c"wL".as_ptr(), 0),
            (c"wB".as_ptr(), 1),
            (c"wH".as_ptr(), 1),
        ] {
            let mlr = TIFFOpen(c_lsb_rs.as_ptr(), mode);
            let mlc = c_open(c_lsb_c.as_ptr(), mode);
            assert!(!mlr.is_null() && !mlc.is_null());
            assert_eq!(TIFFIsMSB2LSB(mlr), exp_msb);
            assert_eq!(TIFFIsMSB2LSB(mlr), c_msb(mlc));
            TIFFClose(mlr);
            c_close(mlc);
        }
        let _ = std::fs::remove_file(p_lsb_rs);
        let _ = std::fs::remove_file(p_lsb_c);

        let tr = TIFFOpen(c_rs.as_ptr(), c"w".as_ptr());
        let tc = c_open(c_c.as_ptr(), c"w".as_ptr());
        assert!(!tr.is_null() && !tc.is_null());
        assert_eq!(TIFFGetTagListCount(tr), c_tag_cnt(tc));
        assert_eq!(TIFFUnsetField(tr, 315), c_unset(tc, 315));
        assert_eq!(TIFFUnsetField(tr, 99999), c_unset(tc, 99999));

        // 4-sample RGB without ExtraSamples + SubIFD chaining
        for &(t, set_fn, wr_fn, wd_fn) in &[
            (
                tr,
                rs_set,
                TIFFWriteScanline
                    as unsafe extern "C" fn(*mut Tiff, *mut c_void, u32, u16) -> c_int,
                TIFFWriteDirectory as unsafe extern "C" fn(*mut Tiff) -> c_int,
            ),
            (tc, c_set, c_write_scan, c_write_dir),
        ] {
            set_fn(t, 256, 2u32);
            set_fn(t, 257, 1u32);
            set_fn(t, 258, 8u32);
            set_fn(t, 277, 4u32);
            set_fn(t, 262, 2u32);
            set_fn(t, 284, 1u32);
            let zeros = [0u64; 1];
            set_fn(t, 330, 1u32, zeros.as_ptr());
            let mut row = [10u8, 20, 30, 255, 40, 50, 60, 128];
            assert_eq!(wr_fn(t, row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(wd_fn(t), 1);
            set_fn(t, 256, 2u32);
            set_fn(t, 257, 1u32);
            set_fn(t, 258, 8u32);
            set_fn(t, 277, 1u32);
            set_fn(t, 262, 1u32);
            let mut sub_row = [91u8, 92];
            assert_eq!(wr_fn(t, sub_row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(wd_fn(t), 1);
        }
        TIFFClose(tr);
        c_close(tc);

        // Cross-check C opening Rust SubIFD file & Rust opening C SubIFD file
        let cr = c_open(c_rs.as_ptr(), c"r".as_ptr());
        let rr = TIFFOpen(c_c.as_ptr(), c"r".as_ptr());
        assert!(!cr.is_null() && !rr.is_null());

        let mut emsg_rs = [0 as c_char; 1024];
        let mut emsg_c = [0 as c_char; 1024];
        assert_eq!(
            TIFFRGBAImageOK(rr, emsg_rs.as_mut_ptr()),
            c_rgba_ok(cr, emsg_c.as_mut_ptr())
        );

        let mut img_rs = tiff::abi_types::TiffRgbaImage::default();
        let mut img_c = tiff::abi_types::TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut img_rs, rr, 1, emsg_rs.as_mut_ptr()),
            1
        );
        assert_eq!(c_rgba_begin(&raw mut img_c, cr, 1, emsg_c.as_mut_ptr()), 1);
        assert_eq!(img_rs.alpha, img_c.alpha);
        assert_eq!(img_rs.is_contig, img_c.is_contig);
        TIFFRGBAImageEnd(&raw mut img_rs);
        c_rgba_end(&raw mut img_c);

        // Orientation 99 fallback parity
        let mut px_rs = [0u32; 2];
        let mut px_c = [0u32; 2];
        assert_eq!(
            TIFFReadRGBAImageOriented(rr, 2, 1, px_rs.as_mut_ptr(), 99, 0),
            c_rgba_orient(cr, 2, 1, px_c.as_mut_ptr(), 99, 0)
        );
        assert_eq!(px_rs, px_c);

        // Read SubIFD from each other's files
        let (mut ns_rs, mut ns_c) = (0u16, 0u16);
        let (mut off_rs, mut off_c): (*const u64, *const u64) = (ptr::null(), ptr::null());
        assert_eq!(rs_get(rr, 330, &raw mut ns_rs, &raw mut off_rs), 1);
        assert_eq!(c_get(cr, 330, &raw mut ns_c, &raw mut off_c), 1);
        assert_eq!((ns_rs, ns_c), (1, 1));
        assert_eq!(TIFFSetSubDirectory(rr, *off_rs), 1);
        assert_eq!(c_set_subdir(cr, *off_c), 1);
        let (mut b_rs, mut b_c) = ([0u8; 2], [0u8; 2]);
        assert_eq!(TIFFReadScanline(rr, b_rs.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(c_read_scan(cr, b_c.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(b_rs, [91, 92]);
        assert_eq!(b_c, [91, 92]);

        TIFFClose(rr);
        c_close(cr);
    }

    let _ = std::fs::remove_file(p_rs);
    let _ = std::fs::remove_file(p_c);
}
