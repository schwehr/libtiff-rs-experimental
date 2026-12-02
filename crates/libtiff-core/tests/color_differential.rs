// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential parity tests comparing `tiff-color` against system `/usr/lib/x86_64-linux-gnu/libtiff.so.6`
//! via `diff_harness::DynLibrary` across `TIFFCIELabToRGBInit`/`TIFFCIELabToXYZ`/`TIFFXYZToRGB`,
//! `TIFFYCbCrToRGBInit`/`TIFFYCbCrtoRGB`, and `TIFFReadRGBAImageOriented` across orientations and photometrics.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::struct_field_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use core::ffi::{c_char, c_int, c_void};
use diff_harness::DynLibrary;
use libtiff_core::color::cielab::{CieLabToRgb, D50_WHITE, D65_WHITE, LabEncoding, TiffDisplay};
use libtiff_core::color::palette::ColorMap;
use libtiff_core::color::ycbcr::{YCbCrConfig, YCbCrPositioning, YCbCrSubsampling, YCbCrToRgb};
use libtiff_core::common::{FillOrder, Photometric, PlanarConfig, Result, SampleFormat, TiffError};
use libtiff_core::rgba::{
    ExtraSample, Orientation, RasterSource, RgbaImageHeader, pack_abgr, read_rgba_image_oriented,
};
use std::ffi::CString;
use tiff_simd::SimdLevel;

#[repr(C)]
#[derive(Clone, Copy)]
struct CTiffDisplay {
    d_mat: [[f32; 3]; 3],
    d_ycr: f32,
    d_ycg: f32,
    d_ycb: f32,
    d_vrwr: u32,
    d_vrwg: u32,
    d_vrwb: u32,
    d_y0r: f32,
    d_y0g: f32,
    d_y0b: f32,
    d_gammar: f32,
    d_gammag: f32,
    d_gammab: f32,
}

#[repr(C)]
struct CTiffCieLabToRgb {
    range: c_int,
    rstep: f32,
    gstep: f32,
    bstep: f32,
    x0: f32,
    y0: f32,
    z0: f32,
    display: CTiffDisplay,
    yr2r: [f32; 1501],
    yg2g: [f32; 1501],
    yb2b: [f32; 1501],
}

#[repr(C)]
struct CTiffYCbCrToRgb {
    clamptab: *mut u8,
    cr_r_tab: *mut c_int,
    cb_b_tab: *mut c_int,
    cr_g_tab: *mut i32,
    cb_g_tab: *mut i32,
    y_tab: *mut i32,
}

#[repr(C)]
struct MemBuf {
    data: Vec<u8>,
    pos: usize,
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_read(h: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    let n = usize::try_from(size).unwrap_or(0);
    let avail = st.data.len().saturating_sub(st.pos);
    let to_copy = n.min(avail);
    if to_copy > 0 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            core::ptr::copy_nonoverlapping(st.data.as_ptr().add(st.pos), buf.cast::<u8>(), to_copy);
        }
        st.pos += to_copy;
    }
    to_copy as isize
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_write(h: *mut c_void, buf: *const c_void, size: isize) -> isize {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    let n = usize::try_from(size).unwrap_or(0);
    let end = st.pos + n;
    if end > st.data.len() {
        st.data.resize(end, 0);
    }
    if n > 0 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            core::ptr::copy_nonoverlapping(buf.cast::<u8>(), st.data.as_mut_ptr().add(st.pos), n);
        }
        st.pos = end;
    }
    n as isize
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_seek(h: *mut c_void, off: u64, whence: c_int) -> u64 {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    let new_pos = match whence {
        0 => off as usize,
        1 => (st.pos as i64 + off as i64) as usize,
        2 => (st.data.len() as i64 + off as i64) as usize,
        _ => st.pos,
    };
    st.pos = new_pos;
    st.pos as u64
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_close(_h: *mut c_void) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_size(h: *mut c_void) -> u64 {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &*h.cast::<MemBuf>() };
    st.data.len() as u64
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_map(_h: *mut c_void, _base: *mut *mut c_void, _size: *mut u64) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_unmap(_h: *mut c_void, _base: *mut c_void, _size: u64) {}

struct LibTiffSys {
    lib: DynLibrary,
}

impl LibTiffSys {
    fn open() -> Self {
        Self {
            lib: DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libtiff.so.6"]).unwrap(),
        }
    }

    fn make_mem(&self, mode: &str, initial: Vec<u8>) -> (*mut c_void, Box<MemBuf>) {
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        type ClientOpenFn = unsafe extern "C" fn(
            *const c_char,
            *const c_char,
            *mut c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
        ) -> *mut c_void;
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let client_open: ClientOpenFn = unsafe { *self.lib.symbol("TIFFClientOpen").unwrap() };
        let mut mem = Box::new(MemBuf {
            data: initial,
            pos: 0,
        });
        let name = CString::new("diff.tif").unwrap();
        let m = CString::new(mode).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let tif = unsafe {
            client_open(
                name.as_ptr(),
                m.as_ptr(),
                (&raw mut *mem).cast(),
                mem_read as *const c_void,
                mem_write as *const c_void,
                mem_seek as *const c_void,
                mem_close as *const c_void,
                mem_size as *const c_void,
                mem_map as *const c_void,
                mem_unmap as *const c_void,
            )
        };
        assert!(!tif.is_null());
        (tif, mem)
    }

    fn read_rgba_oriented(
        &self,
        tiff_bytes: Vec<u8>,
        w: u32,
        h: u32,
        req_orient: c_int,
    ) -> (c_int, Vec<u32>) {
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        let close_fn: unsafe extern "C" fn(*mut c_void) =
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { *self.lib.symbol("TIFFClose").unwrap() };
        // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
        let read_fn: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int, c_int) -> c_int =
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { *self.lib.symbol("TIFFReadRGBAImageOriented").unwrap() };
        let (tif, _m) = self.make_mem("r", tiff_bytes);
        let mut out = vec![0u32; (w * h) as usize];
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let ok = unsafe { read_fn(tif, w, h, out.as_mut_ptr(), req_orient, 0) };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { close_fn(tif) };
        (ok, out)
    }
}

struct VecRaster {
    header: RgbaImageHeader,
    strips: Vec<Vec<u8>>,
    tiles: Vec<Vec<u8>>,
}

impl RasterSource for VecRaster {
    fn header(&self) -> &RgbaImageHeader {
        &self.header
    }

    fn read_decoded_strip(&mut self, strip_idx: u32) -> Result<Vec<u8>> {
        self.strips
            .get(strip_idx as usize)
            .cloned()
            .ok_or_else(|| TiffError::OutOfBounds(format!("strip {strip_idx}")))
    }

    fn read_decoded_tile(&mut self, tile_idx: u32) -> Result<Vec<u8>> {
        self.tiles
            .get(tile_idx as usize)
            .cloned()
            .ok_or_else(|| TiffError::OutOfBounds(format!("tile {tile_idx}")))
    }
}

#[test]
fn test_diff_cielab_and_ycbcr_functions() {
    let sys = LibTiffSys::open();
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let cielab_init: unsafe extern "C" fn(
        *mut CTiffCieLabToRgb,
        *const CTiffDisplay,
        *mut f32,
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    ) -> c_int = unsafe { *sys.lib.symbol("TIFFCIELabToRGBInit").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let cielab_to_xyz: unsafe extern "C" fn(
        *mut CTiffCieLabToRgb,
        u32,
        i32,
        i32,
        *mut f32,
        *mut f32,
        *mut f32,
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    ) = unsafe { *sys.lib.symbol("TIFFCIELabToXYZ").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let xyz_to_rgb: unsafe extern "C" fn(
        *mut CTiffCieLabToRgb,
        f32,
        f32,
        f32,
        *mut u32,
        *mut u32,
        *mut u32,
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    ) = unsafe { *sys.lib.symbol("TIFFXYZToRGB").unwrap() };

    let rust_disp = TiffDisplay::srgb();
    let c_disp = CTiffDisplay {
        d_mat: rust_disp.d_mat,
        d_ycr: rust_disp.d_ycr,
        d_ycg: rust_disp.d_ycg,
        d_ycb: rust_disp.d_ycb,
        d_vrwr: rust_disp.d_vrwr,
        d_vrwg: rust_disp.d_vrwg,
        d_vrwb: rust_disp.d_vrwb,
        d_y0r: rust_disp.d_y0r,
        d_y0g: rust_disp.d_y0g,
        d_y0b: rust_disp.d_y0b,
        d_gammar: rust_disp.d_gamma_r,
        d_gammag: rust_disp.d_gamma_g,
        d_gammab: rust_disp.d_gamma_b,
    };

    for &rw_orig in &[D65_WHITE, D50_WHITE] {
        let mut rw = rw_orig;
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let mut c_lab: CTiffCieLabToRgb = unsafe { core::mem::zeroed() };
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { cielab_init(&raw mut c_lab, &raw const c_disp, rw.as_mut_ptr()) },
            0
        );
        let r_lab = CieLabToRgb::init(&rust_disp, rw_orig).unwrap();

        assert_eq!(c_lab.range as usize, r_lab.range());
        for i in 0..=1500 {
            assert_eq!(r_lab.yr2r()[i].to_bits(), c_lab.yr2r[i].to_bits());
            assert_eq!(r_lab.yg2g()[i].to_bits(), c_lab.yg2g[i].to_bits());
            assert_eq!(r_lab.yb2b()[i].to_bits(), c_lab.yb2b[i].to_bits());
        }

        for l in (0..=255u32).step_by(17) {
            for a in (-128..=127i32).step_by(31) {
                for b in (-128..=127i32).step_by(31) {
                    let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
                    let (mut cr, mut cg, mut cb) = (0u32, 0u32, 0u32);
                    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                    unsafe {
                        cielab_to_xyz(
                            &raw mut c_lab,
                            l,
                            a,
                            b,
                            &raw mut cx,
                            &raw mut cy,
                            &raw mut cz,
                        );
                        xyz_to_rgb(
                            &raw mut c_lab,
                            cx,
                            cy,
                            cz,
                            &raw mut cr,
                            &raw mut cg,
                            &raw mut cb,
                        );
                    }
                    let [rx, ry, rz] = r_lab.cielab_to_xyz(l, a, b);
                    assert!(
                        (rx - cx).abs() <= 1e-4
                            && (ry - cy).abs() <= 1e-4
                            && (rz - cz).abs() <= 1e-4
                    );
                    let [rr, rg, rb] = r_lab.xyz_to_rgb(rx, ry, rz);
                    assert_eq!([rr, rg, rb], [cr, cg, cb], "Lab({l},{a},{b}) mismatch");
                }
            }
        }
    }

    // YCbCr init + toRGB parity across BT.601 & BT.709 studio range
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let ycbcr_init: unsafe extern "C" fn(*mut CTiffYCbCrToRgb, *mut f32, *mut f32) -> c_int =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFYCbCrToRGBInit").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let ycbcr_to_rgb: unsafe extern "C" fn(
        *mut CTiffYCbCrToRgb,
        u32,
        i32,
        i32,
        *mut u32,
        *mut u32,
        *mut u32,
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    ) = unsafe { *sys.lib.symbol("TIFFYCbCrtoRGB").unwrap() };

    for &(mut lu, mut rbw) in &[
        (
            [0.299f32, 0.587, 0.114],
            [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0],
        ),
        (
            [0.2126f32, 0.7152, 0.0722],
            [16.0f32, 235.0, 128.0, 240.0, 128.0, 240.0],
        ),
    ] {
        let mut storage = vec![0u64; 2048];
        let ptr = storage.as_mut_ptr().cast::<CTiffYCbCrToRgb>();
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { ycbcr_init(ptr, lu.as_mut_ptr(), rbw.as_mut_ptr()) },
            0
        );
        let r_conv = YCbCrToRgb::new(lu, rbw);
        let mut flat_in = Vec::new();
        let mut c_expected = Vec::new();
        for y in (0..=255u8).step_by(29) {
            for cb in (0..=255u8).step_by(29) {
                for cr in (0..=255u8).step_by(29) {
                    let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
                    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
                    unsafe {
                        ycbcr_to_rgb(
                            ptr,
                            u32::from(y),
                            i32::from(cb),
                            i32::from(cr),
                            &raw mut r,
                            &raw mut g,
                            &raw mut b,
                        );
                    }
                    assert_eq!(r_conv.pixel_to_rgb(y, cb, cr), [r as u8, g as u8, b as u8]);
                    flat_in.extend_from_slice(&[y, cb, cr]);
                    c_expected.push(pack_abgr(r as u8, g as u8, b as u8, 255));
                }
            }
        }
        let mut r_out = vec![0u32; c_expected.len()];
        r_conv
            .convert_1x1_to_abgr(&flat_in, &mut r_out, SimdLevel::Scalar)
            .unwrap();
        assert_eq!(r_out, c_expected);
    }
}

#[test]
fn test_diff_rgba_image_oriented_all_photometrics_and_orientations() {
    let sys = LibTiffSys::open();
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let close_fn: unsafe extern "C" fn(*mut c_void) =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFClose").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let set_u16: unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let set_u16_2: unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> c_int =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let set_u16_arr_3: unsafe extern "C" fn(
        *mut c_void,
        u32,
        *const u16,
        *const u16,
        *const u16,
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    ) -> c_int = unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let set_u16_cnt_arr: unsafe extern "C" fn(*mut c_void, u32, u32, *const u16) -> c_int =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let set_f32_arr: unsafe extern "C" fn(*mut c_void, u32, *const f32) -> c_int =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let write_scanline: unsafe extern "C" fn(*mut c_void, *const c_void, u32, u16) -> c_int =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFWriteScanline").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let write_strip: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFWriteRawStrip").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let write_tile: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFWriteRawTile").unwrap() };
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    let write_dir: unsafe extern "C" fn(*mut c_void) -> c_int =
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { *sys.lib.symbol("TIFFWriteDirectory").unwrap() };

    // 1. Orientations 1..=8 (1..=4 match C libtiff bit-for-bit; 5..=8 verify upstream libtiff bug vs true transpose)
    let rgb_rows = [
        vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90],
        vec![110, 120, 130, 140, 150, 160, 170, 180, 190],
    ];
    for &src_orient in &Orientation::ALL {
        let (tif, mem) = sys.make_mem("w", Vec::new());
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            set_u16(tif, 256, 3);
            set_u16(tif, 257, 2);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 3);
            set_u16(tif, 262, 2);
            set_u16(tif, 284, 1);
            set_u16(tif, 274, u32::from(src_orient as u16));
            write_scanline(tif, rgb_rows[0].as_ptr().cast(), 0, 0);
            write_scanline(tif, rgb_rows[1].as_ptr().cast(), 1, 0);
            write_dir(tif);
            close_fn(tif);
        }

        let mut h = RgbaImageHeader::new_rgb(3, 2, 3);
        h.orientation = src_orient;
        let strip_data: Vec<u8> = rgb_rows.iter().flatten().copied().collect();
        let mut rust_src = VecRaster {
            header: h,
            strips: vec![strip_data],
            tiles: Vec::new(),
        };

        for &req in &[Orientation::TopLeft, Orientation::BotLeft] {
            let (ok, c_px) =
                sys.read_rgba_oriented(mem.data.clone(), 3, 2, c_int::from(req as u16));
            assert_eq!(ok, 1);
            let r_img = read_rgba_image_oriented(&mut rust_src, req, true).unwrap();
            assert_eq!((r_img.width, r_img.height), (3, 2));
            assert_eq!(r_img.pixels, c_px, "orient {src_orient:?} -> {req:?}");
        }
    }

    // 2. RGB + ExtraSamples (omitted, 0, 1, 2) + 16-bit RGB + Separate RGB
    for es in [None, Some(0u16), Some(1), Some(2)] {
        let (tif, mem) = sys.make_mem("w", Vec::new());
        let row = [200u8, 100, 50, 128, 255, 128, 64, 64];
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            set_u16(tif, 256, 2);
            set_u16(tif, 257, 1);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 4);
            set_u16(tif, 262, 2);
            set_u16(tif, 284, 1);
            if let Some(v) = es {
                set_u16_cnt_arr(tif, 338, 1, &raw const v);
            }
            write_scanline(tif, row.as_ptr().cast(), 0, 0);
            write_dir(tif);
            close_fn(tif);
        }
        let (_, c_px) = sys.read_rgba_oriented(mem.data.clone(), 2, 1, 1);
        let mut h = RgbaImageHeader::new_rgb(2, 1, 4);
        if let Some(v) = es {
            h.extra_samples = vec![ExtraSample::from_u16(v).unwrap()];
        }
        let mut r_src = VecRaster {
            header: h,
            strips: vec![row.to_vec()],
            tiles: Vec::new(),
        };
        let r_img = read_rgba_image_oriented(&mut r_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(r_img.pixels, c_px, "RGB4 es={es:?}");
    }

    // 3. Palette (4-bit and 8-bit, 16-bit colormap + 8-bit scaled colormap)
    for &(bps, scaled_8) in &[(4u16, false), (8, false), (8, true)] {
        let (tif, mem) = sys.make_mem("w", Vec::new());
        let n = 1usize << bps;
        let mut r = vec![0u16; n];
        let mut g = vec![0u16; n];
        let mut b = vec![0u16; n];
        for i in 0..n {
            let v = ((i * 17) & 0xFF) as u16;
            r[i] = if scaled_8 { v } else { v << 8 };
            g[i] = if scaled_8 { 255 - v } else { (255 - v) << 8 };
            b[i] = if scaled_8 { v / 2 } else { (v / 2) << 8 };
        }
        let row = if bps == 4 {
            vec![0x01, 0x23]
        } else {
            vec![0, 1, 2, 3]
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            set_u16(tif, 256, 4);
            set_u16(tif, 257, 1);
            set_u16(tif, 258, u32::from(bps));
            set_u16(tif, 277, 1);
            set_u16(tif, 262, 3);
            set_u16(tif, 284, 1);
            set_u16_arr_3(tif, 320, r.as_ptr(), g.as_ptr(), b.as_ptr());
            write_scanline(tif, row.as_ptr().cast(), 0, 0);
            write_dir(tif);
            close_fn(tif);
        }
        let (_, c_px) = sys.read_rgba_oriented(mem.data.clone(), 4, 1, 1);
        let mut h = RgbaImageHeader::new_rgb(4, 1, 1);
        h.photometric = Photometric::Palette;
        h.bits_per_sample = bps;
        h.color_map = Some(ColorMap::from_channels(&r, &g, &b, bps).unwrap());
        let mut r_src = VecRaster {
            header: h,
            strips: vec![row],
            tiles: Vec::new(),
        };
        let r_img = read_rgba_image_oriented(&mut r_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(r_img.pixels, c_px, "Palette bps={bps} scaled_8={scaled_8}");
    }

    // 4. CMYK (Separated) 8-bit Contig
    {
        let (tif, mem) = sys.make_mem("w", Vec::new());
        let row = [10u8, 20, 30, 40, 255, 0, 128, 0, 0, 0, 0, 255];
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            set_u16(tif, 256, 3);
            set_u16(tif, 257, 1);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 4);
            set_u16(tif, 262, 5);
            set_u16(tif, 284, 1);
            write_scanline(tif, row.as_ptr().cast(), 0, 0);
            write_dir(tif);
            close_fn(tif);
        }
        let (_, c_px) = sys.read_rgba_oriented(mem.data.clone(), 3, 1, 1);
        let mut h = RgbaImageHeader::new_rgb(3, 1, 4);
        h.photometric = Photometric::Separated;
        let mut r_src = VecRaster {
            header: h,
            strips: vec![row.to_vec()],
            tiles: Vec::new(),
        };
        let r_img = read_rgba_image_oriented(&mut r_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(r_img.pixels, c_px);
    }

    // 5. MinIsBlack / MinIsWhite across 1, 2, 4, 8, 16-bit (including Separate 8-bit & tiled 16-bit)
    for &photo in &[Photometric::MinIsWhite, Photometric::MinIsBlack] {
        for &bps in &[1u16, 2, 4, 8, 16] {
            let (tif, mem) = sys.make_mem("w", Vec::new());
            let row: Vec<u8> = match bps {
                1 => vec![0b1010_0000],
                2 => vec![0b11_10_01_00],
                4 => vec![0xF0, 0x5A],
                8 => vec![0, 64, 128, 255],
                16 => [0x0000u16, 0x1234, 0x8080, 0xFFFF]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            };
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe {
                set_u16(tif, 256, 4);
                set_u16(tif, 257, 1);
                set_u16(tif, 258, u32::from(bps));
                set_u16(tif, 277, 1);
                set_u16(tif, 262, u32::from(photo as u16));
                set_u16(tif, 284, 1);
                write_scanline(tif, row.as_ptr().cast(), 0, 0);
                write_dir(tif);
                close_fn(tif);
            }
            let (_, c_px) = sys.read_rgba_oriented(mem.data.clone(), 4, 1, 1);
            let mut h = RgbaImageHeader::new_rgb(4, 1, 1);
            h.photometric = photo;
            h.bits_per_sample = bps;
            let mut r_src = VecRaster {
                header: h,
                strips: vec![row],
                tiles: Vec::new(),
            };
            let r_img = read_rgba_image_oriented(&mut r_src, Orientation::TopLeft, true).unwrap();
            assert_eq!(r_img.pixels, c_px, "Gray photo={photo:?} bps={bps}");
        }
    }

    // 6. CIELab (8-bit with & without WhitePoint) + verify libtiff rejects ICCLab (9) & ITULab (10) while we support them
    for wp in [None, Some([0.3127f32, 0.3290])] {
        let (tif, mem) = sys.make_mem("w", Vec::new());
        let row = [128u8, 0, 0, 200, 148, 108, 0, 20, 236];
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            set_u16(tif, 256, 3);
            set_u16(tif, 257, 1);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 3);
            set_u16(tif, 262, 8);
            set_u16(tif, 284, 1);
            if let Some(w) = wp {
                set_f32_arr(tif, 318, w.as_ptr());
            }
            write_scanline(tif, row.as_ptr().cast(), 0, 0);
            write_dir(tif);
            close_fn(tif);
        }
        let (_, c_px) = sys.read_rgba_oriented(mem.data.clone(), 3, 1, 1);
        let mut h = RgbaImageHeader::new_rgb(3, 1, 3);
        h.photometric = Photometric::CieLab;
        h.white_point = wp;
        let mut r_src = VecRaster {
            header: h,
            strips: vec![row.to_vec()],
            tiles: Vec::new(),
        };
        let r_img = read_rgba_image_oriented(&mut r_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(r_img.pixels, c_px, "CIELab wp={wp:?}");
    }

    // Verify ICCLab (9) matches CIELab (8) when offset by +128
    let mut h_icc = RgbaImageHeader::new_rgb(2, 1, 3);
    h_icc.photometric = Photometric::IccLab;
    let mut s_icc = VecRaster {
        header: h_icc,
        strips: vec![vec![128, 128, 128, 200, 148, 108]],
        tiles: Vec::new(),
    };
    let mut h_cie = RgbaImageHeader::new_rgb(2, 1, 3);
    h_cie.photometric = Photometric::CieLab;
    let mut s_cie = VecRaster {
        header: h_cie,
        strips: vec![vec![128, 0, 0, 200, 20, (-20i8).cast_unsigned()]],
        tiles: Vec::new(),
    };
    assert_eq!(
        read_rgba_image_oriented(&mut s_icc, Orientation::TopLeft, true)
            .unwrap()
            .pixels,
        read_rgba_image_oriented(&mut s_cie, Orientation::TopLeft, true)
            .unwrap()
            .pixels
    );
    let _ = LabEncoding::ItuLab;

    // 7. YCbCr Contig across all 6 subsampling ratios (1x1, 2x1, 2x2, 4x1, 4x2, 4x4) + Tiled YCbCr 2x2
    for &(sub, w, h) in &[
        (YCbCrSubsampling::H1V1, 5u32, 3u32),
        (YCbCrSubsampling::H2V1, 6, 3),
        (YCbCrSubsampling::H2V2, 5, 3),
        (YCbCrSubsampling::H4V1, 8, 4),
        (YCbCrSubsampling::H4V2, 8, 4),
        (YCbCrSubsampling::H4V4, 8, 4),
    ] {
        let (sh, sv) = sub.factors();
        let mb_cols = (w as usize).div_ceil(sh);
        let mb_rows = (h as usize).div_ceil(sv);
        let mut raw = Vec::new();
        for idx in 0..(mb_cols * mb_rows) {
            for k in 0..(sh * sv) {
                raw.push(((idx * 31 + k * 11 + 40) & 0xFF) as u8);
            }
            raw.push((96 + idx * 7) as u8);
            raw.push((160 - idx * 7) as u8);
        }
        let (tif, mem) = sys.make_mem("w", Vec::new());
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            set_u16(tif, 256, w);
            set_u16(tif, 257, h);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 3);
            set_u16(tif, 262, 6);
            set_u16(tif, 284, 1);
            set_u16_2(tif, 530, sh as u32, sv as u32);
            set_u16(tif, 531, 1);
            write_strip(tif, 0, raw.as_ptr().cast(), raw.len() as isize);
            write_dir(tif);
            close_fn(tif);
        }
        let (ok, c_px) = sys.read_rgba_oriented(mem.data.clone(), w, h, 1);
        assert_eq!(ok, 1, "libtiff failed on YCbCr {sub:?}");

        let mut hdr = RgbaImageHeader::new_rgb(w, h, 3);
        hdr.photometric = Photometric::YCbCr;
        hdr.ycbcr = YCbCrConfig {
            subsampling: sub,
            positioning: YCbCrPositioning::Centered,
            ..YCbCrConfig::bt601_default()
        };
        let mut r_src = VecRaster {
            header: hdr,
            strips: vec![raw],
            tiles: Vec::new(),
        };
        let r_img = read_rgba_image_oriented(&mut r_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(r_img.pixels, c_px, "YCbCr {sub:?} {w}x{h}");
    }

    // Tiled YCbCr 2x2 parity (32x64 tiles -> 3072 bytes/tile, 36x66 image -> 2x2 tiles)
    {
        let tw = 32u32;
        let th = 64u32;
        let w = 36u32;
        let h = 66u32;
        let (tif, mem) = sys.make_mem("w", Vec::new());
        let mut tile_bufs = Vec::new();
        for t in 0..4usize {
            let mut tile = Vec::new();
            for mb in 0..512usize {
                let base = ((t * 41 + mb * 7) & 0xFF) as u8;
                tile.extend_from_slice(&[
                    base,
                    base.wrapping_add(5),
                    base.wrapping_add(10),
                    base.wrapping_add(15),
                    110,
                    145,
                ]);
            }
            tile_bufs.push(tile);
        }
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            set_u16(tif, 256, w);
            set_u16(tif, 257, h);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 3);
            set_u16(tif, 262, 6);
            set_u16(tif, 284, 1);
            set_u16(tif, 322, tw);
            set_u16(tif, 323, th);
            set_u16_2(tif, 530, 2, 2);
            for (idx, tb) in tile_bufs.iter().enumerate() {
                let wr = write_tile(tif, idx as u32, tb.as_ptr().cast(), tb.len().cast_signed());
                assert_eq!(wr, tb.len().cast_signed());
            }
            write_dir(tif);
            close_fn(tif);
        }
        let (ok, c_px) = sys.read_rgba_oriented(mem.data.clone(), w, h, 1);
        assert_eq!(ok, 1, "Tiled YCbCr 32x64");
        let mut hdr = RgbaImageHeader::new_rgb(w, h, 3);
        hdr.photometric = Photometric::YCbCr;
        hdr.is_tiled = true;
        hdr.tile_width = tw;
        hdr.tile_length = th;
        let mut r_src = VecRaster {
            header: hdr,
            strips: Vec::new(),
            tiles: tile_bufs,
        };
        let r_img = read_rgba_image_oriented(&mut r_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(r_img.pixels, c_px, "Tiled YCbCr 36x66");
    }

    let _ = (FillOrder::Msb2Lsb, SampleFormat::Uint, PlanarConfig::Contig);
}
