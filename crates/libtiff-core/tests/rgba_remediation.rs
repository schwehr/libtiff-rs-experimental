// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression and differential parity tests for Wave R1 `S1-T20` (`color/*` and `rgba.rs`).

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::struct_field_names,
    clippy::items_after_statements
)]

use core::ffi::{c_char, c_int, c_void};
use std::collections::HashMap;
use std::ffi::CString;

use diff_harness::DynLibrary;
use libtiff_core::color::cielab::{
    CieLabToRgb, D50_WHITE, D65_WHITE, TiffDisplay, white_point_xy_to_xyz,
};
use libtiff_core::color::palette::ColorMap;
use libtiff_core::color::ycbcr::{YCbCrConfig, YCbCrPositioning, YCbCrSubsampling, YCbCrToRgb};
use libtiff_core::common::{
    AllocTracker, ByteOrder, OpenOptions, Photometric, PlanarConfig, Result, SampleFormat,
    TiffError,
};
use libtiff_core::rgba::{
    ExtraSample, Orientation, PixelSink, RasterSource, RawPutHook, RgbaImageHeader,
    RgbaImageReader, bitdepth_16_to_8, pack_abgr, read_rgba_image_oriented,
    read_rgba_image_with_sink, read_rgba_strip, read_rgba_tile, read_rgba_tile_clipped,
    read_rgba_tile_padded, rgba_image_ok, rgba_image_ok_with_ink_set, unpack_abgr,
};
use tiff_simd::SimdLevel;

#[repr(C)]
struct MemBuf {
    data: Vec<u8>,
    pos: usize,
}

unsafe extern "C" fn mem_read(h: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    let n = usize::try_from(size).unwrap_or(0);
    let avail = st.data.len().saturating_sub(st.pos);
    let to_copy = n.min(avail);
    if to_copy > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(st.data.as_ptr().add(st.pos), buf.cast::<u8>(), to_copy);
        }
        st.pos += to_copy;
    }
    to_copy as isize
}

unsafe extern "C" fn mem_write(h: *mut c_void, buf: *const c_void, size: isize) -> isize {
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    let n = usize::try_from(size).unwrap_or(0);
    let end = st.pos + n;
    if end > st.data.len() {
        st.data.resize(end, 0);
    }
    if n > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(buf.cast::<u8>(), st.data.as_mut_ptr().add(st.pos), n);
        }
        st.pos = end;
    }
    n as isize
}

unsafe extern "C" fn mem_seek(h: *mut c_void, off: u64, whence: c_int) -> u64 {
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

unsafe extern "C" fn mem_close(_h: *mut c_void) -> c_int {
    0
}

unsafe extern "C" fn mem_size(h: *mut c_void) -> u64 {
    let st = unsafe { &*h.cast::<MemBuf>() };
    st.data.len() as u64
}

unsafe extern "C" fn mem_map(h: *mut c_void, base: *mut *mut c_void, size: *mut u64) -> c_int {
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    if st.data.is_empty() {
        return 0;
    }
    unsafe {
        *base = st.data.as_mut_ptr().cast();
        *size = st.data.len() as u64;
    }
    1
}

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
        let client_open: ClientOpenFn = unsafe { *self.lib.symbol("TIFFClientOpen").unwrap() };
        let mut mem = Box::new(MemBuf {
            data: initial,
            pos: 0,
        });
        let name = CString::new("remed.tif").unwrap();
        let m = CString::new(mode).unwrap();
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
        bytes: Vec<u8>,
        w: u32,
        h: u32,
        req_orient: c_int,
    ) -> (c_int, Vec<u32>) {
        let close_fn: unsafe extern "C" fn(*mut c_void) =
            unsafe { *self.lib.symbol("TIFFClose").unwrap() };
        let read_fn: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int, c_int) -> c_int =
            unsafe { *self.lib.symbol("TIFFReadRGBAImageOriented").unwrap() };
        let (tif, _m) = self.make_mem("r", bytes);
        let mut out = vec![0u32; (w * h) as usize];
        let ok = unsafe { read_fn(tif, w, h, out.as_mut_ptr(), req_orient, 1) };
        unsafe { close_fn(tif) };
        (ok, out)
    }

    fn read_rgba_tile_ext(
        &self,
        bytes: Vec<u8>,
        col: u32,
        row: u32,
        tw: u32,
        th: u32,
    ) -> (c_int, Vec<u32>) {
        let close_fn: unsafe extern "C" fn(*mut c_void) =
            unsafe { *self.lib.symbol("TIFFClose").unwrap() };
        let read_fn: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int) -> c_int =
            unsafe { *self.lib.symbol("TIFFReadRGBATileExt").unwrap() };
        let (tif, _m) = self.make_mem("r", bytes);
        let mut out = vec![0u32; (tw * th) as usize];
        let ok = unsafe { read_fn(tif, col, row, out.as_mut_ptr(), 1) };
        unsafe { close_fn(tif) };
        (ok, out)
    }
}

struct MockRaster {
    header: RgbaImageHeader,
    strips: HashMap<u32, Vec<u8>>,
    tiles: HashMap<u32, Vec<u8>>,
    tracker: Option<AllocTracker>,
    ink_set: u16,
}

impl MockRaster {
    fn new_striped(header: RgbaImageHeader, strips: Vec<Vec<u8>>) -> Self {
        let map = strips
            .into_iter()
            .enumerate()
            .map(|(i, s)| (i as u32, s))
            .collect();
        Self {
            header,
            strips: map,
            tiles: HashMap::new(),
            tracker: None,
            ink_set: 1,
        }
    }

    fn new_tiled(header: RgbaImageHeader, tiles: Vec<Vec<u8>>) -> Self {
        let map = tiles
            .into_iter()
            .enumerate()
            .map(|(i, t)| (i as u32, t))
            .collect();
        Self {
            header,
            strips: HashMap::new(),
            tiles: map,
            tracker: None,
            ink_set: 1,
        }
    }
}

impl RasterSource for MockRaster {
    fn header(&self) -> &RgbaImageHeader {
        &self.header
    }

    fn read_decoded_strip(&mut self, strip_idx: u32) -> Result<Vec<u8>> {
        self.strips
            .get(&strip_idx)
            .cloned()
            .ok_or_else(|| TiffError::OutOfBounds(format!("missing strip {strip_idx}")))
    }

    fn read_decoded_tile(&mut self, tile_idx: u32) -> Result<Vec<u8>> {
        self.tiles
            .get(&tile_idx)
            .cloned()
            .ok_or_else(|| TiffError::OutOfBounds(format!("missing tile {tile_idx}")))
    }

    fn alloc_tracker(&self) -> Option<&AllocTracker> {
        self.tracker.as_ref()
    }

    fn ink_set(&self) -> u16 {
        self.ink_set
    }
}

#[test]
fn t20_1_ycbcr_1x2_1x4_2x4_and_differential_parity() {
    let sys = LibTiffSys::open();
    let close_fn: unsafe extern "C" fn(*mut c_void) =
        unsafe { *sys.lib.symbol("TIFFClose").unwrap() };
    let set_u16: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int =
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    let set_u16_2: unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> c_int =
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    let write_strip: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
        unsafe { *sys.lib.symbol("TIFFWriteRawStrip").unwrap() };
    let write_dir: unsafe extern "C" fn(*mut c_void) -> c_int =
        unsafe { *sys.lib.symbol("TIFFWriteDirectory").unwrap() };

    // Differential parity for 1x2 (H1V2) on 13x11 image against libtiff.so.6
    let w = 13u32;
    let h = 11u32;
    let sub = YCbCrSubsampling::H1V2;
    let (sh, sv) = sub.factors();
    let mb_cols = (w as usize).div_ceil(sh);
    let mb_rows = (h as usize).div_ceil(sv);
    let mut raw = Vec::new();
    for idx in 0..(mb_cols * mb_rows) {
        raw.push(((idx * 17 + 40) & 0xFF) as u8);
        raw.push(((idx * 23 + 80) & 0xFF) as u8);
        raw.push((96 + (idx % 60)) as u8);
        raw.push((160 - (idx % 60)) as u8);
    }

    let (tif, mem) = sys.make_mem("w", Vec::new());
    unsafe {
        set_u16(tif, 256, w);
        set_u16(tif, 257, h);
        set_u16(tif, 258, 8);
        set_u16(tif, 277, 3);
        set_u16(tif, 262, 6);
        set_u16(tif, 284, 1);
        set_u16_2(tif, 530, 1, 2);
        set_u16(tif, 531, 1);
        write_strip(tif, 0, raw.as_ptr().cast(), raw.len() as isize);
        write_dir(tif);
        close_fn(tif);
    }
    let (ok, c_px) = sys.read_rgba_oriented(mem.data.clone(), w, h, 1);
    assert_eq!(ok, 1);

    let mut hdr = RgbaImageHeader::new_rgb(w, h, 3);
    hdr.photometric = Photometric::YCbCr;
    hdr.ycbcr = YCbCrConfig {
        subsampling: sub,
        positioning: YCbCrPositioning::Centered,
        ..YCbCrConfig::bt601_default()
    };
    let mut src = MockRaster::new_striped(hdr, vec![raw]);
    let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
    assert_eq!(img.pixels, c_px, "YCbCr H1V2 13x11 parity");

    // Verify H1V4 and H2V4 macroblock expansion directly
    let conv = YCbCrToRgb::bt601_default();
    for &(s, width, height) in &[
        (YCbCrSubsampling::H1V4, 3usize, 5usize),
        (YCbCrSubsampling::H2V4, 5usize, 6usize),
    ] {
        let (f_h, f_v) = s.factors();
        let mc = width.div_ceil(f_h);
        let mr = height.div_ceil(f_v);
        let mut blk = Vec::new();
        for m in 0..(mc * mr) {
            for k in 0..(f_h * f_v) {
                blk.push(((m * 19 + k * 13 + 30) & 0xFF) as u8);
            }
            blk.push(110);
            blk.push(148);
        }
        let mut cfg = YCbCrConfig::bt601_default();
        cfg.subsampling = s;
        let mut out = vec![0u32; width * height];
        conv.convert_contig_block(&blk, width, height, &cfg, SimdLevel::Scalar, &mut out)
            .unwrap();
        let expected_p0 = conv.pixel_to_abgr(blk[0], 110, 148);
        assert_eq!(out[0], expected_p0);
        let expected_row1 = conv.pixel_to_abgr(blk[f_h], 110, 148);
        assert_eq!(out[width], expected_row1);
    }
}

#[test]
fn t20_2_all_64_orientation_pairs_match_libtiff_flip_only() {
    let sys = LibTiffSys::open();
    let close_fn: unsafe extern "C" fn(*mut c_void) =
        unsafe { *sys.lib.symbol("TIFFClose").unwrap() };
    let set_u16: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int =
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    let write_scanline: unsafe extern "C" fn(*mut c_void, *const c_void, u32, u16) -> c_int =
        unsafe { *sys.lib.symbol("TIFFWriteScanline").unwrap() };
    let write_dir: unsafe extern "C" fn(*mut c_void) -> c_int =
        unsafe { *sys.lib.symbol("TIFFWriteDirectory").unwrap() };

    let w = 5u32;
    let h = 3u32;
    let mut rows = Vec::new();
    for y in 0..h {
        let mut r = Vec::new();
        for x in 0..w {
            r.push(((x * 37 + y * 53 + 10) & 0xff) as u8);
            r.push(((x * 19 + y * 71 + 20) & 0xff) as u8);
            r.push(((x * 29 + y * 43 + 30) & 0xff) as u8);
        }
        rows.push(r);
    }

    for &src_o in &Orientation::ALL {
        let (tif, mem) = sys.make_mem("w", Vec::new());
        unsafe {
            set_u16(tif, 256, w);
            set_u16(tif, 257, h);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 3);
            set_u16(tif, 262, 2);
            set_u16(tif, 284, 1);
            set_u16(tif, 274, u32::from(src_o as u16));
            for (y, r) in rows.iter().enumerate() {
                write_scanline(tif, r.as_ptr().cast(), y as u32, 0);
            }
            write_dir(tif);
            close_fn(tif);
        }
        let mut hdr = RgbaImageHeader::new_rgb(w, h, 3);
        hdr.orientation = src_o;
        let flat: Vec<u8> = rows.iter().flatten().copied().collect();
        let mut r_src = MockRaster::new_striped(hdr, vec![flat]);
        for &req_o in &Orientation::ALL {
            let (ok, c_px) =
                sys.read_rgba_oriented(mem.data.clone(), w, h, c_int::from(req_o as u16));
            assert_eq!(ok, 1);
            let r_img = read_rgba_image_oriented(&mut r_src, req_o, true).unwrap();
            assert_eq!((r_img.width, r_img.height), (w, h));
            assert_eq!(r_img.pixels, c_px, "64-pair orient {src_o:?} -> {req_o:?}");
        }
    }
}

#[test]
fn t20_3_to_7_rgb16_int_alpha_sgilog_cielab_and_stride_parity() {
    let sys = LibTiffSys::open();
    let close_fn: unsafe extern "C" fn(*mut c_void) =
        unsafe { *sys.lib.symbol("TIFFClose").unwrap() };
    let set_u16: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int =
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    let set_u16_cnt_arr: unsafe extern "C" fn(*mut c_void, u32, u32, *const u16) -> c_int =
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    let write_scanline: unsafe extern "C" fn(*mut c_void, *const c_void, u32, u16) -> c_int =
        unsafe { *sys.lib.symbol("TIFFWriteScanline").unwrap() };
    let write_dir: unsafe extern "C" fn(*mut c_void) -> c_int =
        unsafe { *sys.lib.symbol("TIFFWriteDirectory").unwrap() };

    // 1. RGB16 Bitdepth16To8 vs Gray16 (>> 8) byte-exactness
    {
        let raw_samples = [2675u16, 4836, 57997, 0, 128, 129, 32768, 65535, 1];
        let bytes: Vec<u8> = raw_samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (tif, mem) = sys.make_mem("w", Vec::new());
        unsafe {
            set_u16(tif, 256, 3);
            set_u16(tif, 257, 1);
            set_u16(tif, 258, 16);
            set_u16(tif, 277, 3);
            set_u16(tif, 262, 2);
            set_u16(tif, 284, 1);
            write_scanline(tif, bytes.as_ptr().cast(), 0, 0);
            write_dir(tif);
            close_fn(tif);
        }
        let (ok, c_px) = sys.read_rgba_oriented(mem.data.clone(), 3, 1, 1);
        assert_eq!(ok, 1);
        let mut h = RgbaImageHeader::new_rgb(3, 1, 3);
        h.bits_per_sample = 16;
        h.byte_order = ByteOrder::Little;
        let mut src = MockRaster::new_striped(h, vec![bytes]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img.pixels, c_px);
        assert_eq!(unpack_abgr(img.pixels[0]), [10, 19, 226, 255]);
        assert_eq!(bitdepth_16_to_8(4836), 19);
    }

    // 2. SampleFormat::Int 8-bit parity (no +128 offset)
    {
        let row = [0x80u8, 0x00, 0x7F, 0xFF];
        let (tif, mem) = sys.make_mem("w", Vec::new());
        unsafe {
            set_u16(tif, 256, 4);
            set_u16(tif, 257, 1);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 1);
            set_u16(tif, 262, 1);
            set_u16(tif, 284, 1);
            set_u16(tif, 339, 2);
            write_scanline(tif, row.as_ptr().cast(), 0, 0);
            write_dir(tif);
            close_fn(tif);
        }
        let (ok, c_px) = sys.read_rgba_oriented(mem.data.clone(), 4, 1, 1);
        assert_eq!(ok, 1);
        let mut h = RgbaImageHeader::new_rgb(4, 1, 1);
        h.photometric = Photometric::MinIsBlack;
        h.sample_format = SampleFormat::Int;
        let mut src = MockRaster::new_striped(h, vec![row.to_vec()]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img.pixels, c_px);
    }

    // 3. Gray8 spp=2 UnassociatedAlpha (Contig: no premultiply; Separate: premultiply) + missing/Unspecified -> 255
    for &(planar, es_opt) in &[
        (PlanarConfig::Contig, None),
        (PlanarConfig::Contig, Some(0u16)),
        (PlanarConfig::Contig, Some(1)),
        (PlanarConfig::Contig, Some(2)),
        (PlanarConfig::Separate, Some(2)),
    ] {
        let (tif, mem) = sys.make_mem("w", Vec::new());
        unsafe {
            set_u16(tif, 256, 1);
            set_u16(tif, 257, 1);
            set_u16(tif, 258, 8);
            set_u16(tif, 277, 2);
            set_u16(tif, 262, 1);
            set_u16(tif, 284, u32::from(planar as u16));
            if let Some(es) = es_opt {
                set_u16_cnt_arr(tif, 338, 1, &raw const es);
            }
            if planar == PlanarConfig::Contig {
                let d = [200u8, 128];
                write_scanline(tif, d.as_ptr().cast(), 0, 0);
            } else {
                let d0 = [200u8];
                let d1 = [128u8];
                write_scanline(tif, d0.as_ptr().cast(), 0, 0);
                write_scanline(tif, d1.as_ptr().cast(), 0, 1);
            }
            write_dir(tif);
            close_fn(tif);
        }
        let (ok, c_px) = sys.read_rgba_oriented(mem.data.clone(), 1, 1, 1);
        assert_eq!(ok, 1);
        let mut h = RgbaImageHeader::new_rgb(1, 1, 2);
        h.photometric = Photometric::MinIsBlack;
        h.planar_config = planar;
        if let Some(es) = es_opt {
            h.extra_samples = vec![ExtraSample::from_u16(es).unwrap()];
        }
        let strips = if planar == PlanarConfig::Contig {
            vec![vec![200, 128]]
        } else {
            vec![vec![200], vec![128]]
        };
        let mut src = MockRaster::new_striped(h, strips);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img.pixels, c_px, "Gray8 planar={planar:?} es={es_opt:?}");
    }

    // 4. LogL / LogLuv: (16, Int) accepted, (32, Uint) RAW rejected, (32, IeeeFp) uses SGI D65+sqrt,
    //    and SAFE-S1T20-R1-003 contig extra-sample stride on LogL & YCbCr H1V1.
    {
        let mut h16 = RgbaImageHeader::new_rgb(1, 1, 1);
        h16.photometric = Photometric::LogL;
        h16.bits_per_sample = 16;
        h16.sample_format = SampleFormat::Int;
        assert!(rgba_image_ok(&h16).is_ok());
        let mut src16 = MockRaster::new_striped(h16, vec![0i16.to_le_bytes().to_vec()]);
        let img16 = read_rgba_image_oriented(&mut src16, Orientation::TopLeft, true).unwrap();
        assert_eq!(img16.pixels.len(), 1);

        let mut hraw = RgbaImageHeader::new_rgb(1, 1, 3);
        hraw.photometric = Photometric::LogLuv;
        hraw.bits_per_sample = 32;
        hraw.sample_format = SampleFormat::Uint;
        assert!(rgba_image_ok(&hraw).is_err());

        // Neutral LogL f32 Y=0.5 must be neutral gray (181,181,181,255), not D50 tinted!
        let mut hl32 = RgbaImageHeader::new_rgb(1, 1, 1);
        hl32.photometric = Photometric::LogL;
        hl32.bits_per_sample = 32;
        hl32.sample_format = SampleFormat::IeeeFp;
        let mut srcl32 = MockRaster::new_striped(hl32, vec![0.5f32.to_le_bytes().to_vec()]);
        let imgl32 = read_rgba_image_oriented(&mut srcl32, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(imgl32.pixels[0]), [181, 181, 181, 255]);

        // LogL 8-bit Contig spp=2 stride check (SAFE-S1T20-R1-003)
        let mut hl_s2 = RgbaImageHeader::new_rgb(2, 1, 2);
        hl_s2.photometric = Photometric::LogL;
        let mut srcl_s2 = MockRaster::new_striped(hl_s2, vec![vec![10, 200, 30, 250]]);
        let imgl_s2 = read_rgba_image_oriented(&mut srcl_s2, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            imgl_s2.pixels,
            vec![pack_abgr(10, 10, 10, 255), pack_abgr(30, 30, 30, 255)]
        );

        // YCbCr H1V1 Contig spp=4 AssociatedAlpha stride check (SAFE-S1T20-R1-003)
        let mut hy_s4 = RgbaImageHeader::new_rgb(2, 1, 4);
        hy_s4.photometric = Photometric::YCbCr;
        hy_s4.ycbcr.subsampling = YCbCrSubsampling::H1V1;
        hy_s4.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let mut srcy_s4 =
            MockRaster::new_striped(hy_s4, vec![vec![255, 128, 128, 0, 0, 128, 128, 128]]);
        let imgy_s4 = read_rgba_image_oriented(&mut srcy_s4, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            imgy_s4.pixels,
            vec![pack_abgr(255, 255, 255, 0), pack_abgr(0, 0, 0, 128)]
        );
    }

    // 5. CieLab L=0, a=-91, b=-27 bit-exact parity vs C TIFFCIELabToXYZ + TIFFXYZToRGB
    {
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
        let init_fn: unsafe extern "C" fn(
            *mut CTiffCieLabToRgb,
            *const CTiffDisplay,
            *mut f32,
        ) -> c_int = unsafe { *sys.lib.symbol("TIFFCIELabToRGBInit").unwrap() };
        let to_xyz: unsafe extern "C" fn(
            *mut CTiffCieLabToRgb,
            u32,
            i32,
            i32,
            *mut f32,
            *mut f32,
            *mut f32,
        ) = unsafe { *sys.lib.symbol("TIFFCIELabToXYZ").unwrap() };
        let to_rgb: unsafe extern "C" fn(
            *mut CTiffCieLabToRgb,
            f32,
            f32,
            f32,
            *mut u32,
            *mut u32,
            *mut u32,
        ) = unsafe { *sys.lib.symbol("TIFFXYZToRGB").unwrap() };
        let disp = TiffDisplay::srgb();
        let c_disp = CTiffDisplay {
            d_mat: disp.d_mat,
            d_ycr: disp.d_ycr,
            d_ycg: disp.d_ycg,
            d_ycb: disp.d_ycb,
            d_vrwr: disp.d_vrwr,
            d_vrwg: disp.d_vrwg,
            d_vrwb: disp.d_vrwb,
            d_y0r: disp.d_y0r,
            d_y0g: disp.d_y0g,
            d_y0b: disp.d_y0b,
            d_gammar: disp.d_gamma_r,
            d_gammag: disp.d_gamma_g,
            d_gammab: disp.d_gamma_b,
        };
        let mut c_lab: CTiffCieLabToRgb = unsafe { core::mem::zeroed() };
        let mut rw = D50_WHITE;
        assert_eq!(
            unsafe { init_fn(&raw mut c_lab, &raw const c_disp, rw.as_mut_ptr()) },
            0
        );
        let r_lab = CieLabToRgb::srgb_d50();
        let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
        let (mut cr, mut cg, mut cb) = (0u32, 0u32, 0u32);
        unsafe {
            to_xyz(
                &raw mut c_lab,
                0,
                -91,
                -27,
                &raw mut cx,
                &raw mut cy,
                &raw mut cz,
            );
            to_rgb(
                &raw mut c_lab,
                cx,
                cy,
                cz,
                &raw mut cr,
                &raw mut cg,
                &raw mut cb,
            );
        }
        let [rx, ry, rz] = r_lab.cielab_to_xyz(0, -91, -27);
        assert_eq!(
            [rx.to_bits(), ry.to_bits(), rz.to_bits()],
            [cx.to_bits(), cy.to_bits(), cz.to_bits()]
        );
        assert_eq!(r_lab.xyz_to_rgb(rx, ry, rz), [cr, cg, cb]);

        // WhitePoint bounds hardening (SAFE-S1T20-R1-004)
        assert!(white_point_xy_to_xyz(0.5, 1e-40).is_err());
        assert!(white_point_xy_to_xyz(0.5, 0.50005).is_err());
        let mut bad_disp = disp;
        bad_disp.d_ycr = f32::MAX;
        bad_disp.d_y0r = -f32::MAX;
        assert!(CieLabToRgb::init(&bad_disp, D65_WHITE).is_err());
    }
}

#[test]
fn t20_8_to_11_validation_tiles_padded_begin_get_end_and_safety() {
    let sys = LibTiffSys::open();
    let close_fn: unsafe extern "C" fn(*mut c_void) =
        unsafe { *sys.lib.symbol("TIFFClose").unwrap() };
    let set_u16: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int =
        unsafe { *sys.lib.symbol("TIFFSetField").unwrap() };
    let write_tile: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize =
        unsafe { *sys.lib.symbol("TIFFWriteRawTile").unwrap() };
    let write_dir: unsafe extern "C" fn(*mut c_void) -> c_int =
        unsafe { *sys.lib.symbol("TIFFWriteDirectory").unwrap() };

    // 1. rgba_image_ok_with_ink_set & Mask & Lab spp=4
    let mut hcmyk = RgbaImageHeader::new_rgb(2, 2, 4);
    hcmyk.photometric = Photometric::Separated;
    assert!(rgba_image_ok_with_ink_set(&hcmyk, 1).is_ok());
    assert!(rgba_image_ok_with_ink_set(&hcmyk, 2).is_err());

    let mut hmask = RgbaImageHeader::new_rgb(2, 2, 1);
    hmask.photometric = Photometric::Mask;
    assert!(rgba_image_ok(&hmask).is_err());

    let mut hlab4 = RgbaImageHeader::new_rgb(2, 2, 4);
    hlab4.photometric = Photometric::CieLab;
    assert!(rgba_image_ok(&hlab4).is_err());

    // 2. read_rgba_strip origin check & read_rgba_tile / read_rgba_tile_padded parity
    let mut hs = RgbaImageHeader::new_rgb(2, 4, 3);
    hs.rows_per_strip = 2;
    let mut srcs = MockRaster::new_striped(hs, vec![vec![10u8; 12], vec![20u8; 12]]);
    assert!(read_rgba_strip(&mut srcs, 1, Orientation::TopLeft, true).is_err());
    assert!(read_rgba_strip(&mut srcs, 2, Orientation::TopLeft, true).is_ok());

    let w = 18u32;
    let h = 17u32;
    let tw = 16u32;
    let th = 16u32;
    let tiles: Vec<Vec<u8>> = (0..4)
        .map(|t| {
            (0..(tw * th * 3))
                .map(|i| (((i + t * 37) * 13) & 0xFF) as u8)
                .collect()
        })
        .collect();
    let (tif, mem) = sys.make_mem("w", Vec::new());
    unsafe {
        assert_eq!(set_u16(tif, 256, w), 1);
        assert_eq!(set_u16(tif, 257, h), 1);
        assert_eq!(set_u16(tif, 258, 8), 1);
        assert_eq!(set_u16(tif, 259, 1), 1);
        assert_eq!(set_u16(tif, 277, 3), 1);
        assert_eq!(set_u16(tif, 262, 2), 1);
        assert_eq!(set_u16(tif, 284, 1), 1);
        assert_eq!(set_u16(tif, 322, tw), 1);
        assert_eq!(set_u16(tif, 323, th), 1);
        for (idx, tb) in tiles.iter().enumerate() {
            let wr = write_tile(tif, idx as u32, tb.as_ptr().cast(), tb.len() as isize);
            assert_eq!(wr, tb.len() as isize);
        }
        assert_eq!(write_dir(tif), 1);
        close_fn(tif);
    }

    let mut ht = RgbaImageHeader::new_rgb(w, h, 3);
    ht.is_tiled = true;
    ht.tile_width = tw;
    ht.tile_length = th;
    let mut srct = MockRaster::new_tiled(ht, tiles);
    // Non-origin tile coordinates rejected
    assert!(read_rgba_tile(&mut srct, 1, 0, Orientation::TopLeft, true).is_err());
    assert!(read_rgba_tile(&mut srct, 0, 2, Orientation::TopLeft, true).is_err());
    // Clipped tile (2x1) via read_rgba_tile_clipped
    let clipped = read_rgba_tile_clipped(&mut srct, 16, 16, Orientation::BotLeft, true).unwrap();
    assert_eq!((clipped.width, clipped.height), (2, 1));
    // Padded tile (16x16) via both read_rgba_tile and read_rgba_tile_padded matches C TIFFReadRGBATileExt byte-for-byte
    let tile_default = read_rgba_tile(&mut srct, 16, 16, Orientation::BotLeft, true).unwrap();
    let padded = read_rgba_tile_padded(&mut srct, 16, 16, Orientation::BotLeft, true).unwrap();
    let (c_ok, c_tile) = sys.read_rgba_tile_ext(mem.data.clone(), 16, 16, tw, th);
    assert_eq!(c_ok, 1);
    assert_eq!((tile_default.width, tile_default.height), (tw, th));
    assert_eq!(tile_default.pixels, c_tile);
    assert_eq!((padded.width, padded.height), (tw, th));
    assert_eq!(padded.pixels, c_tile);

    // 3. RgbaImageReader Begin/Get/End with row_offset/col_offset & RawPutHook
    {
        let mut h_off = RgbaImageHeader::new_rgb(3, 3, 3);
        h_off.rows_per_strip = 3;
        let mut raw = Vec::new();
        for y in 0..3u8 {
            for x in 0..3u8 {
                raw.extend_from_slice(&[x * 10 + 1, y * 10 + 2, 50]);
            }
        }
        let mut src_off = MockRaster::new_striped(h_off, vec![raw]);
        let mut reader = RgbaImageReader::begin_source(&src_off, true).unwrap();
        reader.req_orientation = Orientation::TopLeft;
        reader.col_offset = 1;
        reader.row_offset = 1;
        let mut dst = vec![0u32; 4];
        reader.get(&mut src_off, &mut dst, 2, 2).unwrap();
        assert_eq!(dst[0], pack_abgr(11, 12, 50, 255));
        assert_eq!(dst[3], pack_abgr(21, 22, 50, 255));

        struct InvertHook;
        impl RawPutHook for InvertHook {
            fn put_contig(
                &mut self,
                _header: &RgbaImageHeader,
                x0: u32,
                y0: u32,
                w: u32,
                h: u32,
                _stride_w: usize,
                src: &[u8],
                dst_raster: &mut [u32],
                dst_stride: usize,
            ) -> Result<()> {
                for ry in 0..h as usize {
                    for rx in 0..w as usize {
                        let s = &src[(ry * (w as usize) + rx) * 3..];
                        dst_raster[(y0 as usize + ry) * dst_stride + (x0 as usize + rx)] =
                            pack_abgr(255 - s[0], 255 - s[1], 255 - s[2], 255);
                    }
                }
                Ok(())
            }
            fn put_separate(
                &mut self,
                _header: &RgbaImageHeader,
                _x0: u32,
                _y0: u32,
                _w: u32,
                _h: u32,
                _stride_w: usize,
                _planes: &[&[u8]],
                _dst_raster: &mut [u32],
                _dst_stride: usize,
            ) -> Result<()> {
                Ok(())
            }
        }
        let mut dst_full = vec![0u32; 9];
        let mut hook = InvertHook;
        reader.col_offset = 0;
        reader.row_offset = 0;
        reader
            .get_with_hook(&mut src_off, &mut dst_full, 3, 3, &mut hook)
            .unwrap();
        assert_eq!(dst_full[0], pack_abgr(254, 253, 205, 255));
        reader.end();
    }

    // 4. SAFE-S1T20-R1-001 & R1-002: AllocTracker enforcement & Separate plane index overflow
    {
        let opts = OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(1024),
            max_compression_ratio: None,
            strip_chop: true,
        };
        let mut h_huge = RgbaImageHeader::new_rgb(0x8000_0000, 0x8000_0000, 3);
        let mut src_huge = MockRaster::new_striped(h_huge.clone(), vec![]);
        src_huge.tracker = Some(AllocTracker::new(&opts));
        assert!(read_rgba_image_oriented(&mut src_huge, Orientation::TopLeft, true).is_err());
        assert!(read_rgba_strip(&mut src_huge, 0, Orientation::TopLeft, false).is_err());

        h_huge.width = 4096;
        h_huge.height = 4096;
        let mut src_4k = MockRaster::new_striped(h_huge, vec![]);
        src_4k.tracker = Some(AllocTracker::new(&opts));
        assert!(matches!(
            read_rgba_image_oriented(&mut src_4k, Orientation::TopLeft, true),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        let mut sink = AbgrDummySink;
        assert!(read_rgba_image_with_sink(&mut src_4k, &mut sink, true).is_err());

        // Separate plane index u32 overflow (SAFE-S1T20-R1-002)
        let mut h_sep_ovf = RgbaImageHeader::new_rgb(1, 0x6000_0000, 4);
        h_sep_ovf.rows_per_strip = 1;
        h_sep_ovf.planar_config = PlanarConfig::Separate;
        let mut src_sep = MockRaster::new_striped(h_sep_ovf, vec![]);
        assert!(matches!(
            read_rgba_strip(&mut src_sep, 0, Orientation::TopLeft, true),
            Err(TiffError::Overflow(_))
        ));
    }

    // 5. PlanarConfig::Separate MinIsWhite documented consistency (BUG-LIBTIFF-012)
    {
        let mut h_mw = RgbaImageHeader::new_rgb(1, 1, 2);
        h_mw.photometric = Photometric::MinIsWhite;
        h_mw.planar_config = PlanarConfig::Separate;
        h_mw.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let mut src_mw = MockRaster::new_striped(h_mw, vec![vec![200], vec![128]]);
        let img_mw = read_rgba_image_oriented(&mut src_mw, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img_mw.pixels[0]), [55, 55, 55, 128]);
    }

    // Check ColorMap sanity for compiler warning-free test
    let _ = ColorMap::from_channels(&[0, 1], &[0, 1], &[0, 1], 1).unwrap();
}

struct AbgrDummySink;
impl PixelSink for AbgrDummySink {
    fn put_block(
        &mut self,
        _x0: usize,
        _y0: usize,
        _w: usize,
        _h: usize,
        _b: &[u32],
    ) -> Result<()> {
        Ok(())
    }
}
