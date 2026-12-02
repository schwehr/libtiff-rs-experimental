// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! End-to-end integration and differential oracle tests for `TiffFile`'s direct
//! `RasterSource` implementation and `rgba_image_ok` / `read_rgba_image` /
//! `read_rgba_image_oriented` / `read_rgba_strip` / `read_rgba_tile` methods.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;

use diff_harness::DynLibrary;
use libtiff_core::codec_bridge::CodecOptionValue;
use libtiff_core::codecs::pixarlog::PixarLogDataFmt;
use libtiff_core::codecs::sgilog::SgiLogDataFmt;
use libtiff_core::common::{
    FillOrder, OpenOptions, Photometric, PlanarConfig, SampleFormat, TiffError, compression,
};
use libtiff_core::ifd::{ContainerFormat, IfdFile, TagValue as IfdTagValue, tag as ifd_tag};
use libtiff_core::io::MemIo;
use libtiff_core::rgba::{
    ExtraSample, Orientation, PixelSink, RasterSource, pack_abgr, read_rgba_image_with_sink,
};
use libtiff_core::tags::{Rational, TagValue, tag_ids};
use libtiff_core::{Result, TiffFile};

#[repr(C)]
struct MemBuf {
    data: Vec<u8>,
    pos: usize,
}

// SAFETY: C ABI read callback matching libtiff.so.6 `TIFFReadWriteProc`.
unsafe extern "C" fn mem_read(h: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    // SAFETY: `h` points to a valid `MemBuf` boxed for the lifetime of the C `TIFF*` handle.
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    let n = usize::try_from(size).unwrap_or(0);
    let avail = st.data.len().saturating_sub(st.pos);
    let to_copy = n.min(avail);
    if to_copy > 0 {
        // SAFETY: Source slice in `st.data` and destination `buf` have at least `to_copy` non-overlapping bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(st.data.as_ptr().add(st.pos), buf.cast::<u8>(), to_copy);
        }
        st.pos += to_copy;
    }
    to_copy as isize
}

// SAFETY: C ABI write callback matching libtiff.so.6 `TIFFReadWriteProc`.
unsafe extern "C" fn mem_write(h: *mut c_void, buf: *const c_void, size: isize) -> isize {
    // SAFETY: `h` points to a valid `MemBuf` boxed for the lifetime of the C `TIFF*` handle.
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    let n = usize::try_from(size).unwrap_or(0);
    let end = st.pos + n;
    if end > st.data.len() {
        st.data.resize(end, 0);
    }
    if n > 0 {
        // SAFETY: `buf` holds at least `n` readable bytes non-overlapping with `st.data`.
        unsafe {
            core::ptr::copy_nonoverlapping(buf.cast::<u8>(), st.data.as_mut_ptr().add(st.pos), n);
        }
        st.pos = end;
    }
    n as isize
}

// SAFETY: C ABI seek callback matching libtiff.so.6 `TIFFSeekProc`.
unsafe extern "C" fn mem_seek(h: *mut c_void, off: u64, whence: c_int) -> u64 {
    // SAFETY: `h` points to a valid `MemBuf`.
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

// SAFETY: C ABI close callback matching libtiff.so.6 `TIFFCloseProc`.
unsafe extern "C" fn mem_close(_h: *mut c_void) -> c_int {
    0
}

// SAFETY: C ABI size callback matching libtiff.so.6 `TIFFSizeProc`.
unsafe extern "C" fn mem_size(h: *mut c_void) -> u64 {
    // SAFETY: `h` points to a valid `MemBuf`.
    let st = unsafe { &*h.cast::<MemBuf>() };
    st.data.len() as u64
}

// SAFETY: C ABI map callback matching libtiff.so.6 `TIFFMapFileProc`.
unsafe extern "C" fn mem_map(h: *mut c_void, base: *mut *mut c_void, size: *mut u64) -> c_int {
    // SAFETY: `h` points to a valid `MemBuf` whose backing buffer stays pinned during read-only opens.
    let st = unsafe { &mut *h.cast::<MemBuf>() };
    if st.data.is_empty() {
        return 0;
    }
    // SAFETY: `base` and `size` are non-null output pointers provided by `libtiff`.
    unsafe {
        *base = st.data.as_mut_ptr().cast();
        *size = st.data.len() as u64;
    }
    1
}

// SAFETY: C ABI unmap callback matching libtiff.so.6 `TIFFUnmapFileProc`.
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

    fn open_mem(&self, mode: &str, bytes: Vec<u8>) -> (*mut c_void, Box<MemBuf>) {
        // SAFETY: Matches `TIFFClientOpen` signature in `/usr/include/x86_64-linux-gnu/tiffio.h`.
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
        // SAFETY: `TIFFClientOpen` is resolved with matching C ABI signature.
        let client_open: ClientOpenFn = unsafe { *self.lib.symbol("TIFFClientOpen").unwrap() };
        let mut mem = Box::new(MemBuf {
            data: bytes,
            pos: 0,
        });
        let name = CString::new("rgba_integ.tif").unwrap();
        let m = CString::new(mode).unwrap();
        // SAFETY: Callback pointers match C ABI and `mem` lives for the duration of the handle.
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
        assert!(!tif.is_null(), "TIFFClientOpen failed");
        (tif, mem)
    }

    fn close(&self, tif: *mut c_void) {
        // SAFETY: Matches `TIFFClose` signature in `tiffio.h`.
        let close_fn: unsafe extern "C" fn(*mut c_void) =
            // SAFETY: `TIFFClose` symbol resolved with matching C ABI.
            unsafe { *self.lib.symbol("TIFFClose").unwrap() };
        // SAFETY: `tif` is an open handle from `open_mem`.
        unsafe { close_fn(tif) };
    }

    fn read_rgba_image(&self, bytes: Vec<u8>, w: u32, h: u32) -> (c_int, Vec<u32>) {
        // SAFETY: Matches `TIFFReadRGBAImage` signature in `tiffio.h`.
        let read_fn: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int) -> c_int =
            // SAFETY: `TIFFReadRGBAImage` resolved with matching C ABI.
            unsafe { *self.lib.symbol("TIFFReadRGBAImage").unwrap() };
        let (tif, _mem) = self.open_mem("r", bytes);
        let mut out = vec![0u32; (w * h) as usize];
        // SAFETY: `out` has capacity `w * h` pixels and `tif` is valid.
        let ok = unsafe { read_fn(tif, w, h, out.as_mut_ptr(), 1) };
        self.close(tif);
        (ok, out)
    }

    fn read_rgba_oriented(
        &self,
        bytes: Vec<u8>,
        w: u32,
        h: u32,
        req_orient: c_int,
    ) -> (c_int, Vec<u32>) {
        // SAFETY: Matches `TIFFReadRGBAImageOriented` signature in `tiffio.h`.
        let read_fn: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int, c_int) -> c_int =
            // SAFETY: `TIFFReadRGBAImageOriented` resolved with matching C ABI.
            unsafe { *self.lib.symbol("TIFFReadRGBAImageOriented").unwrap() };
        let (tif, _mem) = self.open_mem("r", bytes);
        let mut out = vec![0u32; (w * h) as usize];
        // SAFETY: `out` has capacity `w * h` pixels and `tif` is valid.
        let ok = unsafe { read_fn(tif, w, h, out.as_mut_ptr(), req_orient, 1) };
        self.close(tif);
        (ok, out)
    }

    fn read_rgba_strip_ext(&self, bytes: Vec<u8>, row: u32, buf_len: usize) -> (c_int, Vec<u32>) {
        // SAFETY: Matches `TIFFReadRGBAStripExt` signature in `tiffio.h`.
        let read_fn: unsafe extern "C" fn(*mut c_void, u32, *mut u32, c_int) -> c_int =
            // SAFETY: `TIFFReadRGBAStripExt` resolved with matching C ABI.
            unsafe { *self.lib.symbol("TIFFReadRGBAStripExt").unwrap() };
        let (tif, _mem) = self.open_mem("r", bytes);
        let mut out = vec![0u32; buf_len];
        // SAFETY: `out` is allocated for `buf_len` pixels for the target strip.
        let ok = unsafe { read_fn(tif, row, out.as_mut_ptr(), 1) };
        self.close(tif);
        (ok, out)
    }

    fn read_rgba_tile_ext(
        &self,
        bytes: Vec<u8>,
        col: u32,
        row: u32,
        buf_len: usize,
    ) -> (c_int, Vec<u32>) {
        // SAFETY: Matches `TIFFReadRGBATileExt` signature in `tiffio.h`.
        let read_fn: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int) -> c_int =
            // SAFETY: `TIFFReadRGBATileExt` resolved with matching C ABI.
            unsafe { *self.lib.symbol("TIFFReadRGBATileExt").unwrap() };
        let (tif, _mem) = self.open_mem("r", bytes);
        let mut out = vec![0u32; buf_len];
        // SAFETY: `out` is allocated for `buf_len` pixels (`tw * th`).
        let ok = unsafe { read_fn(tif, col, row, out.as_mut_ptr(), 1) };
        self.close(tif);
        (ok, out)
    }
}

fn setup_basic_dir(
    tf: &mut TiffFile<MemIo>,
    w: u32,
    h: u32,
    bps: u16,
    spp: u16,
    photo: Photometric,
    comp: u16,
) {
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
        .unwrap();
    tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
        .unwrap();
    tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
}

struct SinkCounter(usize);

impl PixelSink for SinkCounter {
    fn put_block(
        &mut self,
        _x0: usize,
        _y0: usize,
        _bw: usize,
        _bh: usize,
        abgr_block: &[u32],
    ) -> Result<()> {
        self.0 += abgr_block.len();
        Ok(())
    }
}

#[test]
fn tiff_file_rgba_ok_header_sync_and_errors() {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    // Blank directory (0x0) cannot be converted.
    assert!(matches!(
        tf.rgba_image_ok(),
        Err(TiffError::InvalidDimensions(_))
    ));
    assert_eq!(tf.rgba_header().width, 0);

    // Palette without ColorMap fails validation.
    setup_basic_dir(&mut tf, 4, 4, 8, 1, Photometric::Palette, compression::NONE);
    assert!(matches!(
        tf.rgba_image_ok(),
        Err(TiffError::InvalidTag(320))
    ));

    // Fix to valid 8-bit RGB, set Orientation then unset it, testing sync_rgba_header in set/unset.
    tf.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Rgb as u16]),
    )
    .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![6]))
        .unwrap();
    assert_eq!(tf.rgba_header().orientation, Orientation::RightTop);
    assert!(tf.unset_field(tag_ids::ORIENTATION));
    assert_eq!(tf.rgba_header().orientation, Orientation::TopLeft);
    assert!(tf.rgba_image_ok().is_ok());

    // Calling read_rgba_tile on striped file returns InvalidParameter.
    assert!(matches!(
        tf.read_rgba_tile(0, 0, Orientation::TopLeft, true),
        Err(TiffError::InvalidParameter(_))
    ));

    // Write all 4 rows in write mode and read back before closing directory.
    // Exercises RasterSource::read_decoded_strip in write mode (`mode.is_write == true`).
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    let row0 = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let row1 = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let row2 = vec![200, 150, 100, 210, 160, 110, 220, 170, 120, 230, 180, 130];
    let row3 = vec![20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130];
    tf.write_scanline(&row0, 0, 0).unwrap();
    tf.write_scanline(&row1, 1, 0).unwrap();
    tf.write_scanline(&row2, 2, 0).unwrap();
    tf.write_scanline(&row3, 3, 0).unwrap();
    let partial_img = tf
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(partial_img.width, 4);
    assert_eq!(partial_img.height, 4);
    assert_eq!(partial_img.pixels[0], pack_abgr(10, 20, 30, 255));
    assert_eq!(partial_img.pixels[4], pack_abgr(1, 2, 3, 255));
    assert_eq!(partial_img.pixels[8], pack_abgr(200, 150, 100, 255));
    assert_eq!(partial_img.pixels[12], pack_abgr(20, 30, 40, 255));

    // Finish directory, write a fresh second tiled directory, verify read_rgba_strip fails on tiled.
    let _ = tf.write_directory().unwrap();
    setup_basic_dir(&mut tf, 16, 16, 8, 3, Photometric::Rgb, compression::NONE);
    tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    let tile_bytes = vec![77u8; 16 * 16 * 3];
    tf.write_encoded_tile(0, &tile_bytes).unwrap();
    assert!(matches!(
        tf.read_rgba_strip(0, Orientation::TopLeft, true),
        Err(TiffError::InvalidParameter(_))
    ));
    let t_img = <TiffFile<MemIo> as RasterSource>::read_decoded_tile(&mut tf, 0).unwrap();
    assert_eq!(t_img.len(), 16 * 16 * 3);
    let _ = tf.write_directory().unwrap();

    // Corrupt strip case: short raw strip should error on stop_on_err=true, record error on false.
    let mut bad = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(&mut bad, 4, 4, 8, 3, Photometric::Rgb, compression::NONE);
    bad.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    bad.write_encoded_strip(0, &[9u8; 4 * 2 * 3]).unwrap();
    bad.write_raw_strip(1, &[1u8; 3]).unwrap(); // too short for strip 1!
    let _ = bad.write_directory().unwrap();
    let raw_bad = bad.into_io().into_vec();
    let mut r_bad = TiffFile::open(MemIo::read_only(raw_bad), "r").unwrap();
    assert!(r_bad.read_rgba_image(true).is_err());
    let tol = r_bad.read_rgba_image(false).unwrap();
    assert_eq!(tol.read_errors.len(), 1);
    assert_eq!(tol.width, 4);
    assert_eq!(tol.height, 4);
}

#[test]
fn tiff_file_rgba_strips_tiles_orientations_extra_endian_parity() {
    let sys = LibTiffSys::open();

    // 1. Multi-strip + ExtraSamples (Associated, Unassociated, Unspecified, Unknown->Unspecified) + Orientation
    for &(extra, orient) in &[
        (Some(1u16), Orientation::TopLeft),
        (Some(2u16), Orientation::BotLeft),
        (Some(0u16), Orientation::RightTop),
        (Some(1u16), Orientation::LeftBot),
        (Some(99u16), Orientation::LeftBot),
        (None, Orientation::BotRight),
    ] {
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        let w = 5u32;
        let h = 7u32;
        let spp = if extra.is_some() { 4u16 } else { 3u16 };
        setup_basic_dir(&mut tf, w, h, 8, spp, Photometric::Rgb, compression::NONE);
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![orient as u16]))
            .unwrap();
        if let Some(ex) = extra {
            tf.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![ex]))
                .unwrap();
        }
        for y in 0..h {
            let mut row = Vec::with_capacity((w * u32::from(spp)) as usize);
            for x in 0..w {
                row.push(((x * 41 + y * 17 + 10) & 0xff) as u8);
                row.push(((x * 23 + y * 53 + 20) & 0xff) as u8);
                row.push(((x * 13 + y * 37 + 30) & 0xff) as u8);
                if spp == 4 {
                    row.push(((x * 30 + y * 25 + 64) & 0xff) as u8);
                }
            }
            tf.write_scanline(&row, y, 0).unwrap();
        }
        let _ = tf.write_directory().unwrap();
        let bytes = tf.into_io().into_vec();

        let mut rt = TiffFile::open(MemIo::read_only(bytes.clone()), "r").unwrap();
        // read_rgba_image uses BotLeft parity matching TIFFReadRGBAImage (flip-only on 5..=8)
        let r_bot = rt.read_rgba_image(true).unwrap();
        let r_top = rt
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        // libtiff's _TIFFVSetField rejects out-of-spec ExtraSamples (> 2) on directory open;
        // verify Rust treats unknown ExtraSamples=99 identically to Unspecified (0) and diff all valid tags against libtiff.
        if extra == Some(99u16) {
            assert_eq!(
                rt.rgba_header().extra_samples,
                vec![libtiff_core::rgba::ExtraSample::Unspecified]
            );
        } else {
            let (c_ok, c_bot) = sys.read_rgba_image(bytes.clone(), r_bot.width, r_bot.height);
            assert_eq!(c_ok, 1);
            assert_eq!(
                r_bot.pixels, c_bot,
                "BotLeft parity extra={extra:?} orient={orient:?}"
            );

            let (c_ok2, c_top) =
                sys.read_rgba_oriented(bytes.clone(), r_top.width, r_top.height, 1);
            assert_eq!(c_ok2, 1);
            assert_eq!(
                r_top.pixels, c_top,
                "TopLeft parity extra={extra:?} orient={orient:?}"
            );
        }

        // read_rgba_strip on strip 0 (row=0) & strip 1 (row=3) when orientation==TopLeft
        if orient == Orientation::TopLeft {
            let rs0 = rt.read_rgba_strip(0, Orientation::BotLeft, true).unwrap();
            let (c_s0_ok, c_s0) = sys.read_rgba_strip_ext(bytes.clone(), 0, (w * 3) as usize);
            assert_eq!(c_s0_ok, 1);
            assert_eq!(rs0.pixels, c_s0, "strip 0 parity extra={extra:?}");

            let rs1 = rt.read_rgba_strip(3, Orientation::BotLeft, true).unwrap();
            let (c_s1_ok, c_s1) = sys.read_rgba_strip_ext(bytes.clone(), 3, (w * 3) as usize);
            assert_eq!(c_s1_ok, 1);
            assert_eq!(rs1.pixels, c_s1, "strip 1 parity extra={extra:?}");
        }
    }

    // 2. STRIPCHOP equivalence ("r" vs "rc")
    {
        let w = 64u32;
        let h = 200u32; // 64*200*3 = 38,400 bytes -> chopped into multiple strips on "r"
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(&mut tf, w, h, 8, 3, Photometric::Rgb, compression::NONE);
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
            .unwrap();
        let mut strip_data = vec![0u8; (w * h * 3) as usize];
        for (idx, b) in strip_data.iter_mut().enumerate() {
            *b = ((idx * 17 + 3) & 0xff) as u8;
        }
        tf.write_encoded_strip(0, &strip_data).unwrap();
        let _ = tf.write_directory().unwrap();
        let bytes = tf.into_io().into_vec();

        let mut r_chop = TiffFile::open(MemIo::read_only(bytes.clone()), "r").unwrap();
        let mut r_nochop = TiffFile::open(MemIo::read_only(bytes.clone()), "rc").unwrap();
        assert!(r_chop.rgba_header().rows_per_strip < h);
        assert_eq!(r_nochop.rgba_header().rows_per_strip, h);

        let img_chop = r_chop
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        let img_nochop = r_nochop
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        let (c_ok, c_px) = sys.read_rgba_oriented(bytes, w, h, 1);
        assert_eq!(c_ok, 1);
        assert_eq!(img_chop.pixels, c_px);
        assert_eq!(img_nochop.pixels, c_px);
    }

    // 3. Tiled Contig & Separate RGB (edge clipped + interior tiles)
    for &planar in &[PlanarConfig::Contig, PlanarConfig::Separate] {
        let w = 20u32;
        let h = 18u32;
        let tw = 16u32;
        let th = 16u32;
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(&mut tf, w, h, 8, 3, Photometric::Rgb, compression::NONE);
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![planar as u16]))
            .unwrap();
        tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![tw]))
            .unwrap();
        tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![th]))
            .unwrap();

        let n_tiles = tf.number_of_tiles().unwrap();
        for t in 0..n_tiles {
            if planar == PlanarConfig::Contig {
                let mut buf = vec![0u8; (tw * th * 3) as usize];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = (((i as u32 * 13) + t * 59) & 0xff) as u8;
                }
                tf.write_encoded_tile(t, &buf).unwrap();
            } else {
                let mut buf = vec![0u8; (tw * th) as usize];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = (((i as u32 * 29) + t * 43) & 0xff) as u8;
                }
                tf.write_encoded_tile(t, &buf).unwrap();
            }
        }
        let _ = tf.write_directory().unwrap();
        let bytes = tf.into_io().into_vec();

        let mut rt = TiffFile::open(MemIo::read_only(bytes.clone()), "r").unwrap();
        let r_img = rt
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        let mut rt_rm = TiffFile::open(MemIo::read_only(bytes.clone()), "rm").unwrap();
        let r_rm_img = rt_rm
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        assert_eq!(r_img.pixels, r_rm_img.pixels);
        let (c_ok, c_px) = sys.read_rgba_oriented(bytes.clone(), w, h, 1);
        assert_eq!(c_ok, 1, "c_ok failed for planar={planar:?}");
        assert_eq!(r_img.pixels, c_px, "tiled parity planar={planar:?}");

        // Interior tile (0, 0) via read_rgba_tile matches TIFFReadRGBATileExt in BotLeft.
        let r_t0 = rt.read_rgba_tile(0, 0, Orientation::BotLeft, true).unwrap();
        let (c_t_ok, c_t0) = sys.read_rgba_tile_ext(bytes.clone(), 0, 0, (tw * th) as usize);
        assert_eq!(c_t_ok, 1);
        assert_eq!(r_t0.pixels, c_t0, "tile(0,0) parity planar={planar:?}");

        // Edge tile (16, 16): read_rgba_tile_clipped returns 4x2, while read_rgba_tile returns
        // C-compatible tw x th (16x16) zero-padded tile matching TIFFReadRGBATileExt.
        let r_edge_clipped = rt
            .read_rgba_tile_clipped(16, 16, Orientation::TopLeft, true)
            .unwrap();
        assert_eq!((r_edge_clipped.width, r_edge_clipped.height), (4, 2));
        let r_edge_padded = rt
            .read_rgba_tile(16, 16, Orientation::BotLeft, true)
            .unwrap();
        let (c_e_ok, c_e_px) = sys.read_rgba_tile_ext(bytes.clone(), 16, 16, (tw * th) as usize);
        assert_eq!(c_e_ok, 1);
        assert_eq!((r_edge_padded.width, r_edge_padded.height), (tw, th));
        assert_eq!(
            r_edge_padded.pixels, c_e_px,
            "edge tile(16,16) parity planar={planar:?}"
        );
    }

    // 4. Big-Endian 16-bit RGB + 32-bit IEEE float Grayscale + FillOrder Lsb2Msb 1-bit Grayscale
    {
        // Big-endian 16-bit RGB (verifies NO double byte-swap between TiffFile & RowConverter)
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(&mut tf, 4, 2, 16, 3, Photometric::Rgb, compression::NONE);
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        let mut samples = Vec::new();
        for i in 0..8u16 {
            samples.extend_from_slice(&(i * 8000).to_ne_bytes());
            samples.extend_from_slice(&(65535 - i * 7000).to_ne_bytes());
            samples.extend_from_slice(&(i * 4096 + 1024).to_ne_bytes());
        }
        tf.write_encoded_strip(0, &samples).unwrap();
        let _ = tf.write_directory().unwrap();
        let bytes = tf.into_io().into_vec();
        let mut rt = TiffFile::open(MemIo::read_only(bytes.clone()), "r").unwrap();
        let r_img = rt
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        let (c_ok, c_px) = sys.read_rgba_oriented(bytes, 4, 2, 1);
        assert_eq!(c_ok, 1);
        assert_eq!(r_img.pixels, c_px, "BE 16-bit RGB byte-exact parity");
        assert_eq!(r_img.pixels[0], pack_abgr(0, 255, 4, 255));
        assert_eq!(
            r_img.pixels[6],
            pack_abgr(
                libtiff_core::rgba::bitdepth_16_to_8(48000),
                libtiff_core::rgba::bitdepth_16_to_8(23535),
                libtiff_core::rgba::bitdepth_16_to_8(25600),
                255
            )
        );

        // Big-endian 32-bit IEEE float grayscale
        let mut tf_fp = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(
            &mut tf_fp,
            4,
            2,
            32,
            1,
            Photometric::MinIsBlack,
            compression::NONE,
        );
        tf_fp
            .set_field(
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
            )
            .unwrap();
        tf_fp
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        let mut fp_bytes = Vec::new();
        for &v in &[0.0f32, 0.25, 0.5, 0.75, 1.0, -0.2, 1.5, 0.125] {
            fp_bytes.extend_from_slice(&v.to_ne_bytes());
        }
        tf_fp.write_encoded_strip(0, &fp_bytes).unwrap();
        let _ = tf_fp.write_directory().unwrap();
        let fp_raw = tf_fp.into_io().into_vec();
        let mut r_fp = TiffFile::open(MemIo::read_only(fp_raw.clone()), "r").unwrap();
        let img_fp = r_fp
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        // Verify normalized float ramps monotonically; note RGBA float conversion clamps [0,1].
        assert_eq!(img_fp.pixels[0], pack_abgr(0, 0, 0, 255));
        assert_eq!(img_fp.pixels[4], pack_abgr(255, 255, 255, 255));
        assert_eq!(img_fp.pixels[5], pack_abgr(0, 0, 0, 255));
        assert_eq!(img_fp.pixels[6], pack_abgr(255, 255, 255, 255));

        // FillOrder Lsb2Msb 1-bit grayscale (verifies NO double bit-reversal!)
        let mut tf_fo = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(
            &mut tf_fo,
            8,
            2,
            1,
            1,
            Photometric::MinIsBlack,
            compression::NONE,
        );
        tf_fo
            .set_field(
                tag_ids::FILLORDER,
                TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
            )
            .unwrap();
        tf_fo
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        tf_fo
            .write_encoded_strip(0, &[0b1010_0110, 0b0000_1111])
            .unwrap();
        let _ = tf_fo.write_directory().unwrap();
        let fo_raw = tf_fo.into_io().into_vec();
        let mut r_fo = TiffFile::open(MemIo::read_only(fo_raw.clone()), "r").unwrap();
        let img_fo = r_fo
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        let (c_fo_ok, c_fo_px) = sys.read_rgba_oriented(fo_raw, 8, 2, 1);
        assert_eq!(c_fo_ok, 1);
        assert_eq!(img_fo.pixels, c_fo_px, "FillOrder=Lsb2Msb 1-bit parity");
    }
}

#[test]
fn tiff_file_rgba_palette_ycbcr_lab_and_multi_dir() {
    let sys = LibTiffSys::open();

    // 1. Palette (4-bit and 8-bit) + multi-directory navigation (reload_active_directory)
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(&mut tf, 4, 2, 4, 1, Photometric::Palette, compression::NONE);
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    let mut cmap4 = vec![0u16; 16 * 3];
    for i in 0..16usize {
        cmap4[i] = (i as u16) * 4096;
        cmap4[16 + i] = ((15 - i) as u16) * 4096;
        cmap4[32 + i] = ((i * 7) as u16) * 256;
    }
    tf.set_field(tag_ids::COLORMAP, TagValue::Shorts(cmap4))
        .unwrap();
    tf.write_encoded_strip(0, &[0x01, 0x23, 0x45, 0x67])
        .unwrap();
    let _ = tf.write_directory().unwrap();

    // Dir 1: YCbCr 2x2 with custom YCbCrCoefficients, YCbCrPositioning=2 (Cosited), ReferenceBlackWhite
    setup_basic_dir(&mut tf, 6, 4, 8, 3, Photometric::YCbCr, compression::NONE);
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    tf.set_field(tag_ids::YCBCRPOSITIONING, TagValue::Shorts(vec![2]))
        .unwrap();
    tf.set_field(
        tag_ids::YCBCRCOEFFICIENTS,
        TagValue::Rationals(vec![
            Rational::new(2126, 10000),
            Rational::new(7152, 10000),
            Rational::new(722, 10000),
        ]),
    )
    .unwrap();
    tf.set_field(
        tag_ids::REFERENCEBLACKWHITE,
        TagValue::Rationals(vec![
            Rational::new(16, 1),
            Rational::new(235, 1),
            Rational::new(128, 1),
            Rational::new(240, 1),
            Rational::new(128, 1),
            Rational::new(240, 1),
        ]),
    )
    .unwrap();
    let mb_bytes: Vec<u8> = (0..(3 * 2 * 6))
        .map(|i| ((i * 19 + 50) & 0xff) as u8)
        .collect();
    tf.write_encoded_strip(0, &mb_bytes).unwrap();
    let _ = tf.write_directory().unwrap();

    // Dir 2: CIELab with custom WhitePoint (D65)
    setup_basic_dir(&mut tf, 3, 2, 8, 3, Photometric::CieLab, compression::NONE);
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(
        tag_ids::WHITEPOINT,
        TagValue::Rationals(vec![Rational::new(3127, 10000), Rational::new(3290, 10000)]),
    )
    .unwrap();
    tf.write_encoded_strip(
        0,
        &[
            128, 0, 0, 200, 20, 236, 64, 246, 10, 255, 0, 0, 0, 0, 0, 180, 30, 216,
        ],
    )
    .unwrap();
    let _ = tf.write_directory().unwrap();

    // Dir 3: ITULab with custom DECODE tag
    setup_basic_dir(&mut tf, 2, 1, 8, 3, Photometric::ItuLab, compression::NONE);
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    tf.set_field(
        tag_ids::DECODE,
        TagValue::SRationals(vec![
            libtiff_core::tags::SRational::new(0, 1),
            libtiff_core::tags::SRational::new(100, 1),
            libtiff_core::tags::SRational::new(-85, 1),
            libtiff_core::tags::SRational::new(85, 1),
            libtiff_core::tags::SRational::new(-75, 1),
            libtiff_core::tags::SRational::new(125, 1),
        ]),
    )
    .unwrap();
    tf.write_encoded_strip(0, &[128, 128, 96, 200, 148, 116])
        .unwrap();
    let _ = tf.write_directory().unwrap();

    let raw_bytes = tf.into_io().into_vec();
    let mut rt = TiffFile::open(MemIo::read_only(raw_bytes.clone()), "r").unwrap();

    // Verify Dir 0 (4-bit Palette)
    let p_img = rt
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    let (c_ok0, c_px0) = sys.read_rgba_oriented(raw_bytes.clone(), 4, 2, 1);
    assert_eq!(c_ok0, 1);
    assert_eq!(p_img.pixels, c_px0);

    // Advance to Dir 1 (YCbCr)
    assert!(rt.read_directory().unwrap());
    let y_img = rt
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(y_img.width, 6);
    assert_eq!(y_img.height, 4);

    // Verify Dir 1 YCbCr single-dir file matches libtiff.so.6 too (Open TIFFSetDirectory on mem oracle).
    let (tif, _m) = sys.open_mem("r", raw_bytes.clone());
    // SAFETY: Matches `TIFFSetDirectory` and `TIFFReadRGBAImageOriented` in `tiffio.h`.
    let set_dir: unsafe extern "C" fn(*mut c_void, u16) -> c_int =
        // SAFETY: Symbol resolved from system `libtiff.so.6`.
        unsafe { *sys.lib.symbol("TIFFSetDirectory").unwrap() };
    // SAFETY: Matches `TIFFReadRGBAImageOriented` in `tiffio.h`.
    let read_ori: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int, c_int) -> c_int =
        // SAFETY: Symbol resolved from system `libtiff.so.6`.
        unsafe { *sys.lib.symbol("TIFFReadRGBAImageOriented").unwrap() };
    // SAFETY: Valid `tif` handle switching to directory 1.
    assert_eq!(unsafe { set_dir(tif, 1) }, 1);
    let mut c_y_px = vec![0u32; 6 * 4];
    // SAFETY: `c_y_px` holds `6 * 4` pixels and `tif` is on dir 1.
    assert_eq!(unsafe { read_ori(tif, 6, 4, c_y_px.as_mut_ptr(), 1, 1) }, 1);
    assert_eq!(y_img.pixels, c_y_px, "YCbCr multi-tag parity");

    // Dir 2 (CIELab + WhitePoint)
    assert!(rt.read_directory().unwrap());
    let lab_img = rt
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    // SAFETY: Valid `tif` handle switching to directory 2.
    assert_eq!(unsafe { set_dir(tif, 2) }, 1);
    let mut c_lab_px = vec![0u32; 3 * 2];
    // SAFETY: `c_lab_px` holds `3 * 2` pixels and `tif` is on dir 2.
    let rc_lab = unsafe { read_ori(tif, 3, 2, c_lab_px.as_mut_ptr(), 1, 1) };
    assert_eq!(rc_lab, 1);
    assert_eq!(lab_img.pixels, c_lab_px, "CIELab WhitePoint parity");
    sys.close(tif);

    // Dir 3 (ITULab + DECODE)
    assert!(rt.read_directory().unwrap());
    assert!(rt.rgba_header().itu_decode.is_some());
    let itu_img = rt
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(itu_img.pixels.len(), 2);

    // Extra edge coverage: raw IFD with ExtraSamples as BYTE, and DECODE short vector tag ignored cleanly.
    let mut ifd_file = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    ifd_file
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![2]))
        .unwrap();
    ifd_file
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1]))
        .unwrap();
    ifd_file
        .set_tag(
            ifd_tag::BITS_PER_SAMPLE,
            IfdTagValue::Short(vec![8, 8, 8, 8]),
        )
        .unwrap();
    ifd_file
        .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![4]))
        .unwrap();
    ifd_file
        .set_tag(
            tag_ids::PHOTOMETRIC as u16,
            IfdTagValue::Short(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
    ifd_file
        .set_tag(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::NONE]),
        )
        .unwrap();
    ifd_file
        .set_tag(ifd_tag::PLANAR_CONFIG, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd_file
        .set_tag(tag_ids::EXTRASAMPLES as u16, IfdTagValue::Byte(vec![2]))
        .unwrap();
    ifd_file
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
        .unwrap();
    ifd_file
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![0]))
        .unwrap();
    let _ = ifd_file
        .write_strile_payload(0, &[100, 150, 200, 128, 255, 0, 64, 255])
        .unwrap();
    let _ = ifd_file.write_directory().unwrap();
    let mut r_raw = TiffFile::open(MemIo::read_only(ifd_file.into_io().into_vec()), "r").unwrap();
    assert_eq!(
        r_raw.rgba_header().extra_samples,
        vec![ExtraSample::UnassociatedAlpha]
    );
    assert!(r_raw.rgba_header().white_point.is_none());
    assert!(r_raw.rgba_header().itu_decode.is_none());
    let px_raw = r_raw
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(px_raw.pixels[0], pack_abgr(50, 75, 100, 128));
}

#[test]
fn tiff_file_rgba_codecs_fax_pixarlog_and_sgilog() {
    let sys = LibTiffSys::open();

    // 1. LZW / Deflate / PackBits + CCITT Fax4 Lsb2Msb parity vs libtiff.so.6
    for &(comp, bps, spp, photo, fo, ref pixels) in &[
        (
            compression::LZW,
            8u16,
            3u16,
            Photometric::Rgb,
            FillOrder::Msb2Lsb,
            vec![
                10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 11, 21, 31, 41, 51, 61, 71,
                81, 91, 101, 111, 121,
            ],
        ),
        (
            compression::PACKBITS,
            8,
            3,
            Photometric::Rgb,
            FillOrder::Msb2Lsb,
            vec![
                200, 100, 50, 200, 100, 50, 10, 20, 30, 40, 50, 60, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                11, 12,
            ],
        ),
        (
            compression::CCITT_FAX4,
            1,
            1,
            Photometric::MinIsWhite,
            FillOrder::Lsb2Msb,
            vec![0b1100_1010, 0b0101_0011],
        ),
    ] {
        let w = if bps == 1 { 8 } else { 4 };
        let h = 2;
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(&mut tf, w, h, bps, spp, photo, comp);
        tf.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![fo as u16]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
            .unwrap();
        tf.write_encoded_strip(0, pixels).unwrap();
        let _ = tf.write_directory().unwrap();
        let bytes = tf.into_io().into_vec();

        let mut rt = TiffFile::open(MemIo::read_only(bytes.clone()), "r").unwrap();
        let mut sink = SinkCounter(0);
        let (_, errs) = read_rgba_image_with_sink(&mut rt, &mut sink, true).unwrap();
        assert!(errs.is_empty());
        assert_eq!(sink.0, (w * h) as usize);
        let r_img = rt
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        let (c_ok, c_px) = sys.read_rgba_oriented(bytes, w, h, 1);
        assert_eq!(c_ok, 1);
        assert_eq!(r_img.pixels, c_px, "codec {comp} parity");
    }

    // 2. PixarLog (8, 16, 32) + PIXARLOGDATAFMT option syncing
    for &(bps, opt_fmt) in &[
        (8u16, None),
        (16u16, None),
        (32u16, None),
        (12u16, Some(PixarLogDataFmt::SixteenBit)),
        (32u16, Some(PixarLogDataFmt::Float)),
        (16u16, Some(PixarLogDataFmt::EightBit)),
    ] {
        let w = 4u32;
        let h = 2u32;
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(
            &mut tf,
            w,
            h,
            bps,
            3,
            Photometric::Rgb,
            compression::PIXARLOG,
        );
        if bps == 32 {
            tf.set_field(
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
            )
            .unwrap();
        }
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
            .unwrap();
        if let Some(fmt) = opt_fmt {
            tf.set_codec_option(
                tag_ids::PIXARLOGDATAFMT,
                CodecOptionValue::I32(fmt.as_i32()),
            )
            .unwrap();
        }
        let px_bytes: Vec<u8> = match tf.rgba_header().bits_per_sample {
            8 => vec![120u8; (w * h * 3) as usize],
            16 => {
                let mut v = Vec::new();
                for _ in 0..(w * h * 3) {
                    v.extend_from_slice(&32768u16.to_ne_bytes());
                }
                v
            }
            32 => {
                let mut v = Vec::new();
                for _ in 0..(w * h * 3) {
                    v.extend_from_slice(&0.5f32.to_ne_bytes());
                }
                v
            }
            _ => unreachable!(),
        };
        if let Some(fmt) = opt_fmt {
            match fmt {
                PixarLogDataFmt::EightBit | PixarLogDataFmt::EightBitAbgr => {
                    assert_eq!(tf.rgba_header().bits_per_sample, 8);
                }
                PixarLogDataFmt::SixteenBit
                | PixarLogDataFmt::ElevenBitLog
                | PixarLogDataFmt::TwelveBitPicio => {
                    assert_eq!(tf.rgba_header().bits_per_sample, 16);
                }
                PixarLogDataFmt::Float => {
                    assert_eq!(tf.rgba_header().bits_per_sample, 32);
                }
            }
        }
        tf.write_encoded_strip(0, &px_bytes).unwrap();
        let _ = tf.write_directory().unwrap();
        let raw = tf.into_io().into_vec();
        let mut rt = TiffFile::open(MemIo::from_vec(raw), "r+").unwrap();
        if let Some(fmt) = opt_fmt {
            rt.set_codec_option(
                tag_ids::PIXARLOGDATAFMT,
                CodecOptionValue::I32(fmt.as_i32()),
            )
            .unwrap();
        }
        let img = rt
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        assert_eq!(img.pixels.len(), (w * h) as usize);
    }

    // 3. SGILog (LogL & LogLuv) & SGILog24 + SGILOGDATAFMT pseudo-tag branches
    let mut tf_sgi = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(
        &mut tf_sgi,
        4,
        2,
        32,
        3,
        Photometric::LogLuv,
        compression::SGILOG,
    );
    tf_sgi
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    assert_eq!(tf_sgi.rgba_header().bits_per_sample, 32);
    assert_eq!(tf_sgi.rgba_header().sample_format, SampleFormat::Uint);

    // Exercise SGILOGDATAFMT header resolution branches
    tf_sgi
        .set_codec_option(
            tag_ids::SGILOGDATAFMT,
            CodecOptionValue::I32(SgiLogDataFmt::SixteenBit.as_i32()),
        )
        .unwrap();
    assert_eq!(tf_sgi.rgba_header().bits_per_sample, 16);
    tf_sgi
        .set_codec_option(
            tag_ids::SGILOGDATAFMT,
            CodecOptionValue::I32(SgiLogDataFmt::Raw.as_i32()),
        )
        .unwrap();
    assert_eq!(tf_sgi.rgba_header().bits_per_sample, 32);
    assert_eq!(tf_sgi.rgba_header().sample_format, SampleFormat::Uint);
    tf_sgi
        .set_codec_option(
            tag_ids::SGILOGDATAFMT,
            CodecOptionValue::I32(SgiLogDataFmt::EightBit.as_i32()),
        )
        .unwrap();
    assert_eq!(tf_sgi.rgba_header().bits_per_sample, 8);
    tf_sgi
        .set_codec_option(
            tag_ids::SGILOGDATAFMT,
            CodecOptionValue::I32(SgiLogDataFmt::Float.as_i32()),
        )
        .unwrap();
    assert_eq!(tf_sgi.rgba_header().sample_format, SampleFormat::IeeeFp);

    let mut xyz = Vec::new();
    for _ in 0..8 {
        xyz.extend_from_slice(&0.30f32.to_ne_bytes());
        xyz.extend_from_slice(&0.32f32.to_ne_bytes());
        xyz.extend_from_slice(&0.28f32.to_ne_bytes());
    }
    tf_sgi.write_encoded_strip(0, &xyz).unwrap();
    let _ = tf_sgi.write_directory().unwrap();
    let sgi_bytes = tf_sgi.into_io().into_vec();
    let mut rt_sgi = TiffFile::open(MemIo::read_only(sgi_bytes), "r").unwrap();
    let img_sgi = rt_sgi
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(img_sgi.pixels.len(), 8);
}

#[test]
fn diff_bug_libtiff_012_ycbcr44_edge_and_separate_miniswhite() {
    use libtiff_core::color::ycbcr::{YCbCrSubsampling, YCbCrToRgb};
    let sys = LibTiffSys::open();

    // Part 1: YCbCr 4x4 on 17x9 (width % 4 != 0, RowsPerStrip = 8 -> 2 MCU rows in strip 0)
    let w = 17u32;
    let h = 9u32;
    let rps = 8u32;
    let mb_cols = (w as usize).div_ceil(4); // 5
    let mut strip0 = Vec::new();
    let mut strip1 = Vec::new();
    let mb_chroma = |mr: usize, mc: usize| -> (u8, u8) {
        let cb = (64 + mr * 40 + mc * 25) as u8;
        let cr = (200 - mr * 35 - mc * 20) as u8;
        (cb, cr)
    };
    let push_mb = |dst: &mut Vec<u8>, mr: usize, mc: usize| {
        for k in 0..16usize {
            dst.push(((80 + mr * 17 + mc * 13 + k * 5) & 0xFF) as u8);
        }
        let (cb, cr) = mb_chroma(mr, mc);
        dst.push(cb);
        dst.push(cr);
    };
    for mr in 0..2usize {
        for mc in 0..mb_cols {
            push_mb(&mut strip0, mr, mc);
        }
    }
    for mc in 0..mb_cols {
        push_mb(&mut strip1, 2, mc);
    }

    let mut tf_yc = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(
        &mut tf_yc,
        w,
        h,
        8,
        3,
        Photometric::YCbCr,
        compression::NONE,
    );
    tf_yc
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
        .unwrap();
    tf_yc
        .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![4, 4]))
        .unwrap();
    tf_yc.write_encoded_strip(0, &strip0).unwrap();
    tf_yc.write_encoded_strip(1, &strip1).unwrap();
    tf_yc.write_directory().unwrap();
    let yc_bytes = tf_yc.into_io().into_vec();

    let mut rt_yc = TiffFile::open(MemIo::read_only(yc_bytes.clone()), "r").unwrap();
    let r_yc = rt_yc
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    let (c_yc_ok, c_yc_px) = sys.read_rgba_oriented(yc_bytes, w, h, 1);
    assert_eq!(c_yc_ok, 1);

    // Verify Rust decodes all 17x9 pixels matching exact YCbCrToRgb (including edge column x = 16).
    let conv = YCbCrToRgb::bt601_default();
    let mut r_edge_mismatch_in_c = false;
    for y in 0..h as usize {
        let mr = y / 4;
        let ly = y % 4;
        let strip = if mr < 2 { &strip0 } else { &strip1 };
        let local_mr = if mr < 2 { mr } else { 0 };
        for x in 0..w as usize {
            let mc = x / 4;
            let lx = x % 4;
            let mb_off = (local_mr * mb_cols + mc) * 18;
            let luma = strip[mb_off + ly * 4 + lx];
            let (cb, cr) = mb_chroma(mr, mc);
            let expected = conv.pixel_to_abgr(luma, cb, cr);
            let got = r_yc.pixels[y * (w as usize) + x];
            assert_eq!(got, expected, "Rust YCbCr 4x4 mismatch at ({x}, {y})");
            if x == 16 && c_yc_px[y * (w as usize) + x] != expected {
                r_edge_mismatch_in_c = true;
            }
        }
    }
    assert!(
        r_edge_mismatch_in_c,
        "expected BUG-LIBTIFF-012 C putcontig8bitYCbCr44tile chroma corruption at x=16"
    );
    let _ = YCbCrSubsampling::H4V4;

    // Part 2: PlanarConfig::Separate + Photometric::MinIsWhite:
    // spp == 1 is inverted by both C and Rust; spp == 2 (+ alpha) is inverted by Rust but NOT C.
    for spp in [1u16, 2u16] {
        let mut tf_mw = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(
            &mut tf_mw,
            2,
            1,
            8,
            spp,
            Photometric::MinIsWhite,
            compression::NONE,
        );
        tf_mw
            .set_field(
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
            )
            .unwrap();
        tf_mw
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        if spp == 2 {
            tf_mw
                .set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1]))
                .unwrap();
        }
        tf_mw.write_encoded_strip(0, &[200, 50]).unwrap();
        if spp == 2 {
            tf_mw.write_encoded_strip(1, &[255, 128]).unwrap();
        }
        tf_mw.write_directory().unwrap();
        let mw_bytes = tf_mw.into_io().into_vec();

        let mut rt_mw = TiffFile::open(MemIo::read_only(mw_bytes.clone()), "r").unwrap();
        let r_mw = rt_mw
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        let (c_mw_ok, c_mw_px) = sys.read_rgba_oriented(mw_bytes, 2, 1, 1);
        assert_eq!(c_mw_ok, 1);

        // Pixel 0: MinIsWhite(200) -> 55 with alpha=255
        assert_eq!(r_mw.pixels[0], pack_abgr(55, 55, 55, 255));
        if spp == 1 {
            assert_eq!(c_mw_px, r_mw.pixels, "Separate MinIsWhite spp=1 C parity");
        } else {
            // Pixel 1: MinIsWhite(50) -> 205, associated alpha=128
            assert_eq!(r_mw.pixels[1], pack_abgr(205, 205, 205, 128));
            // Reproduce BUG-LIBTIFF-012: C leaves MinIsWhite sample uninverted (200, 50) when spp >= 2
            assert_eq!(c_mw_px[0], pack_abgr(200, 200, 200, 255));
            assert_eq!(c_mw_px[1], pack_abgr(50, 50, 50, 128));
        }
    }
}
