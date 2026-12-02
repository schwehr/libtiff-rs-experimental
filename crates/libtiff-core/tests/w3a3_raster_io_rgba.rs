// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression, safety, conformance, and `--release` micro-benchmark tests for
//! Wave 3A Re-Review #2 across `S1-T08`, `S1-T09`, `S1-T10`, `S1-T14`, `S1-T19`, and `S1-T20`.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs::{File, OpenOptions as FsOpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use jpeg_rs::{
    ColorSpace, EncodeConfig, Subsampling, TablesMode, encode_u8, encode_with_tables_u8,
    parse_tables_stream,
};
use libtiff_core::{
    CodecOptionValue, ContainerFormat, FaultTrigger, FaultyIo, FieldCount, FieldInfo, FileIo,
    IfdReadOptions, MemIo, OpenOptions, Orientation, Photometric, PlanarConfig, ROWSPERSTRIP_UNSET,
    Rational, SetGetType, TagValue, TiffDataType, TiffError, TiffFile, TiffIo, compression,
    read_rgba_image_oriented_into, tag_ids,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_LIVE: Cell<usize> = const { Cell::new(0) };
    static THREAD_PEAK: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn is_tracking() -> bool {
    TRACK_ACTIVE.try_with(Cell::get).unwrap_or(false)
}

#[inline]
fn record_alloc(size: usize, count_call: bool) {
    if let Ok(live) = THREAD_LIVE.try_with(|live_cell| {
        let live = live_cell.get().saturating_add(size);
        live_cell.set(live);
        live
    }) && THREAD_PEAK
        .try_with(|peak_cell| {
            if live > peak_cell.get() {
                peak_cell.set(live);
            }
        })
        .is_ok()
    {}
    if count_call
        && THREAD_ALLOC_CALLS
            .try_with(|c| c.set(c.get().saturating_add(1)))
            .is_ok()
    {}
}

#[inline]
fn record_dealloc(size: usize) {
    if THREAD_LIVE
        .try_with(|live_cell| {
            live_cell.set(live_cell.get().saturating_sub(size));
        })
        .is_ok()
    {}
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Delegates directly to `System` allocator with identical `layout`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && is_tracking() {
            record_alloc(layout.size(), true);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by `System` with `layout`.
        unsafe { System.dealloc(ptr, layout) };
        if is_tracking() {
            record_dealloc(layout.size());
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Delegates directly to `System` allocator with identical `layout`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() && is_tracking() {
            record_alloc(layout.size(), true);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr` was allocated by `System` with `layout`; delegates directly.
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() && is_tracking() {
            if new_size >= layout.size() {
                record_alloc(new_size - layout.size(), true);
            } else {
                record_dealloc(layout.size() - new_size);
            }
        }
        out
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            TRACK_ACTIVE.with(|a| a.set(false));
        }
    }
    THREAD_LIVE.with(|l| l.set(0));
    THREAD_PEAK.with(|p| p.set(0));
    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let _reset = ResetGuard;
    let res = f();
    let peak = THREAD_PEAK.with(Cell::get);
    let calls = THREAD_ALLOC_CALLS.with(Cell::get);
    let live = THREAD_LIVE.with(Cell::get);
    (res, calls, peak, live)
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn create(prefix: &str, bytes: &[u8]) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("w3a3_raster_io_rgba_{prefix}_{pid}_{seq}.tif"));
        let mut f = File::create(&path).expect("create temp test file");
        f.write_all(bytes).expect("write temp test file");
        f.flush().expect("flush temp test file");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let remove_res = std::fs::remove_file(&self.0);
            assert!(
                remove_res.is_ok(),
                "remove temp file failed: {}",
                self.0.display()
            );
        }
    }
}

fn write_classic_le_gray_tiff(width: u32, length: u32, rps: u32, seed_base: u8) -> Vec<u8> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create classic gray tiff");
    tf.set_field(tag_ids::IMAGEWIDTH, width).expect("width");
    tf.set_field(tag_ids::IMAGELENGTH, length).expect("length");
    tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
    tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).expect("spp");
    tf.set_field(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .expect("photo");
    tf.set_field(tag_ids::COMPRESSION, compression::NONE)
        .expect("comp");
    tf.set_field(tag_ids::ROWSPERSTRIP, rps).expect("rps");
    for row in 0..length {
        let mut line = Vec::with_capacity(width as usize);
        for col in 0..width {
            let val = seed_base.wrapping_add(u8::try_from((row * 7 + col * 13) & 0xFF).unwrap());
            line.push(val);
        }
        tf.write_scanline(&line, row, 0).expect("write scanline");
    }
    tf.write_directory().expect("write directory");
    tf.close().expect("close").into_vec()
}

fn write_unstripped_rgb_tiff(width: u32, length: u32, rps: u32) -> Vec<u8> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create rgb tiff");
    tf.set_field(tag_ids::IMAGEWIDTH, width).expect("width");
    tf.set_field(tag_ids::IMAGELENGTH, length).expect("length");
    tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
    tf.set_field(tag_ids::SAMPLESPERPIXEL, 3u16).expect("spp");
    tf.set_field(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
        .expect("photo");
    tf.set_field(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .expect("planar");
    tf.set_field(tag_ids::COMPRESSION, compression::NONE)
        .expect("comp");
    tf.set_field(tag_ids::ROWSPERSTRIP, rps).expect("rps");
    let row_bytes = (width as usize) * 3;
    let mut line = vec![0u8; row_bytes];
    for row in 0..length {
        for x in 0..(width as usize) {
            let xu = u32::try_from(x).unwrap();
            line[x * 3] = u8::try_from((row + xu) & 0xFF).unwrap();
            line[x * 3 + 1] = u8::try_from((row * 3 + xu * 5) & 0xFF).unwrap();
            line[x * 3 + 2] = u8::try_from((xu * 11) & 0xFF).unwrap();
        }
        tf.write_scanline(&line, row, 0).expect("write rgb row");
    }
    tf.write_directory().expect("write rgb dir");
    tf.close().expect("close rgb").into_vec()
}

fn write_gray1_strip_tiff(width: u32, length: u32, rps: u32) -> Vec<u8> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create gray1 tiff");
    tf.set_field(tag_ids::IMAGEWIDTH, width).expect("width");
    tf.set_field(tag_ids::IMAGELENGTH, length).expect("length");
    tf.set_field(tag_ids::BITSPERSAMPLE, 1u16).expect("bps");
    tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).expect("spp");
    tf.set_field(tag_ids::PHOTOMETRIC, Photometric::MinIsWhite as u16)
        .expect("photo");
    tf.set_field(tag_ids::COMPRESSION, compression::NONE)
        .expect("comp");
    tf.set_field(tag_ids::ROWSPERSTRIP, rps).expect("rps");
    let rb = (width as usize).div_ceil(8);
    let mut line = vec![0u8; rb];
    for row in 0..length {
        for (i, b) in line.iter_mut().enumerate() {
            let iu = u32::try_from(i).unwrap();
            *b = u8::try_from((row * 17 + iu * 31) & 0xFF).unwrap();
        }
        tf.write_scanline(&line, row, 0).expect("write gray1 row");
    }
    tf.write_directory().expect("write gray1 dir");
    tf.close().expect("close gray1").into_vec()
}

fn build_jif_only_ojpeg_tiff(
    w: u32,
    h: u32,
    spp: u16,
    photo: Photometric,
    ycbcr_subsampling: Option<[u16; 2]>,
    jif: &[u8],
    include_bytecount_tag: bool,
) -> Vec<u8> {
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II*\0");
    tiff.extend_from_slice(&8u32.to_le_bytes());

    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 8),
        (259, 3, 1, u32::from(compression::OJPEG)),
        (262, 3, 1, u32::from(photo as u16)),
        (277, 3, 1, u32::from(spp)),
        (278, 4, 1, h),
        (512, 3, 1, 1), // JPEGPROC = Baseline
        (513, 4, 1, 0), // JPEGIFOFFSET (patched below)
    ];
    if include_bytecount_tag {
        entries.push((514, 4, 1, u32::try_from(jif.len()).unwrap()));
    }
    if spp == 3 {
        entries.push((284, 3, 1, u32::from(PlanarConfig::Contig as u16)));
    }
    if let Some([hx, vx]) = ycbcr_subsampling {
        let packed = u32::from(hx) | (u32::from(vx) << 16);
        entries.push((530, 3, 2, packed));
    }

    entries.sort_by_key(|e| e.0);
    let ifd_len = 2 + entries.len() * 12 + 4;
    let bps_offset = if spp == 3 {
        let off = 8 + ifd_len;
        entries.iter_mut().find(|e| e.0 == 258).unwrap().2 = 3;
        entries.iter_mut().find(|e| e.0 == 258).unwrap().3 = u32::try_from(off).unwrap();
        Some(off)
    } else {
        None
    };
    let jif_offset = u32::try_from(8 + ifd_len + if spp == 3 { 6 } else { 0 }).unwrap();
    tiff.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for (tag, typ, count, val) in entries {
        let patched = if tag == 513 { jif_offset } else { val };
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&typ.to_le_bytes());
        tiff.extend_from_slice(&count.to_le_bytes());
        tiff.extend_from_slice(&patched.to_le_bytes());
    }
    tiff.extend_from_slice(&0u32.to_le_bytes());
    if bps_offset.is_some() {
        for _ in 0..3 {
            tiff.extend_from_slice(&8u16.to_le_bytes());
        }
    }
    tiff.extend_from_slice(jif);
    tiff
}

fn build_padded_jpegtables(pad_len: usize, color_space: ColorSpace) -> (Vec<u8>, Vec<u8>) {
    let raw_rgb = [100u8, 150, 200].repeat(8 * 8);
    let raw_gray = [128u8; 64];
    let px = match color_space {
        ColorSpace::Rgb => raw_rgb.as_slice(),
        _ => raw_gray.as_slice(),
    };
    let cfg = EncodeConfig::new(8, 8, color_space).with_quality(80);
    let full = encode_u8(px, &cfg).expect("encode jpeg reference");
    let sof_pos = full
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("SOF0 present");
    let mut padded_tables = Vec::with_capacity(sof_pos + pad_len + 128);
    padded_tables.extend_from_slice(&full[..sof_pos]);
    let mut remaining = pad_len;
    while remaining > 0 {
        let chunk = remaining.min(60_000);
        let seg_len = u16::try_from(chunk + 2).unwrap();
        padded_tables.extend_from_slice(&[0xFF, 0xFE]);
        padded_tables.extend_from_slice(&seg_len.to_be_bytes());
        padded_tables.resize(padded_tables.len() + chunk, 0x5A);
        remaining -= chunk;
    }
    padded_tables.extend_from_slice(&[0xFF, 0xD9]);
    let tables = parse_tables_stream(&padded_tables).expect("parse padded tables");
    let scan_strip = encode_with_tables_u8(px, &cfg, Some(&tables), TablesMode::NONE)
        .expect("encode abbreviated scan");
    (padded_tables, scan_strip)
}

#[test]
fn t08_file_io_mmap_disable_resets_cached_len_and_mapped_slice() {
    let initial = vec![0xABu8; 64];
    let guard = TempFileGuard::create("t08_mmap", &initial);
    let mut fio = FileIo::open(guard.path()).expect("open FileIo read-only");
    assert_eq!(fio.len().expect("initial FileIo::len"), 64);
    assert!(fio.mapped_slice(4, 8).is_none());

    let mem = MemIo::read_only(initial);
    assert_eq!(mem.mapped_slice(0, 4).expect("MemIo slice"), &[0xABu8; 4]);
    assert!(mem.mapped_slice(64, 1).is_none());

    fio.set_mmap_enabled(false);
    assert!(fio.mapped_slice(0, 4).is_none());

    let mut ext = FsOpenOptions::new()
        .append(true)
        .open(guard.path())
        .expect("reopen temp file for append");
    ext.write_all(&[0xCDu8; 32]).expect("append 32 bytes");
    ext.flush().expect("flush appended bytes");
    drop(ext);

    assert_eq!(
        fio.len()
            .expect("FileIo::len after set_mmap_enabled(false)"),
        96
    );

    fio.set_mmap_enabled(true);
    assert_eq!(fio.len().expect("len still 96"), 96);
}

#[test]
fn t09_unlink_dir0_before_bad_dir1_read_directory_and_restore_fail_rollback() {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create 3-dir tiff");
    for &(w, h, fill) in &[
        (4u32, 2u32, 0x11u8),
        (4u32, 2u32, 0x22u8),
        (8u32, 2u32, 0x33u8),
    ] {
        tf.set_field(tag_ids::IMAGEWIDTH, w).expect("width");
        tf.set_field(tag_ids::IMAGELENGTH, h).expect("length");
        tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
        tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).expect("spp");
        tf.set_field(tag_ids::COMPRESSION, compression::NONE)
            .expect("comp");
        tf.set_field(tag_ids::ROWSPERSTRIP, h).expect("rps");
        tf.write_encoded_strip(0, &vec![fill; (w * h) as usize])
            .expect("write strip");
        tf.write_directory().expect("write dir");
    }
    let mut raw = tf.close().expect("close").into_vec();

    let ifd0_off = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let ifd0_cnt = u16::from_le_bytes(raw[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
    let ifd1_ptr_off = ifd0_off + 2 + ifd0_cnt * 12;
    let ifd1_off =
        u32::from_le_bytes(raw[ifd1_ptr_off..ifd1_ptr_off + 4].try_into().unwrap()) as usize;
    let ifd1_cnt = u16::from_le_bytes(raw[ifd1_off..ifd1_off + 2].try_into().unwrap()) as usize;
    let mut patched_bad1 = false;
    for i in 0..ifd1_cnt {
        let ent = ifd1_off + 2 + i * 12;
        let tag = u16::from_le_bytes(raw[ent..ent + 2].try_into().unwrap());
        if u32::from(tag) == tag_ids::IMAGEWIDTH {
            raw[ent + 8..ent + 12].copy_from_slice(&0u32.to_le_bytes());
            patched_bad1 = true;
            break;
        }
    }
    assert!(patched_bad1, "must find IMAGEWIDTH entry in IFD1");

    let mut rplus = TiffFile::open(MemIo::from_vec(raw), "r+").expect("open [good0, bad1, good2]");
    assert_eq!(rplus.current_directory(), Some(0));
    rplus.unlink_directory(0).expect("unlink dir 0");
    assert_eq!(rplus.current_directory(), None);
    assert!(
        !rplus
            .read_directory()
            .expect("1st read_directory returns Ok(false)")
    );
    assert_eq!(rplus.current_directory(), None);
    assert!(
        !rplus
            .read_directory()
            .expect("2nd read_directory returns Ok(false)")
    );
    assert_eq!(rplus.current_directory(), None);

    assert!(rplus.set_directory(1).expect("set_directory(1) succeeds"));
    assert_eq!(
        rplus.get_field(tag_ids::IMAGEWIDTH).as_deref(),
        Some(&TagValue::Longs(vec![8]))
    );
}

#[test]
fn t09_rollback_failed_navigation_restore_failure_clears_ifd_current() {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create 2-dir tiff");
    for &w in &[4u32, 8u32] {
        tf.set_field(tag_ids::IMAGEWIDTH, w).expect("width");
        tf.set_field(tag_ids::IMAGELENGTH, 2u32).expect("length");
        tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
        tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).expect("spp");
        tf.set_field(tag_ids::COMPRESSION, compression::NONE)
            .expect("comp");
        tf.set_field(tag_ids::ROWSPERSTRIP, 2u32).expect("rps");
        tf.write_encoded_strip(0, &vec![0x55u8; (w * 2) as usize])
            .expect("write");
        tf.write_directory().expect("write dir");
    }
    let mut bytes = tf.close().expect("close").into_vec();
    let ifd0_off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let ifd0_cnt = u16::from_le_bytes(bytes[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
    let ifd1_ptr_off = ifd0_off + 2 + ifd0_cnt * 12;
    let ifd1_off =
        u32::from_le_bytes(bytes[ifd1_ptr_off..ifd1_ptr_off + 4].try_into().unwrap()) as usize;
    let ifd1_cnt = u16::from_le_bytes(bytes[ifd1_off..ifd1_off + 2].try_into().unwrap()) as usize;
    for i in 0..ifd1_cnt {
        let ent = ifd1_off + 2 + i * 12;
        let tag = u16::from_le_bytes(bytes[ent..ent + 2].try_into().unwrap());
        if u32::from(tag) == tag_ids::IMAGEWIDTH {
            bytes[ent + 8..ent + 12].copy_from_slice(&0u32.to_le_bytes());
        }
    }

    let mut probe =
        TiffFile::open(FaultyIo::new(MemIo::read_only(bytes.clone())), "r").expect("probe");
    assert!(matches!(
        probe.set_directory(1),
        Err(TiffError::InvalidDimensions(_))
    ));
    let reads_before_restore = probe.io().stats().read_calls - 1;

    let faulty = FaultyIo::new(MemIo::read_only(bytes))
        .with_read_op_fault(FaultTrigger::FromOp(reads_before_restore));
    let mut tf2 = TiffFile::open(faulty, "r").expect("open dir0 cleanly");
    assert_eq!(tf2.current_directory(), Some(0));
    let err = tf2
        .set_directory(1)
        .expect_err("dir1 has w=0 and rollback restore fails I/O");
    assert!(matches!(err, TiffError::InvalidDimensions(_)));
    assert_eq!(tf2.current_directory(), None);
}

#[test]
fn t10_ojpeg_jif_only_gray_and_ycbcr_all_decode_paths() {
    let gray_px: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(4)).collect();
    let jif_gray = encode_u8(
        &gray_px,
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_quality(95),
    )
    .expect("encode gray jif");
    let ref_gray_img = jpeg_rs::decode(&jif_gray).expect("decode ref gray");
    let ref_gray = ref_gray_img.samples.as_u8().expect("8-bit gray samples");

    for (has_bc, label) in [(true, "with_514"), (false, "fallback_eof_514")] {
        let tiff =
            build_jif_only_ojpeg_tiff(8, 8, 1, Photometric::MinIsBlack, None, &jif_gray, has_bc);
        for mode in ["r", "rD"] {
            let mut tf_strip =
                TiffFile::open(MemIo::read_only(tiff.clone()), mode).expect("open gray jif");
            assert!(!tf_strip.has_field(tag_ids::STRIPOFFSETS), "{label} {mode}");
            assert!(
                !tf_strip.has_field(tag_ids::STRIPBYTECOUNTS),
                "{label} {mode}"
            );
            assert!(tf_strip.get_field(tag_ids::STRIPOFFSETS).is_none());
            assert!(tf_strip.get_field(tag_ids::STRIPBYTECOUNTS).is_none());
            let mut raw = [0u8; 16];
            assert!(
                matches!(
                    tf_strip.read_raw_strip(0, &mut raw),
                    Err(TiffError::OutOfBounds(_))
                ),
                "read_raw_strip must fail cleanly matching C when 273/279 absent"
            );
            let mut out_strip = vec![0u8; 64];
            let n_strip = tf_strip
                .read_encoded_strip(0, &mut out_strip)
                .expect("read_encoded_strip(0) gray jif");
            assert_eq!(n_strip, 64);
            assert_eq!(out_strip.as_slice(), ref_gray);

            let mut tf_scan = TiffFile::open(MemIo::read_only(tiff.clone()), mode)
                .expect("open gray jif scanline");
            let mut decoded_rows = Vec::with_capacity(64);
            let mut row_buf = [0u8; 8];
            for row in 0..8 {
                assert_eq!(
                    tf_scan
                        .read_scanline(&mut row_buf, row, 0)
                        .expect("read_scanline"),
                    8
                );
                decoded_rows.extend_from_slice(&row_buf);
            }
            assert_eq!(decoded_rows.as_slice(), ref_gray);

            let mut tf_rgba =
                TiffFile::open(MemIo::read_only(tiff.clone()), mode).expect("open gray jif rgba");
            let img = tf_rgba
                .read_rgba_image(true)
                .expect("read_rgba_image gray jif");
            assert_eq!(img.width, 8);
            assert_eq!(img.height, 8);
            for y in 0..8u32 {
                for x in 0..8u32 {
                    let g = ref_gray[(y * 8 + x) as usize];
                    let expected_abgr =
                        0xFF00_0000 | (u32::from(g) << 16) | (u32::from(g) << 8) | u32::from(g);
                    assert_eq!(img.pixels[((7 - y) * 8 + x) as usize], expected_abgr);
                }
            }
        }
    }

    let mut bad_jif_tiff =
        build_jif_only_ojpeg_tiff(8, 8, 1, Photometric::MinIsBlack, None, &jif_gray, false);
    let cnt = u16::from_le_bytes(bad_jif_tiff[8..10].try_into().unwrap()) as usize;
    for i in 0..cnt {
        let off = 10 + i * 12;
        let tag = u16::from_le_bytes(bad_jif_tiff[off..off + 2].try_into().unwrap());
        if u32::from(tag) == tag_ids::JPEGIFOFFSET {
            bad_jif_tiff[off + 8..off + 12].copy_from_slice(&0u32.to_le_bytes());
        }
    }
    let mut tf_bad =
        TiffFile::open(MemIo::read_only(bad_jif_tiff), "r").expect("open no-513 ojpeg");
    let mut tmp = [0u8; 64];
    assert!(matches!(
        tf_bad.read_encoded_strip(0, &mut tmp),
        Err(TiffError::OutOfBounds(_))
    ));

    let mut ycbcr_rgb = vec![0u8; 16 * 16 * 3];
    for y in 0..16u32 {
        for x in 0..16u32 {
            let idx = ((y * 16 + x) * 3) as usize;
            ycbcr_rgb[idx] = u8::try_from((x * 15 + 16) & 0xFF).unwrap();
            ycbcr_rgb[idx + 1] = u8::try_from((y * 15 + 16) & 0xFF).unwrap();
            ycbcr_rgb[idx + 2] = u8::try_from(((x + y) * 7 + 32) & 0xFF).unwrap();
        }
    }
    let jif_ycbcr = encode_u8(
        &ycbcr_rgb,
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_quality(92),
    )
    .expect("encode 16x16 ycbcr jif");
    let ref_ycbcr_img = jpeg_rs::decode(&jif_ycbcr).expect("decode ycbcr jif ref");
    let ref_ycbcr_rgb = ref_ycbcr_img.samples.as_u8().expect("8-bit ycbcr rgb");

    let tiff_ycbcr = build_jif_only_ojpeg_tiff(
        16,
        16,
        3,
        Photometric::YCbCr,
        Some([2, 2]),
        &jif_ycbcr,
        true,
    );

    for mode in ["r", "rD"] {
        let mut tf_strip =
            TiffFile::open(MemIo::read_only(tiff_ycbcr.clone()), mode).expect("open ycbcr jif");
        assert!(!tf_strip.has_field(tag_ids::STRIPOFFSETS));
        assert!(!tf_strip.has_field(tag_ids::STRIPBYTECOUNTS));
        assert!(tf_strip.get_field(tag_ids::STRIPOFFSETS).is_none());
        let strip_sz = tf_strip.strip_size().expect("strip_size");
        let mut strip_out = vec![0u8; strip_sz];
        assert!(
            tf_strip
                .read_encoded_strip(0, &mut strip_out)
                .expect("encoded strip")
                > 0
        );

        let mut tf_scan =
            TiffFile::open(MemIo::read_only(tiff_ycbcr.clone()), mode).expect("open ycbcr scan");
        tf_scan
            .set_field(
                tag_ids::JPEGCOLORMODE,
                u32::try_from(libtiff_core::jpeg::JPEGCOLORMODE_RGB).unwrap(),
            )
            .expect("set JPEGCOLORMODE_RGB");
        let rb = tf_scan.scanline_size().expect("scanline_size RGB");
        assert_eq!(rb, 16 * 3);
        let mut scan_row0 = vec![0u8; rb];
        assert_eq!(
            tf_scan
                .read_scanline(&mut scan_row0, 0, 0)
                .expect("read_scanline ycbcr"),
            rb
        );
        for (a, b) in scan_row0.iter().zip(&ref_ycbcr_rgb[..rb]) {
            assert!(
                a.abs_diff(*b) <= 4,
                "scanline YCbCr RGB row0 diff too large: {a} vs {b}"
            );
        }

        let mut tf_rgba =
            TiffFile::open(MemIo::read_only(tiff_ycbcr.clone()), mode).expect("open ycbcr rgba");
        let img = tf_rgba
            .read_rgba_image(true)
            .expect("read_rgba_image ycbcr jif");
        assert_eq!(img.width, 16);
        assert_eq!(img.height, 16);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let p = img.pixels[((15 - y) * 16 + x) as usize];
                let src_idx = ((y * 16 + x) * 3) as usize;
                let r = u8::try_from(p & 0xFF).unwrap();
                let g = u8::try_from((p >> 8) & 0xFF).unwrap();
                let b = u8::try_from((p >> 16) & 0xFF).unwrap();
                assert!(r.abs_diff(ref_ycbcr_rgb[src_idx]) <= 4);
                assert!(g.abs_diff(ref_ycbcr_rgb[src_idx + 1]) <= 4);
                assert!(b.abs_diff(ref_ycbcr_rgb[src_idx + 2]) <= 4);
            }
        }
    }
}

#[test]
fn t10_ccitt_fax3_yres_and_resolutionunit_scalar_setters_match_tag_value() {
    let mut pattern = vec![0u8; 4 * 16];
    for (r, chunk) in pattern.chunks_exact_mut(4).enumerate() {
        let v = u8::try_from((r * 29 + 7) & 0xFF).unwrap();
        chunk.copy_from_slice(&[v, v ^ 0x55, v.rotate_left(1), !v]);
    }

    let encode_fax3_with = |setup: &mut dyn FnMut(&mut TiffFile<MemIo>)| -> Vec<u8> {
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .expect("create fax3 tiff");
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
            .expect("w");
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .expect("h");
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .expect("bps");
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .expect("spp");
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
            .expect("rps");
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .expect("photo");
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX3]),
        )
        .expect("comp");
        tf.set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![1]))
            .expect("g3opts=2d");
        setup(&mut tf);
        tf.write_encoded_strip(0, &pattern).expect("encode strip");
        tf.write_directory().expect("write dir");
        tf.close().expect("close").into_vec()
    };

    let ref_bytes = encode_fax3_with(&mut |tf| {
        tf.set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(200, 1)]),
        )
        .expect("yres tv");
        tf.set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![3]))
            .expect("resunit tv");
    });

    let f64_bytes = encode_fax3_with(&mut |tf| {
        tf.set_field_f64(tag_ids::YRESOLUTION, 200.0)
            .expect("yres f64");
        tf.set_field_u16(tag_ids::RESOLUTIONUNIT, 3)
            .expect("resunit u16");
    });
    assert_eq!(f64_bytes, ref_bytes);

    let rat_bytes = encode_fax3_with(&mut |tf| {
        tf.set_field_rational(tag_ids::YRESOLUTION, Rational::new(200, 1))
            .expect("yres rational");
        tf.set_field_u16(tag_ids::RESOLUTIONUNIT, 3)
            .expect("resunit u16");
    });
    assert_eq!(rat_bytes, ref_bytes);

    let generic_rat_bytes = encode_fax3_with(&mut |tf| {
        tf.set_field(tag_ids::YRESOLUTION, Rational::new(200, 1))
            .expect("yres generic rational");
        tf.set_field(tag_ids::RESOLUTIONUNIT, 3u16)
            .expect("resunit generic u16");
    });
    assert_eq!(generic_rat_bytes, ref_bytes);

    let generic_into_bytes = encode_fax3_with(&mut |tf| {
        tf.set_field(tag_ids::YRESOLUTION, 200.0f64)
            .expect("yres generic f64");
        tf.set_field(tag_ids::RESOLUTIONUNIT, 3u16)
            .expect("resunit generic u16");
    });
    assert_eq!(generic_into_bytes, ref_bytes);

    let mut tf_res_f64 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create");
    tf_res_f64
        .set_field(tag_ids::COMPRESSION, compression::CCITT_FAX3)
        .expect("comp");
    assert!(
        tf_res_f64
            .set_field_f64(tag_ids::RESOLUTIONUNIT, 2.0)
            .is_err()
    );
    assert!(tf_res_f64.set_field_u32(tag_ids::YRESOLUTION, 200).is_err());
}

#[test]
fn t10_hot_scalar_paths_zero_alloc_and_fallback_branches() {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create");

    tf.set_field(tag_ids::IMAGEWIDTH, 32u32).expect("seed w");
    tf.set_field(tag_ids::IMAGELENGTH, 16u32).expect("seed h");
    tf.set_field(tag_ids::ROWSPERSTRIP, 8u32).expect("seed rps");
    tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
    tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).expect("spp");
    tf.set_field(tag_ids::ORIENTATION, 1u16)
        .expect("seed orient");
    tf.set_field(tag_ids::XRESOLUTION, Rational::new(72, 1))
        .expect("seed xres");
    tf.set_field(tag_ids::YRESOLUTION, 72.0f64)
        .expect("seed yres");
    tf.set_field(tag_ids::RESOLUTIONUNIT, 2u16)
        .expect("seed resunit");
    tf.set_field(tag_ids::SOFTWARE, "libtiff-rs")
        .expect("seed software &str");
    tf.set_field(65410, 99u64).expect("anonymous u64");

    let ((), alloc_calls, peak, live) = measure_allocs(|| {
        for i in 0..256u32 {
            let w = 64 + (i & 31);
            let h = 32 + (i & 15);
            tf.set_field_u32(tag_ids::IMAGEWIDTH, w).expect("hot w");
            tf.set_field_u32(tag_ids::IMAGELENGTH, h).expect("hot h");
            tf.set_field_u32(tag_ids::ROWSPERSTRIP, 16)
                .expect("hot rps");
            tf.set_field_rational(tag_ids::XRESOLUTION, Rational::new(150 + i, 1))
                .expect("hot xres rat");
            tf.set_field_rational(tag_ids::YRESOLUTION, Rational::new(150 + i, 1))
                .expect("hot yres rat");
            tf.set_field_f64(tag_ids::XRESOLUTION, 300.0)
                .expect("hot xres f64");
            tf.set_field_f64(tag_ids::YRESOLUTION, 300.0)
                .expect("hot yres f64");
            tf.set_field_u16(tag_ids::ORIENTATION, u16::try_from((i % 8) + 1).unwrap())
                .expect("hot orient");
            tf.set_field_u16(tag_ids::RESOLUTIONUNIT, u16::try_from((i % 3) + 1).unwrap())
                .expect("hot resunit");
            tf.set_field(tag_ids::IMAGEWIDTH, w).expect("generic w");
            tf.set_field(tag_ids::XRESOLUTION, Rational::new(300, 1))
                .expect("generic xres");
        }
    });
    assert_eq!(
        alloc_calls, 0,
        "hot scalar updates must do 0 heap allocs (peak={peak}, live={live})"
    );

    tf.set_field_u32(tag_ids::ROWSPERSTRIP, ROWSPERSTRIP_UNSET)
        .expect("hot rps unset");
    tf.set_field_u32(tag_ids::IMAGELENGTH, 48)
        .expect("hot length with rps unset");

    let existing = write_classic_le_gray_tiff(8, 4, 4, 1);
    let mut tf_rplus =
        TiffFile::open(MemIo::from_vec(existing), "r+").expect("open r+ before write");
    let mut row = [0u8; 8];
    assert_eq!(
        tf_rplus.read_scanline(&mut row, 0, 0).expect("read row0"),
        8
    );
    tf_rplus
        .set_field_u32(tag_ids::IMAGEWIDTH, 16)
        .expect("update width invalidates ReadStripDirect");
    assert_eq!(
        tf_rplus.get_field(tag_ids::IMAGEWIDTH).as_deref(),
        Some(&TagValue::Longs(vec![16]))
    );

    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![128]))
        .expect("owned Longs len=1 hot");
    tf.set_field(
        tag_ids::XRESOLUTION,
        TagValue::Rationals(vec![Rational::new(96, 1)]),
    )
    .expect("owned Rationals len=1 hot");
    tf.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![6]))
        .expect("owned Shorts len=1 hot");
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .expect("owned non-hot tag");
    tf.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1, 2]))
        .expect("owned multi-element Shorts");
    tf.set_field(tag_ids::COMPRESSION, compression::JPEG)
        .expect("set jpeg");
    tf.set_field(tag_ids::JPEGQUALITY, TagValue::Longs(vec![85]))
        .expect("owned runtime pseudo tag");
    assert!(
        tf.set_field(tag_ids::STRIPOFFSETS, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(tf.set_field_u32(tag_ids::IMAGEWIDTH, 0).is_err());
    tf.set_field_u16(tag_ids::ORIENTATION, 9)
        .expect("unknown ORIENTATION falls back cleanly");
    assert_eq!(
        tf.get_field(tag_ids::ORIENTATION).as_deref(),
        Some(&TagValue::Shorts(vec![9]))
    );
    assert!(tf.set_field_f64(tag_ids::XRESOLUTION, f64::NAN).is_err());
    tf.field_registry_mut()
        .merge_field_info(&[FieldInfo::custom(
            tag_ids::IMAGEWIDTH,
            "ImageWidthOverride",
            TiffDataType::Long,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint32,
            true,
        )]);
    tf.set_field_u32(tag_ids::IMAGEWIDTH, 256)
        .expect("width with registry override falls back cleanly");
    assert_eq!(
        tf.get_field(tag_ids::IMAGEWIDTH).as_deref(),
        Some(&TagValue::Longs(vec![256]))
    );
    let ro = write_classic_le_gray_tiff(8, 4, 4, 5);
    let mut tf_ro = TiffFile::open(MemIo::read_only(ro), "r").expect("open ro");
    assert!(matches!(
        tf_ro.set_field_u32(tag_ids::IMAGEWIDTH, 16),
        Err(TiffError::ReadOnly)
    ));
}

#[test]
fn t14_all_seven_fixes() {
    {
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .expect("create deflate tiff");
        tf.set_field(tag_ids::IMAGEWIDTH, 8u32).expect("w");
        tf.set_field(tag_ids::IMAGELENGTH, 4u32).expect("h");
        tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
        tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).expect("spp");
        tf.set_field(tag_ids::COMPRESSION, compression::DEFLATE)
            .expect("comp");
        tf.set_field(tag_ids::ROWSPERSTRIP, 4u32).expect("rps");
        tf.set_field(tag_ids::SOFTWARE, "initial").expect("soft");

        let rows: [[u8; 8]; 4] = [[1; 8], [2; 8], [3; 8], [4; 8]];
        tf.write_scanline(&rows[0], 0, 0).expect("row0");
        tf.write_scanline(&rows[1], 1, 0).expect("row1");
        tf.set_field(tag_ids::SOFTWARE, "updated")
            .expect("ok_to_change set_field");
        assert!(tf.unset_field(tag_ids::SOFTWARE));
        tf.set_codec_option(tag_ids::ZIPQUALITY, CodecOptionValue::I32(6))
            .expect("set_codec_option ZIPQUALITY");
        tf.set_fax_fill_func(None).expect("set_fax_fill_func");
        tf.write_scanline(&rows[2], 2, 0).expect("row2");
        tf.write_scanline(&rows[3], 3, 0).expect("row3");
        tf.write_directory().expect("write dir");
        let raw = tf.close().expect("close").into_vec();

        let mut rd = TiffFile::open(MemIo::read_only(raw), "r").expect("reopen");
        let mut got = [0u8; 8];
        for (idx, exp) in rows.iter().enumerate() {
            assert_eq!(
                rd.read_scanline(&mut got, u32::try_from(idx).unwrap(), 0)
                    .expect("readback"),
                8
            );
            assert_eq!(
                &got, exp,
                "row {idx} must survive dirty WriteStrip preservation"
            );
        }
        rd.set_codec_option(tag_ids::ZIPQUALITY, CodecOptionValue::I32(3))
            .expect("set_codec_option clears read buf");
        assert_eq!(rd.read_scanline(&mut got, 0, 0).expect("re-read row0"), 8);
        assert_eq!(&got, &rows[0]);
    }

    {
        let bytes = write_classic_le_gray_tiff(1024, 32, 32, 10);
        let mut chopped_ro =
            TiffFile::open(MemIo::read_only(bytes.clone()), "r").expect("open r with strip chop");
        assert_eq!(
            chopped_ro.get_field(tag_ids::ROWSPERSTRIP).as_deref(),
            Some(&TagValue::Longs(vec![8]))
        );
        let mut line = vec![0u8; 1024];
        assert_eq!(
            chopped_ro
                .read_scanline(&mut line, 0, 0)
                .expect("prime chop row 0"),
            1024
        );
        let ((), alloc_calls, _peak, _live) = measure_allocs(|| {
            for r in 1..32 {
                assert_eq!(
                    chopped_ro
                        .read_scanline(&mut line, r, 0)
                        .expect("read chopped row"),
                    1024
                );
            }
        });
        assert_eq!(
            alloc_calls, 0,
            "chopped direct scanline must do 0 heap allocs"
        );

        let tight_ratio_opts = OpenOptions {
            max_compression_ratio: Some(0.5),
            ..OpenOptions::default()
        };
        let mut tf_ratio = TiffFile::open_with_options(
            MemIo::read_only(bytes.clone()),
            "r",
            tight_ratio_opts,
            IfdReadOptions::default(),
        )
        .expect("open with max_compression_ratio=0.5");
        assert!(matches!(
            tf_ratio.read_scanline(&mut line, 0, 0),
            Err(TiffError::CompressionBomb { .. })
        ));

        let tight_single_opts = OpenOptions {
            max_single_mem_alloc: Some(1024),
            ..OpenOptions::default()
        };
        let mut tf_single = TiffFile::open_with_options(
            MemIo::read_only(bytes.clone()),
            "r",
            tight_single_opts,
            IfdReadOptions::default(),
        )
        .expect("open with max_single_mem_alloc=1024");
        assert!(matches!(
            tf_single.read_scanline(&mut line, 0, 0),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));

        let mut rplus = TiffFile::open(MemIo::from_vec(bytes), "r+").expect("open r+ with chop");
        let replacement = vec![0xEEu8; 1024 * 8];
        assert_eq!(
            rplus
                .write_encoded_strip(0, &replacement)
                .expect("write strip 0"),
            replacement.len()
        );
        let modified = rplus.close().expect("close r+").into_vec();

        let mut verify =
            TiffFile::open(MemIo::read_only(modified), "r").expect("reopen after r+ chop");
        assert_eq!(
            verify.get_field(tag_ids::ROWSPERSTRIP).as_deref(),
            Some(&TagValue::Longs(vec![8]))
        );
        assert_eq!(
            verify
                .read_scanline(&mut line, 0, 0)
                .expect("read new row 0"),
            1024
        );
        assert!(line.iter().all(|&b| b == 0xEE));
        assert_eq!(
            verify
                .read_scanline(&mut line, 8, 0)
                .expect("read untouched strip1 row8"),
            1024
        );
        assert_eq!(
            line[0],
            10u8.wrapping_add(u8::try_from((8 * 7) & 0xFF).unwrap())
        );
    }

    {
        let deferred_bytes = write_classic_le_gray_tiff(64, 256, 1, 7);
        let tight_opts = OpenOptions {
            max_cumulated_mem_alloc: Some(900),
            ..OpenOptions::default()
        };
        let mut tf_rd = TiffFile::open_with_options(
            MemIo::from_vec(deferred_bytes),
            "r+D",
            tight_opts.clone(),
            IfdReadOptions::default(),
        )
        .expect("open 256-strip r+D under 900B cap");
        let err = tf_rd
            .write_check(false)
            .expect_err("tight cap must fail deferred write_check");
        assert!(matches!(err, TiffError::AllocationLimitExceeded { .. }));
        assert_eq!(
            tf_rd.get_field(tag_ids::ROWSPERSTRIP).as_deref(),
            Some(&TagValue::Longs(vec![1]))
        );
        let mut row0 = vec![0u8; 64];
        assert_eq!(
            tf_rd
                .read_scanline(&mut row0, 0, 0)
                .expect("deferred read after rollback"),
            64
        );
        assert_eq!(row0[0], 7);

        let chopped_bytes = write_classic_le_gray_tiff(2048, 192, 192, 9);
        let mut tf_chop = TiffFile::open_with_options(
            MemIo::from_vec(chopped_bytes),
            "r+",
            tight_opts,
            IfdReadOptions::default(),
        )
        .expect("open 1-strip chopped r+ under 900B cap");
        assert_eq!(
            tf_chop.get_field(tag_ids::ROWSPERSTRIP).as_deref(),
            Some(&TagValue::Longs(vec![4]))
        );
        let chop_err = tf_chop
            .write_check(false)
            .expect_err("sync_loaded_striles_to_ifd_checked must enforce cap");
        assert!(matches!(
            chop_err,
            TiffError::AllocationLimitExceeded { .. }
        ));
        tf_chop
            .set_field(tag_ids::IMAGEDESCRIPTION, "still mutable")
            .expect("writing_started remained false after write_check OOM");
    }

    {
        let mut partial_raw = write_classic_le_gray_tiff(8, 8, 4, 20);
        let ifd0 = u32::from_le_bytes(partial_raw[4..8].try_into().unwrap()) as usize;
        let cnt = u16::from_le_bytes(partial_raw[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
        let mut patched = false;
        for i in 0..cnt {
            let e = ifd0 + 2 + i * 12;
            let tag = u16::from_le_bytes(partial_raw[e..e + 2].try_into().unwrap());
            if u32::from(tag) == tag_ids::STRIPBYTECOUNTS {
                let count = u32::from_le_bytes(partial_raw[e + 4..e + 8].try_into().unwrap());
                assert_eq!(count, 2);
                let arr_off =
                    u32::from_le_bytes(partial_raw[e + 8..e + 12].try_into().unwrap()) as usize;
                partial_raw[arr_off..arr_off + 4].copy_from_slice(&16u32.to_le_bytes());
                patched = true;
            }
        }
        assert!(patched);

        for mode in ["r", "rm"] {
            let mut tf = TiffFile::open(MemIo::read_only(partial_raw.clone()), mode)
                .expect("open partial strip");
            let mut row = [0u8; 8];
            assert_eq!(tf.read_scanline(&mut row, 0, 0).expect("row0 ok"), 8);
            assert_eq!(row[0], 20);
            assert_eq!(tf.read_scanline(&mut row, 1, 0).expect("row1 ok"), 8);
            assert_eq!(row[0], 27);
            assert!(matches!(
                tf.read_scanline(&mut row, 2, 0),
                Err(TiffError::OutOfBounds(_))
            ));
            assert_eq!(tf.read_scanline(&mut row, 0, 0).expect("row0 repeat ok"), 8);

            let mut full_strip = [0u8; 32];
            assert!(matches!(
                tf.read_encoded_strip(0, &mut full_strip),
                Err(TiffError::CodecError(_))
            ));
        }
    }

    {
        let rgb = write_unstripped_rgb_tiff(640, 480, 16);
        let mut tf = TiffFile::open(MemIo::read_only(rgb), "r").expect("open 640x480 rgb8");
        let mut row = vec![0u8; 640 * 3];
        assert_eq!(
            tf.read_scanline(&mut row, 0, 0).expect("prime strip 0"),
            640 * 3
        );
        let mut tiny = [0u8; 4];
        assert!(matches!(
            tf.read_scanline(&mut tiny, 1, 0),
            Err(TiffError::InvalidDimensions(_))
        ));
        let ((), alloc_calls, _peak, _live) = measure_allocs(|| {
            for r in 1..480u32 {
                assert_eq!(tf.read_scanline(&mut row, r, 0).expect("scanline"), 640 * 3);
            }
        });
        assert_eq!(
            alloc_calls, 0,
            "640x480 RGB8 sequential scanlines must do 0 heap allocs"
        );
    }
}

#[test]
fn t19_jpeg_960k_com_padded_jpegtables_mem_caps() {
    let (padded_tables, scan_strip) = build_padded_jpegtables(960 * 1024, ColorSpace::Rgb);
    assert!(padded_tables.len() > 960_000);

    let mut creator = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create jpeg tiff");
    creator.set_field(tag_ids::IMAGEWIDTH, 8u32).expect("w");
    creator.set_field(tag_ids::IMAGELENGTH, 8u32).expect("h");
    creator
        .set_field(tag_ids::BITSPERSAMPLE, 8u16)
        .expect("bps");
    creator
        .set_field(tag_ids::SAMPLESPERPIXEL, 3u16)
        .expect("spp");
    creator
        .set_field(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
        .expect("photo");
    creator
        .set_field(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .expect("planar");
    creator
        .set_field(tag_ids::COMPRESSION, compression::JPEG)
        .expect("jpeg comp");
    creator.set_field(tag_ids::ROWSPERSTRIP, 8u32).expect("rps");
    creator
        .set_field(tag_ids::JPEGTABLES, TagValue::Undefined(padded_tables))
        .expect("set 960k jpegtables");
    creator
        .write_raw_strip(0, &scan_strip)
        .expect("write raw abbreviated jpeg strip");
    creator.write_directory().expect("write dir");
    let tiff_bytes = creator.close().expect("close jpeg tiff").into_vec();

    let cap_1_5m = 1_500_000u64;
    let opts_1_5m = OpenOptions {
        max_single_mem_alloc: Some(cap_1_5m),
        max_cumulated_mem_alloc: Some(cap_1_5m),
        ..OpenOptions::default()
    };
    let io_tight = MemIo::read_only(tiff_bytes.clone());
    let (res_tight, _calls, peak_tight, live_tight) = measure_allocs(|| {
        TiffFile::open_with_options(io_tight, "r", opts_1_5m, IfdReadOptions::default())
    });
    match res_tight {
        Ok(_) => panic!("expected AllocationLimitExceeded under 1.5 MB cap"),
        Err(err) => assert!(
            matches!(err, TiffError::AllocationLimitExceeded { .. }),
            "unexpected error under 1.5 MB cap: {err:?}"
        ),
    }
    assert!(
        peak_tight as u64 <= cap_1_5m,
        "heap peak under 1.5 MB cap exceeded limit: {peak_tight} > {cap_1_5m}"
    );
    assert_eq!(
        live_tight, 0,
        "failed open must release all heap allocations"
    );

    let cap_2_5m = 2_500_000u64;
    let opts_2_5m = OpenOptions {
        max_single_mem_alloc: Some(cap_2_5m),
        max_cumulated_mem_alloc: Some(cap_2_5m),
        ..OpenOptions::default()
    };
    let io_ok = MemIo::read_only(tiff_bytes);
    let (decoded_img, _calls2, peak_ok, _live_ok) = measure_allocs(|| {
        let mut tf = TiffFile::open_with_options(io_ok, "r", opts_2_5m, IfdReadOptions::default())
            .expect("open 960k jpegtables under 2.5 MB cap");
        assert!(tf.tracker().used_bytes() <= cap_2_5m);
        let mut out = vec![0u8; 8 * 8 * 3];
        assert_eq!(
            tf.read_encoded_strip(0, &mut out).expect("decode strip"),
            out.len()
        );
        let img = tf.read_rgba_image(true).expect("read_rgba_image");
        assert!(tf.tracker().used_bytes() <= cap_2_5m);
        (out, img)
    });
    assert_eq!(decoded_img.1.width, 8);
    assert_eq!(decoded_img.1.height, 8);
    assert!(
        peak_ok as u64 <= cap_2_5m,
        "heap peak under 2.5 MB cap exceeded limit: {peak_ok} > {cap_2_5m}"
    );
}

#[test]
fn t20_read_rgba_image_into_and_oriented_into() {
    let rgb_bytes = write_unstripped_rgb_tiff(32, 24, 4);
    let mut tf_rgb = TiffFile::open(MemIo::read_only(rgb_bytes), "r").expect("open rgb");
    let ref_bot = tf_rgb.read_rgba_image(true).expect("ref BotLeft");
    let ref_top = tf_rgb
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .expect("ref TopLeft");

    let mut dst = vec![0xDEAD_BEEFu32; 32 * 24 + 17];
    assert!(matches!(
        tf_rgb.read_rgba_image_into(&mut dst[..32 * 24 - 1], true),
        Err(TiffError::OutOfBounds(_))
    ));
    let (res_bot, alloc_bot, peak_bot, _l1) =
        measure_allocs(|| tf_rgb.read_rgba_image_into(&mut dst, true));
    let (warn_bot, errs_bot) = res_bot.expect("read_rgba_image_into");
    assert!(warn_bot.is_none());
    assert!(errs_bot.is_empty());
    assert!(
        alloc_bot <= 1,
        "striped RGB _into must reuse 1 raw strip buffer across all 6 strips with 0 dst allocs, got {alloc_bot}"
    );
    assert!(
        peak_bot <= 32 * 4 * 3 + 256,
        "striped RGB _into peak {peak_bot} exceeded single strip buffer"
    );
    assert_eq!(&dst[..32 * 24], &ref_bot.pixels[..]);
    assert!(dst[32 * 24..].iter().all(|&p| p == 0xDEAD_BEEF));

    let (res_top, alloc_top, peak_top, _l2) = measure_allocs(|| {
        read_rgba_image_oriented_into(&mut tf_rgb, &mut dst, Orientation::TopLeft, true)
    });
    let (warn_top, errs_top) = res_top.expect("standalone read_rgba_image_oriented_into");
    assert!(warn_top.is_none());
    assert!(errs_top.is_empty());
    assert!(alloc_top <= 1);
    assert!(peak_top <= 32 * 4 * 3 + 256);
    assert_eq!(&dst[..32 * 24], &ref_top.pixels[..]);
    assert!(dst[32 * 24..].iter().all(|&p| p == 0xDEAD_BEEF));

    let mut tf_pal = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create tiled palette");
    tf_pal.set_field(tag_ids::IMAGEWIDTH, 20u32).expect("w");
    tf_pal.set_field(tag_ids::IMAGELENGTH, 20u32).expect("h");
    tf_pal.set_field(tag_ids::TILEWIDTH, 16u32).expect("tw");
    tf_pal.set_field(tag_ids::TILELENGTH, 16u32).expect("tl");
    tf_pal.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
    tf_pal
        .set_field(tag_ids::SAMPLESPERPIXEL, 1u16)
        .expect("spp");
    tf_pal
        .set_field(tag_ids::PHOTOMETRIC, Photometric::Palette as u16)
        .expect("palette");
    let mut cmap = vec![0u16; 256 * 3];
    for i in 0..256usize {
        let iu = u16::try_from(i).unwrap();
        cmap[i] = iu;
        cmap[256 + i] = 255 - iu;
        cmap[512 + i] = 128;
    }
    tf_pal
        .set_field(tag_ids::COLORMAP, TagValue::Shorts(cmap))
        .expect("cmap");
    for tile in 0..4u32 {
        let val = u8::try_from(tile * 40 + 10).unwrap();
        tf_pal
            .write_encoded_tile(tile, &vec![val; 16 * 16])
            .expect("write tile");
    }
    tf_pal.write_directory().expect("write pal dir");
    let pal_bytes = tf_pal.close().expect("close pal").into_vec();
    let mut rd_pal = TiffFile::open(MemIo::read_only(pal_bytes), "r").expect("open pal");
    let ref_pal = rd_pal.read_rgba_image(true).expect("ref pal");
    let mut pal_dst = vec![0xDEAD_BEEFu32; 20 * 20];
    let (warn_pal, errs_pal) = rd_pal
        .read_rgba_image_into(&mut pal_dst, true)
        .expect("pal into");
    assert!(warn_pal.is_some());
    assert!(errs_pal.is_empty());
    assert_eq!(pal_dst, ref_pal.pixels);

    let mut tf_2s = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create 2-strip tiff");
    tf_2s.set_field(tag_ids::IMAGEWIDTH, 8u32).expect("w");
    tf_2s.set_field(tag_ids::IMAGELENGTH, 8u32).expect("h");
    tf_2s.set_field(tag_ids::BITSPERSAMPLE, 8u16).expect("bps");
    tf_2s
        .set_field(tag_ids::SAMPLESPERPIXEL, 1u16)
        .expect("spp");
    tf_2s.set_field(tag_ids::ROWSPERSTRIP, 4u32).expect("rps");
    tf_2s
        .set_field(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .expect("photo");
    tf_2s.write_encoded_strip(0, &[200u8; 32]).expect("s0");
    tf_2s.write_encoded_strip(1, &[100u8; 32]).expect("s1");
    tf_2s.write_directory().expect("dir");
    let mut raw_2s = tf_2s.close().expect("close").into_vec();
    let ifd0 = u32::from_le_bytes(raw_2s[4..8].try_into().unwrap()) as usize;
    let cnt = u16::from_le_bytes(raw_2s[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
    for i in 0..cnt {
        let e = ifd0 + 2 + i * 12;
        let tag = u16::from_le_bytes(raw_2s[e..e + 2].try_into().unwrap());
        if u32::from(tag) == tag_ids::STRIPBYTECOUNTS {
            let bc_off = u32::from_le_bytes(raw_2s[e + 8..e + 12].try_into().unwrap()) as usize;
            raw_2s[bc_off + 4..bc_off + 8].copy_from_slice(&8u32.to_le_bytes());
        }
    }
    let mut rd_2s = TiffFile::open(MemIo::read_only(raw_2s), "r").expect("open broken 2-strip");
    let mut dirty_dst = vec![0xDEAD_BEEFu32; 64];
    assert!(rd_2s.read_rgba_image_into(&mut dirty_dst, true).is_err());

    dirty_dst.fill(0xDEAD_BEEF);
    let (_w, errs) = rd_2s
        .read_rgba_image_oriented_into(&mut dirty_dst, Orientation::TopLeft, false)
        .expect("stop_on_err=false recovers");
    assert_eq!(errs.len(), 1);
    let expected_200 = 0xFF00_0000 | (0xC8 << 16) | (0xC8 << 8) | 0xC8;
    assert!(dirty_dst[..32].iter().all(|&p| p == expected_200));
    assert!(
        dirty_dst[32..64].iter().all(|&p| p == 0),
        "failed block pixels must be zeroed on !stop_on_err when dst is non-zeroed"
    );
}

#[inline(never)]
fn bench_loop<F: FnMut()>(iters: usize, mut f: F) -> Duration {
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    start.elapsed()
}

#[test]
fn bench_wave3a_hot_paths() {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create bench tf");
    tf.set_field(tag_ids::IMAGEWIDTH, 640u32).expect("seed w");
    tf.set_field(tag_ids::XRESOLUTION, Rational::new(300, 1))
        .expect("seed r");

    let n_set = if cfg!(debug_assertions) {
        5_000
    } else {
        200_000
    };
    let d_u32 = bench_loop(n_set, || {
        tf.set_field_u32(tag_ids::IMAGEWIDTH, 640)
            .expect("set_field_u32");
    });
    let d_rat = bench_loop(n_set, || {
        tf.set_field_rational(tag_ids::XRESOLUTION, Rational::new(300, 1))
            .expect("set_field_rational");
    });
    let d_gen_u32 = bench_loop(n_set, || {
        tf.set_field(tag_ids::IMAGEWIDTH, 640u32)
            .expect("set_field u32");
    });
    let d_gen_rat = bench_loop(n_set, || {
        tf.set_field(tag_ids::XRESOLUTION, Rational::new(300, 1))
            .expect("set_field rational");
    });

    #[allow(clippy::cast_precision_loss)]
    let (ns_u32, ns_rat, ns_gen_u32, ns_gen_rat) = (
        d_u32.as_nanos() as f64 / n_set as f64,
        d_rat.as_nanos() as f64 / n_set as f64,
        d_gen_u32.as_nanos() as f64 / n_set as f64,
        d_gen_rat.as_nanos() as f64 / n_set as f64,
    );

    let rgb = write_unstripped_rgb_tiff(640, 480, 16);
    let mut tf_rgb = TiffFile::open(MemIo::read_only(rgb), "r").expect("open 640x480");
    let mut row_buf = vec![0u8; 640 * 3];
    let n_rgb = if cfg!(debug_assertions) { 20 } else { 500 };
    let d_rgb = bench_loop(n_rgb, || {
        for r in 0..480u32 {
            let n = tf_rgb.read_scanline(&mut row_buf, r, 0).expect("scanline");
            std::hint::black_box(n);
        }
    });
    #[allow(clippy::cast_precision_loss)]
    let us_rgb = (d_rgb.as_secs_f64() * 1e6) / n_rgb as f64;

    let gray1 = write_gray1_strip_tiff(2480, 3508, 32);
    let mut tf_gray1 = TiffFile::open(MemIo::read_only(gray1), "r").expect("open 2480x3508 gray1");
    let mut rgba_dst = vec![0u32; 2480 * 3508];
    let n_g1 = if cfg!(debug_assertions) { 2 } else { 20 };
    let d_g1 = bench_loop(n_g1, || {
        let (w, errs) = tf_gray1
            .read_rgba_image_into(&mut rgba_dst, true)
            .expect("gray1 into");
        std::hint::black_box((w, errs.len(), rgba_dst[0]));
    });
    #[allow(clippy::cast_precision_loss)]
    let us_g1 = (d_g1.as_secs_f64() * 1e6) / n_g1 as f64;

    eprintln!(
        "[w3a3_bench release={}] set_field_u32={ns_u32:.2}ns set_field_rational={ns_rat:.2}ns \
         set_field(640u32)={ns_gen_u32:.2}ns set_field(Rational)={ns_gen_rat:.2}ns \
         photo_rgb8_rps16={us_rgb:.2}us gray1_text_strips_into={us_g1:.2}us",
        !cfg!(debug_assertions)
    );

    if !cfg!(debug_assertions) {
        assert!(ns_u32 <= 15.0, "set_field_u32 too slow: {ns_u32:.2} ns");
        assert!(
            ns_rat <= 15.0,
            "set_field_rational too slow: {ns_rat:.2} ns"
        );
        assert!(
            ns_gen_u32 <= 15.0,
            "set_field(640u32) too slow: {ns_gen_u32:.2} ns"
        );
        assert!(
            ns_gen_rat <= 15.0,
            "set_field(Rational) too slow: {ns_gen_rat:.2} ns"
        );
        assert!(us_rgb < 65.0, "photo_rgb8_rps16 too slow: {us_rgb:.2} us");
        assert!(
            us_g1 < 2400.0,
            "gray1_text_strips _into too slow: {us_g1:.2} us"
        );
    }
}
