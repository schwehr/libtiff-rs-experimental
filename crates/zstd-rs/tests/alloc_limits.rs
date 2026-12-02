// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression tests for `SAFE-S1T02-R3-002`: bounded heap reservation and
//! strict `max_output_size` enforcement during decompression.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use zstd_rs::frame::{BlockType, write_block_header, write_frame_header};
use zstd_rs::{
    DecompressOptions, Error, compress, decompress, decompress_with_limit, decompress_with_options,
};

struct TrackingAlloc;

static TRACKING_ON: AtomicBool = AtomicBool::new(false);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_LIVE: AtomicUsize = AtomicUsize::new(0);
static MAX_SINGLE: AtomicUsize = AtomicUsize::new(0);
static TOTAL_ALLOC: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

fn record_alloc(size: usize) {
    if !TRACKING_ON.load(Relaxed) {
        return;
    }
    TOTAL_ALLOC.fetch_add(size, Relaxed);
    MAX_SINGLE.fetch_max(size, Relaxed);
    let cur = LIVE_BYTES.fetch_add(size, Relaxed) + size;
    PEAK_LIVE.fetch_max(cur, Relaxed);
}

fn record_dealloc(size: usize) {
    if !TRACKING_ON.load(Relaxed) {
        return;
    }
    let _ = LIVE_BYTES.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(size)));
}

unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() && TRACKING_ON.load(Relaxed) {
            record_dealloc(layout.size());
            record_alloc(new_size);
        }
        out
    }
}

#[global_allocator]
static ALLOC: TrackingAlloc = TrackingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    let _guard = TEST_SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    LIVE_BYTES.store(0, Relaxed);
    PEAK_LIVE.store(0, Relaxed);
    MAX_SINGLE.store(0, Relaxed);
    TOTAL_ALLOC.store(0, Relaxed);
    TRACKING_ON.store(true, Relaxed);
    let res = f();
    TRACKING_ON.store(false, Relaxed);
    (
        res,
        PEAK_LIVE.load(Relaxed),
        MAX_SINGLE.load(Relaxed),
        TOTAL_ALLOC.load(Relaxed),
    )
}

#[test]
fn safe_s1t02_r3_002_no_pre_block_16mib_reserve_and_strict_output_limit() {
    let mut valid_1m_raw = Vec::with_capacity(1024 * 1024);
    for i in 0usize..(1024 * 1024) {
        valid_1m_raw.push(u8::try_from(i % 251).unwrap());
    }
    let valid_1m_comp = compress(&valid_1m_raw, 3).unwrap();

    // Prime TLS scratch/frame buffers with a compressed multi-block payload outside measurement
    // so allocation checks isolate output Vec growth.
    let warmup_comp = compress(&valid_1m_raw[..256 * 1024], 3).unwrap();
    let _ = decompress(&warmup_comp).unwrap();

    // Case 1: 10-byte header + 3-byte block header (13 bytes total) claiming FCS = 16 MiB and Window = 16 MiB.
    let mut bomb_16m = Vec::new();
    write_frame_header(
        &mut bomb_16m,
        Some(16 * 1024 * 1024),
        16 * 1024 * 1024,
        0,
        false,
        false,
    );
    assert_eq!(bomb_16m.len(), 10);
    let (_, peak16_hdr, max16_hdr, total16_hdr) = measure_allocs(|| decompress(&bomb_16m));
    assert!(
        max16_hdr < 64 * 1024 && peak16_hdr < 128 * 1024 && total16_hdr < 128 * 1024,
        "10-byte FCS=16MiB header reserved too much: peak={peak16_hdr} max={max16_hdr} total={total16_hdr}"
    );
    write_block_header(&mut bomb_16m, true, BlockType::Compressed, 64 * 1024);
    assert_eq!(bomb_16m.len(), 13);

    let (res16, peak16, max16, total16) = measure_allocs(|| decompress(&bomb_16m));
    assert!(matches!(res16, Err(Error::UnexpectedEof)));
    assert!(
        max16 < 64 * 1024 && peak16 < 128 * 1024 && total16 < 128 * 1024,
        "13-byte FCS=16MiB frame reserved too much: peak={peak16} max={max16} total={total16}"
    );

    // Case 2: 13-byte truncated frame claiming FCS = 1 MiB with limit = 1 MiB.
    let mut bomb_1m = Vec::new();
    write_frame_header(
        &mut bomb_1m,
        Some(1024 * 1024),
        1024 * 1024,
        0,
        false,
        false,
    );
    write_block_header(&mut bomb_1m, true, BlockType::Compressed, 64 * 1024);
    assert_eq!(bomb_1m.len(), 13);

    let (res1m, peak1m, max1m, total1m) =
        measure_allocs(|| decompress_with_limit(&bomb_1m, 1024 * 1024));
    assert!(matches!(res1m, Err(Error::UnexpectedEof)));
    assert!(
        max1m < 64 * 1024 && peak1m < 128 * 1024 && total1m < 128 * 1024,
        "13-byte FCS=1MiB frame reserved too much: peak={peak1m} max={max1m} total={total1m}"
    );

    // Case 3: Valid 1 MiB frame under limit = 1 MiB must succeed without > 1 MiB single allocation
    // or + block_size_max overshoot past max_output_size.
    let (res_ok, peak_ok, max_ok, _) =
        measure_allocs(|| decompress_with_limit(&valid_1m_comp, 1024 * 1024));
    let decoded = res_ok.expect("valid 1 MiB frame under 1 MiB limit should decode");
    assert_eq!(decoded, valid_1m_raw);
    assert!(
        max_ok <= 1024 * 1024 && peak_ok <= 1024 * 1024 + 256 * 1024,
        "1 MiB frame allocation overshot limit: peak={peak_ok} max_single={max_ok}"
    );

    // Case 4: Frame without FCS trying to overshoot max_output_size via multi-block RLE.
    let mut no_fcs_over = Vec::new();
    write_frame_header(&mut no_fcs_over, None, 1024 * 1024, 0, false, false);
    for i in 0..9 {
        write_block_header(&mut no_fcs_over, i == 8, BlockType::Rle, 128 * 1024);
        no_fcs_over.push(b'X');
    }
    let opts = DecompressOptions {
        max_output_size: Some(1024 * 1024),
        ..DecompressOptions::default()
    };
    let (res_over, peak_over, max_over, _) =
        measure_allocs(|| decompress_with_options(&no_fcs_over, opts));
    assert!(matches!(res_over, Err(Error::OutputLimitExceeded { .. })));
    assert!(
        max_over <= 1024 * 1024 && peak_over <= 1024 * 1024 + 256 * 1024,
        "no-FCS stream overshot max_output_size allocation: peak={peak_over} max={max_over}"
    );
}
