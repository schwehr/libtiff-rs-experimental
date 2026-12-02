// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Heap allocation guard tests for legacy LERC1 (`SAFE-S1T07-R3-002`) using `#[global_allocator]`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};

use lerc_rs::bitstuffer::{rle_decode_bytes, rle_decompress_mask};
use lerc_rs::error::{DEFAULT_MAX_ALLOC_BYTES, LercError};
use lerc_rs::header::{
    CodecVersion, LERC1_IMAGE_TYPE_CNT_Z, LERC1_VERSION, fletcher32, get_data_ranges_with_limit,
    parse_blob_info, parse_blob_info_with_limit,
};
use lerc_rs::lerc1::{decode_lerc1, encode_lerc1};
use lerc_rs::lerc2::encode;

struct TrackingAlloc;

static TRACK_ON: AtomicBool = AtomicBool::new(false);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicI64 = AtomicI64::new(0);
static PEAK_BYTES: AtomicI64 = AtomicI64::new(0);
static TRACK_LOCK: Mutex<()> = Mutex::new(());
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[inline]
fn record_delta(delta: i64) {
    let live = LIVE_BYTES.fetch_add(delta, Relaxed) + delta;
    let mut prev = PEAK_BYTES.load(Relaxed);
    while live > prev {
        match PEAK_BYTES.compare_exchange_weak(prev, live, Relaxed, Relaxed) {
            Ok(_) => break,
            Err(cur) => prev = cur,
        }
    }
}

// SAFETY: Delegates allocation tracking cleanly to Rust's standard `System` global allocator, upholding the `GlobalAlloc` layout, alignment, and null-on-OOM invariants.
unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ON.load(Relaxed) {
            ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
            record_delta(layout.size() as i64);
        }
        // SAFETY: `layout` satisfies the caller-enforced `GlobalAlloc::alloc` preconditions and is forwarded unchanged to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK_ON.load(Relaxed) {
            ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
            record_delta(layout.size() as i64);
        }
        // SAFETY: `layout` satisfies the caller-enforced `GlobalAlloc::alloc_zeroed` preconditions and is forwarded unchanged to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACK_ON.load(Relaxed) {
            record_delta(-(layout.size() as i64));
        }
        // SAFETY: `ptr` was allocated by `System` with `layout` via this wrapper, so passing both through to `System::dealloc` preserves `GlobalAlloc::dealloc` preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ON.load(Relaxed) {
            if new_size > layout.size() {
                ALLOC_BYTES.fetch_add((new_size - layout.size()) as u64, Relaxed);
            }
            record_delta(new_size as i64 - layout.size() as i64);
        }
        // SAFETY: `ptr` and `layout` came from `System` and `new_size` satisfies `GlobalAlloc::realloc` preconditions as forwarded unchanged to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: TrackingAlloc = TrackingAlloc;

fn measure_heap<R>(f: impl FnOnce() -> R) -> (R, u64, i64) {
    let _guard = TRACK_LOCK.lock().expect("track lock");
    ALLOC_BYTES.store(0, Relaxed);
    LIVE_BYTES.store(0, Relaxed);
    PEAK_BYTES.store(0, Relaxed);
    TRACK_ON.store(true, Relaxed);
    let out = f();
    TRACK_ON.store(false, Relaxed);
    (out, ALLOC_BYTES.load(Relaxed), PEAK_BYTES.load(Relaxed))
}

fn build_crafted_11585x11585_lerc1_68b() -> Vec<u8> {
    let mut b = Vec::with_capacity(68);
    b.extend_from_slice(b"CntZImage ");
    b.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    b.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    b.extend_from_slice(&11585i32.to_le_bytes());
    b.extend_from_slice(&11585i32.to_le_bytes());
    b.extend_from_slice(&0.0f64.to_le_bytes());
    // Cnt part (num_bytes = 0, constant max_cnt = 1.0 -> all pixels valid without mask alloc)
    b.extend_from_slice(&0i32.to_le_bytes());
    b.extend_from_slice(&0i32.to_le_bytes());
    b.extend_from_slice(&0i32.to_le_bytes());
    b.extend_from_slice(&1.0f32.to_le_bytes());
    // Z part: 1x1 tile spanning 11585x11585 with constant f32 value 42.5 (1 + 4 = 5 bytes) + 5 pad?
    // Keep exact 68-byte total by encoding a single 1x1 Z tile (flags=0x03 const f32 -> 5 bytes + 5B Z?
    // Actually LERC1 header is 58 bytes: 10+16+8 + 16(Cnt) + 16(Z) = 66! Wait: 66 + 2 = 68 bytes!)
    b.extend_from_slice(&1i32.to_le_bytes());
    b.extend_from_slice(&1i32.to_le_bytes());
    b.extend_from_slice(&2i32.to_le_bytes()); // num_bytes_z = 2 (flags=0x83 i8 const 42)
    b.extend_from_slice(&42.0f32.to_le_bytes());
    b.extend_from_slice(&[0x83u8, 42u8]); // otype=2 (i8), mode=3 (const), offset=42
    assert_eq!(b.len(), 68);
    b
}

#[test]
fn lerc1_68byte_11585x11585_bounded_alloc_and_streaming_info() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let blob68 = build_crafted_11585x11585_lerc1_68b();

    // 1. parse_blob_info streams Z stats without allocating full-image out (512 MiB) or mask (128 MiB).
    let (info_res, info_bytes, info_peak) = measure_heap(|| parse_blob_info(&blob68));
    let info = info_res.expect("valid 68-byte 11585x11585 LERC1 info");
    assert_eq!(info.n_cols, 11585);
    assert_eq!(info.n_rows, 11585);
    assert_eq!(info.n_valid_pixels, 11585 * 11585);
    assert_eq!(info.z_min, 42.0);
    assert_eq!(info.z_max, 42.0);
    assert!(
        info_bytes < 64 * 1024 && info_peak < 64 * 1024,
        "streaming parse_blob_info allocated too much: total={info_bytes} peak={info_peak}"
    );

    // 2. Full decode must reject mask + out > DEFAULT_MAX_ALLOC_BYTES BEFORE allocating 512 MiB.
    let (dec_res, dec_bytes, dec_peak) =
        measure_heap(|| decode_lerc1(&blob68, DEFAULT_MAX_ALLOC_BYTES));
    assert!(matches!(dec_res, Err(LercError::AllocationLimit { .. })));
    assert!(
        dec_bytes < 64 * 1024 && dec_peak < 64 * 1024,
        "decode_lerc1 allocated despite peak budget rejection: total={dec_bytes} peak={dec_peak}"
    );

    // 3. Even a large single-tile mode-1 LERC1 image (128x128 = 16384 pixels) uses bounded scratch
    //    (<= 16 KiB for chunked BitStuffer v2 scratch instead of 64 KiB full-tile Vec<f32>+Vec<u32>).
    let data: Vec<f32> = (0..128 * 128)
        .map(|i| ((i * 73) % 1000) as f32 + 0.5)
        .collect();
    let lerc1_mode1 = encode_lerc1(&data, 128, 128, None, 0.5).unwrap();
    let expected_out_mask = 128 * 128 * 4 + 128 * 128; // 81920 bytes
    let (res, total_alloc, peak_live) = measure_heap(|| decode_lerc1(&lerc1_mode1, 1024 * 1024));
    let (_hdr, vals, mask) = res.unwrap();
    assert_eq!(vals.len(), 128 * 128);
    assert!(mask.iter().all(|&m| m == 1));
    assert!(
        peak_live as usize <= expected_out_mask + 32 * 1024,
        "decode_lerc1 peak_live={peak_live} exceeded out+mask+32KiB ({expected_out_mask})"
    );
    assert!(
        total_alloc as usize <= expected_out_mask + 32 * 1024,
        "decode_lerc1 total_alloc={total_alloc} exceeded out+mask+32KiB"
    );

    let (info2, i2_bytes, i2_peak) = measure_heap(|| parse_blob_info(&lerc1_mode1));
    assert!(info2.is_ok());
    assert!(
        i2_bytes <= 32 * 1024 && i2_peak <= 32 * 1024,
        "streaming parse_blob_info on mode-1 exceeded 32 KiB: total={i2_bytes} peak={i2_peak}"
    );

    // 4. 68-byte RLE-masked 11585x11585 all-invalid blob (num_bytes_cnt=2 RLE EOF, num_bytes_z=0):
    //    parse_blob_info catches truncated RLE zero count without 640 MiB alloc,
    //    while decode_lerc1 rejects 640 MiB peak before allocating.
    let mut rle_68 = Vec::with_capacity(68);
    rle_68.extend_from_slice(b"CntZImage ");
    rle_68.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    rle_68.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    rle_68.extend_from_slice(&11585i32.to_le_bytes());
    rle_68.extend_from_slice(&11585i32.to_le_bytes());
    rle_68.extend_from_slice(&0.0f64.to_le_bytes());
    rle_68.extend_from_slice(&0i32.to_le_bytes());
    rle_68.extend_from_slice(&0i32.to_le_bytes());
    rle_68.extend_from_slice(&2i32.to_le_bytes());
    rle_68.extend_from_slice(&0.0f32.to_le_bytes());
    rle_68.extend_from_slice(&i16::MIN.to_le_bytes());
    rle_68.extend_from_slice(&1i32.to_le_bytes());
    rle_68.extend_from_slice(&1i32.to_le_bytes());
    rle_68.extend_from_slice(&0i32.to_le_bytes());
    rle_68.extend_from_slice(&0.0f32.to_le_bytes());
    assert_eq!(rle_68.len(), 68);
    assert!(matches!(
        parse_blob_info(&rle_68),
        Err(LercError::CorruptData(_))
    ));
    let (rle_dec, rle_bytes, rle_peak) =
        measure_heap(|| decode_lerc1(&rle_68, DEFAULT_MAX_ALLOC_BYTES));
    assert!(matches!(rle_dec, Err(LercError::AllocationLimit { .. })));
    assert!(
        rle_bytes < 64 * 1024 && rle_peak < 64 * 1024,
        "decode_lerc1 allocated on RLE rejection: total={rle_bytes} peak={rle_peak}"
    );

    // 5. Valid compact RLE-masked 11585x11585 all-invalid blob:
    //    parse_blob_info allocates only the ~16 MiB packed bitmask (not 128 MiB + 512 MiB),
    //    while decode_lerc1 rejects 640 MiB peak before allocating.
    let packed_len = (11585usize * 11585).div_ceil(8);
    let mut rle_cnt = Vec::new();
    let mut rem = packed_len;
    while rem > 0 {
        let run = rem.min(32767);
        rle_cnt.extend_from_slice(&(-(run as i16)).to_le_bytes());
        rle_cnt.push(0);
        rem -= run;
    }
    rle_cnt.extend_from_slice(&i16::MIN.to_le_bytes());
    let mut rle_valid = Vec::with_capacity(66 + rle_cnt.len());
    rle_valid.extend_from_slice(b"CntZImage ");
    rle_valid.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    rle_valid.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    rle_valid.extend_from_slice(&11585i32.to_le_bytes());
    rle_valid.extend_from_slice(&11585i32.to_le_bytes());
    rle_valid.extend_from_slice(&0.0f64.to_le_bytes());
    rle_valid.extend_from_slice(&0i32.to_le_bytes());
    rle_valid.extend_from_slice(&0i32.to_le_bytes());
    rle_valid.extend_from_slice(&(rle_cnt.len() as i32).to_le_bytes());
    rle_valid.extend_from_slice(&0.0f32.to_le_bytes());
    rle_valid.extend_from_slice(&rle_cnt);
    rle_valid.extend_from_slice(&1i32.to_le_bytes());
    rle_valid.extend_from_slice(&1i32.to_le_bytes());
    rle_valid.extend_from_slice(&0i32.to_le_bytes());
    rle_valid.extend_from_slice(&0.0f32.to_le_bytes());
    let (v_info, v_bytes, v_peak) = measure_heap(|| parse_blob_info(&rle_valid));
    let v_info = v_info.expect("valid compact RLE 11585x11585 parse_blob_info");
    assert_eq!(v_info.n_valid_pixels, 0);
    assert_eq!(v_info.n_masks, 1);
    assert!(
        v_peak as usize <= packed_len + 1024 * 1024,
        "streaming RLE parse_blob_info peak={v_peak} exceeded ~16 MiB ({packed_len}); total={v_bytes}"
    );
    let (v_dec, vd_bytes, vd_peak) =
        measure_heap(|| decode_lerc1(&rle_valid, DEFAULT_MAX_ALLOC_BYTES));
    assert!(matches!(v_dec, Err(LercError::AllocationLimit { .. })));
    assert!(
        vd_bytes < 64 * 1024 && vd_peak < 64 * 1024,
        "decode_lerc1 allocated on valid RLE rejection: total={vd_bytes} peak={vd_peak}"
    );
}

#[test]
fn lerc1_67byte_tiled_cnt_bomb_respects_max_alloc_bytes_in_get_data_ranges_and_parse_blob_info() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFE-S1T26-W3R3-002: 67-byte LERC1 tiled-Cnt blob (32768x32768, ntv=1, nth=1, num_bytes_cnt=1, truncated payload)
    // must be rejected immediately without allocating 128 MiB when bounded by 64 KiB.
    let mut blob67 = Vec::with_capacity(67);
    blob67.extend_from_slice(b"CntZImage ");
    blob67.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    blob67.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    blob67.extend_from_slice(&32768i32.to_le_bytes());
    blob67.extend_from_slice(&32768i32.to_le_bytes());
    blob67.extend_from_slice(&0.0f64.to_le_bytes());
    // Cnt part: ntv=1, nth=1, num_bytes_cnt=1, max_cnt=1.0, 1-byte truncated payload.
    blob67.extend_from_slice(&1i32.to_le_bytes());
    blob67.extend_from_slice(&1i32.to_le_bytes());
    blob67.extend_from_slice(&1i32.to_le_bytes());
    blob67.extend_from_slice(&1.0f32.to_le_bytes());
    blob67.push(0x00);
    // Z part: ntv=1, nth=1, num_bytes_z=0, max_z=0.0.
    blob67.extend_from_slice(&1i32.to_le_bytes());
    blob67.extend_from_slice(&1i32.to_le_bytes());
    blob67.extend_from_slice(&0i32.to_le_bytes());
    blob67.extend_from_slice(&0.0f32.to_le_bytes());
    assert_eq!(blob67.len(), 67);

    let (dr_res, dr_bytes, dr_peak) =
        measure_heap(|| get_data_ranges_with_limit(&blob67, 1, 1, 64 * 1024));
    assert!(
        matches!(
            dr_res,
            Err(LercError::AllocationLimit {
                requested,
                limit
            }) if requested >= 128 * 1024 * 1024 && limit == 64 * 1024 - 16
        ),
        "expected AllocationLimit, got {dr_res:?}"
    );
    assert!(
        dr_bytes < 64 * 1024 && dr_peak < 64 * 1024,
        "get_data_ranges_with_limit allocated too much on rejection: total={dr_bytes} peak={dr_peak}"
    );

    let (info_res, info_bytes, info_peak) =
        measure_heap(|| parse_blob_info_with_limit(&blob67, 64 * 1024));
    assert!(
        matches!(
            info_res,
            Err(LercError::AllocationLimit {
                requested,
                limit
            }) if requested >= 128 * 1024 * 1024 && limit == 64 * 1024
        ),
        "expected AllocationLimit from parse_blob_info_with_limit, got {info_res:?}"
    );
    assert!(
        info_bytes < 64 * 1024 && info_peak < 64 * 1024,
        "parse_blob_info_with_limit allocated too much on rejection: total={info_bytes} peak={info_peak}"
    );

    // Valid LERC1, valid LERC2, and invalid magic paths through parse_blob_info_with_limit.
    let valid_l1 = encode_lerc1(&[1.0f32, 2.5, 3.0, 4.5], 2, 2, None, 0.0).unwrap();
    let l1_info = parse_blob_info_with_limit(&valid_l1, 64 * 1024).unwrap();
    assert_eq!(l1_info, parse_blob_info(&valid_l1).unwrap());

    let valid_l2 = encode(
        &[1u8, 2, 3, 4],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let l2_info = parse_blob_info_with_limit(&valid_l2, 64 * 1024).unwrap();
    assert_eq!(l2_info, parse_blob_info(&valid_l2).unwrap());

    assert!(matches!(
        parse_blob_info_with_limit(b"NotALercBlob", 64 * 1024),
        Err(LercError::InvalidHeader(_))
    ));
}

fn encode_rle_zero_bytes(len: usize) -> Vec<u8> {
    let mut rle = Vec::new();
    let mut rem = len;
    while rem > 0 {
        let run = rem.min(32767);
        rle.extend_from_slice(&(-(run as i16)).to_le_bytes());
        rle.push(0);
        rem -= run;
    }
    rle.extend_from_slice(&i16::MIN.to_le_bytes());
    rle
}

#[test]
fn lerc1_11586x11586_rle_cnt_and_decompress_mask_strict_max_bytes() {
    let _test_guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // 11586x11586 => packed_len = 16_779_425 (> 16 MiB = 16_777_216), which previously triggered
    // Vec's doubling to 32 MiB inside rle_decode_bytes.
    let n_side = 11586usize;
    let n_pixels = n_side * n_side;
    let packed_len = n_pixels.div_ceil(8);
    assert_eq!(packed_len, 16_779_425);
    let rle_cnt = encode_rle_zero_bytes(packed_len);

    let mut lerc1_11586 = Vec::with_capacity(66 + rle_cnt.len());
    lerc1_11586.extend_from_slice(b"CntZImage ");
    lerc1_11586.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    lerc1_11586.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    lerc1_11586.extend_from_slice(&(n_side as i32).to_le_bytes());
    lerc1_11586.extend_from_slice(&(n_side as i32).to_le_bytes());
    lerc1_11586.extend_from_slice(&0.0f64.to_le_bytes());
    lerc1_11586.extend_from_slice(&0i32.to_le_bytes());
    lerc1_11586.extend_from_slice(&0i32.to_le_bytes());
    lerc1_11586.extend_from_slice(&(rle_cnt.len() as i32).to_le_bytes());
    lerc1_11586.extend_from_slice(&0.0f32.to_le_bytes());
    lerc1_11586.extend_from_slice(&rle_cnt);
    lerc1_11586.extend_from_slice(&1i32.to_le_bytes());
    lerc1_11586.extend_from_slice(&1i32.to_le_bytes());
    lerc1_11586.extend_from_slice(&0i32.to_le_bytes());
    lerc1_11586.extend_from_slice(&0.0f32.to_le_bytes());

    let exact_info_limit = packed_len;
    let tight_info_limit = packed_len + 4096;

    let (rej_info, rej_bytes, rej_peak) =
        measure_heap(|| parse_blob_info_with_limit(&lerc1_11586, exact_info_limit - 1));
    assert!(matches!(rej_info, Err(LercError::AllocationLimit { .. })));
    assert!(rej_bytes < 64 * 1024 && rej_peak < 64 * 1024);

    // Exact capacity check on rle_decode_bytes (no libtest cross-thread noise)
    let raw_packed = rle_decode_bytes(&rle_cnt, packed_len, exact_info_limit).unwrap();
    assert_eq!(raw_packed.len(), packed_len);
    assert_eq!(raw_packed.capacity(), packed_len);
    drop(raw_packed);

    let (ok_info, info_bytes, info_peak) =
        measure_heap(|| parse_blob_info_with_limit(&lerc1_11586, tight_info_limit));
    let info = ok_info.expect("tight-limit 11586x11586 parse_blob_info_with_limit");
    assert_eq!(info.n_cols, n_side);
    assert_eq!(info.n_rows, n_side);
    assert_eq!(info.n_valid_pixels, 0);
    assert!(
        info_peak as usize <= tight_info_limit && info_bytes as usize <= tight_info_limit,
        "parse_blob_info_with_limit exceeded max_bytes={tight_info_limit}: peak={info_peak} total={info_bytes}"
    );
    assert!(parse_blob_info_with_limit(&lerc1_11586, exact_info_limit).is_ok());

    let exact_l1_dr = exact_info_limit + 16;
    let tight_l1_dr = tight_info_limit + 16;
    let (rej_dr1, rej_dr1_b, rej_dr1_p) =
        measure_heap(|| get_data_ranges_with_limit(&lerc1_11586, 1, 1, exact_l1_dr - 1));
    assert!(matches!(rej_dr1, Err(LercError::AllocationLimit { .. })));
    assert!(rej_dr1_b < 64 * 1024 && rej_dr1_p < 64 * 1024);

    let (ok_dr1, dr1_bytes, dr1_peak) =
        measure_heap(|| get_data_ranges_with_limit(&lerc1_11586, 1, 1, tight_l1_dr));
    let dr1 = ok_dr1.expect("tight-limit 11586x11586 LERC1 get_data_ranges_with_limit");
    assert_eq!(dr1.mins, vec![0.0]);
    assert_eq!(dr1.maxs, vec![0.0]);
    assert!(
        dr1_peak as usize <= tight_l1_dr && dr1_bytes as usize <= tight_l1_dr,
        "LERC1 get_data_ranges_with_limit exceeded max_bytes={tight_l1_dr}: peak={dr1_peak} total={dr1_bytes}"
    );
    assert!(get_data_ranges_with_limit(&lerc1_11586, 1, 1, exact_l1_dr).is_ok());

    // LERC2 v4 11586x11586 all-invalid RLE-masked blob through get_data_ranges_with_limit.
    let total_l2 = 70 + rle_cnt.len();
    let mut lerc2_11586 = Vec::with_capacity(total_l2);
    lerc2_11586.extend_from_slice(b"Lerc2 ");
    lerc2_11586.extend_from_slice(&4i32.to_le_bytes());
    lerc2_11586.extend_from_slice(&0u32.to_le_bytes());
    lerc2_11586.extend_from_slice(&(n_side as i32).to_le_bytes());
    lerc2_11586.extend_from_slice(&(n_side as i32).to_le_bytes());
    lerc2_11586.extend_from_slice(&1i32.to_le_bytes());
    lerc2_11586.extend_from_slice(&0i32.to_le_bytes());
    lerc2_11586.extend_from_slice(&8i32.to_le_bytes());
    lerc2_11586.extend_from_slice(&(total_l2 as i32).to_le_bytes());
    lerc2_11586.extend_from_slice(&1i32.to_le_bytes()); // Byte
    lerc2_11586.extend_from_slice(&0.5f64.to_le_bytes());
    lerc2_11586.extend_from_slice(&0.0f64.to_le_bytes());
    lerc2_11586.extend_from_slice(&0.0f64.to_le_bytes());
    lerc2_11586.extend_from_slice(&(rle_cnt.len() as i32).to_le_bytes());
    lerc2_11586.extend_from_slice(&rle_cnt);
    let csum = fletcher32(&lerc2_11586[14..]);
    lerc2_11586[10..14].copy_from_slice(&csum.to_le_bytes());

    let exact_l2_dr = packed_len + 16;
    let tight_l2_dr = packed_len + 4096 + 16;
    let (rej_dr2, rej_dr2_b, rej_dr2_p) =
        measure_heap(|| get_data_ranges_with_limit(&lerc2_11586, 1, 1, exact_l2_dr - 1));
    assert!(matches!(rej_dr2, Err(LercError::AllocationLimit { .. })));
    assert!(rej_dr2_b < 64 * 1024 && rej_dr2_p < 64 * 1024);

    let (ok_dr2, dr2_bytes, dr2_peak) =
        measure_heap(|| get_data_ranges_with_limit(&lerc2_11586, 1, 1, tight_l2_dr));
    let dr2 = ok_dr2.expect("tight-limit 11586x11586 LERC2 get_data_ranges_with_limit");
    assert_eq!(dr2.mins, vec![0.0]);
    assert_eq!(dr2.maxs, vec![0.0]);
    assert!(
        dr2_peak as usize <= tight_l2_dr && dr2_bytes as usize <= tight_l2_dr,
        "LERC2 get_data_ranges_with_limit exceeded max_bytes={tight_l2_dr}: peak={dr2_peak} total={dr2_bytes}"
    );
    assert!(get_data_ranges_with_limit(&lerc2_11586, 1, 1, exact_l2_dr).is_ok());

    // rle_decompress_mask budgets `n_pixels + packed_len` and caps packed buffer at `packed_len`.
    let (m_rej1, m_rej1_b, m_rej1_p) =
        measure_heap(|| rle_decompress_mask(&rle_cnt, n_pixels, n_pixels));
    assert_eq!(
        m_rej1,
        Err(LercError::AllocationLimit {
            requested: n_pixels + packed_len,
            limit: n_pixels,
        })
    );
    assert!(m_rej1_b < 64 * 1024 && m_rej1_p < 64 * 1024);

    let (m_rej2, m_rej2_b, m_rej2_p) =
        measure_heap(|| rle_decompress_mask(&rle_cnt, n_pixels, n_pixels + packed_len - 1));
    assert!(matches!(m_rej2, Err(LercError::AllocationLimit { .. })));
    assert!(m_rej2_b < 64 * 1024 && m_rej2_p < 64 * 1024);

    let exact_mask_limit = n_pixels + packed_len;
    let tight_mask_limit = exact_mask_limit + 4096;
    let (m_ok, m_bytes, m_peak) =
        measure_heap(|| rle_decompress_mask(&rle_cnt, n_pixels, tight_mask_limit));
    let mask = m_ok.expect("tight-budget 11586x11586 rle_decompress_mask");
    assert_eq!(mask.len(), n_pixels);
    assert_eq!(mask.capacity(), n_pixels);
    assert!(
        m_peak as usize <= tight_mask_limit && m_bytes as usize <= tight_mask_limit,
        "rle_decompress_mask exceeded max_bytes={tight_mask_limit}: peak={m_peak} total={m_bytes}"
    );
    drop(mask);
    assert_eq!(
        rle_decompress_mask(&rle_cnt, n_pixels, exact_mask_limit)
            .unwrap()
            .len(),
        n_pixels
    );

    // Also check just past the 64 KiB initial Vec capacity boundary (packed_len = 65_537).
    let edge_packed = 65_537usize;
    let edge_pixels = edge_packed * 8;
    let edge_rle = encode_rle_zero_bytes(edge_packed);
    let exact_edge_limit = edge_pixels + edge_packed;
    let tight_edge_limit = exact_edge_limit + 4096;
    let (edge_ok, edge_bytes, edge_peak) =
        measure_heap(|| rle_decompress_mask(&edge_rle, edge_pixels, tight_edge_limit));
    let edge_mask = edge_ok.unwrap();
    assert_eq!(edge_mask.len(), edge_pixels);
    assert_eq!(edge_mask.capacity(), edge_pixels);
    assert!(
        edge_peak as usize <= tight_edge_limit && edge_bytes as usize <= tight_edge_limit,
        "64KiB+1 rle_decompress_mask exceeded max_bytes={tight_edge_limit}: peak={edge_peak} total={edge_bytes}"
    );
    drop(edge_mask);
    assert_eq!(
        rle_decompress_mask(&edge_rle, edge_pixels, exact_edge_limit)
            .unwrap()
            .len(),
        edge_pixels
    );
}
