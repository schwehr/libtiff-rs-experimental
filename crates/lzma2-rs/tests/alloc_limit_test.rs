// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `GlobalAlloc` regression tests verifying bounded peak heap usage for 17 MiB streams (`SAFE-S1T03-R3-002`).

#![allow(unsafe_code, clippy::cast_possible_truncation)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use lzma2_rs::crc64::crc32_ieee;
use lzma2_rs::lzma::LzmaOptions;
use lzma2_rs::lzma2::{Lzma2DecodeOptions, decode_to_vec, encode_to_vec};
use lzma2_rs::xz::{
    BlockHeader, CheckType, FilterConfig, XzDecodeOptions, decompress_with_options,
    encode_stream_footer, encode_stream_header, encode_vli,
};

struct TrackingAlloc;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static MAX_SINGLE_BYTES: AtomicUsize = AtomicUsize::new(0);
static TRACKING: AtomicBool = AtomicBool::new(false);

fn record_peak(live: usize, single: usize) {
    if TRACKING.load(Ordering::Relaxed) {
        PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
        if single > 0 {
            MAX_SINGLE_BYTES.fetch_max(single, Ordering::Relaxed);
        }
    }
}

// SAFETY: Delegates allocation tracking cleanly to the global `System` allocator.
unsafe impl GlobalAlloc for TrackingAlloc {
    // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants; delegates to `System`.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Delegates valid non-zero layout directly to `System::alloc`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            record_peak(live, layout.size());
        }
        ptr
    }

    // SAFETY: Caller upholds `GlobalAlloc::dealloc` pointer and layout invariants.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: Pointer and layout match the allocation returned by `System`.
        unsafe { System.dealloc(ptr, layout) };
    }

    // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout invariants.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Delegates valid non-zero layout directly to `System::alloc_zeroed`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            record_peak(live, layout.size());
        }
        ptr
    }

    // SAFETY: Caller upholds `GlobalAlloc::realloc` pointer, layout, and `new_size` invariants.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: Pointer, old layout, and `new_size` come directly from the allocator caller.
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            let live = if new_size >= layout.size() {
                let delta = new_size - layout.size();
                LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta
            } else {
                let delta = layout.size() - new_size;
                LIVE_BYTES.fetch_sub(delta, Ordering::Relaxed) - delta
            };
            record_peak(live, new_size);
        }
        out
    }
}

#[global_allocator]
static GLOBAL: TrackingAlloc = TrackingAlloc;

fn wrap_lzma2_in_xz(lzma2_payload: &[u8], dict_size: u32, uncomp_len: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(lzma2_payload.len() + 128);
    out.extend_from_slice(&encode_stream_header(CheckType::None));
    let bh = BlockHeader {
        header_size: 12,
        compressed_size: None,
        uncompressed_size: None,
        filters: vec![FilterConfig::Lzma2 { dict_size }],
    }
    .encode_bytes()
    .unwrap();
    out.extend_from_slice(&bh);
    out.extend_from_slice(lzma2_payload);
    while !(out.len() - 12).is_multiple_of(4) {
        out.push(0x00);
    }

    let unpadded = (bh.len() as u64) + (lzma2_payload.len() as u64);
    let mut idx = vec![0x00u8];
    encode_vli(1, &mut idx).unwrap();
    encode_vli(unpadded, &mut idx).unwrap();
    encode_vli(uncomp_len, &mut idx).unwrap();
    while !(idx.len() + 4).is_multiple_of(4) {
        idx.push(0x00);
    }
    let idx_crc = crc32_ieee(0, &idx);
    idx.extend_from_slice(&idx_crc.to_le_bytes());
    let ftr = encode_stream_footer(CheckType::None, idx.len() as u64).unwrap();
    out.extend_from_slice(&idx);
    out.extend_from_slice(&ftr);
    out
}

fn measure_peak<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let baseline = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(baseline, Ordering::SeqCst);
    MAX_SINGLE_BYTES.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let res = f();
    TRACKING.store(false, Ordering::SeqCst);
    let peak_delta = PEAK_BYTES.load(Ordering::SeqCst).saturating_sub(baseline);
    let max_single = MAX_SINGLE_BYTES.load(Ordering::SeqCst);
    (res, peak_delta, max_single)
}

#[test]
fn test_safe_s1t03_r3_002_17mib_bounded_peak_alloc() {
    const SIZE_17_MIB: usize = 17 * 1024 * 1024;
    const CAP: usize = SIZE_17_MIB + 4096;
    const CHUNK_64K: usize = 65_536;
    const MAX_PEAK_ALLOWED: usize = CAP + 1024 * 1024;

    // 1. 17 MiB uncompressed LZMA2/XZ stream (`272 * 64 KiB` chunks).
    let mut lzma2_uncomp = Vec::with_capacity(272 * (3 + CHUNK_64K) + 1);
    for idx in 0..272usize {
        lzma2_uncomp.push(if idx == 0 { 0x01 } else { 0x02 });
        lzma2_uncomp.extend_from_slice(&0xFFFFu16.to_be_bytes());
        lzma2_uncomp.extend(core::iter::repeat_n((idx & 0xFF) as u8, CHUNK_64K));
    }
    lzma2_uncomp.push(0x00);
    let xz_uncomp = wrap_lzma2_in_xz(&lzma2_uncomp, 4096, SIZE_17_MIB as u64);

    let (dec_u, peak_u, single_u) = measure_peak(|| {
        decompress_with_options(
            &xz_uncomp,
            &XzDecodeOptions {
                max_output_size: Some(CAP),
                ..XzDecodeOptions::default()
            },
        )
        .unwrap()
    });
    assert_eq!(dec_u.len(), SIZE_17_MIB);
    assert_eq!(dec_u[CHUNK_64K], 1);
    assert!(single_u <= CAP, "single_u={single_u} exceeded CAP={CAP}");
    assert!(
        peak_u <= MAX_PEAK_ALLOWED,
        "peak_u={peak_u} exceeded {MAX_PEAK_ALLOWED}"
    );
    drop(dec_u);

    let (dec_lu, peak_lu, single_lu) = measure_peak(|| {
        decode_to_vec(
            4096,
            &lzma2_uncomp,
            &Lzma2DecodeOptions {
                max_dict_size: 4096,
                max_output_size: Some(CAP),
            },
        )
        .unwrap()
    });
    assert_eq!(dec_lu.len(), SIZE_17_MIB);
    assert!(single_lu <= CAP, "single_lu={single_lu} exceeded CAP={CAP}");
    assert!(
        peak_lu <= MAX_PEAK_ALLOWED,
        "peak_lu={peak_lu} exceeded {MAX_PEAK_ALLOWED}"
    );
    drop(dec_lu);
    drop(xz_uncomp);
    drop(lzma2_uncomp);

    // 2. 17 MiB compressed XZ stream without declared uncompressed_size (`init_cap` < 4 MiB -> grow -> CAP).
    let opts_p0 = LzmaOptions::from_preset(0).unwrap();
    let mut raw_comp_in = Vec::with_capacity(SIZE_17_MIB);
    for i in 0..SIZE_17_MIB {
        raw_comp_in.push(((i % 251) ^ ((i >> 11) & 0x3F)) as u8);
    }
    let lzma2_comp = encode_to_vec(&raw_comp_in, opts_p0).unwrap();
    let xz_comp = wrap_lzma2_in_xz(&lzma2_comp, opts_p0.dict_size, SIZE_17_MIB as u64);
    drop(lzma2_comp);

    let (dec_c, peak_c, single_c) = measure_peak(|| {
        decompress_with_options(
            &xz_comp,
            &XzDecodeOptions {
                max_output_size: Some(CAP),
                ..XzDecodeOptions::default()
            },
        )
        .unwrap()
    });
    assert_eq!(dec_c, raw_comp_in);
    assert!(single_c <= CAP, "single_c={single_c} exceeded CAP={CAP}");
    assert!(
        peak_c <= MAX_PEAK_ALLOWED,
        "peak_c={peak_c} exceeded {MAX_PEAK_ALLOWED}"
    );
    drop(dec_c);
    drop(xz_comp);
    drop(raw_comp_in);

    // 3. 17 MiB mixed uncompressed (`0x01`/`0x02`) + compressed (`0xC0`) stream (`dict_size = 128 KiB`).
    let pat_64k: Vec<u8> = b"0123456789ABCDEF".repeat(CHUNK_64K / 16);
    let mut c64 = encode_to_vec(&pat_64k, opts_p0).unwrap();
    assert_eq!(c64[0] & 0xE0, 0xE0);
    assert_eq!(c64.pop(), Some(0x00));
    c64[0] = (c64[0] & 0x1F) | 0xC0;

    let mut lzma2_mixed = Vec::with_capacity(136 * (3 + CHUNK_64K + c64.len()) + 1);
    for idx in 0..136usize {
        lzma2_mixed.push(if idx == 0 { 0x01 } else { 0x02 });
        lzma2_mixed.extend_from_slice(&0xFFFFu16.to_be_bytes());
        lzma2_mixed.extend(core::iter::repeat_n((idx & 0x1F) as u8, CHUNK_64K));
        lzma2_mixed.extend_from_slice(&c64);
    }
    lzma2_mixed.push(0x00);
    let xz_mixed = wrap_lzma2_in_xz(&lzma2_mixed, opts_p0.dict_size, SIZE_17_MIB as u64);
    drop(lzma2_mixed);

    let (dec_m, peak_m, single_m) = measure_peak(|| {
        decompress_with_options(
            &xz_mixed,
            &XzDecodeOptions {
                max_output_size: Some(CAP),
                ..XzDecodeOptions::default()
            },
        )
        .unwrap()
    });
    assert_eq!(dec_m.len(), SIZE_17_MIB);
    assert_eq!(&dec_m[CHUNK_64K..2 * CHUNK_64K], pat_64k.as_slice());
    assert!(single_m <= CAP, "single_m={single_m} exceeded CAP={CAP}");
    assert!(
        peak_m <= MAX_PEAK_ALLOWED,
        "peak_m={peak_m} exceeded {MAX_PEAK_ALLOWED}"
    );
}
