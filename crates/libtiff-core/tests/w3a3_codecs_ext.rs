// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for Wave 3A codec memory caps, OJPEG JIF reconstruction,
//! tracked `JPEGTables` updates, and `jpeg-rs` bounded output growth.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use jpeg_rs::{
    ColorSpace, EncodeConfig, EncodeWorkspace, EncodingMode, Subsampling, TablesMode,
    decode as jpeg_decode, encode_raw_planar_u8, encode_u8, encode_u16,
    encode_with_tables_workspace_u8_into, parse_tables_stream,
};
use libtiff_core::{
    AllocTracker, BasicCodecAdapter, Codec, CodecOptionValue, CodecParams, DumpModeCodec,
    FillOrder, JbigCodec, JpegCodec, LercCodec, MemIo, OjpegCodec, OpenOptions, Photometric,
    RasterCodec, SampleFormat, TagValue, TiffError, TiffFile, WebpCodec, compression,
    prepare_ojpeg_from_file, tag_ids,
};

struct PeakAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_LIVE: Cell<usize> = const { Cell::new(0) };
    static THREAD_PEAK: Cell<usize> = const { Cell::new(0) };
    static OOM_TRIGGER: Cell<usize> = const { Cell::new(0) };
    static OOM_HIT: Cell<bool> = const { Cell::new(false) };
}

fn record_alloc(size: usize) {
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
}

fn record_dealloc(size: usize) {
    if THREAD_LIVE
        .try_with(|live_cell| {
            live_cell.set(live_cell.get().saturating_sub(size));
        })
        .is_ok()
    {}
}

fn is_tracking() -> bool {
    TRACK_ACTIVE.try_with(Cell::get).unwrap_or(false)
}

fn should_inject_oom(size: usize) -> bool {
    OOM_TRIGGER
        .try_with(|trig| {
            let min = trig.get();
            if min != 0 && size >= min {
                OOM_HIT.try_with(|h| !h.replace(true)).unwrap_or(false)
            } else {
                false
            }
        })
        .unwrap_or(false)
}

unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_inject_oom(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: Delegates directly to `System` allocator with identical `layout`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && is_tracking() {
            record_alloc(layout.size());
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
        if should_inject_oom(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: Delegates directly to `System` allocator with identical `layout`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() && is_tracking() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_inject_oom(new_size) {
            return std::ptr::null_mut();
        }
        // SAFETY: `ptr` was allocated by `System` with `layout`; delegates directly.
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() && is_tracking() {
            if new_size >= layout.size() {
                record_alloc(new_size - layout.size());
            } else {
                record_dealloc(layout.size() - new_size);
            }
        }
        out
    }
}

#[global_allocator]
static GLOBAL: PeakAlloc = PeakAlloc;

fn measure_peak<R>(f: impl FnOnce() -> R) -> (R, usize) {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            TRACK_ACTIVE.with(|a| a.set(false));
        }
    }
    THREAD_LIVE.with(|l| l.set(0));
    THREAD_PEAK.with(|p| p.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let _reset = ResetGuard;
    let res = f();
    let peak = THREAD_PEAK.with(Cell::get);
    (res, peak)
}

fn with_oom_injection<R>(min_size: usize, f: impl FnOnce() -> R) -> (R, bool) {
    struct OomResetGuard;
    impl Drop for OomResetGuard {
        fn drop(&mut self) {
            OOM_TRIGGER.with(|t| t.set(0));
        }
    }
    OOM_HIT.with(|h| h.set(false));
    OOM_TRIGGER.with(|t| t.set(min_size));
    let _reset = OomResetGuard;
    let res = f();
    let triggered = OOM_HIT.with(Cell::get);
    (res, triggered)
}

fn prng_bytes(seed: u32, len: usize) -> Vec<u8> {
    let mut x = if seed == 0 { 0x9E37_79B9 } else { seed };
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out.push((x >> 24) as u8);
    }
    out
}

fn capped_options(single: u64, cumulated: u64) -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(single),
        max_cumulated_mem_alloc: Some(cumulated),
        ..OpenOptions::default()
    }
}

fn capped_params(
    comp: u16,
    w: u32,
    h: u32,
    bps: u16,
    spp: u16,
    single: u64,
    cumulated: u64,
) -> CodecParams {
    let mut p = CodecParams::for_strip(comp, w, h, bps, spp).unwrap();
    let opts = capped_options(single, cumulated);
    p.open_options = opts.clone();
    p.alloc_tracker = Some(Arc::new(AllocTracker::new(&opts)));
    p
}

fn assert_alloc_limit<T: std::fmt::Debug>(res: libtiff_core::Result<T>) {
    match res {
        Err(TiffError::AllocationLimitExceeded { .. }) => {}
        other => panic!("expected AllocationLimitExceeded, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 1. S1-T19-W3R2-001: WebP lossy RGBA alpha-compression workspace accounting
// ---------------------------------------------------------------------------

#[test]
fn webp_lossy_rgba_alpha_workspace_bounded_under_256kib() {
    let input = prng_bytes(0x5745_4250, 64 * 64 * 4);
    let cap = 256 * 1024;
    let mut params = capped_params(compression::WEBP, 64, 64, 8, 4, cap as u64, cap as u64);
    params.photometric = Photometric::Rgb;
    let mut codec = WebpCodec::new();
    codec
        .set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::U32(0))
        .unwrap();
    codec
        .set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::U32(5))
        .unwrap();

    let (res, peak) = measure_peak(|| {
        let mut out = Vec::new();
        codec.setup_encode(&params)?;
        codec.pre_encode(&params, 0)?;
        codec.encode_strip_or_tile(&params, &input, &mut out)?;
        codec.post_encode(&params, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    assert_alloc_limit(res);
    assert!(
        peak <= cap,
        "WebP 64x64 lossy RGBA peak {peak} exceeded {cap}"
    );
}

#[test]
fn webp_lossy_and_lossless_small_under_budget_roundtrip() {
    // 16x16 (`pixels = 256 < 1024`) exercises the small-image `alph_hash4 == 0` branch.
    let small_rgba = prng_bytes(0x1616_0404, 16 * 16 * 4);
    let cap_small = 256 * 1024;
    let mut p_small = capped_params(
        compression::WEBP,
        16,
        16,
        8,
        4,
        cap_small as u64,
        cap_small as u64,
    );
    p_small.photometric = Photometric::Rgb;
    let mut codec = WebpCodec::new();
    codec
        .set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::U32(0))
        .unwrap();
    let (enc_small, peak_small) = measure_peak(|| {
        let mut out = Vec::new();
        codec.setup_encode(&p_small)?;
        codec.pre_encode(&p_small, 0)?;
        codec.encode_strip_or_tile(&p_small, &small_rgba, &mut out)?;
        codec.post_encode(&p_small, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    let encoded_small = enc_small.unwrap();
    assert!(!encoded_small.is_empty());
    assert!(
        peak_small <= cap_small,
        "16x16 peak {peak_small} > {cap_small}"
    );

    // 64x64 lossy RGBA under sufficient 3 MiB budget succeeds cleanly.
    let rgba64 = prng_bytes(0x6464_0404, 64 * 64 * 4);
    let cap_large = 3 * 1024 * 1024;
    let mut p_large = capped_params(
        compression::WEBP,
        64,
        64,
        8,
        4,
        cap_large as u64,
        cap_large as u64,
    );
    p_large.photometric = Photometric::Rgb;
    let (enc_64, peak_64) = measure_peak(|| {
        let mut out = Vec::new();
        codec.setup_encode(&p_large)?;
        codec.pre_encode(&p_large, 0)?;
        codec.encode_strip_or_tile(&p_large, &rgba64, &mut out)?;
        codec.post_encode(&p_large, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    let enc_64 = enc_64.unwrap();
    assert!(peak_64 <= cap_large, "64x64 peak {peak_64} > {cap_large}");
    let mut dec_64 = vec![0u8; rgba64.len()];
    codec.setup_decode(&p_large).unwrap();
    codec.pre_decode(&p_large, 0).unwrap();
    assert_eq!(
        codec
            .decode_strip_or_tile(&p_large, &enc_64, &mut dec_64)
            .unwrap(),
        dec_64.len()
    );

    // 64x64 lossy RGB (ch=3) and lossless RGBA paths under cap.
    let rgb64 = prng_bytes(0x6464_0303, 64 * 64 * 3);
    let mut p_rgb = capped_params(
        compression::WEBP,
        64,
        64,
        8,
        3,
        cap_large as u64,
        cap_large as u64,
    );
    p_rgb.photometric = Photometric::Rgb;
    let mut out_rgb = Vec::new();
    codec.setup_encode(&p_rgb).unwrap();
    codec.pre_encode(&p_rgb, 0).unwrap();
    codec
        .encode_strip_or_tile(&p_rgb, &rgb64, &mut out_rgb)
        .unwrap();
    assert!(!out_rgb.is_empty());

    codec
        .set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::U32(1))
        .unwrap();
    let mut out_ll = Vec::new();
    codec.setup_encode(&p_large).unwrap();
    codec.pre_encode(&p_large, 0).unwrap();
    codec
        .encode_strip_or_tile(&p_large, &rgba64, &mut out_ll)
        .unwrap();
    assert!(!out_ll.is_empty());
}

// ---------------------------------------------------------------------------
// 2. S1-T19-W3R2-002: JPEG subsampling sizing, lossless workspace & capped out
// ---------------------------------------------------------------------------

#[test]
fn jpeg_512x512_noise_repros_stay_within_memory_caps() {
    let rgb = prng_bytes(0x4A50_4547, 512 * 512 * 3);

    // Repro 1: q=100 under 1 MiB -> rejected cleanly, heap peak <= 1 MiB.
    let cap_1m = 1024 * 1024;
    let mut p1 = capped_params(
        compression::JPEG,
        512,
        512,
        8,
        3,
        cap_1m as u64,
        cap_1m as u64,
    );
    p1.photometric = Photometric::Rgb;
    let mut c1 = JpegCodec::new();
    c1.set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::U32(100))
        .unwrap();
    let (res1, peak1) = measure_peak(|| {
        let mut out = Vec::new();
        c1.setup_encode(&p1)?;
        c1.pre_encode(&p1, 0)?;
        c1.encode_strip_or_tile(&p1, &rgb, &mut out)?;
        c1.post_encode(&p1, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    assert_alloc_limit(res1);
    assert!(peak1 <= cap_1m, "q=100 peak {peak1} > {cap_1m}");

    // Repro 2: q=89 under 512 KiB (hits `max_output_bytes` mid-stream) & under 1 MiB (succeeds).
    let cap_tight_89 = 512 * 1024;
    let mut p2_tight = capped_params(
        compression::JPEG,
        512,
        512,
        8,
        3,
        cap_tight_89 as u64,
        cap_tight_89 as u64,
    );
    p2_tight.photometric = Photometric::Rgb;
    let mut c2 = JpegCodec::new();
    c2.set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::U32(89))
        .unwrap();
    let (res2_tight, peak2_tight) = measure_peak(|| {
        let mut out = Vec::new();
        c2.setup_encode(&p2_tight)?;
        c2.pre_encode(&p2_tight, 0)?;
        c2.encode_strip_or_tile(&p2_tight, &rgb, &mut out)?;
        c2.post_encode(&p2_tight, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    assert_alloc_limit(res2_tight);
    assert!(
        peak2_tight <= cap_tight_89,
        "q=89 tight peak {peak2_tight} > {cap_tight_89}"
    );

    let (res2_ok, peak2_ok) = measure_peak(|| {
        let mut out = Vec::new();
        c2.setup_encode(&p1)?;
        c2.pre_encode(&p1, 0)?;
        c2.encode_strip_or_tile(&p1, &rgb, &mut out)?;
        c2.post_encode(&p1, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    let enc_89 = res2_ok.unwrap();
    assert!(!enc_89.is_empty());
    assert!(peak2_ok <= cap_1m, "q=89 ok peak {peak2_ok} > {cap_1m}");

    // Repro 3: 8-bit JPEGPROC_LOSSLESS under 1.65 MB succeeds with peak <= 1.65 MB.
    let cap_ll = 1_650_000usize;
    let mut p3 = capped_params(
        compression::JPEG,
        512,
        512,
        8,
        3,
        cap_ll as u64,
        cap_ll as u64,
    );
    p3.photometric = Photometric::Rgb;
    let mut c3 = JpegCodec::new();
    c3.set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(14))
        .unwrap();
    let (res3, peak3) = measure_peak(|| {
        let mut out = Vec::new();
        c3.setup_encode(&p3)?;
        c3.pre_encode(&p3, 0)?;
        c3.encode_strip_or_tile(&p3, &rgb, &mut out)?;
        c3.post_encode(&p3, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    let enc_ll = res3.unwrap();
    assert!(peak3 <= cap_ll, "lossless peak {peak3} > {cap_ll}");

    let mut dec_ll = vec![0u8; rgb.len()];
    let mut p3_dec = CodecParams::for_strip(compression::JPEG, 512, 512, 8, 3).unwrap();
    p3_dec.photometric = Photometric::Rgb;
    let mut c3_dec = JpegCodec::new();
    for (tag, val) in c3.take_post_encode_tags() {
        match val {
            TagValue::Bytes(bytes) | TagValue::Undefined(bytes) => {
                assert!(
                    c3_dec
                        .set_option(tag, &CodecOptionValue::Bytes(bytes))
                        .unwrap()
                );
            }
            other => panic!("unexpected post-encode tag value for {tag}: {other:?}"),
        }
    }
    c3_dec.setup_decode(&p3_dec).unwrap();
    c3_dec.pre_decode(&p3_dec, 0).unwrap();
    assert_eq!(
        c3_dec
            .decode_strip_or_tile(&p3_dec, &enc_ll, &mut dec_ll)
            .unwrap(),
        rgb.len()
    );
    assert_eq!(dec_ll, rgb);

    // Lossless two-pass (`JPEGTABLESMODE = 0` keeps optimize_huffman=true): verify both
    // `1.65 MB` cap (`<= 1.0x` whether Ok or Err) and tight `512 KiB` cap.
    c3.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    let (res3_opt, peak3_opt) = measure_peak(|| {
        let mut out = Vec::new();
        c3.setup_encode(&p3)?;
        c3.pre_encode(&p3, 0)?;
        c3.encode_strip_or_tile(&p3, &rgb, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    let enc_opt = res3_opt.unwrap();
    assert!(!enc_opt.is_empty());
    assert!(
        peak3_opt <= cap_ll,
        "lossless two-pass 1.65 MB peak {peak3_opt} > {cap_ll}"
    );

    let cap_ll_tight = 512 * 1024;
    let mut p3_tight = capped_params(
        compression::JPEG,
        512,
        512,
        8,
        3,
        cap_ll_tight as u64,
        cap_ll_tight as u64,
    );
    p3_tight.photometric = Photometric::Rgb;
    c3.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    let (res3_tight, peak3_tight) = measure_peak(|| {
        let mut out = Vec::new();
        c3.setup_encode(&p3_tight)?;
        c3.pre_encode(&p3_tight, 0)?;
        c3.encode_strip_or_tile(&p3_tight, &rgb, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    assert_alloc_limit(res3_tight);
    assert!(
        peak3_tight <= cap_ll_tight,
        "lossless tight peak {peak3_tight} > {cap_ll_tight}"
    );
}

#[test]
fn jpeg_subsampling_hv_all_variants_and_lossless_slow_4ch() {
    let rgb = prng_bytes(0x5355_4253, 32 * 32 * 3);
    for ss in [[1u16, 1], [2, 1], [2, 2], [1, 2], [4, 1], [4, 2]] {
        let mut p = capped_params(compression::JPEG, 32, 32, 8, 3, 512 * 1024, 512 * 1024);
        p.photometric = Photometric::YCbCr;
        let mut codec = JpegCodec::new();
        codec
            .set_option(tag_ids::JPEGCOLORMODE, &CodecOptionValue::U32(1))
            .unwrap();
        let packed_ss = (u32::from(ss[0]) << 16) | u32::from(ss[1]);
        codec
            .set_option(tag_ids::YCBCRSUBSAMPLING, &CodecOptionValue::U32(packed_ss))
            .unwrap();
        let mut out = Vec::new();
        codec.setup_encode(&p).unwrap();
        codec.pre_encode(&p, 0).unwrap();
        codec.encode_strip_or_tile(&p, &rgb, &mut out).unwrap();
        assert!(!out.is_empty());
    }

    // 4-channel CMYK lossless hits the non-1x1/non-1|3 `sample_count * 4 + 4096` branch.
    let cmyk = prng_bytes(0x434D_594B, 32 * 32 * 4);
    let mut p_cmyk = capped_params(
        compression::JPEG,
        32,
        32,
        8,
        4,
        2 * 1024 * 1024,
        2 * 1024 * 1024,
    );
    p_cmyk.photometric = Photometric::Separated;
    let mut c = JpegCodec::new();
    c.set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(14))
        .unwrap();
    let mut out_cmyk = Vec::new();
    c.setup_encode(&p_cmyk).unwrap();
    c.pre_encode(&p_cmyk, 0).unwrap();
    c.encode_strip_or_tile(&p_cmyk, &cmyk, &mut out_cmyk)
        .unwrap();
    assert!(!out_cmyk.is_empty());
}

// ---------------------------------------------------------------------------
// 3. S1-T19-W3R2-003: JBIG & LERC pre-call workspace reservations
// ---------------------------------------------------------------------------

#[test]
fn jbig_2048x2048_encode_and_msb2lsb_decode_caps_stay_within_1x() {
    let row_bytes = 2048 / 8;
    let raw = vec![0xAAu8; row_bytes * 2048];
    let cap_enc = 4096usize;
    let p_enc = capped_params(
        compression::JBIG,
        2048,
        2048,
        1,
        1,
        cap_enc as u64,
        cap_enc as u64,
    );
    let mut codec = JbigCodec::new();
    let (res_enc, peak_enc) = measure_peak(|| {
        let mut out = Vec::new();
        codec.setup_encode(&p_enc)?;
        codec.pre_encode(&p_enc, 0)?;
        codec.encode_strip_or_tile(&p_enc, &raw, &mut out)?;
        Ok::<Vec<u8>, TiffError>(out)
    });
    assert_alloc_limit(res_enc);
    assert!(
        peak_enc <= cap_enc,
        "JBIG encode peak {peak_enc} > {cap_enc}"
    );

    // Encode uncapped to produce a valid 2048x2048 T.85 strip for Msb2Lsb decode test.
    let p_un = CodecParams::for_strip(compression::JBIG, 2048, 2048, 1, 1).unwrap();
    let mut compressed = Vec::new();
    codec.setup_encode(&p_un).unwrap();
    codec.pre_encode(&p_un, 0).unwrap();
    codec
        .encode_strip_or_tile(&p_un, &raw, &mut compressed)
        .unwrap();

    // Decode 2048x2048 Msb2Lsb under 700 KiB cap:
    // 1) Standalone call (`alloc_tracker = Some`, used = 0): fits and keeps heap peak <= 700 KiB.
    let cap_dec = 700 * 1024;
    let mut p_dec = capped_params(
        compression::JBIG,
        2048,
        2048,
        1,
        1,
        cap_dec as u64,
        cap_dec as u64,
    );
    p_dec.fill_order = FillOrder::Msb2Lsb;
    let mut dec_out = vec![0u8; row_bytes * 2048];
    let (res_dec, peak_dec) = measure_peak(|| {
        codec.setup_decode(&p_dec)?;
        codec.pre_decode(&p_dec, 0)?;
        codec.decode_strip_or_tile(&p_dec, &compressed, &mut dec_out)
    });
    assert_eq!(res_dec.unwrap(), row_bytes * 2048);
    assert!(
        peak_dec <= cap_dec,
        "JBIG decode peak {peak_dec} > {cap_dec}"
    );

    // 2) TiffFile-style (`alloc_tracker = Some` already holding 512 KiB strip output buffer)
    //    rejects cleanly under 700 KiB cap because `dec_ws` (~514 KiB) exceeds remaining budget.
    let tracker_700 = Arc::clone(p_dec.alloc_tracker.as_ref().unwrap());
    let mut caller_buf_res = libtiff_core::OwnedAllocReservation::zero(tracker_700);
    caller_buf_res.resize((row_bytes * 2048) as u64).unwrap();
    let (res_dec_tf, peak_dec_tf) = measure_peak(|| {
        codec.setup_decode(&p_dec)?;
        codec.pre_decode(&p_dec, 0)?;
        codec.decode_strip_or_tile(&p_dec, &compressed, &mut dec_out)
    });
    assert_alloc_limit(res_dec_tf);
    assert!(
        peak_dec_tf <= cap_dec,
        "JBIG TiffFile-style decode peak {peak_dec_tf} > {cap_dec}"
    );
    drop(caller_buf_res);

    // 3) Same 700 KiB cap WITHOUT external `alloc_tracker` (`None` path reserves `output` + `dec_ws`).
    let mut p_dec_no_ext = p_un.clone();
    p_dec_no_ext.fill_order = FillOrder::Msb2Lsb;
    p_dec_no_ext.open_options = capped_options(cap_dec as u64, cap_dec as u64);
    assert_alloc_limit(codec.decode_strip_or_tile(&p_dec_no_ext, &compressed, &mut dec_out));

    // Tight encode budget on small strip fails cleanly (`g_qm` + `g_cx` fit only or `g_enc` fails).
    let small = prng_bytes(0x4A42_4947, 16 * 128);
    let p_small_tight = capped_params(compression::JBIG, 128, 128, 1, 1, 2600, 2600);
    let mut dummy = Vec::new();
    assert_alloc_limit(codec.encode_strip_or_tile(&p_small_tight, &small, &mut dummy));

    // Valid capped roundtrips for both `Lsb2Msb` and `Msb2Lsb` (`128x128` under `128 KiB`).
    for fill in [FillOrder::Lsb2Msb, FillOrder::Msb2Lsb] {
        let mut p_ok = capped_params(compression::JBIG, 128, 128, 1, 1, 128 * 1024, 128 * 1024);
        p_ok.fill_order = fill;
        let (enc_ok, peak_ok) = measure_peak(|| {
            let mut out = Vec::new();
            codec.setup_encode(&p_ok)?;
            codec.pre_encode(&p_ok, 0)?;
            codec.encode_strip_or_tile(&p_ok, &small, &mut out)?;
            Ok::<Vec<u8>, TiffError>(out)
        });
        let enc_bytes = enc_ok.unwrap();
        assert!(peak_ok <= 128 * 1024);

        let mut rt = vec![0u8; small.len()];
        let (dec_ok, peak_d) = measure_peak(|| {
            codec.setup_decode(&p_ok)?;
            codec.pre_decode(&p_ok, 0)?;
            codec.decode_strip_or_tile(&p_ok, &enc_bytes, &mut rt)
        });
        assert_eq!(dec_ok.unwrap(), small.len());
        assert!(peak_d <= 128 * 1024);
        assert_eq!(rt, small);

        // Uncapped decode exercises `tracker.is_capped() == false` in `decode_strip_or_tile`.
        let mut p_dec_uncapped = CodecParams::for_strip(compression::JBIG, 128, 128, 1, 1).unwrap();
        p_dec_uncapped.fill_order = fill;
        let mut rt_un = vec![0u8; small.len()];
        codec.setup_decode(&p_dec_uncapped).unwrap();
        codec.pre_decode(&p_dec_uncapped, 0).unwrap();
        assert_eq!(
            codec
                .decode_strip_or_tile(&p_dec_uncapped, &enc_bytes, &mut rt_un)
                .unwrap(),
            small.len()
        );
        assert_eq!(rt_un, small);
    }
}

#[test]
fn lerc_512x512_u8_none_deflate_zstd_and_i8_decode_caps() {
    let u8_img = prng_bytes(0x4C45_5243, 512 * 512);
    let cap_300k = 300 * 1024;

    for (add_comp, label) in [(0u32, "None"), (1u32, "Deflate"), (2u32, "Zstd")] {
        let mut codec = LercCodec::new();
        codec
            .set_option(
                tag_ids::LERC_ADD_COMPRESSION,
                &CodecOptionValue::U32(add_comp),
            )
            .unwrap();
        let params = capped_params(
            compression::LERC,
            512,
            512,
            8,
            1,
            cap_300k as u64,
            cap_300k as u64,
        );
        let (res, peak) = measure_peak(|| {
            let mut out = Vec::new();
            codec.setup_encode(&params)?;
            codec.pre_encode(&params, 0)?;
            codec.encode_strip_or_tile(&params, &u8_img, &mut out)?;
            Ok::<Vec<u8>, TiffError>(out)
        });
        assert_alloc_limit(res);
        assert!(
            peak <= cap_300k,
            "LERC {label} peak {peak} exceeded {cap_300k}"
        );
    }

    // Exercise `LERC_MAXZERROR > 0.5` (`g_8bit == 0` branch) + Zstd/Deflate/None roundtrips.
    let cap_large = 2u64 * 1024 * 1024;
    for (add_comp, max_z) in [(0u32, 0.0f64), (1u32, 1.0f64), (2u32, 0.0f64)] {
        let mut codec = LercCodec::new();
        codec
            .set_option(
                tag_ids::LERC_ADD_COMPRESSION,
                &CodecOptionValue::U32(add_comp),
            )
            .unwrap();
        codec
            .set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(max_z))
            .unwrap();
        let params = capped_params(compression::LERC, 64, 64, 8, 1, cap_large, cap_large);
        let small = &u8_img[..64 * 64];
        let mut out = Vec::new();
        codec.setup_encode(&params).unwrap();
        codec.pre_encode(&params, 0).unwrap();
        codec
            .encode_strip_or_tile(&params, small, &mut out)
            .unwrap();

        let mut dec = vec![0u8; small.len()];
        codec.setup_decode(&params).unwrap();
        codec.pre_decode(&params, 0).unwrap();
        assert_eq!(
            codec.decode_strip_or_tile(&params, &out, &mut dec).unwrap(),
            dec.len()
        );
    }

    // Exercise `DataType::Char` (`i8`) `tmp_u8` reservation during `decode_samples`:
    let i8_samples: Vec<u8> = (0u32..(64 * 64))
        .map(|i| u8::try_from(i % 100).unwrap())
        .collect();
    let mut p_i8 = CodecParams::for_strip(compression::LERC, 64, 64, 8, 1).unwrap();
    p_i8.sample_format = SampleFormat::Int;
    let mut codec_i8 = LercCodec::new();
    let mut enc_i8 = Vec::new();
    codec_i8.setup_encode(&p_i8).unwrap();
    codec_i8.pre_encode(&p_i8, 0).unwrap();
    codec_i8
        .encode_strip_or_tile(&p_i8, &i8_samples, &mut enc_i8)
        .unwrap();

    let mut p_i8_tight = capped_params(compression::LERC, 64, 64, 8, 1, 2048, 2048);
    p_i8_tight.sample_format = SampleFormat::Int;
    let mut dec_i8 = vec![0u8; 64 * 64];
    codec_i8.setup_decode(&p_i8_tight).unwrap();
    codec_i8.pre_decode(&p_i8_tight, 0).unwrap();
    assert_alloc_limit(codec_i8.decode_strip_or_tile(&p_i8_tight, &enc_i8, &mut dec_i8));

    let mut p_i8_ok = capped_params(compression::LERC, 64, 64, 8, 1, 256 * 1024, 256 * 1024);
    p_i8_ok.sample_format = SampleFormat::Int;
    codec_i8.setup_decode(&p_i8_ok).unwrap();
    codec_i8.pre_decode(&p_i8_ok, 0).unwrap();
    assert_eq!(
        codec_i8
            .decode_strip_or_tile(&p_i8_ok, &enc_i8, &mut dec_i8)
            .unwrap(),
        dec_i8.len()
    );
    assert_eq!(dec_i8, i8_samples);
}

// ---------------------------------------------------------------------------
// 4. S1-T10: OJPEG JIF-only single-strip reconstruction & TiffFile prep
// ---------------------------------------------------------------------------

fn encode_baseline_jpeg_gray(w: u32, h: u32, pixels: &[u8], strip_eoi: bool) -> Vec<u8> {
    let cfg = EncodeConfig::new(w, h, ColorSpace::Grayscale).with_quality(85);
    let mut j = encode_u8(pixels, &cfg).unwrap();
    if strip_eoi && j.ends_with(&[0xFF, 0xD9]) {
        j.truncate(j.len() - 2);
    }
    j
}

fn build_jif_only_classic_tiff(jif: &[u8], w: u32, h: u32) -> Vec<u8> {
    // Classic LE TIFF header (8 bytes) -> IFD at offset 8 -> JIF payload appended after IFD.
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II*\0");
    tiff.extend_from_slice(&8u32.to_le_bytes());

    let entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, w),                             // IMAGEWIDTH (LONG)
        (257, 4, 1, h),                             // IMAGELENGTH (LONG)
        (258, 3, 1, 8),                             // BITSPERSAMPLE (SHORT)
        (259, 3, 1, u32::from(compression::OJPEG)), // COMPRESSION = 6
        (262, 3, 1, u32::from(Photometric::MinIsBlack as u16)),
        (277, 3, 1, 1),                                 // SAMPLESPERPIXEL
        (278, 4, 1, h),                                 // ROWSPERSTRIP
        (512, 3, 1, 1),                                 // JPEGPROC = Baseline
        (513, 4, 1, 0),                                 // JPEGIFOFFSET (patched below)
        (514, 4, 1, u32::try_from(jif.len()).unwrap()), // JPEGIFBYTECOUNT
    ];

    let jif_offset = u32::try_from(8 + 2 + entries.len() * 12 + 4).unwrap();
    tiff.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for (tag, typ, count, val) in entries {
        let patched_val = if tag == 513 { jif_offset } else { val };
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&typ.to_le_bytes());
        tiff.extend_from_slice(&count.to_le_bytes());
        tiff.extend_from_slice(&patched_val.to_le_bytes());
    }
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD
    tiff.extend_from_slice(jif);
    tiff
}

#[test]
fn ojpeg_jif_only_reconstruct_decode_and_prepare_from_file() {
    let gray = prng_bytes(0x4F4A_4946, 16 * 16);
    let jif_with_eoi = encode_baseline_jpeg_gray(16, 16, &gray, false);
    let jif_no_eoi = encode_baseline_jpeg_gray(16, 16, &gray, true);

    let mut params = capped_params(compression::OJPEG, 16, 16, 8, 1, 512 * 1024, 512 * 1024);
    params.photometric = Photometric::MinIsBlack;
    params.open_options.max_compression_ratio = Some(10.0);

    // 1. Direct `set_jif_stream` with EOI + empty strip input + ratio budget.
    let mut codec = OjpegCodec::new();
    codec.set_jif_stream(jif_with_eoi.clone());
    let stream1 = codec.reconstruct_jpeg_stream(&params, &[], 16).unwrap();
    assert_eq!(stream1, jif_with_eoi);
    let mut dec1 = vec![0u8; gray.len()];
    codec.setup_decode(&params).unwrap();
    codec.pre_decode(&params, 0).unwrap();
    assert_eq!(
        codec.decode_strip_or_tile(&params, &[], &mut dec1).unwrap(),
        gray.len()
    );

    // 2. JIF without trailing EOI -> `append_eoi_if_missing` adds `0xFF 0xD9`.
    let mut codec_no_eoi = OjpegCodec::new();
    codec_no_eoi.set_jif_stream(jif_no_eoi.clone());
    let stream2 = codec_no_eoi
        .reconstruct_jpeg_stream(&params, &[], 16)
        .unwrap();
    assert_eq!(stream2, jif_with_eoi);

    // 3. Error branches for empty strip + JIF-only validation:
    // 3a. None or empty JIF stream -> `Err("empty OJPEG strip payload")`.
    let empty_codec = OjpegCodec::new();
    assert!(
        empty_codec
            .reconstruct_jpeg_stream(&params, &[], 16)
            .is_err()
    );
    let mut blank_jif = OjpegCodec::new();
    blank_jif.set_jif_stream(Vec::new());
    assert!(blank_jif.reconstruct_jpeg_stream(&params, &[], 16).is_err());

    // 3b. `jpeg_if_byte_count` mismatch -> Err.
    let mut mismatch_codec = OjpegCodec::new();
    mismatch_codec.set_jif_stream(jif_with_eoi.clone());
    mismatch_codec
        .set_option(
            tag_ids::JPEGIFBYTECOUNT,
            &CodecOptionValue::U64(u64::try_from(jif_with_eoi.len() + 4).unwrap()),
        )
        .unwrap();
    assert!(
        mismatch_codec
            .reconstruct_jpeg_stream(&params, &[], 16)
            .is_err()
    );

    // 3c. Corrupt truncated markers in JIF (`0xFF 0xDB 0x00 0x10` truncated segment) -> Err.
    let mut bad_markers = OjpegCodec::new();
    bad_markers.set_jif_stream(vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x10]);
    assert!(
        bad_markers
            .reconstruct_jpeg_stream(&params, &[], 16)
            .is_err()
    );

    // 3d. Valid markers without SOI (`0xFF 0xD9`) -> Err.
    let mut no_soi = OjpegCodec::new();
    no_soi.set_jif_stream(vec![0xFF, 0xD9]);
    assert!(no_soi.reconstruct_jpeg_stream(&params, &[], 16).is_err());

    // 3e. Capped tracker rejecting JIF output reservation -> AllocationLimitExceeded.
    let mut tight_p = capped_params(compression::OJPEG, 16, 16, 8, 1, 64, 64);
    tight_p.photometric = Photometric::MinIsBlack;
    assert_alloc_limit(codec.reconstruct_jpeg_stream(&tight_p, &[], 16));

    // 4. End-to-end Classic TIFF without `StripOffsets`/`StripByteCounts`: `prepare_ojpeg_from_file`.
    let tiff_bytes = build_jif_only_classic_tiff(&jif_with_eoi, 16, 16);
    let mut tf = TiffFile::open(MemIo::read_only(tiff_bytes), "r").unwrap();
    let mut file_ojpeg = prepare_ojpeg_from_file(&mut tf).unwrap();
    let mut dec_file = vec![0u8; gray.len()];
    file_ojpeg.setup_decode(&params).unwrap();
    file_ojpeg.pre_decode(&params, 0).unwrap();
    assert_eq!(
        file_ojpeg
            .decode_strip_or_tile(&params, &[], &mut dec_file)
            .unwrap(),
        gray.len()
    );
    assert_eq!(dec_file, dec1);
}

// ---------------------------------------------------------------------------
// 5. S1-T19-W3R2-004: Tracked `set_bytes_option_tracked`, `cleanup`, `clone`
// ---------------------------------------------------------------------------

fn build_padded_jpegtables(pad_len: usize) -> Vec<u8> {
    // Emit a minimal 8x8 Gray JPEG, slice its SOI..SOF0 tables header, and inject COM padding.
    let gray = vec![128u8; 64];
    let cfg = EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_quality(75);
    let stream = encode_u8(&gray, &cfg).unwrap();
    // Locate SOF0 (`0xFF 0xC0`) to extract only SOI + DQT/DHT markers before frame header.
    let sof_pos = stream
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("baseline JPEG must contain SOF0");
    let mut out = Vec::with_capacity(sof_pos + 4 + pad_len + 2);
    out.extend_from_slice(&stream[..sof_pos]);
    let mut remaining = pad_len;
    while remaining > 0 {
        let chunk = remaining.min(60_000);
        let seg_len = u16::try_from(chunk + 2).unwrap();
        out.extend_from_slice(&[0xFF, 0xFE]);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.resize(out.len() + chunk, 0x5A);
        remaining -= chunk;
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[test]
fn set_bytes_option_tracked_default_and_jpeg_960k_com_padded_tables() {
    // Default trait impl on non-JPEG codecs (`LercCodec` and `BasicCodecAdapter<DumpModeCodec>`).
    let tracker_64 = Arc::new(AllocTracker::new(&capped_options(64, 64)));
    let tracker_un = Arc::new(AllocTracker::new(&OpenOptions::default()));
    let mut lerc = LercCodec::new();
    assert!(
        !lerc
            .set_bytes_option_tracked(tag_ids::LERC_PARAMETERS, &[0u8; 128], false, &tracker_64)
            .unwrap()
    );
    assert_eq!(tracker_64.used_bytes(), 0);
    assert!(
        !lerc
            .set_bytes_option_tracked(99_999, &[], true, &tracker_64)
            .unwrap()
    );
    assert!(
        !lerc
            .set_bytes_option_tracked(99_999, &[1, 2, 3, 4], true, &tracker_64)
            .unwrap()
    );
    assert_eq!(tracker_64.used_bytes(), 0);

    let mut dump_adapter = BasicCodecAdapter::new(Box::new(DumpModeCodec::new()));
    assert!(
        !dump_adapter
            .set_bytes_option_tracked(tag_ids::JPEGTABLES, b"ignored", true, &tracker_un)
            .unwrap()
    );

    // JpegCodec with 960 KiB COM-padded JPEGTables stream:
    let padded = build_padded_jpegtables(960 * 1024);
    let _parsed = parse_tables_stream(&padded).unwrap();
    let cap_100k = Arc::new(AllocTracker::new(&capped_options(100 * 1024, 100 * 1024)));
    let cap_2m = Arc::new(AllocTracker::new(&capped_options(
        2 * 1024 * 1024,
        2 * 1024 * 1024,
    )));

    let mut jpeg = JpegCodec::new();
    // `store_raw_copy = false`: parses tables cleanly under 100 KiB cap, zero raw retention.
    assert!(
        jpeg.set_bytes_option_tracked(tag_ids::JPEGTABLES, &padded, false, &cap_100k)
            .unwrap()
    );
    assert_eq!(cap_100k.used_bytes(), 0);
    assert!(jpeg.take_post_encode_tags().is_empty());

    // `store_raw_copy = true` under 100 KiB cap -> AllocationLimitExceeded cleanly.
    assert_alloc_limit(jpeg.set_bytes_option_tracked(
        tag_ids::JPEGTABLES,
        &padded,
        true,
        &cap_100k,
    ));
    assert_eq!(cap_100k.used_bytes(), 0);

    // `store_raw_copy = true` under 2 MiB cap -> reserves raw tables cleanly; `clone()` drops raw copy.
    assert!(
        jpeg.set_bytes_option_tracked(tag_ids::JPEGTABLES, &padded, true, &cap_2m)
            .unwrap()
    );
    assert!(cap_2m.used_bytes() >= padded.len() as u64);

    let mut cloned = jpeg.clone();
    assert!(cloned.take_post_encode_tags().is_empty());
    drop(cloned);
    // Original reservation stays intact across clone + drop, cleared on empty reset and `cleanup()`.
    assert!(cap_2m.used_bytes() >= padded.len() as u64);

    assert!(
        jpeg.set_bytes_option_tracked(tag_ids::JPEGTABLES, &[], true, &cap_2m)
            .unwrap()
    );
    assert_eq!(cap_2m.used_bytes(), 0);

    // Re-attach, then test `cleanup()` releases both `jpeg_tables` and `parsed_tables`.
    assert!(
        jpeg.set_bytes_option_tracked(tag_ids::JPEGTABLES, &padded, true, &cap_2m)
            .unwrap()
    );
    jpeg.cleanup();
    assert_eq!(cap_2m.used_bytes(), 0);
    assert!(jpeg.take_post_encode_tags().is_empty());

    // Corrupt JPEGTables returns error and leaves reservation clean; unknown tag forwards to `set_option`.
    assert!(
        jpeg.set_bytes_option_tracked(
            tag_ids::JPEGTABLES,
            &[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x02],
            false,
            &cap_100k
        )
        .is_err()
    );
    assert!(
        !jpeg
            .set_bytes_option_tracked(99_999, b"unknown", false, &cap_100k)
            .unwrap()
    );
}

// ---------------------------------------------------------------------------
// 6. Direct `jpeg-rs` capped-output branch & error-path coverage
// ---------------------------------------------------------------------------

#[test]
fn jpeg_rs_max_output_bytes_covers_all_encoders_and_limit_paths() {
    {
        let rgb64 = prng_bytes(0x6A70_6567, 64 * 64 * 3);
        let gray64 = prng_bytes(0x4752_4159, 64 * 64);

        // 1. Header preamble overflow (`reserve_out_bounded` before SOI/markers) for baseline & lossless & prog.
        let lossless = EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        };
        for (mode, nc) in [
            (EncodingMode::Baseline, 3usize),
            (EncodingMode::Progressive, 3),
            (lossless, 1),
            (lossless, 3),
        ] {
            let cs = if nc == 1 {
                ColorSpace::Grayscale
            } else {
                ColorSpace::Rgb
            };
            let px = if nc == 1 { &gray64 } else { &rgb64 };
            let cfg = EncodeConfig::new(64, 64, cs)
                .with_mode(mode)
                .with_max_output_bytes(Some(10));
            assert!(encode_u8(px, &cfg).is_err());
        }

        // 2. Sweep tiny -> generous `max_output_bytes` across Baseline 1c/3c/4c, subsampling, restart,
        //    optimize_huffman, Progressive, Lossless (1c, 3c, 16-bit), and raw planar YCbCr.
        let full_3c = encode_u8(&rgb64, &EncodeConfig::new(64, 64, ColorSpace::Rgb)).unwrap();
        assert_eq!(jpeg_decode(&full_3c).unwrap().width, 64);
        for lim in [
            100usize,
            300,
            full_3c.len() / 2,
            full_3c.len().saturating_sub(1),
        ] {
            let cfg = EncodeConfig::new(64, 64, ColorSpace::Rgb).with_max_output_bytes(Some(lim));
            assert!(encode_u8(&rgb64, &cfg).is_err());
        }
        let ok_exact = encode_u8(
            &rgb64,
            &EncodeConfig::new(64, 64, ColorSpace::Rgb).with_max_output_bytes(Some(full_3c.len())),
        )
        .unwrap();
        assert_eq!(ok_exact, full_3c);

        // Gray 1-channel streaming + restart interval + optimize_huffman.
        for opt in [false, true] {
            let cfg_base = EncodeConfig::new(64, 64, ColorSpace::Grayscale)
                .with_optimize_huffman(opt)
                .with_restart_interval(2);
            let full = encode_u8(&gray64, &cfg_base).unwrap();
            let tight = cfg_base.clone().with_max_output_bytes(Some(full.len() / 2));
            assert!(encode_u8(&gray64, &tight).is_err());
            assert!(encode_u8(&gray64, &cfg_base.with_max_output_bytes(Some(full.len()))).is_ok());
        }

        // Progressive RGB (exercises DC first/refine, AC first/refine bounded writes & `blk_stage_err`).
        let prog_full = encode_u8(
            &rgb64,
            &EncodeConfig::new(64, 64, ColorSpace::Rgb).with_mode(EncodingMode::Progressive),
        )
        .unwrap();
        for frac in [
            120usize,
            prog_full.len() / 4,
            prog_full.len() / 2,
            prog_full.len() - 1,
        ] {
            let cfg = EncodeConfig::new(64, 64, ColorSpace::Rgb)
                .with_mode(EncodingMode::Progressive)
                .with_max_output_bytes(Some(frac));
            assert!(encode_u8(&rgb64, &cfg).is_err());
        }
        assert!(
            encode_u8(
                &rgb64,
                &EncodeConfig::new(64, 64, ColorSpace::Rgb)
                    .with_mode(EncodingMode::Progressive)
                    .with_max_output_bytes(Some(prog_full.len())),
            )
            .is_ok()
        );

        // General MCU encoder (4-channel CMYK with restart_interval) + optimize_huffman.
        let cmyk64 = prng_bytes(0x434D_594B, 64 * 64 * 4);
        for opt in [false, true] {
            let base_cmyk = EncodeConfig::new(64, 64, ColorSpace::Cmyk)
                .with_optimize_huffman(opt)
                .with_restart_interval(1);
            let full_cmyk = encode_u8(&cmyk64, &base_cmyk).unwrap();
            assert!(
                encode_u8(
                    &cmyk64,
                    &base_cmyk
                        .clone()
                        .with_max_output_bytes(Some(full_cmyk.len() / 2))
                )
                .is_err()
            );
            assert!(
                encode_u8(
                    &cmyk64,
                    &base_cmyk.with_max_output_bytes(Some(full_cmyk.len()))
                )
                .is_ok()
            );
        }

        // Subsampled S420 fast-path & raw planar YCbCr.
        let s420_full = encode_u8(
            &rgb64,
            &EncodeConfig::new(64, 64, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S420)
                .with_restart_interval(2),
        )
        .unwrap();
        assert!(
            encode_u8(
                &rgb64,
                &EncodeConfig::new(64, 64, ColorSpace::YCbCr)
                    .with_subsampling(Subsampling::S420)
                    .with_restart_interval(2)
                    .with_max_output_bytes(Some(s420_full.len() / 2)),
            )
            .is_err()
        );

        let c0 = vec![128u8; 32 * 32];
        let c1 = vec![128u8; 16 * 16];
        let c2 = vec![128u8; 16 * 16];
        let raw_cfg_tight = EncodeConfig::new(32, 32, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_max_output_bytes(Some(50));
        assert!(
            encode_raw_planar_u8(&[&c0, &c1, &c2], &raw_cfg_tight, None, TablesMode::BOTH).is_err()
        );
        let raw_cfg_ok = EncodeConfig::new(32, 32, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_max_output_bytes(Some(4096));
        assert!(
            !encode_raw_planar_u8(&[&c0, &c1, &c2], &raw_cfg_ok, None, TablesMode::BOTH)
                .unwrap()
                .is_empty()
        );

        // Lossless u8 (1c & 3c with workspace, TablesMode NONE & BOTH) + Lossless u16 single/interleaved.
        let mut ws = EncodeWorkspace::new();
        for cs in [ColorSpace::Grayscale, ColorSpace::Rgb] {
            let px = if cs == ColorSpace::Grayscale {
                &gray64
            } else {
                &rgb64
            };
            for tm in [TablesMode::BOTH, TablesMode::NONE] {
                let mut out = Vec::new();
                let cfg = EncodeConfig::new(64, 64, cs)
                    .with_mode(lossless)
                    .with_optimize_huffman(true);
                encode_with_tables_workspace_u8_into(px, &cfg, None, tm, &mut ws, &mut out)
                    .unwrap();
                let mut fail_out = Vec::new();
                let tight_cfg = cfg.clone().with_max_output_bytes(Some(out.len() / 2));
                assert!(
                    encode_with_tables_workspace_u8_into(
                        px,
                        &tight_cfg,
                        None,
                        tm,
                        &mut ws,
                        &mut fail_out
                    )
                    .is_err()
                );
            }
        }

        let u16_gray: Vec<u16> = (0u32..(32 * 32))
            .map(|i| u16::try_from((i * 13) % 4096).unwrap())
            .collect();
        let cfg_u16_ll = EncodeConfig::new(32, 32, ColorSpace::Grayscale)
            .with_precision(12)
            .with_mode(lossless)
            .with_max_output_bytes(Some(128));
        assert!(encode_u16(&u16_gray, &cfg_u16_ll).is_err());
        let cfg_u16_ll_ok = cfg_u16_ll.with_max_output_bytes(Some(64 * 1024));
        assert!(!encode_u16(&u16_gray, &cfg_u16_ll_ok).unwrap().is_empty());

        let u16_rgb: Vec<u16> = (0u32..(16 * 16 * 3))
            .map(|i| u16::try_from((i * 7) % 4096).unwrap())
            .collect();
        assert!(
            encode_u16(
                &u16_rgb,
                &EncodeConfig::new(16, 16, ColorSpace::Rgb)
                    .with_precision(12)
                    .with_mode(EncodingMode::ExtendedSequential)
                    .with_max_output_bytes(Some(128))
            )
            .is_err()
        );
    }

    // Warm `ws` (streaming `optimize_huffman = false`) so only `big` growth allocates >= 200 KiB.
    let mut ws = EncodeWorkspace::new();
    let big_rgb = prng_bytes(0x9988, 512 * 512 * 3);
    let warm_cfg = EncodeConfig::new(512, 512, ColorSpace::Rgb)
        .with_quality(95)
        .with_optimize_huffman(false);
    let mut warm_out = Vec::new();
    encode_with_tables_workspace_u8_into(
        &big_rgb,
        &warm_cfg,
        None,
        TablesMode::BOTH,
        &mut ws,
        &mut warm_out,
    )
    .unwrap();
    drop(warm_out);
    let (oom_uncapped, trig_uncapped) = with_oom_injection(200 * 1024, || {
        let mut big = Vec::with_capacity(128 * 1024);
        encode_with_tables_workspace_u8_into(
            &big_rgb,
            &warm_cfg,
            None,
            TablesMode::BOTH,
            &mut ws,
            &mut big,
        )
    });
    assert!(trig_uncapped, "expected uncapped OOM injection to fire");
    assert!(oom_uncapped.is_err());

    let capped_cfg = warm_cfg.with_max_output_bytes(Some(1024 * 1024));
    let (oom_capped, trig_capped) = with_oom_injection(200 * 1024, || {
        let mut big = Vec::with_capacity(128 * 1024);
        encode_with_tables_workspace_u8_into(
            &big_rgb,
            &capped_cfg,
            None,
            TablesMode::BOTH,
            &mut ws,
            &mut big,
        )
    });
    assert!(trig_capped, "expected capped OOM injection to fire");
    assert!(oom_capped.is_err());
}
