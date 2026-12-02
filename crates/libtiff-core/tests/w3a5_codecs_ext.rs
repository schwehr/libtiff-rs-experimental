// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression and tight memory-cap verification tests for Wave 3A Stage 5
//! remediation (`S1-T19`: `SAFE-S1T19-W3R4-001..004`, `S1-T19-CONF-W3A5-001`).

#![allow(unsafe_code)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use core::ffi::{c_int, c_void};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use diff_harness::DynLibrary;
use libtiff_core::{
    AllocTracker, ByteOrder, Codec, CodecOptionValue, CodecParams, ContainerFormat, FillOrder,
    JpegCodec, LercCodec, MemIo, OpenOptions, Photometric, PlanarConfig, PredictorKind,
    RasterCodec, SampleFormat, TagValue, TiffError, TiffFile, WebpCodec, compression,
    register_external_codecs_on_file, tag_ids,
};
use webp_rs::{EncodeOptions, PixelFormat, encode_with_options};

struct PeakAlloc;

struct Stats {
    active: bool,
    live: usize,
    peak: usize,
    max1: usize,
    oom_min: usize,
    oom_hit: bool,
}

static STATS_LOCK: AtomicBool = AtomicBool::new(false);
static mut STATS: Stats = Stats {
    active: false,
    live: 0,
    peak: 0,
    max1: 0,
    oom_min: 0,
    oom_hit: false,
};

fn lock_stats() {
    while STATS_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {}
}

fn unlock_stats() {
    STATS_LOCK.store(false, Ordering::Release);
}

#[allow(static_mut_refs)]
fn record_alloc(size: usize) {
    lock_stats();
    unsafe {
        if STATS.active {
            STATS.live = STATS.live.saturating_add(size);
            if STATS.live > STATS.peak {
                STATS.peak = STATS.live;
            }
            if size > STATS.max1 {
                STATS.max1 = size;
            }
        }
    }
    unlock_stats();
}

#[allow(static_mut_refs)]
fn record_dealloc(size: usize) {
    lock_stats();
    unsafe {
        if STATS.active {
            STATS.live = STATS.live.saturating_sub(size);
        }
    }
    unlock_stats();
}

#[allow(static_mut_refs)]
fn should_inject_oom(size: usize) -> bool {
    lock_stats();
    let hit = unsafe {
        if STATS.oom_min != 0 && !STATS.oom_hit && size >= STATS.oom_min {
            STATS.oom_hit = true;
            true
        } else {
            false
        }
    };
    unlock_stats();
    hit
}

unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_inject_oom(layout.size()) {
            return core::ptr::null_mut();
        }
        // SAFETY: Delegates directly to `System` allocator with identical `layout`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_inject_oom(layout.size()) {
            return core::ptr::null_mut();
        }
        // SAFETY: Delegates directly to `System` allocator with identical `layout`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        // SAFETY: `ptr` was allocated by `System` with identical `layout`.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() && should_inject_oom(new_size) {
            return core::ptr::null_mut();
        }
        // SAFETY: `ptr` was allocated by `System` with identical `layout`.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            record_dealloc(layout.size());
            record_alloc(new_size);
        }
        p
    }
}

#[global_allocator]
static GLOBAL: PeakAlloc = PeakAlloc;

static MEASURE_GUARD: Mutex<()> = Mutex::new(());
static TEST_MUTEX: Mutex<()> = Mutex::new(());

fn lock_test() -> std::sync::MutexGuard<'static, ()> {
    TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[allow(static_mut_refs)]
fn measure_fresh_thread<R: Send + 'static>(
    f: impl FnOnce() -> R + Send + 'static,
) -> (R, usize, usize) {
    let _guard = MEASURE_GUARD.lock().unwrap();
    std::thread::spawn(move || {
        lock_stats();
        unsafe {
            STATS.active = true;
            STATS.live = 0;
            STATS.peak = 0;
            STATS.max1 = 0;
            STATS.oom_min = 0;
            STATS.oom_hit = false;
        }
        unlock_stats();
        let res = f();
        lock_stats();
        let (peak, max1) = unsafe {
            STATS.active = false;
            (STATS.peak, STATS.max1)
        };
        unlock_stats();
        (res, peak, max1)
    })
    .join()
    .unwrap()
}

#[allow(static_mut_refs)]
fn with_oom_at<R>(min_bytes: usize, f: impl FnOnce() -> R) -> R {
    let _guard = MEASURE_GUARD.lock().unwrap();
    lock_stats();
    unsafe {
        STATS.oom_min = min_bytes;
        STATS.oom_hit = false;
    }
    unlock_stats();
    let res = f();
    lock_stats();
    unsafe {
        STATS.oom_min = 0;
        STATS.oom_hit = false;
    }
    unlock_stats();
    res
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (*seed >> 32) as u32
}

fn make_params_inner(
    comp: u16,
    dims: (u32, u32),
    sample_layout: (u16, u16, SampleFormat, Photometric),
    opts: OpenOptions,
) -> CodecParams {
    let (w, h) = dims;
    let (spp, bps, sf, ph) = sample_layout;
    CodecParams {
        compression: comp,
        image_width: w,
        image_length: h,
        rows_per_strip: h,
        tile_width: 0,
        tile_length: 0,
        is_tiled: false,
        bits_per_sample: bps,
        samples_per_pixel: spp,
        planar_config: PlanarConfig::Contig,
        fill_order: FillOrder::Msb2Lsb,
        byte_order: ByteOrder::native(),
        photometric: ph,
        sample_format: sf,
        predictor: PredictorKind::None,
        row_bytes: 0,
        alloc_tracker: Some(Arc::new(AllocTracker::new(&opts))),
        open_options: opts,
    }
}

macro_rules! make_params {
    ($comp:expr, $w:expr, $h:expr, $spp:expr, $bps:expr, $sf:expr, $ph:expr, $opts:expr $(,)?) => {
        make_params_inner($comp, ($w, $h), ($spp, $bps, $sf, $ph), $opts)
    };
}

fn make_webp_pixels(width: u32, height: u32, ch: usize, kind: &str) -> Vec<u8> {
    let px_count = (width as usize) * (height as usize);
    let mut out = vec![0u8; px_count * ch];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (u64::from(width) << 16) ^ u64::from(height);
    for row in 0..height as usize {
        for col in 0..width as usize {
            let idx = row * (width as usize) + col;
            let (red, green, blue, alpha) = match kind {
                "noise" => (
                    (lcg(&mut seed) & 0xff) as u8,
                    (lcg(&mut seed) & 0xff) as u8,
                    (lcg(&mut seed) & 0xff) as u8,
                    if idx.trailing_zeros() >= 2 {
                        128
                    } else {
                        ((lcg(&mut seed) & 0xfe) | 1) as u8
                    },
                ),
                "grad" => (
                    ((col * 7 + row * 3) & 0xff) as u8,
                    ((col * 3 + row * 11) & 0xff) as u8,
                    (((col ^ row) * 5) & 0xff) as u8,
                    200u8.wrapping_add(((col + row) & 0x3f) as u8),
                ),
                "pal64" => {
                    let color_idx =
                        ((col * 13 + row * 29 + (lcg(&mut seed) as usize & 7)) % 64) as u8;
                    (
                        color_idx,
                        color_idx.wrapping_mul(3).wrapping_add(17),
                        color_idx.wrapping_mul(7).wrapping_add(41),
                        128u8.wrapping_add(color_idx),
                    )
                }
                "pal256" => {
                    let color_idx =
                        ((col * 13 + row * 29 + (lcg(&mut seed) as usize & 7)) % 250) as u8;
                    (
                        color_idx,
                        color_idx.wrapping_mul(3).wrapping_add(17),
                        color_idx.wrapping_mul(7).wrapping_add(41),
                        128u8.wrapping_add(color_idx >> 1),
                    )
                }
                "single" => {
                    let gray = ((col * 5 + row * 9 + (lcg(&mut seed) as usize & 15)) & 0xff) as u8;
                    (gray, gray, gray, 255)
                }
                _ => unreachable!(),
            };
            let off = idx * ch;
            out[off] = red;
            out[off + 1] = green;
            out[off + 2] = blue;
            if ch == 4 {
                out[off + 3] = alpha;
            }
        }
    }
    out
}

fn construct_jpegtables(target_len: usize) -> Vec<u8> {
    let mut jt = vec![0xffu8, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00];
    jt.extend_from_slice(&[16u8; 64]);
    while jt.len() + 2 < target_len {
        let rem = target_len - 2 - jt.len();
        let chunk = rem.min(65533);
        jt.extend_from_slice(&[0xff, 0xfe]);
        jt.extend_from_slice(&(chunk as u16).to_be_bytes());
        jt.resize(jt.len() + chunk - 2, b'A');
    }
    jt.extend_from_slice(&[0xff, 0xd9]);
    jt
}

// ---------------------------------------------------------------------------
// 1. SAFE-S1T19-W3R4-001: LERC1 dimension validation & inspect reservation
// ---------------------------------------------------------------------------

#[test]
fn s1t19_w3r4_001_lerc1_prevalidate_dims_and_inspect_budget() {
    let _serial = lock_test();
    let mut enc_l1 = LercCodec::new();
    enc_l1
        .set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(0))
        .unwrap();
    let p16 = make_params!(
        compression::LERC,
        16,
        16,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions::default(),
    );
    let zeros = vec![0u8; 16 * 16 * 4];
    let mut base_l1 = Vec::new();
    enc_l1
        .encode_strip_or_tile(&p16, &zeros, &mut base_l1)
        .unwrap();
    assert!(base_l1.starts_with(b"CntZImage "));

    // Crafted LERC1 blobs claiming 32768x32768, 65536x32768, and 16x32 into 16x16 f32 strile.
    for (sw, sh) in [(32768u32, 32768u32), (65536u32, 32768u32), (16u32, 32u32)] {
        let mut spoof = base_l1.clone();
        spoof[18..22].copy_from_slice(&sh.to_le_bytes());
        spoof[22..26].copy_from_slice(&sw.to_le_bytes());
        let opts = OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        };
        let p_tight = make_params!(
            compression::LERC,
            16,
            16,
            1,
            32,
            SampleFormat::IeeeFp,
            Photometric::MinIsBlack,
            opts,
        );
        let (res, peak, max1) = measure_fresh_thread(move || {
            let mut dec = LercCodec::new();
            let mut out = [0u8; 16 * 16 * 4];
            dec.decode_strip_or_tile(&p_tight, &spoof, &mut out)
        });
        assert!(
            matches!(res, Err(TiffError::CodecError(_))),
            "expected CodecError for {sw}x{sh}, got {res:?}"
        );
        assert!(peak <= 4096 && max1 <= 4096, "peak={peak}, max1={max1}");
    }

    // Truncated CntZImage header rejects cleanly at Lerc1Header::parse.
    let mut trunc_out = [0u8; 16 * 16 * 4];
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p16, b"CntZImage 12345", &mut trunc_out),
        Err(TiffError::CodecError(_))
    ));

    // Valid 16x16 LERC1 strip under 4096 B hits g_l1_inspect AllocationLimitExceeded before parse_blob_info.
    let opts_4k = OpenOptions {
        max_single_mem_alloc: Some(4096),
        max_cumulated_mem_alloc: Some(4096),
        ..OpenOptions::default()
    };
    let p_4k = make_params!(
        compression::LERC,
        16,
        16,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        opts_4k,
    );
    let b_4k = base_l1.clone();
    let (res_4k, peak_4k, _) = measure_fresh_thread(move || {
        let mut dec = LercCodec::new();
        let mut out = [0u8; 16 * 16 * 4];
        dec.decode_strip_or_tile(&p_4k, &b_4k, &mut out)
    });
    assert!(matches!(
        res_4k,
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(peak_4k <= 4096);

    // Valid 16x16 LERC1 capped (succeeds g_l1_inspect) and uncapped roundtrips.
    let opts_ok = OpenOptions {
        max_single_mem_alloc: Some(64 * 1024),
        max_cumulated_mem_alloc: Some(64 * 1024),
        ..OpenOptions::default()
    };
    let p_ok = make_params!(
        compression::LERC,
        16,
        16,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        opts_ok,
    );
    let mut dec_buf = vec![1u8; zeros.len()];
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_ok, &base_l1, &mut dec_buf)
            .unwrap(),
        zeros.len()
    );
    assert_eq!(dec_buf, zeros);

    let mut uncapped = vec![1u8; zeros.len()];
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p16, &base_l1, &mut uncapped)
            .unwrap(),
        zeros.len()
    );
    assert_eq!(uncapped, zeros);
}

// ---------------------------------------------------------------------------
// 2. SAFE-S1T19-W3R4-003: LERC encode/decode/secondary decompress budgets
// ---------------------------------------------------------------------------

#[test]
fn s1t19_w3r4_003_lerc_secondary_deflate_zstd_bitplane_mask_and_lerc1_budgets() {
    struct Case<'a> {
        name: &'static str,
        ver: u32,
        add: u32,
        max_z: f64,
        bps: u16,
        sf: SampleFormat,
        with_mask: bool,
        data: &'a [u8],
        enc_cum: u64,
        enc_single: u64,
        dec_cum: u64,
        dec_single: u64,
    }
    let _serial = lock_test();

    let w = 512u32;
    let h = 512u32;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let u8_pat: Vec<u8> = (0usize..512 * 512)
        .map(|i| ((lcg(&mut seed) & 0x3f) ^ ((i / 17) as u32 & 0x3f)) as u8)
        .collect();
    let u8_noise: Vec<u8> = (0usize..512 * 512)
        .map(|i| ((lcg(&mut seed) & 0x7f) + ((i & 1) as u32)) as u8)
        .collect();
    let f32_smooth: Vec<u8> = (0usize..512 * 512)
        .flat_map(|i| (((i % 251) as f32) * 0.125).to_ne_bytes())
        .collect();
    let f32_noisy: Vec<u8> = (0usize..512 * 512)
        .flat_map(|i| {
            let v = ((i % 251) as f32) * 0.125 + ((lcg(&mut seed) & 0xff) as f32) * 0.001;
            v.to_ne_bytes()
        })
        .collect();
    let mask_vec: Vec<u8> = (0usize..512 * 512).map(|i| u8::from(i % 19 != 0)).collect();

    let cases = [
        Case {
            name: "u8 Deflate + mask",
            ver: 4,
            add: 1,
            max_z: 0.0,
            bps: 8,
            sf: SampleFormat::Uint,
            with_mask: true,
            data: &u8_pat,
            enc_cum: 2_002_560,
            enc_single: 525_026,
            dec_cum: 792_832,
            dec_single: 262_276,
        },
        Case {
            name: "u8_noise Deflate",
            ver: 4,
            add: 1,
            max_z: 0.0,
            bps: 8,
            sf: SampleFormat::Uint,
            with_mask: false,
            data: &u8_noise,
            enc_cum: 2_002_560,
            enc_single: 525_026,
            dec_cum: 508_416,
            dec_single: 262_152,
        },
        Case {
            name: "f32 Deflate bitplane + mask",
            ver: 4,
            add: 1,
            max_z: 0.001,
            bps: 32,
            sf: SampleFormat::IeeeFp,
            with_mask: true,
            data: &f32_smooth,
            enc_cum: 5_573_376,
            enc_single: 2_097_668,
            dec_cum: 1_832_192,
            dec_single: 1_048_723,
        },
        Case {
            name: "f32 Deflate raw",
            ver: 4,
            add: 1,
            max_z: 0.0,
            bps: 32,
            sf: SampleFormat::IeeeFp,
            with_mask: false,
            data: &f32_noisy,
            enc_cum: 5_573_376,
            enc_single: 2_097_668,
            dec_cum: 2_113_792,
            dec_single: 1_048_768,
        },
        Case {
            name: "u8 Zstd + mask",
            ver: 4,
            add: 2,
            max_z: 0.0,
            bps: 8,
            sf: SampleFormat::Uint,
            with_mask: true,
            data: &u8_pat,
            enc_cum: 3_215_360,
            enc_single: 917_665,
            dec_cum: 1_100_164,
            dec_single: 262_151,
        },
        Case {
            name: "f32 Zstd bitplane + mask",
            ver: 4,
            add: 2,
            max_z: 0.001,
            bps: 32,
            sf: SampleFormat::IeeeFp,
            with_mask: true,
            data: &f32_smooth,
            enc_cum: 6_891_520,
            enc_single: 2_097_866,
            dec_cum: 2_139_524,
            dec_single: 1_048_576,
        },
        Case {
            name: "f32 Zstd raw",
            ver: 4,
            add: 2,
            max_z: 0.0,
            bps: 32,
            sf: SampleFormat::IeeeFp,
            with_mask: false,
            data: &f32_noisy,
            enc_cum: 6_891_520,
            enc_single: 2_097_866,
            dec_cum: 2_421_124,
            dec_single: 1_048_710,
        },
        Case {
            name: "LERC1 f32 None + mask",
            ver: 0,
            add: 0,
            max_z: 0.0,
            bps: 32,
            sf: SampleFormat::IeeeFp,
            with_mask: true,
            data: &f32_noisy,
            enc_cum: 5_572_096,
            enc_single: 2_097_698,
            dec_cum: 2_670_592,
            dec_single: 1_048_579,
        },
    ];

    for c in cases {
        let ver = c.ver;
        let add = c.add;
        let max_z = c.max_z;
        let bps = c.bps;
        let sf = c.sf;
        let with_mask = c.with_mask;
        let enc_cum = c.enc_cum;
        let enc_single = c.enc_single;
        let data_owned = c.data.to_vec();
        let mask_owned = mask_vec.clone();
        let (enc_res, enc_peak, enc_max1) = measure_fresh_thread(move || {
            let opts = OpenOptions {
                max_cumulated_mem_alloc: Some(enc_cum),
                max_single_mem_alloc: Some(enc_single),
                ..OpenOptions::default()
            };
            let p = make_params!(
                compression::LERC,
                w,
                h,
                1,
                bps,
                sf,
                Photometric::MinIsBlack,
                opts,
            );
            let mut lc = LercCodec::new();
            lc.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(ver))?;
            lc.set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(add))?;
            lc.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(max_z))?;
            if with_mask {
                lc.set_validity_mask(1, mask_owned)?;
            }
            let mut out = Vec::new();
            lc.encode_strip_or_tile(&p, &data_owned, &mut out)
                .map(|()| out)
        });
        let encoded = enc_res.unwrap();
        assert!(
            enc_peak <= enc_cum as usize && enc_max1 <= enc_single as usize,
            "ENC {} peak={enc_peak} > {enc_cum} or max1={enc_max1} > {enc_single}",
            c.name
        );

        let dec_cum = c.dec_cum;
        let dec_single = c.dec_single;
        let mut dec_out = vec![0u8; c.data.len()];
        let enc_c = encoded.clone();
        let (dec_res, dec_peak, dec_max1) = measure_fresh_thread(move || {
            let opts = OpenOptions {
                max_cumulated_mem_alloc: Some(dec_cum),
                max_single_mem_alloc: Some(dec_single),
                ..OpenOptions::default()
            };
            let p = make_params!(
                compression::LERC,
                w,
                h,
                1,
                bps,
                sf,
                Photometric::MinIsBlack,
                opts,
            );
            let mut lc = LercCodec::new();
            lc.decode_strip_or_tile(&p, &enc_c, &mut dec_out)
        });
        assert_eq!(dec_res.unwrap(), c.data.len());
        assert!(
            dec_peak <= dec_cum as usize && dec_max1 <= dec_single as usize,
            "DEC {} peak={dec_peak} > {dec_cum} or max1={dec_max1} > {dec_single}",
            c.name
        );
    }

    // Coverage of decompress_deflate_exact branches, f64 bitplane, tiny Zstd, and tight errors:
    // (a) 16x16 tiny Zstd (structural_cap <= 32_768)
    let mut c_zsmall = LercCodec::new();
    c_zsmall
        .set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(2))
        .unwrap();
    let p_zsmall = make_params!(
        compression::LERC,
        16,
        16,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(32_768),
            max_cumulated_mem_alloc: Some(65_536),
            ..OpenOptions::default()
        },
    );
    let p_zsmall_enc = make_params!(
        compression::LERC,
        16,
        16,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions::default(),
    );
    let raw16 = vec![7u8; 256];
    let mut enc16 = Vec::new();
    LercCodec::new()
        .tap_encode_with_add(&p_zsmall_enc, &raw16, 2, 0.0, &mut enc16)
        .unwrap();
    let mut out16 = vec![0u8; 256];
    assert!(matches!(
        c_zsmall.decode_strip_or_tile(&p_zsmall, &enc16, &mut out16),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    let mut p_zsmall_ok = p_zsmall.clone();
    p_zsmall_ok.open_options.max_single_mem_alloc = Some(135_168);
    p_zsmall_ok.open_options.max_cumulated_mem_alloc = Some(360_000);
    p_zsmall_ok.alloc_tracker = None;
    p_zsmall_ok.alloc_tracker = Some(p_zsmall_ok.resolved_tracker().unwrap());
    assert_eq!(
        c_zsmall
            .decode_strip_or_tile(&p_zsmall_ok, &enc16, &mut out16)
            .unwrap(),
        256
    );

    // (b) 64x64 f64 bitplane + Deflate: exercises DataType::Double g_bitplane + Deflate grow (> 4096).
    let f64_smooth: Vec<u8> = (0..64 * 64)
        .flat_map(|i| (((i % 127) as f64) * 0.25).to_ne_bytes())
        .collect();
    let mut enc_f64 = Vec::new();
    let mut c_f64 = LercCodec::new();
    c_f64
        .set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(4))
        .unwrap();
    c_f64
        .set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(1))
        .unwrap();
    c_f64
        .set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(0.001))
        .unwrap();
    let p_f64 = make_params!(
        compression::LERC,
        64,
        64,
        1,
        64,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions::default(),
    );
    c_f64
        .encode_strip_or_tile(&p_f64, &f64_smooth, &mut enc_f64)
        .unwrap();
    let raw_f64_blob =
        lerc_rs::decompress_additional(&enc_f64, lerc_rs::AddCompression::Deflate, 1_048_576)
            .unwrap();
    assert!(raw_f64_blob.len() > 4096);
    assert!(enc_f64.len() < 2048);

    // Exact cap fits probing + StreamEnd; tight cap hits max_blob==0 & produced>0 & corrupt/truncated/NeedDict.
    let mut dec_f64 = vec![0u8; f64_smooth.len()];
    let p_f64_grow = make_params!(
        compression::LERC,
        64,
        64,
        1,
        64,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(128 * 1024),
            max_cumulated_mem_alloc: Some(512 * 1024),
            ..OpenOptions::default()
        },
    );
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_f64_grow, &enc_f64, &mut dec_f64)
            .unwrap(),
        f64_smooth.len()
    );

    let p_f64_exact = make_params!(
        compression::LERC,
        64,
        64,
        1,
        64,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(128 * 1024),
            max_cumulated_mem_alloc: Some(74_240 + 37_376 + raw_f64_blob.len() as u64),
            ..OpenOptions::default()
        },
    );
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_f64_exact, &enc_f64, &mut dec_f64)
            .unwrap(),
        f64_smooth.len()
    );

    // max_blob == 0 exact (max_cum = 74_240 + 37_376 = 111_616)
    let p_zero_rem = make_params!(
        compression::LERC,
        64,
        64,
        1,
        64,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(128 * 1024),
            max_cumulated_mem_alloc: Some(74_240 + 37_376),
            ..OpenOptions::default()
        },
    );
    assert!(
        LercCodec::new()
            .decode_strip_or_tile(&p_zero_rem, &enc_f64, &mut dec_f64)
            .is_err()
    );

    // probing + prog.produced > 0 (max_single = 4096 < raw_f64_blob.len()) -> CodecError
    // Wait: max_single = 4096 < 74_240 fails at g_add_dec_ws_a; use max_cum = 74_240 + 37_376 + 4096
    // so ws fits and max_blob = 4096!
    let p_exceed = make_params!(
        compression::LERC,
        64,
        64,
        1,
        64,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(128 * 1024),
            max_cumulated_mem_alloc: Some(74_240 + 37_376 + 4096),
            ..OpenOptions::default()
        },
    );
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_exceed, &enc_f64, &mut dec_f64),
        Err(TiffError::CodecError(_))
    ));

    // Corrupt, truncated, and NeedDict zlib payloads under capped Deflate:
    let mut c_def_only = LercCodec::new();
    c_def_only
        .set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(1))
        .unwrap();
    for bad in [
        &[0x78u8, 0x9C, 0xFF, 0xFF][..],
        &enc_f64[..enc_f64.len() - 4],
        &[0x78u8, 0xBB, 0x00, 0x00, 0x00, 0x01][..],
    ] {
        assert!(matches!(
            c_def_only.decode_strip_or_tile(&p_f64_grow, bad, &mut dec_f64),
            Err(TiffError::CodecError(_))
        ));
    }

    // Tight g_bitplane failure on 64x64 f32 LERC2 v6 bitplane (uncompressed LERC2):
    let f32_64: Vec<u8> = (0..64 * 64)
        .flat_map(|i| (((i % 63) as f32) * 0.125).to_ne_bytes())
        .collect();
    let mut enc_bp = Vec::new();
    let mut c_bp = LercCodec::new();
    c_bp.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(6))
        .unwrap();
    c_bp.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(0.001))
        .unwrap();
    let p_bp = make_params!(
        compression::LERC,
        64,
        64,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions::default(),
    );
    c_bp.encode_strip_or_tile(&p_bp, &f32_64, &mut enc_bp)
        .unwrap();
    // scratch.f32s = 16384, g_l2_ws = 16384, g_bitplane = 16384; cap = 36_000 rejects g_bitplane.
    let p_bp_tight = make_params!(
        compression::LERC,
        64,
        64,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_cumulated_mem_alloc: Some(36_000),
            ..OpenOptions::default()
        },
    );
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_bp_tight, &enc_bp, &mut vec![0u8; f32_64.len()]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // Also decode 64x64 f64 under LERC2 v6 bitplane with tight cap > 81_920 (covered Double + Float):
    let mut c_bp64 = LercCodec::new();
    c_bp64
        .set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(6))
        .unwrap();
    c_bp64
        .set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(0.001))
        .unwrap();
    let mut enc_bp64 = Vec::new();
    c_bp64
        .encode_strip_or_tile(&p_f64, &f64_smooth, &mut enc_bp64)
        .unwrap();
    let p_bp64_cap = make_params!(
        compression::LERC,
        64,
        64,
        1,
        64,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_cumulated_mem_alloc: Some(90_000),
            ..OpenOptions::default()
        },
    );
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_bp64_cap, &enc_bp64, &mut dec_f64)
            .unwrap(),
        f64_smooth.len()
    );

    // Tight g_mask_rle failure on 128x128 u8 with validity_mask:
    let mut c_mk = LercCodec::new();
    let mk_128: Vec<u8> = (0..128 * 128).map(|i| u8::from(i % 7 != 0)).collect();
    c_mk.set_validity_mask(1, mk_128).unwrap();
    let p_mk = make_params!(
        compression::LERC,
        128,
        128,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions::default(),
    );
    let mut enc_mk = Vec::new();
    c_mk.encode_strip_or_tile(&p_mk, &vec![5u8; 128 * 128], &mut enc_mk)
        .unwrap();
    // mask (16384) + scratch (16384) + g_l2_ws (16384) = 49152; g_mask_rle = 2048 -> cap = 50_000 rejects g_mask_rle.
    let p_mk_tight = make_params!(
        compression::LERC,
        128,
        128,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_cumulated_mem_alloc: Some(50_000),
            ..OpenOptions::default()
        },
    );
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_mk_tight, &enc_mk, &mut vec![0u8; 128 * 128]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
}

trait LercTapExt {
    fn tap_encode_with_add(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        add: u32,
        max_z: f64,
        out: &mut Vec<u8>,
    ) -> libtiff_core::Result<()>;
}

impl LercTapExt for LercCodec {
    fn tap_encode_with_add(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        add: u32,
        max_z: f64,
        out: &mut Vec<u8>,
    ) -> libtiff_core::Result<()> {
        self.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(4))?;
        self.set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(add))?;
        self.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(max_z))?;
        self.encode_strip_or_tile(params, input, out)
    }
}

// ---------------------------------------------------------------------------
// 3. SAFE-S1T19-W3R4-002: WebP workspace sizing across level=0, pal256, single, RGBA
// ---------------------------------------------------------------------------

#[test]
fn s1t19_w3r4_002_webp_workspaces_level0_pal256_single_and_lossy_rgba() {
    struct WCase {
        w: u32,
        h: u32,
        ch: usize,
        ll: bool,
        lvl: u32,
        kind: &'static str,
        cum: u64,
        single: u64,
    }
    let _serial = lock_test();

    let cases = [
        // 2x2
        WCase {
            w: 2,
            h: 2,
            ch: 3,
            ll: false,
            lvl: 75,
            kind: "grad",
            cum: 12_544,
            single: 4_116,
        },
        WCase {
            w: 2,
            h: 2,
            ch: 4,
            ll: false,
            lvl: 75,
            kind: "noise",
            cum: 190_000,
            single: 65_600,
        },
        WCase {
            w: 2,
            h: 2,
            ch: 4,
            ll: true,
            lvl: 0,
            kind: "noise",
            cum: 172_288,
            single: 32_808,
        },
        WCase {
            w: 2,
            h: 2,
            ch: 4,
            ll: true,
            lvl: 50,
            kind: "pal256",
            cum: 190_000,
            single: 65_600,
        },
        // 1x18
        WCase {
            w: 1,
            h: 18,
            ch: 4,
            ll: false,
            lvl: 75,
            kind: "grad",
            cum: 195_000,
            single: 65_600,
        },
        WCase {
            w: 1,
            h: 18,
            ch: 4,
            ll: true,
            lvl: 0,
            kind: "noise",
            cum: 173_056,
            single: 32_896,
        },
        WCase {
            w: 1,
            h: 18,
            ch: 4,
            ll: true,
            lvl: 100,
            kind: "pal256",
            cum: 195_000,
            single: 65_600,
        },
        // 16x16 (< 512 px with level > 0 branch)
        WCase {
            w: 16,
            h: 16,
            ch: 4,
            ll: true,
            lvl: 50,
            kind: "pal256",
            cum: 215_000,
            single: 65_600,
        },
        // 31x31 (< 1024 px, >= 512 px)
        WCase {
            w: 31,
            h: 31,
            ch: 4,
            ll: false,
            lvl: 75,
            kind: "noise",
            cum: 245_000,
            single: 65_600,
        },
        WCase {
            w: 31,
            h: 31,
            ch: 4,
            ll: true,
            lvl: 0,
            kind: "grad",
            cum: 203_008,
            single: 32_909,
        },
        WCase {
            w: 31,
            h: 31,
            ch: 4,
            ll: true,
            lvl: 40,
            kind: "pal256",
            cum: 254_976,
            single: 65_736,
        },
        WCase {
            w: 31,
            h: 31,
            ch: 4,
            ll: true,
            lvl: 50,
            kind: "pal256",
            cum: 254_976,
            single: 65_736,
        },
        WCase {
            w: 31,
            h: 31,
            ch: 4,
            ll: true,
            lvl: 100,
            kind: "pal256",
            cum: 254_976,
            single: 65_736,
        },
        // 32x32
        WCase {
            w: 32,
            h: 32,
            ch: 4,
            ll: true,
            lvl: 0,
            kind: "noise",
            cum: 205_056,
            single: 32_896,
        },
        WCase {
            w: 32,
            h: 32,
            ch: 4,
            ll: true,
            lvl: 10,
            kind: "single",
            cum: 1_311_744,
            single: 1_048_832,
        },
        WCase {
            w: 32,
            h: 32,
            ch: 4,
            ll: true,
            lvl: 100,
            kind: "pal256",
            cum: 2_384_896,
            single: 1_048_832,
        },
        // 64x64
        WCase {
            w: 64,
            h: 64,
            ch: 4,
            ll: true,
            lvl: 0,
            kind: "noise",
            cum: 327_936,
            single: 65_792,
        },
        WCase {
            w: 64,
            h: 64,
            ch: 4,
            ll: true,
            lvl: 100,
            kind: "pal256",
            cum: 2_572_288,
            single: 1_048_832,
        },
        // 256x256
        WCase {
            w: 256,
            h: 256,
            ch: 3,
            ll: true,
            lvl: 0,
            kind: "noise",
            cum: 2_719_744,
            single: 1_048_832,
        },
        WCase {
            w: 256,
            h: 256,
            ch: 4,
            ll: true,
            lvl: 100,
            kind: "pal256",
            cum: 7_000_000,
            single: 1_048_832,
        },
        // 512x512
        WCase {
            w: 512,
            h: 512,
            ch: 3,
            ll: false,
            lvl: 75,
            kind: "grad",
            cum: 3_276_800,
            single: 2_097_200,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: false,
            lvl: 75,
            kind: "grad",
            cum: 28_500_000,
            single: 10_747_064,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: false,
            lvl: 75,
            kind: "noise",
            cum: 24_117_248,
            single: 4_194_464,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 3,
            ll: true,
            lvl: 0,
            kind: "noise",
            cum: 10_387_456,
            single: 4_194_385,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: true,
            lvl: 0,
            kind: "noise",
            cum: 10_649_600,
            single: 4_194_450,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: true,
            lvl: 10,
            kind: "single",
            cum: 15_925_248,
            single: 4_194_423,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: true,
            lvl: 40,
            kind: "single",
            cum: 19_728_384,
            single: 4_194_437,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: true,
            lvl: 50,
            kind: "pal64",
            cum: 20_119_552,
            single: 4_194_387,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: true,
            lvl: 100,
            kind: "pal256",
            cum: 20_119_552,
            single: 4_194_387,
        },
        WCase {
            w: 512,
            h: 512,
            ch: 4,
            ll: true,
            lvl: 100,
            kind: "single",
            cum: 20_119_552,
            single: 4_194_387,
        },
    ];

    for c in cases {
        let input = make_webp_pixels(c.w, c.h, c.ch, c.kind);
        let inp_c = input.clone();
        let w = c.w;
        let h = c.h;
        let ch = c.ch;
        let ll = c.ll;
        let lvl = c.lvl;
        let cum = c.cum;
        let single = c.single;
        let (res, peak, max1) = measure_fresh_thread(move || {
            let opts = OpenOptions {
                max_cumulated_mem_alloc: Some(cum),
                max_single_mem_alloc: Some(single),
                ..OpenOptions::default()
            };
            let mut wc = WebpCodec::new();
            wc.set_option(
                tag_ids::WEBP_LOSSLESS,
                &CodecOptionValue::U32(u32::from(ll)),
            )
            .unwrap();
            wc.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::U32(lvl))
                .unwrap();
            let p = make_params!(
                compression::WEBP,
                w,
                h,
                ch as u16,
                8,
                SampleFormat::Uint,
                Photometric::Rgb,
                opts,
            );
            let mut out = Vec::new();
            wc.encode_strip_or_tile(&p, &inp_c, &mut out).map(|()| out)
        });
        let encoded = res.unwrap();
        assert!(
            peak <= cum as usize && max1 <= single as usize,
            "WebP {}x{} ch={} ll={} lvl={} {} peak={peak} > {cum} or max1={max1} > {single}",
            c.w,
            c.h,
            c.ch,
            c.ll,
            c.lvl,
            c.kind
        );
        if c.ll {
            let p_dec = make_params!(
                compression::WEBP,
                c.w,
                c.h,
                c.ch as u16,
                8,
                SampleFormat::Uint,
                Photometric::Rgb,
                OpenOptions::default(),
            );
            let mut dec = vec![0u8; input.len()];
            WebpCodec::new()
                .decode_strip_or_tile(&p_dec, &encoded, &mut dec)
                .unwrap();
            assert_eq!(dec, input);
        }
    }

    // Legacy below-minimum single/cum caps reject upfront when real 64 KiB slab_w/slab_lr slots apply.
    for (w, h, ll, lvl, kind, cum, single) in [
        (2u32, 2u32, false, 75u32, "noise", 143_872u64, 32_877u64),
        (2, 2, true, 50, "pal256", 139_520, 32_836),
        (1, 18, false, 75, "grad", 145_920, 33_024),
        (1, 18, true, 100, "pal256", 140_288, 33_024),
        (16, 16, true, 50, "pal256", 160_000, 33_024),
        (31, 31, false, 75, "noise", 216_320, 32_955),
    ] {
        let input = make_webp_pixels(w, h, 4, kind);
        let mut wc = WebpCodec::new();
        wc.set_option(
            tag_ids::WEBP_LOSSLESS,
            &CodecOptionValue::U32(u32::from(ll)),
        )
        .unwrap();
        wc.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::U32(lvl))
            .unwrap();
        let p = make_params!(
            compression::WEBP,
            w,
            h,
            4,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_cumulated_mem_alloc: Some(cum),
                max_single_mem_alloc: Some(single),
                ..OpenOptions::default()
            },
        );
        assert!(matches!(
            wc.encode_strip_or_tile(&p, &input, &mut Vec::new()),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
    }
}

// ---------------------------------------------------------------------------
// 4. SAFE-S1T19-W3R4-004: JpegCodec overwrite peak & pre-set tables tracking
// ---------------------------------------------------------------------------

#[test]
fn s1t19_w3r4_004_jpeg_overwrite_peak_and_preset_tables_tracking() {
    let _serial = lock_test();
    let jt = construct_jpegtables(960_638);
    assert_eq!(jt.len(), 960_640);

    // (a) Calling set_option(JPEGTABLES, 960_640) twice under 1.5M stays <= 1.00x (drops old buffer first).
    let jt1 = CodecOptionValue::Bytes(jt.clone());
    let jt2 = CodecOptionValue::Bytes(jt.clone());
    let (used_after, peak, max1) = measure_fresh_thread(move || {
        let opts = OpenOptions {
            max_single_mem_alloc: Some(1_500_000),
            max_cumulated_mem_alloc: Some(1_500_000),
            ..OpenOptions::default()
        };
        let tracker = Arc::new(AllocTracker::new(&opts));
        let mut p = make_params!(
            compression::JPEG,
            16,
            16,
            3,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            opts,
        );
        p.alloc_tracker = Some(Arc::clone(&tracker));
        let mut jc = JpegCodec::new();
        jc.setup_encode(&p).unwrap();
        assert!(jc.set_option(tag_ids::JPEGTABLES, &jt1).unwrap());
        assert!(jc.set_option(tag_ids::JPEGTABLES, &jt2).unwrap());
        tracker.used_bytes()
    });
    assert_eq!(used_after, 960_640);
    assert!(
        peak <= 1_500_000 && max1 <= 1_500_000,
        "peak={peak} max1={max1}"
    );

    // (a2) Injected OOM on try_reserve_codec releases jpeg_tables_res cleanly.
    let opts_oom = OpenOptions {
        max_single_mem_alloc: Some(1_500_000),
        max_cumulated_mem_alloc: Some(1_500_000),
        ..OpenOptions::default()
    };
    let tracker_oom = Arc::new(AllocTracker::new(&opts_oom));
    let mut p_oom = make_params!(
        compression::JPEG,
        16,
        16,
        3,
        8,
        SampleFormat::Uint,
        Photometric::Rgb,
        opts_oom,
    );
    p_oom.alloc_tracker = Some(Arc::clone(&tracker_oom));
    let mut jc_oom = JpegCodec::new();
    jc_oom.setup_encode(&p_oom).unwrap();
    let jt_arg = CodecOptionValue::Bytes(jt.clone());
    let oom_res = with_oom_at(900_000, || jc_oom.set_option(tag_ids::JPEGTABLES, &jt_arg));
    assert!(matches!(oom_res, Err(TiffError::CodecError(_))));
    assert_eq!(tracker_oom.used_bytes(), 0);

    // (b) Pre-setting JPEGTABLES uncapped, then direct encode/decode under 500K rejects AllocationLimitExceeded.
    let opts_500 = OpenOptions {
        max_single_mem_alloc: Some(500_000),
        max_cumulated_mem_alloc: Some(500_000),
        ..OpenOptions::default()
    };
    let p_500 = make_params!(
        compression::JPEG,
        16,
        16,
        3,
        8,
        SampleFormat::Uint,
        Photometric::Rgb,
        opts_500,
    );
    let mut jc_enc = JpegCodec::new();
    jc_enc
        .set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(jt.clone()))
        .unwrap();
    assert!(matches!(
        jc_enc.encode_strip_or_tile(&p_500, &vec![128u8; 16 * 16 * 3], &mut Vec::new()),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    let p_uncapped = make_params!(
        compression::JPEG,
        16,
        16,
        3,
        8,
        SampleFormat::Uint,
        Photometric::Rgb,
        OpenOptions::default(),
    );
    let mut valid_jpeg = Vec::new();
    JpegCodec::new()
        .encode_strip_or_tile(&p_uncapped, &vec![128u8; 16 * 16 * 3], &mut valid_jpeg)
        .unwrap();

    let mut jc_dec = JpegCodec::new();
    jc_dec
        .set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(jt.clone()))
        .unwrap();
    assert!(matches!(
        jc_dec.decode_strip_or_tile(&p_500, &valid_jpeg, &mut vec![0u8; 16 * 16 * 3]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // Re-binding from capped (with tables) to uncapped releases jpeg_tables_res cleanly.
    let mut jc_rebind = JpegCodec::new();
    jc_rebind
        .set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(jt))
        .unwrap();
    let p_cap_2m = make_params!(
        compression::JPEG,
        16,
        16,
        3,
        8,
        SampleFormat::Uint,
        Photometric::Rgb,
        OpenOptions {
            max_single_mem_alloc: Some(2_000_000),
            max_cumulated_mem_alloc: Some(2_000_000),
            ..OpenOptions::default()
        },
    );
    let t_2m = Arc::clone(p_cap_2m.alloc_tracker.as_ref().unwrap());
    jc_rebind.setup_decode(&p_cap_2m).unwrap();
    assert_eq!(t_2m.used_bytes(), 960_640);
    jc_rebind.setup_decode(&p_uncapped).unwrap();
    assert_eq!(t_2m.used_bytes(), 0);
}

// ---------------------------------------------------------------------------
// 5. S1-T19-CONF-W3A5-001: VP8 bit writer trailing 0-byte & WebPIAppend/tiffinfo parity
// ---------------------------------------------------------------------------

#[test]
fn s1t19_conf_w3a5_001_vp8_trailing_zero_flush_and_libwebp_tiny_tiff_parity() {
    #[repr(C)]
    struct WebPIDecoder {
        _unused: [u8; 0],
    }
    type NewRgbFn = unsafe extern "C" fn(c_int, *mut u8, usize, c_int) -> *mut WebPIDecoder;
    type AppendFn = unsafe extern "C" fn(*mut WebPIDecoder, *const u8, usize) -> c_int;
    type DeleteFn = unsafe extern "C" fn(*mut WebPIDecoder);
    type DecodeIntoFn =
        unsafe extern "C" fn(*const u8, usize, *mut u8, usize, c_int) -> *mut c_void;
    let _serial = lock_test();

    let mut grad16 = vec![0u8; 16 * 16 * 3];
    for y in 0..16usize {
        for x in 0..16usize {
            let i = (y * 16 + x) * 3;
            grad16[i] = (3 + 3 * x) as u8;
            grad16[i + 1] = (3 + 5 * y) as u8;
            grad16[i + 2] = (3 + 2 * (x + y)) as u8;
        }
    }
    let opts75 = EncodeOptions {
        lossless: false,
        quality: 75.0,
        ..EncodeOptions::default()
    };
    let enc_g = encode_with_options(&grad16, 16, 16, 16 * 3, PixelFormat::Rgb, &opts75).unwrap();

    if let Ok(lib) = DynLibrary::open_first(&["libwebp.so.7", "libwebp.so"]) {
        // SAFETY: Signatures match `<webp/decode.h>`.
        let new_rgb = unsafe { lib.symbol::<NewRgbFn>("WebPINewRGB") }.unwrap();
        let append = unsafe { lib.symbol::<AppendFn>("WebPIAppend") }.unwrap();
        let delete = unsafe { lib.symbol::<DeleteFn>("WebPIDelete") }.unwrap();
        let decode_into = unsafe { lib.symbol::<DecodeIntoFn>("WebPDecodeRGBAInto") }.unwrap();

        let check = |encoded: &[u8], w: u32, h: u32| {
            let sz = (w as usize) * (h as usize) * 4;
            let stride = w.cast_signed() * 4;
            let mut buf1 = vec![0u8; sz];
            let p1 = unsafe {
                decode_into(
                    encoded.as_ptr(),
                    encoded.len(),
                    buf1.as_mut_ptr(),
                    sz,
                    stride,
                )
            };
            assert!(!p1.is_null(), "WebPDecodeRGBAInto failed for {w}x{h}");
            let mut buf2 = vec![0u8; sz];
            let idec = unsafe {
                new_rgb(1 /* MODE_RGBA */, buf2.as_mut_ptr(), sz, stride)
            };
            assert!(!idec.is_null());
            let st = unsafe { append(idec, encoded.as_ptr(), encoded.len()) };
            unsafe { delete(idec) };
            assert_eq!(st, 0, "WebPIAppend returned {st} for {w}x{h}");
        };

        check(&enc_g, 16, 16);

        let mut rng = 0x5555_1234_9999_0001u64;
        for ch in [3usize, 4] {
            let fmt = if ch == 3 {
                PixelFormat::Rgb
            } else {
                PixelFormat::Rgba
            };
            for h in 1..=16u32 {
                for w in 1..=16u32 {
                    let mut pix = vec![0u8; (w as usize) * (h as usize) * ch];
                    for y in 0..h as usize {
                        for x in 0..w as usize {
                            let i = (y * (w as usize) + x) * ch;
                            pix[i] = (3 + 3 * x + (lcg(&mut rng) as usize & 7)) as u8;
                            pix[i + 1] = (3 + 5 * y + (lcg(&mut rng) as usize & 7)) as u8;
                            pix[i + 2] = (3 + 2 * (x + y)) as u8;
                            if ch == 4 {
                                pix[i + 3] = 200u8.wrapping_add((x * 7 + y * 13) as u8);
                            }
                        }
                    }
                    for &q in &[0u32, 75, 92, 99, 100] {
                        let o = EncodeOptions {
                            lossless: false,
                            quality: q as f32,
                            ..EncodeOptions::default()
                        };
                        let enc =
                            encode_with_options(&pix, w, h, (w as usize) * ch, fmt, &o).unwrap();
                        check(&enc, w, h);
                    }
                }
            }
        }
    }

    // Verify strip and tiled WebP TIFF files via TiffFile + system /usr/bin/tiffinfo -D when available.
    let tmp_dir = std::env::temp_dir();
    let has_tiffinfo = Path::new("/usr/bin/tiffinfo").exists();
    for &(w, h, tw, th, q) in &[
        (16u32, 16u32, 0u32, 0u32, 75u32),
        (32, 16, 0, 0, 75),
        (16, 32, 0, 0, 75),
        (32, 32, 0, 0, 75),
        (64, 64, 0, 0, 75),
        (32, 32, 16, 16, 100),
    ] {
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        register_external_codecs_on_file(&mut tf);
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::WEBP]),
        )
        .unwrap();
        tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::WEBP_LEVEL, TagValue::Longs(vec![q]))
            .unwrap();

        let mut px = vec![0u8; (w as usize) * (h as usize) * 3];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * (w as usize) + x) * 3;
                px[i] = (3 + 3 * x) as u8;
                px[i + 1] = (3 + 5 * y) as u8;
                px[i + 2] = (3 + 2 * (x + y)) as u8;
            }
        }
        if tw > 0 {
            tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![tw]))
                .unwrap();
            tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![th]))
                .unwrap();
            let mut tile_buf = vec![0u8; (tw as usize) * (th as usize) * 3];
            let mut tid = 0u32;
            for ty in (0..h).step_by(th as usize) {
                for tx in (0..w).step_by(tw as usize) {
                    for ry in 0..th as usize {
                        for rx in 0..tw as usize {
                            let si = (((ty as usize + ry) * (w as usize)) + (tx as usize + rx)) * 3;
                            let di = (ry * (tw as usize) + rx) * 3;
                            tile_buf[di..di + 3].copy_from_slice(&px[si..si + 3]);
                        }
                    }
                    tf.write_encoded_tile(tid, &tile_buf).unwrap();
                    tid += 1;
                }
            }
        } else {
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
                .unwrap();
            tf.write_encoded_strip(0, &px).unwrap();
        }
        tf.write_directory().unwrap();
        let tiff_bytes = tf.into_io().into_vec();

        if has_tiffinfo {
            let path = tmp_dir.join(format!(
                "libtiff_rs_w3a5_{}_{w}x{h}_t{tw}x{th}_q{q}.tif",
                std::process::id()
            ));
            std::fs::write(&path, &tiff_bytes).unwrap();
            let out = Command::new("/usr/bin/tiffinfo")
                .arg("-D")
                .arg(&path)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&path);
            assert!(
                out.status.success(),
                "tiffinfo -D failed for {w}x{h} tile {tw}x{th} q={q}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn lerc_stage5_coverage_branches_and_sample_types() {
    let _serial = lock_test();
    // Exercise LERC2/LERC1 encode+decode across integer/float sample types and tight Deflate error branches.
    for (sf, bps, raw_bytes) in [
        (SampleFormat::Int, 8u16, vec![1i8 as u8; 16]),
        (SampleFormat::Int, 16, vec![0x01u8; 32]),
        (SampleFormat::Uint, 16, vec![0x02u8; 32]),
        (SampleFormat::Int, 32, vec![0x03u8; 64]),
        (SampleFormat::Uint, 32, vec![0x04u8; 64]),
        (SampleFormat::IeeeFp, 64, vec![0u8; 128]),
    ] {
        let opts = OpenOptions {
            max_single_mem_alloc: Some(2_000_000),
            max_cumulated_mem_alloc: Some(2_000_000),
            ..OpenOptions::default()
        };
        let p = make_params!(
            compression::LERC,
            4,
            4,
            1,
            bps,
            sf,
            Photometric::MinIsBlack,
            opts,
        );
        let mut lc = LercCodec::new();
        lc.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(6))
            .unwrap();
        let mut enc = Vec::new();
        lc.encode_strip_or_tile(&p, &raw_bytes, &mut enc).unwrap();
        let mut dec = vec![0u8; raw_bytes.len()];
        assert_eq!(
            lc.decode_strip_or_tile(&p, &enc, &mut dec).unwrap(),
            raw_bytes.len()
        );
    }

    // Exercise capped u8 LERC2V6 decode (false branch of float/double bitplane check).
    let opts_ok = OpenOptions {
        max_single_mem_alloc: Some(1_000_000),
        max_cumulated_mem_alloc: Some(1_000_000),
        ..OpenOptions::default()
    };
    let p_v6_u8 = make_params!(
        compression::LERC,
        32,
        32,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        opts_ok.clone(),
    );
    let mut lc_u8 = LercCodec::new();
    lc_u8
        .set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(6))
        .unwrap();
    let v6_in: Vec<u8> = (0..1024usize).map(|i| ((i * 37) ^ 0x5A) as u8).collect();
    let mut v6_none_blob = Vec::new();
    lc_u8
        .encode_strip_or_tile(&p_v6_u8, &v6_in, &mut v6_none_blob)
        .unwrap();
    let mut out_1k = vec![0u8; 1024];
    assert_eq!(
        lc_u8
            .decode_strip_or_tile(&p_v6_u8, &v6_none_blob, &mut out_1k)
            .unwrap(),
        1024
    );

    // Unsupported AddCompression::None input exceeding remaining cumulated cap (`input.len() > cap`).
    let opts_tight_cum = OpenOptions {
        max_single_mem_alloc: None,
        max_cumulated_mem_alloc: Some(u64::try_from(v6_none_blob.len() - 1).unwrap()),
        ..OpenOptions::default()
    };
    let mut p_tight = make_params!(
        compression::LERC,
        32,
        32,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        opts_tight_cum,
    );
    p_tight.alloc_tracker = Some(Arc::new(AllocTracker::new(&p_tight.open_options)));
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_tight, &v6_none_blob, &mut out_1k),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // Deflate secondary decompress branches (`g_add_dec_ws_a` OOM, `max_blob == 0` probe limit, NeedDict/BufError, OOM on reserve).
    let mut lc_def = LercCodec::new();
    lc_def
        .set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(1))
        .unwrap();
    let p_64_u8 = make_params!(
        compression::LERC,
        64,
        64,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        opts_ok,
    );
    let in_64: Vec<u8> = (0..4096usize)
        .map(|i| ((i * 73) ^ (i >> 3)) as u8)
        .collect();
    let mut def_blob = Vec::new();
    lc_def
        .encode_strip_or_tile(&p_64_u8, &in_64, &mut def_blob)
        .unwrap();
    let mut out_4k = vec![0u8; 4096];

    // 1) `cap = 4096` -> `g_add_dec_ws_a.resize(74_240)?` fails.
    let opts_4k = OpenOptions {
        max_cumulated_mem_alloc: Some(4096),
        ..OpenOptions::default()
    };
    let p_4k = make_params!(
        compression::LERC,
        64,
        64,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        opts_4k,
    );
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_4k, &def_blob, &mut out_4k),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 2) Exhaust cumulated budget down to 0 right after `(ws_a + ws_b = 111_616)` so `max_blob == 0`.
    let opts_exact0 = OpenOptions {
        max_cumulated_mem_alloc: Some(120_000),
        ..OpenOptions::default()
    };
    let t_exact0 = Arc::new(AllocTracker::new(&opts_exact0));
    let hold0 = t_exact0.try_alloc(120_000 - 111_616).unwrap();
    let mut p_exact0 = make_params!(
        compression::LERC,
        64,
        64,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        opts_exact0,
    );
    p_exact0.alloc_tracker = Some(Arc::clone(&t_exact0));
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_exact0, &def_blob, &mut out_4k),
        Err(TiffError::CodecError(_))
    ));
    drop(hold0);

    // 3) `StreamStatus::BufError` (truncated zlib stream) & `StreamStatus::NeedDict` under capped tracker.
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_64_u8, &[0x78, 0x9C], &mut out_4k),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(
            &p_64_u8,
            &[0x78, 0xBB, 0x00, 0x00, 0x00, 0x01],
            &mut out_4k,
        ),
        Err(TiffError::CodecError(_))
    ));

    // 4) Allocator OOM injection inside `decompress_deflate_exact` (`try_reserve_codec` on init_cap).
    let oom_def = with_oom_at(4096, || {
        LercCodec::new().decode_strip_or_tile(&p_64_u8, &def_blob, &mut out_4k)
    });
    assert!(oom_def.is_err());
}
