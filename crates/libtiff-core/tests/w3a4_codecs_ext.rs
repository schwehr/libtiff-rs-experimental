// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression tests for `SAFE-S1T19-W3R3-001..004`: peak heap tracking (`GlobalAlloc <= 1.00x`)
//! across `WebpCodec`/`vp8l`, `JpegCodec` (`raw_mcu`/12-bit/16-bit/`set_option`), `JbigCodec`/`jbig1-rs`,
//! and `LercCodec` (Zstd levels + LERC1 decode).

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jbig1_rs::{JbigError, encode_t85_strip, encode_t85_strip_with_limit};
use jpeg_rs::raw_mcu_buffer_len;
use lerc_rs::AddCompression;
use lerc_rs::lerc1::encode_lerc1;
use libtiff_core::codec_bridge::{CodecOptionValue, RasterCodec};
use libtiff_core::codecs::Codec;
use libtiff_core::codecs::CodecParams;
use libtiff_core::codecs::jbig::JbigCodec;
use libtiff_core::codecs::jpeg::{JPEGCOLORMODE_RAW, JpegCodec};
use libtiff_core::codecs::lerc::LercCodec;
use libtiff_core::codecs::webp::WebpCodec;
use libtiff_core::common::{
    AllocTracker, OpenOptions, Photometric, SampleFormat, TiffError, compression,
};
use libtiff_core::tags::tag_ids;

struct PeakAlloc;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static PEAK_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_SCOPE: Cell<bool> = const { Cell::new(false) };
}

fn in_tracked_scope() -> bool {
    IN_SCOPE.try_with(Cell::get).unwrap_or(false)
}

unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && in_tracked_scope() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if in_tracked_scope() {
            let _ = LIVE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(layout.size()))
            });
        }
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() && in_tracked_scope() {
            let live = if new_size >= layout.size() {
                LIVE.fetch_add(new_size - layout.size(), Ordering::Relaxed)
                    + (new_size - layout.size())
            } else {
                let d = layout.size() - new_size;
                LIVE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(d))
                })
                .map_or(0, |prev| prev.saturating_sub(d))
            };
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        out
    }
}

#[global_allocator]
static GLOBAL_ALLOC: PeakAlloc = PeakAlloc;

struct ScopeGuard;

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        IN_SCOPE.with(|c| c.set(false));
    }
}

fn measure_peak<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let _guard = PEAK_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    LIVE.store(0, Ordering::SeqCst);
    PEAK.store(0, Ordering::SeqCst);
    let scope = ScopeGuard;
    IN_SCOPE.with(|c| c.set(true));
    let res = f();
    drop(scope);
    (res, PEAK.load(Ordering::SeqCst))
}

fn measure_peak_fresh_thread<R: Send + 'static>(
    f: impl FnOnce() -> R + Send + 'static,
) -> (R, usize) {
    let _guard = PEAK_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::thread::spawn(move || {
        LIVE.store(0, Ordering::SeqCst);
        PEAK.store(0, Ordering::SeqCst);
        let scope = ScopeGuard;
        IN_SCOPE.with(|c| c.set(true));
        let res = f();
        drop(scope);
        (res, PEAK.load(Ordering::SeqCst))
    })
    .join()
    .unwrap()
}

fn prng_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = vec![0u8; len];
    for b in &mut out {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = u8::try_from((s >> 24) & 0xFF).unwrap();
    }
    out
}

fn capped_params(scheme: u16, w: u32, h: u32, bps: u16, spp: u16, cap: u64) -> CodecParams {
    let mut p = CodecParams::for_strip(scheme, w, h, bps, spp).unwrap();
    p.open_options.max_single_mem_alloc = Some(cap);
    p.open_options.max_cumulated_mem_alloc = Some(cap);
    p.alloc_tracker = Some(p.resolved_tracker().unwrap());
    p
}

fn assert_alloc_err<T: core::fmt::Debug>(res: &libtiff_core::common::Result<T>) {
    assert!(
        matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
        "expected AllocationLimitExceeded, got {res:?}"
    );
}

#[test]
fn s1t19_w3r3_001_webp_workspace_and_vp8l_pair_threshold() {
    struct Case {
        name: &'static str,
        w: u32,
        h: u32,
        spp: u16,
        lossless: bool,
        level: i32,
        cap: u64,
        expect_ok: bool,
        single_channel: bool,
    }

    let cases = [
        Case {
            name: "31x31 rgba lossy 256K",
            w: 31,
            h: 31,
            spp: 4,
            lossless: false,
            level: 75,
            cap: 256 * 1024,
            expect_ok: true,
            single_channel: false,
        },
        Case {
            name: "64x64 rgba lossy 256K",
            w: 64,
            h: 64,
            spp: 4,
            lossless: false,
            level: 75,
            cap: 256 * 1024,
            expect_ok: false,
            single_channel: false,
        },
        Case {
            name: "512x512 noisy rgba lossy 9.2M",
            w: 512,
            h: 512,
            spp: 4,
            lossless: false,
            level: 75,
            cap: 9_200_000,
            expect_ok: false,
            single_channel: false,
        },
        Case {
            name: "256x256 noisy rgba lossy 3.2M",
            w: 256,
            h: 256,
            spp: 4,
            lossless: false,
            level: 75,
            cap: 3_200_000,
            expect_ok: false,
            single_channel: false,
        },
        Case {
            name: "512x512 rgb lossy 2.15M",
            w: 512,
            h: 512,
            spp: 3,
            lossless: false,
            level: 75,
            cap: 2_150_000,
            expect_ok: false,
            single_channel: false,
        },
        Case {
            name: "512x512 rgb lossy 3.5M pass",
            w: 512,
            h: 512,
            spp: 3,
            lossless: false,
            level: 75,
            cap: 3_500_000,
            expect_ok: true,
            single_channel: false,
        },
        Case {
            name: "256x256 single-channel ll100 3.5M",
            w: 256,
            h: 256,
            spp: 3,
            lossless: true,
            level: 100,
            cap: 3_500_000,
            expect_ok: false,
            single_channel: true,
        },
        Case {
            name: "512x512 lossless rgba 100 7.4M",
            w: 512,
            h: 512,
            spp: 4,
            lossless: true,
            level: 100,
            cap: 7_400_000,
            expect_ok: false,
            single_channel: false,
        },
    ];

    for tc in cases {
        let data = if tc.single_channel {
            let mut v = vec![0u8; (tc.w * tc.h * u32::from(tc.spp)) as usize];
            for (i, ch) in v.chunks_exact_mut(usize::from(tc.spp)).enumerate() {
                let g = u8::try_from(i & 0xFF).unwrap();
                ch[0] = g;
                ch[1] = g;
                ch[2] = g;
                if tc.spp == 4 {
                    ch[3] = 255;
                }
            }
            v
        } else {
            prng_bytes((tc.w * tc.h * u32::from(tc.spp)) as usize, 12345)
        };
        let mut c = WebpCodec::new();
        c.set_option(
            tag_ids::WEBP_LOSSLESS,
            &CodecOptionValue::U32(u32::from(tc.lossless)),
        )
        .unwrap();
        c.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(tc.level))
            .unwrap();
        let mut p = capped_params(compression::WEBP, tc.w, tc.h, 8, tc.spp, tc.cap);
        p.photometric = Photometric::Rgb;
        c.setup_encode(&p).unwrap();

        let mut encoded = Vec::new();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &data, &mut encoded));
        assert!(
            peak as u64 <= tc.cap,
            "{}: peak {} exceeded cap {}",
            tc.name,
            peak,
            tc.cap
        );
        if tc.expect_ok {
            res.unwrap();
            assert!(!encoded.is_empty());
        } else {
            assert_alloc_err(&res);
            if tc.name == "64x64 rgba lossy 256K" {
                assert_eq!(peak, 0, "64x64 rgba must reject pre-call with zero alloc");
            }
        }
    }

    // Cover lossless effort arms (eff=0, 2, 4, 9) and <1024 vs >=1024 pixels with single_channel toggles.
    for (w, h, spp, lvl, single_ch) in [
        (16u32, 16u32, 4u16, 0i32, false),
        (32, 32, 3, 20, true),
        (32, 32, 4, 40, false),
        (32, 32, 4, 100, true),
    ] {
        let len = (w * h * u32::from(spp)) as usize;
        let data = if single_ch {
            let mut v = vec![0u8; len];
            for (i, px) in v.chunks_exact_mut(usize::from(spp)).enumerate() {
                let g = u8::try_from((i * 3) & 0xFF).unwrap();
                px[0] = g;
                px[1] = g;
                px[2] = g;
                if spp == 4 {
                    px[3] = 255;
                }
            }
            v
        } else {
            prng_bytes(len, 9001 + u64::from(w))
        };
        let mut c = WebpCodec::new();
        c.set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::U32(1))
            .unwrap();
        c.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(lvl))
            .unwrap();
        let mut p = capped_params(compression::WEBP, w, h, 8, spp, 8 * 1024 * 1024);
        p.photometric = Photometric::Rgb;
        c.setup_encode(&p).unwrap();
        let mut out = Vec::new();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &data, &mut out));
        res.unwrap();
        assert!(peak <= 8 * 1024 * 1024);
    }
}

#[test]
fn s1t19_w3r3_002_jpeg_raw_mcu_12bit_and_16bit_lossless_budgets() {
    // 1. 512x512 Raw YCbCr u8 q=100 under 700K & 900K (plus passing cap).
    let mcu_len = raw_mcu_buffer_len(512, 512, 2, 2).unwrap();
    let raw_ycbcr8 = prng_bytes(mcu_len, 42);
    for cap in [700_000u64, 900_000u64] {
        let mut c = JpegCodec::new();
        c.set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::I32(100))
            .unwrap();
        let mut p = capped_params(compression::JPEG, 512, 512, 8, 3, cap);
        p.photometric = Photometric::YCbCr;
        c.setup_encode(&p).unwrap();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &raw_ycbcr8, &mut Vec::new()));
        assert_alloc_err(&res);
        assert!(peak as u64 <= cap, "raw YCbCr u8 peak {peak} > {cap}");
    }
    {
        let cap = 3_500_000u64;
        let mut c = JpegCodec::new();
        let mut p = capped_params(compression::JPEG, 512, 512, 8, 3, cap);
        p.photometric = Photometric::YCbCr;
        c.setup_encode(&p).unwrap();
        let mut out = Vec::new();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &raw_ycbcr8, &mut out));
        res.unwrap();
        assert!(peak as u64 <= cap, "raw YCbCr u8 pass peak {peak} > {cap}");
    }

    // 2. 512x512 12-bit ExtSeq under 4.9M (+ passing cap).
    {
        let cap = 4_900_000u64;
        let mut c = JpegCodec::new();
        c.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
            .unwrap();
        let mut p = capped_params(compression::JPEG, 512, 512, 12, 3, cap);
        p.photometric = Photometric::Rgb;
        let input_len = 512 * (512 * 3 * 12usize).div_ceil(8);
        let raw12 = prng_bytes(input_len, 77);
        c.setup_encode(&p).unwrap();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &raw12, &mut Vec::new()));
        assert_alloc_err(&res);
        assert!(peak as u64 <= cap, "12-bit extseq peak {peak} > {cap}");

        let pass_cap = 12_000_000u64;
        let mut p_ok = capped_params(compression::JPEG, 512, 512, 12, 3, pass_cap);
        p_ok.photometric = Photometric::Rgb;
        let mut out = Vec::new();
        let (res_ok, peak_ok) = measure_peak(|| c.encode_strip_or_tile(&p_ok, &raw12, &mut out));
        res_ok.unwrap();
        assert!(
            peak_ok as u64 <= pass_cap,
            "12-bit extseq pass peak {peak_ok} > {pass_cap}"
        );
    }

    // 3. 512x512 Raw YCbCr 12-bit under 2.5M (+ passing cap).
    {
        let cap = 2_500_000u64;
        let mut c = JpegCodec::new();
        c.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
            .unwrap();
        let mut p = capped_params(compression::JPEG, 512, 512, 12, 3, cap);
        p.photometric = Photometric::YCbCr;
        let raw12_mcu = prng_bytes((mcu_len * 12).div_ceil(8), 88);
        c.setup_encode(&p).unwrap();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &raw12_mcu, &mut Vec::new()));
        assert_alloc_err(&res);
        assert!(peak as u64 <= cap, "raw YCbCr 12-bit peak {peak} > {cap}");

        let pass_cap = 6_000_000u64;
        let mut p_ok = capped_params(compression::JPEG, 512, 512, 12, 3, pass_cap);
        p_ok.photometric = Photometric::YCbCr;
        let mut out = Vec::new();
        let (res_ok, peak_ok) =
            measure_peak(|| c.encode_strip_or_tile(&p_ok, &raw12_mcu, &mut out));
        res_ok.unwrap();
        assert!(
            peak_ok as u64 <= pass_cap,
            "raw YCbCr 12-bit pass peak {peak_ok} > {pass_cap}"
        );
    }

    // 4. 512x512 16-bit Lossless under 6.4M (+ passing cap + pre-filled output branch).
    {
        let cap = 6_400_000u64;
        let mut c = JpegCodec::new();
        c.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
            .unwrap();
        let mut p = capped_params(compression::JPEG, 512, 512, 16, 3, cap);
        p.photometric = Photometric::Rgb;
        let raw16 = prng_bytes(512 * 512 * 3 * 2, 99);
        c.setup_encode(&p).unwrap();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &raw16, &mut Vec::new()));
        assert_alloc_err(&res);
        assert!(peak as u64 <= cap, "16-bit lossless peak {peak} > {cap}");

        let pass_cap = 10_000_000u64;
        let mut p_ok = capped_params(compression::JPEG, 512, 512, 16, 3, pass_cap);
        p_ok.photometric = Photometric::Rgb;
        let mut out = Vec::new();
        let (res_ok, peak_ok) = measure_peak(|| c.encode_strip_or_tile(&p_ok, &raw16, &mut out));
        res_ok.unwrap();
        assert!(
            peak_ok as u64 <= pass_cap,
            "16-bit lossless pass peak {peak_ok} > {pass_cap}"
        );
    }
    {
        // Pre-filled output exercises `!output.is_empty()` in cum_cap & finish_guarded_output.
        let cap = 256 * 1024u64;
        let mut c = JpegCodec::new();
        c.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
            .unwrap();
        let mut p = capped_params(compression::JPEG, 16, 16, 16, 1, cap);
        p.photometric = Photometric::MinIsBlack;
        c.setup_encode(&p).unwrap();
        let mut out = vec![0xAAu8; 32];
        let (res, peak) =
            measure_peak(|| c.encode_strip_or_tile(&p, &prng_bytes(512, 11), &mut out));
        res.unwrap();
        assert!(peak as u64 <= cap);
        assert!(out.len() > 32);
    }
}

#[test]
fn s1t19_w3r3_003_jbig_encode_and_lerc_zstd_lerc1_budgets() {
    // JBIG: 2048x2048 zero under 4 KiB -> Err with peak == 0.
    {
        let mut c = JbigCodec::new();
        let zero = vec![0u8; (2048 / 8) * 2048];
        let p = capped_params(compression::JBIG, 2048, 2048, 1, 1, 4096);
        c.setup_encode(&p).unwrap();
        let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &zero, &mut Vec::new()));
        assert_alloc_err(&res);
        assert_eq!(peak, 0);
    }

    // JBIG: 512x512 noisy under tight caps (<= 1.00x) and passing cap.
    {
        let mut c = JbigCodec::new();
        let noisy = prng_bytes((512 / 8) * 512, 555);
        for cap in [16_384u64, 24_576, 40_960] {
            let p = capped_params(compression::JBIG, 512, 512, 1, 1, cap);
            c.setup_encode(&p).unwrap();
            let (res, peak) = measure_peak(|| c.encode_strip_or_tile(&p, &noisy, &mut Vec::new()));
            assert_alloc_err(&res);
            assert!(peak as u64 <= cap, "jbig peak {peak} > cap {cap}");
        }
        let pass_cap = 102_400u64;
        let p_ok = capped_params(compression::JBIG, 512, 512, 1, 1, pass_cap);
        c.setup_encode(&p_ok).unwrap();
        let mut out = Vec::new();
        let (res_ok, peak_ok) = measure_peak(|| c.encode_strip_or_tile(&p_ok, &noisy, &mut out));
        res_ok.unwrap();
        assert!(peak_ok as u64 <= pass_cap);

        // Pre-filled output covers `else { out_guard.reserve_exact(...) }` branch in jbig.rs.
        let p_small = capped_params(compression::JBIG, 16, 4, 1, 1, pass_cap);
        c.setup_encode(&p_small).unwrap();
        let mut pre = vec![0x55u8; 16];
        c.encode_strip_or_tile(&p_small, &noisy[..8], &mut pre)
            .unwrap();
        assert!(pre.len() > 16);
    }

    // Direct jbig1-rs encode_t85_strip_with_limit checks.
    {
        let raw = prng_bytes((64 / 8) * 32, 33);
        let full = encode_t85_strip(&raw, 64, 32, false, false).unwrap();
        assert!(matches!(
            encode_t85_strip_with_limit(&raw, 64, 32, false, false, Some(10)),
            Err(JbigError::OutputLimitExceeded { limit: 10 })
        ));
        assert!(matches!(
            encode_t85_strip_with_limit(&raw, 64, 32, false, false, Some(full.len() - 1)),
            Err(JbigError::OutputLimitExceeded { .. })
        ));
        assert_eq!(
            encode_t85_strip_with_limit(&raw, 64, 32, false, false, Some(full.len())).unwrap(),
            full
        );
    }

    // LERC Zstd across all strategy ranges (levels -5..=22) on fresh threads so Zstd TLS_CCTX starts cold.
    let small_u8 = prng_bytes(128 * 128, 701);
    for lvl in [-5i32, 0, 1, 2, 3, 4, 6, 8, 10, 14, 15, 16, 19, 22] {
        let cap = 20_000_000u64;
        let mut lc = LercCodec::new();
        lc.set_option(
            tag_ids::LERC_ADD_COMPRESSION,
            &CodecOptionValue::U32(AddCompression::Zstd as u32),
        )
        .unwrap();
        lc.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(lvl))
            .unwrap();
        let p = capped_params(compression::LERC, 128, 128, 8, 1, cap);
        lc.setup_encode(&p).unwrap();
        let data = small_u8.clone();
        let (res, peak) =
            measure_peak_fresh_thread(move || lc.encode_strip_or_tile(&p, &data, &mut Vec::new()));
        res.unwrap();
        assert!(
            peak as u64 <= cap,
            "lerc zstd lvl {lvl} peak {peak} > {cap}"
        );
    }

    // LERC u8 512x512 Zstd level 8 & 19 (input_len >= 65_536) under passing caps on fresh threads.
    {
        let u8_data = prng_bytes(512 * 512, 709);
        for (lvl, cap, expect_ok) in [(8i32, 12_000_000u64, true), (19, 16_000_000, true)] {
            let mut lc = LercCodec::new();
            lc.set_option(
                tag_ids::LERC_ADD_COMPRESSION,
                &CodecOptionValue::U32(AddCompression::Zstd as u32),
            )
            .unwrap();
            lc.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(lvl))
                .unwrap();
            let p = capped_params(compression::LERC, 512, 512, 8, 1, cap);
            lc.setup_encode(&p).unwrap();
            let data = u8_data.clone();
            let (res, peak) = measure_peak_fresh_thread(move || {
                lc.encode_strip_or_tile(&p, &data, &mut Vec::new())
            });
            assert_eq!(res.is_ok(), expect_ok);
            assert!(
                peak as u64 <= cap,
                "lerc u8 512x512 lvl {lvl} peak {peak} > {cap}"
            );
        }
    }

    // LERC2 i8 (DataType::Char) capped decode still works alongside LERC1 version==0 guards.
    {
        let mut lc_i8 = LercCodec::new();
        let mut p_i8 = capped_params(compression::LERC, 32, 32, 8, 1, 256 * 1024);
        p_i8.sample_format = SampleFormat::Int;
        lc_i8.setup_encode(&p_i8).unwrap();
        let raw_i8 = prng_bytes(32 * 32, 811);
        let mut enc_i8 = Vec::new();
        lc_i8
            .encode_strip_or_tile(&p_i8, &raw_i8, &mut enc_i8)
            .unwrap();
        lc_i8.setup_decode(&p_i8).unwrap();
        let mut dec_i8 = vec![0u8; 32 * 32];
        assert_eq!(
            lc_i8
                .decode_strip_or_tile(&p_i8, &enc_i8, &mut dec_i8)
                .unwrap(),
            32 * 32
        );
        assert_eq!(dec_i8, raw_i8);
    }

    // LERC f32 512x512 Zstd level 19 under tight caps.
    {
        let mut lc = LercCodec::new();
        lc.set_option(
            tag_ids::LERC_ADD_COMPRESSION,
            &CodecOptionValue::U32(AddCompression::Zstd as u32),
        )
        .unwrap();
        lc.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(19))
            .unwrap();
        let f32_data = prng_bytes(512 * 512 * 4, 777);
        for cap in [2_000_000u64, 8_000_000, 15_000_000] {
            let mut p = capped_params(compression::LERC, 512, 512, 32, 1, cap);
            p.sample_format = SampleFormat::IeeeFp;
            lc.setup_encode(&p).unwrap();
            let (res, peak) =
                measure_peak(|| lc.encode_strip_or_tile(&p, &f32_data, &mut Vec::new()));
            assert_alloc_err(&res);
            assert!(peak as u64 <= cap, "lerc f32 zstd19 peak {peak} > {cap}");
        }
    }

    // LERC1 f32 512x512 decode under tight & passing caps.
    {
        let fvals: Vec<f32> = (0..512 * 512)
            .map(|i| f32::from(u16::try_from(i % 1000).unwrap()) * 0.25)
            .collect();
        let l1_blob = encode_lerc1(&fvals, 512, 512, None, 0.0).unwrap();
        let mut lc1 = LercCodec::new();
        for (cap, expect_ok) in [
            (512 * 1024u64, false),
            (2_000_000, false),
            (3_000_000, true),
        ] {
            let mut p = capped_params(compression::LERC, 512, 512, 32, 1, cap);
            p.sample_format = SampleFormat::IeeeFp;
            lc1.setup_decode(&p).unwrap();
            let mut out = vec![0u8; 512 * 512 * 4];
            let (res, peak) = measure_peak(|| lc1.decode_strip_or_tile(&p, &l1_blob, &mut out));
            assert!(peak as u64 <= cap, "lerc1 f32 decode peak {peak} > {cap}");
            if expect_ok {
                assert_eq!(res.unwrap(), 512 * 512 * 4);
            } else {
                assert_alloc_err(&res);
            }
        }
    }
}

#[test]
fn s1t19_w3r3_004_jpeg_set_option_and_tracked_bytes_option() {
    // Capture valid JPEGTABLES from setup_encode.
    let mut src = JpegCodec::new();
    let mut enc_p = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
    enc_p.photometric = Photometric::Rgb;
    src.setup_encode(&enc_p).unwrap();
    let Some(CodecOptionValue::Bytes(valid_tables)) = src.get_option(tag_ids::JPEGTABLES) else {
        panic!("expected JPEGTABLES bytes");
    };

    // 1. After setup_decode with tight cap, set_option(JPEGTABLES) enforces tracker with zero leak.
    let mut dec = JpegCodec::new();
    let mut dec_p = capped_params(compression::JPEG, 16, 16, 8, 3, 64);
    dec_p.photometric = Photometric::Rgb;
    dec.setup_decode(&dec_p).unwrap();
    let huge = vec![0xFFu8; 1024];
    let (res, peak) =
        measure_peak(|| dec.set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(huge)));
    assert_alloc_err(&res);
    assert_eq!(peak, 0);

    // 2. setup_encode after set_option(JPEGTABLES) checks existing tables against new capped tracker.
    let mut c2 = JpegCodec::new();
    c2.set_option(
        tag_ids::JPEGTABLES,
        &CodecOptionValue::Bytes(valid_tables.clone()),
    )
    .unwrap();
    let mut p_tiny = capped_params(compression::JPEG, 16, 16, 8, 3, 64);
    p_tiny.photometric = Photometric::Rgb;
    assert_alloc_err(&c2.setup_encode(&p_tiny));
    let mut p_tiny_dec = capped_params(compression::JPEG, 16, 16, 8, 3, 64);
    p_tiny_dec.photometric = Photometric::Rgb;
    assert_alloc_err(&c2.setup_decode(&p_tiny_dec));

    // 3. set_bytes_option_tracked for YCBCRSUBSAMPLING & unknown tags allocates 0 bytes on stack/heap.
    let tracker64 = Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(64),
        max_cumulated_mem_alloc: Some(64),
        ..OpenOptions::default()
    }));
    let big_unknown = vec![0xAAu8; 128 * 1024];
    let (res_unk, peak_unk) =
        measure_peak(|| dec.set_bytes_option_tracked(99_999, &big_unknown, true, &tracker64));
    assert!(!res_unk.unwrap());
    assert_eq!(peak_unk, 0);

    assert!(
        dec.set_bytes_option_tracked(tag_ids::YCBCRSUBSAMPLING, &[2, 2], true, &tracker64)
            .unwrap()
    );
    assert!(
        dec.set_bytes_option_tracked(tag_ids::YCBCRSUBSAMPLING, &[2], true, &tracker64)
            .is_err()
    );

    // 4. Setting valid tables within tracker succeeds, empty clears, invalid type errors, cleanup resets tracker.
    let tracker8k = Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(8192),
        max_cumulated_mem_alloc: Some(8192),
        ..OpenOptions::default()
    }));
    let mut p_ok = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
    p_ok.photometric = Photometric::Rgb;
    p_ok.alloc_tracker = Some(tracker8k);
    dec.setup_decode(&p_ok).unwrap();
    assert!(
        dec.set_option(
            tag_ids::JPEGTABLES,
            &CodecOptionValue::Bytes(valid_tables.clone())
        )
        .unwrap()
    );
    assert!(
        dec.set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(Vec::new()))
            .unwrap()
    );
    assert!(
        dec.set_option(
            tag_ids::JPEGTABLES,
            &CodecOptionValue::I32(JPEGCOLORMODE_RAW)
        )
        .is_err()
    );
    dec.cleanup();
    assert!(
        dec.set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(valid_tables))
            .unwrap()
    );
}
