// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Integration tests verifying `DecodeOptions::max_memory_bytes` accurately bounds peak live
//! heap allocations under a custom `#[global_allocator]`, including narrow `65500x1` and
//! `1x65500` images across streaming `SOF0`/`SOF1`, buffered `SOF2`/`Ns=1`, `SOF3` lossless,
//! and `decode_raw_mcu`.

#![allow(unsafe_code)]

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use jpeg_rs::{
    ColorSpace, DecodeOptions, EncodeConfig, EncodingMode, JpegError, Subsampling, decode_raw_mcu,
    decode_raw_planar, decode_with_options, encode_u8, encode_u16,
};

static OOM_FAIL_NTH: AtomicUsize = AtomicUsize::new(0);
static OOM_MIN_BYTES: AtomicUsize = AtomicUsize::new(16385);

struct OomGuard;
impl Drop for OomGuard {
    fn drop(&mut self) {
        OOM_FAIL_NTH.store(0, Ordering::SeqCst);
    }
}

fn should_inject_oom(size: usize) -> bool {
    if size < OOM_MIN_BYTES.load(Ordering::Relaxed) {
        return false;
    }
    let mut cur = OOM_FAIL_NTH.load(Ordering::Relaxed);
    while cur > 0 {
        match OOM_FAIL_NTH.compare_exchange_weak(cur, cur - 1, Ordering::SeqCst, Ordering::Relaxed)
        {
            Ok(_) => return cur == 1,
            Err(next) => cur = next,
        }
    }
    false
}

struct PeakTracker {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl PeakTracker {
    const fn new() -> Self {
        Self {
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    fn record_add(&self, bytes: usize) {
        let now = self.live.fetch_add(bytes, Ordering::SeqCst) + bytes;
        self.peak.fetch_max(now, Ordering::SeqCst);
    }

    fn record_sub(&self, bytes: usize) {
        let prev = self.live.fetch_sub(bytes, Ordering::SeqCst);
        debug_assert!(prev >= bytes);
    }

    fn measure<T>(&self, f: impl FnOnce() -> T) -> (T, usize) {
        let base = self.live.load(Ordering::SeqCst);
        self.peak.store(base, Ordering::SeqCst);
        let out = f();
        let peak_delta = self.peak.load(Ordering::SeqCst).saturating_sub(base);
        (out, peak_delta)
    }
}

#[global_allocator]
static ALLOC: TrackedSystemAlloc = TrackedSystemAlloc;

static TRACKER: PeakTracker = PeakTracker::new();

struct TrackedSystemAlloc;

// SAFETY: Delegates allocation tracking and synthetic OOM injection cleanly to `System`, upholding all `GlobalAlloc` layout, alignment, and null-return invariants.
unsafe impl GlobalAlloc for TrackedSystemAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_inject_oom(layout.size()) {
            return core::ptr::null_mut();
        }
        // SAFETY: `layout` satisfies the caller-enforced `GlobalAlloc::alloc` preconditions and is forwarded unchanged to `System`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            TRACKER.record_add(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by `System` with `layout` via this wrapper, so passing both to `System::dealloc` satisfies `GlobalAlloc::dealloc` preconditions.
        unsafe { System.dealloc(ptr, layout) };
        TRACKER.record_sub(layout.size());
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_inject_oom(layout.size()) {
            return core::ptr::null_mut();
        }
        // SAFETY: `layout` satisfies the caller-enforced `GlobalAlloc::alloc_zeroed` preconditions and is forwarded unchanged to `System`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            TRACKER.record_add(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, old_layout: Layout, new_size: usize) -> *mut u8 {
        if should_inject_oom(new_size) {
            return core::ptr::null_mut();
        }
        // SAFETY: `ptr` and `old_layout` came from `System` and `new_size` satisfies `GlobalAlloc::realloc` preconditions when forwarded unchanged to `System`.
        let new_ptr = unsafe { System.realloc(ptr, old_layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= old_layout.size() {
                TRACKER.record_add(new_size - old_layout.size());
            } else {
                TRACKER.record_sub(old_layout.size() - new_size);
            }
        }
        new_ptr
    }
}

fn gen_rgb_pattern(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    for (i, b) in out.iter_mut().enumerate() {
        *b = i.wrapping_mul(37).to_le_bytes()[0];
    }
    out
}

fn gen_cmyk_pattern(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    for (i, b) in out.iter_mut().enumerate() {
        *b = i.wrapping_mul(53).to_le_bytes()[0];
    }
    out
}

fn check_bounded_decode<T>(
    tight_limit: usize,
    generous_limit: usize,
    label: &str,
    mut run: impl FnMut(usize) -> jpeg_rs::Result<T>,
) {
    let err = run(tight_limit)
        .err()
        .unwrap_or_else(|| panic!("{label}: expected LimitExceeded at tight_limit={tight_limit}"));
    assert!(
        matches!(err, JpegError::LimitExceeded(_)),
        "{label}: unexpected error at tight_limit={tight_limit}: {err:?}"
    );

    let (res, peak) = TRACKER.measure(|| run(generous_limit));
    assert!(
        res.is_ok(),
        "{label}: expected Ok at generous_limit={generous_limit}, got {:?}",
        res.err()
    );
    drop(res);
    assert!(
        peak <= generous_limit,
        "{label}: GlobalAlloc peak {peak} exceeded max_memory_bytes {generous_limit}"
    );
}

#[test]
fn max_memory_bytes_bounds_live_allocations_on_extreme_aspect_frames() {
    // 1. Streaming SOF0 8-bit 4:2:0 65500x1 (~196 KB output, ~1.8 MB strip+upsample+held scratch)
    let rgb_wide = gen_rgb_pattern(65500, 1);
    let sof0_wide = encode_u8(
        &rgb_wide,
        &EncodeConfig::new(65500, 1, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_optimize_huffman(false),
    )
    .unwrap();
    check_bounded_decode(512 * 1024, 3 * 1024 * 1024, "SOF0 65500x1 4:2:0", |lim| {
        decode_with_options(
            &sof0_wide,
            &DecodeOptions {
                max_memory_bytes: lim,
                ..DecodeOptions::default()
            },
        )
    });

    // 2. Streaming SOF0 8-bit 4:2:0 1x65500 (note 4094 vertical MCUs -> ~196 KB output)
    let rgb_tall = gen_rgb_pattern(1, 65500);
    let sof0_tall = encode_u8(
        &rgb_tall,
        &EncodeConfig::new(1, 65500, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_optimize_huffman(false),
    )
    .unwrap();
    check_bounded_decode(128 * 1024, 512 * 1024, "SOF0 1x65500 4:2:0", |lim| {
        decode_with_options(
            &sof0_tall,
            &DecodeOptions {
                max_memory_bytes: lim,
                ..DecodeOptions::default()
            },
        )
    });

    // 3. Streaming SOF1 12-bit 4:2:0 65500x1 (~393 KB output, ~3.6 MB 16-bit strip+scratch)
    let rgb12_wide: Vec<u16> = rgb_wide.iter().map(|&b| u16::from(b) << 4).collect();
    let sof1_wide_12 = encode_u16(
        &rgb12_wide,
        &EncodeConfig::new(65500, 1, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_subsampling(Subsampling::S420)
            .with_optimize_huffman(false),
    )
    .unwrap();
    check_bounded_decode(
        1024 * 1024,
        5 * 1024 * 1024,
        "SOF1 12b 65500x1 4:2:0",
        |lim| {
            decode_with_options(
                &sof1_wide_12,
                &DecodeOptions {
                    max_memory_bytes: lim,
                    ..DecodeOptions::default()
                },
            )
        },
    );

    // 4. Streaming 4-component 65500x1 Custom([(1,2),(1,1),(1,1),(1,1)]) with held_full_rows[1..4]
    let cmyk_wide = gen_cmyk_pattern(65500, 1);
    let sof0_4c_wide = encode_u8(
        &cmyk_wide,
        &EncodeConfig::new(65500, 1, ColorSpace::Cmyk)
            .with_subsampling(Subsampling::Custom([(1, 2), (1, 1), (1, 1), (1, 1)]))
            .with_optimize_huffman(false),
    )
    .unwrap();
    check_bounded_decode(
        2 * 1024 * 1024,
        4 * 1024 * 1024,
        "SOF0 4c 65500x1 1x2",
        |lim| {
            decode_with_options(
                &sof0_4c_wide,
                &DecodeOptions {
                    max_memory_bytes: lim,
                    ..DecodeOptions::default()
                },
            )
        },
    );

    // 4b. decode_raw_mcu on SOF0 4:2:0 65500x1 (coef ~3.14 MB + planes ~1.57 MB)
    check_bounded_decode(
        2 * 1024 * 1024,
        6 * 1024 * 1024,
        "SOF0 raw_mcu 65500x1 4:2:0",
        |lim| {
            decode_raw_mcu(
                &sof0_wide,
                None,
                &DecodeOptions {
                    max_memory_bytes: lim,
                    ..DecodeOptions::default()
                },
            )
        },
    );

    // 5. Non-streaming SOF2 Progressive 4:2:0 & 4:4:4 65500x1 & 1x65500 (validate_dct_decode_memory)
    let sof2_444_wide = encode_u8(
        &rgb_wide,
        &EncodeConfig::new(65500, 1, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_subsampling(Subsampling::S444)
            .with_optimize_huffman(false),
    )
    .unwrap();
    check_bounded_decode(1024 * 1024, 5 * 1024 * 1024, "SOF2 65500x1 4:4:4", |lim| {
        decode_with_options(
            &sof2_444_wide,
            &DecodeOptions {
                max_memory_bytes: lim,
                ..DecodeOptions::default()
            },
        )
    });
    let sof2_wide = encode_u8(
        &rgb_wide,
        &EncodeConfig::new(65500, 1, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_subsampling(Subsampling::S420)
            .with_optimize_huffman(false),
    )
    .unwrap();
    check_bounded_decode(
        2 * 1024 * 1024,
        6 * 1024 * 1024,
        "SOF2 65500x1 4:2:0",
        |lim| {
            decode_with_options(
                &sof2_wide,
                &DecodeOptions {
                    max_memory_bytes: lim,
                    ..DecodeOptions::default()
                },
            )
        },
    );

    let sof2_tall = encode_u8(
        &rgb_tall,
        &EncodeConfig::new(1, 65500, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_subsampling(Subsampling::S420)
            .with_optimize_huffman(false),
    )
    .unwrap();
    check_bounded_decode(
        2 * 1024 * 1024,
        6 * 1024 * 1024,
        "SOF2 1x65500 4:2:0",
        |lim| {
            decode_with_options(
                &sof2_tall,
                &DecodeOptions {
                    max_memory_bytes: lim,
                    ..DecodeOptions::default()
                },
            )
        },
    );

    // 6. SOF3 Lossless 8-bit 1x65500 RGB and 16-bit 65500x1 RGB + decode_raw_mcu 1x65500 2x2
    let sof3_tall_8 = encode_u8(
        &rgb_tall,
        &EncodeConfig::new(1, 65500, ColorSpace::Rgb).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    check_bounded_decode(300 * 1024, 1500 * 1024, "SOF3 8b 1x65500 RGB", |lim| {
        decode_with_options(
            &sof3_tall_8,
            &DecodeOptions {
                max_memory_bytes: lim,
                ..DecodeOptions::default()
            },
        )
    });

    let sof3_wide_16 = encode_u16(
        &rgb12_wide,
        &EncodeConfig::new(65500, 1, ColorSpace::Rgb)
            .with_precision(16)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    check_bounded_decode(500 * 1024, 2 * 1024 * 1024, "SOF3 16b 65500x1 RGB", |lim| {
        decode_with_options(
            &sof3_wide_16,
            &DecodeOptions {
                max_memory_bytes: lim,
                ..DecodeOptions::default()
            },
        )
    });

    // SOF3 1x65500 Unknown(3) Custom([(2,2),(1,1),(1,1),(1,1)]) -> decode_raw_mcu
    let sof3_tall_mcu = encode_u8(
        &rgb_tall,
        &EncodeConfig::new(1, 65500, ColorSpace::Unknown(3))
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            })
            .with_subsampling(Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)])),
    )
    .unwrap();
    check_bounded_decode(
        500 * 1024,
        3 * 1024 * 1024,
        "SOF3 8b 1x65500 raw_mcu",
        |lim| {
            decode_raw_mcu(
                &sof3_tall_mcu,
                None,
                &DecodeOptions {
                    max_memory_bytes: lim,
                    ..DecodeOptions::default()
                },
            )
        },
    );

    // 7. Fault-inject OOM on large `try_vec` allocations across SOF0/SOF1/SOF2/SOF3 & raw decoders.
    let w_u32 = 33000u32;
    let h_u32 = 16u32;
    let w_oom = w_u32 as usize;
    let h_oom = h_u32 as usize;
    let rgb_oom = gen_rgb_pattern(w_oom, h_oom);
    let cmyk_oom = vec![0x5Au8; w_oom * h_oom * 4];
    let rgb12_oom: Vec<u16> = rgb_oom.iter().map(|&v| (u16::from(v) << 4) | 3).collect();

    let oom_streams = [
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr).with_subsampling(Subsampling::S444),
        )
        .unwrap(),
        encode_u8(
            &cmyk_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::Ycck).with_subsampling(Subsampling::S420),
        )
        .unwrap(),
        encode_u8(
            &cmyk_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::Cmyk),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr).with_subsampling(Subsampling::S422),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr).with_subsampling(Subsampling::S440),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom[..w_oom * h_oom],
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::Grayscale),
        )
        .unwrap(),
        encode_u16(
            &rgb12_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(Subsampling::S420),
        )
        .unwrap(),
        encode_u16(
            &rgb12_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(Subsampling::S444),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr)
                .with_mode(EncodingMode::Progressive)
                .with_subsampling(Subsampling::S420)
                .with_optimize_huffman(false),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::YCbCr)
                .with_mode(EncodingMode::Progressive)
                .with_subsampling(Subsampling::S444)
                .with_optimize_huffman(false),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::Rgb)
                .with_mode(EncodingMode::Progressive)
                .with_optimize_huffman(false),
        )
        .unwrap(),
        encode_u8(
            &rgb_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::Rgb).with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
        )
        .unwrap(),
        encode_u16(
            &rgb12_oom,
            &EncodeConfig::new(w_u32, h_u32, ColorSpace::Rgb)
                .with_precision(12)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0,
                }),
        )
        .unwrap(),
    ];

    let default_opts = DecodeOptions::default();
    let box_opts = DecodeOptions {
        fancy_upsampling: false,
        ..DecodeOptions::default()
    };
    OOM_MIN_BYTES.store(16385, Ordering::SeqCst);
    for (idx, stream) in oom_streams.iter().enumerate() {
        for nth in 1..=25usize {
            OOM_FAIL_NTH.store(nth, Ordering::SeqCst);
            let guard = OomGuard;
            let r1 = decode_with_options(stream, &default_opts);
            drop(guard);
            if r1.is_ok() {
                break;
            }
            assert!(
                matches!(r1, Err(JpegError::LimitExceeded(_))),
                "stream {idx} nth {nth}: unexpected {r1:?}"
            );
        }
        for nth in 1..=16usize {
            OOM_FAIL_NTH.store(nth, Ordering::SeqCst);
            let guard = OomGuard;
            let r2 = decode_with_options(stream, &box_opts);
            drop(guard);
            if r2.is_ok() {
                break;
            }
        }
    }
    for stream in [&oom_streams[0], &oom_streams[4], &oom_streams[7]] {
        for nth in 1..=16usize {
            OOM_FAIL_NTH.store(nth, Ordering::SeqCst);
            let guard = OomGuard;
            let r1 = decode_raw_planar(stream, None, &default_opts);
            drop(guard);
            OOM_FAIL_NTH.store(nth, Ordering::SeqCst);
            let guard2 = OomGuard;
            let r2 = decode_raw_mcu(stream, None, &default_opts);
            drop(guard2);
            if r1.is_ok() && r2.is_ok() {
                break;
            }
        }
    }
}
