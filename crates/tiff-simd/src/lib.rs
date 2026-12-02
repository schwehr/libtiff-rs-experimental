// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Runtime-detected SIMD kernels (`x86_64` SSE4.1/AVX2, `aarch64` NEON, and portable scalar)
//! for byte-swapping, bit-reversal, predictors, checksums, YCbCr/RGB conversion, JPEG DCT/sampling,
//! and WebP IDCT/FDCT/YUV/loop-filtering.

// Boundary crate: `unsafe` is strictly restricted to CPUID-guarded SIMD intrinsics
// and OS read-only file mapping (`mmap`).
#![allow(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_ptr_alignment
)]

use core::sync::atomic::{AtomicU8, Ordering};

pub mod checksum;
pub mod color;
pub mod jpeg_simd;
pub mod mmap;
pub mod pixel;
pub mod predictor;
pub mod swab;
pub mod webp_simd;

pub use pixel::{
    expand_gray1_to_abgr_row, normalize_u16_to_u8_slice, normalize_u32_to_u8_slice,
    pack_rgb24_to_abgr_row,
};

/// Active SIMD instruction set tier selected at runtime or explicitly in tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    /// Portable scalar fallback (available on all targets).
    Scalar = 1,
    /// `x86_64` SSE4.1 / SSSE3 (`128`-bit vectors).
    Sse41 = 2,
    /// `x86_64` AVX2 (`256`-bit vectors).
    Avx2 = 3,
    /// `AArch64` NEON (`128`-bit vectors).
    Neon = 4,
}

static CACHED_SIMD_LEVEL: AtomicU8 = AtomicU8::new(0);
#[cfg(target_arch = "x86_64")]
static CACHED_X86_V3: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_x86_v3() -> bool {
    let cached = CACHED_X86_V3.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    detect_x86_v3_slow()
}

#[cfg(target_arch = "x86_64")]
#[cold]
fn detect_x86_v3_slow() -> bool {
    let ok = std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2");
    CACHED_X86_V3.store(u8::from(ok) + 1, Ordering::Relaxed);
    ok
}

/// Execute `f` with `avx2`, `bmi1`, and `bmi2` code generation enabled.
///
/// # Safety
/// The caller must ensure the current CPU supports `avx2`, `bmi1`, and `bmi2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
unsafe fn call_x86_v3<T, F: FnOnce() -> T>(f: F) -> T {
    f()
}

/// Execute `f(ctx)` with `avx2`, `bmi1`, and `bmi2` code generation enabled.
///
/// # Safety
/// The caller must ensure the current CPU supports `avx2`, `bmi1`, and `bmi2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
unsafe fn call_x86_v3_ctx<C, T, F: FnOnce(C) -> T>(ctx: C, f: F) -> T {
    f(ctx)
}

/// Execute `f` under the detected [`SimdLevel`] (enabling `avx2` + `bmi1` + `bmi2` codegen on supported `x86_64` CPUs).
#[inline]
pub fn dispatch_fast<T, F: FnOnce() -> T>(f: F) -> T {
    dispatch_fast_with_level(SimdLevel::detect(), f)
}

/// Execute `f` using an explicit [`SimdLevel`].
#[inline]
pub fn dispatch_fast_with_level<T, F: FnOnce() -> T>(level: SimdLevel, f: F) -> T {
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx2 && has_x86_v3() {
        // SAFETY: `has_x86_v3()` verified CPU support for `avx2`, `bmi1`, and `bmi2`.
        return unsafe { call_x86_v3(f) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    f()
}

/// Execute `fast(ctx)` under the detected [`SimdLevel`] (enabling `avx2` + `bmi1` + `bmi2`
/// codegen on supported `x86_64` CPUs), or `fallback(ctx)` otherwise.
///
/// Separate `fast` and `fallback` closures give `fast` a single caller inside the
/// `#[target_feature]` trampoline so LLVM inlines large kernels directly.
#[inline]
pub fn dispatch_fast_ctx<C, T, F: FnOnce(C) -> T, G: FnOnce(C) -> T>(
    ctx: C,
    fast: F,
    fallback: G,
) -> T {
    dispatch_fast_ctx_with_level(SimdLevel::detect(), ctx, fast, fallback)
}

/// Execute `fast(ctx)` or `fallback(ctx)` using an explicit [`SimdLevel`].
#[inline]
pub fn dispatch_fast_ctx_with_level<C, T, F: FnOnce(C) -> T, G: FnOnce(C) -> T>(
    level: SimdLevel,
    ctx: C,
    fast: F,
    fallback: G,
) -> T {
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx2 && has_x86_v3() {
        // SAFETY: `has_x86_v3()` verified CPU support for `avx2`, `bmi1`, and `bmi2`.
        return unsafe { call_x86_v3_ctx(ctx, fast) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    fallback(ctx)
}

impl SimdLevel {
    /// Select highest [`SimdLevel`] given explicit hardware capability flags.
    #[must_use]
    pub const fn select(avx2: bool, sse41: bool, neon: bool) -> Self {
        if avx2 {
            Self::Avx2
        } else if sse41 {
            Self::Sse41
        } else if neon {
            Self::Neon
        } else {
            Self::Scalar
        }
    }

    /// Detect and cache the highest supported SIMD tier on the current CPU.
    #[must_use]
    #[inline]
    pub fn detect() -> Self {
        match CACHED_SIMD_LEVEL.load(Ordering::Relaxed) {
            1 => Self::Scalar,
            2 => Self::Sse41,
            3 => Self::Avx2,
            4 => Self::Neon,
            _ => Self::detect_slow(),
        }
    }

    #[cold]
    fn detect_slow() -> Self {
        #[cfg(target_arch = "x86_64")]
        let (avx2, sse41, neon) = (
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("ssse3"),
            false,
        );
        #[cfg(target_arch = "aarch64")]
        let (avx2, sse41, neon) = (
            false,
            false,
            std::arch::is_aarch64_feature_detected!("neon"),
        );
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (avx2, sse41, neon) = (false, false, false);
        let level = Self::select(avx2, sse41, neon);
        CACHED_SIMD_LEVEL.store(level as u8, Ordering::Relaxed);
        level
    }

    /// Return `true` if this CPU supports executing kernels for `self`.
    #[must_use]
    pub fn is_supported(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Self::Sse41 => {
                std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("ssse3")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => std::is_x86_feature_detected!("avx2"),
            #[cfg(not(target_arch = "x86_64"))]
            Self::Sse41 | Self::Avx2 => false,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(not(target_arch = "aarch64"))]
            Self::Neon => false,
        }
    }
}
