// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stable-Rust `#[unsafe(naked)]` C variadic ABI entry trampolines and C ABI test probes.

#[cfg(feature = "c-abi-probes")]
use core::ffi::c_int;
use core::ffi::{CStr, c_char, c_void};

#[cfg(feature = "c-abi-probes")]
use crate::printf::{CStrReader, PrintfConfig, SliceByteSink, vformat_to_sink};
use crate::va_list::SysVVaList;
#[cfg(feature = "c-abi-probes")]
use crate::va_list::VaArgSource;

#[cfg(all(target_arch = "x86_64", unix))]
/// Platform native `va_list` representation exposed to trampoline targets.
pub type NativeVaList = SysVVaList;

#[cfg(all(target_arch = "x86_64", windows))]
/// Platform native `va_list` representation exposed to trampoline targets.
pub type NativeVaList = crate::va_list::FlatStackVaList;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
/// Platform native `va_list` representation exposed to trampoline targets.
pub type NativeVaList = crate::va_list::Aapcs64VaList;

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", windows)))]
/// Platform native `va_list` representation exposed to trampoline targets.
pub type NativeVaList = crate::va_list::FlatStackVaList;

/// Read a C NUL-terminated string pointer safely into an owned UTF-8 `String`.
///
/// # Safety
/// `ptr` must either be null or point to a valid NUL-terminated C string.
#[must_use]
pub unsafe fn read_cstr_lossy(ptr: *const c_void) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-null `ptr` points to a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr.cast::<c_char>()) };
    Some(s.to_string_lossy().into_owned())
}

#[cfg(feature = "c-abi-probes")]
struct BoundedRawCStrReader;

#[cfg(feature = "c-abi-probes")]
impl CStrReader for BoundedRawCStrReader {
    unsafe fn with_c_bytes(
        &mut self,
        ptr: *const c_void,
        max_len: Option<usize>,
        cb: &mut dyn FnMut(Option<&[u8]>),
    ) {
        if ptr.is_null() {
            cb(None);
            return;
        }
        let raw_bytes = match max_len {
            Some(limit) => {
                let base = ptr.cast::<u8>();
                let mut len = 0usize;
                while len < limit {
                    // SAFETY: Caller guarantees up to `limit` bytes or NUL are readable (`%.Ns`).
                    let byte = unsafe { *base.add(len) };
                    if byte == 0 {
                        break;
                    }
                    len += 1;
                }
                // SAFETY: `len <= limit` bytes starting at `base` are valid and readable.
                unsafe { core::slice::from_raw_parts(base, len) }
            }
            None => {
                // SAFETY: Unbounded `%s` requires NUL-terminated C string (`strlen`).
                unsafe { CStr::from_ptr(ptr.cast::<c_char>()) }.to_bytes()
            }
        };
        cb(Some(raw_bytes));
    }
}

/// Define a stable-Rust C-ABI variadic entry point that spills register arguments
/// into a canonical platform `va_list` struct and calls `$dispatch`.
#[macro_export]
macro_rules! define_c_variadic_fn {
    (
        pub fn $c_name:ident(fixed = 2) -> $ret:ty => $dispatch:path;
    ) => {
        #[cfg(all(target_arch = "x86_64", unix))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (`SysV` AMD64, 2 fixed args).
        ///
        /// # Safety
        /// Must be invoked with C ABI calling convention and arguments matching the dispatcher.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            core::arch::naked_asm!(
                "sub rsp, 216",
                "mov [rsp + 16], rdx",
                "mov [rsp + 24], rcx",
                "mov [rsp + 32], r8",
                "mov [rsp + 40], r9",
                "test al, al",
                "jz 2f",
                "movups [rsp + 48], xmm0",
                "movups [rsp + 64], xmm1",
                "movups [rsp + 80], xmm2",
                "movups [rsp + 96], xmm3",
                "movups [rsp + 112], xmm4",
                "movups [rsp + 128], xmm5",
                "movups [rsp + 144], xmm6",
                "movups [rsp + 160], xmm7",
                "2:",
                "mov dword ptr [rsp + 176], 16",
                "mov dword ptr [rsp + 180], 48",
                "lea rax, [rsp + 224]",
                "mov [rsp + 184], rax",
                "mov [rsp + 192], rsp",
                "lea rdx, [rsp + 176]",
                "call {dispatch}",
                "add rsp, 216",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "x86_64", windows))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (Win64, 2 fixed args).
        ///
        /// # Safety
        /// Must be invoked with Win64 C ABI calling convention and arguments matching dispatcher.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            // Fixed args: rcx (0), rdx (1). Spill r8, r9 to caller shadow slots ([entry+24], [entry+32]).
            // Reserve 56 bytes (keeps rsp % 16 == 0): 32B callee shadow + [rsp+32] FlatStackVaList { cursor }.
            core::arch::naked_asm!(
                "mov [rsp + 24], r8",
                "mov [rsp + 32], r9",
                "sub rsp, 56",
                "lea rax, [rsp + 80]",
                "mov [rsp + 32], rax",
                "lea r8, [rsp + 32]",
                "call {dispatch}",
                "add rsp, 56",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "android")))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (AAPCS64 Linux, 2 fixed args).
        ///
        /// # Safety
        /// Must be invoked with AAPCS64 C ABI calling convention.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            core::arch::naked_asm!(
                "sub sp, sp, #224",
                "stp x29, x30, [sp]",
                "mov x29, sp",
                "add x10, sp, #224",
                "stp x2, x3, [sp, #16]",
                "stp x4, x5, [sp, #32]",
                "stp x6, x7, [sp, #48]",
                "stp q0, q1, [sp, #64]",
                "stp q2, q3, [sp, #96]",
                "stp q4, q5, [sp, #128]",
                "stp q6, q7, [sp, #160]",
                "str x10, [sp, #192]",
                "add x11, sp, #64",
                "str x11, [sp, #200]",
                "add x12, sp, #192",
                "str x12, [sp, #208]",
                "mov w13, #-48",
                "str w13, [sp, #216]",
                "mov w14, #-128",
                "str w14, [sp, #220]",
                "add x2, sp, #192",
                "bl {dispatch}",
                "ldp x29, x30, [sp]",
                "add sp, sp, #224",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (Apple ARM64, 2 fixed args).
        ///
        /// # Safety
        /// Must be invoked with Apple Darwin ARM64 calling convention.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            // Apple Darwin ARM64 passes all unnamed variadic args strictly on stack at caller sp.
            core::arch::naked_asm!(
                "sub sp, sp, #32",
                "stp x29, x30, [sp]",
                "mov x29, sp",
                "add x9, sp, #32",
                "str x9, [sp, #16]",
                "add x2, sp, #16",
                "bl {dispatch}",
                "ldp x29, x30, [sp]",
                "add sp, sp, #32",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "aarch64", windows))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (Windows ARM64, 2 fixed args).
        ///
        /// # Safety
        /// Must be invoked with Microsoft ARM64 calling convention.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            // Microsoft ARM64 passes variadic GP/FP values in x2..x7 then caller stack.
            // Spill x2..x7 directly below caller sp (`sp + 80`) into `[sp + 32..sp + 80)`.
            core::arch::naked_asm!(
                "sub sp, sp, #80",
                "stp x29, x30, [sp]",
                "mov x29, sp",
                "stp x2, x3, [sp, #32]",
                "stp x4, x5, [sp, #48]",
                "stp x6, x7, [sp, #64]",
                "add x9, sp, #32",
                "str x9, [sp, #16]",
                "add x2, sp, #16",
                "bl {dispatch}",
                "ldp x29, x30, [sp]",
                "add sp, sp, #80",
                "ret",
                dispatch = sym $dispatch,
            );
        }
    };

    (
        pub fn $c_name:ident(fixed = 3) -> $ret:ty => $dispatch:path;
    ) => {
        #[cfg(all(target_arch = "x86_64", unix))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (`SysV` AMD64, 3 fixed args).
        ///
        /// # Safety
        /// Must be invoked with C ABI calling convention and arguments matching the dispatcher.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            core::arch::naked_asm!(
                "sub rsp, 216",
                "mov [rsp + 24], rcx",
                "mov [rsp + 32], r8",
                "mov [rsp + 40], r9",
                "test al, al",
                "jz 2f",
                "movups [rsp + 48], xmm0",
                "movups [rsp + 64], xmm1",
                "movups [rsp + 80], xmm2",
                "movups [rsp + 96], xmm3",
                "movups [rsp + 112], xmm4",
                "movups [rsp + 128], xmm5",
                "movups [rsp + 144], xmm6",
                "movups [rsp + 160], xmm7",
                "2:",
                "mov dword ptr [rsp + 176], 24",
                "mov dword ptr [rsp + 180], 48",
                "lea rax, [rsp + 224]",
                "mov [rsp + 184], rax",
                "mov [rsp + 192], rsp",
                "lea rcx, [rsp + 176]",
                "call {dispatch}",
                "add rsp, 216",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "x86_64", windows))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (Win64, 3 fixed args).
        ///
        /// # Safety
        /// Must be invoked with Win64 C ABI calling convention and arguments matching dispatcher.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            // Fixed args: rcx (0), rdx (1), r8 (2). Spill r9 to caller shadow [entry+32].
            core::arch::naked_asm!(
                "mov [rsp + 32], r9",
                "sub rsp, 56",
                "lea rax, [rsp + 88]",
                "mov [rsp + 32], rax",
                "lea r9, [rsp + 32]",
                "call {dispatch}",
                "add rsp, 56",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "android")))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (AAPCS64 Linux, 3 fixed args).
        ///
        /// # Safety
        /// Must be invoked with AAPCS64 C ABI calling convention.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            core::arch::naked_asm!(
                "sub sp, sp, #224",
                "stp x29, x30, [sp]",
                "mov x29, sp",
                "add x10, sp, #224",
                "str x3, [sp, #24]",
                "stp x4, x5, [sp, #32]",
                "stp x6, x7, [sp, #48]",
                "stp q0, q1, [sp, #64]",
                "stp q2, q3, [sp, #96]",
                "stp q4, q5, [sp, #128]",
                "stp q6, q7, [sp, #160]",
                "str x10, [sp, #192]",
                "add x11, sp, #64",
                "str x11, [sp, #200]",
                "add x12, sp, #192",
                "str x12, [sp, #208]",
                "mov w13, #-40",
                "str w13, [sp, #216]",
                "mov w14, #-128",
                "str w14, [sp, #220]",
                "add x3, sp, #192",
                "bl {dispatch}",
                "ldp x29, x30, [sp]",
                "add sp, sp, #224",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (Apple ARM64, 3 fixed args).
        ///
        /// # Safety
        /// Must be invoked with Apple Darwin ARM64 calling convention.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            core::arch::naked_asm!(
                "sub sp, sp, #32",
                "stp x29, x30, [sp]",
                "mov x29, sp",
                "add x9, sp, #32",
                "str x9, [sp, #16]",
                "add x3, sp, #16",
                "bl {dispatch}",
                "ldp x29, x30, [sp]",
                "add sp, sp, #32",
                "ret",
                dispatch = sym $dispatch,
            );
        }

        #[cfg(all(target_arch = "aarch64", windows))]
        /// Stable-Rust `#[unsafe(naked)]` C variadic trampoline (Windows ARM64, 3 fixed args).
        ///
        /// # Safety
        /// Must be invoked with Microsoft ARM64 calling convention.
        #[unsafe(naked)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $c_name() -> $ret {
            core::arch::naked_asm!(
                "sub sp, sp, #80",
                "stp x29, x30, [sp]",
                "mov x29, sp",
                "str x3, [sp, #40]",
                "stp x4, x5, [sp, #48]",
                "stp x6, x7, [sp, #64]",
                "add x9, sp, #40",
                "str x9, [sp, #16]",
                "add x3, sp, #16",
                "bl {dispatch}",
                "ldp x29, x30, [sp]",
                "add sp, sp, #80",
                "ret",
                dispatch = sym $dispatch,
            );
        }
    };
}

/// Dispatcher target for [`libtiff_rs_varargs_probe_2`].
#[cfg(feature = "c-abi-probes")]
unsafe extern "C" fn varargs_probe_2_dispatch(
    int_count: u32,
    f64_count: u32,
    ap: *mut NativeVaList,
) -> f64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: Trampoline initializes `ap` on stack before calling this dispatcher.
        let mut va = unsafe { *ap };
        let mut sum = 0.0_f64;
        for _ in 0..int_count {
            // SAFETY: Caller passed `int_count` promoted 32-bit integer varargs.
            let next = unsafe { va.next_i32() };
            sum += f64::from(next);
        }
        for _ in 0..f64_count {
            // SAFETY: Caller passed `f64_count` double varargs following the integers.
            let next = unsafe { va.next_f64() };
            sum += next;
        }
        // SAFETY: `ap` points to the trampoline's live stack-allocated `NativeVaList`.
        unsafe { *ap = va };
        sum
    }))
    .unwrap_or(0.0)
}

/// Dispatcher target for [`libtiff_rs_varargs_probe_mixed`].
///
/// Reads `pair_count` integers + doubles, plus `ptr_count` `*const i32` pointers and sums
/// all dereferenced non-null `i32` values into the result.
#[cfg(feature = "c-abi-probes")]
unsafe extern "C" fn varargs_probe_mixed_dispatch(
    pair_count: u32,
    ptr_count: u32,
    ap: *mut NativeVaList,
) -> i64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: Trampoline initializes `ap` on stack before calling this dispatcher.
        let mut va = unsafe { *ap };
        let mut acc: i64 = 0;
        for _ in 0..pair_count {
            // SAFETY: Caller passed `pair_count` integer varargs before pointer arguments.
            let next = unsafe { va.next_i32() };
            acc += i64::from(next);
        }
        for _ in 0..ptr_count {
            // SAFETY: Caller passed `ptr_count` pointer varargs following the integer arguments.
            let ptr = unsafe { va.next_ptr() }.cast::<i32>();
            if !ptr.is_null() {
                // SAFETY: Caller passes valid `*const i32` or NULL for pointer args.
                acc += i64::from(unsafe { ptr.read_unaligned() });
            }
        }
        // SAFETY: `ap` points to the trampoline's live stack-allocated `NativeVaList`.
        unsafe { *ap = va };
        acc
    }))
    .unwrap_or(-1)
}

/// Dispatcher target for [`libtiff_rs_vsnprintf_probe`].
#[cfg(feature = "c-abi-probes")]
unsafe extern "C" fn vsnprintf_probe_dispatch(
    out_buf: *mut c_char,
    out_cap: usize,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if fmt.is_null() {
            return -1;
        }
        // SAFETY: Caller guarantees `fmt` points to a valid NUL-terminated format string.
        let fmt_bytes = unsafe { CStr::from_ptr(fmt) }.to_bytes();
        // SAFETY: Trampoline initializes `ap` on stack before calling this dispatcher.
        let mut va = unsafe { *ap };
        let dst: &mut [u8] = if !out_buf.is_null() && out_cap > 0 {
            // SAFETY: Caller guarantees `out_buf` is valid for `out_cap` bytes.
            unsafe { core::slice::from_raw_parts_mut(out_buf.cast::<u8>(), out_cap) }
        } else {
            &mut []
        };
        let mut sink = SliceByteSink::new(dst);
        let mut reader = BoundedRawCStrReader;
        // SAFETY: `va` matches the C99 format specifiers in `fmt_bytes`, and `reader` bounds C strings.
        let res = unsafe {
            vformat_to_sink(
                fmt_bytes,
                &mut va,
                &mut reader,
                &mut sink,
                PrintfConfig::native(),
            )
        };
        // SAFETY: `ap` points to the trampoline's live stack-allocated `NativeVaList`.
        unsafe { *ap = va };
        if res.is_err() {
            return -1;
        }
        c_int::try_from(sink.finish()).unwrap_or(-1)
    }))
    .unwrap_or(-1)
}

#[cfg(feature = "c-abi-probes")]
define_c_variadic_fn!(pub fn libtiff_rs_varargs_probe_2(fixed = 2) -> f64 => varargs_probe_2_dispatch;);
#[cfg(feature = "c-abi-probes")]
define_c_variadic_fn!(pub fn libtiff_rs_varargs_probe_mixed(fixed = 2) -> i64 => varargs_probe_mixed_dispatch;);
#[cfg(feature = "c-abi-probes")]
define_c_variadic_fn!(pub fn libtiff_rs_vsnprintf_probe(fixed = 3) -> c_int => vsnprintf_probe_dispatch;);
