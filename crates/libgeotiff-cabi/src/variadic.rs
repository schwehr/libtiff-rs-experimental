// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Variadic C ABI entrypoints (`gtCPLError` and `GTIFKeySet`).

use core::ffi::{c_int, c_uint};

#[cfg(not(all(target_arch = "x86_64", not(windows))))]
use c_variadic_abi::trampoline::NativeVaList;

use crate::abi_types::Gtiff;

c_variadic_abi::define_c_variadic_fn!(
    pub fn gtCPLError(fixed = 3) -> () => crate::cpl::gt_cpl_error_dispatch;
);

#[cfg(all(target_arch = "x86_64", not(windows)))]
const _: () = {
    use c_variadic_abi::va_list::SysVVaList;
    use core::mem::{offset_of, size_of};
    assert!(size_of::<SysVVaList>() == 24);
    assert!(offset_of!(SysVVaList, gp_offset) == 0);
    assert!(offset_of!(SysVVaList, fp_offset) == 4);
    assert!(offset_of!(SysVVaList, overflow_arg_area) == 8);
    assert!(offset_of!(SysVVaList, reg_save_area) == 16);
};

#[cfg(all(target_arch = "x86_64", windows))]
const _: () = {
    use c_variadic_abi::va_list::FlatStackVaList;
    use core::mem::{offset_of, size_of};
    assert!(size_of::<FlatStackVaList>() == 8);
    assert!(offset_of!(FlatStackVaList, cursor) == 0);
};

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
const _: () = {
    use c_variadic_abi::va_list::Aapcs64VaList;
    use core::mem::{offset_of, size_of};
    assert!(size_of::<Aapcs64VaList>() == 32);
    assert!(offset_of!(Aapcs64VaList, stack) == 0);
    assert!(offset_of!(Aapcs64VaList, gr_top) == 8);
    assert!(offset_of!(Aapcs64VaList, vr_top) == 16);
    assert!(offset_of!(Aapcs64VaList, gr_offs) == 24);
    assert!(offset_of!(Aapcs64VaList, vr_offs) == 28);
};

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", windows)))]
const _: () = {
    use c_variadic_abi::va_list::FlatStackVaList;
    use core::mem::{offset_of, size_of};
    assert!(size_of::<FlatStackVaList>() == 8);
    assert!(offset_of!(FlatStackVaList, cursor) == 0);
};

/// Sets a `GeoKey` entry from variadic C arguments (`GTIFKeySet`, `fixed = 4`).
///
/// # Safety
/// Must be called following the platform C ABI with 4 fixed arguments
/// (`gtif`, `key_id`, `tag_type`, `count`) followed by variadic arguments
/// matching `tag_type` and `count` (e.g., promoted `int` for scalar `TYPE_SHORT`,
/// `double` for scalar `TYPE_DOUBLE`, `const char *` for `TYPE_ASCII`, or typed
/// array pointers for `count > 1`).
#[unsafe(no_mangle)]
#[unsafe(naked)]
#[cfg(all(target_arch = "x86_64", not(windows)))]
pub unsafe extern "C" fn GTIFKeySet(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
) -> c_int {
    core::arch::naked_asm!(
        // SysV x86_64 passes the 5th int/ptr arg in `r8` and 1st FP arg in `xmm0`.
        // `GTIFKeySet` reads at most one variadic arg, so tail-call directly without
        // constructing a `SysVVaList` or spilling `xmm0..xmm7`.
        "jmp {dispatch}",
        dispatch = sym crate::geotiff::gtif_key_set_fast,
    );
}

/// Sets a `GeoKey` entry from variadic C arguments (`GTIFKeySet`, `fixed = 4`, Win64).
///
/// # Safety
/// See [`GTIFKeySet`].
#[unsafe(no_mangle)]
#[unsafe(naked)]
#[cfg(all(target_arch = "x86_64", windows))]
pub unsafe extern "C" fn GTIFKeySet(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
) -> c_int {
    core::arch::naked_asm!(
        // Entry: rsp % 16 == 8; [rsp+8..40] = home space, [rsp+40] = 5th arg.
        // Allocate 56 bytes so rsp % 16 == 0 before `call`:
        // [rsp+0..32] home space, [rsp+32] 5th arg (&va), [rsp+40] FlatStackVaList (+8 pad).
        "sub rsp, 56",
        "lea rax, [rsp + 96]",
        "mov [rsp + 40], rax",
        "lea rax, [rsp + 40]",
        "mov [rsp + 32], rax",
        "call {dispatch}",
        "add rsp, 56",
        "ret",
        dispatch = sym crate::geotiff::gtif_key_set_dispatch,
    );
}

/// Sets a `GeoKey` entry from variadic C arguments (`GTIFKeySet`, `fixed = 4`, AAPCS64 Linux/Android).
///
/// # Safety
/// See [`GTIFKeySet`].
#[unsafe(no_mangle)]
#[unsafe(naked)]
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
pub unsafe extern "C" fn GTIFKeySet(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
) -> c_int {
    core::arch::naked_asm!(
        // Frame 208 bytes: [sp+0..16]=fp/lr, [sp+16..48]=va, [sp+48..176]=q0..q7, [sp+176..208]=x4..x7
        "stp x29, x30, [sp, #-208]!",
        "mov x29, sp",
        "stp q0, q1, [sp, #48]",
        "stp q2, q3, [sp, #80]",
        "stp q4, q5, [sp, #112]",
        "stp q6, q7, [sp, #144]",
        "stp x4, x5, [sp, #176]",
        "stp x6, x7, [sp, #192]",
        "add x9, sp, #208",
        "str x9, [sp, #16]",
        "str x9, [sp, #24]",
        "add x10, sp, #176",
        "str x10, [sp, #32]",
        "mov w11, #-32",
        "mov w12, #-128",
        "stp w11, w12, [sp, #40]",
        "add x4, sp, #16",
        "bl {dispatch}",
        "ldp x29, x30, [sp], #208",
        "ret",
        dispatch = sym crate::geotiff::gtif_key_set_dispatch,
    );
}

/// Sets a `GeoKey` entry from variadic C arguments (`GTIFKeySet`, `fixed = 4`, Apple ARM64).
///
/// # Safety
/// See [`GTIFKeySet`].
#[unsafe(no_mangle)]
#[unsafe(naked)]
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub unsafe extern "C" fn GTIFKeySet(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
) -> c_int {
    core::arch::naked_asm!(
        "stp x29, x30, [sp, #-32]!",
        "mov x29, sp",
        "add x9, sp, #32",
        "str x9, [sp, #16]",
        "add x4, sp, #16",
        "bl {dispatch}",
        "ldp x29, x30, [sp], #32",
        "ret",
        dispatch = sym crate::geotiff::gtif_key_set_dispatch,
    );
}

/// Sets a `GeoKey` entry from variadic C arguments (`GTIFKeySet`, `fixed = 4`, Win64 ARM64).
///
/// # Safety
/// See [`GTIFKeySet`].
#[unsafe(no_mangle)]
#[unsafe(naked)]
#[cfg(all(target_arch = "aarch64", windows))]
pub unsafe extern "C" fn GTIFKeySet(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
) -> c_int {
    core::arch::naked_asm!(
        "stp x29, x30, [sp, #-64]!",
        "mov x29, sp",
        "stp x4, x5, [sp, #32]",
        "stp x6, x7, [sp, #48]",
        "add x9, sp, #32",
        "str x9, [sp, #16]",
        "add x4, sp, #16",
        "bl {dispatch}",
        "ldp x29, x30, [sp], #64",
        "ret",
        dispatch = sym crate::geotiff::gtif_key_set_dispatch,
    );
}

/// Type alias re-exported internally so dispatchers use the platform `NativeVaList`.
#[cfg(not(all(target_arch = "x86_64", not(windows))))]
pub(crate) type KeySetVaList = NativeVaList;
