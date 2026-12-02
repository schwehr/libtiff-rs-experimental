// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! C ABI error/warning handlers and variadic diagnostic entrypoints.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::Mutex;

use c_variadic_abi::define_c_variadic_fn;
use c_variadic_abi::printf::{ByteSink, CStrReader, PrintfConfig, SliceByteSink, vformat_to_sink};
use c_variadic_abi::trampoline::NativeVaList;
use c_variadic_abi::va_list::VaArgSource;

use crate::abi_types::{ThandleT, Tiff, TiffErrorHandler, TiffErrorHandlerExt, TiffVaList};
use crate::core_bridge::catch_c;
use crate::ffi_externs::write_stderr_bytes;

#[derive(Clone, Copy)]
struct GlobalDiagnostics {
    error_handler: TiffErrorHandler,
    error_handler_ext: TiffErrorHandlerExt,
    warning_handler: TiffErrorHandler,
    warning_handler_ext: TiffErrorHandlerExt,
}

static GLOBAL_DIAGNOSTICS: Mutex<GlobalDiagnostics> = Mutex::new(GlobalDiagnostics {
    error_handler: Some(default_error_handler),
    error_handler_ext: None,
    warning_handler: Some(default_warning_handler),
    warning_handler_ext: None,
});

struct RawCStrReader;

impl CStrReader for RawCStrReader {
    // SAFETY: Caller guarantees `ptr` is null or readable up to NUL (or `max_len` bytes).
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
        let base = ptr.cast::<u8>();
        let len = match max_len {
            Some(limit) => {
                let mut count = 0usize;
                while count < limit {
                    // SAFETY: Caller guarantees up to `limit` readable bytes or terminating NUL.
                    if unsafe { *base.add(count) } == 0 {
                        break;
                    }
                    count += 1;
                }
                count
            }
            None => {
                // SAFETY: Caller guarantees NUL-terminated C string at `ptr`.
                unsafe { CStr::from_ptr(ptr.cast::<c_char>()) }
                    .to_bytes()
                    .len()
            }
        };
        // SAFETY: `base` was verified readable for `len` bytes without crossing NUL.
        let bytes = unsafe { std::slice::from_raw_parts(base, len) };
        cb(Some(bytes));
    }
}

/// Converts a platform `TiffVaList` back into `NativeVaList`.
///
/// # Safety
///
/// `ap` must have been constructed by `define_c_variadic_fn!` or `with_cstr_va` for the
/// current target ABI.
pub(crate) unsafe fn tiff_va_to_native(ap: TiffVaList) -> Option<NativeVaList> {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))]
    {
        // SAFETY: On Linux/Android AAPCS64, `TiffVaList` is identical to `Aapcs64VaList`.
        Some(unsafe { std::mem::transmute::<TiffVaList, NativeVaList>(ap) })
    }
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        if ap.is_null() {
            return None;
        }
        // SAFETY: On SysV x86_64 C ABI, `va_list` parameter decays to `*mut SysVVaList`.
        Some(unsafe { *ap.cast::<NativeVaList>() })
    }
    #[cfg(any(
        all(target_arch = "x86_64", windows),
        all(target_arch = "aarch64", any(target_os = "macos", windows))
    ))]
    {
        if ap.is_null() {
            return None;
        }
        // On Win64, Win ARM64, and macOS ARM64, C `va_list` (`char*`) IS the flat argument cursor.
        Some(c_variadic_abi::va_list::FlatStackVaList {
            cursor: ap.cast::<u8>().cast_const(),
        })
    }
}

/// Invokes `f` passing a `TiffVaList` referencing a mutable `NativeVaList`.
pub(crate) fn with_tiff_va<R>(va: &mut NativeVaList, f: impl FnOnce(TiffVaList) -> R) -> R {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))]
    {
        // SAFETY: `Aapcs64VaList` and `NativeVaList` are identical types on Linux/Android AAPCS64.
        let arg: TiffVaList = unsafe { std::mem::transmute::<NativeVaList, TiffVaList>(*va) };
        f(arg)
    }
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        let ptr: *mut NativeVaList = va;
        f(ptr.cast::<c_void>())
    }
    #[cfg(any(
        all(target_arch = "x86_64", windows),
        all(target_arch = "aarch64", any(target_os = "macos", windows))
    ))]
    {
        // Win64, Win ARM64, and macOS ARM64 pass the `char*` cursor value directly as `va_list`.
        f(va.cursor.cast::<c_void>().cast_mut())
    }
}

/// Constructs a native single-pointer `va_list` carrying `msg` for `"%s"` dispatch.
fn with_cstr_va<R>(msg: &CStr, f: impl FnOnce(&mut NativeVaList) -> R) -> R {
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        let mut reg_save = [0u64; 22];
        reg_save[0] = msg.as_ptr() as usize as u64;
        let mut va = c_variadic_abi::va_list::SysVVaList {
            gp_offset: 0,
            fp_offset: 48,
            overflow_arg_area: std::ptr::null(),
            reg_save_area: reg_save.as_ptr().cast::<u8>(),
        };
        f(&mut va)
    }
    #[cfg(any(
        all(target_arch = "x86_64", windows),
        all(target_arch = "aarch64", any(target_os = "macos", windows))
    ))]
    {
        let slot: u64 = msg.as_ptr() as usize as u64;
        let mut va = c_variadic_abi::va_list::FlatStackVaList {
            cursor: (&raw const slot).cast::<u8>(),
        };
        f(&mut va)
    }
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))]
    {
        let reg_save = [msg.as_ptr() as usize as u64; 8];
        // SAFETY: Pointer points one past the 64-byte register save array matching `__gr_offs = -64`.
        let gr_top = unsafe { reg_save.as_ptr().cast::<u8>().add(64) };
        let mut va = c_variadic_abi::va_list::Aapcs64VaList {
            stack: std::ptr::null(),
            gr_top,
            vr_top: std::ptr::null(),
            gr_offs: -64,
            vr_offs: 0,
        };
        f(&mut va)
    }
}

const MAX_DIAG_BYTES: usize = 4096;

fn format_diagnostic_into(
    is_warning: bool,
    module: *const c_char,
    fmt: *const c_char,
    ap: TiffVaList,
    buf: &mut [u8; MAX_DIAG_BYTES],
) -> usize {
    // Reserve 2 trailing bytes for `.\n` so every formatted line stays strictly bounded
    // and cleanly terminated even on pathological precision specifiers (e.g. `%*d`).
    let body_cap = MAX_DIAG_BYTES - 2;
    let body_len = {
        let mut out = SliceByteSink::new(&mut buf[..body_cap]);
        if !module.is_null() {
            // SAFETY: Caller guarantees non-null `module` is a valid NUL-terminated C string.
            let mod_bytes = unsafe { CStr::from_ptr(module) }.to_bytes();
            out.write_bytes(mod_bytes);
            out.write_bytes(b": ");
        }
        if is_warning {
            out.write_bytes(b"Warning, ");
        }
        if !fmt.is_null() {
            // SAFETY: Caller guarantees non-null `fmt` is a valid NUL-terminated C string.
            let fmt_bytes = unsafe { CStr::from_ptr(fmt) }.to_bytes();
            // SAFETY: `ap` comes from variadic dispatcher/helper for `fmt_bytes`.
            if let Some(mut va) = unsafe { tiff_va_to_native(ap) } {
                let mut reader = RawCStrReader;
                // SAFETY: `va` and `reader` match `fmt_bytes` argument types per C printf caller contract.
                let _ = unsafe {
                    vformat_to_sink(
                        fmt_bytes,
                        &mut va as &mut dyn VaArgSource,
                        &mut reader,
                        &mut out,
                        PrintfConfig::native(),
                    )
                };
            } else {
                out.write_bytes(fmt_bytes);
            }
        }
        out.finish().min(body_cap - 1)
    };
    buf[body_len] = b'.';
    buf[body_len + 1] = b'\n';
    body_len + 2
}

/// Default stderr error handler matching `LibTIFF`'s `_unixErrorHandler`.
///
/// # Safety
///
/// `module` and `fmt` must be null or valid C strings, and `ap` must match `fmt`.
unsafe extern "C" fn default_error_handler(
    module: *const c_char,
    fmt: *const c_char,
    ap: TiffVaList,
) {
    catch_c((), || {
        let mut buf = [0u8; MAX_DIAG_BYTES];
        let len = format_diagnostic_into(false, module, fmt, ap, &mut buf);
        write_stderr_bytes(&buf[..len]);
    });
}

/// Default stderr warning handler matching `LibTIFF`'s `_unixWarningHandler`.
///
/// # Safety
///
/// `module` and `fmt` must be null or valid C strings, and `ap` must match `fmt`.
unsafe extern "C" fn default_warning_handler(
    module: *const c_char,
    fmt: *const c_char,
    ap: TiffVaList,
) {
    catch_c((), || {
        let mut buf = [0u8; MAX_DIAG_BYTES];
        let len = format_diagnostic_into(true, module, fmt, ap, &mut buf);
        write_stderr_bytes(&buf[..len]);
    });
}

fn current_handlers() -> GlobalDiagnostics {
    GLOBAL_DIAGNOSTICS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .to_owned()
}

fn dispatch_global_error(
    fd: ThandleT,
    module: *const c_char,
    fmt: *const c_char,
    va: &mut NativeVaList,
) {
    let handlers = current_handlers();
    if let Some(h) = handlers.error_handler {
        let mut copy = *va;
        with_tiff_va(&mut copy, |ap_arg| {
            // SAFETY: Registered C error handler expects valid C strings and `va_list`.
            unsafe { h(module, fmt, ap_arg) };
        });
    }
    if let Some(h_ext) = handlers.error_handler_ext {
        let mut copy = *va;
        with_tiff_va(&mut copy, |ap_arg| {
            // SAFETY: Registered C extended error handler expects client handle, strings, and `va_list`.
            unsafe { h_ext(fd, module, fmt, ap_arg) };
        });
    }
}

fn dispatch_global_warning(
    fd: ThandleT,
    module: *const c_char,
    fmt: *const c_char,
    va: &mut NativeVaList,
) {
    let handlers = current_handlers();
    if let Some(h) = handlers.warning_handler {
        let mut copy = *va;
        with_tiff_va(&mut copy, |ap_arg| {
            // SAFETY: Registered C warning handler expects valid C strings and `va_list`.
            unsafe { h(module, fmt, ap_arg) };
        });
    }
    if let Some(h_ext) = handlers.warning_handler_ext {
        let mut copy = *va;
        with_tiff_va(&mut copy, |ap_arg| {
            // SAFETY: Registered C extended warning handler expects client handle, strings, and `va_list`.
            unsafe { h_ext(fd, module, fmt, ap_arg) };
        });
    }
}

/// Emits an open-failure diagnostic using `opts`'s re-entrant handler (if set) or global handlers.
pub(crate) fn emit_tif_error_with_opts(
    opts: &crate::options::CabiOpenOptions,
    module: *const c_char,
    msg: &CStr,
) {
    with_cstr_va(msg, |va| {
        if let Some(h_r) = opts.error_handler {
            let mut copy = *va;
            let stop = with_tiff_va(&mut copy, |ap_arg| {
                // SAFETY: Caller registered `h_r` on `TIFFOpenOptions`; pass null `tif` because open failed.
                unsafe {
                    h_r(
                        std::ptr::null_mut(),
                        opts.error_user_data,
                        module,
                        c"%s".as_ptr(),
                        ap_arg,
                    )
                }
            });
            if stop != 0 {
                return;
            }
        }
        dispatch_global_error(std::ptr::null_mut(), module, c"%s".as_ptr(), va);
    });
}

fn emit_tif_diag(is_warning: bool, tif: *mut Tiff, module: &str, msg_fmt: &str, args: &[&str]) {
    let formatted = format_simple(msg_fmt, args);
    let c_mod =
        CString::new(module).unwrap_or_else(|_| CString::new("libtiff").unwrap_or_default());
    let fallback = if is_warning {
        "TIFF warning"
    } else {
        "TIFF error"
    };
    let c_msg =
        CString::new(formatted).unwrap_or_else(|_| CString::new(fallback).unwrap_or_default());
    with_cstr_va(&c_msg, |va| {
        if is_warning {
            dispatch_warning_ext_r(tif, c_mod.as_ptr(), c"%s".as_ptr(), va);
        } else {
            dispatch_error_ext_r(tif, c_mod.as_ptr(), c"%s".as_ptr(), va);
        }
    });
}

/// Emits an internal error message through `TIFFErrorExtR` semantics so C handlers see it.
pub(crate) fn emit_tif_error(tif: *mut Tiff, module: &str, msg_fmt: &str, args: &[&str]) {
    emit_tif_diag(false, tif, module, msg_fmt, args);
}

/// Emits an internal warning message through `TIFFWarningExtR` semantics so C handlers see it.
pub(crate) fn emit_tif_warning(tif: *mut Tiff, module: &str, msg_fmt: &str, args: &[&str]) {
    emit_tif_diag(true, tif, module, msg_fmt, args);
}

fn format_simple(template: &str, args: &[&str]) -> String {
    if args.is_empty() {
        return template.to_owned();
    }
    let mut out = String::with_capacity(template.len() + 32);
    let mut idx = 0usize;
    let bytes = template.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() {
            if bytes[i..].starts_with(b"%s") && idx < args.len() {
                out.push_str(args[idx]);
                idx += 1;
                i += 2;
                continue;
            }
            if bytes[i..].starts_with(b"%llu") && idx < args.len() {
                out.push_str(args[idx]);
                idx += 1;
                i += 4;
                continue;
            }
        }
        out.push(char::from(bytes[i]));
        i += 1;
    }
    out
}

fn dispatch_error_ext_r(
    tif: *mut Tiff,
    module: *const c_char,
    fmt: *const c_char,
    va: &mut NativeVaList,
) {
    let (client_data, handler_ext_r, user_data) = crate::handle::tif_error_handler_parts(tif);
    if let Some(h_r) = handler_ext_r {
        let mut copy = *va;
        let stop = with_tiff_va(&mut copy, |ap_arg| {
            // SAFETY: Caller registered `h_r` on `TIFFOpenOptions`; `tif` and `user_data` are forwarded verbatim.
            unsafe { h_r(tif, user_data, module, fmt, ap_arg) }
        });
        if stop != 0 {
            return;
        }
    }
    dispatch_global_error(client_data, module, fmt, va);
}

fn dispatch_warning_ext_r(
    tif: *mut Tiff,
    module: *const c_char,
    fmt: *const c_char,
    va: &mut NativeVaList,
) {
    let (client_data, handler_ext_r, user_data) = crate::handle::tif_warning_handler_parts(tif);
    if let Some(h_r) = handler_ext_r {
        let mut copy = *va;
        let stop = with_tiff_va(&mut copy, |ap_arg| {
            // SAFETY: Caller registered `h_r` on `TIFFOpenOptions`; `tif` and `user_data` are forwarded verbatim.
            unsafe { h_r(tif, user_data, module, fmt, ap_arg) }
        });
        if stop != 0 {
            return;
        }
    }
    dispatch_global_warning(client_data, module, fmt, va);
}

/// Replaces the global `TIFFErrorHandler` and returns the previous handler.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFSetErrorHandler(handler: TiffErrorHandler) -> TiffErrorHandler {
    catch_c(None, || {
        let mut guard = GLOBAL_DIAGNOSTICS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = guard.error_handler;
        guard.error_handler = handler;
        prev
    })
}

/// Replaces the global `TIFFErrorHandlerExt` and returns the previous handler.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFSetErrorHandlerExt(handler: TiffErrorHandlerExt) -> TiffErrorHandlerExt {
    catch_c(None, || {
        let mut guard = GLOBAL_DIAGNOSTICS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = guard.error_handler_ext;
        guard.error_handler_ext = handler;
        prev
    })
}

/// Replaces the global `TIFFWarningHandler` and returns the previous handler.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFSetWarningHandler(handler: TiffErrorHandler) -> TiffErrorHandler {
    catch_c(None, || {
        let mut guard = GLOBAL_DIAGNOSTICS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = guard.warning_handler;
        guard.warning_handler = handler;
        prev
    })
}

/// Replaces the global `TIFFWarningHandlerExt` and returns the previous handler.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFSetWarningHandlerExt(handler: TiffErrorHandlerExt) -> TiffErrorHandlerExt {
    catch_c(None, || {
        let mut guard = GLOBAL_DIAGNOSTICS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = guard.warning_handler_ext;
        guard.warning_handler_ext = handler;
        prev
    })
}

#[derive(Clone, Copy)]
enum DiagKind {
    ErrorGlobal(ThandleT),
    ErrorExtR(*mut Tiff),
    WarningGlobal(ThandleT),
    WarningExtR(*mut Tiff),
}

// SAFETY: `ap` must be null or point to a `NativeVaList` initialized by the variadic trampoline.
unsafe fn dispatch_from_va_ptr(
    kind: DiagKind,
    module: *const c_char,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) {
    catch_c((), || {
        if !ap.is_null() {
            // SAFETY: Variadic trampoline initializes `ap` on stack before invoking dispatcher.
            let mut va = unsafe { *ap };
            match kind {
                DiagKind::ErrorGlobal(fd) => dispatch_global_error(fd, module, fmt, &mut va),
                DiagKind::ErrorExtR(tif) => dispatch_error_ext_r(tif, module, fmt, &mut va),
                DiagKind::WarningGlobal(fd) => dispatch_global_warning(fd, module, fmt, &mut va),
                DiagKind::WarningExtR(tif) => dispatch_warning_ext_r(tif, module, fmt, &mut va),
            }
            // SAFETY: Write updated cursor back to `ap`.
            unsafe { *ap = va };
        }
    });
}

unsafe extern "C" fn tiff_error_dispatch(
    module: *const c_char,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) {
    // SAFETY: Caller passes variadic state pointer initialized by trampoline.
    unsafe {
        dispatch_from_va_ptr(DiagKind::ErrorGlobal(std::ptr::null_mut()), module, fmt, ap);
    }
}

unsafe extern "C" fn tiff_error_ext_dispatch(
    fd: ThandleT,
    module: *const c_char,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) {
    // SAFETY: Caller passes variadic state pointer initialized by trampoline.
    unsafe { dispatch_from_va_ptr(DiagKind::ErrorGlobal(fd), module, fmt, ap) };
}

unsafe extern "C" fn tiff_error_ext_r_dispatch(
    tif: *mut Tiff,
    module: *const c_char,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) {
    // SAFETY: Caller passes variadic state pointer initialized by trampoline.
    unsafe { dispatch_from_va_ptr(DiagKind::ErrorExtR(tif), module, fmt, ap) };
}

unsafe extern "C" fn tiff_warning_dispatch(
    module: *const c_char,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) {
    // SAFETY: Caller passes variadic state pointer initialized by trampoline.
    unsafe {
        dispatch_from_va_ptr(
            DiagKind::WarningGlobal(std::ptr::null_mut()),
            module,
            fmt,
            ap,
        );
    }
}

unsafe extern "C" fn tiff_warning_ext_dispatch(
    fd: ThandleT,
    module: *const c_char,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) {
    // SAFETY: Caller passes variadic state pointer initialized by trampoline.
    unsafe { dispatch_from_va_ptr(DiagKind::WarningGlobal(fd), module, fmt, ap) };
}

unsafe extern "C" fn tiff_warning_ext_r_dispatch(
    tif: *mut Tiff,
    module: *const c_char,
    fmt: *const c_char,
    ap: *mut NativeVaList,
) {
    // SAFETY: Caller passes variadic state pointer initialized by trampoline.
    unsafe { dispatch_from_va_ptr(DiagKind::WarningExtR(tif), module, fmt, ap) };
}

define_c_variadic_fn!(pub fn TIFFError(fixed = 2) -> () => tiff_error_dispatch;);
define_c_variadic_fn!(pub fn TIFFErrorExt(fixed = 3) -> () => tiff_error_ext_dispatch;);
define_c_variadic_fn!(pub fn TIFFErrorExtR(fixed = 3) -> () => tiff_error_ext_r_dispatch;);
define_c_variadic_fn!(pub fn TIFFWarning(fixed = 2) -> () => tiff_warning_dispatch;);
define_c_variadic_fn!(pub fn TIFFWarningExt(fixed = 3) -> () => tiff_warning_ext_dispatch;);
define_c_variadic_fn!(pub fn TIFFWarningExtR(fixed = 3) -> () => tiff_warning_ext_r_dispatch;);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_diagnostic_null_and_precision_paths() {
        // SAFETY: Exercises null `va_list` and C string precision/NUL termination paths safely.
        unsafe {
            assert!(tiff_va_to_native(std::ptr::null_mut()).is_none());
            let mut reader = RawCStrReader;
            let mut seen = 0usize;
            reader.with_c_bytes(c"hi".as_ptr().cast(), Some(10), &mut |opt| {
                seen = opt.map_or(0, <[u8]>::len);
            });
            assert_eq!(seen, 2);
            reader.with_c_bytes(std::ptr::null(), None, &mut |opt| assert!(opt.is_none()));
            reader.with_c_bytes(c"hi".as_ptr().cast(), Some(0), &mut |opt| {
                assert_eq!(opt, Some(b"".as_slice()));
            });

            let mut buf = [0u8; MAX_DIAG_BYTES];
            let len = format_diagnostic_into(
                false,
                c"Mod".as_ptr(),
                c"plain".as_ptr(),
                std::ptr::null_mut(),
                &mut buf,
            );
            assert_eq!(&buf[..len], b"Mod: plain.\n");
            let wlen = format_diagnostic_into(
                true,
                std::ptr::null(),
                c"w".as_ptr(),
                std::ptr::null_mut(),
                &mut buf,
            );
            assert_eq!(&buf[..wlen], b"Warning, w.\n");
            let empty_len = format_diagnostic_into(
                false,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut buf,
            );
            assert_eq!(&buf[..empty_len], b".\n");
            assert_eq!(format_simple("a %s %llu %%", &["b", "3"]), "a b 3 %%");
            emit_tif_error(std::ptr::null_mut(), "a\0b", "c\0d", &[]);
            emit_tif_warning(std::ptr::null_mut(), "a\0b", "w\0d", &[]);

            tiff_error_dispatch(std::ptr::null(), std::ptr::null(), std::ptr::null_mut());
            tiff_error_ext_dispatch(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            tiff_error_ext_r_dispatch(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            tiff_warning_dispatch(std::ptr::null(), std::ptr::null(), std::ptr::null_mut());
            tiff_warning_ext_dispatch(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            tiff_warning_ext_r_dispatch(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
        }
    }
}
