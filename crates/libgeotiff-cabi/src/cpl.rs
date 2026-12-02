// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Exported `cpl_serv.h` allocator, error handling, string-list (`CSL*`), locale-safe
//! `GTIFStrtod`, CSV filename hook, and line-reading C ABI entrypoints.

use core::ffi::{c_char, c_int, c_void};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::cell::RefCell;
use std::io::Write as _;
use std::sync::Mutex;

use c_variadic_abi::printf::{CStrReader, PrintfConfig, SliceByteSink, vformat_to_sink};
use c_variadic_abi::trampoline::NativeVaList;

use crate::abi_types::{CFile, CplErr, CplErrorHandler, CsvFilenameHook};
use crate::catch_ffi;
use crate::ffi_externs::{
    alloc_c_bytes_sanitized, alloc_c_uninit, alloc_c_zeroed, c_free, c_realloc, cstr_bytes,
    cstr_to_string_lossy, read_c_line_raw, write_c_str_bytes,
};

const MAX_CPL_ERR_BYTES: usize = 4096;

static LAST_ERR_NO: Mutex<c_int> = Mutex::new(0);
static ERROR_HANDLER: AtomicUsize = AtomicUsize::new(0);
static CSV_FILENAME_HOOK: AtomicUsize = AtomicUsize::new(0);
static EMPTY_FIELD_STR: &[u8] = b"\0";

thread_local! {
    static CPL_READ_LINE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static LAST_ERR_BUF: RefCell<[u8; MAX_CPL_ERR_BYTES]> = const {
        RefCell::new([0; MAX_CPL_ERR_BYTES])
    };
}

fn empty_cstr_ptr() -> *const c_char {
    EMPTY_FIELD_STR.as_ptr().cast::<c_char>()
}

/// Records the numeric error code and copies `msg` into thread-local error storage.
fn store_last_error(err_no: c_int, msg: &str) {
    let mut guard = crate::lock_unpoisoned(&LAST_ERR_NO);
    *guard = err_no;
    LAST_ERR_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        write_c_str_bytes(&mut *buf, msg);
    });
}

fn current_error_handler() -> Option<unsafe extern "C-unwind" fn(CplErr, c_int, *const c_char)> {
    let addr = ERROR_HANDLER.load(Ordering::Acquire);
    if addr == 0 {
        None
    } else {
        // SAFETY: `addr` was stored from a valid `CplErrorHandler`; invoking via `C-unwind` preserves `catch_ffi` in `--release`.
        Some(unsafe {
            core::mem::transmute::<usize, unsafe extern "C-unwind" fn(CplErr, c_int, *const c_char)>(
                addr,
            )
        })
    }
}

struct RawCStringReader;

impl CStrReader for RawCStringReader {
    // SAFETY: Caller guarantees non-null `ptr` is valid for up to `max_len` bytes or until NUL.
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
        let limit = max_len.unwrap_or(1_048_576);
        let mut len = 0_usize;
        while len < limit {
            // SAFETY: Bounded read up to caller limit or NUL terminator.
            if unsafe { base.add(len).read() } == 0 {
                break;
            }
            len += 1;
        }
        // SAFETY: `base[..len]` is valid readable memory for the callback invocation.
        cb(Some(unsafe { core::slice::from_raw_parts(base, len) }));
    }
}

/// Formats and records a CPL diagnostic message, invoking any installed error handler.
pub(crate) fn emit_cpl_error(err_class: c_int, err_no: c_int, msg: &str) {
    let class = CplErr::from_raw(err_class.cast_unsigned()).unwrap_or(CplErr::Failure);
    if class == CplErr::None {
        return;
    }
    store_last_error(err_no, msg);
    if let Some(handler) = current_error_handler() {
        let mut cb_buf = [0_u8; MAX_CPL_ERR_BYTES];
        let msg_ptr = write_c_str_bytes(&mut cb_buf, msg);
        // SAFETY: `msg_ptr` points to a stack NUL-terminated buffer valid for the duration of `handler`.
        unsafe { handler(class, err_no, msg_ptr) };
    } else if class != CplErr::Log {
        let label = match class {
            CplErr::Warning => "Warning",
            CplErr::Fatal => "FATAL",
            _ => "ERROR",
        };
        let _ = writeln!(std::io::stderr(), "{label} {err_no}: {msg}");
    }
}

/// Internal dispatcher invoked by the variadic `gtCPLError` trampoline.
pub(crate) extern "C" fn gt_cpl_error_dispatch(
    err_class: c_int,
    err_no: c_int,
    fmt: *const c_char,
    args: &mut NativeVaList,
) {
    catch_ffi((), || {
        let mut fmt_buf = [0_u8; MAX_CPL_ERR_BYTES];
        let msg = if let Some(fmt_bytes) = cstr_bytes(fmt) {
            let mut reader = RawCStringReader;
            let mut sink = SliceByteSink::new(&mut fmt_buf);
            // SAFETY: `args` points to a valid `NativeVaList` constructed by `define_c_variadic_fn!`.
            match unsafe {
                vformat_to_sink(
                    fmt_bytes,
                    args,
                    &mut reader,
                    &mut sink,
                    PrintfConfig::default(),
                )
            } {
                Ok(()) => {
                    let len = sink.finish().min(MAX_CPL_ERR_BYTES - 1);
                    String::from_utf8_lossy(&fmt_buf[..len]).into_owned()
                }
                Err(_) => String::from_utf8_lossy(fmt_bytes).into_owned(),
            }
        } else {
            String::new()
        };
        emit_cpl_error(err_class, err_no, &msg);
    });
}

fn check_alloc_oom(ptr: *mut c_void, label: &str) -> *mut c_void {
    if ptr.is_null() {
        emit_cpl_error(
            CplErr::Failure as c_int,
            crate::abi_types::CPLE_OUT_OF_MEMORY,
            label,
        );
    }
    ptr
}

/// Allocates `nSize` bytes (`gtCPLMalloc`), recording `CPLE_OutOfMemory` on negative size or OOM.
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLMalloc(size: c_int) -> *mut c_void {
    catch_ffi(core::ptr::null_mut(), || {
        if size < 0 {
            emit_cpl_error(
                CplErr::Failure as c_int,
                crate::abi_types::CPLE_ILLEGAL_ARG,
                "gtCPLMalloc(): negative allocation size",
            );
            return core::ptr::null_mut();
        }
        let bytes = usize::try_from(size).unwrap_or(0).max(1);
        check_alloc_oom(alloc_c_uninit(bytes), "gtCPLMalloc(): out of memory")
    })
}

/// Allocates `nCount * nSize` zeroed bytes (`gtCPLCalloc`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLCalloc(count: c_int, size: c_int) -> *mut c_void {
    catch_ffi(core::ptr::null_mut(), || {
        if count < 0 || size < 0 {
            emit_cpl_error(
                CplErr::Failure as c_int,
                crate::abi_types::CPLE_ILLEGAL_ARG,
                "gtCPLCalloc(): negative count or size",
            );
            return core::ptr::null_mut();
        }
        let ptr = usize::try_from(count)
            .ok()
            .and_then(|c| usize::try_from(size).ok().and_then(|s| c.checked_mul(s)))
            .map_or(core::ptr::null_mut(), |bytes| alloc_c_zeroed(bytes.max(1)));
        check_alloc_oom(ptr, "gtCPLCalloc(): out of memory")
    })
}

/// Resizes an existing allocation (`gtCPLRealloc`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLRealloc(ptr: *mut c_void, size: c_int) -> *mut c_void {
    catch_ffi(core::ptr::null_mut(), || {
        if size < 0 {
            emit_cpl_error(
                CplErr::Failure as c_int,
                crate::abi_types::CPLE_ILLEGAL_ARG,
                "gtCPLRealloc(): negative allocation size",
            );
            return core::ptr::null_mut();
        }
        if ptr.is_null() {
            return gtCPLMalloc(size);
        }
        let bytes = usize::try_from(size).unwrap_or(0).max(1);
        check_alloc_oom(c_realloc(ptr, bytes), "gtCPLRealloc(): out of memory")
    })
}

/// Duplicates a C string via `gtCPLMalloc`, returning `""` when `psz_string` is null (`gtCPLStrdup`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLStrdup(psz_string: *const c_char) -> *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        let bytes = cstr_bytes(psz_string).unwrap_or(b"");
        alloc_c_bytes_sanitized(bytes)
    })
}

/// Reads a single newline-terminated line from `fp`, stripping trailing `\r`/`\n` (`gtCPLReadLine`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLReadLine(fp: *mut CFile) -> *const c_char {
    catch_ffi(core::ptr::null(), || {
        let Some(mut line) = read_c_line_raw(fp) else {
            return core::ptr::null();
        };
        while line.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
            line.pop();
        }
        line.push(0);
        CPL_READ_LINE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            *buf = line;
            buf.as_ptr().cast::<c_char>()
        })
    })
}

/// Resets the stored last CPL error number and message (`gtCPLErrorReset`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLErrorReset() {
    catch_ffi((), || {
        store_last_error(0, "");
    });
}

/// Returns the most recent CPL error number (`gtCPLGetLastErrorNo`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLGetLastErrorNo() -> c_int {
    catch_ffi(0, || *crate::lock_unpoisoned(&LAST_ERR_NO))
}

/// Returns a pointer to the most recent CPL error message (`gtCPLGetLastErrorMsg`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLGetLastErrorMsg() -> *const c_char {
    catch_ffi(empty_cstr_ptr(), || {
        LAST_ERR_BUF.with(|cell| cell.borrow().as_ptr().cast::<c_char>())
    })
}

/// Installs or clears (`NULL`) the global CPL error handler (`gtCPLSetErrorHandler`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCPLSetErrorHandler(handler: CplErrorHandler) {
    catch_ffi((), || {
        let addr = handler.map_or(0, |f| f as usize);
        ERROR_HANDLER.store(addr, Ordering::Release);
    });
}

/// Logs an assertion failure via `gtCPLError(CE_Fatal, CPLE_AssertionFailed, ...)` (`gt_CPLAssert`).
#[unsafe(no_mangle)]
pub extern "C" fn gt_CPLAssert(expression: *const c_char, file: *const c_char, line: c_int) {
    catch_ffi((), || {
        let expr_str = cstr_to_string_lossy(expression).unwrap_or_else(|| "<null>".to_string());
        let file_str = cstr_to_string_lossy(file).unwrap_or_else(|| "<unknown>".to_string());
        let msg = format!("Assertion `{expr_str}` failed in file `{file_str}`, line {line}");
        emit_cpl_error(
            CplErr::Fatal as c_int,
            crate::abi_types::CPLE_ASSERTION_FAILED,
            &msg,
        );
    });
}

/// Counts strings in a `NULL`-terminated `char **` list (`gtCSLCount`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCSLCount(str_list: *mut *mut c_char) -> c_int {
    catch_ffi(0, || {
        if str_list.is_null() {
            return 0;
        }
        let mut count = 0_usize;
        // SAFETY: `str_list` is a `NULL`-terminated array of `char*` pointers.
        unsafe {
            while !str_list.add(count).read().is_null() {
                count = count.saturating_add(1);
            }
        }
        c_int::try_from(count).unwrap_or(c_int::MAX)
    })
}

/// Appends a copy of `new_string` to a `NULL`-terminated `CSL` string list (`gtCSLAddString`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCSLAddString(
    mut str_list: *mut *mut c_char,
    new_string: *const c_char,
) -> *mut *mut c_char {
    catch_ffi(str_list, || {
        if new_string.is_null() {
            return str_list;
        }
        let count = usize::try_from(gtCSLCount(str_list)).unwrap_or(0);
        let Some(byte_len) = count
            .checked_add(2)
            .and_then(|n| n.checked_mul(core::mem::size_of::<*mut c_char>()))
            .and_then(|b| c_int::try_from(b).ok())
        else {
            return str_list;
        };
        let resized = if str_list.is_null() {
            gtCPLMalloc(byte_len)
        } else {
            gtCPLRealloc(str_list.cast::<c_void>(), byte_len)
        }
        .cast::<*mut c_char>();
        if resized.is_null() {
            return str_list;
        }
        str_list = resized;
        let dup = gtCPLStrdup(new_string);
        // SAFETY: `str_list` has capacity for `count + 2` pointers (`count` existing + `dup` + `NULL`).
        unsafe {
            str_list.add(count).write(dup);
            str_list.add(count + 1).write(core::ptr::null_mut());
        }
        str_list
    })
}

/// Returns element `index` from `str_list`, or `""` when out of bounds or null (`gtCSLGetField`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCSLGetField(str_list: *mut *mut c_char, index: c_int) -> *const c_char {
    catch_ffi(empty_cstr_ptr(), || {
        if str_list.is_null() || index < 0 {
            return empty_cstr_ptr();
        }
        let count = gtCSLCount(str_list);
        if index >= count {
            return empty_cstr_ptr();
        }
        let idx = usize::try_from(index).unwrap_or(0);
        // SAFETY: `idx < count` and `gtCSLCount` stopped at `NULL`, so element `idx` is non-null.
        unsafe { str_list.add(idx).read() }.cast_const()
    })
}

/// Frees every string in a `CSL` string list and the list pointer array itself (`gtCSLDestroy`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCSLDestroy(str_list: *mut *mut c_char) {
    catch_ffi((), || {
        if str_list.is_null() {
            return;
        }
        let count = usize::try_from(gtCSLCount(str_list)).unwrap_or(0);
        for i in 0..count {
            // SAFETY: `i < count` within the `NULL`-terminated array.
            let elem = unsafe { str_list.add(i).read() };
            c_free(elem.cast::<c_void>());
        }
        c_free(str_list.cast::<c_void>());
    });
}

fn alloc_c_ptr_array(slots: usize) -> *mut *mut c_char {
    let ptr_sz = c_int::try_from(core::mem::size_of::<*mut c_char>()).unwrap_or(8);
    let c_slots = c_int::try_from(slots).unwrap_or(-1);
    gtCPLCalloc(c_slots, ptr_sz).cast::<*mut c_char>()
}

/// Duplicates an entire `CSL` string list (`gtCSLDuplicate`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCSLDuplicate(str_list: *mut *mut c_char) -> *mut *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        if str_list.is_null() {
            return core::ptr::null_mut();
        }
        let count = usize::try_from(gtCSLCount(str_list)).unwrap_or(0);
        let dup_list = alloc_c_ptr_array(count + 1);
        if dup_list.is_null() {
            return core::ptr::null_mut();
        }
        for i in 0..count {
            // SAFETY: `i < count` in both `str_list` and freshly allocated `dup_list`.
            unsafe {
                let s = str_list.add(i).read();
                dup_list.add(i).write(gtCPLStrdup(s));
            }
        }
        // SAFETY: `dup_list` has `count + 1` zeroed slots, terminating with `NULL`.
        unsafe {
            dup_list.add(count).write(core::ptr::null_mut());
        }
        dup_list
    })
}

/// Tokenizes `psz_string` splitting on ASCII space (`' '`), honoring double quotes (`gtCSLTokenizeString`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCSLTokenizeString(psz_string: *const c_char) -> *mut *mut c_char {
    static SPACE_DELIM: &[u8] = b" \0";
    gtCSLTokenizeStringComplex(psz_string, SPACE_DELIM.as_ptr().cast::<c_char>(), 1, 0)
}

/// Tokenizes `psz_string` using custom delimiter bytes, quote handling, and empty-token control (`gtCSLTokenizeStringComplex`).
#[unsafe(no_mangle)]
pub extern "C" fn gtCSLTokenizeStringComplex(
    psz_string: *const c_char,
    psz_delimiter: *const c_char,
    honor_strings: c_int,
    allow_empty_tokens: c_int,
) -> *mut *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        let Some(input) = cstr_bytes(psz_string) else {
            return core::ptr::null_mut();
        };
        let delims = cstr_bytes(psz_delimiter).unwrap_or(b"");
        if input.is_empty() {
            return alloc_c_ptr_array(1);
        }
        let mut tokens: Vec<Vec<u8>> = Vec::new();
        let mut current = Vec::new();
        let mut in_string = false;
        let mut had_token_content = false;
        let mut i = 0;

        while i < input.len() {
            let b = input[i];
            if honor_strings != 0 && b == b'"' {
                in_string = !in_string;
                had_token_content = true;
                i += 1;
                continue;
            }
            if honor_strings != 0
                && in_string
                && b == b'\\'
                && i + 1 < input.len()
                && input[i + 1] == b'"'
            {
                current.push(b'"');
                i += 2;
                continue;
            }
            if !in_string && delims.contains(&b) {
                if !current.is_empty() || had_token_content || allow_empty_tokens != 0 {
                    tokens.push(core::mem::take(&mut current));
                }
                had_token_content = false;
                i += 1;
                continue;
            }
            current.push(b);
            had_token_content = true;
            i += 1;
        }

        if !current.is_empty() || had_token_content {
            tokens.push(current);
        }

        let out = alloc_c_ptr_array(tokens.len() + 1);
        if out.is_null() {
            return core::ptr::null_mut();
        }
        for (idx, tok) in tokens.iter().enumerate() {
            let s = alloc_c_bytes_sanitized(tok);
            // SAFETY: `out` has `tokens.len() + 1` slots.
            unsafe { out.add(idx).write(s) };
        }
        out
    })
}

/// Parses a floating-point number strictly in the `"C"` locale (`GTIFStrtod`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFStrtod(nptr: *const c_char, endptr: *mut *mut c_char) -> f64 {
    catch_ffi(0.0, || {
        let Some(raw) = cstr_bytes(nptr) else {
            return 0.0;
        };
        let mut idx = 0_usize;
        while idx < raw.len() && matches!(raw[idx], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            idx += 1;
        }
        let start_num = idx;
        if idx < raw.len() && (raw[idx] == b'+' || raw[idx] == b'-') {
            idx += 1;
        }
        let after_sign = idx;

        let parsed_end = if raw[after_sign..].len() >= 8
            && raw[after_sign..after_sign + 8].eq_ignore_ascii_case(b"infinity")
        {
            Some(after_sign + 8)
        } else if raw[after_sign..].len() >= 3
            && (raw[after_sign..after_sign + 3].eq_ignore_ascii_case(b"inf")
                || raw[after_sign..after_sign + 3].eq_ignore_ascii_case(b"nan"))
        {
            Some(after_sign + 3)
        } else {
            let mut int_digits = 0_usize;
            while idx < raw.len() && raw[idx].is_ascii_digit() {
                idx += 1;
                int_digits += 1;
            }
            let mut frac_digits = 0_usize;
            if idx < raw.len() && raw[idx] == b'.' {
                idx += 1;
                while idx < raw.len() && raw[idx].is_ascii_digit() {
                    idx += 1;
                    frac_digits += 1;
                }
            }
            if int_digits == 0 && frac_digits == 0 {
                None
            } else {
                let mantissa_end = idx;
                if idx < raw.len() && (raw[idx] == b'e' || raw[idx] == b'E') {
                    let mut e_idx = idx + 1;
                    if e_idx < raw.len() && (raw[e_idx] == b'+' || raw[e_idx] == b'-') {
                        e_idx += 1;
                    }
                    let exp_start = e_idx;
                    while e_idx < raw.len() && raw[e_idx].is_ascii_digit() {
                        e_idx += 1;
                    }
                    if e_idx > exp_start {
                        idx = e_idx;
                    } else {
                        idx = mantissa_end;
                    }
                }
                Some(idx)
            }
        };

        let Some(end_off) = parsed_end else {
            if !endptr.is_null() {
                // SAFETY: `endptr` is non-null caller storage; `nptr` is returned unchanged when invalid.
                unsafe { endptr.write(nptr.cast_mut()) };
            }
            return 0.0;
        };

        let val = core::str::from_utf8(&raw[start_num..end_off])
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);

        if !endptr.is_null() {
            // SAFETY: `end_off <= raw.len()`, so `nptr.add(end_off)` stays within the input C string.
            unsafe { endptr.write(nptr.add(end_off).cast_mut()) };
        }
        val
    })
}

/// Registers an optional filename override callback for CSV lookups (`gtSetCSVFilenameHook`).
#[unsafe(no_mangle)]
pub extern "C" fn gtSetCSVFilenameHook(hook: CsvFilenameHook) {
    catch_ffi((), || {
        let addr = hook.map_or(0, |f| f as usize);
        CSV_FILENAME_HOOK.store(addr, Ordering::Release);
    });
}
