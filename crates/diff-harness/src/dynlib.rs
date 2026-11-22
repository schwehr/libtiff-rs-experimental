// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency dynamic library loader (`dlopen`/`dlsym` on Unix, `LoadLibraryW` on Windows).

use core::ffi::{CStr, c_char, c_int, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::ops::Deref;
use std::ffi::CString;

/// Errors returned while dynamically loading or resolving symbols from a shared library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DynError {
    /// Library path could not be represented as a C string.
    InvalidPath(String),
    /// Shared library failed to open across all candidate paths.
    OpenFailed(String),
    /// Requested symbol was not exported by the loaded library.
    SymbolNotFound(String),
}

impl fmt::Display for DynError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(p) => write!(f, "invalid library path: {p}"),
            Self::OpenFailed(msg) => write!(f, "failed to load shared library: {msg}"),
            Self::SymbolNotFound(sym) => write!(f, "symbol not found: {sym}"),
        }
    }
}

#[cfg(unix)]
const RTLD_LAZY: c_int = 1;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_module: *mut c_void) -> c_int;
    fn GetLastError() -> u32;
}

/// Lifetime-bound resolved symbol handle tied to its owning [`DynLibrary`].
#[derive(Debug, Clone, Copy)]
pub struct Symbol<'lib, T: Copy> {
    value: T,
    _marker: PhantomData<&'lib DynLibrary>,
}

impl<T: Copy> Deref for Symbol<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

/// Handle to a dynamically loaded shared library closed automatically on drop.
pub struct DynLibrary {
    handle: *mut c_void,
}

impl DynLibrary {
    /// Attempt to open the first loadable library path in `candidates`.
    pub fn open_first(candidates: &[&str]) -> Result<Self, DynError> {
        let mut last_err = String::from("no candidates supplied");
        for path in candidates {
            let cpath =
                CString::new(*path).map_err(|_| DynError::InvalidPath((*path).to_owned()))?;
            #[cfg(unix)]
            {
                // SAFETY: `cpath` is valid NUL-terminated UTF-8/ASCII path.
                let h = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
                if !h.is_null() {
                    return Ok(Self { handle: h });
                }
                // SAFETY: `dlerror()` returns thread-local diagnostic pointer or NULL.
                let err_ptr = unsafe { dlerror() };
                if !err_ptr.is_null() {
                    last_err = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                }
            }
            #[cfg(windows)]
            {
                let wide: Vec<u16> = path.encode_utf16().chain(core::iter::once(0)).collect();
                // SAFETY: `wide` is a valid NUL-terminated UTF-16 path.
                let h = unsafe { LoadLibraryW(wide.as_ptr()) };
                if !h.is_null() {
                    return Ok(Self { handle: h });
                }
                let code = unsafe { GetLastError() };
                last_err = format!("LoadLibraryW({path}) failed with Win32 error {code}");
            }
        }
        Err(DynError::OpenFailed(last_err))
    }

    /// Resolve a raw symbol pointer by NUL-free symbol name.
    pub fn resolve_raw(&self, name: &str) -> Result<*mut c_void, DynError> {
        let cname = CString::new(name).map_err(|_| DynError::InvalidPath(name.to_owned()))?;
        #[cfg(unix)]
        {
            // SAFETY: `self.handle` is an open `dlopen` handle and `cname` is NUL-terminated.
            let ptr = unsafe { dlsym(self.handle, cname.as_ptr()) };
            if ptr.is_null() {
                return Err(DynError::SymbolNotFound(name.to_owned()));
            }
            Ok(ptr)
        }
        #[cfg(windows)]
        {
            // SAFETY: `self.handle` is a valid `HMODULE` and `cname` is NUL-terminated.
            let ptr = unsafe { GetProcAddress(self.handle, cname.as_ptr()) };
            if ptr.is_null() {
                return Err(DynError::SymbolNotFound(name.to_owned()));
            }
            Ok(ptr)
        }
    }

    /// Transmute a resolved symbol pointer to a lifetime-bound function pointer [`Symbol`].
    ///
    /// # Safety
    /// Caller guarantees `T` is a pointer-sized C ABI `extern "C" fn` type whose signature matches
    /// the exported C symbol in the loaded library, and will not be invoked beyond `'lib`.
    pub unsafe fn symbol<'lib, T: Copy>(
        &'lib self,
        name: &str,
    ) -> Result<Symbol<'lib, T>, DynError> {
        const {
            assert!(
                core::mem::size_of::<T>() == core::mem::size_of::<*mut c_void>(),
                "DynLibrary::symbol requires T to have exact pointer size"
            );
        }
        let ptr = self.resolve_raw(name)?;
        // SAFETY: Pointer size asserted at compile time; signature asserted by caller contract.
        let value = unsafe { core::mem::transmute_copy::<*mut c_void, T>(&ptr) };
        Ok(Symbol {
            value,
            _marker: PhantomData,
        })
    }
}

impl Drop for DynLibrary {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by a successful `dlopen` call.
            unsafe {
                dlclose(self.handle);
            }
        }
        #[cfg(windows)]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by a successful `LoadLibraryW` call.
            unsafe {
                FreeLibrary(self.handle);
            }
        }
    }
}
