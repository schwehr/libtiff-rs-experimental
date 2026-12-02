// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `TIFFOpenOptions` C ABI lifecycle and option setters.

use std::ffi::{c_int, c_void};
use std::ptr;

use crate::abi_types::{Tiff, TiffErrorHandlerExtR, TiffOpenOptions, TmsizeT};
use crate::core_bridge::catch_c;

/// Internal Rust backing struct for opaque C `*mut TIFFOpenOptions`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CabiOpenOptions {
    pub(crate) error_handler: TiffErrorHandlerExtR,
    pub(crate) error_user_data: *mut c_void,
    pub(crate) warning_handler: TiffErrorHandlerExtR,
    pub(crate) warning_user_data: *mut c_void,
    pub(crate) max_single_mem_alloc: u64,
    pub(crate) max_cumulated_mem_alloc: u64,
    pub(crate) warn_about_unknown_tags: bool,
}

impl CabiOpenOptions {
    /// Clones options referenced by an optional C pointer, returning defaults for null.
    ///
    /// # Safety
    ///
    /// `opts` must be null or a live pointer previously allocated by [`TIFFOpenOptionsAlloc`].
    pub(crate) unsafe fn clone_from_ptr(opts: *const TiffOpenOptions) -> Self {
        if opts.is_null() {
            return Self::default();
        }
        // SAFETY: Caller guarantees non-null `opts` points to a live `CabiOpenOptions`.
        unsafe { *opts.cast::<Self>() }
    }
}

/// Returns `max_single_mem_alloc` configured on `tif`, or `None` if `tif` is null.
pub(crate) fn tif_max_single_mem_alloc(tif: *mut Tiff) -> Option<u64> {
    crate::handle::tif_max_single_mem_alloc(tif)
}

/// Allocates a default-initialized `TIFFOpenOptions` handle.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFOpenOptionsAlloc() -> *mut TiffOpenOptions {
    catch_c(ptr::null_mut(), || {
        Box::into_raw(Box::new(CabiOpenOptions::default())).cast::<TiffOpenOptions>()
    })
}

/// Frees a `TIFFOpenOptions` handle allocated by [`TIFFOpenOptionsAlloc`].
///
/// # Safety
///
/// `opts` must be null or a pointer previously returned by [`TIFFOpenOptionsAlloc`] that
/// has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenOptionsFree(opts: *mut TiffOpenOptions) {
    catch_c((), || {
        if opts.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `opts` was produced by `Box::into_raw` in `TIFFOpenOptionsAlloc`.
        let boxed = unsafe { Box::from_raw(opts.cast::<CabiOpenOptions>()) };
        drop(boxed);
    });
}

/// Sets the maximum single memory allocation allowed for handles opened with `opts`.
///
/// # Safety
///
/// `opts` must be null or a live `TIFFOpenOptions` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenOptionsSetMaxSingleMemAlloc(
    opts: *mut TiffOpenOptions,
    max_single_mem_alloc: TmsizeT,
) {
    catch_c((), || {
        if opts.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `opts` points to an initialized `CabiOpenOptions`.
        let inner = unsafe { &mut *opts.cast::<CabiOpenOptions>() };
        inner.max_single_mem_alloc = if max_single_mem_alloc > 0 {
            max_single_mem_alloc.cast_unsigned() as u64
        } else {
            0
        };
    });
}

/// Sets the maximum cumulative memory allocation allowed for handles opened with `opts`.
///
/// # Safety
///
/// `opts` must be null or a live `TIFFOpenOptions` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenOptionsSetMaxCumulatedMemAlloc(
    opts: *mut TiffOpenOptions,
    max_cumulated_mem_alloc: TmsizeT,
) {
    catch_c((), || {
        if opts.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `opts` points to an initialized `CabiOpenOptions`.
        let inner = unsafe { &mut *opts.cast::<CabiOpenOptions>() };
        inner.max_cumulated_mem_alloc = if max_cumulated_mem_alloc > 0 {
            max_cumulated_mem_alloc.cast_unsigned() as u64
        } else {
            0
        };
    });
}

/// Enables or disables unknown-tag warnings for handles opened with `opts`.
///
/// # Safety
///
/// `opts` must be null or a live `TIFFOpenOptions` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenOptionsSetWarnAboutUnknownTags(
    opts: *mut TiffOpenOptions,
    warn_about_unknown_tags: c_int,
) {
    catch_c((), || {
        if opts.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `opts` points to an initialized `CabiOpenOptions`.
        let inner = unsafe { &mut *opts.cast::<CabiOpenOptions>() };
        inner.warn_about_unknown_tags = warn_about_unknown_tags != 0;
    });
}

/// Sets a re-entrant per-handle error handler callback and user context pointer on `opts`.
///
/// # Safety
///
/// `opts` must be null or a live `TIFFOpenOptions` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenOptionsSetErrorHandlerExtR(
    opts: *mut TiffOpenOptions,
    handler: TiffErrorHandlerExtR,
    errorhandler_user_data: *mut c_void,
) {
    catch_c((), || {
        if opts.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `opts` points to an initialized `CabiOpenOptions`.
        let inner = unsafe { &mut *opts.cast::<CabiOpenOptions>() };
        inner.error_handler = handler;
        inner.error_user_data = errorhandler_user_data;
    });
}

/// Sets a re-entrant per-handle warning handler callback and user context pointer on `opts`.
///
/// # Safety
///
/// `opts` must be null or a live `TIFFOpenOptions` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenOptionsSetWarningHandlerExtR(
    opts: *mut TiffOpenOptions,
    handler: TiffErrorHandlerExtR,
    warnhandler_user_data: *mut c_void,
) {
    catch_c((), || {
        if opts.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `opts` points to an initialized `CabiOpenOptions`.
        let inner = unsafe { &mut *opts.cast::<CabiOpenOptions>() };
        inner.warning_handler = handler;
        inner.warning_user_data = warnhandler_user_data;
    });
}
