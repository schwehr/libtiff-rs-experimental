// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in C ABI shared and static library compatible with `LibGeoTIFF 1.7.4` (`libgeotiff.so.5`).
//!
//! All `extern "C"` entrypoints are wrapped in [`std::panic::catch_unwind`] via [`catch_ffi`],
//! backed by pure-Rust `libgeotiff-core`, `proj-lite-rs`, and `libtiff-core` via [`core_bridge`].

// FFI boundary crate: `unsafe` is required at C ABI pointer/asm boundaries and documented inline.
#![allow(unsafe_code)]
// C ABI functions validate raw caller pointers cleanly at runtime with null checks.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod abi_types;
mod alloc;
mod core_bridge;
mod cpl;
mod ffi_externs;
mod geotiff;
mod normalize;
mod simpletags;
mod variadic;

pub use alloc::{_GTIFFree, _GTIFcalloc, _GTIFmemcpy, _GTIFrealloc, _gtiff_size, GTIFFreeMemory};
pub use core_bridge::{
    _GTIFSetDefaultTIFF, XTIFFClientOpen, XTIFFClientOpenExt, XTIFFClose, XTIFFFdOpen,
    XTIFFFdOpenExt, XTIFFInitialize, XTIFFOpen, XTIFFOpenExt,
};
pub use cpl::{
    GTIFStrtod, gt_CPLAssert, gtCPLCalloc, gtCPLErrorReset, gtCPLGetLastErrorMsg,
    gtCPLGetLastErrorNo, gtCPLMalloc, gtCPLReadLine, gtCPLRealloc, gtCPLSetErrorHandler,
    gtCPLStrdup, gtCSLAddString, gtCSLCount, gtCSLDestroy, gtCSLDuplicate, gtCSLGetField,
    gtCSLTokenizeString, gtCSLTokenizeStringComplex, gtSetCSVFilenameHook,
};
pub use geotiff::{
    GTIFDirectoryInfo, GTIFFree, GTIFGetUserData, GTIFImageToPCS, GTIFImport, GTIFKeyCode,
    GTIFKeyGet, GTIFKeyGetASCII, GTIFKeyGetDOUBLE, GTIFKeyGetSHORT, GTIFKeyInfo, GTIFKeyName,
    GTIFKeyNameEx, GTIFNew, GTIFNewEx, GTIFNewSimpleTags, GTIFNewWithMethods, GTIFNewWithMethodsEx,
    GTIFPCSToImage, GTIFPrint, GTIFSetVersionNumbers, GTIFTagCode, GTIFTagName, GTIFTypeCode,
    GTIFTypeName, GTIFValueCode, GTIFValueName, GTIFValueNameEx, GTIFWriteKeys,
};
pub use normalize::{
    GTIFAllocDefn, GTIFAngleStringToDD, GTIFAngleToDD, GTIFAttachPROJContext, GTIFDeaccessCSV,
    GTIFDecToDMS, GTIFFreeDefn, GTIFGetDatumInfo, GTIFGetDatumInfoEx, GTIFGetDefn,
    GTIFGetEllipsoidInfo, GTIFGetEllipsoidInfoEx, GTIFGetGCSInfo, GTIFGetGCSInfoEx, GTIFGetPCSInfo,
    GTIFGetPCSInfoEx, GTIFGetPMInfo, GTIFGetPMInfoEx, GTIFGetPROJContext, GTIFGetProj4Defn,
    GTIFGetProjTRFInfo, GTIFGetProjTRFInfoEx, GTIFGetUOMAngleInfo, GTIFGetUOMAngleInfoEx,
    GTIFGetUOMLengthInfo, GTIFGetUOMLengthInfoEx, GTIFMapSysToPCS, GTIFMapSysToProj,
    GTIFPCSToMapSys, GTIFPrintDefn, GTIFPrintDefnEx, GTIFProj4FromLatLong, GTIFProj4ToLatLong,
    GTIFProjToMapSys, GTIFSetFromProj4,
};
pub use simpletags::{
    GTIFSetSimpleTagsMethods, ST_Create, ST_Destroy, ST_GetKey, ST_SetKey, ST_TagType,
};
pub use variadic::{GTIFKeySet, gtCPLError};

/// Runs an FFI body inside [`std::panic::catch_unwind`], returning `default` on panic.
#[inline]
pub(crate) fn catch_ffi<R>(default: R, f: impl FnOnce() -> R) -> R {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

/// Acquires a mutex guard, recovering inner state cleanly if previously poisoned.
#[inline]
pub(crate) fn lock_unpoisoned<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(test)]
mod tests {
    use super::lock_unpoisoned;

    #[test]
    fn lock_unpoisoned_recovers_poisoned_mutex() {
        let m = std::sync::Arc::new(std::sync::Mutex::new(42_u32));
        let m2 = std::sync::Arc::clone(&m);
        let _ = std::thread::spawn(move || {
            let _g = m2.lock().expect("lock");
            panic!("intentional poison");
        })
        .join();
        assert_eq!(*lock_unpoisoned(&m), 42);
    }
}
