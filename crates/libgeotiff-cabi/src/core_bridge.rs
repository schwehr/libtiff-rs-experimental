// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Bridge isolating all workspace dependencies (`libgeotiff-core`, `proj-lite-rs`,
//! and `libtiff-core`) plus exported `XTIFF*`, `_GTIFSetDefaultTIFF`, and runtime
//! `libtiff.so` C ABI interop entrypoints.

use core::ffi::{CStr, c_char, c_int, c_void};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions as StdOpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Once, OnceLock};

pub(crate) use libgeotiff_core::dict::{
    EpsgDomain, EpsgNameResolver, GeoKeyEntry as DictGeoKeyEntry, GeoKeyValue as DictGeoKeyValue,
    GeoTiffMetadata, GeoTiffVersion, gtif_import, gtif_print_with_resolver, key_code, key_name,
    key_name_ex, tag_code, tag_name, type_code, type_name, value_code, value_name, value_name_ex,
};
pub(crate) use libgeotiff_core::normalize::{
    GtifDefn as NormGtifDefn, gtif_angle_string_to_dd, gtif_angle_string_to_dd_with_context,
    gtif_angle_to_dd, gtif_angle_to_dd_with_context, gtif_dec_to_dms, gtif_get_datum_info_ex,
    gtif_get_defn_with_context, gtif_get_ellipsoid_info_ex, gtif_get_gcs_info_ex,
    gtif_get_pcs_info_ex, gtif_get_pm_info_ex, gtif_get_proj_trf_info_ex, gtif_get_proj4_defn,
    gtif_get_uom_angle_info_ex, gtif_get_uom_length_info_ex, gtif_map_sys_to_pcs,
    gtif_map_sys_to_proj, gtif_pcs_to_map_sys, gtif_print_defn_with_context, gtif_proj_to_map_sys,
    gtif_proj4_from_latlong, gtif_proj4_to_latlong, gtif_set_from_proj4,
};
pub(crate) use libgeotiff_core::{
    ErrorCallback as KeysErrorCallback, ErrorLevel as KeysErrorLevel, GeoKeyValue, GeoTiff,
    GeoTiffError, GeoTiffHost, KeyInfo as KeysKeyInfo, TagData as KeysTagData,
    TagType as KeysTagType, image_to_pcs, pcs_to_image,
};
use libtiff_core::{
    IfdReadOptions, OpenOptions as TiffOpenLimits, Result as TiffResult, TagValue, TiffError,
    TiffFile, TiffIo, tag_ids,
};
pub(crate) use proj_lite_rs::{PjCategory, ProjContext, proj_create_from_database, proj_get_name};

use crate::abi_types::{
    GV_CURRENT_MINOR_REV, GV_CURRENT_REVISION, GV_CURRENT_VERSION, Gtiff, PinfoT, PjContext,
    TagType, TagTypeRaw, Tiff, TiffMethod,
};
use crate::catch_ffi;
use crate::ffi_externs::{
    alloc_c_raw_plus_nul, alloc_c_unaligned_bytes, c_free, cstr_to_string_lossy,
};

/// `thandle_t` (`void *`) used in `XTIFFClientOpen*`.
pub type TiffHandleT = *mut c_void;
/// `tmsize_t` (`ptrdiff_t` / `isize`).
pub type TiffMsizeT = isize;
/// `toff_t` (`uint64_t`).
pub type TiffOffT = u64;
/// `TIFFReadWriteProc` C callback type.
pub type TiffReadWriteProc =
    Option<unsafe extern "C" fn(fd: TiffHandleT, buf: *mut c_void, size: TiffMsizeT) -> TiffMsizeT>;
/// `TIFFSeekProc` C callback type.
pub type TiffSeekProc =
    Option<unsafe extern "C" fn(fd: TiffHandleT, off: TiffOffT, whence: c_int) -> TiffOffT>;
/// `TIFFCloseProc` C callback type.
pub type TiffCloseProc = Option<unsafe extern "C" fn(fd: TiffHandleT) -> c_int>;
/// `TIFFSizeProc` C callback type.
pub type TiffSizeProc = Option<unsafe extern "C" fn(fd: TiffHandleT) -> TiffOffT>;
/// `TIFFMapFileProc` C callback type.
pub type TiffMapFileProc = Option<
    unsafe extern "C" fn(fd: TiffHandleT, base: *mut *mut c_void, size: *mut TiffOffT) -> c_int,
>;
/// `TIFFUnmapFileProc` C callback type.
pub type TiffUnmapFileProc =
    Option<unsafe extern "C" fn(fd: TiffHandleT, base: *mut c_void, size: TiffOffT)>;
/// Opaque `TIFFOpenOptions *`.
pub type TiffOpenOptionsPtr = *mut c_void;

static XTIFF_C_EXTENDER_REGISTERED: Once = Once::new();
static LIVE_TIFF_HANDLES: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
static PROJ_CONTEXT_MAP: OnceLock<Mutex<HashMap<usize, Arc<Mutex<ProjContext>>>>> = OnceLock::new();
static DEFAULT_PROJ_CONTEXT: OnceLock<Arc<Mutex<ProjContext>>> = OnceLock::new();
static LIBTIFF_C_BRIDGE: OnceLock<LibTiffCBridge> = OnceLock::new();
static PREV_C_EXTENDER: Mutex<TiffExtendCallback> = Mutex::new(None);

#[repr(C)]
#[allow(clippy::struct_field_names)]
struct CTiffFieldInfo {
    field_tag: u32,
    field_readcount: i16,
    field_writecount: i16,
    field_type: u32,
    field_bit: u16,
    field_oktochange: u8,
    field_passcount: u8,
    field_name: *const c_char,
}

struct SyncXtiffFields([CTiffFieldInfo; 7]);

// SAFETY: Every `field_name` points to a `'static` NUL-terminated string literal.
unsafe impl Sync for SyncXtiffFields {}

static XTIFF_C_FIELDS: SyncXtiffFields = SyncXtiffFields([
    CTiffFieldInfo {
        field_tag: tag_ids::GEOPIXELSCALE,
        field_readcount: -1,
        field_writecount: -1,
        field_type: 12,
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 1,
        field_name: c"GeoPixelScale".as_ptr(),
    },
    CTiffFieldInfo {
        field_tag: 33920,
        field_readcount: -1,
        field_writecount: -1,
        field_type: 12,
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 1,
        field_name: c"Intergraph TransformationMatrix".as_ptr(),
    },
    CTiffFieldInfo {
        field_tag: tag_ids::GEOTIEPOINTS,
        field_readcount: -1,
        field_writecount: -1,
        field_type: 12,
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 1,
        field_name: c"GeoTiePoints".as_ptr(),
    },
    CTiffFieldInfo {
        field_tag: tag_ids::GEOTRANSFORMATIONMATRIX,
        field_readcount: -1,
        field_writecount: -1,
        field_type: 12,
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 1,
        field_name: c"GeoTransformationMatrix".as_ptr(),
    },
    CTiffFieldInfo {
        field_tag: tag_ids::GEOKEYDIRECTORY,
        field_readcount: -1,
        field_writecount: -1,
        field_type: 3,
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 1,
        field_name: c"GeoKeyDirectory".as_ptr(),
    },
    CTiffFieldInfo {
        field_tag: tag_ids::GEODOUBLEPARAMS,
        field_readcount: -1,
        field_writecount: -1,
        field_type: 12,
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 1,
        field_name: c"GeoDoubleParams".as_ptr(),
    },
    CTiffFieldInfo {
        field_tag: tag_ids::GEOASCIIPARAMS,
        field_readcount: -1,
        field_writecount: -1,
        field_type: 2,
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 0,
        field_name: c"GeoASCIIParams".as_ptr(),
    },
]);

type TiffExtendCallback = Option<unsafe extern "C" fn(*mut Tiff)>;
type TiffOpenExtFn =
    unsafe extern "C" fn(*const c_char, *const c_char, TiffOpenOptionsPtr) -> *mut Tiff;
type TiffFdOpenExtFn =
    unsafe extern "C" fn(c_int, *const c_char, *const c_char, TiffOpenOptionsPtr) -> *mut Tiff;
type TiffClientOpenExtFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    TiffHandleT,
    TiffReadWriteProc,
    TiffReadWriteProc,
    TiffSeekProc,
    TiffCloseProc,
    TiffSizeProc,
    TiffMapFileProc,
    TiffUnmapFileProc,
    TiffOpenOptionsPtr,
) -> *mut Tiff;
type TiffCloseFn = unsafe extern "C" fn(*mut Tiff);
type TiffGetFieldFn = unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int;
type TiffSetFieldFn = unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int;
type TiffUnsetFieldFn = unsafe extern "C" fn(*mut Tiff, u32) -> c_int;
type TiffSetTagExtenderFn = unsafe extern "C" fn(TiffExtendCallback) -> TiffExtendCallback;
type TiffMergeFieldInfoFn = unsafe extern "C" fn(*mut Tiff, *const CTiffFieldInfo, u32) -> c_int;

#[derive(Clone, Copy)]
struct LibTiffCBridge {
    tiff_open_ext: TiffOpenExtFn,
    tiff_fd_open_ext: TiffFdOpenExtFn,
    tiff_client_open_ext: TiffClientOpenExtFn,
    tiff_close: TiffCloseFn,
    tiff_get_field: TiffGetFieldFn,
    tiff_set_field: TiffSetFieldFn,
    tiff_unset_field: TiffUnsetFieldFn,
    set_tag_extender: TiffSetTagExtenderFn,
    merge_field_info: TiffMergeFieldInfoFn,
}

const BRIDGE_SYMBOLS: [&CStr; 9] = [
    c"TIFFOpenExt",
    c"TIFFFdOpenExt",
    c"TIFFClientOpenExt",
    c"TIFFClose",
    c"TIFFGetField",
    c"TIFFSetField",
    c"TIFFUnsetField",
    c"TIFFSetTagExtender",
    c"TIFFMergeFieldInfo",
];

// SAFETY: Caller guarantees all non-null slots point to C ABI functions matching `<tiffio.h>`.
unsafe fn bridge_from_ptrs(ptrs: [*mut c_void; 9]) -> Option<LibTiffCBridge> {
    if ptrs.iter().any(|p| p.is_null()) {
        return None;
    }
    // SAFETY: Every pointer slot was verified non-null above and matches the field signature.
    Some(unsafe {
        LibTiffCBridge {
            tiff_open_ext: core::mem::transmute_copy(&ptrs[0]),
            tiff_fd_open_ext: core::mem::transmute_copy(&ptrs[1]),
            tiff_client_open_ext: core::mem::transmute_copy(&ptrs[2]),
            tiff_close: core::mem::transmute_copy(&ptrs[3]),
            tiff_get_field: core::mem::transmute_copy(&ptrs[4]),
            tiff_set_field: core::mem::transmute_copy(&ptrs[5]),
            tiff_unset_field: core::mem::transmute_copy(&ptrs[6]),
            set_tag_extender: core::mem::transmute_copy(&ptrs[7]),
            merge_field_info: core::mem::transmute_copy(&ptrs[8]),
        }
    })
}

#[cfg(all(unix, not(target_vendor = "apple"), target_arch = "x86_64"))]
// SAFETY: Declares `.weak` ELF references for the 9 optional `libtiff` bridge symbols and reads
// their GOT slots into `out` (`*mut [*mut c_void; 9]` in `rdi`) without requiring `-rdynamic`.
core::arch::global_asm!(
    ".weak TIFFOpenExt, TIFFFdOpenExt, TIFFClientOpenExt, TIFFClose",
    ".weak TIFFGetField, TIFFSetField, TIFFUnsetField, TIFFSetTagExtender, TIFFMergeFieldInfo",
    ".section .text.__geotiff_weak_bridge,\"ax\",@progbits",
    ".globl __geotiff_lookup_weak_bridge",
    ".hidden __geotiff_lookup_weak_bridge",
    ".type __geotiff_lookup_weak_bridge, @function",
    "__geotiff_lookup_weak_bridge:",
    "mov rax, qword ptr [rip + TIFFOpenExt@GOTPCREL]",
    "mov [rdi + 0], rax",
    "mov rax, qword ptr [rip + TIFFFdOpenExt@GOTPCREL]",
    "mov [rdi + 8], rax",
    "mov rax, qword ptr [rip + TIFFClientOpenExt@GOTPCREL]",
    "mov [rdi + 16], rax",
    "mov rax, qword ptr [rip + TIFFClose@GOTPCREL]",
    "mov [rdi + 24], rax",
    "mov rax, qword ptr [rip + TIFFGetField@GOTPCREL]",
    "mov [rdi + 32], rax",
    "mov rax, qword ptr [rip + TIFFSetField@GOTPCREL]",
    "mov [rdi + 40], rax",
    "mov rax, qword ptr [rip + TIFFUnsetField@GOTPCREL]",
    "mov [rdi + 48], rax",
    "mov rax, qword ptr [rip + TIFFSetTagExtender@GOTPCREL]",
    "mov [rdi + 56], rax",
    "mov rax, qword ptr [rip + TIFFMergeFieldInfo@GOTPCREL]",
    "mov [rdi + 64], rax",
    "ret",
    ".size __geotiff_lookup_weak_bridge, . - __geotiff_lookup_weak_bridge",
    ".previous",
);

#[cfg(all(unix, not(target_vendor = "apple"), target_arch = "aarch64"))]
// SAFETY: Declares `.weak` ELF references for the 9 optional `libtiff` bridge symbols and reads
// their GOT slots into `out` (`*mut [*mut c_void; 9]` in `x0`) without requiring `-rdynamic`.
core::arch::global_asm!(
    ".weak TIFFOpenExt, TIFFFdOpenExt, TIFFClientOpenExt, TIFFClose",
    ".weak TIFFGetField, TIFFSetField, TIFFUnsetField, TIFFSetTagExtender, TIFFMergeFieldInfo",
    ".section .text.__geotiff_weak_bridge,\"ax\",%progbits",
    ".globl __geotiff_lookup_weak_bridge",
    ".hidden __geotiff_lookup_weak_bridge",
    ".type __geotiff_lookup_weak_bridge, %function",
    "__geotiff_lookup_weak_bridge:",
    "adrp x9, :got:TIFFOpenExt",
    "ldr x9, [x9, :got_lo12:TIFFOpenExt]",
    "str x9, [x0, #0]",
    "adrp x9, :got:TIFFFdOpenExt",
    "ldr x9, [x9, :got_lo12:TIFFFdOpenExt]",
    "str x9, [x0, #8]",
    "adrp x9, :got:TIFFClientOpenExt",
    "ldr x9, [x9, :got_lo12:TIFFClientOpenExt]",
    "str x9, [x0, #16]",
    "adrp x9, :got:TIFFClose",
    "ldr x9, [x9, :got_lo12:TIFFClose]",
    "str x9, [x0, #24]",
    "adrp x9, :got:TIFFGetField",
    "ldr x9, [x9, :got_lo12:TIFFGetField]",
    "str x9, [x0, #32]",
    "adrp x9, :got:TIFFSetField",
    "ldr x9, [x9, :got_lo12:TIFFSetField]",
    "str x9, [x0, #40]",
    "adrp x9, :got:TIFFUnsetField",
    "ldr x9, [x9, :got_lo12:TIFFUnsetField]",
    "str x9, [x0, #48]",
    "adrp x9, :got:TIFFSetTagExtender",
    "ldr x9, [x9, :got_lo12:TIFFSetTagExtender]",
    "str x9, [x0, #56]",
    "adrp x9, :got:TIFFMergeFieldInfo",
    "ldr x9, [x9, :got_lo12:TIFFMergeFieldInfo]",
    "str x9, [x0, #64]",
    "ret",
    ".size __geotiff_lookup_weak_bridge, . - __geotiff_lookup_weak_bridge",
    ".previous",
);

#[cfg(unix)]
// SAFETY: Standard POSIX `libdl` symbol and already-loaded handle resolution APIs.
unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "freebsd"
    ))]
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "freebsd"
    ))]
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(unix)]
unsafe fn resolve_bridge_from_dlsym_handle(handle: *mut c_void) -> Option<LibTiffCBridge> {
    let mut ptrs = [core::ptr::null_mut(); 9];
    for (dst, sym) in ptrs.iter_mut().zip(BRIDGE_SYMBOLS) {
        // SAFETY: `handle` is `RTLD_DEFAULT` or a live `dlopen` handle; `sym` is NUL-terminated.
        *dst = unsafe { dlsym(handle, sym.as_ptr()) };
    }
    // SAFETY: Any non-null symbol addresses returned by `dlsym` match `<tiffio.h>` functions.
    unsafe { bridge_from_ptrs(ptrs) }
}

#[cfg(unix)]
fn resolve_weak_got_bridge() -> Option<LibTiffCBridge> {
    #[cfg(all(
        not(target_vendor = "apple"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        // SAFETY: `__geotiff_lookup_weak_bridge` populates 9 GOT slots from `.weak` ELF symbols.
        unsafe extern "C" {
            fn __geotiff_lookup_weak_bridge(out: *mut [*mut c_void; 9]);
        }
        let mut ptrs = [core::ptr::null_mut(); 9];
        // SAFETY: `ptrs` holds 9 writable `*mut c_void` entries; resolves `.weak` symbols without `-rdynamic`.
        unsafe {
            __geotiff_lookup_weak_bridge(&raw mut ptrs);
            bridge_from_ptrs(ptrs)
        }
    }
    #[cfg(not(all(
        not(target_vendor = "apple"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        None
    }
}

#[cfg(unix)]
fn resolve_c_bridge() -> Option<LibTiffCBridge> {
    #[cfg(target_vendor = "apple")]
    const RTLD_DEFAULT_PTR: *mut c_void = (-2_isize) as *mut c_void;
    #[cfg(not(target_vendor = "apple"))]
    const RTLD_DEFAULT_PTR: *mut c_void = core::ptr::null_mut();

    if let Some(bridge) = resolve_weak_got_bridge() {
        return Some(bridge);
    }

    // SAFETY: Queries process global dynamic scope (`RTLD_DEFAULT`).
    if let Some(bridge) = unsafe { resolve_bridge_from_dlsym_handle(RTLD_DEFAULT_PTR) } {
        return Some(bridge);
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "freebsd"
    ))]
    {
        #[cfg(target_vendor = "apple")]
        const RTLD_LAZY_NOLOAD: c_int = 0x1 | 0x10;
        #[cfg(target_os = "freebsd")]
        const RTLD_LAZY_NOLOAD: c_int = 0x1 | 0x2000;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const RTLD_LAZY_NOLOAD: c_int = 0x1 | 0x4;

        #[cfg(target_vendor = "apple")]
        const SONAMES: [&CStr; 3] = [
            c"libtiff.6.dylib",
            c"libtiff.dylib",
            c"@rpath/libtiff.6.dylib",
        ];
        #[cfg(not(target_vendor = "apple"))]
        const SONAMES: [&CStr; 2] = [c"libtiff.so.6", c"libtiff.so"];

        for soname in SONAMES {
            // SAFETY: `RTLD_NOLOAD` probes already-loaded `libtiff` DSOs (e.g. opened with `RTLD_LOCAL`).
            let h = unsafe { dlopen(soname.as_ptr(), RTLD_LAZY_NOLOAD) };
            if !h.is_null() {
                // SAFETY: `h` is a live `dlopen` handle for `libtiff`.
                if let Some(bridge) = unsafe { resolve_bridge_from_dlsym_handle(h) } {
                    return Some(bridge);
                }
                // SAFETY: Missing symbols in handle `h`; drop probe reference.
                unsafe {
                    let _ = dlclose(h);
                }
            }
        }
    }

    None
}

#[cfg(all(windows, target_env = "msvc", target_arch = "x86_64"))]
// SAFETY: Defines a read-only sentinel and `.drectve` `/ALTERNATENAME` fallbacks for the 9
// optional `libtiff` bridge symbols on x86_64 MSVC; `__geotiff_lookup_win_bridge` writes the 9
// resolved addresses into `out` (`rcx`) and returns the sentinel address (`rax`) for null check.
core::arch::global_asm!(
    ".pushsection .rdata,\"dr\"",
    ".p2align 3",
    ".globl __libgeotiff_bridge_weak_sentinel",
    "__libgeotiff_bridge_weak_sentinel:",
    ".quad 0x475449465f574b30",
    ".popsection",
    ".pushsection .drectve,\"yn\"",
    ".ascii \" /ALTERNATENAME:TIFFOpenExt=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFFdOpenExt=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFClientOpenExt=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFClose=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFGetField=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFSetField=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFUnsetField=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFSetTagExtender=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFMergeFieldInfo=__libgeotiff_bridge_weak_sentinel\"",
    ".popsection",
    ".pushsection .text,\"ax\"",
    ".globl __geotiff_lookup_win_bridge",
    "__geotiff_lookup_win_bridge:",
    "lea rax, [rip + TIFFOpenExt]",
    "mov [rcx + 0], rax",
    "lea rax, [rip + TIFFFdOpenExt]",
    "mov [rcx + 8], rax",
    "lea rax, [rip + TIFFClientOpenExt]",
    "mov [rcx + 16], rax",
    "lea rax, [rip + TIFFClose]",
    "mov [rcx + 24], rax",
    "lea rax, [rip + TIFFGetField]",
    "mov [rcx + 32], rax",
    "lea rax, [rip + TIFFSetField]",
    "mov [rcx + 40], rax",
    "lea rax, [rip + TIFFUnsetField]",
    "mov [rcx + 48], rax",
    "lea rax, [rip + TIFFSetTagExtender]",
    "mov [rcx + 56], rax",
    "lea rax, [rip + TIFFMergeFieldInfo]",
    "mov [rcx + 64], rax",
    "lea rax, [rip + __libgeotiff_bridge_weak_sentinel]",
    "ret",
    ".popsection",
);

#[cfg(all(windows, target_env = "msvc", target_arch = "aarch64"))]
// SAFETY: Defines a read-only sentinel and `.drectve` `/ALTERNATENAME` fallbacks for the 9
// optional `libtiff` bridge symbols on ARM64 MSVC; `__geotiff_lookup_win_bridge` writes the 9
// resolved addresses into `out` (`x0`) and returns the sentinel address (`x0`) for null check.
core::arch::global_asm!(
    ".pushsection .rdata,\"dr\"",
    ".p2align 3",
    ".globl __libgeotiff_bridge_weak_sentinel",
    "__libgeotiff_bridge_weak_sentinel:",
    ".quad 0x475449465f574b30",
    ".popsection",
    ".pushsection .drectve,\"yn\"",
    ".ascii \" /ALTERNATENAME:TIFFOpenExt=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFFdOpenExt=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFClientOpenExt=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFClose=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFGetField=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFSetField=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFUnsetField=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFSetTagExtender=__libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:TIFFMergeFieldInfo=__libgeotiff_bridge_weak_sentinel\"",
    ".popsection",
    ".pushsection .text,\"ax\"",
    ".globl __geotiff_lookup_win_bridge",
    "__geotiff_lookup_win_bridge:",
    "adrp x9, TIFFOpenExt",
    "add x9, x9, :lo12:TIFFOpenExt",
    "str x9, [x0, #0]",
    "adrp x9, TIFFFdOpenExt",
    "add x9, x9, :lo12:TIFFFdOpenExt",
    "str x9, [x0, #8]",
    "adrp x9, TIFFClientOpenExt",
    "add x9, x9, :lo12:TIFFClientOpenExt",
    "str x9, [x0, #16]",
    "adrp x9, TIFFClose",
    "add x9, x9, :lo12:TIFFClose",
    "str x9, [x0, #24]",
    "adrp x9, TIFFGetField",
    "add x9, x9, :lo12:TIFFGetField",
    "str x9, [x0, #32]",
    "adrp x9, TIFFSetField",
    "add x9, x9, :lo12:TIFFSetField",
    "str x9, [x0, #40]",
    "adrp x9, TIFFUnsetField",
    "add x9, x9, :lo12:TIFFUnsetField",
    "str x9, [x0, #48]",
    "adrp x9, TIFFSetTagExtender",
    "add x9, x9, :lo12:TIFFSetTagExtender",
    "str x9, [x0, #56]",
    "adrp x9, TIFFMergeFieldInfo",
    "add x9, x9, :lo12:TIFFMergeFieldInfo",
    "str x9, [x0, #64]",
    "adrp x0, __libgeotiff_bridge_weak_sentinel",
    "add x0, x0, :lo12:__libgeotiff_bridge_weak_sentinel",
    "ret",
    ".popsection",
);

#[cfg(all(windows, target_env = "msvc", target_arch = "x86"))]
// SAFETY: Defines a read-only sentinel and `.drectve` `/ALTERNATENAME` fallbacks for the 9
// optional cdecl `libtiff` bridge symbols on x86 MSVC; `___geotiff_lookup_win_bridge` writes
// the 9 resolved 32-bit addresses into `out` and returns the sentinel address (`eax`).
core::arch::global_asm!(
    ".pushsection .rdata,\"dr\"",
    ".p2align 3",
    ".globl ___libgeotiff_bridge_weak_sentinel",
    "___libgeotiff_bridge_weak_sentinel:",
    ".quad 0x475449465f574b30",
    ".popsection",
    ".pushsection .drectve,\"yn\"",
    ".ascii \" /ALTERNATENAME:_TIFFOpenExt=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFFdOpenExt=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFClientOpenExt=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFClose=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFGetField=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFSetField=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFUnsetField=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFSetTagExtender=___libgeotiff_bridge_weak_sentinel\"",
    ".ascii \" /ALTERNATENAME:_TIFFMergeFieldInfo=___libgeotiff_bridge_weak_sentinel\"",
    ".popsection",
    ".pushsection .text,\"ax\"",
    ".globl ___geotiff_lookup_win_bridge",
    "___geotiff_lookup_win_bridge:",
    "mov eax, [esp + 4]",
    "mov dword ptr [eax + 0], offset _TIFFOpenExt",
    "mov dword ptr [eax + 4], offset _TIFFFdOpenExt",
    "mov dword ptr [eax + 8], offset _TIFFClientOpenExt",
    "mov dword ptr [eax + 12], offset _TIFFClose",
    "mov dword ptr [eax + 16], offset _TIFFGetField",
    "mov dword ptr [eax + 20], offset _TIFFSetField",
    "mov dword ptr [eax + 24], offset _TIFFUnsetField",
    "mov dword ptr [eax + 28], offset _TIFFSetTagExtender",
    "mov dword ptr [eax + 32], offset _TIFFMergeFieldInfo",
    "mov eax, offset ___libgeotiff_bridge_weak_sentinel",
    "ret",
    ".popsection",
);

#[cfg(all(windows, target_env = "gnu", target_arch = "x86_64"))]
// SAFETY: Declares a single private COFF `.weak` reference to `__libtiff_rs_cabi_bridge_v1`
// on x86_64 MinGW without touching any public `TIFF*` symbol in `libgeotiff.a`'s archive map;
// `__geotiff_lookup_win_bridge` copies the 9 anchor pointers into `out` (`rcx`) or zeroes them.
core::arch::global_asm!(
    ".weak __libtiff_rs_cabi_bridge_v1",
    ".pushsection .rdata,\"dr\"",
    ".p2align 3",
    ".L__geotiff_win_bridge_anchor:",
    ".quad __libtiff_rs_cabi_bridge_v1",
    ".popsection",
    ".pushsection .text,\"ax\"",
    ".globl __geotiff_lookup_win_bridge",
    "__geotiff_lookup_win_bridge:",
    "mov rdx, qword ptr [rip + .L__geotiff_win_bridge_anchor]",
    "test rdx, rdx",
    "jz 1f",
    "mov rax, [rdx + 0]",
    "mov [rcx + 0], rax",
    "mov rax, [rdx + 8]",
    "mov [rcx + 8], rax",
    "mov rax, [rdx + 16]",
    "mov [rcx + 16], rax",
    "mov rax, [rdx + 24]",
    "mov [rcx + 24], rax",
    "mov rax, [rdx + 32]",
    "mov [rcx + 32], rax",
    "mov rax, [rdx + 40]",
    "mov [rcx + 40], rax",
    "mov rax, [rdx + 48]",
    "mov [rcx + 48], rax",
    "mov rax, [rdx + 56]",
    "mov [rcx + 56], rax",
    "mov rax, [rdx + 64]",
    "mov [rcx + 64], rax",
    "xor eax, eax",
    "ret",
    "1:",
    "xor eax, eax",
    "mov [rcx + 0], rax",
    "mov [rcx + 8], rax",
    "mov [rcx + 16], rax",
    "mov [rcx + 24], rax",
    "mov [rcx + 32], rax",
    "mov [rcx + 40], rax",
    "mov [rcx + 48], rax",
    "mov [rcx + 56], rax",
    "mov [rcx + 64], rax",
    "ret",
    ".popsection",
);

#[cfg(all(windows, target_env = "gnu", target_arch = "aarch64"))]
// SAFETY: Declares a single private COFF `.weak` reference to `__libtiff_rs_cabi_bridge_v1`
// on ARM64 MinGW without touching any public `TIFF*` symbol in `libgeotiff.a`'s archive map;
// `__geotiff_lookup_win_bridge` copies the 9 anchor pointers into `out` (`x0`) or zeroes them.
core::arch::global_asm!(
    ".weak __libtiff_rs_cabi_bridge_v1",
    ".pushsection .rdata,\"dr\"",
    ".p2align 3",
    ".L__geotiff_win_bridge_anchor:",
    ".quad __libtiff_rs_cabi_bridge_v1",
    ".popsection",
    ".pushsection .text,\"ax\"",
    ".globl __geotiff_lookup_win_bridge",
    "__geotiff_lookup_win_bridge:",
    "adrp x9, .L__geotiff_win_bridge_anchor",
    "add x9, x9, :lo12:.L__geotiff_win_bridge_anchor",
    "ldr x9, [x9]",
    "cbz x9, 1f",
    "ldr x10, [x9, #0]",
    "str x10, [x0, #0]",
    "ldr x10, [x9, #8]",
    "str x10, [x0, #8]",
    "ldr x10, [x9, #16]",
    "str x10, [x0, #16]",
    "ldr x10, [x9, #24]",
    "str x10, [x0, #24]",
    "ldr x10, [x9, #32]",
    "str x10, [x0, #32]",
    "ldr x10, [x9, #40]",
    "str x10, [x0, #40]",
    "ldr x10, [x9, #48]",
    "str x10, [x0, #48]",
    "ldr x10, [x9, #56]",
    "str x10, [x0, #56]",
    "ldr x10, [x9, #64]",
    "str x10, [x0, #64]",
    "mov x0, xzr",
    "ret",
    "1:",
    "str xzr, [x0, #0]",
    "str xzr, [x0, #8]",
    "str xzr, [x0, #16]",
    "str xzr, [x0, #24]",
    "str xzr, [x0, #32]",
    "str xzr, [x0, #40]",
    "str xzr, [x0, #48]",
    "str xzr, [x0, #56]",
    "str xzr, [x0, #64]",
    "mov x0, xzr",
    "ret",
    ".popsection",
);

#[cfg(all(windows, target_env = "gnu", target_arch = "x86"))]
// SAFETY: Declares a single private COFF `.weak` reference to `___libtiff_rs_cabi_bridge_v1`
// on x86 MinGW without touching any public `TIFF*` symbol in `libgeotiff.a`'s archive map;
// `___geotiff_lookup_win_bridge` copies the 9 32-bit anchor pointers into `out` or zeroes them.
core::arch::global_asm!(
    ".weak ___libtiff_rs_cabi_bridge_v1",
    ".pushsection .rdata,\"dr\"",
    ".p2align 2",
    ".L__geotiff_win_bridge_anchor:",
    ".long ___libtiff_rs_cabi_bridge_v1",
    ".popsection",
    ".pushsection .text,\"ax\"",
    ".globl ___geotiff_lookup_win_bridge",
    "___geotiff_lookup_win_bridge:",
    "mov eax, [esp + 4]",
    "mov edx, dword ptr [.L__geotiff_win_bridge_anchor]",
    "test edx, edx",
    "jz 1f",
    "mov ecx, [edx + 0]",
    "mov [eax + 0], ecx",
    "mov ecx, [edx + 4]",
    "mov [eax + 4], ecx",
    "mov ecx, [edx + 8]",
    "mov [eax + 8], ecx",
    "mov ecx, [edx + 12]",
    "mov [eax + 12], ecx",
    "mov ecx, [edx + 16]",
    "mov [eax + 16], ecx",
    "mov ecx, [edx + 20]",
    "mov [eax + 20], ecx",
    "mov ecx, [edx + 24]",
    "mov [eax + 24], ecx",
    "mov ecx, [edx + 28]",
    "mov [eax + 28], ecx",
    "mov ecx, [edx + 32]",
    "mov [eax + 32], ecx",
    "xor eax, eax",
    "ret",
    "1:",
    "xor ecx, ecx",
    "mov [eax + 0], ecx",
    "mov [eax + 4], ecx",
    "mov [eax + 8], ecx",
    "mov [eax + 12], ecx",
    "mov [eax + 16], ecx",
    "mov [eax + 20], ecx",
    "mov [eax + 24], ecx",
    "mov [eax + 28], ecx",
    "mov [eax + 32], ecx",
    "xor eax, eax",
    "ret",
    ".popsection",
);

#[cfg(windows)]
fn resolve_static_c_bridge() -> Option<LibTiffCBridge> {
    #[cfg(all(
        any(target_env = "msvc", target_env = "gnu"),
        any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")
    ))]
    {
        // SAFETY: `__geotiff_lookup_win_bridge` fills 9 slots from COFF weak/`.drectve` aliases
        // and returns the sentinel pointer used for unresolved symbols.
        unsafe extern "C" {
            fn __geotiff_lookup_win_bridge(out: *mut [*mut c_void; 9]) -> *mut c_void;
        }
        let mut ptrs = [core::ptr::null_mut(); 9];
        // SAFETY: `ptrs` holds 9 writable `*mut c_void` entries.
        let sentinel = unsafe { __geotiff_lookup_win_bridge(&raw mut ptrs) };
        for slot in &mut ptrs {
            if *slot == sentinel {
                *slot = core::ptr::null_mut();
            }
        }
        // SAFETY: Non-null, non-sentinel entries resolve to statically linked `<tiffio.h>` functions.
        unsafe { bridge_from_ptrs(ptrs) }
    }
    #[cfg(not(all(
        any(target_env = "msvc", target_env = "gnu"),
        any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")
    )))]
    {
        None
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
// SAFETY: Standard Win32 `kernel32` module and export lookup functions.
unsafe extern "system" {
    fn GetModuleHandleA(lp_module_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

#[cfg(windows)]
fn resolve_c_bridge() -> Option<LibTiffCBridge> {
    if let Some(bridge) = resolve_static_c_bridge() {
        return Some(bridge);
    }
    const MODULES: [Option<&CStr>; 5] = [
        None,
        Some(c"tiff.dll"),
        Some(c"libtiff.dll"),
        Some(c"libtiff-6.dll"),
        Some(c"libtiff_cabi.dll"),
    ];
    for name in MODULES {
        let mod_ptr = name.map_or(core::ptr::null(), CStr::as_ptr);
        // SAFETY: `mod_ptr` is NULL (process image) or a `'static` NUL-terminated DLL name.
        let h = unsafe { GetModuleHandleA(mod_ptr) };
        if h.is_null() {
            continue;
        }
        let mut ptrs = [core::ptr::null_mut(); 9];
        for (dst, sym) in ptrs.iter_mut().zip(BRIDGE_SYMBOLS) {
            // SAFETY: `h` is a loaded module handle and `sym` is NUL-terminated.
            *dst = unsafe { GetProcAddress(h, sym.as_ptr()) };
        }
        // SAFETY: Non-null addresses returned by `GetProcAddress` match `<tiffio.h>` signatures.
        if let Some(bridge) = unsafe { bridge_from_ptrs(ptrs) } {
            return Some(bridge);
        }
    }
    None
}

#[cfg(not(any(unix, windows)))]
fn resolve_c_bridge() -> Option<LibTiffCBridge> {
    None
}

fn libtiff_c_bridge() -> Option<LibTiffCBridge> {
    if let Some(&bridge) = LIBTIFF_C_BRIDGE.get() {
        return Some(bridge);
    }
    let bridge = resolve_c_bridge()?;
    let _ = LIBTIFF_C_BRIDGE.set(bridge);
    Some(bridge)
}

unsafe extern "C" fn xtiff_merge_fields_extender(tif: *mut Tiff) {
    catch_ffi((), || {
        if let Some(bridge) = libtiff_c_bridge()
            && !tif.is_null()
        {
            // SAFETY: `tif` is a valid `TIFF *` from `TIFFSetTagExtender`; `XTIFF_C_FIELDS` is static.
            let _ = unsafe {
                (bridge.merge_field_info)(
                    tif,
                    XTIFF_C_FIELDS.0.as_ptr(),
                    u32::try_from(XTIFF_C_FIELDS.0.len()).unwrap_or(0),
                )
            };
        }
        let prev = *crate::lock_unpoisoned(&PREV_C_EXTENDER);
        if let Some(prev_fn) = prev {
            // SAFETY: Chaining to previously registered `TIFFExtendProc` via `"C-unwind"`.
            let prev_unwind = unsafe {
                core::mem::transmute::<
                    unsafe extern "C" fn(*mut Tiff),
                    unsafe extern "C-unwind" fn(*mut Tiff),
                >(prev_fn)
            };
            // SAFETY: `prev_fn` was registered via `TIFFSetTagExtender` and `tif` is valid for this callback.
            unsafe { prev_unwind(tif) };
        }
    });
}

/// Ensures `GeoTIFF` XTIFF tags are merged onto an external `libtiff` handle (`GTIFNew*`).
pub(crate) fn ensure_external_tiff_fields(tif: *mut Tiff) {
    if tif.is_null() || is_live_xtiff_handle(tif) {
        return;
    }
    if let Some(bridge) = libtiff_c_bridge() {
        XTIFFInitialize();
        // SAFETY: `tif` is a non-null `libtiff` handle; `XTIFF_C_FIELDS` is static.
        let _ = unsafe {
            (bridge.merge_field_info)(
                tif,
                XTIFF_C_FIELDS.0.as_ptr(),
                u32::try_from(XTIFF_C_FIELDS.0.len()).unwrap_or(0),
            )
        };
    }
}

fn live_tiff_handles() -> &'static Mutex<HashSet<usize>> {
    LIVE_TIFF_HANDLES.get_or_init(|| Mutex::new(HashSet::new()))
}

fn proj_context_map() -> &'static Mutex<HashMap<usize, Arc<Mutex<ProjContext>>>> {
    PROJ_CONTEXT_MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn proj_context_from_dir(dir: &str) -> Option<ProjContext> {
    let mut db_path = PathBuf::from(dir);
    db_path.push("proj.db");
    if db_path.is_file() {
        ProjContext::from_db_path(&db_path).ok()
    } else {
        None
    }
}

fn create_default_proj_context() -> ProjContext {
    if let Ok(dir) = std::env::var("PROJ_DATA").or_else(|_| std::env::var("PROJ_LIB"))
        && let Some(ctx) = proj_context_from_dir(&dir)
    {
        return ctx;
    }
    ProjContext::new()
}

/// Returns the shared process-default [`ProjContext`].
pub(crate) fn default_proj_context() -> &'static Arc<Mutex<ProjContext>> {
    DEFAULT_PROJ_CONTEXT.get_or_init(|| Arc::new(Mutex::new(create_default_proj_context())))
}

/// Allocates and registers a new owned [`ProjContext`], returning its raw C `PJ_CONTEXT *`.
pub(crate) fn alloc_registered_proj_context() -> *mut PjContext {
    let ptr = Box::into_raw(Box::new(create_default_proj_context())).cast::<PjContext>();
    let arc = Arc::new(Mutex::new(create_default_proj_context()));
    crate::lock_unpoisoned(proj_context_map()).insert(ptr as usize, arc);
    ptr
}

/// Runs `f` with a borrowed `&ProjContext` for `ptr` (or the default context when null/foreign).
pub(crate) fn with_proj_context<R>(ptr: *mut c_void, f: impl FnOnce(&ProjContext) -> R) -> R {
    let arc = resolve_proj_context(ptr);
    let guard = crate::lock_unpoisoned(&arc);
    f(&guard)
}

/// Resolves a raw C `PJ_CONTEXT *` (or falls back to the default [`ProjContext`] when null/foreign).
pub(crate) fn resolve_proj_context(ptr: *mut c_void) -> Arc<Mutex<ProjContext>> {
    if !ptr.is_null() {
        let map = crate::lock_unpoisoned(proj_context_map());
        if let Some(found) = map.get(&(ptr as usize)) {
            return Arc::clone(found);
        }
    }
    Arc::clone(default_proj_context())
}

/// Releases an owned [`ProjContext`] created by [`alloc_registered_proj_context`], if registered.
pub(crate) fn release_owned_proj_context(ptr: *mut PjContext) {
    if ptr.is_null() {
        return;
    }
    let removed = crate::lock_unpoisoned(proj_context_map())
        .remove(&(ptr as usize))
        .is_some();
    if removed {
        // SAFETY: `ptr` was allocated via `Box::into_raw` inside `alloc_registered_proj_context`.
        drop(unsafe { Box::from_raw(ptr.cast::<ProjContext>()) });
    }
}

/// `geotiff-dict` EPSG name resolver backed by `proj-lite-rs`.
pub(crate) struct ProjEpsgResolver<'a>(pub(crate) &'a ProjContext);

impl EpsgNameResolver for ProjEpsgResolver<'_> {
    fn resolve_epsg_name(&self, domain: EpsgDomain, code: i32) -> Option<String> {
        let code_u16 = u16::try_from(code).ok()?;
        match domain {
            EpsgDomain::Crs => gtif_get_pcs_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.pcs_name)
                .or_else(|| {
                    gtif_get_gcs_info_ex(self.0, code_u16)
                        .ok()
                        .map(|i| i.gcs_name)
                })
                .or_else(|| {
                    proj_create_from_database(
                        self.0,
                        "EPSG",
                        &code_u16.to_string(),
                        PjCategory::Crs,
                        false,
                    )
                    .ok()
                    .and_then(|o| proj_get_name(&o).map(str::to_owned))
                }),
            EpsgDomain::Datum => gtif_get_datum_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.datum_name)
                .or_else(|| {
                    proj_create_from_database(
                        self.0,
                        "EPSG",
                        &code_u16.to_string(),
                        PjCategory::VerticalReferenceFrame,
                        false,
                    )
                    .ok()
                    .and_then(|o| proj_get_name(&o).map(str::to_owned))
                }),
            EpsgDomain::PrimeMeridian => gtif_get_pm_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.pm_name),
            EpsgDomain::Ellipsoid => gtif_get_ellipsoid_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.ellipsoid_name),
            EpsgDomain::UnitOfMeasure => gtif_get_uom_length_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.uom_name)
                .or_else(|| {
                    gtif_get_uom_angle_info_ex(self.0, code_u16)
                        .ok()
                        .map(|i| i.uom_name)
                }),
            EpsgDomain::CoordinateOperation => gtif_get_proj_trf_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.proj_name),
        }
    }
}

/// Converts a raw [`KeysTagType`] into C `abi_types::TagType`.
pub(crate) const fn keys_tag_type_to_abi(tt: KeysTagType) -> TagType {
    match TagType::from_raw((tt as u16) as core::ffi::c_uint) {
        Ok(val) => val,
        Err(_) => TagType::Unknown,
    }
}

/// Maps a `GeoTIFF` TIFF tag ID to its canonical `TagType`.
#[must_use]
pub(crate) const fn default_geotiff_tag_type(tag: u16) -> KeysTagType {
    match tag as u32 {
        tag_ids::GEOKEYDIRECTORY => KeysTagType::Short,
        tag_ids::GEODOUBLEPARAMS
        | tag_ids::GEOPIXELSCALE
        | tag_ids::GEOTIEPOINTS
        | tag_ids::GEOTRANSFORMATIONMATRIX
        | 33920 => KeysTagType::Double,
        tag_ids::GEOASCIIPARAMS => KeysTagType::Ascii,
        _ => KeysTagType::Unknown,
    }
}

#[cfg(windows)]
mod win_crt {
    use core::ffi::{c_int, c_void};

    // SAFETY: Standard Windows UCRT/MSVCRT file-descriptor I/O functions.
    unsafe extern "C" {
        pub(super) fn _read(fd: c_int, buf: *mut c_void, count: u32) -> c_int;
        pub(super) fn _write(fd: c_int, buf: *const c_void, count: u32) -> c_int;
        pub(super) fn _lseeki64(fd: c_int, offset: i64, whence: c_int) -> i64;
        pub(super) fn _close(fd: c_int) -> c_int;
        pub(super) fn _filelengthi64(fd: c_int) -> i64;
        pub(super) fn _chsize_s(fd: c_int, size: i64) -> c_int;
    }
}

#[cfg(windows)]
struct WinCrtFd(c_int);

#[cfg(windows)]
impl Drop for WinCrtFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: `WinCrtFd` owns this CRT descriptor from `XTIFFFdOpen*` and closes it once.
            unsafe {
                let _ = win_crt::_close(self.0);
            }
        }
    }
}

#[cfg(windows)]
enum OwnedFileBacking {
    File(Mutex<File>),
    CrtFd(Mutex<WinCrtFd>),
}

/// `TiffIo` implementation wrapping an owned `std::fs::File` (or CRT fd on Windows `XTIFFFdOpen*`).
struct OwnedFileIo {
    #[cfg(not(windows))]
    file: Mutex<File>,
    #[cfg(windows)]
    backing: OwnedFileBacking,
    writable: bool,
}

impl OwnedFileIo {
    fn open_path(path: &str, mode: &str) -> Option<Self> {
        let writable = mode_allows_write(mode);
        let truncate = mode.starts_with('w');
        let create = writable;
        let append = mode.starts_with('a');
        let mut opts = StdOpenOptions::new();
        opts.read(true)
            .write(writable)
            .create(create)
            .truncate(truncate);
        if append {
            opts.truncate(false);
        }
        let file = opts.open(path).ok()?;
        Some(Self {
            #[cfg(not(windows))]
            file: Mutex::new(file),
            #[cfg(windows)]
            backing: OwnedFileBacking::File(Mutex::new(file)),
            writable,
        })
    }

    #[cfg(unix)]
    fn from_raw_fd(fd: c_int, mode: &str) -> Option<Self> {
        use std::os::fd::FromRawFd as _;
        if fd < 0 {
            return None;
        }
        // SAFETY: Caller transferred ownership of an open POSIX file descriptor via `XTIFFFdOpen*`.
        let file = unsafe { File::from_raw_fd(fd) };
        Some(Self {
            file: Mutex::new(file),
            writable: mode_allows_write(mode),
        })
    }

    #[cfg(windows)]
    fn from_raw_fd(fd: c_int, mode: &str) -> Option<Self> {
        if fd < 0 {
            return None;
        }
        // SAFETY: `_filelengthi64` validates the CRT fd without closing or mutating it.
        if unsafe { win_crt::_filelengthi64(fd) } < 0 {
            return None;
        }
        Some(Self {
            backing: OwnedFileBacking::CrtFd(Mutex::new(WinCrtFd(fd))),
            writable: mode_allows_write(mode),
        })
    }

    #[cfg(not(any(unix, windows)))]
    fn from_raw_fd(_fd: c_int, _mode: &str) -> Option<Self> {
        None
    }
}

fn io_err<T>(res: std::io::Result<T>) -> TiffResult<T> {
    match res {
        Ok(v) => Ok(v),
        Err(e) => Err(TiffError::Io(e.to_string())),
    }
}

#[cfg(not(windows))]
impl TiffIo for OwnedFileIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> TiffResult<()> {
        let mut file = crate::lock_unpoisoned(&self.file);
        io_err(file.seek(SeekFrom::Start(offset)))?;
        io_err(file.read_exact(buf))
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> TiffResult<()> {
        if !self.writable {
            return Err(TiffError::ReadOnly);
        }
        let mut file = crate::lock_unpoisoned(&self.file);
        io_err(file.seek(SeekFrom::Start(offset)))?;
        io_err(file.write_all(buf))
    }

    fn len(&self) -> TiffResult<u64> {
        let file = crate::lock_unpoisoned(&self.file);
        io_err(file.metadata()).map(|m| m.len())
    }

    fn truncate(&mut self, len: u64) -> TiffResult<()> {
        if !self.writable {
            return Err(TiffError::ReadOnly);
        }
        let file = crate::lock_unpoisoned(&self.file);
        io_err(file.set_len(len))
    }

    fn flush(&mut self) -> TiffResult<()> {
        if !self.writable {
            return Ok(());
        }
        let mut file = crate::lock_unpoisoned(&self.file);
        io_err(file.flush())
    }
}

#[cfg(windows)]
impl TiffIo for OwnedFileIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> TiffResult<()> {
        match &self.backing {
            OwnedFileBacking::File(lock) => {
                let mut file = crate::lock_unpoisoned(lock);
                io_err(file.seek(SeekFrom::Start(offset)))?;
                io_err(file.read_exact(buf))
            }
            OwnedFileBacking::CrtFd(lock) => {
                if buf.is_empty() {
                    return Ok(());
                }
                let off = i64::try_from(offset)
                    .map_err(|_| TiffError::Io("CRT _lseeki64 offset overflow".to_string()))?;
                let crt = crate::lock_unpoisoned(lock);
                // SAFETY: `crt.0` is an open CRT fd owned by `WinCrtFd`.
                if unsafe { win_crt::_lseeki64(crt.0, off, 0) } < 0 {
                    return Err(TiffError::Io("CRT _lseeki64 failed".to_string()));
                }
                let mut done = 0_usize;
                while done < buf.len() {
                    let rem = &mut buf[done..];
                    let chunk =
                        u32::try_from(rem.len().min(i32::MAX as usize)).unwrap_or(i32::MAX as u32);
                    // SAFETY: `rem.as_mut_ptr()` is valid for writes of `chunk` bytes.
                    let n = unsafe { win_crt::_read(crt.0, rem.as_mut_ptr().cast(), chunk) };
                    if n <= 0 {
                        return Err(TiffError::Io(
                            "CRT _read failed or hit unexpected EOF".to_string(),
                        ));
                    }
                    let n_u32 = n.cast_unsigned();
                    if n_u32 > chunk {
                        return Err(TiffError::Io(
                            "CRT I/O returned more bytes than requested".to_string(),
                        ));
                    }
                    done += usize::try_from(n_u32).unwrap_or(0);
                }
                Ok(())
            }
        }
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> TiffResult<()> {
        if !self.writable {
            return Err(TiffError::ReadOnly);
        }
        match &self.backing {
            OwnedFileBacking::File(lock) => {
                let mut file = crate::lock_unpoisoned(lock);
                io_err(file.seek(SeekFrom::Start(offset)))?;
                io_err(file.write_all(buf))
            }
            OwnedFileBacking::CrtFd(lock) => {
                if buf.is_empty() {
                    return Ok(());
                }
                let off = i64::try_from(offset)
                    .map_err(|_| TiffError::Io("CRT _lseeki64 offset overflow".to_string()))?;
                let crt = crate::lock_unpoisoned(lock);
                // SAFETY: `crt.0` is an open CRT fd owned by `WinCrtFd`.
                if unsafe { win_crt::_lseeki64(crt.0, off, 0) } < 0 {
                    return Err(TiffError::Io("CRT _lseeki64 failed".to_string()));
                }
                let mut done = 0_usize;
                while done < buf.len() {
                    let rem = &buf[done..];
                    let chunk =
                        u32::try_from(rem.len().min(i32::MAX as usize)).unwrap_or(i32::MAX as u32);
                    // SAFETY: `rem.as_ptr()` is valid for reads of `chunk` bytes.
                    let n = unsafe { win_crt::_write(crt.0, rem.as_ptr().cast(), chunk) };
                    if n <= 0 {
                        return Err(TiffError::Io("CRT _write failed".to_string()));
                    }
                    let n_u32 = n.cast_unsigned();
                    if n_u32 > chunk {
                        return Err(TiffError::Io(
                            "CRT I/O returned more bytes than requested".to_string(),
                        ));
                    }
                    done += usize::try_from(n_u32).unwrap_or(0);
                }
                Ok(())
            }
        }
    }

    fn len(&self) -> TiffResult<u64> {
        match &self.backing {
            OwnedFileBacking::File(lock) => {
                let file = crate::lock_unpoisoned(lock);
                io_err(file.metadata()).map(|m| m.len())
            }
            OwnedFileBacking::CrtFd(lock) => {
                let crt = crate::lock_unpoisoned(lock);
                // SAFETY: `crt.0` is an open CRT fd owned by `WinCrtFd`.
                let size = unsafe { win_crt::_filelengthi64(crt.0) };
                if size < 0 {
                    Err(TiffError::Io("CRT _filelengthi64 failed".to_string()))
                } else {
                    Ok(size.cast_unsigned())
                }
            }
        }
    }

    fn truncate(&mut self, len: u64) -> TiffResult<()> {
        if !self.writable {
            return Err(TiffError::ReadOnly);
        }
        match &self.backing {
            OwnedFileBacking::File(lock) => {
                let file = crate::lock_unpoisoned(lock);
                io_err(file.set_len(len))
            }
            OwnedFileBacking::CrtFd(lock) => {
                let sz = i64::try_from(len)
                    .map_err(|_| TiffError::Io("CRT _chsize_s length overflow".to_string()))?;
                let crt = crate::lock_unpoisoned(lock);
                // SAFETY: `crt.0` is a writable CRT fd owned by `WinCrtFd`.
                if unsafe { win_crt::_chsize_s(crt.0, sz) } != 0 {
                    return Err(TiffError::Io("CRT _chsize_s failed".to_string()));
                }
                Ok(())
            }
        }
    }

    fn flush(&mut self) -> TiffResult<()> {
        if !self.writable {
            return Ok(());
        }
        match &self.backing {
            OwnedFileBacking::File(lock) => {
                let mut file = crate::lock_unpoisoned(lock);
                io_err(file.flush())
            }
            OwnedFileBacking::CrtFd(_) => Ok(()),
        }
    }
}

/// `TiffIo` implementation wrapping user-provided `XTIFFClientOpen` C callbacks.
struct ClientCallbackIo {
    handle: TiffHandleT,
    read_proc: TiffReadWriteProc,
    write_proc: TiffReadWriteProc,
    seek_proc: TiffSeekProc,
    close_proc: TiffCloseProc,
    size_proc: TiffSizeProc,
    unmap_proc: TiffUnmapFileProc,
    mapped_ptr: *mut c_void,
    mapped_len: TiffOffT,
    lock: Mutex<()>,
}

// SAFETY: Access to C `thandle_t` callbacks is serialized by `lock` when `read_at`/`len` are called.
unsafe impl Send for ClientCallbackIo {}
// SAFETY: `ClientCallbackIo` protects shared callback state behind `lock`.
unsafe impl Sync for ClientCallbackIo {}

impl ClientCallbackIo {
    #[allow(clippy::too_many_arguments)]
    fn new(
        handle: TiffHandleT,
        read_proc: TiffReadWriteProc,
        write_proc: TiffReadWriteProc,
        seek_proc: TiffSeekProc,
        close_proc: TiffCloseProc,
        size_proc: TiffSizeProc,
        map_proc: TiffMapFileProc,
        unmap_proc: TiffUnmapFileProc,
    ) -> Self {
        let mut mapped_ptr = core::ptr::null_mut();
        let mut mapped_len = 0;
        if let Some(map_fn) = map_proc {
            // SAFETY: Caller provided `map_proc` matching `TIFFMapFileProc`; `"C-unwind"` preserves `catch_ffi` in `--release`.
            let ok = unsafe {
                let f = core::mem::transmute::<
                    unsafe extern "C" fn(TiffHandleT, *mut *mut c_void, *mut TiffOffT) -> c_int,
                    unsafe extern "C-unwind" fn(
                        TiffHandleT,
                        *mut *mut c_void,
                        *mut TiffOffT,
                    ) -> c_int,
                >(map_fn);
                f(handle, &raw mut mapped_ptr, &raw mut mapped_len)
            };
            if ok == 0 {
                mapped_ptr = core::ptr::null_mut();
                mapped_len = 0;
            }
        }
        Self {
            handle,
            read_proc,
            write_proc,
            seek_proc,
            close_proc,
            size_proc,
            unmap_proc,
            mapped_ptr,
            mapped_len,
            lock: Mutex::new(()),
        }
    }
}

impl Drop for ClientCallbackIo {
    fn drop(&mut self) {
        if !self.mapped_ptr.is_null()
            && let Some(unmap_fn) = self.unmap_proc
        {
            // SAFETY: `mapped_ptr` was acquired via `map_proc` for `mapped_len` bytes.
            unsafe {
                let f = core::mem::transmute::<
                    unsafe extern "C" fn(TiffHandleT, *mut c_void, TiffOffT),
                    unsafe extern "C-unwind" fn(TiffHandleT, *mut c_void, TiffOffT),
                >(unmap_fn);
                f(self.handle, self.mapped_ptr, self.mapped_len);
            }
            self.mapped_ptr = core::ptr::null_mut();
        }
        if let Some(close_fn) = self.close_proc {
            // SAFETY: `handle` is owned by `ClientCallbackIo` until drop.
            let _ = unsafe {
                let f = core::mem::transmute::<
                    unsafe extern "C" fn(TiffHandleT) -> c_int,
                    unsafe extern "C-unwind" fn(TiffHandleT) -> c_int,
                >(close_fn);
                f(self.handle)
            };
        }
    }
}

impl ClientCallbackIo {
    fn seek_to(&self, offset: u64, whence: c_int) -> TiffResult<u64> {
        let Some(seek_fn) = self.seek_proc else {
            return Err(TiffError::Io("missing TIFFSeekProc".to_string()));
        };
        // SAFETY: `seek_fn` follows `libtiff` `ClientOpen` ABI; `"C-unwind"` preserves `catch_ffi` in `--release`.
        let pos = unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(TiffHandleT, TiffOffT, c_int) -> TiffOffT,
                unsafe extern "C-unwind" fn(TiffHandleT, TiffOffT, c_int) -> TiffOffT,
            >(seek_fn);
            f(self.handle, offset, whence)
        };
        if pos == u64::MAX {
            Err(TiffError::Io("TIFFSeekProc failed".to_string()))
        } else {
            Ok(pos)
        }
    }
}

impl TiffIo for ClientCallbackIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> TiffResult<()> {
        let _guard = crate::lock_unpoisoned(&self.lock);
        let Some(read_fn) = self.read_proc else {
            return Err(TiffError::Io("missing TIFFReadProc".to_string()));
        };
        self.seek_to(offset, 0)?;
        // SAFETY: `read_fn` follows `TIFFReadWriteProc`; `"C-unwind"` preserves `catch_ffi` in `--release`.
        let read_unwind = unsafe {
            core::mem::transmute::<
                unsafe extern "C" fn(TiffHandleT, *mut c_void, TiffMsizeT) -> TiffMsizeT,
                unsafe extern "C-unwind" fn(TiffHandleT, *mut c_void, TiffMsizeT) -> TiffMsizeT,
            >(read_fn)
        };
        let mut total = 0_usize;
        while total < buf.len() {
            let rem = TiffMsizeT::try_from(buf.len() - total).unwrap_or(TiffMsizeT::MAX);
            // SAFETY: `buf[total..]` is writable for `rem` bytes.
            let n = unsafe {
                read_unwind(
                    self.handle,
                    buf.as_mut_ptr().add(total).cast::<c_void>(),
                    rem,
                )
            };
            if n <= 0 || n > rem {
                return Err(TiffError::Io("unexpected EOF in TIFFReadProc".to_string()));
            }
            total += n.cast_unsigned();
        }
        Ok(())
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> TiffResult<()> {
        let _guard = crate::lock_unpoisoned(&self.lock);
        let Some(write_fn) = self.write_proc else {
            return Err(TiffError::Io("missing TIFFWriteProc".to_string()));
        };
        self.seek_to(offset, 0)?;
        // SAFETY: `write_fn` follows `TIFFReadWriteProc`; `"C-unwind"` preserves `catch_ffi` in `--release`.
        let write_unwind = unsafe {
            core::mem::transmute::<
                unsafe extern "C" fn(TiffHandleT, *mut c_void, TiffMsizeT) -> TiffMsizeT,
                unsafe extern "C-unwind" fn(TiffHandleT, *mut c_void, TiffMsizeT) -> TiffMsizeT,
            >(write_fn)
        };
        let mut total = 0_usize;
        while total < buf.len() {
            let rem = TiffMsizeT::try_from(buf.len() - total).unwrap_or(TiffMsizeT::MAX);
            // SAFETY: `buf[total..]` is readable for `rem` bytes.
            let n = unsafe {
                write_unwind(
                    self.handle,
                    buf.as_ptr().add(total).cast_mut().cast::<c_void>(),
                    rem,
                )
            };
            if n <= 0 || n > rem {
                return Err(TiffError::Io("short write in TIFFWriteProc".to_string()));
            }
            total += n.cast_unsigned();
        }
        Ok(())
    }

    fn len(&self) -> TiffResult<u64> {
        let _guard = crate::lock_unpoisoned(&self.lock);
        if let Some(size_fn) = self.size_proc {
            // SAFETY: `size_fn` follows `TIFFSizeProc` ABI for `self.handle`.
            return Ok(unsafe {
                let f = core::mem::transmute::<
                    unsafe extern "C" fn(TiffHandleT) -> TiffOffT,
                    unsafe extern "C-unwind" fn(TiffHandleT) -> TiffOffT,
                >(size_fn);
                f(self.handle)
            });
        }
        self.seek_to(0, 2)
    }

    fn truncate(&mut self, _len: u64) -> TiffResult<()> {
        Ok(())
    }

    fn flush(&mut self) -> TiffResult<()> {
        Ok(())
    }
}

enum CabiTiffIo {
    File(OwnedFileIo),
    Client(ClientCallbackIo),
}

impl TiffIo for CabiTiffIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> TiffResult<()> {
        match self {
            Self::File(io) => io.read_at(offset, buf),
            Self::Client(io) => io.read_at(offset, buf),
        }
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> TiffResult<()> {
        match self {
            Self::File(io) => io.write_at(offset, buf),
            Self::Client(io) => io.write_at(offset, buf),
        }
    }

    fn len(&self) -> TiffResult<u64> {
        match self {
            Self::File(io) => io.len(),
            Self::Client(io) => io.len(),
        }
    }

    fn truncate(&mut self, len: u64) -> TiffResult<()> {
        match self {
            Self::File(io) => io.truncate(len),
            Self::Client(io) => io.truncate(len),
        }
    }

    fn flush(&mut self) -> TiffResult<()> {
        match self {
            Self::File(io) => io.flush(),
            Self::Client(io) => io.flush(),
        }
    }
}

/// Internal opaque backing structure pointed to by `TIFF *` returned from `XTIFF*Open`.
struct XtiffHandle {
    file: TiffFile<CabiTiffIo>,
}

fn mode_allows_write(mode: &str) -> bool {
    mode.starts_with('w') || mode.starts_with('a') || mode.contains('+')
}

fn ensure_writable_image_defaults(file: &mut TiffFile<CabiTiffIo>) {
    if file.get_field(tag_ids::IMAGEWIDTH).is_none() {
        let _ = file.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1]));
    }
    if file.get_field(tag_ids::IMAGELENGTH).is_none() {
        let _ = file.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]));
    }
    if file.get_field(tag_ids::STRIPOFFSETS).is_none()
        && file.get_field(tag_ids::TILEOFFSETS).is_none()
    {
        if file.get_field(tag_ids::BITSPERSAMPLE).is_none() {
            let _ = file.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
        }
        if file.get_field(tag_ids::SAMPLESPERPIXEL).is_none() {
            let _ = file.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
        }
        if file.get_field(tag_ids::ROWSPERSTRIP).is_none() {
            let _ = file.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]));
        }
        if file.get_field(tag_ids::PHOTOMETRIC).is_none() {
            let _ = file.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]));
        }
        if file.get_field(tag_ids::COMPRESSION).is_none() {
            let _ = file.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]));
        }
        let _ = file.write_encoded_strip(0, &[0]);
    }
}

fn open_xtiff_handle(io: CabiTiffIo, mode: &str) -> *mut Tiff {
    XTIFFInitialize();
    let Ok(file) = TiffFile::open_with_options(
        io,
        mode,
        TiffOpenLimits::default(),
        IfdReadOptions::default(),
    ) else {
        return core::ptr::null_mut();
    };
    let handle = Box::new(XtiffHandle { file });
    let ptr = Box::into_raw(handle).cast::<Tiff>();
    crate::lock_unpoisoned(live_tiff_handles()).insert(ptr as usize);
    ptr
}

fn is_live_xtiff_handle(tif: *mut Tiff) -> bool {
    !tif.is_null() && crate::lock_unpoisoned(live_tiff_handles()).contains(&(tif as usize))
}

unsafe extern "C" fn default_tiff_get(
    tif: *mut Tiff,
    tag: PinfoT,
    count: *mut c_int,
    value: *mut c_void,
) -> c_int {
    catch_ffi(0, || {
        if tif.is_null() || count.is_null() || value.is_null() {
            return 0;
        }
        if !is_live_xtiff_handle(tif) {
            let Some(bridge) = libtiff_c_bridge() else {
                return 0;
            };
            match default_geotiff_tag_type(tag) {
                KeysTagType::Ascii => {
                    let mut s_ptr: *const c_char = core::ptr::null();
                    // SAFETY: Calls loaded `libtiff` `TIFFGetField(tif, tag, &s_ptr)` for non-passcount ASCII tag.
                    let ok =
                        unsafe { (bridge.tiff_get_field)(tif, u32::from(tag), &raw mut s_ptr) };
                    if ok == 0 || s_ptr.is_null() {
                        return 0;
                    }
                    // SAFETY: `TIFFGetField` populated valid NUL-terminated `s_ptr`.
                    let raw = unsafe { CStr::from_ptr(s_ptr) }.to_bytes();
                    let copy_ptr = alloc_c_raw_plus_nul(raw);
                    if copy_ptr.is_null() {
                        return 0;
                    }
                    let c_len = c_int::try_from(raw.len() + 1).unwrap_or(c_int::MAX);
                    // SAFETY: Caller guarantees `count` and `value` are writable slots.
                    unsafe {
                        count.write(c_len);
                        value.cast::<*mut c_void>().write(copy_ptr);
                    }
                    return 1;
                }
                tag_ty @ (KeysTagType::Short | KeysTagType::Double) => {
                    let mut cnt_u16: u16 = 0;
                    let mut arr_ptr: *const c_void = core::ptr::null();
                    // SAFETY: GeoTIFF Short/Double tags (`33550..=34736`) take `(uint16_t*, void**)` in `TIFFGetField`.
                    let ok = unsafe {
                        (bridge.tiff_get_field)(
                            tif,
                            u32::from(tag),
                            &raw mut cnt_u16,
                            &raw mut arr_ptr,
                        )
                    };
                    if ok == 0 || arr_ptr.is_null() || cnt_u16 == 0 {
                        return 0;
                    }
                    let elem_size = if tag_ty == KeysTagType::Short {
                        size_of::<u16>()
                    } else {
                        size_of::<f64>()
                    };
                    let bytes = usize::from(cnt_u16) * elem_size;
                    // SAFETY: `arr_ptr` points to `bytes` readable bytes inside `libtiff`.
                    let copy_ptr = unsafe { alloc_c_unaligned_bytes(arr_ptr.cast::<u8>(), bytes) };
                    if copy_ptr.is_null() {
                        return 0;
                    }
                    // SAFETY: Caller guarantees `count` and `value` are writable slots.
                    unsafe {
                        count.write(c_int::from(cnt_u16));
                        value.cast::<*mut c_void>().write(copy_ptr);
                    }
                    return 1;
                }
                _ => return 0,
            }
        }
        // SAFETY: `tif` was verified in `LIVE_TIFF_HANDLES` and default TIFF calls serialize on `&mut`.
        let handle = unsafe { &mut *tif.cast::<XtiffHandle>() };
        let Some(tag_val) = handle.file.get_field(u32::from(tag)) else {
            return 0;
        };
        let (elem_count, copy_ptr) = if let TagValue::Ascii(s) = tag_val.as_ref() {
            let raw = handle.file.get_raw_ascii_field(tag).unwrap_or(s.as_bytes());
            let end = raw.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
            (end + 1, alloc_c_raw_plus_nul(&raw[..end]))
        } else {
            match tag_val.into_owned() {
                TagValue::Shorts(v) if !v.is_empty() => (
                    v.len(),
                    // SAFETY: `v` holds `v.len()` initialized `u16` values.
                    unsafe {
                        alloc_c_unaligned_bytes(v.as_ptr().cast::<u8>(), v.len() * size_of::<u16>())
                    },
                ),
                TagValue::Doubles(v) if !v.is_empty() => (
                    v.len(),
                    // SAFETY: `v` holds `v.len()` initialized `f64` values.
                    unsafe {
                        alloc_c_unaligned_bytes(v.as_ptr().cast::<u8>(), v.len() * size_of::<f64>())
                    },
                ),
                _ => return 0,
            }
        };
        if copy_ptr.is_null() {
            return 0;
        }
        let c_len = c_int::try_from(elem_count).unwrap_or(c_int::MAX);
        // SAFETY: Caller guarantees `count` and `value` point to `int` and `void *` slots.
        unsafe {
            count.write(c_len);
            value.cast::<*mut c_void>().write(copy_ptr);
        }
        1
    })
}

unsafe extern "C" fn default_tiff_set(
    tif: *mut Tiff,
    tag: PinfoT,
    count: c_int,
    value: *mut c_void,
) -> c_int {
    catch_ffi(0, || {
        if tif.is_null() || count < 0 || value.is_null() {
            return 0;
        }
        if !is_live_xtiff_handle(tif) {
            let Some(bridge) = libtiff_c_bridge() else {
                return 0;
            };
            return match default_geotiff_tag_type(tag) {
                KeysTagType::Ascii => {
                    // SAFETY: Calls loaded `libtiff` `TIFFSetField(tif, tag, cstr)`.
                    unsafe { (bridge.tiff_set_field)(tif, u32::from(tag), value.cast::<c_char>()) }
                }
                KeysTagType::Short | KeysTagType::Double => {
                    let cnt_u32 = u32::try_from(count).unwrap_or(0);
                    // SAFETY: Calls loaded `libtiff` `TIFFSetField(tif, tag, cnt, ptr)`.
                    unsafe {
                        (bridge.tiff_set_field)(tif, u32::from(tag), cnt_u32, value.cast_const())
                    }
                }
                _ => 0,
            };
        }
        // SAFETY: `tif` was verified in `LIVE_TIFF_HANDLES`.
        let handle = unsafe { &mut *tif.cast::<XtiffHandle>() };
        let n = usize::try_from(count).unwrap_or(0);
        let tag_val = match default_geotiff_tag_type(tag) {
            KeysTagType::Short => {
                let p = value.cast::<u16>();
                // SAFETY: `value` points to `n` readable (potentially unaligned) `u16` elements.
                let vec = (0..n)
                    .map(|i| unsafe { p.add(i).read_unaligned() })
                    .collect();
                TagValue::Shorts(vec)
            }
            KeysTagType::Double => {
                let p = value.cast::<f64>();
                // SAFETY: `value` points to `n` readable (potentially unaligned) `f64` elements.
                let vec = (0..n)
                    .map(|i| unsafe { p.add(i).read_unaligned() })
                    .collect();
                TagValue::Doubles(vec)
            }
            KeysTagType::Ascii => {
                let s = cstr_to_string_lossy(value.cast::<c_char>()).unwrap_or_default();
                TagValue::Ascii(s)
            }
            _ => return 0,
        };
        if handle.file.set_field(u32::from(tag), tag_val).is_err() {
            return 0;
        }
        1
    })
}

unsafe extern "C" fn default_tiff_type(_tif: *mut Tiff, tag: PinfoT) -> TagTypeRaw {
    catch_ffi(TagTypeRaw::from_type(TagType::Unknown), || {
        TagTypeRaw::from_type(keys_tag_type_to_abi(default_geotiff_tag_type(tag)))
    })
}

/// Copies `total_len.min(out.len())` potentially unaligned `f64` values from `src` into `out`,
/// returning `total_len`.
///
/// # Safety
/// Caller guarantees `src` is valid for `total_len.min(out.len())` unaligned `f64` reads.
#[inline]
pub(crate) unsafe fn copy_unaligned_doubles(
    src: *const f64,
    total_len: usize,
    out: &mut [f64],
) -> usize {
    let copy_len = total_len.min(out.len());
    for (i, dst) in out[..copy_len].iter_mut().enumerate() {
        // SAFETY: Caller guarantees `src` is readable for `copy_len <= total_len` `f64` items.
        *dst = unsafe { src.add(i).read_unaligned() };
    }
    total_len
}

struct FreeOnDrop(*mut c_void);
impl Drop for FreeOnDrop {
    fn drop(&mut self) {
        c_free(self.0);
    }
}

/// [`GeoTiffHost`] adapter calling a C [`TiffMethod`] vtable against `tif`.
pub(crate) struct CMethodsHost {
    tif: *mut Tiff,
    methods: TiffMethod,
    is_default_tiff: bool,
}

impl CMethodsHost {
    pub(crate) const fn new(tif: *mut Tiff, methods: TiffMethod, is_default_tiff: bool) -> Self {
        Self {
            tif,
            methods,
            is_default_tiff,
        }
    }

    fn call_method_get(&self, tag: u16) -> Option<(FreeOnDrop, *mut c_void, usize)> {
        if self.tif.is_null() {
            return None;
        }
        let get_fn = self.methods.get?;
        let mut count: c_int = 0;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: Invokes caller-provided `TiffMethod.get(tif, tag, &count, &ptr)`; `"C-unwind"` preserves `catch_ffi` in `--release`.
        let ok = unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(*mut Tiff, PinfoT, *mut c_int, *mut c_void) -> c_int,
                unsafe extern "C-unwind" fn(*mut Tiff, PinfoT, *mut c_int, *mut c_void) -> c_int,
            >(get_fn);
            f(
                self.tif,
                tag,
                &raw mut count,
                (&raw mut ptr).cast::<c_void>(),
            )
        };
        if ok == 0 || ptr.is_null() {
            return None;
        }
        // Upstream `libgeotiff` takes ownership of the `_GTIFcalloc` buffer returned by `TIFFMethod.get`.
        let guard = FreeOnDrop(ptr);
        if count <= 0 {
            return None;
        }
        Some((guard, ptr, usize::try_from(count).unwrap_or(0)))
    }
}

impl GeoTiffHost for CMethodsHost {
    fn get_tag(&mut self, tag: u16) -> Result<Option<KeysTagData>, GeoTiffError> {
        let Some((_guard, ptr, n)) = self.call_method_get(tag) else {
            return Ok(None);
        };
        let tt = self.tag_type(tag);
        match tt {
            KeysTagType::Short => {
                let p = ptr.cast::<u16>();
                // SAFETY: `get_fn` reported `n` readable (possibly unaligned) `u16` items at `ptr`.
                let vec = (0..n)
                    .map(|i| unsafe { p.add(i).read_unaligned() })
                    .collect();
                Ok(Some(KeysTagData::Short(vec)))
            }
            KeysTagType::Double => {
                let p = ptr.cast::<f64>();
                // SAFETY: `get_fn` reported `n` readable (possibly unaligned) `f64` items at `ptr`.
                let vec = (0..n)
                    .map(|i| unsafe { p.add(i).read_unaligned() })
                    .collect();
                Ok(Some(KeysTagData::Double(vec)))
            }
            KeysTagType::Ascii => {
                let p = ptr.cast::<u8>();
                let mut bytes = Vec::new();
                for i in 0..n {
                    // SAFETY: `get_fn` reported `n` readable bytes (or earlier NUL) at `ptr`.
                    let b = unsafe { p.add(i).read() };
                    if b == 0 {
                        break;
                    }
                    bytes.push(b);
                }
                bytes.push(0);
                Ok(Some(KeysTagData::Ascii(bytes)))
            }
            _ => Ok(None),
        }
    }

    fn get_double_tag_into(
        &mut self,
        tag: u16,
        out: &mut [f64],
    ) -> Result<Option<usize>, GeoTiffError> {
        if crate::simpletags::is_simple_tags_get(self.methods.get) {
            return crate::simpletags::read_simple_tags_double_into(self.tif, tag, out);
        }
        if self.is_default_tiff && is_live_xtiff_handle(self.tif) {
            // SAFETY: `self.tif` was verified in `LIVE_TIFF_HANDLES`.
            let handle = unsafe { &mut *self.tif.cast::<XtiffHandle>() };
            let Some(tag_val) = handle.file.get_field(u32::from(tag)) else {
                return Ok(None);
            };
            return match tag_val.as_ref() {
                TagValue::Doubles(v) if !v.is_empty() => {
                    let copy_len = v.len().min(out.len());
                    out[..copy_len].copy_from_slice(&v[..copy_len]);
                    Ok(Some(v.len()))
                }
                TagValue::Doubles(_) => Ok(None),
                other => Err(GeoTiffError::TypeMismatch {
                    expected: KeysTagType::Double,
                    actual: KeysTagType::from_tiff_data_type(other.data_type() as u16),
                }),
            };
        }
        if self.is_default_tiff
            && !self.tif.is_null()
            && let Some(bridge) = libtiff_c_bridge()
            && default_geotiff_tag_type(tag) == KeysTagType::Double
        {
            let mut cnt_u16: u16 = 0;
            let mut arr_ptr: *const c_void = core::ptr::null();
            // SAFETY: GeoTIFF Double tags take `(uint16_t*, void**)` in `TIFFGetField`.
            let ok = unsafe {
                (bridge.tiff_get_field)(
                    self.tif,
                    u32::from(tag),
                    &raw mut cnt_u16,
                    &raw mut arr_ptr,
                )
            };
            if ok == 0 || arr_ptr.is_null() || cnt_u16 == 0 {
                return Ok(None);
            }
            let n = usize::from(cnt_u16);
            // SAFETY: `arr_ptr` points to `n` readable (possibly unaligned) `f64` items inside `libtiff`.
            return Ok(Some(unsafe {
                copy_unaligned_doubles(arr_ptr.cast::<f64>(), n, out)
            }));
        }
        let Some((_guard, ptr, n)) = self.call_method_get(tag) else {
            return Ok(None);
        };
        let tt = self.tag_type(tag);
        if tt == KeysTagType::Double {
            // SAFETY: `get_fn` reported `n` readable (possibly unaligned) `f64` items at `ptr`.
            return Ok(Some(unsafe {
                copy_unaligned_doubles(ptr.cast::<f64>(), n, out)
            }));
        }
        if tt == KeysTagType::Unknown {
            return Ok(None);
        }
        Err(GeoTiffError::TypeMismatch {
            expected: KeysTagType::Double,
            actual: tt,
        })
    }

    fn set_tag(&mut self, tag: u16, data: KeysTagData) -> Result<(), GeoTiffError> {
        if self.tif.is_null() {
            return Err(GeoTiffError::HostError("null TIFF handle".to_string()));
        }
        let Some(set_fn) = self.methods.set else {
            return Err(GeoTiffError::HostError("null TIFFMethod.set".to_string()));
        };
        // SAFETY: `set_fn` matches `TiffMethod.set`; `"C-unwind"` preserves `catch_ffi` in `--release`.
        let set_unwind = unsafe {
            core::mem::transmute::<
                unsafe extern "C" fn(*mut Tiff, PinfoT, c_int, *mut c_void) -> c_int,
                unsafe extern "C-unwind" fn(*mut Tiff, PinfoT, c_int, *mut c_void) -> c_int,
            >(set_fn)
        };
        let ok = match data {
            KeysTagData::Short(v) => {
                let c = c_int::try_from(v.len()).unwrap_or(c_int::MAX);
                // SAFETY: `v` buffer is readable for `c` `u16` elements during callback.
                unsafe { set_unwind(self.tif, tag, c, v.as_ptr().cast_mut().cast::<c_void>()) }
            }
            KeysTagData::Double(v) => {
                let c = c_int::try_from(v.len()).unwrap_or(c_int::MAX);
                // SAFETY: `v` buffer is readable for `c` `f64` elements during callback.
                unsafe { set_unwind(self.tif, tag, c, v.as_ptr().cast_mut().cast::<c_void>()) }
            }
            KeysTagData::Ascii(mut v) => {
                let len_without_nul = v.iter().position(|&b| b == 0).unwrap_or(v.len());
                v.truncate(len_without_nul);
                v.push(0);
                // Upstream `libgeotiff` passes `count = 0` for NUL-terminated `GeoASCIIParamsTag`.
                // SAFETY: `v` is NUL-terminated and readable during `set_fn`.
                unsafe { set_unwind(self.tif, tag, 0, v.as_ptr().cast_mut().cast::<c_void>()) }
            }
            _ => {
                return Err(GeoTiffError::InvalidArgument(
                    "unsupported GeoTIFF tag payload",
                ));
            }
        };
        if ok == 0 {
            Err(GeoTiffError::HostError(
                "TIFFMethod.set returned 0".to_string(),
            ))
        } else {
            Ok(())
        }
    }

    fn remove_tag(&mut self, tag: u16) -> Result<bool, GeoTiffError> {
        if is_live_xtiff_handle(self.tif) {
            // SAFETY: `self.tif` was verified in `LIVE_TIFF_HANDLES`.
            let handle = unsafe { &mut *self.tif.cast::<XtiffHandle>() };
            return Ok(handle.file.unset_field(u32::from(tag)));
        }
        if !self.tif.is_null()
            && self.is_default_tiff
            && let Some(bridge) = libtiff_c_bridge()
        {
            // SAFETY: Calls loaded `libtiff` `TIFFUnsetField(self.tif, tag)`.
            return Ok(unsafe { (bridge.tiff_unset_field)(self.tif, u32::from(tag)) } != 0);
        }
        Ok(false)
    }

    fn tag_type(&self, tag: u16) -> KeysTagType {
        if let Some(type_fn) = self.methods.tag_type {
            // SAFETY: Invokes caller-provided `TiffMethod.tag_type`; `"C-unwind"` preserves `catch_ffi` in `--release`.
            let raw = unsafe {
                let f = core::mem::transmute::<
                    unsafe extern "C" fn(*mut Tiff, PinfoT) -> TagTypeRaw,
                    unsafe extern "C-unwind" fn(*mut Tiff, PinfoT) -> TagTypeRaw,
                >(type_fn);
                f(self.tif, tag)
            };
            if let Some(tt) = u16::try_from(raw.0).ok().and_then(KeysTagType::from_raw) {
                return tt;
            }
        }
        default_geotiff_tag_type(tag)
    }
}

/// Converts a core [`NormGtifDefn`] into C ABI [`crate::abi_types::GtifDefn`].
pub(crate) fn norm_defn_to_abi(src: &NormGtifDefn) -> crate::abi_types::GtifDefn {
    let mut dst = crate::abi_types::GtifDefn::new_zeroed();
    dst.model = i16::try_from(src.model).unwrap_or(32767);
    dst.pcs = i16::try_from(src.pcs).unwrap_or(32767);
    dst.gcs = i16::try_from(src.gcs).unwrap_or(32767);
    dst.uom_length = i16::try_from(src.uom_length).unwrap_or(32767);
    dst.uom_length_in_meters = src.uom_length_in_meters;
    dst.uom_angle = i16::try_from(src.uom_angle).unwrap_or(32767);
    dst.uom_angle_in_degrees = src.uom_angle_in_degrees;
    dst.datum = i16::try_from(src.datum).unwrap_or(32767);
    dst.pm = i16::try_from(src.pm).unwrap_or(32767);
    dst.pm_long_to_greenwich = src.pm_long_to_greenwich;
    dst.ellipsoid = i16::try_from(src.ellipsoid).unwrap_or(32767);
    dst.semi_major = src.semi_major;
    dst.semi_minor = src.semi_minor;
    dst.towgs84_count = i16::try_from(src.towgs84_count.min(7)).unwrap_or(0);
    dst.towgs84 = src.towgs84;
    dst.proj_code = i16::try_from(src.proj_code).unwrap_or(32767);
    dst.projection = i16::try_from(src.projection).unwrap_or(32767);
    dst.ct_projection = i16::try_from(src.ct_projection).unwrap_or(32767);
    dst.n_parms = c_int::try_from(src.n_parms.min(10)).unwrap_or(0);
    dst.proj_parm = src.proj_parm;
    for (i, &id) in src.proj_parm_id.iter().enumerate() {
        dst.proj_parm_id[i] = c_int::from(id);
    }
    dst.map_sys = src.map_sys;
    dst.zone = src.zone;
    dst.defn_set = i32::from(src.defn_set);
    dst
}

/// Converts a C ABI [`crate::abi_types::GtifDefn`] into core [`NormGtifDefn`].
pub(crate) fn abi_defn_to_norm(src: &crate::abi_types::GtifDefn) -> NormGtifDefn {
    let mut proj_parm_id = [0_u16; 10];
    for (i, &id) in src.proj_parm_id.iter().enumerate() {
        proj_parm_id[i] = u16::try_from(id).unwrap_or(0);
    }
    NormGtifDefn {
        model: i32::from(src.model),
        pcs: i32::from(src.pcs),
        gcs: i32::from(src.gcs),
        uom_length: i32::from(src.uom_length),
        uom_length_in_meters: src.uom_length_in_meters,
        uom_angle: i32::from(src.uom_angle),
        uom_angle_in_degrees: src.uom_angle_in_degrees,
        datum: i32::from(src.datum),
        pm: i32::from(src.pm),
        pm_long_to_greenwich: src.pm_long_to_greenwich,
        ellipsoid: i32::from(src.ellipsoid),
        semi_major: src.semi_major,
        semi_minor: src.semi_minor,
        towgs84_count: usize::try_from(src.towgs84_count).unwrap_or(0).min(7),
        towgs84: src.towgs84,
        proj_code: i32::from(src.proj_code),
        projection: i32::from(src.projection),
        ct_projection: i32::from(src.ct_projection),
        n_parms: usize::try_from(src.n_parms).unwrap_or(0).min(10),
        proj_parm: src.proj_parm,
        proj_parm_id,
        map_sys: src.map_sys,
        zone: src.zone,
        defn_set: src.defn_set != 0,
    }
}

/// Initializes a new [`Gtiff`] ABI header block with default version numbers.
pub(crate) fn init_abi_gtiff(tif: *mut Tiff, methods: TiffMethod) -> Gtiff {
    let mut abi = Gtiff::new_zeroed();
    abi.gt_tif = tif;
    abi.gt_methods = methods;
    abi.gt_version = GV_CURRENT_VERSION;
    abi.gt_rev_major = GV_CURRENT_REVISION;
    abi.gt_rev_minor = GV_CURRENT_MINOR_REV;
    abi
}

/// Registers `GeoTIFF` tag support for subsequent TIFF operations (`XTIFFInitialize`).
#[unsafe(no_mangle)]
pub extern "C" fn XTIFFInitialize() {
    catch_ffi((), || {
        if let Some(bridge) = libtiff_c_bridge() {
            XTIFF_C_EXTENDER_REGISTERED.call_once(|| {
                let mut prev_guard = crate::lock_unpoisoned(&PREV_C_EXTENDER);
                // SAFETY: Registers process-wide `XTIFF` tag extender in loaded `libtiff`.
                *prev_guard =
                    unsafe { (bridge.set_tag_extender)(Some(xtiff_merge_fields_extender)) };
            });
        }
    });
}

/// Opens a GeoTIFF-enabled TIFF file by filesystem path (`XTIFFOpen`).
#[unsafe(no_mangle)]
pub extern "C" fn XTIFFOpen(name: *const c_char, mode: *const c_char) -> *mut Tiff {
    XTIFFOpenExt(name, mode, core::ptr::null_mut())
}

fn mode_from_c_ptr(mode: *const c_char) -> String {
    cstr_to_string_lossy(mode).unwrap_or_else(|| "r".to_string())
}

/// Opens a GeoTIFF-enabled TIFF file by path with open options (`XTIFFOpenExt`).
#[unsafe(no_mangle)]
pub extern "C" fn XTIFFOpenExt(
    name: *const c_char,
    mode: *const c_char,
    opts: TiffOpenOptionsPtr,
) -> *mut Tiff {
    catch_ffi(core::ptr::null_mut(), || {
        if name.is_null() {
            return core::ptr::null_mut();
        }
        XTIFFInitialize();
        if let Some(bridge) = libtiff_c_bridge() {
            let mode_ptr = if mode.is_null() { c"r".as_ptr() } else { mode };
            // SAFETY: Delegates to loaded `libtiff` `TIFFOpenExt` with valid C strings/options.
            return unsafe { (bridge.tiff_open_ext)(name, mode_ptr, opts) };
        }
        let path = cstr_to_string_lossy(name).unwrap_or_default();
        let mode_str = mode_from_c_ptr(mode);
        let Some(io) = OwnedFileIo::open_path(&path, &mode_str) else {
            return core::ptr::null_mut();
        };
        open_xtiff_handle(CabiTiffIo::File(io), &mode_str)
    })
}

/// Opens a GeoTIFF-enabled TIFF handle from an existing OS file descriptor (`XTIFFFdOpen`).
#[unsafe(no_mangle)]
pub extern "C" fn XTIFFFdOpen(fd: c_int, name: *const c_char, mode: *const c_char) -> *mut Tiff {
    XTIFFFdOpenExt(fd, name, mode, core::ptr::null_mut())
}

/// Opens a GeoTIFF-enabled TIFF handle from an OS file descriptor with options (`XTIFFFdOpenExt`).
#[unsafe(no_mangle)]
pub extern "C" fn XTIFFFdOpenExt(
    fd: c_int,
    name: *const c_char,
    mode: *const c_char,
    opts: TiffOpenOptionsPtr,
) -> *mut Tiff {
    catch_ffi(core::ptr::null_mut(), || {
        XTIFFInitialize();
        if let Some(bridge) = libtiff_c_bridge() {
            let name_ptr = if name.is_null() {
                c"<fd>".as_ptr()
            } else {
                name
            };
            let mode_ptr = if mode.is_null() { c"r".as_ptr() } else { mode };
            // SAFETY: Delegates to loaded `libtiff` `TIFFFdOpenExt`.
            return unsafe { (bridge.tiff_fd_open_ext)(fd, name_ptr, mode_ptr, opts) };
        }
        let mode_str = mode_from_c_ptr(mode);
        let Some(io) = OwnedFileIo::from_raw_fd(fd, &mode_str) else {
            return core::ptr::null_mut();
        };
        open_xtiff_handle(CabiTiffIo::File(io), &mode_str)
    })
}

/// Opens a GeoTIFF-enabled TIFF handle backed by custom C I/O callbacks (`XTIFFClientOpen`).
#[unsafe(no_mangle)]
pub extern "C" fn XTIFFClientOpen(
    name: *const c_char,
    mode: *const c_char,
    the_handle: TiffHandleT,
    read_proc: TiffReadWriteProc,
    write_proc: TiffReadWriteProc,
    seek_proc: TiffSeekProc,
    close_proc: TiffCloseProc,
    size_proc: TiffSizeProc,
    map_proc: TiffMapFileProc,
    unmap_proc: TiffUnmapFileProc,
) -> *mut Tiff {
    XTIFFClientOpenExt(
        name,
        mode,
        the_handle,
        read_proc,
        write_proc,
        seek_proc,
        close_proc,
        size_proc,
        map_proc,
        unmap_proc,
        core::ptr::null_mut(),
    )
}

/// Opens a GeoTIFF-enabled TIFF handle backed by custom C I/O callbacks with options (`XTIFFClientOpenExt`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn XTIFFClientOpenExt(
    name: *const c_char,
    mode: *const c_char,
    the_handle: TiffHandleT,
    read_proc: TiffReadWriteProc,
    write_proc: TiffReadWriteProc,
    seek_proc: TiffSeekProc,
    close_proc: TiffCloseProc,
    size_proc: TiffSizeProc,
    map_proc: TiffMapFileProc,
    unmap_proc: TiffUnmapFileProc,
    opts: TiffOpenOptionsPtr,
) -> *mut Tiff {
    catch_ffi(core::ptr::null_mut(), || {
        XTIFFInitialize();
        if let Some(bridge) = libtiff_c_bridge() {
            let name_ptr = if name.is_null() {
                c"<client>".as_ptr()
            } else {
                name
            };
            let mode_ptr = if mode.is_null() { c"r".as_ptr() } else { mode };
            // SAFETY: Delegates to loaded `libtiff` `TIFFClientOpenExt`.
            return unsafe {
                (bridge.tiff_client_open_ext)(
                    name_ptr, mode_ptr, the_handle, read_proc, write_proc, seek_proc, close_proc,
                    size_proc, map_proc, unmap_proc, opts,
                )
            };
        }
        let mode_str = mode_from_c_ptr(mode);
        let io = ClientCallbackIo::new(
            the_handle, read_proc, write_proc, seek_proc, close_proc, size_proc, map_proc,
            unmap_proc,
        );
        open_xtiff_handle(CabiTiffIo::Client(io), &mode_str)
    })
}

/// Flushes and closes an `XTIFF*Open` handle (`XTIFFClose`).
#[unsafe(no_mangle)]
pub extern "C" fn XTIFFClose(tif: *mut Tiff) {
    catch_ffi((), || {
        if tif.is_null() {
            return;
        }
        let removed = crate::lock_unpoisoned(live_tiff_handles()).remove(&(tif as usize));
        if removed {
            // SAFETY: `tif` was removed from `LIVE_TIFF_HANDLES` and created via `Box::into_raw`.
            let mut handle = unsafe { Box::from_raw(tif.cast::<XtiffHandle>()) };
            if handle.file.mode().is_write {
                ensure_writable_image_defaults(&mut handle.file);
            }
            let _ = handle.file.close();
        } else if let Some(bridge) = libtiff_c_bridge() {
            // SAFETY: Handle originated from loaded `libtiff`; delegates close cleanly.
            unsafe { (bridge.tiff_close)(tif) };
        }
    });
}

/// Returns the default `LibGeoTIFF` `TIFFMethod` vtable (`_GTIFSetDefaultTIFF`).
#[must_use]
pub(crate) const fn default_tiff_methods() -> TiffMethod {
    TiffMethod {
        get: Some(default_tiff_get),
        set: Some(default_tiff_set),
        tag_type: Some(default_tiff_type),
    }
}

/// Populates `method` with the default `libgeotiff` tag read/write callbacks (`_GTIFSetDefaultTIFF`).
#[unsafe(no_mangle)]
pub extern "C" fn _GTIFSetDefaultTIFF(method: *mut TiffMethod) {
    catch_ffi((), || {
        if method.is_null() {
            return;
        }
        // SAFETY: `method` is a non-null writable `TIFFMethod *`.
        unsafe {
            *method = default_tiff_methods();
        }
    });
}

#[cfg(test)]
mod tests {
    use core::ffi::{c_int, c_void};
    use std::io::Write as _;

    use libtiff_core::{TagValue, TiffIo};

    use super::{
        CMethodsHost, GeoTiffError, GeoTiffHost, KeysTagType, OwnedFileIo, XTIFFClose, XTIFFOpen,
        XtiffHandle, default_tiff_methods, proj_context_from_dir, release_owned_proj_context,
    };
    use crate::abi_types::{PinfoT, TagType, TagTypeRaw, Tiff, TiffMethod};
    use crate::ffi_externs::alloc_c_unaligned_bytes;

    #[test]
    fn core_bridge_internal_io_and_proj_edges() {
        release_owned_proj_context(core::ptr::null_mut());
        let mut bogus_ctx = 1_u32;
        release_owned_proj_context((&raw mut bogus_ctx).cast());
        assert!(proj_context_from_dir("/nonexistent_proj_dir_12345").is_none());
        let _ = proj_context_from_dir("/usr/share/proj");

        let dir = std::env::temp_dir().join("libgeotiff_core_bridge_unit");
        let _ = std::fs::create_dir_all(&dir);
        let ro_path = dir.join("ro.bin");
        let mut f = std::fs::File::create(&ro_path).expect("create");
        f.write_all(b"II*\0").expect("write");
        drop(f);

        let mut ro_io = OwnedFileIo::open_path(ro_path.to_str().expect("utf8"), "r").expect("open");
        assert!(ro_io.write_at(0, b"X").is_err());
        assert!(ro_io.truncate(0).is_err());
        let mut big = [0_u8; 64];
        assert!(ro_io.read_at(0, &mut big).is_err());
        assert!(ro_io.read_at(u64::MAX, &mut big).is_err());

        let mut w_io =
            OwnedFileIo::open_path(ro_path.to_str().expect("utf8"), "w").expect("open w");
        assert!(w_io.truncate(2).is_ok());
        assert!(w_io.write_at(u64::MAX, b"X").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cmethods_host_get_double_tag_into_covers_all_paths() {
        // SAFETY: Test C callback allocating a 3-double buffer owned by `FreeOnDrop`.
        unsafe extern "C" fn custom_get(
            _tif: *mut Tiff,
            tag: PinfoT,
            count: *mut c_int,
            val: *mut c_void,
        ) -> c_int {
            if tag == 9999 {
                return 0;
            }
            let src = [4.0_f64, 5.0, 6.0];
            // SAFETY: `src` holds 24 readable bytes.
            let p = unsafe { alloc_c_unaligned_bytes(src.as_ptr().cast(), 24) };
            // SAFETY: Out pointers are non-null and writable.
            unsafe {
                count.write(3);
                val.cast::<*mut c_void>().write(p);
            }
            1
        }
        // SAFETY: Test C tag_type callback returning Double, Short, or Unknown.
        unsafe extern "C" fn custom_type(_tif: *mut Tiff, tag: PinfoT) -> TagTypeRaw {
            let tt = match tag {
                33550 => TagType::Double,
                34735 => TagType::Short,
                _ => TagType::Unknown,
            };
            TagTypeRaw::from_type(tt)
        }

        let mut buf = [0.0_f64; 2];

        let mut null_host = CMethodsHost::new(core::ptr::null_mut(), default_tiff_methods(), true);
        assert_eq!(null_host.get_double_tag_into(33550, &mut buf), Ok(None));

        let dir = std::env::temp_dir().join("libgeotiff_core_bridge_double_into");
        let _ = std::fs::create_dir_all(&dir);
        let tif_path = dir.join("test.tif");
        let c_path = std::ffi::CString::new(tif_path.to_str().expect("utf8")).expect("cstr");
        let tif = XTIFFOpen(c_path.as_ptr(), c"w".as_ptr());
        assert!(!tif.is_null());

        let mut xtiff_host = CMethodsHost::new(tif, default_tiff_methods(), true);
        assert_eq!(xtiff_host.get_double_tag_into(33550, &mut buf), Ok(None));

        // SAFETY: `tif` is a live `XtiffHandle` opened above.
        let handle = unsafe { &mut *tif.cast::<XtiffHandle>() };
        handle
            .file
            .set_field(33550, TagValue::Doubles(vec![]))
            .expect("empty doubles");
        assert_eq!(xtiff_host.get_double_tag_into(33550, &mut buf), Ok(None));

        handle
            .file
            .set_field(33550, TagValue::Doubles(vec![1.5, 2.5, 3.5]))
            .expect("doubles");
        assert_eq!(xtiff_host.get_double_tag_into(33550, &mut buf), Ok(Some(3)));
        assert_eq!(
            buf.map(f64::to_bits),
            [1.5_f64.to_bits(), 2.5_f64.to_bits()]
        );

        handle
            .file
            .set_field(34735, TagValue::Shorts(vec![1, 1, 0, 0]))
            .expect("shorts");
        assert_eq!(
            xtiff_host.get_double_tag_into(34735, &mut buf),
            Err(GeoTiffError::TypeMismatch {
                expected: KeysTagType::Double,
                actual: KeysTagType::Short,
            })
        );

        let mut no_get_host = CMethodsHost::new(
            tif,
            TiffMethod {
                get: None,
                set: None,
                tag_type: None,
            },
            false,
        );
        assert_eq!(no_get_host.get_double_tag_into(33550, &mut buf), Ok(None));

        let dm = default_tiff_methods();
        let mut dummy_cnt: c_int = 0;
        let mut dummy_ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: Non-XTIFF dummy pointer cleanly hits the non-bridge fallback returning 0.
        unsafe {
            assert_eq!(
                (dm.get.expect("get"))(
                    core::ptr::dangling_mut::<Tiff>(),
                    33550,
                    &raw mut dummy_cnt,
                    (&raw mut dummy_ptr).cast()
                ),
                0
            );
            assert_eq!(
                (dm.set.expect("set"))(
                    core::ptr::dangling_mut::<Tiff>(),
                    33550,
                    1,
                    (&raw mut dummy_cnt).cast()
                ),
                0
            );
        }

        let mut custom_host = CMethodsHost::new(
            tif,
            TiffMethod {
                get: Some(custom_get),
                set: None,
                tag_type: Some(custom_type),
            },
            false,
        );
        assert_eq!(custom_host.get_double_tag_into(9999, &mut buf), Ok(None));
        assert_eq!(
            custom_host.get_double_tag_into(33550, &mut buf),
            Ok(Some(3))
        );
        assert_eq!(
            buf.map(f64::to_bits),
            [4.0_f64.to_bits(), 5.0_f64.to_bits()]
        );
        assert_eq!(custom_host.get_double_tag_into(12345, &mut buf), Ok(None));
        assert_eq!(
            custom_host.get_double_tag_into(34735, &mut buf),
            Err(GeoTiffError::TypeMismatch {
                expected: KeysTagType::Double,
                actual: KeysTagType::Short,
            })
        );

        // Pre-populate the 5 default image tags without writing a strip so `ensure_writable_image_defaults`
        // executes all false branches on `XTIFFClose`.
        // SAFETY: `tif` is a live `XtiffHandle` opened for writing above.
        let handle_close = unsafe { &mut *tif.cast::<XtiffHandle>() };
        for (tag, val) in [
            (258_u32, TagValue::Shorts(vec![8])),
            (277_u32, TagValue::Shorts(vec![1])),
            (278_u32, TagValue::Longs(vec![1])),
            (262_u32, TagValue::Shorts(vec![1])),
            (259_u32, TagValue::Shorts(vec![1])),
        ] {
            handle_close.file.set_field(tag, val).expect("default tag");
        }
        XTIFFClose(tif);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
