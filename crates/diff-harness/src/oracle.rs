// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Typed differential oracle wrappers over system `libtiff` and `libgeotiff`.

use core::ffi::{CStr, c_char, c_int, c_void};

use crate::dynlib::{DynError, DynLibrary};

const SYSTEM_LIBTIFF_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
    "/usr/lib/aarch64-linux-gnu/libtiff.so.6",
    "/usr/lib64/libtiff.so.6",
    "/usr/lib/libtiff.so.6",
    "libtiff.so.6",
    "/opt/homebrew/opt/libtiff/lib/libtiff.6.dylib",
    "/usr/local/opt/libtiff/lib/libtiff.6.dylib",
    "libtiff.6.dylib",
    "libtiff.dylib",
    "tiff.dll",
    "libtiff-6.dll",
];

const SYSTEM_LIBGEOTIFF_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libgeotiff.so",
    "/usr/lib/x86_64-linux-gnu/libgeotiff.so.5",
    "/usr/lib/aarch64-linux-gnu/libgeotiff.so.5",
    "/usr/lib64/libgeotiff.so.5",
    "libgeotiff.so",
    "/opt/homebrew/opt/libgeotiff/lib/libgeotiff.5.dylib",
    "/usr/local/opt/libgeotiff/lib/libgeotiff.5.dylib",
    "libgeotiff.5.dylib",
    "libgeotiff.dylib",
    "geotiff.dll",
    "libgeotiff-5.dll",
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CTiffYCbCrToRgb {
    clamptab: *mut u8,
    cr_r_tab: *mut c_int,
    cb_b_tab: *mut c_int,
    cr_g_tab: *mut i32,
    cb_g_tab: *mut i32,
    y_tab: *mut i32,
}

fn resolve_table<const N: usize>(
    lib: &DynLibrary,
    names: [&str; N],
) -> Result<[*mut c_void; N], DynError> {
    let mut ptrs = [core::ptr::null_mut(); N];
    for (slot, name) in ptrs.iter_mut().zip(names) {
        *slot = lib.resolve_raw(name)?;
    }
    Ok(ptrs)
}

/// Reference oracle backed by the host system's C `libtiff` shared library.
pub struct LibTiffOracle {
    _lib: DynLibrary,
    get_version: unsafe extern "C" fn() -> *const c_char,
    data_width: unsafe extern "C" fn(c_int) -> c_int,
    swab_short: unsafe extern "C" fn(*mut u16, isize),
    swab_long: unsafe extern "C" fn(*mut u32, isize),
    swab_long8: unsafe extern "C" fn(*mut u64, isize),
    swab_triples: unsafe extern "C" fn(*mut u8, isize),
    reverse_bits: unsafe extern "C" fn(*mut u8, isize),
    get_bit_rev_table: unsafe extern "C" fn(c_int) -> *const u8,
    ycbcr_to_rgb_init: unsafe extern "C" fn(*mut CTiffYCbCrToRgb, *mut f32, *mut f32) -> c_int,
    ycbcr_to_rgb:
        unsafe extern "C" fn(*mut CTiffYCbCrToRgb, u32, i32, i32, *mut u32, *mut u32, *mut u32),
}

impl LibTiffOracle {
    /// Load system `libtiff` and resolve baseline ABI symbols.
    pub fn open_system() -> Result<Self, DynError> {
        Self::open_from_candidates(SYSTEM_LIBTIFF_CANDIDATES)
    }

    /// Load `libtiff` from caller-provided candidate library paths.
    pub fn open_from_candidates(candidates: &[&str]) -> Result<Self, DynError> {
        let lib = DynLibrary::open_first(candidates)?;
        let ptrs = resolve_table(
            &lib,
            [
                "TIFFGetVersion",
                "TIFFDataWidth",
                "TIFFSwabArrayOfShort",
                "TIFFSwabArrayOfLong",
                "TIFFSwabArrayOfLong8",
                "TIFFSwabArrayOfTriples",
                "TIFFReverseBits",
                "TIFFGetBitRevTable",
                "TIFFYCbCrToRGBInit",
                "TIFFYCbCrtoRGB",
            ],
        )?;
        // SAFETY: All signatures match `<tiffio.h>` in LibTIFF 4.7.2.
        unsafe {
            Ok(Self {
                get_version: core::mem::transmute_copy(&ptrs[0]),
                data_width: core::mem::transmute_copy(&ptrs[1]),
                swab_short: core::mem::transmute_copy(&ptrs[2]),
                swab_long: core::mem::transmute_copy(&ptrs[3]),
                swab_long8: core::mem::transmute_copy(&ptrs[4]),
                swab_triples: core::mem::transmute_copy(&ptrs[5]),
                reverse_bits: core::mem::transmute_copy(&ptrs[6]),
                get_bit_rev_table: core::mem::transmute_copy(&ptrs[7]),
                ycbcr_to_rgb_init: core::mem::transmute_copy(&ptrs[8]),
                ycbcr_to_rgb: core::mem::transmute_copy(&ptrs[9]),
                _lib: lib,
            })
        }
    }

    /// Return `TIFFGetVersion()` string from C `libtiff`.
    #[must_use]
    pub fn version(&self) -> String {
        // SAFETY: `TIFFGetVersion` returns a static NUL-terminated C string.
        let ptr = unsafe { (self.get_version)() };
        assert!(!ptr.is_null(), "TIFFGetVersion returned NULL");
        // SAFETY: Non-null pointer returned by `TIFFGetVersion` is a valid NUL-terminated static string.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    /// Call C `TIFFDataWidth(data_type)`.
    #[must_use]
    pub fn data_width(&self, dtype: c_int) -> c_int {
        // SAFETY: `TIFFDataWidth` is a pure function accepting any `TIFFDataType` discriminant.
        unsafe { (self.data_width)(dtype) }
    }

    /// Call C `TIFFSwabArrayOfShort` in place.
    pub fn swab_short(&self, buf: &mut [u16]) {
        let len = isize::try_from(buf.len()).unwrap_or(isize::MAX);
        // SAFETY: `buf.as_mut_ptr()` is valid for `len` `u16` elements in place.
        unsafe { (self.swab_short)(buf.as_mut_ptr(), len) };
    }

    /// Call C `TIFFSwabArrayOfLong` in place.
    pub fn swab_long(&self, buf: &mut [u32]) {
        let len = isize::try_from(buf.len()).unwrap_or(isize::MAX);
        // SAFETY: `buf.as_mut_ptr()` is valid for `len` `u32` elements in place.
        unsafe { (self.swab_long)(buf.as_mut_ptr(), len) };
    }

    /// Call C `TIFFSwabArrayOfLong8` in place.
    pub fn swab_long8(&self, buf: &mut [u64]) {
        let len = isize::try_from(buf.len()).unwrap_or(isize::MAX);
        // SAFETY: `buf.as_mut_ptr()` is valid for `len` `u64` elements in place.
        unsafe { (self.swab_long8)(buf.as_mut_ptr(), len) };
    }

    /// Call C `TIFFSwabArrayOfTriples` in place.
    pub fn swab_triples(&self, buf: &mut [u8]) {
        let count = isize::try_from(buf.len() / 3).unwrap_or(isize::MAX);
        // SAFETY: `buf.as_mut_ptr()` holds at least `count * 3` writable bytes.
        unsafe { (self.swab_triples)(buf.as_mut_ptr(), count) };
    }

    /// Call C `TIFFReverseBits` in place.
    pub fn reverse_bits(&self, buf: &mut [u8]) {
        let len = isize::try_from(buf.len()).unwrap_or(isize::MAX);
        // SAFETY: `buf.as_mut_ptr()` is valid for `len` writable bytes.
        unsafe { (self.reverse_bits)(buf.as_mut_ptr(), len) };
    }

    /// Return the 256-byte bit reversal table from C `TIFFGetBitRevTable`.
    #[must_use]
    pub fn bit_rev_table(&self, reversed: bool) -> [u8; 256] {
        // SAFETY: `TIFFGetBitRevTable` accepts a boolean `c_int` and returns a static 256-byte table.
        let ptr = unsafe { (self.get_bit_rev_table)(c_int::from(reversed)) };
        assert!(!ptr.is_null(), "TIFFGetBitRevTable returned NULL");
        let mut out = [0u8; 256];
        // SAFETY: Non-null pointer returned by `TIFFGetBitRevTable` points to a 256-byte static array.
        let slice = unsafe { core::slice::from_raw_parts(ptr, 256) };
        out.copy_from_slice(slice);
        out
    }

    fn init_ycbcr_state(&self, luma: &mut [f32; 3], ref_bw: &mut [f32; 6]) -> Vec<u64> {
        // Allocate 16 KiB aligned buffer per `<tiffio.h>` YCbCr state layout requirements.
        let mut storage = vec![0u64; 2048];
        let st_ptr = storage.as_mut_ptr().cast::<CTiffYCbCrToRgb>();
        // SAFETY: `storage` is 8-byte aligned and larger than required `TIFFYCbCrToRGB` + tables.
        let rc =
            unsafe { (self.ycbcr_to_rgb_init)(st_ptr, luma.as_mut_ptr(), ref_bw.as_mut_ptr()) };
        assert_eq!(rc, 0, "TIFFYCbCrToRGBInit returned non-zero status {rc}");
        storage
    }

    /// Return all five 256-entry tables (`Cr_r`, `Cb_b`, `Cr_g`, `Cb_g`, `Y`) from C `TIFFYCbCrToRGBInit`.
    #[must_use]
    pub fn ycbcr_tables(&self, luma: &mut [f32; 3], ref_bw: &mut [f32; 6]) -> [[i32; 256]; 5] {
        const {
            assert!(
                core::mem::size_of::<c_int>() == core::mem::size_of::<i32>()
                    && core::mem::align_of::<c_int>() == core::mem::align_of::<i32>()
            );
        }
        let storage = self.init_ycbcr_state(luma, ref_bw);
        // SAFETY: `storage` was initialized by `TIFFYCbCrToRGBInit` and begins with `CTiffYCbCrToRgb`.
        let st = unsafe { *storage.as_ptr().cast::<CTiffYCbCrToRgb>() };
        let ptrs = [
            st.cr_r_tab.cast::<i32>(),
            st.cb_b_tab.cast::<i32>(),
            st.cr_g_tab,
            st.cb_g_tab,
            st.y_tab,
        ];
        let mut tables = [[0i32; 256]; 5];
        for (dst, ptr) in tables.iter_mut().zip(ptrs) {
            assert!(
                !ptr.is_null(),
                "TIFFYCbCrToRGBInit left a NULL table pointer"
            );
            // SAFETY: Non-null pointer into `storage` initialized with 256 entries by `TIFFYCbCrToRGBInit`.
            let src = unsafe { core::slice::from_raw_parts(ptr, 256) };
            dst.copy_from_slice(src);
        }
        tables
    }

    /// Evaluate C `TIFFYCbCrToRGBInit` + `TIFFYCbCrtoRGB` across a batch of `(Y, Cb, Cr)` triples.
    pub fn ycbcr_to_rgb_batch(
        &self,
        luma: &mut [f32; 3],
        ref_bw: &mut [f32; 6],
        samples: &[(u8, u8, u8)],
    ) -> Result<Vec<[u8; 3]>, &'static str> {
        let mut storage = self.init_ycbcr_state(luma, ref_bw);
        let st_ptr = storage.as_mut_ptr().cast::<CTiffYCbCrToRgb>();
        let mut out = Vec::with_capacity(samples.len());
        for &(y, cb, cr) in samples {
            let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
            // SAFETY: `st_ptr` initialized cleanly by `TIFFYCbCrToRGBInit`.
            unsafe {
                (self.ycbcr_to_rgb)(
                    st_ptr,
                    u32::from(y),
                    i32::from(cb),
                    i32::from(cr),
                    &raw mut r,
                    &raw mut g,
                    &raw mut b,
                );
            }
            out.push([
                u8::try_from(r).unwrap_or(255),
                u8::try_from(g).unwrap_or(255),
                u8::try_from(b).unwrap_or(255),
            ]);
        }
        Ok(out)
    }
}

/// Reference oracle backed by the host system's C `libgeotiff` shared library.
pub struct LibGeoTiffOracle {
    _lib: DynLibrary,
    tag_name: unsafe extern "C" fn(c_int) -> *const c_char,
    angle_to_dd: unsafe extern "C" fn(f64, c_int) -> f64,
}

impl LibGeoTiffOracle {
    /// Load system `libgeotiff` and resolve baseline ABI symbols.
    pub fn open_system() -> Result<Self, DynError> {
        Self::open_from_candidates(SYSTEM_LIBGEOTIFF_CANDIDATES)
    }

    /// Load `libgeotiff` from caller-provided candidate library paths.
    pub fn open_from_candidates(candidates: &[&str]) -> Result<Self, DynError> {
        let lib = DynLibrary::open_first(candidates)?;
        let ptrs = resolve_table(&lib, ["GTIFTagName", "GTIFAngleToDD"])?;
        // SAFETY: Signatures match `<geotiff.h>` and `<geo_normalize.h>` in LibGeoTIFF 1.7.4.
        unsafe {
            Ok(Self {
                tag_name: core::mem::transmute_copy(&ptrs[0]),
                angle_to_dd: core::mem::transmute_copy(&ptrs[1]),
                _lib: lib,
            })
        }
    }

    /// Call C `GTIFTagName(tag)`.
    #[must_use]
    pub fn tag_name(&self, tag: c_int) -> String {
        // SAFETY: `GTIFTagName` accepts any `c_int` tag ID and returns a static NUL-terminated string.
        let ptr = unsafe { (self.tag_name)(tag) };
        assert!(!ptr.is_null(), "GTIFTagName returned NULL");
        // SAFETY: Non-null pointer returned by `GTIFTagName` is a valid NUL-terminated C string.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    /// Call C `GTIFAngleToDD(angle, uom_angle)`.
    #[must_use]
    pub fn angle_to_dd(&self, angle: f64, uom_angle: c_int) -> f64 {
        // SAFETY: `GTIFAngleToDD` is a pure scalar FFI function accepting `(f64, c_int)`.
        unsafe { (self.angle_to_dd)(angle, uom_angle) }
    }
}
