// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential parity tests comparing pure-Rust `libgeotiff-keys` against system
//! `/usr/lib/x86_64-linux-gnu/libgeotiff.so.5` loaded dynamically via `diff-harness`.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;

use diff_harness::DynLibrary;
use libgeotiff_core::{
    GTIFF_TYPE_SIZES, GeoKeyValue, GeoTiff, GeoTiffError, SimpleTagType, SimpleTagValue,
    SimpleTags, TagType, image_to_pcs, pcs_to_image, tags,
};

const LIBGEOTIFF_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libgeotiff.so.5",
    "/usr/lib/x86_64-linux-gnu/libgeotiff.so",
    "libgeotiff.so.5",
];

type StCreateFn = unsafe extern "C" fn() -> *mut c_void;
type StDestroyFn = unsafe extern "C" fn(*mut c_void);
type StSetKeyFn = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *mut c_void) -> c_int;
type StGetKeyFn =
    unsafe extern "C" fn(*mut c_void, c_int, *mut c_int, *mut c_int, *mut *mut c_void) -> c_int;
type StTagTypeFn = unsafe extern "C" fn(c_int) -> c_int;

type GtifNewSimpleTagsFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type GtifFreeFn = unsafe extern "C" fn(*mut c_void);
type GtifWriteKeysFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type GtifDirectoryInfoFn = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int);
type GtifSetVersionNumbersFn = unsafe extern "C" fn(*mut c_void, u16, u16, u16) -> c_int;
type GtifKeyInfoFn = unsafe extern "C" fn(*mut c_void, c_int, *mut c_int, *mut c_int) -> c_int;
type GtifKeyGetFn = unsafe extern "C" fn(*mut c_void, c_int, *mut c_void, c_int, c_int) -> c_int;
type GtifKeyGetAsciiFn = unsafe extern "C" fn(*mut c_void, c_int, *mut c_char, c_int) -> c_int;
type GtifKeyGetShortFn = unsafe extern "C" fn(*mut c_void, c_int, *mut u16, c_int, c_int) -> c_int;
type GtifKeyGetDoubleFn = unsafe extern "C" fn(*mut c_void, c_int, *mut f64, c_int, c_int) -> c_int;
type GtifKeySetShortFn = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int) -> c_int;
type GtifKeySetDoubleSingleFn =
    unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, f64) -> c_int;
type GtifKeySetPtrFn =
    unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *const c_void) -> c_int;
type GtifImageToPcsFn = unsafe extern "C" fn(*mut c_void, *mut f64, *mut f64) -> c_int;
type GtifPcsToImageFn = unsafe extern "C" fn(*mut c_void, *mut f64, *mut f64) -> c_int;

struct CGeoTiff {
    lib: DynLibrary,
    st_create: StCreateFn,
    st_destroy: StDestroyFn,
    st_set_key: StSetKeyFn,
    st_get_key: StGetKeyFn,
    st_tag_type: StTagTypeFn,
    gtif_new_simple_tags: GtifNewSimpleTagsFn,
    gtif_free: GtifFreeFn,
    gtif_write_keys: GtifWriteKeysFn,
    gtif_directory_info: GtifDirectoryInfoFn,
    gtif_set_version_numbers: GtifSetVersionNumbersFn,
    gtif_key_info: GtifKeyInfoFn,
    gtif_key_get: GtifKeyGetFn,
    gtif_key_get_ascii: GtifKeyGetAsciiFn,
    gtif_key_get_short: GtifKeyGetShortFn,
    gtif_key_get_double: GtifKeyGetDoubleFn,
    gtif_key_set_short: GtifKeySetShortFn,
    gtif_key_set_double_single: GtifKeySetDoubleSingleFn,
    gtif_key_set_ptr: GtifKeySetPtrFn,
    gtif_image_to_pcs: GtifImageToPcsFn,
    gtif_pcs_to_image: GtifPcsToImageFn,
}

impl CGeoTiff {
    fn open() -> Self {
        let lib = DynLibrary::open_first(LIBGEOTIFF_PATHS).expect("system libgeotiff.so.5 present");
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            Self {
                st_create: *lib.symbol("ST_Create").unwrap(),
                st_destroy: *lib.symbol("ST_Destroy").unwrap(),
                st_set_key: *lib.symbol("ST_SetKey").unwrap(),
                st_get_key: *lib.symbol("ST_GetKey").unwrap(),
                st_tag_type: *lib.symbol("ST_TagType").unwrap(),
                gtif_new_simple_tags: *lib.symbol("GTIFNewSimpleTags").unwrap(),
                gtif_free: *lib.symbol("GTIFFree").unwrap(),
                gtif_write_keys: *lib.symbol("GTIFWriteKeys").unwrap(),
                gtif_directory_info: *lib.symbol("GTIFDirectoryInfo").unwrap(),
                gtif_set_version_numbers: *lib.symbol("GTIFSetVersionNumbers").unwrap(),
                gtif_key_info: *lib.symbol("GTIFKeyInfo").unwrap(),
                gtif_key_get: *lib.symbol("GTIFKeyGet").unwrap(),
                gtif_key_get_ascii: *lib.symbol("GTIFKeyGetASCII").unwrap(),
                gtif_key_get_short: *lib.symbol("GTIFKeyGetSHORT").unwrap(),
                gtif_key_get_double: *lib.symbol("GTIFKeyGetDOUBLE").unwrap(),
                gtif_key_set_short: *lib.symbol("GTIFKeySet").unwrap(),
                gtif_key_set_double_single: *lib.symbol("GTIFKeySet").unwrap(),
                gtif_key_set_ptr: *lib.symbol("GTIFKeySet").unwrap(),
                gtif_image_to_pcs: *lib.symbol("GTIFImageToPCS").unwrap(),
                gtif_pcs_to_image: *lib.symbol("GTIFPCSToImage").unwrap(),
                lib,
            }
        }
    }

    fn gtiff_sizes(&self) -> [usize; 12] {
        let ptr = self.lib.resolve_raw("_gtiff_size").unwrap().cast::<usize>();
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let slice = unsafe { core::slice::from_raw_parts(ptr, 12) };
        slice.try_into().unwrap()
    }

    // SAFETY: Caller supplies valid open SimpleTags handle.
    unsafe fn st_get_shorts(&self, st: *mut c_void, tag: u16) -> Option<Vec<u16>> {
        let (mut count, mut st_type) = (0i32, 0i32);
        let mut ptr = core::ptr::null_mut();
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let ok = unsafe {
            (self.st_get_key)(
                st,
                c_int::from(tag),
                &raw mut count,
                &raw mut st_type,
                &raw mut ptr,
            )
        };
        if ok == 0 {
            return None;
        }
        assert_eq!(st_type, SimpleTagType::Short.as_i32());
        let len = usize::try_from(count).unwrap();
        // SAFETY: Pointer and length returned by ST_GetKey are valid for slice lifetime.
        Some(unsafe { core::slice::from_raw_parts(ptr.cast::<u16>(), len) }.to_vec())
    }

    // SAFETY: Caller supplies valid open SimpleTags handle.
    unsafe fn st_get_doubles(&self, st: *mut c_void, tag: u16) -> Option<Vec<f64>> {
        let (mut count, mut st_type) = (0i32, 0i32);
        let mut ptr = core::ptr::null_mut();
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let ok = unsafe {
            (self.st_get_key)(
                st,
                c_int::from(tag),
                &raw mut count,
                &raw mut st_type,
                &raw mut ptr,
            )
        };
        if ok == 0 {
            return None;
        }
        assert_eq!(st_type, SimpleTagType::Double.as_i32());
        let len = usize::try_from(count).unwrap();
        // SAFETY: Pointer and length returned by ST_GetKey are valid for slice lifetime.
        Some(unsafe { core::slice::from_raw_parts(ptr.cast::<f64>(), len) }.to_vec())
    }

    // SAFETY: Caller supplies valid open SimpleTags handle.
    unsafe fn st_get_ascii(&self, st: *mut c_void, tag: u16) -> Option<Vec<u8>> {
        let (mut count, mut st_type) = (0i32, 0i32);
        let mut ptr = core::ptr::null_mut();
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let ok = unsafe {
            (self.st_get_key)(
                st,
                c_int::from(tag),
                &raw mut count,
                &raw mut st_type,
                &raw mut ptr,
            )
        };
        if ok == 0 {
            return None;
        }
        assert_eq!(st_type, SimpleTagType::Ascii.as_i32());
        let len = usize::try_from(count).unwrap();
        // SAFETY: Pointer and length returned by ST_GetKey are valid for slice lifetime.
        Some(unsafe { core::slice::from_raw_parts(ptr.cast::<u8>(), len) }.to_vec())
    }
}

#[test]
fn parity_gtiff_sizes_and_simple_tags_crud() {
    let c = CGeoTiff::open();
    assert_eq!(GTIFF_TYPE_SIZES, c.gtiff_sizes());
    for raw in 1u16..=11 {
        let tt = TagType::from_raw(raw).unwrap();
        assert_eq!(tt.byte_size(), c.gtiff_sizes()[usize::from(raw)]);
    }

    for tag in [
        tags::TIFFTAG_GEOPIXELSCALE,
        tags::TIFFTAG_INTERGRAPH_MATRIX,
        tags::TIFFTAG_GEOTIEPOINTS,
        tags::TIFFTAG_JPL_CARTO_IFD,
        tags::TIFFTAG_GEOTRANSMATRIX,
        tags::TIFFTAG_GEOKEYDIRECTORY,
        tags::TIFFTAG_GEODOUBLEPARAMS,
        tags::TIFFTAG_GEOASCIIPARAMS,
        256,
        270,
        9999,
    ] {
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_type = unsafe { (c.st_tag_type)(c_int::from(tag)) };
        let r_type = SimpleTags::tag_type(tag).map_or(-1, SimpleTagType::as_i32);
        assert_eq!(r_type, c_type, "ST_TagType mismatch for tag {tag}");
    }

    let mut r_st = SimpleTags::create();
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    let c_st = unsafe { (c.st_create)() };
    assert!(!c_st.is_null());

    let mut shorts = [1u16, 1, 0, 1, 1024, 0, 1, 2];
    let mut doubles = [10.0f64, 20.0, 0.0];
    let cstr = CString::new("NAD83|").unwrap();

    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    unsafe {
        assert_eq!(
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOKEYDIRECTORY),
                8,
                SimpleTagType::Short.as_i32(),
                shorts.as_mut_ptr().cast()
            ),
            1
        );
        assert_eq!(
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOPIXELSCALE),
                3,
                SimpleTagType::Double.as_i32(),
                doubles.as_mut_ptr().cast()
            ),
            1
        );
        // count == 0 auto-calculates strlen + 1
        assert_eq!(
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOASCIIPARAMS),
                0,
                SimpleTagType::Ascii.as_i32(),
                cstr.as_ptr().cast_mut().cast()
            ),
            1
        );
    }

    r_st.set_shorts(tags::TIFFTAG_GEOKEYDIRECTORY, &shorts)
        .unwrap();
    r_st.set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &doubles)
        .unwrap();
    r_st.set_ascii_cstr(tags::TIFFTAG_GEOASCIIPARAMS, "NAD83|")
        .unwrap();

    assert_eq!(
        r_st.get_key(tags::TIFFTAG_GEOKEYDIRECTORY),
        Some(&SimpleTagValue::Short(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { c.st_get_shorts(c_st, tags::TIFFTAG_GEOKEYDIRECTORY) }.unwrap()
        ))
    );
    assert_eq!(
        r_st.get_key(tags::TIFFTAG_GEOPIXELSCALE),
        Some(&SimpleTagValue::Double(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { c.st_get_doubles(c_st, tags::TIFFTAG_GEOPIXELSCALE) }.unwrap()
        ))
    );
    assert_eq!(
        r_st.get_key(tags::TIFFTAG_GEOASCIIPARAMS),
        Some(&SimpleTagValue::Ascii(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { c.st_get_ascii(c_st, tags::TIFFTAG_GEOASCIIPARAMS) }.unwrap()
        ))
    );

    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    unsafe { (c.st_destroy)(c_st) };
}

#[test]
fn parity_geokey_1_0_and_ogc_1_1_binary_tags_and_roundtrip() {
    let c = CGeoTiff::open();

    // Test both GeoTIFF 1.0 (1.1.0) and OGC GeoTIFF 1.1 (1.1.1)
    for (minor_rev, citation) in [(0u16, "WGS 84 / UTM zone 32N"), (1u16, "OGC 1.1 Geodetic")] {
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_st = unsafe { (c.st_create)() };
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_gt = unsafe { (c.gtif_new_simple_tags)(c_st) };
        let mut r_st = SimpleTags::create();
        let mut r_gt = GeoTiff::new(&mut r_st).unwrap();

        if minor_rev == 1 {
            // SAFETY: Valid libgeotiff C oracle handles and out-pointers.
            assert_eq!(unsafe { (c.gtif_set_version_numbers)(c_gt, 1, 1, 1) }, 1);
            r_gt.set_version_1_1().unwrap();
        } else {
            r_gt.set_version_1_0().unwrap();
        }

        // Insert keys in ascending order so double/ascii param offsets match 1:1
        let towgs = [1.25f64, -2.5, 3.75];
        let cit_c = CString::new(citation).unwrap();
        let geog_c = CString::new("WGS84|").unwrap();

        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            assert_eq!(
                (c.gtif_key_set_short)(c_gt, 1024, TagType::Short.as_u16() as c_int, 1, 1),
                1
            );
            assert_eq!(
                (c.gtif_key_set_short)(c_gt, 1025, TagType::Short.as_u16() as c_int, 1, 1),
                1
            );
            assert_eq!(
                (c.gtif_key_set_ptr)(
                    c_gt,
                    1026,
                    TagType::Ascii.as_u16() as c_int,
                    0,
                    cit_c.as_ptr().cast()
                ),
                1
            );
            assert_eq!(
                (c.gtif_key_set_ptr)(
                    c_gt,
                    2049,
                    TagType::Ascii.as_u16() as c_int,
                    0,
                    geog_c.as_ptr().cast()
                ),
                1
            );
            assert_eq!(
                (c.gtif_key_set_ptr)(
                    c_gt,
                    2062,
                    TagType::Double.as_u16() as c_int,
                    3,
                    towgs.as_ptr().cast()
                ),
                1
            );
            assert_eq!(
                (c.gtif_key_set_double_single)(
                    c_gt,
                    3082,
                    TagType::Double.as_u16() as c_int,
                    1,
                    500_000.0
                ),
                1
            );
            assert_eq!((c.gtif_write_keys)(c_gt), 1);
        }

        // Insert out-of-order in Rust to also test sorting
        r_gt.key_set_double(3082, 500_000.0).unwrap();
        r_gt.key_set_short(1025, 1).unwrap();
        r_gt.key_set_ascii(2049, "WGS84|").unwrap();
        r_gt.key_set_doubles(2062, &towgs).unwrap();
        r_gt.key_set_ascii(1026, citation).unwrap();
        r_gt.key_set_short(1024, 1).unwrap();
        r_gt.write_keys().unwrap();

        let (r_ver, r_kcount) = r_gt.directory_info();
        let mut c_ver = [0i32; 3];
        let mut c_kcount = 0i32;
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe { (c.gtif_directory_info)(c_gt, c_ver.as_mut_ptr(), &raw mut c_kcount) };
        assert_eq!(
            [
                i32::from(r_ver[0]),
                i32::from(r_ver[1]),
                i32::from(r_ver[2])
            ],
            c_ver
        );
        assert_eq!(r_kcount, usize::try_from(c_kcount).unwrap());

        // Compare exact binary tags written to SimpleTags!
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_34735 = unsafe { c.st_get_shorts(c_st, tags::TIFFTAG_GEOKEYDIRECTORY) }.unwrap();
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_34736 = unsafe { c.st_get_doubles(c_st, tags::TIFFTAG_GEODOUBLEPARAMS) }.unwrap();
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_34737 = unsafe { c.st_get_ascii(c_st, tags::TIFFTAG_GEOASCIIPARAMS) }.unwrap();

        drop(r_gt);
        assert_eq!(
            r_st.get_key(tags::TIFFTAG_GEOKEYDIRECTORY),
            Some(&SimpleTagValue::Short(c_34735.clone()))
        );
        assert_eq!(
            r_st.get_key(tags::TIFFTAG_GEODOUBLEPARAMS),
            Some(&SimpleTagValue::Double(c_34736.clone()))
        );
        assert_eq!(
            r_st.get_key(tags::TIFFTAG_GEOASCIIPARAMS),
            Some(&SimpleTagValue::Ascii(c_34737.clone()))
        );

        let mut r_gt = GeoTiff::new(&mut r_st).unwrap();
        let (r_ver2, r_kcount2) = r_gt.directory_info();
        assert_eq!((r_ver2, r_kcount2), (r_ver, r_kcount));

        // Compare GTIFKeyInfo and GTIFKeyGet* parity
        for key in [1024u16, 1026, 2049, 2062, 3082] {
            let mut c_sz = 0i32;
            let mut c_tt = 0i32;
            let c_cnt =
                // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
                unsafe { (c.gtif_key_info)(c_gt, c_int::from(key), &raw mut c_sz, &raw mut c_tt) };
            let r_info = r_gt.key_info(key).unwrap();
            assert_eq!(r_info.count, usize::try_from(c_cnt).unwrap());
            assert_eq!(r_info.element_size, usize::try_from(c_sz).unwrap());
            assert_eq!(i32::from(r_info.tag_type.as_u16()), c_tt);
        }

        // Compare GTIFKeyGetASCII truncated & full
        let mut c_buf_small = [0u8; 8];
        let mut r_buf_small = [0u8; 8];
        let c_got_s =
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { (c.gtif_key_get_ascii)(c_gt, 1026, c_buf_small.as_mut_ptr().cast(), 8) };
        let r_got_s = r_gt.key_get_ascii_c_buf(1026, &mut r_buf_small).unwrap();
        assert_eq!(r_got_s, usize::try_from(c_got_s).unwrap());
        assert_eq!(r_buf_small, c_buf_small);

        let mut c_buf_full = [0u8; 64];
        let mut r_buf_full = [0u8; 64];
        let c_got_f =
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { (c.gtif_key_get_ascii)(c_gt, 1026, c_buf_full.as_mut_ptr().cast(), 64) };
        let r_got_f = r_gt.key_get_ascii_c_buf(1026, &mut r_buf_full).unwrap();
        assert_eq!(r_got_f, usize::try_from(c_got_f).unwrap());
        assert_eq!(&r_buf_full[..r_got_f], &c_buf_full[..r_got_f]);

        // Compare GTIFKeyGetSHORT and GTIFKeyGetDOUBLE (including index slicing)
        let mut c_short = 0u16;
        assert_eq!(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { (c.gtif_key_get_short)(c_gt, 1024, &raw mut c_short, 0, 1) },
            1
        );
        assert_eq!(r_gt.key_get_short(1024, 0, 1).unwrap(), vec![c_short]);

        let mut c_dbl = [0.0f64; 2];
        assert_eq!(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { (c.gtif_key_get_double)(c_gt, 2062, c_dbl.as_mut_ptr(), 1, 2) },
            2
        );
        assert_eq!(r_gt.key_get_double(2062, 1, 2).unwrap(), c_dbl.to_vec());

        // Compare GTIFKeyGet on SHORT
        let mut c_raw_s = 0u16;
        assert_eq!(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { (c.gtif_key_get)(c_gt, 1024, (&raw mut c_raw_s).cast(), 0, 1) },
            1
        );
        assert_eq!(
            r_gt.key_get(1024, 0, 1).unwrap(),
            GeoKeyValue::Short(vec![c_raw_s])
        );

        // Cross-read: C-written tags -> fresh Rust GeoTiff
        let mut mirror_st = SimpleTags::create();
        mirror_st
            .set_shorts(tags::TIFFTAG_GEOKEYDIRECTORY, &c_34735)
            .unwrap();
        mirror_st
            .set_doubles(tags::TIFFTAG_GEODOUBLEPARAMS, &c_34736)
            .unwrap();
        mirror_st
            .set_ascii_bytes(tags::TIFFTAG_GEOASCIIPARAMS, &c_34737)
            .unwrap();
        let mut reread = GeoTiff::new(mirror_st).unwrap();
        assert_eq!(reread.directory_info(), (r_ver, r_kcount));
        assert_eq!(reread.key_get_ascii(1026).unwrap(), citation);
        assert_eq!(reread.key_get_ascii(2049).unwrap(), "WGS84|");
        assert_eq!(reread.key_get_double(2062, 0, 3).unwrap(), towgs.to_vec());

        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            (c.gtif_free)(c_gt);
            (c.st_destroy)(c_st);
        }
    }

    // Also verify Rust-written multi-SHORT in 34735 is readable by C libgeotiff!
    let mut rust_multi_st = SimpleTags::create();
    {
        let mut rust_multi = GeoTiff::new(&mut rust_multi_st).unwrap();
        rust_multi.key_set_short(1024, 1).unwrap();
        rust_multi.key_set_shorts(40000, &[10, 20, 30]).unwrap();
        rust_multi.write_keys().unwrap();
    }

    let mut dir = match rust_multi_st
        .get_key(tags::TIFFTAG_GEOKEYDIRECTORY)
        .unwrap()
    {
        SimpleTagValue::Short(v) => v.clone(),
        _ => panic!("expected shorts"),
    };
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    let c_st = unsafe { (c.st_create)() };
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    unsafe {
        (c.st_set_key)(
            c_st,
            c_int::from(tags::TIFFTAG_GEOKEYDIRECTORY),
            c_int::try_from(dir.len()).unwrap(),
            SimpleTagType::Short.as_i32(),
            dir.as_mut_ptr().cast(),
        );
        let c_gt = (c.gtif_new_simple_tags)(c_st);
        let mut out = [0u16; 3];
        let got = (c.gtif_key_get_short)(c_gt, 40000, out.as_mut_ptr(), 0, 3);
        assert_eq!(got, 3);
        assert_eq!(out, [10, 20, 30]);
        (c.gtif_free)(c_gt);
        (c.st_destroy)(c_st);
    }
}

#[test]
fn parity_image_to_pcs_and_pcs_to_image() {
    let c = CGeoTiff::open();

    // 1. Scale + single tiepoint (both PixelIsArea and PixelIsPoint)
    for rtype in [1u16, 2u16] {
        let mut scale = [12.5f64, 25.0, 0.0];
        let mut tie = [2.0f64, 4.0, 0.0, 500_000.0, 4_500_000.0, 0.0];
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_st = unsafe { (c.st_create)() };
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOPIXELSCALE),
                3,
                SimpleTagType::Double.as_i32(),
                scale.as_mut_ptr().cast(),
            );
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOTIEPOINTS),
                6,
                SimpleTagType::Double.as_i32(),
                tie.as_mut_ptr().cast(),
            );
        }
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_gt = unsafe { (c.gtif_new_simple_tags)(c_st) };
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            (c.gtif_key_set_short)(
                c_gt,
                1025,
                TagType::Short.as_u16() as c_int,
                1,
                c_int::from(rtype),
            );
            (c.gtif_write_keys)(c_gt);
        }

        let mut r_st = SimpleTags::create();
        r_st.set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &scale)
            .unwrap();
        r_st.set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &tie).unwrap();
        let mut r_gt = GeoTiff::new(r_st).unwrap();
        r_gt.key_set_short(1025, rtype).unwrap();
        r_gt.write_keys().unwrap();

        for (ix, iy) in [(0.0, 0.0), (5.5, 3.25), (-2.0, 100.0)] {
            let (mut cx, mut cy) = (ix, iy);
            assert_eq!(
                // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
                unsafe { (c.gtif_image_to_pcs)(c_gt, &raw mut cx, &raw mut cy) },
                1
            );
            let (rx, ry) = image_to_pcs(r_gt.host_mut(), ix, iy).unwrap();
            assert!((rx - cx).abs() < 1e-9);
            assert!((ry - cy).abs() < 1e-9);

            let (mut cix, mut ciy) = (cx, cy);
            assert_eq!(
                // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
                unsafe { (c.gtif_pcs_to_image)(c_gt, &raw mut cix, &raw mut ciy) },
                1
            );
            let (rix, riy) = pcs_to_image(r_gt.host_mut(), rx, ry).unwrap();
            assert!((rix - cix).abs() < 1e-9);
            assert!((riy - ciy).abs() < 1e-9);
        }

        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            (c.gtif_free)(c_gt);
            (c.st_destroy)(c_st);
        }
    }

    // 2. ModelTransformationTag (2D affine with m[10]=0 AND 3D affine with Z-coupling) + precedence over scale/tie
    let matrices = [
        [
            2.0, 0.5, 0.0, 100.0, //
            -0.25, -3.0, 0.0, 500.0, //
            0.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
        [
            2.0, 1.0, 5.0, 100.0, //
            -1.0, 3.0, 7.0, 200.0, //
            0.0, 0.0, 4.0, 50.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
    ];
    for mut m in matrices {
        let mut scale = [999.0f64, 999.0, 0.0];
        let mut tie = [0.0f64; 6];
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_st = unsafe { (c.st_create)() };
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOPIXELSCALE),
                3,
                SimpleTagType::Double.as_i32(),
                scale.as_mut_ptr().cast(),
            );
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOTIEPOINTS),
                6,
                SimpleTagType::Double.as_i32(),
                tie.as_mut_ptr().cast(),
            );
            (c.st_set_key)(
                c_st,
                c_int::from(tags::TIFFTAG_GEOTRANSMATRIX),
                16,
                SimpleTagType::Double.as_i32(),
                m.as_mut_ptr().cast(),
            );
        }
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let c_gt = unsafe { (c.gtif_new_simple_tags)(c_st) };

        let mut r_st = SimpleTags::create();
        r_st.set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &scale)
            .unwrap();
        r_st.set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &tie).unwrap();
        r_st.set_doubles(tags::TIFFTAG_GEOTRANSMATRIX, &m).unwrap();

        let (mut cx, mut cy) = (4.0, 10.0);
        assert_eq!(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { (c.gtif_image_to_pcs)(c_gt, &raw mut cx, &raw mut cy) },
            1
        );
        let (rx, ry) = image_to_pcs(&mut r_st, 4.0, 10.0).unwrap();
        assert!((rx - cx).abs() < 1e-9);
        assert!((ry - cy).abs() < 1e-9);

        let (mut cix, mut ciy) = (cx, cy);
        assert_eq!(
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe { (c.gtif_pcs_to_image)(c_gt, &raw mut cix, &raw mut ciy) },
            1
        );
        let (rix, riy) = pcs_to_image(&mut r_st, rx, ry).unwrap();
        assert!((rix - cix).abs() < 1e-9);
        assert!((riy - ciy).abs() < 1e-9);

        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe {
            (c.gtif_free)(c_gt);
            (c.st_destroy)(c_st);
        }
    }

    // 3. Safe handling vs documented upstream C libgeotiff bugs:
    // (a) Zero scale: C returns 1 with NaN; Rust rejects with Err(SingularMatrix)
    let mut z_scale = [0.0f64, 10.0, 0.0];
    let mut z_tie = [0.0f64, 0.0, 0.0, 100.0, 200.0, 0.0];
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    let c_st = unsafe { (c.st_create)() };
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    unsafe {
        (c.st_set_key)(
            c_st,
            c_int::from(tags::TIFFTAG_GEOPIXELSCALE),
            3,
            SimpleTagType::Double.as_i32(),
            z_scale.as_mut_ptr().cast(),
        );
        (c.st_set_key)(
            c_st,
            c_int::from(tags::TIFFTAG_GEOTIEPOINTS),
            6,
            SimpleTagType::Double.as_i32(),
            z_tie.as_mut_ptr().cast(),
        );
    }
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    let c_gt = unsafe { (c.gtif_new_simple_tags)(c_st) };
    let (mut cx, mut cy) = (100.0, 200.0);
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    let c_ok = unsafe { (c.gtif_pcs_to_image)(c_gt, &raw mut cx, &raw mut cy) };
    assert_eq!(c_ok, 1);
    assert!(
        cx.is_nan(),
        "upstream libgeotiff silently returns NaN on zero scale"
    );
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    unsafe {
        (c.gtif_free)(c_gt);
        (c.st_destroy)(c_st);
    }

    let mut r_st = SimpleTags::create();
    r_st.set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &z_scale)
        .unwrap();
    r_st.set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &z_tie)
        .unwrap();
    assert!(matches!(
        pcs_to_image(&mut r_st, 100.0, 200.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));

    // (b) Multi-tiepoint (>= 3 GCPs without ModelPixelScaleTag):
    // Upstream C libgeotiff returns 0; Rust implements GeoTIFF spec affine least-squares.
    let mut ties = [
        0.0, 0.0, 0.0, 100.0, 200.0, 0.0, //
        10.0, 0.0, 0.0, 120.0, 205.0, 0.0, //
        0.0, 10.0, 0.0, 110.0, 170.0, 0.0, //
        10.0, 10.0, 0.0, 130.0, 175.0, 0.0,
    ];
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    let c_st2 = unsafe { (c.st_create)() };
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    unsafe {
        (c.st_set_key)(
            c_st2,
            c_int::from(tags::TIFFTAG_GEOTIEPOINTS),
            24,
            SimpleTagType::Double.as_i32(),
            ties.as_mut_ptr().cast(),
        );
    }
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    let c_gt2 = unsafe { (c.gtif_new_simple_tags)(c_st2) };
    let (mut mx, mut my) = (3.0, 4.0);
    assert_eq!(
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        unsafe { (c.gtif_image_to_pcs)(c_gt2, &raw mut mx, &raw mut my) },
        0
    );
    // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
    unsafe {
        (c.gtif_free)(c_gt2);
        (c.st_destroy)(c_st2);
    }

    let mut r_st2 = SimpleTags::create();
    r_st2
        .set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &ties)
        .unwrap();
    let (rx, ry) = image_to_pcs(&mut r_st2, 3.0, 4.0).unwrap();
    assert!((rx - 110.0).abs() < 1e-10);
    assert!((ry - 189.5).abs() < 1e-10);
    let (rix, riy) = pcs_to_image(&mut r_st2, rx, ry).unwrap();
    assert!((rix - 3.0).abs() < 1e-10);
    assert!((riy - 4.0).abs() < 1e-10);
}

#[test]
fn parity_long_empty_pipe_ascii_and_affine_matrices() {
    let c = CGeoTiff::open();

    // 1. Long ASCII (1500 & 5000 chars), empty ASCII "", and KeyEntry.count spanning "|\0"
    for len in [1500usize, 5000] {
        let citation = "Z".repeat(len);
        let cit_c = CString::new(citation.as_str()).unwrap();
        // SAFETY: Valid C handles and NUL-terminated CString.
        let c_st = unsafe { (c.st_create)() };
        // SAFETY: Valid C handles and out-pointers.
        let c_34735 = unsafe {
            let c_gt = (c.gtif_new_simple_tags)(c_st);
            assert_eq!(
                (c.gtif_key_set_ptr)(c_gt, 1026, 5, 0, cit_c.as_ptr().cast()),
                1
            );
            assert_eq!((c.gtif_write_keys)(c_gt), 1);
            let mut sz = 0i32;
            let mut tt = 0i32;
            let cnt = (c.gtif_key_info)(c_gt, 1026, &raw mut sz, &raw mut tt);
            assert_eq!(cnt, i32::try_from(len + 1).unwrap());
            let s = c
                .st_get_shorts(c_st, tags::TIFFTAG_GEOKEYDIRECTORY)
                .unwrap();
            let a = c.st_get_ascii(c_st, tags::TIFFTAG_GEOASCIIPARAMS).unwrap();
            (c.gtif_free)(c_gt);
            (c.st_destroy)(c_st);
            (s, a)
        };

        let mut r_st = SimpleTags::create();
        let mut r_gt = GeoTiff::new(&mut r_st).unwrap();
        r_gt.key_set_ascii(1026, &citation).unwrap();
        r_gt.write_keys().unwrap();
        assert_eq!(r_gt.key_info(1026).unwrap().count, len + 1);
        drop(r_gt);
        assert_eq!(
            r_st.get_key(tags::TIFFTAG_GEOKEYDIRECTORY),
            Some(&SimpleTagValue::Short(c_34735.0.clone()))
        );
        assert_eq!(
            r_st.get_key(tags::TIFFTAG_GEOASCIIPARAMS),
            Some(&SimpleTagValue::Ascii(c_34735.1.clone()))
        );
        let mut r_reopen = GeoTiff::new(r_st).unwrap();
        assert_eq!(r_reopen.key_get_ascii(1026).unwrap(), citation);
    }

    // Empty ASCII + count including "|\0"
    let mut r_empty_st = SimpleTags::create();
    r_empty_st
        .set_shorts(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            &[1, 1, 0, 1, 1026, 34737, 7, 0],
        )
        .unwrap();
    r_empty_st
        .set_ascii_bytes(tags::TIFFTAG_GEOASCIIPARAMS, b"WGS84|\0")
        .unwrap();
    let mut r_pn = GeoTiff::new(r_empty_st).unwrap();
    assert_eq!(r_pn.key_get_ascii(1026).unwrap(), "WGS84");
    r_pn.key_set_ascii(1026, "").unwrap();
    assert_eq!(
        r_pn.key_get(1026, 0, 1).unwrap(),
        GeoKeyValue::Ascii(vec![])
    );

    // 2. 2D ModelTransformationTag parity: zero-filled row 4, non-zero m[12], UTM 1m, WebMercator 1m, WGS84 1e-4
    let matrix_cases: &[([f64; 16], f64, f64)] = &[
        (
            [
                10.0, 0.0, 0.0, 100.0, //
                0.0, -2.0, 0.0, 200.0, //
                0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0,
            ],
            1.0,
            6.0,
        ),
        (
            [
                10.0, 0.0, 0.0, 100.0, //
                0.0, -2.0, 0.0, 200.0, //
                0.0, 0.0, 0.0, 0.0, //
                0.01, 0.0, 0.0, 1.0,
            ],
            2.0,
            20.0,
        ),
        (
            [
                1.0,
                0.0,
                0.0,
                500_000.0, //
                0.0,
                -1.0,
                0.0,
                4_500_000.0, //
                0.0,
                0.0,
                0.0,
                0.0, //
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            10.0,
            20.0,
        ),
        (
            [
                1.0,
                0.0,
                0.0,
                -13_600_000.0, //
                0.0,
                -1.0,
                0.0,
                4_500_000.0, //
                0.0,
                0.0,
                0.0,
                0.0, //
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            10.0,
            20.0,
        ),
        (
            [
                1.0e-4, 0.0, 0.0, -122.4, //
                0.0, -1.0e-4, 0.0, 37.7, //
                0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
            10.0,
            20.0,
        ),
    ];

    for &(mut m, ix, iy) in matrix_cases {
        // SAFETY: Valid C handles and out-pointers.
        let (cx, cy, cix, ciy) = unsafe {
            let c_st = (c.st_create)();
            assert_eq!(
                (c.st_set_key)(
                    c_st,
                    c_int::from(tags::TIFFTAG_GEOTRANSMATRIX),
                    16,
                    SimpleTagType::Double.as_i32(),
                    m.as_mut_ptr().cast(),
                ),
                1
            );
            let c_gt = (c.gtif_new_simple_tags)(c_st);
            let (mut x, mut y) = (ix, iy);
            assert_eq!((c.gtif_image_to_pcs)(c_gt, &raw mut x, &raw mut y), 1);
            let (mut bx, mut by) = (x, y);
            assert_eq!((c.gtif_pcs_to_image)(c_gt, &raw mut bx, &raw mut by), 1);
            (c.gtif_free)(c_gt);
            (c.st_destroy)(c_st);
            (x, y, bx, by)
        };
        let mut r_st = SimpleTags::create();
        r_st.set_doubles(tags::TIFFTAG_GEOTRANSMATRIX, &m).unwrap();
        let (rx, ry) = image_to_pcs(&mut r_st, ix, iy).unwrap();
        let (rbx, rby) = pcs_to_image(&mut r_st, rx, ry).unwrap();
        assert!((rx - cx).abs() < 1e-9 && (ry - cy).abs() < 1e-9);
        assert!((rbx - cix).abs() < 1e-8 && (rby - ciy).abs() < 1e-8);
    }
}
