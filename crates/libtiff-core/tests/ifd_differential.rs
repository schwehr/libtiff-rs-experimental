// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential verification against `/usr/lib/x86_64-linux-gnu/libtiff.so.6` using
//! `diff_harness::DynLibrary`.

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::DynLibrary;
use libtiff_core::common::OpenOptions;
use libtiff_core::ifd::{
    ContainerFormat, Ifd, IfdFile, IfdNodeSpec, IfdReadOptions, MemIo, StrileKind, TagValue,
    read_ifd_at, read_ifd_tree, tag, write_ifd_tree,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_tiff_path(name: &str) -> std::path::PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join("libtiff_core_ifd_diff_tmp");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{name}_{pid}_{id}.tif"))
}

struct TempFileGuard(std::path::PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct LibTiffC {
    _lib: DynLibrary,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    open: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    close: unsafe extern "C" fn(*mut c_void),
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_field: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    get_field: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_directory: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    checkpoint_directory: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    rewrite_directory: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    create_directory: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    create_exif_directory: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    create_gps_directory: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_custom_directory: unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_exif_directory: unsafe extern "C" fn(*mut c_void, u64) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_gps_directory: unsafe extern "C" fn(*mut c_void, u64) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_directory: unsafe extern "C" fn(*mut c_void, u32) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    set_sub_directory: unsafe extern "C" fn(*mut c_void, u64) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    number_of_directories: unsafe extern "C" fn(*mut c_void) -> u32,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    current_dir_offset: unsafe extern "C" fn(*mut c_void) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    unlink_directory: unsafe extern "C" fn(*mut c_void, u32) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    defer_strile: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    force_strile: unsafe extern "C" fn(*mut c_void) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_check: unsafe extern "C" fn(*mut c_void, c_int, *const c_char) -> c_int,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    write_encoded_tile: unsafe extern "C" fn(*mut c_void, u32, *const c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    read_encoded_tile: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    get_strile_offset: unsafe extern "C" fn(*mut c_void, u32) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    get_strile_byte_count: unsafe extern "C" fn(*mut c_void, u32) -> u64,
    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
    is_bigtiff: unsafe extern "C" fn(*mut c_void) -> c_int,
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn silent_handler(_module: *const c_char, _fmt: *const c_char, _ap: *mut c_void) {
}

impl LibTiffC {
    fn load() -> Self {
        let lib = DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libtiff.so.6"])
            .expect("system libtiff.so.6 must be installed");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let set_err: unsafe extern "C" fn(
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                Option<unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void)>,
            ) -> *mut c_void = *lib.symbol("TIFFSetErrorHandler").unwrap();
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            let set_warn: unsafe extern "C" fn(
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                Option<unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void)>,
            ) -> *mut c_void = *lib.symbol("TIFFSetWarningHandler").unwrap();
            let _ = set_err(Some(silent_handler));
            let _ = set_warn(Some(silent_handler));

            Self {
                open: *lib.symbol("TIFFOpen").unwrap(),
                close: *lib.symbol("TIFFClose").unwrap(),
                set_field: *lib.symbol("TIFFSetField").unwrap(),
                get_field: *lib.symbol("TIFFGetField").unwrap(),
                write_directory: *lib.symbol("TIFFWriteDirectory").unwrap(),
                checkpoint_directory: *lib.symbol("TIFFCheckpointDirectory").unwrap(),
                rewrite_directory: *lib.symbol("TIFFRewriteDirectory").unwrap(),
                create_directory: *lib.symbol("TIFFCreateDirectory").unwrap(),
                create_exif_directory: *lib.symbol("TIFFCreateEXIFDirectory").unwrap(),
                create_gps_directory: *lib.symbol("TIFFCreateGPSDirectory").unwrap(),
                write_custom_directory: *lib.symbol("TIFFWriteCustomDirectory").unwrap(),
                read_exif_directory: *lib.symbol("TIFFReadEXIFDirectory").unwrap(),
                read_gps_directory: *lib.symbol("TIFFReadGPSDirectory").unwrap(),
                set_directory: *lib.symbol("TIFFSetDirectory").unwrap(),
                set_sub_directory: *lib.symbol("TIFFSetSubDirectory").unwrap(),
                number_of_directories: *lib.symbol("TIFFNumberOfDirectories").unwrap(),
                current_dir_offset: *lib.symbol("TIFFCurrentDirOffset").unwrap(),
                unlink_directory: *lib.symbol("TIFFUnlinkDirectory").unwrap(),
                defer_strile: *lib.symbol("TIFFDeferStrileArrayWriting").unwrap(),
                force_strile: *lib.symbol("TIFFForceStrileArrayWriting").unwrap(),
                write_check: *lib.symbol("TIFFWriteCheck").unwrap(),
                write_encoded_strip: *lib.symbol("TIFFWriteEncodedStrip").unwrap(),
                read_encoded_strip: *lib.symbol("TIFFReadEncodedStrip").unwrap(),
                write_encoded_tile: *lib.symbol("TIFFWriteEncodedTile").unwrap(),
                read_encoded_tile: *lib.symbol("TIFFReadEncodedTile").unwrap(),
                get_strile_offset: *lib.symbol("TIFFGetStrileOffset").unwrap(),
                get_strile_byte_count: *lib.symbol("TIFFGetStrileByteCount").unwrap(),
                is_bigtiff: *lib.symbol("TIFFIsBigTIFF").unwrap(),
                _lib: lib,
            }
        }
    }

    fn open_path(&self, path: &Path, mode: &str) -> *mut c_void {
        let cp = CString::new(path.to_str().unwrap()).unwrap();
        let cm = CString::new(mode).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let h = unsafe { (self.open)(cp.as_ptr(), cm.as_ptr()) };
        assert!(
            !h.is_null(),
            "TIFFOpen({}, {mode:?}) returned NULL",
            path.display()
        );
        h
    }
}

fn write_c_minimal_tags(c: &LibTiffC, tif: *mut c_void, w: u32, h: u32) {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        assert_eq!((c.set_field)(tif, 256, w), 1);
        assert_eq!((c.set_field)(tif, 257, h), 1);
        assert_eq!((c.set_field)(tif, 258, 8 as c_uint), 1);
        assert_eq!((c.set_field)(tif, 259, 1 as c_uint), 1);
        assert_eq!((c.set_field)(tif, 262, 1 as c_uint), 1);
        assert_eq!((c.set_field)(tif, 277, 1 as c_uint), 1);
        assert_eq!((c.set_field)(tif, 278, h), 1);
    }
}

#[test]
fn diff_multipage_classic_and_bigtiff_inline_out_of_line_boundaries() {
    let c = LibTiffC::load();

    // 1. C writes Classic LE/BE and BigTIFF LE/BE with exact 4 vs 5 & 8 vs 9 byte ASCII boundaries -> Rust verifies
    let configs = [
        ("wl", ContainerFormat::classic_le(), "abc", "abcd"),
        ("wb", ContainerFormat::classic_be(), "abc", "abcd"),
        ("w8l", ContainerFormat::bigtiff_le(), "abcdefg", "abcdefgh"),
        ("w8b", ContainerFormat::bigtiff_be(), "abcdefg", "abcdefgh"),
    ];
    for (mode, expected_fmt, inline_str, outline_str) in configs {
        let path = temp_tiff_path("bounds");
        let _guard = TempFileGuard(path.clone());
        let tif = c.open_path(&path, mode);

        // Page 0: inline ASCII (4B Classic / 8B BigTIFF)
        write_c_minimal_tags(&c, tif, 4, 1);
        let c_in = CString::new(inline_str).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            assert_eq!((c.set_field)(tif, 270, c_in.as_ptr()), 1);
            assert_eq!(
                (c.write_encoded_strip)(tif, 0, [1u8, 2, 3, 4].as_ptr().cast(), 4),
                4
            );
            assert_eq!((c.write_directory)(tif), 1);
        }

        // Page 1: out-of-line ASCII (5B Classic / 9B BigTIFF) + multi-string InkNames (333)
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            assert_eq!((c.set_field)(tif, 256, 6u32), 1);
            assert_eq!((c.set_field)(tif, 257, 1u32), 1);
            assert_eq!((c.set_field)(tif, 258, 8 as c_uint), 1);
            assert_eq!((c.set_field)(tif, 259, 1 as c_uint), 1);
            assert_eq!((c.set_field)(tif, 262, 5 as c_uint), 1); // Separated
            assert_eq!((c.set_field)(tif, 277, 2 as c_uint), 1); // 2 samples
            assert_eq!((c.set_field)(tif, 278, 1u32), 1);
            assert_eq!((c.set_field)(tif, 332, 2 as c_uint), 1); // NumberOfInks = 2
            let c_out = CString::new(outline_str).unwrap();
            let inks = b"Cyan\0Magenta\0";
            assert_eq!((c.set_field)(tif, 270, c_out.as_ptr()), 1);
            assert_eq!(
                (c.set_field)(tif, 333, u32::try_from(inks.len()).unwrap(), inks.as_ptr()),
                1
            );
            assert_eq!(
                (c.write_encoded_strip)(tif, 0, [5u8; 12].as_ptr().cast(), 12),
                12
            );
            assert_eq!((c.write_directory)(tif), 1);
            (c.close)(tif);
        }

        let raw = std::fs::read(&path).unwrap();
        let mut rust_file = IfdFile::open(
            MemIo::read_only(raw),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(rust_file.format(), expected_fmt);
        assert_eq!(rust_file.number_of_directories().unwrap(), 2);

        let dir0_off = rust_file.current_dir_offset();
        let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());
        let p0 = read_ifd_at(
            rust_file.io(),
            expected_fmt,
            dir0_off,
            &tracker,
            &IfdReadOptions::default(),
        )
        .unwrap();
        let e0 = p0.raw_entries.iter().find(|r| r.tag == 270).unwrap();
        assert_eq!(
            e0.value_offset, None,
            "mode {mode} expected inline for {inline_str:?}"
        );
        assert_eq!(
            p0.ifd.get(270).unwrap().as_ascii_str().unwrap().unwrap(),
            inline_str
        );

        assert!(rust_file.set_directory(1).unwrap());
        let dir1_off = rust_file.current_dir_offset();
        let p1 = read_ifd_at(
            rust_file.io(),
            expected_fmt,
            dir1_off,
            &tracker,
            &IfdReadOptions::default(),
        )
        .unwrap();
        let e1 = p1.raw_entries.iter().find(|r| r.tag == 270).unwrap();
        assert!(
            e1.value_offset.is_some(),
            "mode {mode} expected out-of-line for {outline_str:?}"
        );
        assert_eq!(
            p1.ifd.get(270).unwrap().as_ascii_str().unwrap().unwrap(),
            outline_str
        );
        assert_eq!(
            p1.ifd.get(333).unwrap().as_ascii_strs().unwrap().unwrap(),
            vec!["Cyan", "Magenta"]
        );
    }

    // 2. Rust writes Classic BE & BigTIFF BE with 4/5 & 8/9 byte boundaries -> C libtiff reads & verifies
    for (fmt, s_in, s_out) in [
        (ContainerFormat::classic_be(), "abc", "abcd"),
        (ContainerFormat::bigtiff_be(), "abcdefg", "abcdefgh"),
    ] {
        let path = temp_tiff_path("rust_to_c");
        let _guard = TempFileGuard(path.clone());
        let mut rf = IfdFile::create(MemIo::new(), fmt, &OpenOptions::default()).unwrap();
        // Page 0 (inline)
        rf.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![2]))
            .unwrap();
        rf.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![1]))
            .unwrap();
        rf.set_tag(tag::BITS_PER_SAMPLE, TagValue::Short(vec![8]))
            .unwrap();
        rf.set_tag(tag::COMPRESSION, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::PHOTOMETRIC_INTERPRETATION, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::ROWS_PER_STRIP, TagValue::Long(vec![1]))
            .unwrap();
        rf.set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii(s_in).unwrap())
            .unwrap();
        rf.defer_strile_array_writing(StrileKind::Strips, 1)
            .unwrap();
        let _ = rf.write_directory().unwrap();

        // Page 1 (out-of-line)
        rf.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![3]))
            .unwrap();
        rf.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![1]))
            .unwrap();
        rf.set_tag(tag::BITS_PER_SAMPLE, TagValue::Short(vec![8]))
            .unwrap();
        rf.set_tag(tag::COMPRESSION, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::PHOTOMETRIC_INTERPRETATION, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::ROWS_PER_STRIP, TagValue::Long(vec![1]))
            .unwrap();
        rf.set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii(s_out).unwrap())
            .unwrap();
        rf.defer_strile_array_writing(StrileKind::Strips, 1)
            .unwrap();
        let _ = rf.write_directory().unwrap();

        rf.set_directory(0).unwrap();
        rf.write_strile_payload(0, &[11, 22]).unwrap();
        rf.force_strile_array_writing().unwrap();

        rf.set_directory(1).unwrap();
        rf.write_strile_payload(0, &[33, 44, 55]).unwrap();
        rf.force_strile_array_writing().unwrap();

        std::fs::write(&path, rf.into_io().into_vec()).unwrap();

        let tif = c.open_path(&path, "r");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            assert_eq!((c.is_bigtiff)(tif), c_int::from(fmt.is_bigtiff()));
            assert_eq!((c.number_of_directories)(tif), 2);
            let mut ptr: *const c_char = core::ptr::null();
            assert_eq!((c.get_field)(tif, 270, &raw mut ptr), 1);
            assert_eq!(CStr::from_ptr(ptr).to_str().unwrap(), s_in);
            let mut buf0 = [0u8; 2];
            assert_eq!(
                (c.read_encoded_strip)(tif, 0, buf0.as_mut_ptr().cast(), 2),
                2
            );
            assert_eq!(buf0, [11, 22]);

            assert_eq!((c.set_directory)(tif, 1), 1);
            ptr = core::ptr::null();
            assert_eq!((c.get_field)(tif, 270, &raw mut ptr), 1);
            assert_eq!(CStr::from_ptr(ptr).to_str().unwrap(), s_out);
            let mut buf1 = [0u8; 3];
            assert_eq!(
                (c.read_encoded_strip)(tif, 0, buf1.as_mut_ptr().cast(), 3),
                3
            );
            assert_eq!(buf1, [33, 44, 55]);
            (c.close)(tif);
        }
    }
}

#[test]
fn diff_subifds_exif_gps_and_nested_tree() {
    let c = LibTiffC::load();

    // 1. C writes Main + SubIFD + EXIF + GPS -> Rust parses full tree & navigates
    let path_c = temp_tiff_path("c_subifds");
    let _guard_c = TempFileGuard(path_c.clone());
    let tif = c.open_path(&path_c, "w");
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        // Write EXIF IFD
        assert_eq!((c.create_exif_directory)(tif), 0);
        assert_eq!((c.set_field)(tif, 36864, b"0231".as_ptr()), 1); // ExifVersion (4B UNDEFINED)
        let mut exif_off = 0u64;
        assert_eq!((c.write_custom_directory)(tif, &raw mut exif_off), 1);

        // Write GPS IFD
        assert_eq!((c.create_gps_directory)(tif), 0);
        let lat_ref = CString::new("N").unwrap();
        assert_eq!((c.set_field)(tif, 1, lat_ref.as_ptr()), 1); // GPSLatitudeRef
        let mut gps_off = 0u64;
        assert_eq!((c.write_custom_directory)(tif, &raw mut gps_off), 1);

        // Create Main Dir with SubIFDs (count = 1 placeholder, then write SubIFD after or SubIFD first)
        assert_eq!((c.create_directory)(tif), 0);
        write_c_minimal_tags(&c, tif, 4, 1);
        let sub_placeholder = [0u64; 1];
        assert_eq!(
            (c.set_field)(tif, 330, 1 as c_uint, sub_placeholder.as_ptr()),
            1
        );
        assert_eq!((c.set_field)(tif, 34665, exif_off), 1);
        assert_eq!((c.set_field)(tif, 34853, gps_off), 1);
        assert_eq!(
            (c.write_encoded_strip)(tif, 0, [9u8; 4].as_ptr().cast(), 4),
            4
        );
        assert_eq!((c.write_directory)(tif), 1);

        // Write SubIFD child directory
        write_c_minimal_tags(&c, tif, 2, 1);
        assert_eq!(
            (c.write_encoded_strip)(tif, 0, [7u8; 2].as_ptr().cast(), 2),
            2
        );
        assert_eq!((c.write_directory)(tif), 1);
        (c.close)(tif);
    }

    let raw_c = std::fs::read(&path_c).unwrap();
    let mut rf = IfdFile::open(
        MemIo::read_only(raw_c),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    let tree = rf.read_full_tree().unwrap();
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].sub_ifds.len(), 1);
    assert_eq!(
        tree[0].sub_ifds[0]
            .ifd
            .get(256)
            .and_then(TagValue::as_u64_vec),
        Some(vec![2])
    );
    assert!(tree[0].exif_ifd.is_some());
    assert!(tree[0].gps_ifd.is_some());
    assert!(rf.read_sub_ifd(0).unwrap());
    assert_eq!(
        rf.current_ifd()
            .unwrap()
            .get(256)
            .and_then(TagValue::as_u64_vec),
        Some(vec![2])
    );
    assert!(rf.set_directory(0).unwrap());
    assert!(rf.read_exif_directory().unwrap());
    assert!(rf.set_directory(0).unwrap());
    assert!(rf.read_gps_directory().unwrap());

    // 2. Rust writes BigTIFF nested SubIFD + EXIF + GPS tree -> C reads & verifies
    let path_r = temp_tiff_path("r_subifds");
    let _guard_r = TempFileGuard(path_r.clone());
    let mut main_ifd = Ifd::new();
    main_ifd.set(tag::IMAGE_WIDTH, TagValue::Long(vec![16]));
    main_ifd.set(tag::IMAGE_LENGTH, TagValue::Long(vec![1]));
    main_ifd.set(tag::BITS_PER_SAMPLE, TagValue::Short(vec![8]));
    main_ifd.set(tag::COMPRESSION, TagValue::Short(vec![1]));
    main_ifd.set(tag::PHOTOMETRIC_INTERPRETATION, TagValue::Short(vec![1]));
    main_ifd.set(tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![1]));
    main_ifd.set(tag::ROWS_PER_STRIP, TagValue::Long(vec![1]));
    main_ifd.set(tag::STRIP_OFFSETS, TagValue::Long8(vec![16]));
    main_ifd.set(tag::STRIP_BYTE_COUNTS, TagValue::Long8(vec![1]));

    let mut sub_ifd = main_ifd.clone();
    sub_ifd.set(tag::IMAGE_WIDTH, TagValue::Long(vec![8]));

    let mut exif_ifd = Ifd::new();
    exif_ifd.set(36864, TagValue::Undefined(b"0231".to_vec()));

    let mut gps_ifd = Ifd::new();
    gps_ifd.set(1, TagValue::ascii("S").unwrap());

    let spec = IfdNodeSpec {
        ifd: main_ifd,
        sub_ifds: vec![IfdNodeSpec {
            ifd: sub_ifd,
            ..IfdNodeSpec::default()
        }],
        exif_ifd: Some(Box::new(IfdNodeSpec {
            ifd: exif_ifd,
            ..IfdNodeSpec::default()
        })),
        gps_ifd: Some(Box::new(IfdNodeSpec {
            ifd: gps_ifd,
            ..IfdNodeSpec::default()
        })),
        interop_ifd: None,
    };
    let mut mem = MemIo::new();
    let offs = write_ifd_tree(&mut mem, ContainerFormat::bigtiff_le(), &[spec]).unwrap();
    let raw_r = mem.into_vec();
    let parsed_tree = read_ifd_tree(
        &MemIo::read_only(raw_r.clone()),
        ContainerFormat::bigtiff_le(),
        offs[0],
        &libtiff_core::common::AllocTracker::new(&OpenOptions::default()),
        &IfdReadOptions::default(),
    )
    .unwrap();
    let sub_off = parsed_tree[0].sub_ifds[0].offset;
    let exif_off_r = parsed_tree[0].exif_ifd.as_ref().unwrap().offset;
    let gps_off_r = parsed_tree[0].gps_ifd.as_ref().unwrap().offset;

    std::fs::write(&path_r, raw_r).unwrap();
    let tif_r = c.open_path(&path_r, "r");
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        let mut cnt = 0u16;
        let mut ptr: *const u64 = core::ptr::null();
        assert_eq!((c.get_field)(tif_r, 330, &raw mut cnt, &raw mut ptr), 1);
        assert_eq!(cnt, 1);
        assert_eq!(*ptr, sub_off);
        assert_eq!((c.set_sub_directory)(tif_r, sub_off), 1);
        let mut w = 0u32;
        assert_eq!((c.get_field)(tif_r, 256, &raw mut w), 1);
        assert_eq!(w, 8);
        assert_eq!((c.set_directory)(tif_r, 0), 1);
        assert_eq!((c.read_exif_directory)(tif_r, exif_off_r), 1);
        assert_eq!((c.set_directory)(tif_r, 0), 1);
        assert_eq!((c.read_gps_directory)(tif_r, gps_off_r), 1);
        (c.close)(tif_r);
    }
}

#[test]
fn diff_checkpoint_rewrite_unlink_and_defer_strile_cog() {
    let c = LibTiffC::load();

    // 1. Rust performs checkpoint, rewrite, unlink -> C reads resulting multi-page TIFF
    let path_mut = temp_tiff_path("rust_mut");
    let _guard_mut = TempFileGuard(path_mut.clone());
    let mut rf = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    for width in [11u32, 22, 33] {
        rf.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![width]))
            .unwrap();
        rf.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![1]))
            .unwrap();
        rf.set_tag(tag::BITS_PER_SAMPLE, TagValue::Short(vec![8]))
            .unwrap();
        rf.set_tag(tag::COMPRESSION, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::PHOTOMETRIC_INTERPRETATION, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![1]))
            .unwrap();
        rf.set_tag(tag::ROWS_PER_STRIP, TagValue::Long(vec![1]))
            .unwrap();
        rf.set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii("init").unwrap())
            .unwrap();
        rf.defer_strile_array_writing(StrileKind::Strips, 1)
            .unwrap();
        let _ = rf.checkpoint_directory().unwrap();
        rf.write_strile_payload(0, &vec![u8::try_from(width).unwrap(); width as usize])
            .unwrap();
        rf.force_strile_array_writing().unwrap();
        let _ = rf.write_directory().unwrap();
    }
    // Rewrite directory 0 with a longer description
    assert!(rf.set_directory(0).unwrap());
    rf.set_tag(
        tag::IMAGE_DESCRIPTION,
        TagValue::ascii("rewritten_first_page").unwrap(),
    )
    .unwrap();
    let _ = rf.rewrite_directory().unwrap();
    // Unlink middle directory (index 1, width 22) via 1-based C compat (2)
    rf.unlink_directory_one_based(2).unwrap();
    std::fs::write(&path_mut, rf.into_io().into_vec()).unwrap();

    let tif = c.open_path(&path_mut, "r");
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        assert_eq!((c.number_of_directories)(tif), 2);
        let mut w = 0u32;
        assert_eq!((c.get_field)(tif, 256, &raw mut w), 1);
        assert_eq!(w, 11);
        assert_eq!((c.set_directory)(tif, 1), 1);
        assert_eq!((c.get_field)(tif, 256, &raw mut w), 1);
        assert_eq!(w, 33);
        (c.close)(tif);
    }

    // 2. C performs checkpoint, rewrite, unlink -> Rust verifies exact same directory count & widths
    let path_c_mut = temp_tiff_path("c_mut");
    let _guard_cm = TempFileGuard(path_c_mut.clone());
    let tif = c.open_path(&path_c_mut, "w");
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        for width in [11u32, 22, 33] {
            write_c_minimal_tags(&c, tif, width, 1);
            let w_sz = isize::try_from(width).unwrap();
            assert_eq!(
                (c.write_encoded_strip)(tif, 0, vec![1u8; width as usize].as_ptr().cast(), w_sz),
                w_sz
            );
            assert_eq!((c.checkpoint_directory)(tif), 1);
            assert_eq!((c.write_directory)(tif), 1);
        }
        (c.close)(tif);
    }
    let tif_rw = c.open_path(&path_c_mut, "r+");
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        assert_eq!((c.set_directory)(tif_rw, 0), 1);
        let desc = CString::new("rewritten_by_c").unwrap();
        assert_eq!((c.set_field)(tif_rw, 270, desc.as_ptr()), 1);
        assert_eq!((c.rewrite_directory)(tif_rw), 1);
        assert_eq!((c.unlink_directory)(tif_rw, 0), 0); // 0 is invalid in C
        assert_eq!((c.unlink_directory)(tif_rw, 2), 1); // unlinks 2nd dir (width 22)
        (c.close)(tif_rw);
    }
    let mut rust_check = IfdFile::open(
        MemIo::read_only(std::fs::read(&path_c_mut).unwrap()),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(rust_check.number_of_directories().unwrap(), 2);
    assert_eq!(
        rust_check
            .current_ifd()
            .unwrap()
            .get(256)
            .and_then(TagValue::as_u64_vec),
        Some(vec![11])
    );
    assert!(rust_check.set_directory(1).unwrap());
    assert_eq!(
        rust_check
            .current_ifd()
            .unwrap()
            .get(256)
            .and_then(TagValue::as_u64_vec),
        Some(vec![33])
    );

    // 3. COG deferred strile writing (Tiles + Strips, Classic + BigTIFF): Rust -> C & C -> Rust
    for (fmt, is_tile) in [
        (ContainerFormat::classic_le(), false),
        (ContainerFormat::bigtiff_le(), true),
    ] {
        let path_cog = temp_tiff_path("cog_r2c");
        let _guard_cog = TempFileGuard(path_cog.clone());
        let mut cog = IfdFile::create(MemIo::new(), fmt, &OpenOptions::default()).unwrap();
        cog.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![16]))
            .unwrap();
        cog.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![16]))
            .unwrap();
        cog.set_tag(tag::BITS_PER_SAMPLE, TagValue::Short(vec![8]))
            .unwrap();
        cog.set_tag(tag::COMPRESSION, TagValue::Short(vec![1]))
            .unwrap();
        cog.set_tag(tag::PHOTOMETRIC_INTERPRETATION, TagValue::Short(vec![1]))
            .unwrap();
        cog.set_tag(tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![1]))
            .unwrap();
        if is_tile {
            cog.set_tag(tag::TILE_WIDTH, TagValue::Long(vec![16]))
                .unwrap();
            cog.set_tag(tag::TILE_LENGTH, TagValue::Long(vec![16]))
                .unwrap();
            cog.defer_strile_array_writing(StrileKind::Tiles, 1)
                .unwrap();
        } else {
            cog.set_tag(tag::ROWS_PER_STRIP, TagValue::Long(vec![4]))
                .unwrap();
            cog.defer_strile_array_writing(StrileKind::Strips, 4)
                .unwrap();
        }
        let dir0_off = cog.write_directory().unwrap();

        // Page 1 header before any pixels
        cog.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![8]))
            .unwrap();
        cog.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![8]))
            .unwrap();
        cog.set_tag(tag::BITS_PER_SAMPLE, TagValue::Short(vec![8]))
            .unwrap();
        cog.set_tag(tag::COMPRESSION, TagValue::Short(vec![1]))
            .unwrap();
        cog.set_tag(tag::PHOTOMETRIC_INTERPRETATION, TagValue::Short(vec![1]))
            .unwrap();
        cog.set_tag(tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![1]))
            .unwrap();
        cog.set_tag(tag::ROWS_PER_STRIP, TagValue::Long(vec![8]))
            .unwrap();
        cog.defer_strile_array_writing(StrileKind::Strips, 1)
            .unwrap();
        let dir1_off = cog.write_directory().unwrap();

        // Populate striles in-place (reopening in MemIo to prove cross-handle persistence too)
        let mut cog2 = IfdFile::open(
            cog.into_io(),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        if is_tile {
            cog2.write_strile_payload(0, &[0x42u8; 256]).unwrap();
        } else {
            for s in 0..4usize {
                cog2.write_strile_payload(s, &[0x10 + u8::try_from(s).unwrap(); 64])
                    .unwrap();
            }
        }
        cog2.force_strile_array_writing().unwrap();
        assert_eq!(cog2.current_dir_offset(), dir0_off);

        assert!(cog2.set_directory(1).unwrap());
        cog2.write_strile_payload(0, &[0x77u8; 64]).unwrap();
        cog2.force_strile_array_writing().unwrap();
        assert_eq!(cog2.current_dir_offset(), dir1_off);

        std::fs::write(&path_cog, cog2.into_io().into_vec()).unwrap();
        let ctif = c.open_path(&path_cog, "r");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            assert_eq!((c.current_dir_offset)(ctif), dir0_off);
            let off0 = (c.get_strile_offset)(ctif, 0);
            let bc0 = (c.get_strile_byte_count)(ctif, 0);
            assert!(off0 > dir1_off);
            if is_tile {
                assert_eq!(bc0, 256);
                let mut tbuf = [0u8; 256];
                assert_eq!(
                    (c.read_encoded_tile)(ctif, 0, tbuf.as_mut_ptr().cast(), 256),
                    256
                );
                assert!(tbuf.iter().all(|&b| b == 0x42));
            } else {
                assert_eq!(bc0, 64);
                let mut sbuf = [0u8; 64];
                assert_eq!(
                    (c.read_encoded_strip)(ctif, 2, sbuf.as_mut_ptr().cast(), 64),
                    64
                );
                assert!(sbuf.iter().all(|&b| b == 0x12));
            }
            assert_eq!((c.set_directory)(ctif, 1), 1);
            assert_eq!((c.current_dir_offset)(ctif), dir1_off);
            let mut p1buf = [0u8; 64];
            assert_eq!(
                (c.read_encoded_strip)(ctif, 0, p1buf.as_mut_ptr().cast(), 64),
                64
            );
            assert!(p1buf.iter().all(|&b| b == 0x77));
            (c.close)(ctif);
        }
    }

    // 4. C writes COG with TIFFDeferStrileArrayWriting + TIFFForceStrileArrayWriting -> Rust verifies
    let path_c_cog = temp_tiff_path("cog_c2r");
    let _guard_ccog = TempFileGuard(path_c_cog.clone());
    let ctif = c.open_path(&path_c_cog, "w+");
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        write_c_minimal_tags(&c, ctif, 4, 4);
        assert_eq!((c.set_field)(ctif, 278, 1u32), 1); // 4 strips
        assert_eq!((c.defer_strile)(ctif), 1);
        assert_eq!((c.write_check)(ctif, 0, c"cog".as_ptr()), 1);
        assert_eq!((c.write_directory)(ctif), 1);
        assert_eq!((c.set_directory)(ctif, 0), 1);
        for s in 0..4u32 {
            assert_eq!(
                (c.write_encoded_strip)(ctif, s, [u8::try_from(s).unwrap(); 4].as_ptr().cast(), 4),
                4
            );
        }
        assert_eq!((c.force_strile)(ctif), 1);
        (c.close)(ctif);
    }
    let cog_rust = IfdFile::open(
        MemIo::read_only(std::fs::read(&path_c_cog).unwrap()),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(cog_rust.current_dir_offset(), 8);
    for s in 0..4usize {
        assert_eq!(cog_rust.strile_byte_count(s).unwrap(), 4);
        assert!(cog_rust.strile_offset(s).unwrap() > 8);
    }

    // 4b. C writes tiled COG -> Rust verifies TileOffsets & TileByteCounts
    let path_c_tile_cog = temp_tiff_path("cog_c2r_tile");
    let _guard_ctcog = TempFileGuard(path_c_tile_cog.clone());
    let ctif_t = c.open_path(&path_c_tile_cog, "w+");
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        assert_eq!((c.set_field)(ctif_t, 256, 16u32), 1);
        assert_eq!((c.set_field)(ctif_t, 257, 16u32), 1);
        assert_eq!((c.set_field)(ctif_t, 258, 8 as c_uint), 1);
        assert_eq!((c.set_field)(ctif_t, 259, 1 as c_uint), 1);
        assert_eq!((c.set_field)(ctif_t, 262, 1 as c_uint), 1);
        assert_eq!((c.set_field)(ctif_t, 277, 1 as c_uint), 1);
        assert_eq!((c.set_field)(ctif_t, 322, 16u32), 1);
        assert_eq!((c.set_field)(ctif_t, 323, 16u32), 1);
        assert_eq!((c.defer_strile)(ctif_t), 1);
        assert_eq!((c.write_check)(ctif_t, 1, c"tilecog".as_ptr()), 1);
        assert_eq!((c.write_directory)(ctif_t), 1);
        assert_eq!((c.set_directory)(ctif_t, 0), 1);
        assert_eq!(
            (c.write_encoded_tile)(ctif_t, 0, [0x33u8; 256].as_ptr().cast(), 256),
            256
        );
        assert_eq!((c.force_strile)(ctif_t), 1);
        (c.close)(ctif_t);
    }
    let tile_cog_rust = IfdFile::open(
        MemIo::read_only(std::fs::read(&path_c_tile_cog).unwrap()),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(tile_cog_rust.strile_byte_count(0).unwrap(), 256);
    assert!(tile_cog_rust.strile_offset(0).unwrap() > 8);

    // 5. Duplicate tag KeepFirst parity with C libtiff
    let path_dup = temp_tiff_path("c_dup");
    let _guard_dup = TempFileGuard(path_dup.clone());
    let mut dup_raw = Vec::new();
    dup_raw.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    let data_off = 8u32 + 2 + 12 * 8 + 4;
    dup_raw.extend_from_slice(&8u16.to_le_bytes());
    let push_e = |buf: &mut Vec<u8>, tag_id: u16, dt: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag_id.to_le_bytes());
        buf.extend_from_slice(&dt.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_e(&mut dup_raw, 256, 4, 1, 10);
    push_e(&mut dup_raw, 256, 4, 1, 20);
    push_e(&mut dup_raw, 257, 4, 1, 1);
    push_e(&mut dup_raw, 258, 3, 1, 8);
    push_e(&mut dup_raw, 259, 3, 1, 1);
    push_e(&mut dup_raw, 262, 3, 1, 1);
    push_e(&mut dup_raw, 273, 4, 1, data_off);
    push_e(&mut dup_raw, 279, 4, 1, 1);
    dup_raw.extend_from_slice(&0u32.to_le_bytes());
    dup_raw.push(0xAA);
    std::fs::write(&path_dup, &dup_raw).unwrap();

    let dtif = c.open_path(&path_dup, "r");
    let mut c_w = 0u32;
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        assert_eq!((c.get_field)(dtif, 256, &raw mut c_w), 1);
        (c.close)(dtif);
    }
    let rf_dup = IfdFile::open(
        MemIo::read_only(dup_raw),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(
        rf_dup.current_ifd().unwrap().get(256),
        Some(&TagValue::Long(vec![c_w]))
    );
}
