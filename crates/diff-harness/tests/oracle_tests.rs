// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential tests comparing pure-Rust crates against system `libtiff` and `libgeotiff`.

#![allow(unsafe_code, clippy::cast_possible_truncation)]

use core::ffi::{CStr, c_char};
use std::path::PathBuf;

use diff_harness::{
    BugRegistry, DynError, DynLibrary, KnownDivergence, LibGeoTiffOracle, LibTiffOracle, Symbol,
};
use tiff_simd::SimdLevel;
use tiff_simd::color::{YCbCrTable, ycbcr_to_rgba_row, ycbcr_to_rgba_row_with_table};
use tiff_simd::swab::{bit_rev_table, reverse_bits, swab_triples, swab_u16, swab_u32, swab_u64};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn find_tiffio_header() -> Option<String> {
    let candidates = [
        "/usr/include/x86_64-linux-gnu/tiffio.h",
        "/usr/include/aarch64-linux-gnu/tiffio.h",
        "/usr/include/tiffio.h",
        "/opt/homebrew/include/tiffio.h",
        "/usr/local/include/tiffio.h",
    ];
    if let Some(dir) = std::env::var_os("TIFF_INCLUDE_DIR") {
        let p = PathBuf::from(dir).join("tiffio.h");
        if let Ok(txt) = std::fs::read_to_string(p) {
            return Some(txt);
        }
    }
    candidates
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok())
}

fn open_optional<T>(res: Result<T, DynError>, name: &str) -> Option<T> {
    match res {
        Ok(v) => Some(v),
        Err(err)
            if std::env::var("LIBTIFF_ORACLE_OPTIONAL")
                .is_ok_and(|v| !v.is_empty() && v != "0") =>
        {
            eprintln!("Skipping optional system {name} probe: {err}");
            None
        }
        Err(err) => panic!("system {name} must be installed: {err}"),
    }
}

#[test]
fn test_differential_simd_against_system_libtiff_and_libgeotiff() {
    let Some(tiff) = open_optional(LibTiffOracle::open_system(), "libtiff") else {
        return;
    };
    let ver = tiff.version();
    assert!(ver.contains("LIBTIFF"), "unexpected version: {ver}");
    if std::env::var_os("LIBTIFF_REQUIRE_BASELINE").is_some() {
        assert!(ver.contains("4.7.2"), "expected baseline 4.7.2, got {ver}");
    }
    assert_eq!(tiff.data_width(1), 1);
    assert_eq!(tiff.data_width(12), 8);

    // Compare bit-reversal tables byte-for-byte
    assert_eq!(tiff.bit_rev_table(true), *bit_rev_table(true));
    assert_eq!(tiff.bit_rev_table(false), *bit_rev_table(false));

    for len in [0usize, 1, 17, 65, 131] {
        let mut c_b: Vec<u8> = (0..len).map(|i| (i * 41 + 7) as u8).collect();
        let mut r_b = c_b.clone();
        tiff.reverse_bits(&mut c_b);
        reverse_bits(&mut r_b);
        assert_eq!(c_b, r_b);

        let mut c16: Vec<u16> = (0..len).map(|i| (i as u16).wrapping_mul(0x0107)).collect();
        let mut r16 = c16.clone();
        tiff.swab_short(&mut c16);
        swab_u16(&mut r16);
        assert_eq!(c16, r16);

        let mut c32: Vec<u32> = (0..len)
            .map(|i| (i as u32).wrapping_mul(0x0102_0307))
            .collect();
        let mut r32 = c32.clone();
        tiff.swab_long(&mut c32);
        swab_u32(&mut r32);
        assert_eq!(c32, r32);

        let mut c64: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x0102_0304_0506_070B))
            .collect();
        let mut r64 = c64.clone();
        tiff.swab_long8(&mut c64);
        swab_u64(&mut r64);
        assert_eq!(c64, r64);
    }

    let mut c_tri = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9];
    let mut r_tri = c_tri.clone();
    tiff.swab_triples(&mut c_tri);
    swab_triples(&mut r_tri);
    assert_eq!(c_tri, r_tri);

    // Bit-exact differential comparison of Q16 YCbCr -> RGB against TIFFYCbCrtoRGB across cube grid
    let mut samples = vec![
        (0u8, 2u8, 104u8),
        (0, 7, 145),
        (16, 128, 128),
        (235, 128, 128),
        (128, 200, 90),
    ];
    for y in (0..=255u8).step_by(9) {
        for cb in (0..=255u8).step_by(9) {
            for cr in (0..=255u8).step_by(9) {
                samples.push((y, cb, cr));
            }
        }
    }
    let mut luma = [0.299f32, 0.587, 0.114];
    let mut ref_bw = [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0];
    let c_rgb = tiff
        .ycbcr_to_rgb_batch(&mut luma, &mut ref_bw, &samples)
        .unwrap();
    let flat_in: Vec<u8> = samples
        .iter()
        .flat_map(|&(y, cb, cr)| [y, cb, cr])
        .collect();
    let mut r_rgba = vec![0u8; samples.len() * 4];
    ycbcr_to_rgba_row(&flat_in, &mut r_rgba).unwrap();
    for (idx, exp) in c_rgb.iter().enumerate() {
        let got = [r_rgba[idx * 4], r_rgba[idx * 4 + 1], r_rgba[idx * 4 + 2]];
        assert_eq!(got, *exp, "YCbCr mismatch at sample {:?}", samples[idx]);
    }

    // Default BT.601 + Studio-range BT.709, fractional RBW 127.5, narrow RBW 128.001, out-of-range luma 1.2, lg=0
    let subset: Vec<(u8, u8, u8)> = samples.iter().copied().step_by(97).collect();
    let subset_flat: Vec<u8> = subset.iter().flat_map(|&(y, cb, cr)| [y, cb, cr]).collect();
    for &(mut lu, mut rbw) in &[
        (
            [0.299f32, 0.587, 0.114],
            [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0],
        ),
        (
            [0.2126f32, 0.7152, 0.0722],
            [16.0f32, 235.0, 128.0, 240.0, 128.0, 240.0],
        ),
        (
            [0.299f32, 0.587, 0.114],
            [0.0f32, 255.0, 127.5, 255.0, 127.5, 255.0],
        ),
        (
            [0.299f32, 0.587, 0.114],
            [0.0f32, 255.0, 128.0, 128.001, 128.0, 128.001],
        ),
        (
            [1.2f32, 0.587, 0.114],
            [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0],
        ),
        (
            [0.299f32, 0.0, 0.114],
            [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0],
        ),
    ] {
        let [c_cr_r, c_cb_b, c_cr_g, c_cb_g, c_y] = tiff.ycbcr_tables(&mut lu, &mut rbw);
        let tbl = YCbCrTable::from_luma_and_ref(lu, rbw);
        assert_eq!(
            tbl.cr_r_tab(),
            &c_cr_r,
            "Cr_r_tab mismatch for {lu:?}/{rbw:?}"
        );
        assert_eq!(
            tbl.cb_b_tab(),
            &c_cb_b,
            "Cb_b_tab mismatch for {lu:?}/{rbw:?}"
        );
        assert_eq!(
            tbl.cr_g_tab(),
            &c_cr_g,
            "Cr_g_tab mismatch for {lu:?}/{rbw:?}"
        );
        assert_eq!(
            tbl.cb_g_tab(),
            &c_cb_g,
            "Cb_g_tab mismatch for {lu:?}/{rbw:?}"
        );
        assert_eq!(tbl.y_tab(), &c_y, "Y_tab mismatch for {lu:?}/{rbw:?}");

        let c_custom = tiff.ycbcr_to_rgb_batch(&mut lu, &mut rbw, &subset).unwrap();
        let mut r_custom = vec![0u8; subset.len() * 4];
        ycbcr_to_rgba_row_with_table(&subset_flat, &mut r_custom, &tbl, SimdLevel::Scalar).unwrap();
        for (idx, exp) in c_custom.iter().enumerate() {
            let got = [
                r_custom[idx * 4],
                r_custom[idx * 4 + 1],
                r_custom[idx * 4 + 2],
            ];
            assert_eq!(
                got, *exp,
                "Custom YCbCr mismatch for {lu:?}/{rbw:?} at {:?}",
                subset[idx]
            );
        }
    }

    // Verify Stage 2 libgeotiff system oracle readiness and BUG-GEOTIFF-001
    let Some(geo) = open_optional(LibGeoTiffOracle::open_system(), "libgeotiff") else {
        return;
    };
    assert_eq!(geo.tag_name(33550), "ModelPixelScaleTag");
    assert_eq!(geo.tag_name(33920), "Unknown-33920");
    assert_eq!(geo.tag_name(33922), "ModelTiepointTag");
    assert_eq!(geo.tag_name(34264), "ModelTransformationTag");
    assert_eq!(geo.tag_name(34735), "Unknown-34735");
    assert_eq!(geo.tag_name(34736), "Unknown-34736");
    assert_eq!(geo.tag_name(34737), "Unknown-34737");
    assert!((geo.angle_to_dd(1.0, 9101) - (180.0 / core::f64::consts::PI)).abs() < 1e-9);
}

#[test]
fn verify_bug_libtiff_001_print_flags_collision_and_registry() {
    let root = workspace_root();
    let reg = BugRegistry::load_from_workspace(&root).expect("BUGS.md must load");
    assert!(reg.contains("BUG-LIBTIFF-001"));
    assert!(reg.contains("BUG-GEOTIFF-001"));

    if let Some(hdr) = find_tiffio_header() {
        assert!(hdr.contains("#define TIFFPRINT_JPEGACTABLES 0x200"));
        assert!(hdr.contains("#define TIFFPRINT_JPEGDCTABLES 0x200"));
    }

    let known = KnownDivergence {
        bug_id: "BUG-LIBTIFF-001",
        summary: "TIFFPRINT_JPEGACTABLES and TIFFPRINT_JPEGDCTABLES collide on 0x200",
    };
    assert!(reg.verify_divergence(&known).is_ok());
    assert!(reg.assert_or_divergent(&1, &1, None).is_ok());
    assert!(reg.assert_or_divergent(&1, &2, Some(&known)).is_ok());
    assert!(reg.assert_or_divergent(&1, &2, None).is_err());

    let unknown = KnownDivergence {
        bug_id: "BUG-SPEC-999",
        summary: "unregistered divergence",
    };
    assert!(reg.verify_divergence(&unknown).is_err());

    let missing_bugs = BugRegistry::load_from_workspace(&root.join("nonexistent_dir_xyz"));
    assert!(missing_bugs.is_err());

    // Fenced templates and malformed IDs MUST NOT be registered
    let md = "```markdown\n### BUG-LIBTIFF-999 — template\n```\n### NotABug\n### BUG-NODASH\n### BUG-FOO-001\n### BUG-SPEC-12\n### BUG-SPEC-12A\n";
    let parsed = BugRegistry::from_markdown(md);
    assert!(!parsed.contains("BUG-LIBTIFF-999"));
    assert!(!parsed.contains("BUG-NODASH"));
    assert!(!parsed.contains("BUG-FOO-001"));
    assert!(!parsed.contains("BUG-SPEC-12"));
}

#[test]
fn test_dynlib_error_paths() {
    assert!(matches!(
        LibTiffOracle::open_from_candidates(&["/nonexistent/libtiff_xyz.so"]),
        Err(DynError::OpenFailed(_))
    ));
    assert!(matches!(
        LibGeoTiffOracle::open_from_candidates(&["/nonexistent/libgeotiff_xyz.so"]),
        Err(DynError::OpenFailed(_))
    ));
    let non_tiff_candidates = &[
        "/lib/x86_64-linux-gnu/libm.so.6",
        "/lib64/libm.so.6",
        "libm.so.6",
        "libc.musl-x86_64.so.1",
        "libc.musl-aarch64.so.1",
        "/usr/lib/libSystem.B.dylib",
        "kernel32.dll",
    ];
    assert!(matches!(
        LibTiffOracle::open_from_candidates(non_tiff_candidates),
        Err(DynError::SymbolNotFound(_))
    ));
    assert!(matches!(
        LibGeoTiffOracle::open_from_candidates(non_tiff_candidates),
        Err(DynError::SymbolNotFound(_))
    ));

    let err_open = DynLibrary::open_first(&["/nonexistent/libfoo_xyz.so"]);
    assert!(matches!(err_open, Err(DynError::OpenFailed(_))));
    let err_msg = format!("{}", err_open.err().unwrap());
    assert!(err_msg.contains("failed to load shared library"));

    let err_nul = DynLibrary::open_first(&["bad\0path"]);
    assert!(matches!(err_nul, Err(DynError::InvalidPath(_))));
    assert!(
        err_nul
            .err()
            .unwrap()
            .to_string()
            .contains("invalid library path")
    );

    let Some(lib) = open_optional(
        DynLibrary::open_first(&[
            "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
            "/usr/lib/aarch64-linux-gnu/libtiff.so.6",
            "/usr/lib64/libtiff.so.6",
            "libtiff.so.6",
            "/opt/homebrew/opt/libtiff/lib/libtiff.6.dylib",
            "libtiff.6.dylib",
            "tiff.dll",
        ]),
        "libtiff",
    ) else {
        return;
    };
    assert!(matches!(
        lib.resolve_raw("bad\0sym"),
        Err(DynError::InvalidPath(_))
    ));
    let err_sym: Result<Symbol<'_, unsafe extern "C" fn()>, DynError> =
        unsafe { lib.symbol("TIFFDefinitelyDoesNotExist_XYZ") };
    assert!(matches!(err_sym, Err(DynError::SymbolNotFound(_))));
    assert!(
        err_sym
            .err()
            .unwrap()
            .to_string()
            .contains("symbol not found")
    );
    let ok_sym: Symbol<'_, unsafe extern "C" fn() -> *const c_char> =
        unsafe { lib.symbol("TIFFGetVersion") }.unwrap();
    let v_ptr = unsafe { (*ok_sym)() };
    assert!(!v_ptr.is_null());
    let ver_str = unsafe { CStr::from_ptr(v_ptr) }.to_str().unwrap();
    assert!(ver_str.contains("LIBTIFF"));
}
