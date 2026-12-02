// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential verification of `lzma2-rs` against system C `liblzma.so.5`.

#![allow(unsafe_code, clippy::cast_possible_truncation)]

use core::ffi::{c_int, c_uint, c_void};
use std::time::Instant;

use diff_harness::{DynError, DynLibrary};
use lzma2_rs::{
    CheckType, LzmaOptions, PRESET_EXTREME, StreamAction, StreamStatus, XzDecodeOptions,
    XzEncodeOptions, XzEncoder, compress_with_check, compress_with_options, crc32_ieee,
    crc64_ecma182, decompress, decompress_with_options,
};

const LIBLZMA_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/liblzma.so.5",
    "/usr/lib/aarch64-linux-gnu/liblzma.so.5",
    "/usr/lib64/liblzma.so.5",
    "/usr/lib/liblzma.so.5",
    "liblzma.so.5",
    "/opt/homebrew/opt/xz/lib/liblzma.5.dylib",
    "liblzma.5.dylib",
    "liblzma.dll",
];

const LZMA_OK: c_int = 0;
const LZMA_CONCATENATED: u32 = 0x08;
const LZMA_VLI_UNKNOWN: u64 = u64::MAX;
const LZMA_FILTER_DELTA: u64 = 0x03;
const LZMA_FILTER_LZMA2: u64 = 0x21;

#[repr(C)]
#[derive(Clone, Copy)]
struct CLzmaFilter {
    id: u64,
    options: *mut c_void,
}

#[repr(C)]
#[derive(Default)]
struct CLzmaOptionsDelta {
    delta_type: c_int,
    dist: u32,
    reserved_int1: u32,
    reserved_int2: u32,
    reserved_int3: u32,
    reserved_int4: u32,
    reserved_ptr1: *mut c_void,
    reserved_ptr2: *mut c_void,
}

#[repr(C)]
#[derive(Default)]
struct CLzmaOptionsLzma {
    dict_size: u32,
    preset_dict: *const u8,
    preset_dict_size: u32,
    lc: u32,
    lp: u32,
    pb: u32,
    mode: c_int,
    nice_len: u32,
    mf: c_int,
    depth: u32,
    ext_flags: u32,
    ext_size_low: u32,
    ext_size_high: u32,
    reserved_int4: u32,
    reserved_int5: u32,
    reserved_int6: u32,
    reserved_int7: u32,
    reserved_int8: u32,
    reserved_enum1: c_int,
    reserved_enum2: c_int,
    reserved_enum3: c_int,
    reserved_enum4: c_int,
    reserved_ptr1: *mut c_void,
    reserved_ptr2: *mut c_void,
}

struct LibLzmaOracle {
    _lib: DynLibrary,
    easy_buffer_encode: unsafe extern "C" fn(
        preset: u32,
        check: c_int,
        allocator: *const c_void,
        in_buf: *const u8,
        in_size: usize,
        out_buf: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> c_int,
    stream_buffer_encode: unsafe extern "C" fn(
        filters: *mut CLzmaFilter,
        check: c_int,
        allocator: *const c_void,
        in_buf: *const u8,
        in_size: usize,
        out_buf: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> c_int,
    stream_buffer_decode: unsafe extern "C" fn(
        memlimit: *mut u64,
        flags: u32,
        allocator: *const c_void,
        in_buf: *const u8,
        in_pos: *mut usize,
        in_size: usize,
        out_buf: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> c_int,
    stream_buffer_bound: unsafe extern "C" fn(uncompressed_size: usize) -> usize,
    raw_buffer_encode: unsafe extern "C" fn(
        filters: *const CLzmaFilter,
        allocator: *const c_void,
        in_buf: *const u8,
        in_size: usize,
        out_buf: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> c_int,
    raw_buffer_decode: unsafe extern "C" fn(
        filters: *const CLzmaFilter,
        allocator: *const c_void,
        in_buf: *const u8,
        in_pos: *mut usize,
        in_size: usize,
        out_buf: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> c_int,
    lzma_preset: unsafe extern "C" fn(options: *mut CLzmaOptionsLzma, preset: u32) -> u8,
    crc32: unsafe extern "C" fn(buf: *const u8, size: usize, crc: u32) -> u32,
    crc64: unsafe extern "C" fn(buf: *const u8, size: usize, crc: u64) -> u64,
}

impl LibLzmaOracle {
    fn open_system() -> Result<Self, DynError> {
        let lib = DynLibrary::open_first(LIBLZMA_CANDIDATES)?;
        let p_easy = lib.resolve_raw("lzma_easy_buffer_encode")?;
        let p_stream_enc = lib.resolve_raw("lzma_stream_buffer_encode")?;
        let p_stream_dec = lib.resolve_raw("lzma_stream_buffer_decode")?;
        let p_bound = lib.resolve_raw("lzma_stream_buffer_bound")?;
        let p_raw_enc = lib.resolve_raw("lzma_raw_buffer_encode")?;
        let p_raw_dec = lib.resolve_raw("lzma_raw_buffer_decode")?;
        let p_preset = lib.resolve_raw("lzma_lzma_preset")?;
        let p_crc32 = lib.resolve_raw("lzma_crc32")?;
        let p_crc64 = lib.resolve_raw("lzma_crc64")?;
        // SAFETY: Signatures match `<lzma.h>` in liblzma5.
        unsafe {
            Ok(Self {
                easy_buffer_encode: core::mem::transmute_copy(&p_easy),
                stream_buffer_encode: core::mem::transmute_copy(&p_stream_enc),
                stream_buffer_decode: core::mem::transmute_copy(&p_stream_dec),
                stream_buffer_bound: core::mem::transmute_copy(&p_bound),
                raw_buffer_encode: core::mem::transmute_copy(&p_raw_enc),
                raw_buffer_decode: core::mem::transmute_copy(&p_raw_dec),
                lzma_preset: core::mem::transmute_copy(&p_preset),
                crc32: core::mem::transmute_copy(&p_crc32),
                crc64: core::mem::transmute_copy(&p_crc64),
                _lib: lib,
            })
        }
    }

    fn encode(&self, preset: u32, check: CheckType, input: &[u8]) -> Vec<u8> {
        // SAFETY: Pure query function resolved from `liblzma.so.5` takes integer length by value.
        let bound = unsafe { (self.stream_buffer_bound)(input.len()) }.max(1024);
        let mut out = vec![0u8; bound];
        let mut out_pos = 0usize;
        // SAFETY: Valid input/output slice buffers, initialized `out_pos`, and default allocator null.
        let rc = unsafe {
            (self.easy_buffer_encode)(
                preset,
                check as c_int,
                core::ptr::null(),
                input.as_ptr(),
                input.len(),
                out.as_mut_ptr(),
                &raw mut out_pos,
                out.len(),
            )
        };
        assert_eq!(rc, LZMA_OK, "lzma_easy_buffer_encode failed with {rc}");
        out.truncate(out_pos);
        out
    }

    fn encode_with_dict(
        &self,
        preset: u32,
        dict_size: u32,
        check: CheckType,
        input: &[u8],
    ) -> Vec<u8> {
        let mut lzma_opt = CLzmaOptionsLzma::default();
        // SAFETY: `&raw mut lzma_opt` points to initialized `CLzmaOptionsLzma` matching `liblzma`.
        assert_eq!(unsafe { (self.lzma_preset)(&raw mut lzma_opt, preset) }, 0);
        lzma_opt.dict_size = dict_size;
        let mut filters = [
            CLzmaFilter {
                id: LZMA_FILTER_LZMA2,
                options: (&raw mut lzma_opt).cast::<c_void>(),
            },
            CLzmaFilter {
                id: LZMA_VLI_UNKNOWN,
                options: core::ptr::null_mut(),
            },
        ];
        // SAFETY: Pure query function resolved from `liblzma.so.5` takes integer length by value.
        let bound = unsafe { (self.stream_buffer_bound)(input.len()) }.max(1024);
        let mut out = vec![0u8; bound];
        let mut out_pos = 0usize;
        // SAFETY: Valid null-terminated `filters`, `input`, mutable `out`, and initialized `out_pos`.
        let rc = unsafe {
            (self.stream_buffer_encode)(
                filters.as_mut_ptr(),
                check as c_int,
                core::ptr::null(),
                input.as_ptr(),
                input.len(),
                out.as_mut_ptr(),
                &raw mut out_pos,
                out.len(),
            )
        };
        assert_eq!(rc, LZMA_OK, "lzma_stream_buffer_encode failed with {rc}");
        out.truncate(out_pos);
        out
    }

    fn encode_delta_lzma2(
        &self,
        preset: u32,
        check: CheckType,
        dist: u32,
        input: &[u8],
    ) -> Vec<u8> {
        let mut delta_opt = CLzmaOptionsDelta {
            delta_type: 0,
            dist,
            ..Default::default()
        };
        let mut lzma_opt = CLzmaOptionsLzma::default();
        // SAFETY: `&raw mut lzma_opt` points to initialized `CLzmaOptionsLzma` matching `liblzma`.
        assert_eq!(unsafe { (self.lzma_preset)(&raw mut lzma_opt, preset) }, 0);
        let mut filters = [
            CLzmaFilter {
                id: LZMA_FILTER_DELTA,
                options: (&raw mut delta_opt).cast::<c_void>(),
            },
            CLzmaFilter {
                id: LZMA_FILTER_LZMA2,
                options: (&raw mut lzma_opt).cast::<c_void>(),
            },
            CLzmaFilter {
                id: LZMA_VLI_UNKNOWN,
                options: core::ptr::null_mut(),
            },
        ];
        // SAFETY: Pure query function resolved from `liblzma.so.5` takes integer length by value.
        let bound = unsafe { (self.stream_buffer_bound)(input.len()) }.max(1024);
        let mut out = vec![0u8; bound];
        let mut out_pos = 0usize;
        // SAFETY: Valid filter chain (`Delta -> Lzma2 -> End`), input slice, and mutable output buffer.
        let rc = unsafe {
            (self.stream_buffer_encode)(
                filters.as_mut_ptr(),
                check as c_int,
                core::ptr::null(),
                input.as_ptr(),
                input.len(),
                out.as_mut_ptr(),
                &raw mut out_pos,
                out.len(),
            )
        };
        assert_eq!(rc, LZMA_OK, "lzma_stream_buffer_encode failed with {rc}");
        out.truncate(out_pos);
        out
    }

    fn decode(&self, input: &[u8], expected_len: usize, concatenated: bool) -> Vec<u8> {
        let mut memlimit = u64::MAX;
        let flags = if concatenated { LZMA_CONCATENATED } else { 0 };
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut out = vec![0u8; expected_len.max(1) + 64];
        // SAFETY: Valid input/output slices and valid mutable cursor/limit pointers for `liblzma`.
        let rc = unsafe {
            (self.stream_buffer_decode)(
                &raw mut memlimit,
                flags,
                core::ptr::null(),
                input.as_ptr(),
                &raw mut in_pos,
                input.len(),
                out.as_mut_ptr(),
                &raw mut out_pos,
                out.len(),
            )
        };
        assert_eq!(rc, LZMA_OK, "lzma_stream_buffer_decode failed with {rc}");
        assert_eq!(in_pos, input.len(), "liblzma did not consume entire stream");
        out.truncate(out_pos);
        out
    }

    fn raw_lzma2_encode(&self, dict_size: u32, input: &[u8]) -> Vec<u8> {
        let mut opt = CLzmaOptionsLzma::default();
        // SAFETY: `&raw mut opt` points to initialized `CLzmaOptionsLzma` matching `liblzma`.
        assert_eq!(unsafe { (self.lzma_preset)(&raw mut opt, 3) }, 0);
        opt.dict_size = dict_size;
        let filters = [
            CLzmaFilter {
                id: LZMA_FILTER_LZMA2,
                options: (&raw mut opt).cast::<c_void>(),
            },
            CLzmaFilter {
                id: LZMA_VLI_UNKNOWN,
                options: core::ptr::null_mut(),
            },
        ];
        let mut out = vec![0u8; input.len() + input.len() / 10 + 1024];
        let mut out_pos = 0usize;
        // SAFETY: Valid null-terminated raw filter chain, input slice, and mutable output buffer.
        let rc = unsafe {
            (self.raw_buffer_encode)(
                filters.as_ptr(),
                core::ptr::null(),
                input.as_ptr(),
                input.len(),
                out.as_mut_ptr(),
                &raw mut out_pos,
                out.len(),
            )
        };
        assert_eq!(rc, LZMA_OK, "lzma_raw_buffer_encode failed with {rc}");
        out.truncate(out_pos);
        out
    }

    fn raw_lzma2_decode(&self, dict_size: u32, input: &[u8], expected_len: usize) -> Vec<u8> {
        let mut opt = CLzmaOptionsLzma {
            dict_size,
            ..Default::default()
        };
        let filters = [
            CLzmaFilter {
                id: LZMA_FILTER_LZMA2,
                options: (&raw mut opt).cast::<c_void>(),
            },
            CLzmaFilter {
                id: LZMA_VLI_UNKNOWN,
                options: core::ptr::null_mut(),
            },
        ];
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut out = vec![0u8; expected_len.max(1) + 64];
        // SAFETY: Valid null-terminated raw filter chain, input slice, cursors, and output buffer.
        let rc = unsafe {
            (self.raw_buffer_decode)(
                filters.as_ptr(),
                core::ptr::null(),
                input.as_ptr(),
                &raw mut in_pos,
                input.len(),
                out.as_mut_ptr(),
                &raw mut out_pos,
                out.len(),
            )
        };
        assert_eq!(rc, LZMA_OK, "lzma_raw_buffer_decode failed with {rc}");
        assert_eq!(in_pos, input.len());
        out.truncate(out_pos);
        out
    }
}

fn open_optional_lzma() -> Option<LibLzmaOracle> {
    match LibLzmaOracle::open_system() {
        Ok(o) => Some(o),
        Err(err)
            if std::env::var("LIBTIFF_ORACLE_OPTIONAL")
                .is_ok_and(|v| !v.is_empty() && v != "0") =>
        {
            eprintln!("Skipping optional system liblzma oracle: {err}");
            None
        }
        Err(err) => panic!("system liblzma.so.5 must be installed: {err}"),
    }
}

fn pseudo_random(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push((seed >> 33) as u8);
    }
    out
}

fn synthetic_raster(width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 3 + y * 5) & 0xFF) as u8;
            let g = ((x ^ y).wrapping_mul(7) & 0xFF) as u8;
            let b = ((y * 11) & 0xFF) as u8;
            let a = if (x + y).is_multiple_of(13) { 255 } else { 250 };
            out.extend_from_slice(&[r, g, b, a]);
        }
    }
    out
}

#[test]
fn test_differential_crc32_and_crc64_against_liblzma() {
    let Some(oracle) = open_optional_lzma() else {
        return;
    };
    for len in [
        0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1023, 65539,
    ] {
        let data = pseudo_random(len, 0xCAFE_BABE + len as u64);
        // SAFETY: `data.as_ptr()` is valid for `data.len()` bytes (or ignored when `len == 0`).
        let c_crc32 = unsafe { (oracle.crc32)(data.as_ptr(), data.len(), 0) };
        let r_crc32 = crc32_ieee(0, &data);
        assert_eq!(r_crc32, c_crc32, "CRC32 mismatch at len={len}");

        // SAFETY: `data.as_ptr()` is valid for `data.len()` bytes (or ignored when `len == 0`).
        let c_crc64 = unsafe { (oracle.crc64)(data.as_ptr(), data.len(), 0) };
        let r_crc64 = crc64_ecma182(0, &data);
        assert_eq!(r_crc64, c_crc64, "CRC64 mismatch at len={len}");

        // Continuation seed check
        // SAFETY: `data.as_ptr()` is valid for `data.len()` bytes with arbitrary initial CRC seed.
        let c_crc64_cont =
            unsafe { (oracle.crc64)(data.as_ptr(), data.len(), 0x1234_5678_9ABC_DEF0) };
        let r_crc64_cont = crc64_ecma182(0x1234_5678_9ABC_DEF0, &data);
        assert_eq!(r_crc64_cont, c_crc64_cont);
    }
}

#[test]
fn test_differential_presets_match_liblzma() {
    let Some(oracle) = open_optional_lzma() else {
        return;
    };
    for extreme in [0u32, PRESET_EXTREME] {
        for lvl in 0..=9u32 {
            let preset = lvl | extreme;
            let mut c_opt = CLzmaOptionsLzma::default();
            // SAFETY: `&raw mut c_opt` points to initialized `CLzmaOptionsLzma` matching `liblzma`.
            let rc = unsafe { (oracle.lzma_preset)(&raw mut c_opt, preset) };
            assert_eq!(rc, 0);
            let r_opt = LzmaOptions::from_preset(preset).unwrap();
            assert_eq!(r_opt.dict_size, c_opt.dict_size, "preset {preset:#x}");
            assert_eq!(u32::from(r_opt.props.lc), c_opt.lc);
            assert_eq!(u32::from(r_opt.props.lp), c_opt.lp);
            assert_eq!(u32::from(r_opt.props.pb), c_opt.pb);
            assert_eq!(r_opt.nice_len, c_opt.nice_len);
            assert_eq!(r_opt.depth, c_opt.depth);
            let c_mode = match r_opt.mode {
                lzma2_rs::CompressionMode::Fast => 1,
                lzma2_rs::CompressionMode::Normal => 2,
            };
            assert_eq!(c_mode, c_opt.mode);
            let c_mf = match r_opt.mf {
                lzma2_rs::MatchFinderKind::Hc3 => 0x03,
                lzma2_rs::MatchFinderKind::Hc4 => 0x04,
                lzma2_rs::MatchFinderKind::Bt4 => 0x14,
            };
            assert_eq!(c_mf, c_opt.mf);
        }
    }
    let mut c_opt = CLzmaOptionsLzma::default();
    // SAFETY: `&raw mut c_opt` points to initialized `CLzmaOptionsLzma`; verifies invalid preset error.
    assert_ne!(unsafe { (oracle.lzma_preset)(&raw mut c_opt, 10) }, 0);
}

#[test]
fn test_differential_xz_all_presets_and_checks() {
    let Some(oracle) = open_optional_lzma() else {
        return;
    };
    let empty: Vec<u8> = Vec::new();
    let one_byte = vec![b'Z'];
    let repetitive: Vec<u8> = (0..120_000usize)
        .map(|i| ((i % 29) as u8).wrapping_mul(3))
        .collect();
    let raster = synthetic_raster(160, 120); // 76,800 bytes
    let incompressible = pseudo_random(140_000, 0xDEAD_BEEF_1234_5678);
    let mut mixed = Vec::with_capacity(200_000);
    mixed.extend_from_slice(&vec![0x42u8; 40_000]);
    mixed.extend_from_slice(&pseudo_random(80_000, 0x9999));
    mixed.extend_from_slice(&raster);

    let datasets: &[(&str, &[u8])] = &[
        ("empty", &empty),
        ("one_byte", &one_byte),
        ("repetitive_120k", &repetitive),
        ("raster_76k", &raster),
        ("incompressible_140k", &incompressible),
        ("mixed_200k", &mixed),
    ];

    let checks = [
        CheckType::None,
        CheckType::Crc32,
        CheckType::Crc64,
        CheckType::Sha256,
    ];

    // Cross-verify every check type with preset 6
    for &check in &checks {
        for &(name, data) in datasets {
            let r_xz = compress_with_check(data, 6, check).unwrap();
            let c_dec = oracle.decode(&r_xz, data.len(), true);
            assert_eq!(
                c_dec, data,
                "liblzma failed to decode rust xz for {name}/{check:?}"
            );

            let c_xz = oracle.encode(6, check, data);
            let r_dec = decompress(&c_xz).unwrap();
            assert_eq!(
                r_dec, data,
                "rust failed to decode liblzma xz for {name}/{check:?}"
            );
        }
    }

    // Cross-verify all presets 0..=9 and extreme flags
    let presets = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        PRESET_EXTREME,
        3 | PRESET_EXTREME,
        6 | PRESET_EXTREME,
        9 | PRESET_EXTREME,
    ];
    for preset in presets {
        for &(name, data) in &[
            ("empty", &empty),
            ("raster_76k", &raster),
            ("mixed_200k", &mixed),
        ] {
            let r_xz = compress_with_check(data, preset, CheckType::Crc64).unwrap();
            let c_dec = oracle.decode(&r_xz, data.len(), true);
            assert_eq!(
                c_dec, *data,
                "liblzma failed on rust preset {preset:#x} {name}"
            );

            let c_xz = oracle.encode(preset, CheckType::Crc64, data);
            let r_dec = decompress(&c_xz).unwrap();
            assert_eq!(
                r_dec, *data,
                "rust failed on liblzma preset {preset:#x} {name}"
            );
        }
    }
}

#[test]
fn test_differential_multi_chunk_compressed_and_delta_and_multiblock() {
    let Some(oracle) = open_optional_lzma() else {
        return;
    };
    // > 64 KiB compressed LZMA2 chunks (pseudo-random lightly correlated so it compresses ~50% -> ~110 KiB compressed!)
    let mut semi_random = pseudo_random(240_000, 0xABCD_EF01);
    for (i, b) in semi_random.iter_mut().enumerate() {
        if i % 3 != 0 {
            *b &= 0x0F;
        }
    }
    let r_xz = compress_with_check(&semi_random, 1, CheckType::Crc32).unwrap();
    let c_dec = oracle.decode(&r_xz, semi_random.len(), true);
    assert_eq!(c_dec, semi_random);

    // Multi-block XZ (FullFlush + block_size) cross-checked against liblzma
    let mut enc_opts = XzEncodeOptions::from_preset(2, CheckType::Crc64).unwrap();
    enc_opts.block_size = Some(50_000);
    enc_opts.delta_distance = Some(4);
    let r_delta_multi = compress_with_options(&semi_random, &enc_opts).unwrap();
    assert_eq!(
        oracle.decode(&r_delta_multi, semi_random.len(), true),
        semi_random
    );

    // liblzma Delta + LZMA2 decoded by lzma2-rs
    let c_delta = oracle.encode_delta_lzma2(3, CheckType::Crc64, 4, &semi_random);
    assert_eq!(decompress(&c_delta).unwrap(), semi_random);

    // Raw LZMA2 cross-verification (both directions)
    let raw_c = oracle.raw_lzma2_encode(65536, &semi_random);
    let raw_r_dec =
        lzma2_rs::lzma2::decode_to_vec(65536, &raw_c, &lzma2_rs::Lzma2DecodeOptions::default())
            .unwrap();
    assert_eq!(raw_r_dec, semi_random);

    let raw_r =
        lzma2_rs::lzma2::encode_to_vec(&semi_random, LzmaOptions::from_preset(4).unwrap()).unwrap();
    let raw_c_dec = oracle.raw_lzma2_decode(4 * 1024 * 1024, &raw_r, semi_random.len());
    assert_eq!(raw_c_dec, semi_random);

    // Concatenated XZ streams with 4-byte and 8-byte Stream Padding
    let s1 = oracle.encode(1, CheckType::Crc32, b"first stream payload");
    let mut s2_enc = XzEncoder::new(2, CheckType::Crc64).unwrap();
    let mut s2 = vec![0u8; 4096];
    let step = s2_enc
        .compress(b"second stream payload", &mut s2, StreamAction::Finish)
        .unwrap();
    assert_eq!(step.status, StreamStatus::StreamEnd);
    s2.truncate(step.produced);

    let mut concat = Vec::new();
    concat.extend_from_slice(&s1);
    concat.extend_from_slice(&[0u8; 4]);
    concat.extend_from_slice(&s2);
    concat.extend_from_slice(&[0u8; 8]);
    let expected_concat = b"first stream payloadsecond stream payload";
    assert_eq!(
        oracle.decode(&concat, expected_concat.len(), true),
        expected_concat
    );
    assert_eq!(decompress(&concat).unwrap(), expected_concat);
    // concatenated=false stops after first stream
    let first_only = decompress_with_options(
        &concat,
        &XzDecodeOptions {
            concatenated: false,
            ..XzDecodeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(first_only, b"first stream payload");
    let _ = c_uint::BITS;
}

#[test]
fn test_benchmark_throughput_vs_liblzma() {
    let Some(oracle) = open_optional_lzma() else {
        return;
    };
    let raster = synthetic_raster(512, 512); // 1 MiB
    for preset in [1u32, 6u32] {
        let t0 = Instant::now();
        let r_comp = compress_with_check(&raster, preset, CheckType::Crc64).unwrap();
        let r_enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let r_dec = decompress(&r_comp).unwrap();
        let r_dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(r_dec.len(), raster.len());

        let t2 = Instant::now();
        let c_comp = oracle.encode(preset, CheckType::Crc64, &raster);
        let c_enc_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        let c_dec = oracle.decode(&c_comp, raster.len(), false);
        let c_dec_ms = t3.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(c_dec.len(), raster.len());

        eprintln!(
            "BENCH preset={preset}: rust_size={} ({r_enc_ms:.1}ms enc, {r_dec_ms:.1}ms dec) vs liblzma_size={} ({c_enc_ms:.1}ms enc, {c_dec_ms:.1}ms dec)",
            r_comp.len(),
            c_comp.len()
        );
    }
}

fn stream_xz_with_flushes(
    preset: u32,
    input: &[u8],
    in_chunk: usize,
    out_chunk: usize,
    flush_action: StreamAction,
) -> Vec<u8> {
    let mut enc = XzEncoder::new(preset, CheckType::Crc64).unwrap();
    let mut out = Vec::new();
    let mut scratch = vec![0u8; out_chunk];
    let mut in_pos = 0usize;

    while in_pos < input.len() {
        let end = (in_pos + in_chunk).min(input.len());
        let mut pos = in_pos;
        let is_last = end == input.len();
        let action = if is_last {
            StreamAction::Finish
        } else {
            flush_action
        };
        loop {
            let step = enc
                .compress(&input[pos..end], &mut scratch, action)
                .expect("streaming compress with flush must succeed");
            pos += step.consumed;
            out.extend_from_slice(&scratch[..step.produced]);
            if step.status == StreamStatus::StreamEnd
                || (pos == end && action == StreamAction::Run && step.produced == 0)
            {
                break;
            }
            if pos == end && step.consumed == 0 && step.produced == 0 && action == StreamAction::Run
            {
                break;
            }
        }
        in_pos = end;
    }
    if input.is_empty() {
        loop {
            let step = enc
                .compress(&[], &mut scratch, StreamAction::Finish)
                .unwrap();
            out.extend_from_slice(&scratch[..step.produced]);
            if step.status == StreamStatus::StreamEnd {
                break;
            }
        }
    }
    out
}

#[test]
fn test_differential_streaming_sync_and_full_flush() {
    let Some(oracle) = open_optional_lzma() else {
        return;
    };

    // Exact S1-T03-CONF-001 reproducer: preset 6 with SyncFlush & FullFlush across 287,651 B (in=70k, out=5k).
    let exact_input = pseudo_random(287_651, 0xCAFE_F00D_1234_5678);
    for (label, flush_act) in [
        ("SyncFlush", StreamAction::SyncFlush),
        ("FullFlush", StreamAction::FullFlush),
    ] {
        for preset in [6u32, 6 | PRESET_EXTREME, 4, 9] {
            let xz = stream_xz_with_flushes(preset, &exact_input, 70_000, 5_000, flush_act);
            let dec_c = oracle.decode(&xz, exact_input.len(), false);
            assert_eq!(
                dec_c, exact_input,
                "liblzma mismatch on {label} preset {preset:#x}"
            );
            let dec_r = decompress(&xz).unwrap();
            assert_eq!(dec_r, exact_input);
        }
    }

    // All presets 0..=9 and 0..=9 | PRESET_EXTREME with SyncFlush & FullFlush.
    let mut mixed = synthetic_raster(192, 128); // 73,728 B
    mixed.extend_from_slice(&pseudo_random(12_345, 0x9988_7766_5544_3322));
    for base in 0u32..=9 {
        for preset in [base, base | PRESET_EXTREME] {
            for flush_act in [StreamAction::SyncFlush, StreamAction::FullFlush] {
                let xz = stream_xz_with_flushes(preset, &mixed, 23_456, 4_096, flush_act);
                let dec_c = oracle.decode(&xz, mixed.len(), false);
                assert_eq!(
                    dec_c, mixed,
                    "preset {preset:#x} {flush_act:?} liblzma diff"
                );
                let dec_r = decompress(&xz).unwrap();
                assert_eq!(dec_r, mixed);
            }
        }
    }

    // Raw LZMA2 SyncFlush differential check against liblzma_raw_buffer_decode.
    for preset in [1u32, 6, 6 | PRESET_EXTREME] {
        let opts = LzmaOptions::from_preset(preset).unwrap();
        let mut l2 = lzma2_rs::Lzma2Encoder::new(opts).unwrap();
        let mut raw = Vec::new();
        let mut scratch = [0u8; 4096];
        for (idx, chunk) in mixed.chunks(29_000).enumerate() {
            let mut pos = 0usize;
            let act = if (idx + 1) * 29_000 >= mixed.len() {
                StreamAction::Finish
            } else {
                StreamAction::SyncFlush
            };
            loop {
                let st = l2.compress(&chunk[pos..], &mut scratch, act).unwrap();
                pos += st.consumed;
                raw.extend_from_slice(&scratch[..st.produced]);
                if st.status == StreamStatus::StreamEnd {
                    break;
                }
            }
        }
        let dec_c = oracle.raw_lzma2_decode(opts.dict_size, &raw, mixed.len());
        assert_eq!(dec_c, mixed);
    }
}

#[test]
fn test_safe_s1t03_001_incompressible_and_large_chunk_limit() {
    let Some(oracle) = open_optional_lzma() else {
        return;
    };
    let mut payload = synthetic_raster(732, 731);
    if payload.len() < 1_605_468 {
        let rem = 1_605_468 - payload.len();
        payload.extend_from_slice(&pseudo_random(rem, 0x1020_3040_5060_7080));
    } else {
        payload.truncate(1_605_468);
    }
    assert_eq!(payload.len(), 1_605_468);

    let random_incomp = pseudo_random(256 * 1024, 0xDEAD_BEEF_CAFE_BABE);

    for (name, data, preset) in [
        ("1.6MB preset 6", payload.as_slice(), 6u32),
        ("256K rand preset 6", random_incomp.as_slice(), 6u32),
        ("256K rand preset 1", random_incomp.as_slice(), 1u32),
    ] {
        let xz = compress_with_check(data, preset, CheckType::Crc32).unwrap();
        // Verify every LZMA2 compressed chunk inside the XZ block satisfies comp_len <= 65,536.
        let bh_len = (usize::from(xz[12]) + 1) * 4;
        let mut p = 12 + bh_len;
        while p < xz.len() {
            let ctrl = xz[p];
            p += 1;
            if ctrl == 0 {
                break;
            }
            if ctrl <= 2 {
                let ulen = ((usize::from(xz[p]) << 8) | usize::from(xz[p + 1])) + 1;
                p += 2 + ulen;
            } else {
                assert!(ctrl >= 0x80, "{name}: invalid LZMA2 control byte {ctrl:#x}");
                let clen = ((usize::from(xz[p + 2]) << 8) | usize::from(xz[p + 3])) + 1;
                assert!(clen <= 65_536, "{name}: chunk comp_len {clen} > 65536");
                p += if ctrl >= 0xC0 { 5 } else { 4 } + clen;
            }
        }
        assert_eq!(oracle.decode(&xz, data.len(), false), data);
        assert_eq!(decompress(&xz).unwrap(), data);
    }
}

#[test]
fn test_s1_t03_conf_r2_002_small_dict_small_out_streaming_against_liblzma() {
    use lzma2_rs::{Lzma2Decoder, XzDecoder};

    let Some(oracle) = open_optional_lzma() else {
        return;
    };

    let mut payload = Vec::with_capacity(200_000);
    let mut x = 0x1234_5678u32;
    for i in 0..200_000usize {
        if i % 97 < 12 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            payload.push((x >> 24) as u8);
        } else if i > 20_000 && i % 5000 < 900 {
            payload.push(payload[i - 17_000]);
        } else {
            payload.push(((i.wrapping_mul(7)) ^ (i >> 6)) as u8);
        }
    }

    let stream_xz =
        |encoded: &[u8], ic: usize, oc: usize| -> core::result::Result<Vec<u8>, String> {
            let mut dec = XzDecoder::new();
            let mut out = Vec::with_capacity(payload.len());
            let mut scratch = vec![0u8; oc];
            let mut pos = 0usize;
            loop {
                let end = (pos + ic).min(encoded.len());
                let act = if end == encoded.len() {
                    StreamAction::Finish
                } else {
                    StreamAction::Run
                };
                let st = dec
                    .decompress(&encoded[pos..end], &mut scratch, act)
                    .map_err(|e| format!("pos={pos} out={} err={e:?}", out.len()))?;
                pos += st.consumed;
                out.extend_from_slice(&scratch[..st.produced]);
                if st.status == StreamStatus::StreamEnd {
                    assert_eq!(pos, encoded.len());
                    return Ok(out);
                }
                assert!(st.consumed > 0 || st.produced > 0, "stalled XzDecoder");
            }
        };

    for &dict_size in &[4096u32, 4097, 8192, 16_384, 32_768] {
        for &preset in &[1u32, 6] {
            for &check in &[CheckType::None, CheckType::Crc32, CheckType::Crc64] {
                let c_xz = oracle.encode_with_dict(preset, dict_size, check, &payload);
                assert_eq!(
                    decompress(&c_xz).unwrap(),
                    payload,
                    "oneshot dict={dict_size} p{preset} {check:?}"
                );
                for &(ic, oc) in &[
                    (4096usize, 777usize),
                    (4096, 1000),
                    (4096, 3072),
                    (65_536, 777),
                    (65_536, 4096),
                    (65_536, 8192),
                ] {
                    assert_eq!(
                        stream_xz(&c_xz, ic, oc).unwrap_or_else(|e| panic!(
                            "stream dict={dict_size} p{preset} {check:?} in={ic} out={oc}: {e}"
                        )),
                        payload,
                        "stream dict={dict_size} p{preset} {check:?} in={ic} out={oc}"
                    );
                }
            }
        }
    }

    // Raw LZMA2 small-dict wrap streaming (e.g. non-power-of-two dict=4097 & 32768)
    for &dict_size in &[4097u32, 8192, 32_768] {
        let c_raw = oracle.raw_lzma2_encode(dict_size, &payload);
        for &(ic, oc) in &[(7usize, 777usize), (4096, 777), (4096, 3072)] {
            let mut dec = Lzma2Decoder::new(dict_size).unwrap();
            let mut out = Vec::with_capacity(payload.len());
            let mut scratch = vec![0u8; oc];
            let mut pos = 0usize;
            loop {
                let end = (pos + ic).min(c_raw.len());
                let act = if end == c_raw.len() {
                    StreamAction::Finish
                } else {
                    StreamAction::Run
                };
                let st = dec.decompress(&c_raw[pos..end], &mut scratch, act).unwrap();
                pos += st.consumed;
                out.extend_from_slice(&scratch[..st.produced]);
                if st.status == StreamStatus::StreamEnd {
                    assert_eq!(pos, c_raw.len());
                    break;
                }
                assert!(st.consumed > 0 || st.produced > 0, "stalled Lzma2Decoder");
            }
            assert_eq!(out, payload, "raw wrap dict={dict_size} in={ic} out={oc}");
        }
    }
}
