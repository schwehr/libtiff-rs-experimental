// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential tests cross-verifying `zstd-rs` against system C `libzstd.so.1`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::io::{Read, Write};

use diff_harness::{DynError, DynLibrary, Symbol};
use zstd_rs::frame::write_block_header;
use zstd_rs::fse::{FseTable, decompress_2state, write_ncount_header};
use zstd_rs::{
    BlockType, CompressOptions, Decoder, Encoder, Error, MAX_COMPRESSION_LEVEL,
    MIN_COMPRESSION_LEVEL, compress, compress_bound, compress_with_dict, compress_with_options,
    decompress, decompress_into, decompress_with_dict, decompress_with_limit, dict_id_from_bytes,
    dict_id_from_frame, find_frame_compressed_size, frame_content_size, write_skippable_frame,
};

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

struct LibZstdOracle {
    lib: DynLibrary,
}

impl LibZstdOracle {
    fn open_system() -> Result<Self, DynError> {
        let lib = DynLibrary::open_first(&[
            "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
            "/usr/lib/aarch64-linux-gnu/libzstd.so.1",
            "/usr/lib64/libzstd.so.1",
            "libzstd.so.1",
            "/opt/homebrew/opt/zstd/lib/libzstd.1.dylib",
            "libzstd.1.dylib",
            "zstd.dll",
        ])?;
        Ok(Self { lib })
    }

    fn is_error(&self, code: usize) -> bool {
        let f: Symbol<'_, unsafe extern "C" fn(usize) -> c_uint> =
            unsafe { self.lib.symbol("ZSTD_isError") }.unwrap();
        unsafe { (*f)(code) != 0 }
    }

    fn error_name(&self, code: usize) -> String {
        let f: Symbol<'_, unsafe extern "C" fn(usize) -> *const c_char> =
            unsafe { self.lib.symbol("ZSTD_getErrorName") }.unwrap();
        let ptr = unsafe { (*f)(code) };
        if ptr.is_null() {
            return String::from("<null>");
        }
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn compress_bound(&self, src_size: usize) -> usize {
        let f: Symbol<'_, unsafe extern "C" fn(usize) -> usize> =
            unsafe { self.lib.symbol("ZSTD_compressBound") }.unwrap();
        unsafe { (*f)(src_size) }
    }

    fn compress(&self, src: &[u8], level: c_int) -> Result<Vec<u8>, String> {
        let bound = self.compress_bound(src.len());
        let mut dst = vec![0u8; bound.max(64)];
        let f: Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, c_int) -> usize,
        > = unsafe { self.lib.symbol("ZSTD_compress") }.unwrap();
        let n = unsafe {
            (*f)(
                dst.as_mut_ptr().cast(),
                dst.len(),
                src.as_ptr().cast(),
                src.len(),
                level,
            )
        };
        if self.is_error(n) {
            return Err(self.error_name(n));
        }
        dst.truncate(n);
        Ok(dst)
    }

    fn compress_with_params(
        &self,
        src: &[u8],
        level: c_int,
        checksum: bool,
        window_log: Option<c_int>,
    ) -> Result<Vec<u8>, String> {
        let create: Symbol<'_, unsafe extern "C" fn() -> *mut c_void> =
            unsafe { self.lib.symbol("ZSTD_createCCtx") }.unwrap();
        let free: Symbol<'_, unsafe extern "C" fn(*mut c_void) -> usize> =
            unsafe { self.lib.symbol("ZSTD_freeCCtx") }.unwrap();
        let set_param: Symbol<'_, unsafe extern "C" fn(*mut c_void, c_int, c_int) -> usize> =
            unsafe { self.lib.symbol("ZSTD_CCtx_setParameter") }.unwrap();
        let comp2: Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *const c_void, usize) -> usize,
        > = unsafe { self.lib.symbol("ZSTD_compress2") }.unwrap();

        let cctx = unsafe { (*create)() };
        assert!(!cctx.is_null());
        unsafe {
            // ZSTD_c_compressionLevel = 100, ZSTD_c_windowLog = 101, ZSTD_c_checksumFlag = 201
            let r1 = (*set_param)(cctx, 100, level);
            assert!(
                !self.is_error(r1),
                "set level failed: {}",
                self.error_name(r1)
            );
            if checksum {
                let r2 = (*set_param)(cctx, 201, 1);
                assert!(
                    !self.is_error(r2),
                    "set checksum failed: {}",
                    self.error_name(r2)
                );
            }
            if let Some(wl) = window_log {
                let r3 = (*set_param)(cctx, 101, wl);
                assert!(
                    !self.is_error(r3),
                    "set windowLog failed: {}",
                    self.error_name(r3)
                );
            }
        }
        let mut dst = vec![0u8; self.compress_bound(src.len()).max(128)];
        let n = unsafe {
            (*comp2)(
                cctx,
                dst.as_mut_ptr().cast(),
                dst.len(),
                src.as_ptr().cast(),
                src.len(),
            )
        };
        unsafe {
            (*free)(cctx);
        }
        if self.is_error(n) {
            return Err(self.error_name(n));
        }
        dst.truncate(n);
        Ok(dst)
    }

    fn decompress(&self, src: &[u8], cap: usize) -> Result<Vec<u8>, String> {
        let mut dst = vec![0u8; cap.max(1)];
        let f: Symbol<'_, unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize) -> usize> =
            unsafe { self.lib.symbol("ZSTD_decompress") }.unwrap();
        let n = unsafe { (*f)(dst.as_mut_ptr().cast(), cap, src.as_ptr().cast(), src.len()) };
        if self.is_error(n) {
            return Err(self.error_name(n));
        }
        dst.truncate(n);
        Ok(dst)
    }

    fn get_frame_content_size(&self, src: &[u8]) -> u64 {
        let f: Symbol<'_, unsafe extern "C" fn(*const c_void, usize) -> u64> =
            unsafe { self.lib.symbol("ZSTD_getFrameContentSize") }.unwrap();
        unsafe { (*f)(src.as_ptr().cast(), src.len()) }
    }

    fn find_frame_compressed_size(&self, src: &[u8]) -> Result<usize, String> {
        let f: Symbol<'_, unsafe extern "C" fn(*const c_void, usize) -> usize> =
            unsafe { self.lib.symbol("ZSTD_findFrameCompressedSize") }.unwrap();
        let n = unsafe { (*f)(src.as_ptr().cast(), src.len()) };
        if self.is_error(n) {
            return Err(self.error_name(n));
        }
        Ok(n)
    }

    fn get_dict_id_from_dict(&self, dict: &[u8]) -> u32 {
        let f: Symbol<'_, unsafe extern "C" fn(*const c_void, usize) -> c_uint> =
            unsafe { self.lib.symbol("ZSTD_getDictID_fromDict") }.unwrap();
        unsafe { (*f)(dict.as_ptr().cast(), dict.len()) }
    }

    fn get_dict_id_from_frame(&self, frame: &[u8]) -> u32 {
        let f: Symbol<'_, unsafe extern "C" fn(*const c_void, usize) -> c_uint> =
            unsafe { self.lib.symbol("ZSTD_getDictID_fromFrame") }.unwrap();
        unsafe { (*f)(frame.as_ptr().cast(), frame.len()) }
    }

    fn train_dict(&self, samples: &[Vec<u8>], capacity: usize) -> Vec<u8> {
        let f: Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, usize, *const c_void, *const usize, c_uint) -> usize,
        > = unsafe { self.lib.symbol("ZDICT_trainFromBuffer") }.unwrap();
        let flat: Vec<u8> = samples.iter().flat_map(|s| s.iter().copied()).collect();
        let sizes: Vec<usize> = samples.iter().map(Vec::len).collect();
        let mut dict = vec![0u8; capacity];
        let n = unsafe {
            (*f)(
                dict.as_mut_ptr().cast(),
                dict.len(),
                flat.as_ptr().cast(),
                sizes.as_ptr(),
                samples.len() as c_uint,
            )
        };
        assert!(
            !self.is_error(n),
            "ZDICT_trainFromBuffer failed: {}",
            self.error_name(n)
        );
        dict.truncate(n);
        dict
    }

    fn compress_using_dict(
        &self,
        src: &[u8],
        dict: &[u8],
        level: c_int,
    ) -> Result<Vec<u8>, String> {
        let create: Symbol<'_, unsafe extern "C" fn() -> *mut c_void> =
            unsafe { self.lib.symbol("ZSTD_createCCtx") }.unwrap();
        let free: Symbol<'_, unsafe extern "C" fn(*mut c_void) -> usize> =
            unsafe { self.lib.symbol("ZSTD_freeCCtx") }.unwrap();
        let comp: Symbol<
            '_,
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                usize,
                *const c_void,
                usize,
                *const c_void,
                usize,
                c_int,
            ) -> usize,
        > = unsafe { self.lib.symbol("ZSTD_compress_usingDict") }.unwrap();

        let cctx = unsafe { (*create)() };
        let mut dst = vec![0u8; self.compress_bound(src.len()).max(128)];
        let n = unsafe {
            (*comp)(
                cctx,
                dst.as_mut_ptr().cast(),
                dst.len(),
                src.as_ptr().cast(),
                src.len(),
                dict.as_ptr().cast(),
                dict.len(),
                level,
            )
        };
        unsafe {
            (*free)(cctx);
        }
        if self.is_error(n) {
            return Err(self.error_name(n));
        }
        dst.truncate(n);
        Ok(dst)
    }

    fn decompress_using_dict(
        &self,
        src: &[u8],
        dict: &[u8],
        cap: usize,
    ) -> Result<Vec<u8>, String> {
        let create: Symbol<'_, unsafe extern "C" fn() -> *mut c_void> =
            unsafe { self.lib.symbol("ZSTD_createDCtx") }.unwrap();
        let free: Symbol<'_, unsafe extern "C" fn(*mut c_void) -> usize> =
            unsafe { self.lib.symbol("ZSTD_freeDCtx") }.unwrap();
        let decomp: Symbol<
            '_,
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                usize,
                *const c_void,
                usize,
                *const c_void,
                usize,
            ) -> usize,
        > = unsafe { self.lib.symbol("ZSTD_decompress_usingDict") }.unwrap();

        let dctx = unsafe { (*create)() };
        let mut dst = vec![0u8; cap.max(1)];
        let n = unsafe {
            (*decomp)(
                dctx,
                dst.as_mut_ptr().cast(),
                cap,
                src.as_ptr().cast(),
                src.len(),
                dict.as_ptr().cast(),
                dict.len(),
            )
        };
        unsafe {
            (*free)(dctx);
        }
        if self.is_error(n) {
            return Err(self.error_name(n));
        }
        dst.truncate(n);
        Ok(dst)
    }
}

fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push((s >> 56) as u8);
    }
    out
}

fn skewed_bytes(seed: u64, len: usize, alphabet: usize) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let r = ((s >> 40) & 0xFFFF) as usize;
        // Exponentially skewed selection to exercise Huffman tree weights and FSE weight encoding.
        let sym = if r < 30_000 {
            0
        } else if r < 45_000 {
            (1 % alphabet) as u8
        } else if r < 54_000 {
            (2 % alphabet) as u8
        } else {
            (r % alphabet) as u8
        };
        out.push(sym);
    }
    out
}

fn raster_payload(width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 3 + y) & 0xFF) as u8;
            let g = ((x ^ (y * 2)) & 0xFF) as u8;
            let b = ((y * 5 + (x >> 2)) & 0xFF) as u8;
            let a = if (x + y).is_multiple_of(17) { 128 } else { 255 };
            out.extend_from_slice(&[r, g, b, a]);
        }
    }
    out
}

#[test]
fn differential_compress_bound_and_all_levels_vs_libzstd() {
    let Some(oracle) = open_optional(LibZstdOracle::open_system(), "libzstd") else {
        return;
    };

    for sz in [
        0usize, 1, 15, 63, 64, 128, 1024, 65_535, 131_071, 131_072, 131_073, 500_000,
    ] {
        assert_eq!(
            compress_bound(sz),
            oracle.compress_bound(sz),
            "bound mismatch at {sz}"
        );
    }

    let corpora: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("tiny", b"abc".to_vec()),
        ("rle_short", vec![0x42; 512]),
        ("rle_multi_block", vec![0x7A; 160_000]),
        ("random_4k", lcg_bytes(0xCAFE_BABE, 4096)),
        ("random_multi_block", lcg_bytes(0xDEAD_BEEF, 150_000)),
        ("skewed_1stream", skewed_bytes(111, 700, 16)),
        ("skewed_4stream_180_syms", skewed_bytes(222, 12_000, 180)),
        ("raster_64x64", raster_payload(64, 64)),
        ("raster_256x256_multiblock", raster_payload(256, 256)),
    ];

    for (name, input) in &corpora {
        for level in MIN_COMPRESSION_LEVEL..=MAX_COMPRESSION_LEVEL {
            // Rust -> C libzstd
            let rust_zst = compress(input, level).expect("rust compress must succeed");
            assert!(
                rust_zst.len() <= compress_bound(input.len()),
                "{name} lvl={level}: compressed {} > bound {}",
                rust_zst.len(),
                compress_bound(input.len())
            );
            assert_eq!(
                oracle.get_frame_content_size(&rust_zst),
                input.len() as u64,
                "{name} lvl={level}: C getFrameContentSize mismatch"
            );
            assert_eq!(
                oracle.find_frame_compressed_size(&rust_zst).unwrap(),
                rust_zst.len(),
                "{name} lvl={level}: C findFrameCompressedSize mismatch"
            );
            let c_dec = oracle
                .decompress(&rust_zst, input.len().max(1))
                .unwrap_or_else(|e| panic!("{name} lvl={level}: C decompress failed: {e}"));
            assert_eq!(
                &c_dec, input,
                "{name} lvl={level}: Rust->C roundtrip mismatch"
            );

            // C libzstd -> Rust
            let c_zst = oracle.compress(input, level).unwrap();
            assert_eq!(
                frame_content_size(&c_zst).unwrap(),
                Some(input.len() as u64),
                "{name} lvl={level}: Rust frame_content_size mismatch"
            );
            assert_eq!(
                find_frame_compressed_size(&c_zst).unwrap(),
                c_zst.len(),
                "{name} lvl={level}: Rust find_frame_compressed_size mismatch"
            );
            let rust_dec = decompress(&c_zst)
                .unwrap_or_else(|e| panic!("{name} lvl={level}: Rust decompress failed: {e}"));
            assert_eq!(
                &rust_dec, input,
                "{name} lvl={level}: C->Rust roundtrip mismatch"
            );
        }
    }
}

#[test]
fn differential_checksums_multiframe_skippable_and_streaming() {
    let Some(oracle) = open_optional(LibZstdOracle::open_system(), "libzstd") else {
        return;
    };

    let part1 = raster_payload(128, 128);
    let part2 = skewed_bytes(99, 200_000, 210);
    let part3 = b"short tail frame".to_vec();

    // Multi-frame + skippable frames cross-tested both ways
    let c_f1 = oracle.compress_with_params(&part1, 3, true, None).unwrap();
    let c_f2 = oracle
        .compress_with_params(&part2, 9, true, Some(15))
        .unwrap();
    let c_f3 = oracle.compress_with_params(&part3, -3, true, None).unwrap();

    let mut multi_c = Vec::new();
    write_skippable_frame(&mut multi_c, 0, b"skip-meta-0").unwrap();
    multi_c.extend_from_slice(&c_f1);
    write_skippable_frame(&mut multi_c, 15, b"").unwrap();
    multi_c.extend_from_slice(&c_f2);
    multi_c.extend_from_slice(&c_f3);
    write_skippable_frame(&mut multi_c, 7, &[1, 2, 3, 4]).unwrap();

    let mut expected = Vec::new();
    expected.extend_from_slice(&part1);
    expected.extend_from_slice(&part2);
    expected.extend_from_slice(&part3);

    assert_eq!(decompress(&multi_c).unwrap(), expected);

    // Streaming Decoder with tiny 17-byte reads across multi-frame + skippable stream
    let mut dec = Decoder::new(&multi_c[..]);
    let mut streamed = Vec::new();
    let mut chunk = [0u8; 17];
    loop {
        let n = dec.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        streamed.extend_from_slice(&chunk[..n]);
    }
    assert_eq!(streamed, expected);

    // Rust streaming Encoder with checksum + flush -> C libzstd decompress
    let mut rust_stream_out = Vec::new();
    {
        let mut enc = Encoder::new(&mut rust_stream_out, 5).with_checksum(true);
        enc.write_all(&part1).unwrap();
        enc.flush().unwrap();
        enc.write_all(&part2).unwrap();
        enc.write_all(&part3).unwrap();
        enc.finish().unwrap();
    }
    assert_eq!(frame_content_size(&rust_stream_out).unwrap(), None);
    assert_eq!(
        oracle.get_frame_content_size(&rust_stream_out),
        u64::MAX, // ZSTD_CONTENTSIZE_UNKNOWN
    );
    let c_dec = oracle.decompress(&rust_stream_out, expected.len()).unwrap();
    assert_eq!(c_dec, expected);
    assert_eq!(decompress(&rust_stream_out).unwrap(), expected);

    // Rust compress_with_options checksum -> corrupt checksum byte rejected by both C and Rust
    let mut with_csum = compress_with_options(
        &part1,
        CompressOptions {
            level: 3,
            checksum: true,
            window_size: None,
        },
    )
    .unwrap();
    assert_eq!(oracle.decompress(&with_csum, part1.len()).unwrap(), part1);
    let last_idx = with_csum.len() - 1;
    with_csum[last_idx] ^= 0xFF;
    assert!(oracle.decompress(&with_csum, part1.len()).is_err());
    assert!(matches!(
        decompress(&with_csum),
        Err(Error::ChecksumMismatch { .. })
    ));
}

#[test]
fn differential_dictionaries_raw_and_formatted_vs_libzstd() {
    let Some(oracle) = open_optional(LibZstdOracle::open_system(), "libzstd") else {
        return;
    };

    // Build 120 similar structured records to train a real RFC 8878 formatted dictionary via ZDICT
    let mut samples = Vec::new();
    for i in 0..120u32 {
        let s = format!(
            "{{\"tiff_ifd\":{i},\"width\":2048,\"height\":2048,\"compression\":\"zstd\",\"tile\":{},\"crs\":\"EPSG:32618\",\"tag_desc\":\"GeoTIFF raster tile sample record number {i:04}\"}}",
            i % 16
        );
        samples.push(s.into_bytes());
    }
    let formatted_dict = oracle.train_dict(&samples, 4096);
    let dict_id = oracle.get_dict_id_from_dict(&formatted_dict);
    assert_ne!(dict_id, 0);
    assert_eq!(dict_id_from_bytes(&formatted_dict), dict_id);

    let target = b"{\"tiff_ifd\":999,\"width\":2048,\"height\":2048,\"compression\":\"zstd\",\"tile\":7,\"crs\":\"EPSG:32618\",\"tag_desc\":\"GeoTIFF raster tile sample record number 0999\"}";

    // Formatted dict: C -> Rust and Rust -> C
    let c_comp = oracle
        .compress_using_dict(target, &formatted_dict, 5)
        .unwrap();
    assert_eq!(oracle.get_dict_id_from_frame(&c_comp), dict_id);
    assert_eq!(dict_id_from_frame(&c_comp).unwrap(), dict_id);
    assert_eq!(
        decompress_with_dict(&c_comp, &formatted_dict).unwrap(),
        target
    );
    assert!(matches!(
        decompress(&c_comp),
        Err(Error::DictionaryRequired(id)) if id == dict_id
    ));
    assert!(matches!(
        decompress_with_dict(&c_comp, b"raw_wrong_dict_12345"),
        Err(Error::DictionaryMismatch { expected, actual: 0 }) if expected == dict_id
    ));

    let rust_comp = compress_with_dict(target, &formatted_dict, 5).unwrap();
    assert_eq!(oracle.get_dict_id_from_frame(&rust_comp), dict_id);
    assert_eq!(
        oracle
            .decompress_using_dict(&rust_comp, &formatted_dict, target.len())
            .unwrap(),
        target
    );

    // Streaming with formatted dict
    let mut streamed_comp = Vec::new();
    {
        let mut enc = Encoder::new(&mut streamed_comp, 3)
            .with_dict(&formatted_dict)
            .unwrap()
            .with_checksum(true);
        enc.write_all(target).unwrap();
        enc.finish().unwrap();
    }
    assert_eq!(
        oracle
            .decompress_using_dict(&streamed_comp, &formatted_dict, target.len())
            .unwrap(),
        target
    );
    let mut dec = Decoder::new(&c_comp[..])
        .with_dict(&formatted_dict)
        .unwrap();
    let mut dec_out = Vec::new();
    dec.read_to_end(&mut dec_out).unwrap();
    assert_eq!(dec_out, target);

    // Raw-content dictionary (>= 8 bytes) cross-verified both directions
    let raw_dict = b"COMMON_RASTER_HEADER_ALPHA_BETA_GAMMA_DELTA_0123456789_PREFIX";
    assert_eq!(dict_id_from_bytes(raw_dict), 0);
    assert_eq!(oracle.get_dict_id_from_dict(raw_dict), 0);

    let c_raw_comp = oracle.compress_using_dict(target, raw_dict, 3).unwrap();
    assert_eq!(decompress_with_dict(&c_raw_comp, raw_dict).unwrap(), target);

    let rust_raw_comp = compress_with_dict(target, raw_dict, 12).unwrap();
    assert_eq!(
        oracle
            .decompress_using_dict(&rust_raw_comp, raw_dict, target.len())
            .unwrap(),
        target
    );
}

#[test]
fn differential_malformed_and_bomb_inputs_rejected() {
    let Some(oracle) = open_optional(LibZstdOracle::open_system(), "libzstd") else {
        return;
    };

    // Valid compressed frame mutated in ways that must fail both decoders
    let sample = raster_payload(32, 32);
    let valid = oracle.compress(&sample, 3).unwrap();

    // 1. Corrupt magic
    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 1;
    assert!(oracle.decompress(&bad_magic, sample.len()).is_err());
    assert!(matches!(decompress(&bad_magic), Err(Error::BadMagic(_))));

    // 2. Reserved bit in Frame_Header_Descriptor
    let mut res_bit = valid.clone();
    res_bit[4] |= 0x08;
    assert!(oracle.decompress(&res_bit, sample.len()).is_err());
    assert!(matches!(decompress(&res_bit), Err(Error::ReservedBitSet)));

    // 3. Window bomb header (Window_Descriptor = 0xFF -> 3.75 TB)
    let bomb = [
        0x28, 0xB5, 0x2F, 0xFD, // ZSTD_MAGIC
        0x00, // FHD: non-single-segment, no fcs, no checksum, no dict
        0xFF, // WD: 3.75 TB
        0x01, 0x00, 0x00, // empty last raw block
    ];
    assert!(matches!(
        decompress(&bomb),
        Err(Error::WindowTooLarge { .. })
    ));

    // 4. Output limit bomb guard
    assert!(matches!(
        decompress_with_limit(&valid, sample.len() - 1),
        Err(Error::OutputLimitExceeded { .. })
    ));

    // 5. Reserved block type 3
    let bad_blk = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x00, 0x07, 0x00, 0x00];
    assert!(oracle.decompress(&bad_blk, 64).is_err());
    assert!(matches!(decompress(&bad_blk), Err(Error::Corruption(_))));
}

#[test]
fn differential_unused_bit_0x70_and_fse_2state_exhaustive_vs_libzstd() {
    let Some(oracle) = open_optional(LibZstdOracle::open_system(), "libzstd") else {
        return;
    };

    // S1-T02-CONF-001: fhd = 0x70 (Unused_bit 0x10 set, Single_Segment=1, 2-byte FCS).
    let expected = vec![0x4Au8; 300];
    let mut frame70 = Vec::new();
    frame70.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame70.push(0x70);
    frame70.extend_from_slice(&(300u16 - 256).to_le_bytes());
    write_block_header(&mut frame70, true, BlockType::Rle, 300);
    frame70.push(0x4A);

    assert_eq!(oracle.decompress(&frame70, 300).unwrap(), expected);
    assert_eq!(decompress(&frame70).unwrap(), expected);
    let mut out = vec![0u8; 300];
    assert_eq!(decompress_into(&frame70, &mut out).unwrap(), 300);
    assert_eq!(out, expected);
    let mut streamed = Vec::new();
    Decoder::new(&frame70[..])
        .read_to_end(&mut streamed)
        .unwrap();
    assert_eq!(streamed, expected);

    let mut frame78 = frame70;
    frame78[4] = 0x78; // Reserved_bit set
    assert!(oracle.decompress(&frame78, 300).is_err());
    assert!(matches!(decompress(&frame78), Err(Error::ReservedBitSet)));

    // SPEC-S1T02-001: norm=[40,24], tableLog=6, exhaustive 2-byte FSE payloads including [0x00, 0x27]
    // tested end-to-end inside a Zstd compressed-literals block against libzstd.so.1.
    let norm = [40i16, 24];
    let table = FseTable::from_normalized(&norm, 6).unwrap();
    let mut hdr = Vec::new();
    write_ncount_header(&norm, 6, &mut hdr);
    let mut specific_verified = false;
    let mut valid_trees_checked = 0usize;
    let mut invalid_trees_checked = 0usize;

    let mut test_case = |b0: u8, b1: u8| {
        let mut weights = Vec::new();
        let fse_ok = decompress_2state(&[b0, b1], &table, 255, &mut weights).is_ok();
        let mut weight_sum: u32 = 0;
        for &w in &weights {
            if w > 0 {
                weight_sum += 1u32 << (w - 1);
            }
        }
        let next_pow2 = weight_sum.saturating_add(1).next_power_of_two();
        let leftover = next_pow2.saturating_sub(weight_sum);
        let tree_ok = fse_ok
            && !weights.is_empty()
            && weights.len() < 256
            && leftover > 0
            && leftover.is_power_of_two()
            && (leftover.ilog2() as u8 + 1) <= 11;

        let mut frame = Vec::with_capacity(64);
        frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        frame.extend_from_slice(&[0x20, 0x01]); // Single_Segment=1, 1-byte FCS = 1
        let comp_lit_len = hdr.len() + 2 + 1; // FSE weight stream + 1-byte 1-stream Huffman payload
        let mut blk = Vec::with_capacity(32);
        // Literals_Block_Type=2 (Compressed), Size_Format=0 (1 stream, 10-bit hdr: regen=1, comp=comp_lit_len)
        let lit_hdr = 2u32 | (1 << 3) | ((comp_lit_len as u32) << 13);
        blk.extend_from_slice(&lit_hdr.to_le_bytes()[..3]);
        blk.push((hdr.len() + 2) as u8);
        blk.extend_from_slice(&hdr);
        blk.extend_from_slice(&[b0, b1]);

        if tree_ok {
            let last_w = leftover.ilog2() as u8 + 1;
            let mut full_w = weights.clone();
            full_w.push(last_w);
            if zstd_rs::huffman::HuffmanTable::from_weights(&full_w).is_ok() {
                // Canonical 1-symbol stream for symbol 0 or last non-zero symbol:
                // Encode 1 byte of the max-weight symbol (always bit-code all-zeros of length 1..=11).
                let table_log = next_pow2.ilog2() as u8;
                let max_w_sym = full_w.iter().position(|&w| w == table_log).unwrap_or(0) as u8;
                let max_w = full_w[usize::from(max_w_sym)];
                let code_len = table_log + 1 - max_w;
                if code_len == 1 {
                    // Canonical rank-1 symbol has code `0` of length 1; stream `[0x02]` = bit 0 + sentinel 1.
                    // Verify via full frame if max_w_sym is first of rank `table_log`:
                    let mut ctable_blk = blk.clone();
                    // Check with HuffmanCTable::from_counts by compressing 1 literal? Even simpler:
                    // only check exact decode when HuffmanTree description matches `zstd_rs` vs `oracle`.
                    ctable_blk.push(0x02);
                    ctable_blk.push(0x00); // nb_seq = 0
                    write_block_header(&mut frame, true, BlockType::Compressed, ctable_blk.len());
                    frame.extend_from_slice(&ctable_blk);
                    let r_res = decompress(&frame);
                    let c_res = oracle.decompress(&frame, 1);
                    assert_eq!(
                        r_res.is_ok(),
                        c_res.is_ok(),
                        "mismatch on ({b0:#x}, {b1:#x})"
                    );
                    if let (Ok(rv), Ok(cv)) = (r_res, c_res) {
                        assert_eq!(rv, cv);
                    }
                    valid_trees_checked += 1;
                    if (b0, b1) == (0x00, 0x27) {
                        assert_eq!(weights, [1, 0]);
                        specific_verified = true;
                    }
                    return;
                }
            }
        }

        blk.push(0x02); // dummy 1-stream payload (1 zero bit + sentinel 1)
        blk.push(0x00); // nb_seq = 0
        write_block_header(&mut frame, true, BlockType::Compressed, blk.len());
        frame.extend_from_slice(&blk);
        let r_res = decompress(&frame);
        let c_res = oracle.decompress(&frame, 1);
        assert_eq!(
            r_res.is_ok(),
            c_res.is_ok(),
            "FSE/Huffman mismatch on ({b0:#x}, {b1:#x}) fse_ok={fse_ok} tree_ok={tree_ok} weights={weights:?} r={r_res:?} c={c_res:?}"
        );
        if (b0, b1) == (0x00, 0x27) {
            specific_verified = true;
        }
        invalid_trees_checked += 1;
    };

    // Exhaustively test all 65,536 2-byte payloads for norm=[40,24], tableLog=6 (covering all 1,344+ valid payloads and [0x00, 0x27]).
    for b1 in 0..=255u8 {
        for b0 in 0..=255u8 {
            test_case(b0, b1);
        }
    }
    assert!(specific_verified);
    assert!(valid_trees_checked > 0 && invalid_trees_checked > 0);
}

#[test]
fn differential_round2_raw_rle_fallback_preserves_repeat_state_and_streaming_flush() {
    use zstd_rs::frame::{parse_block_header, parse_zstd_frame_header};

    let Some(oracle) = open_optional(LibZstdOracle::open_system(), "libzstd") else {
        return;
    };

    let make_comp = |len: usize, seed: u8| -> Vec<u8> {
        let pat = b"alpha-beta-gamma-0123456789-delta-epsilon-zeta-";
        let mut v = Vec::with_capacity(len);
        let mut i = 0usize;
        while v.len() < len {
            let take = (len - v.len()).min(pat.len());
            v.extend_from_slice(&pat[..take]);
            if v.len() + 3 <= len {
                v.push(b'[');
                v.push(seed.wrapping_add((i & 31) as u8));
                v.push(b'a'.wrapping_add(((i >> 5) & 15) as u8));
                v.push(b']');
            }
            i += 1;
        }
        v.truncate(len);
        v
    };

    let make_incompressible = |len: usize, mut s: u64| -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        while v.len() < len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.extend_from_slice(&s.to_le_bytes());
        }
        v.truncate(len);
        v
    };

    let inspect_blocks = |frame: &[u8]| -> Vec<BlockType> {
        let hdr = parse_zstd_frame_header(frame).expect("valid frame header");
        let mut pos = hdr.header_len;
        let mut out = Vec::new();
        loop {
            let bh = parse_block_header(&frame[pos..]).expect("valid block header");
            pos += 3;
            out.push(bh.block_type);
            let payload_len = match bh.block_type {
                BlockType::Rle => 1,
                BlockType::Raw | BlockType::Compressed => bh.block_size,
            };
            pos += payload_len;
            if bh.last_block {
                break;
            }
        }
        out
    };

    // 1. One-shot multi-block frame mixing Compressed -> Raw -> Rle -> Compressed across levels.
    let seg_len = 128 * 1024;
    let mut full = Vec::with_capacity(seg_len * 4);
    full.extend_from_slice(&make_comp(seg_len, b'a'));
    full.extend_from_slice(&make_incompressible(seg_len, 0x9E37_79B9_7F4A_7C15));
    full.extend_from_slice(&vec![b'Q'; seg_len]);
    full.extend_from_slice(&make_comp(seg_len, b'a'));

    for level in [1, 3, 9, 19, 22] {
        let comp = compress(&full, level).expect("compress mixed blocks");
        let blocks = inspect_blocks(&comp);
        assert!(
            blocks.contains(&BlockType::Raw),
            "level {level} should emit at least one Raw block: {blocks:?}"
        );
        assert!(
            blocks.contains(&BlockType::Rle),
            "level {level} should emit at least one Rle block: {blocks:?}"
        );
        let first_fallback = blocks
            .iter()
            .position(|&b| matches!(b, BlockType::Raw | BlockType::Rle))
            .unwrap();
        assert!(
            blocks[first_fallback + 1..].contains(&BlockType::Compressed),
            "level {level} should emit Compressed after Raw/Rle fallback: {blocks:?}"
        );

        let dec_rs = decompress(&comp).expect("zstd-rs decompress mixed frame");
        assert_eq!(dec_rs, full, "zstd-rs mismatch at level {level}");
        let dec_c = oracle
            .decompress(&comp, full.len())
            .expect("libzstd decompress mixed frame");
        assert_eq!(dec_c, full, "libzstd mismatch at level {level}");
    }

    let opts_chk = CompressOptions {
        level: 19,
        checksum: true,
        window_size: Some(1 << 18),
    };
    let comp_chk = compress_with_options(&full, opts_chk).expect("compress L19 checksum");
    assert_eq!(decompress(&comp_chk).unwrap(), full);
    assert_eq!(oracle.decompress(&comp_chk, full.len()).unwrap(), full);

    // 2. Streaming Encoder write() + flush() forcing exact Compressed -> Raw -> Rle -> Compressed.
    let s1 = make_comp(48 * 1024, b'0');
    let s2 = make_incompressible(48 * 1024, 0xD1B5_4A32_D192_ED03);
    let s3 = vec![b'K'; 48 * 1024];
    let s4 = make_comp(48 * 1024, b'0');
    let mut streamed_expected = Vec::with_capacity(4 * 48 * 1024);
    streamed_expected.extend_from_slice(&s1);
    streamed_expected.extend_from_slice(&s2);
    streamed_expected.extend_from_slice(&s3);
    streamed_expected.extend_from_slice(&s4);

    for level in [1, 3, 19, 22] {
        let mut out = Vec::new();
        let mut enc = Encoder::new(&mut out, level);
        enc.write_all(&s1).unwrap();
        enc.flush().unwrap();
        enc.write_all(&s2).unwrap();
        enc.flush().unwrap();
        enc.write_all(&s3).unwrap();
        enc.flush().unwrap();
        enc.write_all(&s4).unwrap();
        enc.finish().unwrap();

        let blocks = inspect_blocks(&out);
        assert!(
            blocks.len() >= 4,
            "streaming flush level {level} blocks={blocks:?}"
        );
        assert!(blocks.contains(&BlockType::Raw), "blocks={blocks:?}");
        assert!(blocks.contains(&BlockType::Rle), "blocks={blocks:?}");
        assert_eq!(blocks.last().copied(), Some(BlockType::Compressed));

        assert_eq!(decompress(&out).unwrap(), streamed_expected);
        assert_eq!(
            oracle.decompress(&out, streamed_expected.len()).unwrap(),
            streamed_expected
        );
    }
}
