// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Black-box differential tests comparing `jbig1-rs` against system `libtiff.so.6`
//! (`COMPRESSION_JBIG = 34661`).

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::{DynError, DynLibrary};
use jbig1_rs::{
    AtMoveEvent, BitPlane, EncodeConfig, decode_bie, decode_t85_strip, encode_bie,
    encode_t85_strip, marker, options, order,
};

const SYSTEM_LIBTIFF_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libtiff.so.6",
    "/usr/lib/aarch64-linux-gnu/libtiff.so.6",
    "/usr/lib64/libtiff.so.6",
    "/usr/lib/libtiff.so.6",
    "libtiff.so.6",
];

const TIFFTAG_IMAGEWIDTH: u32 = 256;
const TIFFTAG_IMAGELENGTH: u32 = 257;
const TIFFTAG_BITSPERSAMPLE: u32 = 258;
const TIFFTAG_COMPRESSION: u32 = 259;
const COMPRESSION_JBIG: u32 = 34661;
const TIFFTAG_PHOTOMETRIC: u32 = 262;
const PHOTOMETRIC_MINISWHITE: u32 = 0;
const PHOTOMETRIC_MINISBLACK: u32 = 1;
const TIFFTAG_SAMPLESPERPIXEL: u32 = 277;
const TIFFTAG_ROWSPERSTRIP: u32 = 278;
const TIFFTAG_PLANARCONFIG: u32 = 284;
const PLANARCONFIG_CONTIG: u32 = 1;
const TIFFTAG_FILLORDER: u32 = 266;
const FILLORDER_MSB2LSB: u32 = 1;
const FILLORDER_LSB2MSB: u32 = 2;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_temp_tiff(tag: &str) -> PathBuf {
    let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("jbig1_rs_oracle_{tag}_{pid}_{n}.tif"))
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TiffOracle {
    lib: DynLibrary,
    open: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void,
    close: unsafe extern "C" fn(*mut c_void),
    set_field: unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int,
    write_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    read_encoded_strip: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    write_raw_strip: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    read_raw_strip: unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize,
    strip_size: unsafe extern "C" fn(*mut c_void) -> isize,
    raw_strip_size: unsafe extern "C" fn(*mut c_void, u32) -> isize,
    is_codec_configured: unsafe extern "C" fn(u16) -> c_int,
}

impl TiffOracle {
    fn open_optional() -> Option<Self> {
        let lib = match DynLibrary::open_first(SYSTEM_LIBTIFF_CANDIDATES) {
            Ok(lib) => lib,
            Err(err)
                if std::env::var("LIBTIFF_ORACLE_OPTIONAL")
                    .is_ok_and(|v| !v.is_empty() && v != "0") =>
            {
                eprintln!("Skipping optional libtiff oracle test: {err}");
                return None;
            }
            Err(err) => panic!("system libtiff.so.6 must be installed: {err}"),
        };

        let resolve = |name: &str| -> Result<*mut c_void, DynError> { lib.resolve_raw(name) };
        let open_ptr = resolve("TIFFOpen").unwrap();
        let close_ptr = resolve("TIFFClose").unwrap();
        let set_ptr = resolve("TIFFSetField").unwrap();
        let wes_ptr = resolve("TIFFWriteEncodedStrip").unwrap();
        let res_ptr = resolve("TIFFReadEncodedStrip").unwrap();
        let wrs_ptr = resolve("TIFFWriteRawStrip").unwrap();
        let rrs_ptr = resolve("TIFFReadRawStrip").unwrap();
        let ss_ptr = resolve("TIFFStripSize").unwrap();
        let rss_ptr = resolve("TIFFRawStripSize").unwrap();
        let icc_ptr = resolve("TIFFIsCODECConfigured").unwrap();

        let oracle = unsafe {
            Self {
                open: core::mem::transmute_copy(&open_ptr),
                close: core::mem::transmute_copy(&close_ptr),
                set_field: core::mem::transmute_copy(&set_ptr),
                write_encoded_strip: core::mem::transmute_copy(&wes_ptr),
                read_encoded_strip: core::mem::transmute_copy(&res_ptr),
                write_raw_strip: core::mem::transmute_copy(&wrs_ptr),
                read_raw_strip: core::mem::transmute_copy(&rrs_ptr),
                strip_size: core::mem::transmute_copy(&ss_ptr),
                raw_strip_size: core::mem::transmute_copy(&rss_ptr),
                is_codec_configured: core::mem::transmute_copy(&icc_ptr),
                lib,
            }
        };

        #[allow(clippy::cast_possible_truncation)]
        if unsafe { (oracle.is_codec_configured)(COMPRESSION_JBIG as u16) } == 0 {
            if std::env::var("LIBTIFF_ORACLE_OPTIONAL").is_ok_and(|v| !v.is_empty() && v != "0") {
                eprintln!("Skipping optional libtiff oracle: JBIG codec not configured");
                return None;
            }
            panic!("libtiff.so.6 does not have JBIG (34661) configured");
        }
        Some(oracle)
    }

    fn encode_strip(
        &self,
        raw_pixels: &[u8],
        width: u32,
        height: u32,
        photometric: u32,
    ) -> Vec<u8> {
        let path = next_temp_tiff("enc");
        let _guard = TempFileGuard(path.clone());
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let c_w = CString::new("w").unwrap();
        let c_r = CString::new("r").unwrap();

        unsafe {
            let tif = (self.open)(c_path.as_ptr(), c_w.as_ptr());
            assert!(!tif.is_null(), "TIFFOpen(w) failed");
            assert_eq!((self.set_field)(tif, TIFFTAG_IMAGEWIDTH, width), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_IMAGELENGTH, height), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_BITSPERSAMPLE, 1u32), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_SAMPLESPERPIXEL, 1u32), 1);
            assert_eq!(
                (self.set_field)(tif, TIFFTAG_COMPRESSION, COMPRESSION_JBIG),
                1
            );
            assert_eq!((self.set_field)(tif, TIFFTAG_PHOTOMETRIC, photometric), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_ROWSPERSTRIP, height), 1);
            assert_eq!(
                (self.set_field)(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG),
                1
            );

            let mut buf = raw_pixels.to_vec();
            let written = (self.write_encoded_strip)(
                tif,
                0,
                buf.as_mut_ptr().cast::<c_void>(),
                buf.len().cast_signed(),
            );
            assert_eq!(
                written,
                buf.len().cast_signed(),
                "TIFFWriteEncodedStrip failed"
            );
            (self.close)(tif);

            let tif_r = (self.open)(c_path.as_ptr(), c_r.as_ptr());
            assert!(!tif_r.is_null(), "TIFFOpen(r) failed");
            let raw_sz = (self.raw_strip_size)(tif_r, 0);
            assert!(raw_sz > 0, "TIFFRawStripSize returned {raw_sz}");
            let mut raw = vec![0u8; raw_sz.cast_unsigned()];
            let rd = (self.read_raw_strip)(tif_r, 0, raw.as_mut_ptr().cast::<c_void>(), raw_sz);
            assert_eq!(rd, raw_sz, "TIFFReadRawStrip failed");
            (self.close)(tif_r);
            raw
        }
    }

    fn decode_raw_strip(
        &self,
        bie_bytes: &[u8],
        width: u32,
        height: u32,
        photometric: u32,
    ) -> Option<Vec<u8>> {
        let path = next_temp_tiff("dec");
        let _guard = TempFileGuard(path.clone());
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let c_w = CString::new("w").unwrap();
        let c_r = CString::new("r").unwrap();

        unsafe {
            let tif = (self.open)(c_path.as_ptr(), c_w.as_ptr());
            assert!(!tif.is_null(), "TIFFOpen(w) failed");
            assert_eq!((self.set_field)(tif, TIFFTAG_IMAGEWIDTH, width), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_IMAGELENGTH, height), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_BITSPERSAMPLE, 1u32), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_SAMPLESPERPIXEL, 1u32), 1);
            assert_eq!(
                (self.set_field)(tif, TIFFTAG_COMPRESSION, COMPRESSION_JBIG),
                1
            );
            assert_eq!((self.set_field)(tif, TIFFTAG_PHOTOMETRIC, photometric), 1);
            assert_eq!((self.set_field)(tif, TIFFTAG_ROWSPERSTRIP, height), 1);
            assert_eq!(
                (self.set_field)(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG),
                1
            );

            let mut raw = bie_bytes.to_vec();
            let wr = (self.write_raw_strip)(
                tif,
                0,
                raw.as_mut_ptr().cast::<c_void>(),
                raw.len().cast_signed(),
            );
            assert_eq!(wr, raw.len().cast_signed(), "TIFFWriteRawStrip failed");
            (self.close)(tif);

            let tif_r = (self.open)(c_path.as_ptr(), c_r.as_ptr());
            assert!(!tif_r.is_null(), "TIFFOpen(r) failed");
            let strip_sz = (self.strip_size)(tif_r);
            assert!(strip_sz > 0);
            let mut decoded = vec![0u8; strip_sz.cast_unsigned()];
            let rd = (self.read_encoded_strip)(
                tif_r,
                0,
                decoded.as_mut_ptr().cast::<c_void>(),
                strip_sz,
            );
            (self.close)(tif_r);
            if rd < 0 {
                None
            } else {
                decoded.truncate(rd.cast_unsigned());
                Some(decoded)
            }
        }
    }
}

fn lcg_image(width: u32, height: u32, seed: u64, threshold: u8) -> Vec<u8> {
    let mut plane = BitPlane::new(width, height);
    let mut state = seed;
    for y in 0..height as usize {
        for x in 0..width as usize {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let v = ((state >> 56) as u8) < threshold;
            if v {
                plane.set(x, y, 1);
            }
        }
    }
    plane.data
}

#[test]
fn probe_libtiff_jbig_interoperability() {
    let Some(oracle) = TiffOracle::open_optional() else {
        return;
    };

    // 1. Small deterministic pattern: check libtiff BIE header and decode compatibility.
    let w = 16u32;
    let h = 8u32;
    let pixels = vec![
        0xAAu8, 0x55, 0xFF, 0x00, 0xF0, 0x0F, 0xCC, 0x33, 0x81, 0x42, 0x24, 0x18, 0x7E, 0xBD, 0xDB,
        0xE7,
    ];
    assert_eq!(pixels.len(), (w as usize / 8) * h as usize);

    let c_bie_black = oracle.encode_strip(&pixels, w, h, PHOTOMETRIC_MINISBLACK);
    let c_bie_white = oracle.encode_strip(&pixels, w, h, PHOTOMETRIC_MINISWHITE);
    assert_eq!(c_bie_black, c_bie_white);
    let c_bie_rev: Vec<u8> = c_bie_black.iter().map(|b| b.reverse_bits()).collect();

    // Check what FillOrder=LSB2MSB does in libtiff vs default MSB2LSB
    {
        let path = next_temp_tiff("fill2");
        let _guard = TempFileGuard(path.clone());
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let c_w = CString::new("w").unwrap();
        let c_r = CString::new("r").unwrap();
        unsafe {
            for (idx, fill_order) in [FILLORDER_MSB2LSB, FILLORDER_LSB2MSB]
                .into_iter()
                .enumerate()
            {
                let p = if idx == 0 {
                    next_temp_tiff("fill1")
                } else {
                    path.clone()
                };
                let _g = TempFileGuard(p.clone());
                let cp = CString::new(p.to_str().unwrap()).unwrap();
                let tif = (oracle.open)(cp.as_ptr(), c_w.as_ptr());
                assert_eq!((oracle.set_field)(tif, TIFFTAG_IMAGEWIDTH, w), 1);
                assert_eq!((oracle.set_field)(tif, TIFFTAG_IMAGELENGTH, h), 1);
                assert_eq!((oracle.set_field)(tif, TIFFTAG_BITSPERSAMPLE, 1u32), 1);
                assert_eq!((oracle.set_field)(tif, TIFFTAG_SAMPLESPERPIXEL, 1u32), 1);
                assert_eq!(
                    (oracle.set_field)(tif, TIFFTAG_COMPRESSION, COMPRESSION_JBIG),
                    1
                );
                assert_eq!(
                    (oracle.set_field)(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK),
                    1
                );
                assert_eq!((oracle.set_field)(tif, TIFFTAG_ROWSPERSTRIP, h), 1);
                assert_eq!(
                    (oracle.set_field)(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG),
                    1
                );
                assert_eq!((oracle.set_field)(tif, TIFFTAG_FILLORDER, fill_order), 1);
                let mut buf = pixels.clone();
                (oracle.write_encoded_strip)(
                    tif,
                    0,
                    buf.as_mut_ptr().cast::<c_void>(),
                    buf.len().cast_signed(),
                );
                (oracle.close)(tif);

                let tif_r = (oracle.open)(cp.as_ptr(), c_r.as_ptr());
                let raw_sz = (oracle.raw_strip_size)(tif_r, 0);
                let mut raw = vec![0u8; raw_sz.cast_unsigned()];
                (oracle.read_raw_strip)(tif_r, 0, raw.as_mut_ptr().cast::<c_void>(), raw_sz);
                (oracle.close)(tif_r);
                if fill_order == FILLORDER_LSB2MSB {
                    assert_eq!(raw, c_bie_rev);
                } else {
                    assert_eq!(raw, c_bie_black);
                }
            }
            let _ = c_path;
        }
    }

    // Decode libtiff's BIE (check whether raw or bit-reversed) with jbig1-rs
    let rust_from_c =
        decode_t85_strip(&c_bie_rev, w, h).expect("jbig1-rs must decode libtiff rev BIE");
    assert_eq!(
        rust_from_c, pixels,
        "jbig1-rs decode of libtiff 16x8 mismatch"
    );

    // Encode with jbig1-rs and decode via libtiff across all 4 (tpbon, lrltwo) combos
    for (tpbon, lrltwo) in [(false, false), (true, false), (false, true), (true, true)] {
        let r_bie = encode_t85_strip(&pixels, w, h, tpbon, lrltwo).unwrap();
        let r_bie_rev: Vec<u8> = r_bie.iter().map(|b| b.reverse_bits()).collect();
        let c_dec = oracle.decode_raw_strip(&r_bie_rev, w, h, PHOTOMETRIC_MINISBLACK);
        assert_eq!(
            c_dec.as_deref(),
            Some(pixels.as_slice()),
            "16x8 Rust->C mismatch (tpbon={tpbon}, lrltwo={lrltwo})"
        );
    }

    // 2. Large dense pseudo-random multi-density tests to exercise all 113 QM-coder states!
    for &(seed, thresh) in &[(4u64, 4u8), (3, 16), (2, 64), (1, 128), (5, 250), (6, 200)] {
        let lw = 257u32;
        let lh = 131u32;
        let data = lcg_image(lw, lh, seed, thresh);
        let c_bie: Vec<u8> = oracle
            .encode_strip(&data, lw, lh, PHOTOMETRIC_MINISBLACK)
            .into_iter()
            .map(u8::reverse_bits)
            .collect();
        let r_dec = decode_t85_strip(&c_bie, lw, lh).expect("jbig1-rs decode libtiff 257x131");
        assert_eq!(
            r_dec, data,
            "257x131 C->Rust mismatch (seed={seed}, thresh={thresh})"
        );
        for (tpbon, lrltwo) in [(false, false), (true, false), (false, true), (true, true)] {
            let r_bie: Vec<u8> = encode_t85_strip(&data, lw, lh, tpbon, lrltwo)
                .unwrap()
                .into_iter()
                .map(u8::reverse_bits)
                .collect();
            let c_dec = oracle.decode_raw_strip(&r_bie, lw, lh, PHOTOMETRIC_MINISBLACK);
            assert_eq!(
                c_dec.as_deref(),
                Some(data.as_slice()),
                "257x131 Rust->C mismatch (seed={seed}, tpbon={tpbon}, lrltwo={lrltwo})"
            );
        }
    }

    // 3. Test NEWLEN, COMMENT, Multi-stripe SDNORM/SDRST, and ATMOVE mid-stripe against libtiff!
    let mut cfg_vlen = EncodeConfig::t85(w, h, h, false, false);
    cfg_vlen.bih.yd = h * 2;
    cfg_vlen.bih.options |= options::VLENGTH;
    cfg_vlen.newlen_yd = Some(h);
    cfg_vlen.comments.push(b"clean-room tiff oracle".to_vec());
    let plane = BitPlane::from_raw(w, h, pixels.clone()).unwrap();
    let r_vlen = encode_bie(&[plane], &cfg_vlen).unwrap();
    let r_vlen_rev: Vec<u8> = r_vlen.iter().map(|b| b.reverse_bits()).collect();
    let c_vlen = oracle.decode_raw_strip(&r_vlen_rev, w, h, PHOTOMETRIC_MINISBLACK);
    assert_eq!(
        c_vlen.as_deref(),
        Some(pixels.as_slice()),
        "NEWLEN + COMMENT Rust->C mismatch"
    );

    // Verify multi-step ATMOVE sequence (y_at=0, y_at=20, reset (0,0) at y_at=35) with TPBON and LRLTWO!
    for (tpbon, lrltwo) in [(false, false), (true, false), (false, true), (true, true)] {
        let lw = 128u32;
        let lh = 48u32;
        let data = lcg_image(lw, lh, 7, 128);
        let plane = BitPlane::from_raw(lw, lh, data.clone()).unwrap();
        let mut cfg = EncodeConfig::t85(lw, lh, lh, tpbon, lrltwo);
        cfg.bih.mx = 8;
        cfg.bih.my = 0;
        cfg.at_moves = vec![
            jbig1_rs::AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 0,
                tx: 6,
                ty: 0,
            },
            jbig1_rs::AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 20,
                tx: 5,
                ty: 0,
            },
            jbig1_rs::AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 35,
                tx: 0,
                ty: 0,
            },
        ];
        let bie = encode_bie(&[plane], &cfg).unwrap();
        let rev: Vec<u8> = bie.iter().map(|b| b.reverse_bits()).collect();
        let dec = oracle.decode_raw_strip(&rev, lw, lh, PHOTOMETRIC_MINISBLACK);
        assert_eq!(
            dec.as_deref(),
            Some(data.as_slice()),
            "ATMOVE multi-event sequence mismatch (tpbon={tpbon}, lrltwo={lrltwo})"
        );
    }

    // 4. Multi-stripe (l0=32 on 257x131) with SDNORM and SDRST
    {
        let lw = 257u32;
        let lh = 131u32;
        let data = lcg_image(lw, lh, 1, 128);
        let plane = BitPlane::from_raw(lw, lh, data.clone()).unwrap();
        let mut cfg_ms = EncodeConfig::t85(lw, lh, 32, true, true);
        let bie_norm = encode_bie(std::slice::from_ref(&plane), &cfg_ms).unwrap();
        let dec_norm = oracle.decode_raw_strip(
            &bie_norm
                .iter()
                .map(|b| b.reverse_bits())
                .collect::<Vec<_>>(),
            lw,
            lh,
            PHOTOMETRIC_MINISBLACK,
        );
        assert_eq!(dec_norm.as_deref(), Some(data.as_slice()));

        cfg_ms.reset_stripes = vec![(0, 0, 1), (0, 0, 3)];
        let bie_rst = encode_bie(&[plane], &cfg_ms).unwrap();
        let dec_rst = oracle.decode_raw_strip(
            &bie_rst.iter().map(|b| b.reverse_bits()).collect::<Vec<_>>(),
            lw,
            lh,
            PHOTOMETRIC_MINISBLACK,
        );
        assert_eq!(dec_rst.as_deref(), Some(data.as_slice()));
    }
}

#[test]
fn oracle_differential_layers_d1_and_d2_interop() {
    let Some(oracle) = TiffOracle::open_optional() else {
        return;
    };

    // 1. All-black 16x8 d=1 (explicit S1-T04-CONF-001 reproducer) + d=2
    let black = vec![0xFFu8; 16];
    let black_plane = BitPlane::from_raw(16, 8, black.clone()).unwrap();
    for d in [1u8, 2] {
        for tpbon in [false, true] {
            for lrltwo in [false, true] {
                let mut opts = if tpbon { options::TPBON } else { 0 };
                if lrltwo {
                    opts |= options::LRLTWO;
                }
                let cfg = EncodeConfig::t82(16, 8, 1, 0, d, 4, 0, opts);
                let bie = encode_bie(std::slice::from_ref(&black_plane), &cfg).unwrap();
                let rev: Vec<u8> = bie.iter().map(|b| b.reverse_bits()).collect();
                let c_dec = oracle.decode_raw_strip(&rev, 16, 8, PHOTOMETRIC_MINISBLACK);
                assert_eq!(
                    c_dec.as_deref(),
                    Some(black.as_slice()),
                    "all-black 16x8 d={d} tpbon={tpbon} lrltwo={lrltwo}"
                );
            }
        }
    }

    // 2. Non-power-of-2 dimensions, multi-stripe, orders 0..3 & SEQ variants, d=1 & d=2
    for &(w, h, d, l0) in &[
        (16u32, 8u32, 1u8, 8u32),
        (17, 13, 1, 4),
        (67, 45, 1, 4),
        (67, 45, 2, 4),
        (257, 131, 1, 16),
        (257, 131, 2, 16),
    ] {
        for &(seed, thresh) in &[(11u64, 48u8), (22, 128), (33, 216)] {
            let data = lcg_image(w, h, seed, thresh);
            let plane = BitPlane::from_raw(w, h, data.clone()).unwrap();
            for ord in [0, order::ILEAVE, order::ILEAVE | order::SMID] {
                for &(tpbon, lrltwo) in &[(false, false), (true, false), (true, true)] {
                    let mut opts = if tpbon { options::TPBON } else { 0 };
                    if lrltwo {
                        opts |= options::LRLTWO;
                    }
                    let cfg = EncodeConfig::t82(w, h, 1, 0, d, l0, ord, opts);
                    let bie = encode_bie(std::slice::from_ref(&plane), &cfg).unwrap();
                    let rev: Vec<u8> = bie.iter().map(|b| b.reverse_bits()).collect();
                    let c_dec = oracle.decode_raw_strip(&rev, w, h, PHOTOMETRIC_MINISBLACK);
                    assert_eq!(
                        c_dec.as_deref(),
                        Some(data.as_slice()),
                        "{w}x{h} d={d} l0={l0} ord={ord} tpbon={tpbon} lrltwo={lrltwo}"
                    );
                    assert_eq!(decode_bie(&bie).unwrap().planes, vec![plane.clone()]);
                }
            }
        }
    }

    // 3. d=1 with SDRST stripe resets + legal differential ATMOVE against libtiff.so.6
    let data = lcg_image(67, 45, 99, 128);
    let plane = BitPlane::from_raw(67, 45, data.clone()).unwrap();
    let mut cfg_d1_fx = EncodeConfig::t82(67, 45, 1, 0, 1, 2, 0, options::TPBON);
    cfg_d1_fx.bih.mx = 8;
    cfg_d1_fx.bih.my = 0;
    cfg_d1_fx.reset_stripes = vec![(0, 0, 1), (0, 1, 1), (0, 1, 3)];
    cfg_d1_fx.at_moves = vec![AtMoveEvent {
        plane: 0,
        layer: 1,
        stripe: 0,
        y_at: 1,
        tx: 4,
        ty: 0,
    }];
    let bie_d1_fx = encode_bie(std::slice::from_ref(&plane), &cfg_d1_fx).unwrap();
    let rev_d1_fx: Vec<u8> = bie_d1_fx.iter().map(|b| b.reverse_bits()).collect();
    let c_d1_fx = oracle.decode_raw_strip(&rev_d1_fx, 67, 45, PHOTOMETRIC_MINISBLACK);
    assert_eq!(
        c_d1_fx.as_deref(),
        Some(data.as_slice()),
        "d=1 SDRST + ATMOVE mismatch against libtiff"
    );
}

#[test]
fn oracle_repro_trailing_data_d0_dplast_and_sdrst_l0_1() {
    let Some(oracle) = TiffOracle::open_optional() else {
        return;
    };

    // Exact 55-byte trailing_data.bie (14x18, extra SDNORM chunks after stripe 0)
    let trailing_data_bie: &[u8] = &[
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00, 0x12, 0x00, 0xff, 0x02,
        0x00, 0x00, 0x02, 0x08, 0x00, 0x03, 0x1c, 0xfa, 0x47, 0xdd, 0xff, 0x02, 0xc3, 0xc0, 0xf4,
        0x10, 0xff, 0x02, 0xb0, 0xf7, 0x40, 0xff, 0x02, 0x6f, 0xa2, 0xff, 0x02, 0x16, 0xff, 0x02,
        0xff, 0x02, 0xfb, 0x02, 0xdb, 0xff, 0x02, 0x27, 0xff, 0x02,
    ];
    let tr_rev: Vec<u8> = trailing_data_bie.iter().map(|b| b.reverse_bits()).collect();
    let c_tr = oracle
        .decode_raw_strip(&tr_rev, 14, 18, PHOTOMETRIC_MINISBLACK)
        .expect("libtiff accepts trailing SDNORM data");
    let r_tr =
        decode_t85_strip(trailing_data_bie, 14, 18).expect("jbig1-rs accepts trailing SDNORM data");
    assert_eq!(r_tr, c_tr, "trailing_data.bie mismatch vs libtiff");

    // Exact 63-byte sdrst_l0_1_3line_10x14.bie (10x14, l0=1, 3-line, SDRST on stripes 0, 4, 8)
    let sdrst_l0_1_bie: &[u8] = &[
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00,
        0x01, 0x08, 0x00, 0x00, 0x00, 0xd0, 0x80, 0xff, 0x03, 0xd0, 0x80, 0xff, 0x02, 0xc9, 0xff,
        0x02, 0xc9, 0xff, 0x02, 0xff, 0x03, 0xd0, 0x80, 0xff, 0x02, 0xc9, 0xff, 0x02, 0xc9, 0xff,
        0x03, 0xe9, 0x70, 0xff, 0x02, 0xdf, 0xff, 0x02, 0xe1, 0x80, 0xff, 0x02, 0xff, 0x02, 0xff,
        0x02, 0xff, 0x02,
    ];
    let rst_rev: Vec<u8> = sdrst_l0_1_bie.iter().map(|b| b.reverse_bits()).collect();
    let c_rst = oracle
        .decode_raw_strip(&rst_rev, 10, 14, PHOTOMETRIC_MINISBLACK)
        .expect("libtiff decodes sdrst_l0_1_3line_10x14");
    let r_rst =
        decode_t85_strip(sdrst_l0_1_bie, 10, 14).expect("jbig1-rs decodes sdrst_l0_1_3line_10x14");
    assert_eq!(r_rst, c_rst, "sdrst_l0_1_3line_10x14 mismatch vs libtiff");

    // Trailing 0x00 padding + d=0 DPLAST interop against libtiff
    let pixels = lcg_image(32, 16, 42, 128);
    let mut padded = encode_t85_strip(&pixels, 32, 16, true, false).unwrap();
    padded[19] |= options::DPON | options::DPPRIV | options::DPLAST;
    padded.extend_from_slice(&[0u8; 4]);
    assert_eq!(decode_t85_strip(&padded, 32, 16).unwrap(), pixels);
    let pad_rev: Vec<u8> = padded.iter().map(|b| b.reverse_bits()).collect();
    let c_pad = oracle.decode_raw_strip(&pad_rev, 32, 16, PHOTOMETRIC_MINISBLACK);
    assert_eq!(c_pad.as_deref(), Some(pixels.as_slice()));

    // S1-T04-CONF-R2-002: trailing ABORT, lone 0xFF, trailing ATMOVE, and trailing pad garbage
    let base_32x16 = encode_t85_strip(&pixels, 32, 16, true, false).unwrap();
    for tail in [
        vec![marker::ESC, marker::ABORT],
        vec![marker::ESC],
        vec![marker::ESC, marker::ATMOVE, 0, 0, 0, 0, 3, 0],
        vec![0x42, 0x11, marker::ESC, marker::RESERVE, 0x99],
    ] {
        let mut s = base_32x16.clone();
        s.extend_from_slice(&tail);
        let s_rev: Vec<u8> = s.iter().map(|b| b.reverse_bits()).collect();
        let c_dec = oracle
            .decode_raw_strip(&s_rev, 32, 16, PHOTOMETRIC_MINISBLACK)
            .expect("libtiff accepts trailing data after completed image");
        let r_dec = decode_t85_strip(&s, 32, 16)
            .expect("jbig1-rs accepts trailing data after completed image");
        assert_eq!(r_dec, c_dec);
        assert_eq!(r_dec, pixels);
    }

    // S1-T04-CONF-R2-001 / SPEC-S1T04-R2-001: valid narrow/tall L0=1 T.85 strips
    for &(lw, lh, seed) in &[(8u32, 2000u32, 101u64), (64, 2000, 202), (1, 5000, 303)] {
        let data = lcg_image(lw, lh, seed, 96);
        let plane = BitPlane::from_raw(lw, lh, data.clone()).unwrap();
        let cfg = EncodeConfig::t85(lw, lh, 1, true, false);
        let bie = encode_bie(&[plane], &cfg).unwrap();
        let rev: Vec<u8> = bie.iter().map(|b| b.reverse_bits()).collect();
        let c_dec = oracle
            .decode_raw_strip(&rev, lw, lh, PHOTOMETRIC_MINISBLACK)
            .expect("libtiff decodes L0=1 narrow/tall strip");
        let r_dec = decode_t85_strip(&bie, lw, lh)
            .expect("jbig1-rs decode_t85_strip decodes L0=1 narrow/tall strip");
        assert_eq!(r_dec, c_dec, "{lw}x{lh} L0=1 mismatch vs libtiff");
        assert_eq!(r_dec, data, "{lw}x{lh} L0=1 mismatch vs source");
    }
}

#[test]
fn verify_bug_codec_002_libjbig_abort_27b() {
    const ABORT_27B: [u8; 27] = [
        0x00, 0x00, 0x01, 0x00, 0xff, 0x05, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0xfc, 0x0b, 0x00,
        0x00, 0x00, 0x33, 0x00, 0x00, 0x00, 0x02, 0x08, 0x00, 0x0d, 0x28, 0xff,
    ];

    if std::env::var_os("JBIG1_RS_BUG_CODEC_002_CHILD").is_some() {
        let Some(oracle) = TiffOracle::open_optional() else {
            return;
        };
        let rev: Vec<u8> = ABORT_27B.iter().map(|b| b.reverse_bits()).collect();
        let _ = oracle.decode_raw_strip(&rev, 17, 1, PHOTOMETRIC_MINISBLACK);
        return;
    }

    // Rust cleanly returns Err without panicking or aborting
    assert!(decode_t85_strip(&ABORT_27B, 17, 1).is_err());
    assert!(decode_bie(&ABORT_27B).is_err());

    let Some(_oracle) = TiffOracle::open_optional() else {
        return;
    };

    // Child process running libtiff.so.6 TIFFReadEncodedStrip aborts with SIGABRT (signal 6)
    let exe = std::env::current_exe().expect("locate current test binary");
    let mut child = std::process::Command::new(exe)
        .arg("--exact")
        .arg("verify_bug_codec_002_libjbig_abort_27b")
        .arg("--nocapture")
        .env("JBIG1_RS_BUG_CODEC_002_CHILD", "1")
        .spawn()
        .expect("spawn child oracle process");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll child oracle process") {
            break status;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for child oracle process"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    };

    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(
            status.signal(),
            Some(6),
            "expected libjbig abort() SIGABRT (6) on 27-byte reproducer, status={status:?}"
        );
    }
}

struct HandlerGuard {
    set_err: Option<*mut c_void>,
    prev_err: Option<*mut c_void>,
    set_warn: Option<*mut c_void>,
    prev_warn: Option<*mut c_void>,
}

impl Drop for HandlerGuard {
    fn drop(&mut self) {
        // SAFETY: Any non-None function pointer comes from resolving `TIFFSetErrorHandler` / `TIFFSetWarningHandler` on the live `libtiff.so.6` library and restores the previously returned handler pointer.
        unsafe {
            if let (Some(p), Some(prev)) = (self.set_err, self.prev_err) {
                let f: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                    core::mem::transmute_copy(&p);
                f(prev);
            }
            if let (Some(p), Some(prev)) = (self.set_warn, self.prev_warn) {
                let f: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                    core::mem::transmute_copy(&p);
                f(prev);
            }
        }
    }
}

#[test]
fn oracle_round3_conformance_markers_newlen_and_corrupt_fuzz() {
    let Some(oracle) = TiffOracle::open_optional() else {
        return;
    };

    // Silence libtiff stderr during negative/fuzz conformance tests.
    let set_err_ptr = oracle.lib.resolve_raw("TIFFSetErrorHandler").ok();
    let set_warn_ptr = oracle.lib.resolve_raw("TIFFSetWarningHandler").ok();
    // SAFETY: `TIFFSetErrorHandler` and `TIFFSetWarningHandler` accept a nullable handler pointer and return the previous handler pointer under `libtiff`'s C ABI.
    let (prev_err, prev_warn) = unsafe {
        (
            set_err_ptr.map(|p| {
                let f: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                    core::mem::transmute_copy(&p);
                f(core::ptr::null_mut())
            }),
            set_warn_ptr.map(|p| {
                let f: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
                    core::mem::transmute_copy(&p);
                f(core::ptr::null_mut())
            }),
        )
    };
    let _handler_guard = HandlerGuard {
        set_err: set_err_ptr,
        prev_err,
        set_warn: set_warn_ptr,
        prev_warn,
    };

    // 1. S1-T04-CONF-R3-002: Repeated NEWLEN (last wins) matches libtiff.so.6
    let w = 48u32;
    let h = 16u32;
    let data = lcg_image(w, h, 777, 110);
    let plane = BitPlane::from_raw(w, h, data.clone()).unwrap();
    let mut cfg = EncodeConfig::t85(w, h, 8, true, false);
    let mut bie_nl = encode_bie(&[plane], &cfg).unwrap();
    bie_nl[8..12].copy_from_slice(&40u32.to_be_bytes());
    bie_nl[19] |= options::VLENGTH;
    // Emit NEWLEN=24 followed by NEWLEN=16 before final SDNORM (last wins: yd = 16)
    bie_nl.splice(
        bie_nl.len() - 2..bie_nl.len() - 2,
        [
            marker::ESC,
            marker::NEWLEN,
            0,
            0,
            0,
            24,
            marker::ESC,
            marker::NEWLEN,
            0,
            0,
            0,
            16,
        ],
    );
    let rev_nl: Vec<u8> = bie_nl.iter().map(|b| b.reverse_bits()).collect();
    let c_nl = oracle
        .decode_raw_strip(&rev_nl, w, h, PHOTOMETRIC_MINISBLACK)
        .expect("libtiff accepts repeated NEWLEN");
    let r_nl = decode_t85_strip(&bie_nl, w, h).expect("jbig1-rs accepts repeated NEWLEN");
    assert_eq!(r_nl, c_nl);
    assert_eq!(r_nl, data);
    let _ = &mut cfg;

    // 2. S1-T04-CONF-R3-001: Mid-PSCD floating ATMOVE / COMMENT / NEWLEN rejected by both libtiff & jbig1-rs
    let base = encode_t85_strip(&data, w, h, true, false).unwrap();
    let mid = 20 + (base.len() - 22) / 2;
    for seg in [
        vec![marker::ESC, marker::ATMOVE, 0, 0, 0, 2, 3, 0],
        vec![marker::ESC, marker::COMMENT, 0, 0, 0, 2, b'o', b'k'],
        vec![marker::ESC, marker::NEWLEN, 0, 0, 0, 16],
        vec![marker::ESC, marker::ABORT],
        vec![marker::ESC, marker::RESERVE],
    ] {
        let mut s = base.clone();
        if seg[1] == marker::NEWLEN {
            s[8..12].copy_from_slice(&32u32.to_be_bytes());
            s[19] |= options::VLENGTH;
        }
        s.splice(mid..mid, seg);
        let s_rev: Vec<u8> = s.iter().map(|b| b.reverse_bits()).collect();
        assert!(
            oracle
                .decode_raw_strip(&s_rev, w, h, PHOTOMETRIC_MINISBLACK)
                .is_none()
        );
        assert!(decode_t85_strip(&s, w, h).is_err());
    }

    // 3. Corrupted BIE black-box differential regression across 300 mutations (0 C_err_R_ok, 0 pixel mismatches)
    let seeds = [
        (32u32, 16u32, 16u32, false, false, 90u8),
        (48, 24, 8, true, false, 128),
        (45, 29, 7, true, true, 60),
    ];
    let encoded: Vec<(u32, u32, Vec<u8>)> = seeds
        .iter()
        .map(|&(sw, sh, l0, tpbon, lrltwo, thresh)| {
            let img = lcg_image(sw, sh, u64::from(sw) * 19 + u64::from(sh), thresh);
            let pl = BitPlane::from_raw(sw, sh, img).unwrap();
            (
                sw,
                sh,
                encode_bie(&[pl], &EncodeConfig::t85(sw, sh, l0, tpbon, lrltwo)).unwrap(),
            )
        })
        .collect();

    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let next_u64 = |state: &mut u64| -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    let next_idx = |state: &mut u64, len: usize| -> usize {
        usize::try_from(next_u64(state) % u64::try_from(len).unwrap()).unwrap()
    };

    for i in 0..300usize {
        let (sw, sh, ref orig) = encoded[i % encoded.len()];
        let mut mut_bie = orig.clone();
        let body_len = mut_bie.len() - 20;
        match i % 7 {
            0 => {
                let idx = 20 + next_idx(&mut rng, body_len);
                mut_bie[idx] ^= 1u8 << (next_u64(&mut rng) % 8);
            }
            1 => {
                let idx = 20 + next_idx(&mut rng, body_len);
                mut_bie[idx] = (next_u64(&mut rng) & 0xFF) as u8;
            }
            2 => {
                let idx = 20 + next_idx(&mut rng, body_len);
                mut_bie.insert(idx, (next_u64(&mut rng) & 0xFF) as u8);
            }
            3 => {
                let idx = 20 + next_idx(&mut rng, body_len);
                mut_bie.remove(idx);
            }
            4 => {
                let cut = 1 + next_idx(&mut rng, mut_bie.len() - 1);
                mut_bie.truncate(cut);
            }
            5 => {
                let idx = 20 + next_idx(&mut rng, body_len);
                mut_bie.splice(idx..idx, [marker::ESC, marker::ATMOVE, 0, 0, 0, 1, 3, 0]);
            }
            _ => {
                for pos in 20..mut_bie.len() - 1 {
                    if mut_bie[pos] == marker::ESC && mut_bie[pos + 1] == marker::SDNORM {
                        mut_bie[pos + 1] = marker::SDRST;
                        break;
                    }
                }
            }
        }
        let rev: Vec<u8> = mut_bie.iter().map(|b| b.reverse_bits()).collect();
        let c_res = oracle.decode_raw_strip(&rev, sw, sh, PHOTOMETRIC_MINISBLACK);
        let r_res = decode_t85_strip(&mut_bie, sw, sh);
        match (c_res, r_res) {
            (Some(cv), Ok(rv)) => assert_eq!(cv, rv, "corrupt fuzz case #{i} pixel mismatch"),
            (None, Ok(_)) => {
                panic!("corrupt fuzz case #{i}: libtiff rejected but jbig1-rs accepted")
            }
            _ => {}
        }
    }
}
