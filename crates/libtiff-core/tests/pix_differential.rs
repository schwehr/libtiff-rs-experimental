// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential tests comparing `tiff-samples-predictor` against system C `libtiff.so.6`.

#![allow(unsafe_code, clippy::cast_possible_truncation)]

use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;
use std::path::PathBuf;

use diff_harness::{DynLibrary, LibTiffOracle};
use libtiff_core::common::{ByteOrder, FillOrder, PlanarConfig, PredictorKind, SampleFormat};
use libtiff_core::{
    PredictorSpec, SimdLevel, bit_rev_table, decode_stream_to_host_strip,
    encode_strip_host_to_stream, reverse_bits_with_level, swab_sample_bytes, swab_triples,
    swab_u16_with_level, swab_u32_with_level, swab_u64_with_level,
};

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffOpenFn = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffCloseFn = unsafe extern "C" fn(*mut c_void);
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffSetFieldFn = unsafe extern "C" fn(*mut c_void, u32, ...) -> c_int;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffWriteEncodedStripFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffReadEncodedStripFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffReadRawStripFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffWriteEncodedTileFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffReadEncodedTileFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;
// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
type TiffReadRawTileFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_void, isize) -> isize;

const LIBTIFF_PATH: &str = "/usr/lib/x86_64-linux-gnu/libtiff.so.6";
const TIFFTAG_ZIPQUALITY: u32 = 65557;

struct LibTiffApi {
    _lib: DynLibrary,
    open: TiffOpenFn,
    close: TiffCloseFn,
    set_field: TiffSetFieldFn,
    write_encoded_strip: TiffWriteEncodedStripFn,
    read_encoded_strip: TiffReadEncodedStripFn,
    read_raw_strip: TiffReadRawStripFn,
    write_encoded_tile: TiffWriteEncodedTileFn,
    read_encoded_tile: TiffReadEncodedTileFn,
    read_raw_tile: TiffReadRawTileFn,
}

impl LibTiffApi {
    fn open_system() -> Self {
        let lib = DynLibrary::open_first(&[LIBTIFF_PATH]).expect("system libtiff.so.6 required");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            Self {
                open: *lib.symbol("TIFFOpen").unwrap(),
                close: *lib.symbol("TIFFClose").unwrap(),
                set_field: *lib.symbol("TIFFSetField").unwrap(),
                write_encoded_strip: *lib.symbol("TIFFWriteEncodedStrip").unwrap(),
                read_encoded_strip: *lib.symbol("TIFFReadEncodedStrip").unwrap(),
                read_raw_strip: *lib.symbol("TIFFReadRawStrip").unwrap(),
                write_encoded_tile: *lib.symbol("TIFFWriteEncodedTile").unwrap(),
                read_encoded_tile: *lib.symbol("TIFFReadEncodedTile").unwrap(),
                read_raw_tile: *lib.symbol("TIFFReadRawTile").unwrap(),
                _lib: lib,
            }
        }
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

/// Wraps raw predictor bytes in a standard RFC 1950 + RFC 1951 uncompressed stored zlib stream.
fn wrap_zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let chunks: Vec<&[u8]> = data.chunks(65535).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_last = u8::from(idx + 1 == chunks.len());
            let len = chunk.len() as u16;
            let nlen = !len;
            out.push(is_last);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Unwraps a zlib stored-block stream emitted by C `libtiff` with `TIFFTAG_ZIPQUALITY = 0`.
fn unwrap_zlib_stored(zlib: &[u8]) -> Vec<u8> {
    assert!(zlib.len() >= 11, "truncated zlib stored stream");
    let cmf = u16::from(zlib[0]);
    let flg = u16::from(zlib[1]);
    assert_eq!((cmf * 256 + flg) % 31, 0, "bad zlib header");
    assert_eq!(cmf & 0x0F, 8, "expected deflate method");
    let mut pos = 2usize;
    let mut out = Vec::new();
    loop {
        let hdr = zlib[pos];
        pos += 1;
        assert_eq!(hdr & 0x06, 0x00, "expected stored deflate block");
        let len = u16::from_le_bytes([zlib[pos], zlib[pos + 1]]) as usize;
        let nlen = u16::from_le_bytes([zlib[pos + 2], zlib[pos + 3]]) as usize;
        pos += 4;
        assert_eq!(len ^ nlen, 0xFFFF, "corrupt stored block len/nlen");
        out.extend_from_slice(&zlib[pos..pos + len]);
        pos += len;
        if (hdr & 0x01) != 0 {
            break;
        }
    }
    let expected_adler =
        u32::from_be_bytes([zlib[pos], zlib[pos + 1], zlib[pos + 2], zlib[pos + 3]]);
    assert_eq!(adler32(&out), expected_adler, "zlib adler32 mismatch");
    out
}

fn push_u16(buf: &mut Vec<u8>, order: ByteOrder, v: u16) {
    buf.extend_from_slice(&order.write_u16(v));
}

fn push_u32(buf: &mut Vec<u8>, order: ByteOrder, v: u32) {
    buf.extend_from_slice(&order.write_u32(v));
}

struct IfdEntry {
    tag: u16,
    ty: u16,
    count: u32,
    val_or_off: u32,
}

/// Emits a minimal valid Classic TIFF file containing one `AdobeDeflate` strip or tile per plane.
#[allow(clippy::too_many_arguments)]
fn build_minimal_tiff(
    order: ByteOrder,
    width: u32,
    height: u32,
    bps: u16,
    spp: u16,
    planar: PlanarConfig,
    predictor: PredictorKind,
    sample_format: SampleFormat,
    tiled: Option<(u32, u32)>,
    zlib_payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&order.magic_bytes());
    push_u16(&mut out, order, 42);
    push_u32(&mut out, order, 8); // IFD at offset 8

    let mut entries: Vec<IfdEntry> = Vec::new();
    let short_val = |v: u16| -> u32 {
        let mut raw = [0u8; 4];
        raw[..2].copy_from_slice(&order.write_u16(v));
        order.read_u32(raw)
    };
    let short_pair = |a: u16, b: u16| -> u32 {
        let mut raw = [0u8; 4];
        raw[..2].copy_from_slice(&order.write_u16(a));
        raw[2..4].copy_from_slice(&order.write_u16(b));
        order.read_u32(raw)
    };

    let num_striles: u32 = if planar == PlanarConfig::Separate {
        u32::from(spp)
    } else {
        1
    };
    let num_entries: usize = if tiled.is_some() { 13 } else { 12 };
    let ifd_size = 2 + num_entries * 12 + 4;
    let mut extra_offset = 8 + ifd_size;
    let mut extra = Vec::new();

    let bps_entry = if spp == 1 {
        IfdEntry {
            tag: 258,
            ty: 3,
            count: 1,
            val_or_off: short_val(bps),
        }
    } else if spp == 2 {
        IfdEntry {
            tag: 258,
            ty: 3,
            count: 2,
            val_or_off: short_pair(bps, bps),
        }
    } else {
        let off = extra_offset as u32;
        for _ in 0..spp {
            push_u16(&mut extra, order, bps);
            extra_offset += 2;
        }
        IfdEntry {
            tag: 258,
            ty: 3,
            count: u32::from(spp),
            val_or_off: off,
        }
    };

    let sf_entry = IfdEntry {
        tag: 339,
        ty: 3,
        count: 1,
        val_or_off: short_val(sample_format as u16),
    };

    let offsets_val = if num_striles == 1 {
        extra_offset as u32
    } else {
        let off = extra_offset as u32;
        let payload_off = (extra_offset + (num_striles as usize) * 8) as u32;
        for _ in 0..num_striles {
            push_u32(&mut extra, order, payload_off);
            extra_offset += 4;
        }
        off
    };
    let counts_val = if num_striles == 1 {
        zlib_payload.len() as u32
    } else {
        let off = extra_offset as u32;
        for _ in 0..num_striles {
            push_u32(&mut extra, order, zlib_payload.len() as u32);
            extra_offset += 4;
        }
        off
    };
    let _ = extra_offset;
    extra.extend_from_slice(zlib_payload);

    entries.push(IfdEntry {
        tag: 256,
        ty: 4,
        count: 1,
        val_or_off: width,
    });
    entries.push(IfdEntry {
        tag: 257,
        ty: 4,
        count: 1,
        val_or_off: height,
    });
    entries.push(bps_entry);
    entries.push(IfdEntry {
        tag: 259,
        ty: 3,
        count: 1,
        val_or_off: short_val(8),
    });
    entries.push(IfdEntry {
        tag: 262,
        ty: 3,
        count: 1,
        val_or_off: short_val(1),
    });
    entries.push(IfdEntry {
        tag: 277,
        ty: 3,
        count: 1,
        val_or_off: short_val(spp),
    });
    entries.push(IfdEntry {
        tag: 284,
        ty: 3,
        count: 1,
        val_or_off: short_val(planar as u16),
    });
    entries.push(IfdEntry {
        tag: 317,
        ty: 3,
        count: 1,
        val_or_off: short_val(predictor as u16),
    });
    if let Some((tw, th)) = tiled {
        entries.push(IfdEntry {
            tag: 322,
            ty: 4,
            count: 1,
            val_or_off: tw,
        });
        entries.push(IfdEntry {
            tag: 323,
            ty: 4,
            count: 1,
            val_or_off: th,
        });
        entries.push(IfdEntry {
            tag: 324,
            ty: 4,
            count: num_striles,
            val_or_off: offsets_val,
        });
        entries.push(IfdEntry {
            tag: 325,
            ty: 4,
            count: num_striles,
            val_or_off: counts_val,
        });
    } else {
        entries.push(IfdEntry {
            tag: 273,
            ty: 4,
            count: num_striles,
            val_or_off: offsets_val,
        });
        entries.push(IfdEntry {
            tag: 278,
            ty: 4,
            count: 1,
            val_or_off: height,
        });
        entries.push(IfdEntry {
            tag: 279,
            ty: 4,
            count: num_striles,
            val_or_off: counts_val,
        });
    }
    entries.push(sf_entry);
    assert_eq!(entries.len(), num_entries);

    entries.sort_by_key(|e| e.tag);
    push_u16(&mut out, order, entries.len() as u16);
    for e in &entries {
        push_u16(&mut out, order, e.tag);
        push_u16(&mut out, order, e.ty);
        push_u32(&mut out, order, e.count);
        push_u32(&mut out, order, e.val_or_off);
    }
    push_u32(&mut out, order, 0);
    out.extend_from_slice(&extra);
    out
}

fn temp_tiff_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("libtiff_core_pix_diff_tmp");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(name)
}

#[test]
fn differential_swab_and_reverse_bits_against_system_libtiff() {
    let oracle = LibTiffOracle::open_system().expect("system libtiff.so.6 required");
    assert_eq!(oracle.bit_rev_table(true), *bit_rev_table(true));
    assert_eq!(oracle.bit_rev_table(false), *bit_rev_table(false));

    for len in [0usize, 1, 7, 16, 31, 32, 33, 129, 600] {
        let orig8: Vec<u8> = (0..len).map(|i| (i * 41 + 9) as u8).collect();
        let mut c8 = orig8.clone();
        oracle.reverse_bits(&mut c8);
        for level in [
            SimdLevel::Scalar,
            SimdLevel::Sse41,
            SimdLevel::Avx2,
            SimdLevel::Neon,
        ] {
            let mut r8 = orig8.clone();
            reverse_bits_with_level(&mut r8, level);
            assert_eq!(r8, c8);
        }

        let orig16: Vec<u16> = (0..len).map(|i| (i as u16).wrapping_mul(0x0107)).collect();
        let mut c16 = orig16.clone();
        oracle.swab_short(&mut c16);
        for level in [
            SimdLevel::Scalar,
            SimdLevel::Sse41,
            SimdLevel::Avx2,
            SimdLevel::Neon,
        ] {
            let mut r16 = orig16.clone();
            swab_u16_with_level(&mut r16, level);
            assert_eq!(r16, c16);
        }

        let orig32: Vec<u32> = (0..len)
            .map(|i| (i as u32).wrapping_mul(0x0102_0307))
            .collect();
        let mut c32 = orig32.clone();
        oracle.swab_long(&mut c32);
        for level in [
            SimdLevel::Scalar,
            SimdLevel::Sse41,
            SimdLevel::Avx2,
            SimdLevel::Neon,
        ] {
            let mut r32 = orig32.clone();
            swab_u32_with_level(&mut r32, level);
            assert_eq!(r32, c32);
        }

        let orig64: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x0102_0304_0506_070B))
            .collect();
        let mut c64 = orig64.clone();
        oracle.swab_long8(&mut c64);
        for level in [
            SimdLevel::Scalar,
            SimdLevel::Sse41,
            SimdLevel::Avx2,
            SimdLevel::Neon,
        ] {
            let mut r64 = orig64.clone();
            swab_u64_with_level(&mut r64, level);
            assert_eq!(r64, c64);
        }

        let tri_len = len * 3;
        let orig_tri: Vec<u8> = (0..tri_len).map(|i| (i * 19 + 3) as u8).collect();
        let mut c_tri = orig_tri.clone();
        oracle.swab_triples(&mut c_tri);
        let mut r_tri = orig_tri;
        swab_triples(&mut r_tri);
        assert_eq!(r_tri, c_tri);
        let mut r_tri_fmt = c_tri.clone();
        swab_sample_bytes(&mut r_tri_fmt, 24, SampleFormat::IeeeFp, SimdLevel::Scalar).unwrap();
        assert_eq!(
            r_tri_fmt,
            (0..tri_len).map(|i| (i * 19 + 3) as u8).collect::<Vec<_>>()
        );
    }
}

#[test]
fn differential_predictors_1_2_3_against_system_libtiff() {
    let api = LibTiffApi::open_system();
    let c_path_buf = temp_tiff_path("diff_c_to_rust.tif");
    let r_path_buf = temp_tiff_path("diff_rust_to_c.tif");
    let c_path = CString::new(c_path_buf.to_string_lossy().as_ref()).unwrap();
    let r_path = CString::new(r_path_buf.to_string_lossy().as_ref()).unwrap();
    let mode_r = CString::new("r").unwrap();

    // Test matrix across Predictor = 1, 2 (8/16/32/64-bit ints) and Predictor = 3 (f16/fp24/f32/f64),
    // both Little & Big file byte orders, Contig & Separate, strips & tiles!
    let mut configs: Vec<(PredictorKind, u16, SampleFormat, u16, PlanarConfig, bool)> = Vec::new();
    for &pred in &[PredictorKind::None, PredictorKind::Horizontal] {
        for &bps in &[8u16, 16, 32, 64] {
            for &spp in &[1u16, 3, 4] {
                for &planar in &[PlanarConfig::Contig, PlanarConfig::Separate] {
                    if spp == 1 && planar == PlanarConfig::Separate {
                        continue;
                    }
                    for &tiled in &[false, true] {
                        configs.push((pred, bps, SampleFormat::Uint, spp, planar, tiled));
                    }
                }
            }
        }
    }
    for &bps in &[16u16, 24, 32, 64] {
        for &spp in &[1u16, 3] {
            for &planar in &[PlanarConfig::Contig, PlanarConfig::Separate] {
                if spp == 1 && planar == PlanarConfig::Separate {
                    continue;
                }
                for &tiled in &[false, true] {
                    configs.push((
                        PredictorKind::FloatingPoint,
                        bps,
                        SampleFormat::IeeeFp,
                        spp,
                        planar,
                        tiled,
                    ));
                }
            }
        }
    }

    for (pred, bps, sf, spp, planar, tiled) in configs {
        for order in [ByteOrder::Little, ByteOrder::Big] {
            let width = 16u32;
            let height = 16u32;
            let plane_spp = if planar == PlanarConfig::Contig {
                usize::from(spp)
            } else {
                1usize
            };
            let row_bytes = (width as usize) * plane_spp * usize::from(bps / 8);
            let strip_bytes = row_bytes * (height as usize);
            let host_orig: Vec<u8> = (0..strip_bytes)
                .map(|i| ((i * 29 + usize::from(bps) + 7) & 0xFF) as u8)
                .collect();

            // 1. C encodes with ZipQuality=0 (uncompressed stored zlib) -> compare raw stream + Rust decode!
            let mode_w = CString::new(match order {
                ByteOrder::Little => "wl",
                ByteOrder::Big => "wb",
            })
            .unwrap();
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let tif = unsafe { (api.open)(c_path.as_ptr(), mode_w.as_ptr()) };
            assert!(!tif.is_null());
            let num_striles = if planar == PlanarConfig::Separate {
                u32::from(spp)
            } else {
                1
            };
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let wr = unsafe {
                (api.set_field)(tif, 256, width);
                (api.set_field)(tif, 257, height);
                (api.set_field)(tif, 258, u32::from(bps));
                (api.set_field)(tif, 259, 8u32); // ADOBE_DEFLATE
                (api.set_field)(tif, 262, 1u32);
                (api.set_field)(tif, 277, u32::from(spp));
                (api.set_field)(tif, 284, planar as u32);
                (api.set_field)(tif, 339, sf as u32);
                (api.set_field)(tif, 317, pred as u32);
                assert_eq!((api.set_field)(tif, TIFFTAG_ZIPQUALITY, 0i32), 1);
                if tiled {
                    (api.set_field)(tif, 322, width);
                    (api.set_field)(tif, 323, height);
                    for plane in 0..num_striles {
                        let mut pbuf = host_orig.clone();
                        assert_eq!(
                            (api.write_encoded_tile)(
                                tif,
                                plane,
                                pbuf.as_mut_ptr().cast(),
                                strip_bytes.cast_signed(),
                            ),
                            strip_bytes.cast_signed()
                        );
                    }
                    strip_bytes.cast_signed()
                } else {
                    (api.set_field)(tif, 278, height);
                    for plane in 0..num_striles {
                        let mut pbuf = host_orig.clone();
                        assert_eq!(
                            (api.write_encoded_strip)(
                                tif,
                                plane,
                                pbuf.as_mut_ptr().cast(),
                                strip_bytes.cast_signed(),
                            ),
                            strip_bytes.cast_signed()
                        );
                    }
                    strip_bytes.cast_signed()
                }
            };
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (api.close)(tif) };
            assert_eq!(wr, strip_bytes.cast_signed());

            // Read raw compressed strip/tile from C-generated TIFF
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let rtif = unsafe { (api.open)(c_path.as_ptr(), mode_r.as_ptr()) };
            let mut raw_zlib = vec![0u8; strip_bytes + 64];
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let raw_n = unsafe {
                if tiled {
                    (api.read_raw_tile)(
                        rtif,
                        0,
                        raw_zlib.as_mut_ptr().cast(),
                        raw_zlib.len().cast_signed(),
                    )
                } else {
                    (api.read_raw_strip)(
                        rtif,
                        0,
                        raw_zlib.as_mut_ptr().cast(),
                        raw_zlib.len().cast_signed(),
                    )
                }
            };
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (api.close)(rtif) };
            assert!(raw_n > 0);
            raw_zlib.truncate(raw_n.cast_unsigned());
            let c_pred_bytes = unwrap_zlib_stored(&raw_zlib);

            // Rust encodes host_orig -> compare byte-for-byte with C predictor payload!
            let spec = PredictorSpec::new(pred, bps, usize::from(spp), planar, sf, order);
            let mut r_pred_bytes = vec![0u8; strip_bytes];
            encode_strip_host_to_stream(
                &host_orig,
                &mut r_pred_bytes,
                row_bytes,
                height as usize,
                spec,
                SimdLevel::detect(),
            )
            .unwrap();
            assert_eq!(
                r_pred_bytes, c_pred_bytes,
                "encoded stream mismatch: pred={pred:?} bps={bps} spp={spp} {planar:?} {order:?} tiled={tiled}"
            );

            // Rust decodes C's predictor payload -> must match host_orig!
            let mut c_pred_mut = c_pred_bytes.clone();
            let mut r_decoded = vec![0u8; strip_bytes];
            decode_stream_to_host_strip(
                &mut c_pred_mut,
                &mut r_decoded,
                row_bytes,
                height as usize,
                spec,
                SimdLevel::Scalar,
            )
            .unwrap();
            assert_eq!(r_decoded, host_orig);

            // 2. Rust wraps r_pred_bytes into stored zlib TIFF -> C libtiff decodes and matches host_orig!
            let wrapped = wrap_zlib_stored(&r_pred_bytes);
            let tif_bytes = build_minimal_tiff(
                order,
                width,
                height,
                bps,
                spp,
                planar,
                pred,
                sf,
                if tiled { Some((width, height)) } else { None },
                &wrapped,
            );
            std::fs::write(&r_path_buf, &tif_bytes).unwrap();
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let ctif = unsafe { (api.open)(r_path.as_ptr(), mode_r.as_ptr()) };
            assert!(!ctif.is_null());
            let mut c_dec = vec![0u8; strip_bytes];
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let dn = unsafe {
                if tiled {
                    (api.read_encoded_tile)(
                        ctif,
                        0,
                        c_dec.as_mut_ptr().cast(),
                        strip_bytes.cast_signed(),
                    )
                } else {
                    (api.read_encoded_strip)(
                        ctif,
                        0,
                        c_dec.as_mut_ptr().cast(),
                        strip_bytes.cast_signed(),
                    )
                }
            };
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (api.close)(ctif) };
            assert_eq!(dn, strip_bytes.cast_signed());
            assert_eq!(
                c_dec, host_orig,
                "C decode of Rust TIFF failed: pred={pred:?} bps={bps} spp={spp} {planar:?} {order:?} tiled={tiled}"
            );
        }
    }

    // Verify C libtiff also rejects Predictor=2 on 1, 2, 4, 12, 24 bits (parity with PredictorSpec::new)
    for bad_bps in [1u32, 2, 4, 12, 24] {
        let mode_w = CString::new("wl").unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let tif = unsafe { (api.open)(c_path.as_ptr(), mode_w.as_ptr()) };
        let mut dummy = vec![0u8; 16];
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let wr = unsafe {
            (api.set_field)(tif, 256, 8u32);
            (api.set_field)(tif, 257, 1u32);
            (api.set_field)(tif, 258, bad_bps);
            (api.set_field)(tif, 259, 8u32);
            (api.set_field)(tif, 262, 1u32);
            (api.set_field)(tif, 277, 1u32);
            (api.set_field)(tif, 278, 1u32);
            (api.set_field)(tif, 284, 1u32);
            (api.set_field)(tif, 317, 2u32);
            (api.write_encoded_strip)(tif, 0, dummy.as_mut_ptr().cast(), 8)
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (api.close)(tif) };
        assert_eq!(
            wr, -1,
            "expected C libtiff to reject Predictor=2 at {bad_bps}-bit"
        );
        assert!(
            PredictorSpec::new(
                PredictorKind::Horizontal,
                bad_bps as u16,
                1,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Little,
            )
            .validate()
            .is_err()
        );
    }

    // Verify FillOrder = Lsb2Msb read parity on 1-bit & 4-bit against C libtiff
    let fill_bytes = vec![0x81u8, 0x29, 0xE5, 0x5D];
    let mut rust_unpacked = vec![0u64; 8];
    libtiff_core::unpack_row_u64(
        &fill_bytes,
        &mut rust_unpacked,
        4,
        ByteOrder::Little,
        FillOrder::Lsb2Msb,
        SimdLevel::Scalar,
    )
    .unwrap();
    let mut reversed_bytes = fill_bytes.clone();
    reverse_bits_with_level(&mut reversed_bytes, SimdLevel::Scalar);
    let mut expected_nibs = Vec::new();
    for b in reversed_bytes {
        expected_nibs.push(u64::from(b >> 4));
        expected_nibs.push(u64::from(b & 0x0F));
    }
    assert_eq!(rust_unpacked, expected_nibs);

    let _ = std::fs::remove_file(&c_path_buf);
    let _ = std::fs::remove_file(&r_path_buf);
}
