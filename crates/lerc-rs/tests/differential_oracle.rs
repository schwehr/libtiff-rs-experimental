// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential oracle tests comparing `lerc-rs` against system `/usr/lib/x86_64-linux-gnu/libLerc.so.4`.

#![allow(
    unsafe_code,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::borrow_as_ptr,
    clippy::manual_slice_size_calculation,
    clippy::redundant_closure_for_method_calls
)]

use std::ffi::c_void;
use std::time::Instant;

use diff_harness::DynLibrary;
use lerc_rs::{
    AddCompression, CodecVersion, DataType, LercError, LercParameters, LercSample,
    compress_tiff_lerc, decode, decode_4d, decode_to_f64, decode_to_f64_4d, decompress_tiff_lerc,
    encode, encode_4d, get_data_ranges, parse_blob_info,
};

type LercGetBlobInfoFn = unsafe extern "C" fn(*const u8, u32, *mut u32, *mut f64, i32, i32) -> u32;
type LercGetDataRangesFn =
    unsafe extern "C" fn(*const u8, u32, i32, i32, *mut f64, *mut f64) -> u32;
type LercEncodeFn = unsafe extern "C" fn(
    *const c_void,
    u32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const u8,
    f64,
    *mut u8,
    u32,
    *mut u32,
) -> u32;
type LercEncodeForVersionFn = unsafe extern "C" fn(
    *const c_void,
    i32,
    u32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const u8,
    f64,
    *mut u8,
    u32,
    *mut u32,
) -> u32;
type LercDecodeFn =
    unsafe extern "C" fn(*const u8, u32, i32, *mut u8, i32, i32, i32, i32, u32, *mut c_void) -> u32;
type LercDecodeToDoubleFn =
    unsafe extern "C" fn(*const u8, u32, i32, *mut u8, i32, i32, i32, i32, *mut f64) -> u32;
type LercEncode4DFn = unsafe extern "C" fn(
    *const c_void,
    u32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const u8,
    f64,
    *mut u8,
    u32,
    *mut u32,
    *const u8,
    *const f64,
) -> u32;
type LercDecode4DFn = unsafe extern "C" fn(
    *const u8,
    u32,
    i32,
    *mut u8,
    i32,
    i32,
    i32,
    i32,
    u32,
    *mut c_void,
    *mut u8,
    *mut f64,
) -> u32;
type LercDecodeToDouble4DFn = unsafe extern "C" fn(
    *const u8,
    u32,
    i32,
    *mut u8,
    i32,
    i32,
    i32,
    i32,
    *mut f64,
    *mut u8,
    *mut f64,
) -> u32;

type Decoded4D<T> = (Vec<T>, Vec<u8>, Vec<u8>, Vec<f64>);

struct LibLercOracle {
    _lib: DynLibrary,
    get_blob_info: LercGetBlobInfoFn,
    get_data_ranges: LercGetDataRangesFn,
    encode: LercEncodeFn,
    encode_for_version: LercEncodeForVersionFn,
    decode: LercDecodeFn,
    decode_to_double: LercDecodeToDoubleFn,
    encode_4d: LercEncode4DFn,
    decode_4d: LercDecode4DFn,
    decode_to_double_4d: LercDecodeToDouble4DFn,
}

impl LibLercOracle {
    fn open() -> Option<Self> {
        let candidates = [
            "/usr/lib/x86_64-linux-gnu/libLerc.so.4",
            "/usr/lib/libLerc.so.4",
            "libLerc.so.4",
        ];
        let lib = match DynLibrary::open_first(&candidates) {
            Ok(l) => l,
            Err(e) => {
                if std::env::var("LIBTIFF_ORACLE_OPTIONAL").is_ok_and(|v| !v.is_empty() && v != "0")
                {
                    eprintln!("skipping LERC C oracle (LIBTIFF_ORACLE_OPTIONAL set): {e}");
                    return None;
                }
                panic!("failed to load libLerc.so.4: {e}");
            }
        };
        // SAFETY: Symbol types strictly match /usr/include/Lerc_c_api.h.
        unsafe {
            let get_blob_info = *lib.symbol::<LercGetBlobInfoFn>("lerc_getBlobInfo").unwrap();
            let get_data_ranges = *lib
                .symbol::<LercGetDataRangesFn>("lerc_getDataRanges")
                .unwrap();
            let encode = *lib.symbol::<LercEncodeFn>("lerc_encode").unwrap();
            let encode_for_version = *lib
                .symbol::<LercEncodeForVersionFn>("lerc_encodeForVersion")
                .unwrap();
            let decode = *lib.symbol::<LercDecodeFn>("lerc_decode").unwrap();
            let decode_to_double = *lib
                .symbol::<LercDecodeToDoubleFn>("lerc_decodeToDouble")
                .unwrap();
            let encode_4d = *lib.symbol::<LercEncode4DFn>("lerc_encode_4D").unwrap();
            let decode_4d = *lib.symbol::<LercDecode4DFn>("lerc_decode_4D").unwrap();
            let decode_to_double_4d = *lib
                .symbol::<LercDecodeToDouble4DFn>("lerc_decodeToDouble_4D")
                .unwrap();
            Some(Self {
                _lib: lib,
                get_blob_info,
                get_data_ranges,
                encode,
                encode_for_version,
                decode,
                decode_to_double,
                encode_4d,
                decode_4d,
                decode_to_double_4d,
            })
        }
    }

    fn c_encode_for_version<T: LercSample>(
        &self,
        data: &[T],
        ver: i32,
        n_depth: usize,
        n_cols: usize,
        n_rows: usize,
        n_bands: usize,
        n_masks: usize,
        mask: Option<&[u8]>,
        max_z_err: f64,
    ) -> Result<Vec<u8>, u32> {
        let cap = (data.len() * std::mem::size_of::<T>() * 4 + 4096).max(65536);
        let mut out = vec![0u8; cap];
        let mut written = 0u32;
        let mptr = mask.map_or(std::ptr::null(), |m| m.as_ptr());
        let rc = unsafe {
            (self.encode_for_version)(
                data.as_ptr().cast::<c_void>(),
                ver,
                T::DATA_TYPE as u32,
                n_depth as i32,
                n_cols as i32,
                n_rows as i32,
                n_bands as i32,
                n_masks as i32,
                mptr,
                max_z_err,
                out.as_mut_ptr(),
                cap as u32,
                &mut written,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        out.truncate(written as usize);
        Ok(out)
    }

    fn c_encode_4d<T: LercSample>(
        &self,
        data: &[T],
        n_depth: usize,
        n_cols: usize,
        n_rows: usize,
        n_bands: usize,
        n_masks: usize,
        mask: Option<&[u8]>,
        max_z_err: f64,
        uses_nd: &[u8],
        nd_vals: &[f64],
    ) -> Result<Vec<u8>, u32> {
        let cap = (data.len() * std::mem::size_of::<T>() * 4 + 4096).max(65536);
        let mut out = vec![0u8; cap];
        let mut written = 0u32;
        let mptr = mask.map_or(std::ptr::null(), |m| m.as_ptr());
        let rc = unsafe {
            (self.encode_4d)(
                data.as_ptr().cast::<c_void>(),
                T::DATA_TYPE as u32,
                n_depth as i32,
                n_cols as i32,
                n_rows as i32,
                n_bands as i32,
                n_masks as i32,
                mptr,
                max_z_err,
                out.as_mut_ptr(),
                cap as u32,
                &mut written,
                uses_nd.as_ptr(),
                nd_vals.as_ptr(),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        out.truncate(written as usize);
        Ok(out)
    }

    fn c_get_blob_info(&self, blob: &[u8]) -> Result<([u32; 11], [f64; 3]), u32> {
        let mut info = [0u32; 11];
        let mut rng = [0.0f64; 3];
        let rc = unsafe {
            (self.get_blob_info)(
                blob.as_ptr(),
                blob.len() as u32,
                info.as_mut_ptr(),
                rng.as_mut_ptr(),
                11,
                3,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok((info, rng))
    }

    fn c_get_data_ranges(
        &self,
        blob: &[u8],
        n_depth: usize,
        n_bands: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), u32> {
        let len = n_depth * n_bands;
        let mut mins = vec![0.0f64; len];
        let mut maxs = vec![0.0f64; len];
        let rc = unsafe {
            (self.get_data_ranges)(
                blob.as_ptr(),
                blob.len() as u32,
                n_depth as i32,
                n_bands as i32,
                mins.as_mut_ptr(),
                maxs.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok((mins, maxs))
    }

    fn c_decode<T: LercSample>(
        &self,
        blob: &[u8],
        n_depth: usize,
        n_cols: usize,
        n_rows: usize,
        n_bands: usize,
        n_masks: usize,
    ) -> Result<(Vec<T>, Vec<u8>), u32> {
        let total = n_depth * n_cols * n_rows * n_bands;
        let mut data = vec![T::zero(); total];
        let mut mask = vec![0u8; n_cols * n_rows * n_masks];
        let mptr = if n_masks == 0 {
            std::ptr::null_mut()
        } else {
            mask.as_mut_ptr()
        };
        let rc = unsafe {
            (self.decode)(
                blob.as_ptr(),
                blob.len() as u32,
                n_masks as i32,
                mptr,
                n_depth as i32,
                n_cols as i32,
                n_rows as i32,
                n_bands as i32,
                T::DATA_TYPE as u32,
                data.as_mut_ptr().cast::<c_void>(),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok((data, mask))
    }

    fn c_decode_to_double(
        &self,
        blob: &[u8],
        n_depth: usize,
        n_cols: usize,
        n_rows: usize,
        n_bands: usize,
        n_masks: usize,
    ) -> Result<(Vec<f64>, Vec<u8>), u32> {
        let total = n_depth * n_cols * n_rows * n_bands;
        let mut data = vec![0.0f64; total];
        let mut mask = vec![0u8; n_cols * n_rows * n_masks];
        let mptr = if n_masks == 0 {
            std::ptr::null_mut()
        } else {
            mask.as_mut_ptr()
        };
        let rc = unsafe {
            (self.decode_to_double)(
                blob.as_ptr(),
                blob.len() as u32,
                n_masks as i32,
                mptr,
                n_depth as i32,
                n_cols as i32,
                n_rows as i32,
                n_bands as i32,
                data.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok((data, mask))
    }

    fn c_decode_4d<T: LercSample>(
        &self,
        blob: &[u8],
        n_depth: usize,
        n_cols: usize,
        n_rows: usize,
        n_bands: usize,
        n_masks: usize,
    ) -> Result<Decoded4D<T>, u32> {
        let total = n_depth * n_cols * n_rows * n_bands;
        let mut data = vec![T::zero(); total];
        let mut mask = vec![0u8; n_cols * n_rows * n_masks];
        let mptr = if n_masks == 0 {
            std::ptr::null_mut()
        } else {
            mask.as_mut_ptr()
        };
        let mut uses_nd = vec![0u8; n_bands];
        let mut nd_vals = vec![0.0f64; n_bands];
        let rc = unsafe {
            (self.decode_4d)(
                blob.as_ptr(),
                blob.len() as u32,
                n_masks as i32,
                mptr,
                n_depth as i32,
                n_cols as i32,
                n_rows as i32,
                n_bands as i32,
                T::DATA_TYPE as u32,
                data.as_mut_ptr().cast::<c_void>(),
                uses_nd.as_mut_ptr(),
                nd_vals.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok((data, mask, uses_nd, nd_vals))
    }

    fn c_decode_to_double_4d(
        &self,
        blob: &[u8],
        n_depth: usize,
        n_cols: usize,
        n_rows: usize,
        n_bands: usize,
        n_masks: usize,
    ) -> Result<Decoded4D<f64>, u32> {
        let total = n_depth * n_cols * n_rows * n_bands;
        let mut data = vec![0.0f64; total];
        let mut mask = vec![0u8; n_cols * n_rows * n_masks];
        let mptr = if n_masks == 0 {
            std::ptr::null_mut()
        } else {
            mask.as_mut_ptr()
        };
        let mut uses_nd = vec![0u8; n_bands];
        let mut nd_vals = vec![0.0f64; n_bands];
        let rc = unsafe {
            (self.decode_to_double_4d)(
                blob.as_ptr(),
                blob.len() as u32,
                n_masks as i32,
                mptr,
                n_depth as i32,
                n_cols as i32,
                n_rows as i32,
                n_bands as i32,
                data.as_mut_ptr(),
                uses_nd.as_mut_ptr(),
                nd_vals.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok((data, mask, uses_nd, nd_vals))
    }
}

fn check_sample_roundtrip<T: LercSample + std::fmt::Debug>(
    oracle: &LibLercOracle,
    label: &str,
    data: &[T],
    ver: CodecVersion,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    mask: Option<&[u8]>,
    max_z_err: f64,
) {
    // 1. Rust encode -> C decode + Rust decode
    let r_blob = encode(
        data, n_depth, n_cols, n_rows, n_bands, n_masks, mask, max_z_err, ver,
    )
    .unwrap_or_else(|e| panic!("{label}: rust encode failed: {e}"));

    let r_info =
        parse_blob_info(&r_blob).unwrap_or_else(|e| panic!("{label}: parse_blob_info failed: {e}"));
    let (c_info, c_rng) = oracle
        .c_get_blob_info(&r_blob)
        .unwrap_or_else(|rc| panic!("{label}: C getBlobInfo failed on rust blob rc={rc}"));
    assert_eq!(
        r_info.to_c_info_array(),
        c_info,
        "{label}: InfoArr mismatch on rust blob"
    );
    if r_info.n_valid_pixels > 0 {
        assert_eq!(
            r_info.to_c_data_range_array(),
            c_rng,
            "{label}: DataRange mismatch on rust blob"
        );
    }

    if ver >= CodecVersion::Lerc2V4 && r_info.n_uses_no_data_value == 0 {
        let r_dr = get_data_ranges(&r_blob, n_depth, n_bands).expect("rust get_data_ranges");
        let (c_mins, c_maxs) = oracle
            .c_get_data_ranges(&r_blob, n_depth, n_bands)
            .expect("C getDataRanges on rust blob");
        assert_eq!(r_dr.mins, c_mins, "{label}: rust/C mins mismatch");
        assert_eq!(r_dr.maxs, c_maxs, "{label}: rust/C maxs mismatch");
    }

    let eff_n_masks = if n_masks == 0 { 0 } else { n_masks };
    let (c_dec, c_dec_m) = oracle
        .c_decode::<T>(&r_blob, n_depth, n_cols, n_rows, n_bands, eff_n_masks)
        .unwrap_or_else(|rc| {
            let c_ref = if ver == CodecVersion::Lerc1 {
                Vec::new()
            } else {
                oracle.c_encode_for_version(
                    data,
                    ver.as_u32() as i32,
                    n_depth,
                    n_cols,
                    n_rows,
                    n_bands,
                    n_masks,
                    mask,
                    max_z_err,
                ).unwrap_or_default()
            };
            let first_diff = r_blob
                .iter()
                .zip(c_ref.iter())
                .enumerate()
                .find(|&(idx, (a, b))| idx >= 14 && a != b)
                .map(|(idx, _)| idx);
            let ctx = first_diff.unwrap_or(0);
            let lo = ctx.saturating_sub(8);
            let hi_r = (ctx + 24).min(r_blob.len());
            let hi_c = (ctx + 24).min(c_ref.len());
            panic!("{label}: C decode failed on rust blob rc={rc} (r_len={}, c_len={}, first_diff={first_diff:?} @lo={lo})\n  r_ctx={:02x?}\n  c_ctx={:02x?}", r_blob.len(), c_ref.len(), &r_blob[lo..hi_r], &c_ref[lo..hi_c]);
        });

    let mut r_dec = vec![T::zero(); data.len()];
    let mut r_dec_m = vec![0u8; n_cols * n_rows * eff_n_masks];
    let r_m_opt = if eff_n_masks > 0 {
        Some(r_dec_m.as_mut_slice())
    } else {
        None
    };
    decode(
        &r_blob,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        eff_n_masks,
        r_m_opt,
        &mut r_dec,
    )
    .unwrap_or_else(|e| panic!("{label}: rust decode failed on rust blob: {e}"));

    let mut r_dec_f64 = vec![0.0f64; data.len()];
    let mut r_dec_f64_m = vec![0u8; n_cols * n_rows * eff_n_masks.max(1)];
    let r_f64_m_opt = if eff_n_masks > 0 {
        Some(r_dec_f64_m.as_mut_slice())
    } else {
        None
    };
    decode_to_f64(
        &r_blob,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        eff_n_masks,
        r_f64_m_opt,
        &mut r_dec_f64,
    )
    .unwrap_or_else(|e| panic!("{label}: rust decode_to_f64 failed: {e}"));

    if eff_n_masks > 0 {
        assert_eq!(r_dec_m, c_dec_m, "{label}: decoded mask mismatch");
    }

    let n_pixels = n_cols * n_rows;
    let per_band = n_pixels * n_depth;
    let tol = max_z_err * 1.000_01 + 1e-6;
    for b in 0..n_bands {
        for px in 0..n_pixels {
            let valid = if eff_n_masks == 0 {
                true
            } else if eff_n_masks == 1 {
                c_dec_m[px] != 0
            } else {
                c_dec_m[b * n_pixels + px] != 0
            };
            for d in 0..n_depth {
                let idx = b * per_band + px * n_depth + d;
                if valid {
                    assert_eq!(
                        r_dec[idx].to_f64(),
                        c_dec[idx].to_f64(),
                        "{label}: R vs C mismatch at {idx}"
                    );
                    assert_eq!(
                        r_dec_f64[idx],
                        r_dec[idx].to_f64(),
                        "{label}: decode_to_f64 mismatch at {idx}"
                    );
                    if max_z_err == 0.0 {
                        assert_eq!(r_dec[idx], data[idx], "{label}: lossless mismatch at {idx}");
                    } else {
                        assert!(
                            (r_dec[idx].to_f64() - data[idx].to_f64()).abs() <= tol,
                            "{label}: lossy error exceeded at {idx}: {} vs {} (max={max_z_err})",
                            r_dec[idx].to_f64(),
                            data[idx].to_f64()
                        );
                    }
                }
            }
        }
    }

    // 2. If LERC2 (ver >= 2): C encode -> Rust decode + Rust encode compatibility
    if ver != CodecVersion::Lerc1 {
        let c_blob = oracle
            .c_encode_for_version(
                data,
                ver.as_u32() as i32,
                n_depth,
                n_cols,
                n_rows,
                n_bands,
                n_masks,
                mask,
                max_z_err,
            )
            .unwrap_or_else(|rc| panic!("{label}: C encode_for_version failed rc={rc}"));

        let ri_c = parse_blob_info(&c_blob)
            .unwrap_or_else(|e| panic!("{label}: parse_blob_info on C blob failed: {e}"));
        let (ci_c, cr_c) = oracle.c_get_blob_info(&c_blob).unwrap();
        assert_eq!(
            ri_c.to_c_info_array(),
            ci_c,
            "{label}: InfoArr mismatch on C blob"
        );
        if ri_c.n_valid_pixels > 0 {
            assert_eq!(
                ri_c.to_c_data_range_array(),
                cr_c,
                "{label}: DataRange mismatch on C blob"
            );
        }

        let (c_dec2, c_dec2_m) = oracle
            .c_decode::<T>(&c_blob, n_depth, n_cols, n_rows, n_bands, eff_n_masks)
            .expect("C decode C blob");
        let (c_dbl2, _) = oracle
            .c_decode_to_double(&c_blob, n_depth, n_cols, n_rows, n_bands, eff_n_masks)
            .expect("C decodeToDouble C blob");

        let mut r_dec2 = vec![T::zero(); data.len()];
        let mut r_dec2_m = vec![0u8; n_cols * n_rows * eff_n_masks];
        let r_m2_opt = if eff_n_masks > 0 {
            Some(r_dec2_m.as_mut_slice())
        } else {
            None
        };
        decode(
            &c_blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            eff_n_masks,
            r_m2_opt,
            &mut r_dec2,
        )
        .unwrap_or_else(|e| panic!("{label}: rust decode C blob failed: {e}"));

        let mut r_dbl2 = vec![0.0f64; data.len()];
        let mut r_dbl2_m = vec![0u8; n_cols * n_rows * eff_n_masks.max(1)];
        let r_dbl2_m_opt = if eff_n_masks > 0 {
            Some(r_dbl2_m.as_mut_slice())
        } else {
            None
        };
        decode_to_f64(
            &c_blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            eff_n_masks,
            r_dbl2_m_opt,
            &mut r_dbl2,
        )
        .unwrap_or_else(|e| panic!("{label}: rust decode_to_f64 C blob failed: {e}"));

        if eff_n_masks > 0 {
            assert_eq!(r_dec2_m, c_dec2_m, "{label}: C blob decoded mask mismatch");
        }
        for i in 0..data.len() {
            assert_eq!(
                r_dec2[i].to_f64(),
                c_dec2[i].to_f64(),
                "{label}: rust decode(C blob) mismatch at {i}"
            );
            assert_eq!(
                r_dbl2[i], c_dbl2[i],
                "{label}: rust decode_to_f64(C blob) mismatch at {i}"
            );
        }
    }
}

#[test]
fn differential_all_8_types_all_lerc2_versions() {
    let Some(oracle) = LibLercOracle::open() else {
        return;
    };
    let w = 19usize;
    let h = 17usize;
    let npix = w * h;
    let vers = [
        CodecVersion::Lerc2V2,
        CodecVersion::Lerc2V3,
        CodecVersion::Lerc2V4,
        CodecVersion::Lerc2V5,
        CodecVersion::Lerc2V6,
    ];

    let mask1: Vec<u8> = (0..npix).map(|i| u8::from(i % 7 != 0)).collect();

    for ver in vers {
        // Test all 8 data types (lossless & lossy, masked & unmasked)
        let d_i8: Vec<i8> = (0..npix)
            .map(|i| (((i * 7) % 100) as i16 - 50) as i8)
            .collect();
        check_sample_roundtrip(
            &oracle,
            &format!("i8_{ver:?}_lossless"),
            &d_i8,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("i8_{ver:?}_lossy_mask"),
            &d_i8,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            2.0,
        );

        let d_u8: Vec<u8> = (0..npix).map(|i| 180 + ((i * 5) % 60) as u8).collect();
        check_sample_roundtrip(
            &oracle,
            &format!("u8_{ver:?}_lossless"),
            &d_u8,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("u8_{ver:?}_lossy_mask"),
            &d_u8,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            1.5,
        );

        let d_i16: Vec<i16> = (0..npix)
            .map(|i| ((i as i32 * 73) % 4000 - 2000) as i16)
            .collect();
        check_sample_roundtrip(
            &oracle,
            &format!("i16_{ver:?}_lossless"),
            &d_i16,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("i16_{ver:?}_lossy"),
            &d_i16,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            5.0,
        );

        let d_u16: Vec<u16> = (0..npix).map(|i| ((i * 197) % 50000) as u16).collect();
        check_sample_roundtrip(
            &oracle,
            &format!("u16_{ver:?}_lossless"),
            &d_u16,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("u16_{ver:?}_lossy"),
            &d_u16,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            10.0,
        );

        let d_i32: Vec<i32> = (0..npix).map(|i| (i as i32) * 1234 - 100_000).collect();
        check_sample_roundtrip(
            &oracle,
            &format!("i32_{ver:?}_lossless"),
            &d_i32,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("i32_{ver:?}_lossy"),
            &d_i32,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            50.0,
        );

        let d_u32: Vec<u32> = (0..npix).map(|i| (i as u32) * 10_000 + 70_000).collect();
        check_sample_roundtrip(
            &oracle,
            &format!("u32_{ver:?}_lossless"),
            &d_u32,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("u32_{ver:?}_lossy"),
            &d_u32,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            25.0,
        );

        let d_f32: Vec<f32> = (0..npix).map(|i| (i as f32) * 0.125 - 10.5).collect();
        check_sample_roundtrip(
            &oracle,
            &format!("f32_{ver:?}_lossless"),
            &d_f32,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("f32_{ver:?}_lossy"),
            &d_f32,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            0.05,
        );

        let d_f64: Vec<f64> = (0..npix).map(|i| (i as f64) * 0.03125 + 100.25).collect();
        check_sample_roundtrip(
            &oracle,
            &format!("f64_{ver:?}_lossless"),
            &d_f64,
            ver,
            1,
            w,
            h,
            1,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("f64_{ver:?}_lossy"),
            &d_f64,
            ver,
            1,
            w,
            h,
            1,
            1,
            Some(&mask1),
            0.005,
        );
    }

    // LERC1 parity: Rust encode -> C decode + Rust decode
    let d_lerc1: Vec<f32> = (0..npix).map(|i| ((i % 23) as f32) * 1.5 - 8.0).collect();
    check_sample_roundtrip(
        &oracle,
        "lerc1_lossless",
        &d_lerc1,
        CodecVersion::Lerc1,
        1,
        w,
        h,
        1,
        0,
        None,
        0.0,
    );
    check_sample_roundtrip(
        &oracle,
        "lerc1_lossy_mask",
        &d_lerc1,
        CodecVersion::Lerc1,
        1,
        w,
        h,
        1,
        1,
        Some(&mask1),
        0.1,
    );
}

#[test]
fn differential_multidepth_multiband_masks_huffman_bitplane() {
    let Some(oracle) = LibLercOracle::open() else {
        return;
    };

    // Multi-band (nBands=3) x nMasks = 0, 1, 3 + nDepth = 3 (for v4, v5, v6)
    let w = 24usize;
    let h = 24usize;
    let npix = w * h;
    let n_depth = 3usize;
    let n_bands = 3usize;
    let mask_shared: Vec<u8> = (0..npix).map(|i| u8::from(i % 11 != 0)).collect();
    let mask_multi: Vec<u8> = (0..n_bands * npix)
        .map(|i| u8::from(!(i + i / npix).is_multiple_of(9)))
        .collect();

    for ver in [
        CodecVersion::Lerc2V4,
        CodecVersion::Lerc2V5,
        CodecVersion::Lerc2V6,
    ] {
        let mut d_i16 = Vec::with_capacity(n_bands * npix * n_depth);
        for b in 0..n_bands {
            for px in 0..npix {
                let base = ((px % 30) + b * 10) as i16 - 100;
                d_i16.push(base);
                d_i16.push(base + 3);
                d_i16.push(base - 4000);
            }
        }
        check_sample_roundtrip(
            &oracle,
            &format!("mb3_d3_m0_{ver:?}"),
            &d_i16,
            ver,
            n_depth,
            w,
            h,
            n_bands,
            0,
            None,
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("mb3_d3_m1_{ver:?}"),
            &d_i16,
            ver,
            n_depth,
            w,
            h,
            n_bands,
            1,
            Some(&mask_shared),
            0.0,
        );
        check_sample_roundtrip(
            &oracle,
            &format!("mb3_d3_m3_{ver:?}"),
            &d_i16,
            ver,
            n_depth,
            w,
            h,
            n_bands,
            n_bands,
            Some(&mask_multi),
            2.0,
        );
    }

    // Large uniform/low-entropy u8 and i8 to trigger Huffman modes 1 & 2, plus 64x64 f32/f64 BitPlane
    let big_w = 64usize;
    let big_h = 64usize;
    let big_n = big_w * big_h;
    let huff_u8_delta: Vec<u8> = (0..big_n)
        .map(|i| ((i / big_w + (i % big_w)) & 0x0f) as u8 + 180)
        .collect();
    let huff_u8_direct: Vec<u8> = (0..big_n)
        .map(|i| if (i * 7) % 3 == 0 { 200 } else { 215 })
        .collect();
    let huff_i8_delta: Vec<i8> = (0..big_n)
        .map(|i| (((i / big_w + (i % big_w)) % 10) as i16 - 50) as i8)
        .collect();
    let huff_f32_bp: Vec<f32> = (0..big_n)
        .map(|i| {
            if (i % big_w) < 32 {
                1.0 + ((i / big_w) as f32) * 0.125
            } else {
                2.5 + ((i * 17) % 200) as f32 * 0.001
            }
        })
        .collect();
    let huff_f64_bp: Vec<f64> = huff_f32_bp.iter().map(|&v| f64::from(v) + 1e-9).collect();

    check_sample_roundtrip(
        &oracle,
        "huff_u8_delta_v6",
        &huff_u8_delta,
        CodecVersion::Lerc2V6,
        1,
        big_w,
        big_h,
        1,
        0,
        None,
        0.0,
    );
    check_sample_roundtrip(
        &oracle,
        "huff_u8_direct_v4",
        &huff_u8_direct,
        CodecVersion::Lerc2V4,
        1,
        big_w,
        big_h,
        1,
        0,
        None,
        0.0,
    );
    check_sample_roundtrip(
        &oracle,
        "huff_i8_delta_v6",
        &huff_i8_delta,
        CodecVersion::Lerc2V6,
        1,
        big_w,
        big_h,
        1,
        0,
        None,
        0.0,
    );
    check_sample_roundtrip(
        &oracle,
        "bitplane_f32_v6",
        &huff_f32_bp,
        CodecVersion::Lerc2V6,
        1,
        big_w,
        big_h,
        1,
        0,
        None,
        0.0,
    );
    check_sample_roundtrip(
        &oracle,
        "bitplane_f64_v6",
        &huff_f64_bp,
        CodecVersion::Lerc2V6,
        1,
        big_w,
        big_h,
        1,
        0,
        None,
        0.0,
    );
}

#[test]
fn differential_4d_nodata_nan_and_tiff_compression_chaining() {
    let Some(oracle) = LibLercOracle::open() else {
        return;
    };

    // Mixed 4D noData + NaN on Float with nDepth = 3, nBands = 2
    let w = 16usize;
    let h = 16usize;
    let npix = w * h;
    let n_depth = 3usize;
    let n_bands = 2usize;
    let nd = -9999.0f64;
    let mut data = Vec::with_capacity(npix * n_depth * n_bands);
    for b in 0..n_bands {
        for px in 0..npix {
            if px == 3 {
                // Entire pixel is noData -> moves to mask!
                data.extend_from_slice(&[-9999.0f32, f32::NAN, -9999.0]);
            } else if px % 5 == 0 {
                // Mixed valid + noData / NaN -> triggers 4D noData in v6!
                data.push((px as f32) * 0.5 + (b as f32) * 10.0);
                data.push(if b == 0 { -9999.0 } else { f32::NAN });
                data.push((px as f32) * 0.25 + 1.0);
            } else {
                data.push((px as f32) * 0.5 + (b as f32) * 10.0);
                data.push((px as f32) * 0.5 + 2.0);
                data.push((px as f32) * 0.25 + 1.0);
            }
        }
    }

    // 1. C 4D encode -> Rust 4D decode
    let c_blob = oracle
        .c_encode_4d(
            &data,
            n_depth,
            w,
            h,
            n_bands,
            0,
            None,
            0.01,
            &[1, 1],
            &[nd, nd],
        )
        .expect("C encode_4D");
    let c_info = parse_blob_info(&c_blob).expect("parse C 4D blob info");
    assert_eq!(c_info.n_uses_no_data_value, n_bands);
    // Legacy decode must reject with HasNoData
    let mut tmp = vec![0.0f32; data.len()];
    assert_eq!(
        decode(&c_blob, n_depth, w, h, n_bands, 0, None, &mut tmp).unwrap_err(),
        LercError::HasNoData
    );
    assert_eq!(
        decode(&c_blob, n_depth, w, h, n_bands, 1, None, &mut tmp).unwrap_err(),
        LercError::WrongParam("valid_bytes_out must be Some when n_masks > 0")
    );

    let (c_dec, c_m, c_u, c_nd) = oracle
        .c_decode_4d::<f32>(&c_blob, n_depth, w, h, n_bands, n_bands)
        .expect("C decode_4D");
    let mut r_dec = vec![0.0f32; data.len()];
    let mut r_m = vec![0u8; npix * n_bands];
    let mut r_u = vec![false; n_bands];
    let mut r_nd = vec![0.0f64; n_bands];
    decode_4d(
        &c_blob,
        n_depth,
        w,
        h,
        n_bands,
        n_bands,
        Some(&mut r_m),
        &mut r_dec,
        &mut r_u,
        &mut r_nd,
    )
    .expect("rust decode_4D");
    assert_eq!(r_m, c_m);
    assert_eq!(r_u, c_u.iter().map(|&x| x != 0).collect::<Vec<_>>());
    assert_eq!(r_nd, c_nd);
    for i in 0..data.len() {
        assert_eq!(r_dec[i], c_dec[i], "4D decoded mismatch at {i}");
    }

    // 2. Rust 4D encode -> C 4D decode + Rust decode_to_f64_4d
    let r_blob = encode_4d(
        &data,
        n_depth,
        w,
        h,
        n_bands,
        0,
        None,
        0.01,
        CodecVersion::Lerc2V6,
        &[true, true],
        &[nd, nd],
    )
    .expect("rust encode_4D");
    let r_info_4d = parse_blob_info(&r_blob).expect("parse rust 4D blob info");
    let c_info_4d = oracle.c_get_blob_info(&r_blob);
    let (c_dec_r, c_m_r, c_u_r, c_nd_r) = oracle
        .c_decode_to_double_4d(&r_blob, n_depth, w, h, n_bands, n_bands)
        .unwrap_or_else(|rc| panic!("C decodeToDouble_4D on rust blob failed rc={rc}: r_info={r_info_4d:?}, c_info={c_info_4d:?}"));
    let mut r_dbl = vec![0.0f64; data.len()];
    let mut r_m2 = vec![0u8; npix * n_bands];
    let mut r_u2 = vec![false; n_bands];
    let mut r_nd2 = vec![0.0f64; n_bands];
    decode_to_f64_4d(
        &r_blob,
        n_depth,
        w,
        h,
        n_bands,
        n_bands,
        Some(&mut r_m2),
        &mut r_dbl,
        &mut r_u2,
        &mut r_nd2,
    )
    .expect("rust decode_to_f64_4d");
    assert_eq!(r_m2, c_m_r);
    assert_eq!(r_u2, c_u_r.iter().map(|&x| x != 0).collect::<Vec<_>>());
    assert_eq!(r_nd2, c_nd_r);
    for i in 0..data.len() {
        assert_eq!(
            r_dbl[i], c_dec_r[i],
            "rust 4D blob C/Rust decode_to_f64_4d mismatch at {i}"
        );
    }

    // 3. Verify mixed NaNs without 4D noData reject cleanly on v6 and match C on v4, plus TIFF Deflate/Zstd roundtrip
    let p_err = compress_tiff_lerc(
        &data,
        n_depth,
        w,
        h,
        n_bands,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V6,
            ..LercParameters::default()
        },
    )
    .unwrap_err();
    assert_eq!(p_err, LercError::NaN);
    let c_v6_nan_err = oracle.c_encode_for_version(&data, 6, n_depth, w, h, n_bands, 0, None, 0.0);
    assert_eq!(c_v6_nan_err, Err(4));
    // On v4, both Rust and libLerc.so.4 accept mixed NaN by substituting -FLT_MAX cleanly.
    let c_v4_mix = oracle
        .c_encode_for_version(&data, 4, n_depth, w, h, n_bands, 0, None, 0.0)
        .expect("C v4 mixed NaN");
    let r_v4_mix = compress_tiff_lerc(
        &data,
        n_depth,
        w,
        h,
        n_bands,
        0,
        None,
        LercParameters::default(),
    )
    .expect("Rust v4 mixed NaN");
    let (mut dec_c_m, mut dec_r_m) = (vec![0u8; npix], vec![0u8; npix]);
    let (mut dec_c_v, mut dec_r_v) = (vec![0.0f32; data.len()], vec![0.0f32; data.len()]);
    decode(
        &c_v4_mix,
        n_depth,
        w,
        h,
        n_bands,
        1,
        Some(&mut dec_c_m),
        &mut dec_c_v,
    )
    .unwrap();
    decode(
        &r_v4_mix,
        n_depth,
        w,
        h,
        n_bands,
        1,
        Some(&mut dec_r_m),
        &mut dec_r_v,
    )
    .unwrap();
    assert_eq!(dec_r_m, dec_c_m);
    assert_eq!(dec_r_v, dec_c_v);

    let clean_f32: Vec<f32> = (0..npix).map(|i| (i as f32) * 0.25).collect();
    for add in [
        AddCompression::None,
        AddCompression::Deflate,
        AddCompression::Zstd,
    ] {
        let params = LercParameters {
            version: CodecVersion::Lerc2V4,
            add_compression: add,
            compression_level: None,
            max_z_error: 0.0,
        };
        let payload = compress_tiff_lerc(&clean_f32, 1, w, h, 1, 0, None, params)
            .expect("compress_tiff_lerc clean");
        let mut out = vec![0.0f32; clean_f32.len()];
        decompress_tiff_lerc(&payload, add, 1, w, h, 1, 0, None, &mut out)
            .expect("decompress_tiff_lerc");
        assert_eq!(out, clean_f32);
    }

    // Avoid unused warning on oracle.encode / read_f64_le if unused directly
    let mut c_buf = vec![0u8; 4096];
    let mut cw = 0u32;
    let rc = unsafe {
        (oracle.encode)(
            clean_f32.as_ptr().cast::<c_void>(),
            DataType::Float as u32,
            1,
            w as i32,
            h as i32,
            1,
            0,
            std::ptr::null(),
            0.0,
            c_buf.as_mut_ptr(),
            c_buf.len() as u32,
            &mut cw,
        )
    };
    assert_eq!(rc, 0);
}

#[test]
fn benchmark_rust_vs_liblerc_c() {
    let Some(oracle) = LibLercOracle::open() else {
        return;
    };
    let w = 256usize;
    let h = 256usize;
    let data: Vec<f32> = (0..(w * h))
        .map(|i| (((i / w) as f32) * 0.75 + ((i % w) as f32) * 0.25).sin() * 100.0)
        .collect();
    let iters = 20;

    let t0 = Instant::now();
    let mut last_r = Vec::new();
    for _ in 0..iters {
        last_r = encode(&data, 1, w, h, 1, 0, None, 0.01, CodecVersion::Lerc2V6).unwrap();
    }
    let r_enc_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t1 = Instant::now();
    let mut out_r = vec![0.0f32; data.len()];
    for _ in 0..iters {
        decode(&last_r, 1, w, h, 1, 0, None, &mut out_r).unwrap();
    }
    let r_dec_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t2 = Instant::now();
    let mut last_c = Vec::new();
    for _ in 0..iters {
        last_c = oracle
            .c_encode_for_version(&data, 6, 1, w, h, 1, 0, None, 0.01)
            .unwrap();
    }
    let c_enc_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = oracle.c_decode::<f32>(&last_c, 1, w, h, 1, 0).unwrap();
    }
    let c_dec_ms = t3.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    eprintln!(
        "256x256 f32 (0.01) | rust enc={r_enc_ms:.3}ms ({} B) dec={r_dec_ms:.3}ms | C enc={c_enc_ms:.3}ms ({} B) dec={c_dec_ms:.3}ms",
        last_r.len(),
        last_c.len()
    );
}

#[cfg(unix)]
fn build_bug_codec_001_lerc1_blob(payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(66 + payload.len());
    b.extend_from_slice(b"CntZImage ");
    b.extend_from_slice(&11i32.to_le_bytes()); // version
    b.extend_from_slice(&8i32.to_le_bytes()); // Float
    b.extend_from_slice(&2i32.to_le_bytes()); // height
    b.extend_from_slice(&2i32.to_le_bytes()); // width
    b.extend_from_slice(&0.0f64.to_le_bytes()); // maxZError
    // Cnt header (empty)
    b.extend_from_slice(&0i32.to_le_bytes());
    b.extend_from_slice(&0i32.to_le_bytes());
    b.extend_from_slice(&0i32.to_le_bytes());
    b.extend_from_slice(&1.0f32.to_le_bytes());
    // Z header
    b.extend_from_slice(&1i32.to_le_bytes());
    b.extend_from_slice(&1i32.to_le_bytes());
    b.extend_from_slice(&(payload.len() as i32).to_le_bytes());
    b.extend_from_slice(&1.0f32.to_le_bytes());
    b.extend_from_slice(payload);
    b
}

#[cfg(unix)]
#[test]
fn verify_bug_codec_001_guard_page_oob_read() {
    use std::os::unix::process::ExitStatusExt;

    if let Ok(mode) = std::env::var("LERC_BUG001_CHILD") {
        type MmapFn = unsafe extern "C" fn(*mut c_void, usize, i32, i32, i32, i64) -> *mut c_void;
        type MprotectFn = unsafe extern "C" fn(*mut c_void, usize, i32) -> i32;
        type MunmapFn = unsafe extern "C" fn(*mut c_void, usize) -> i32;
        type SysconfFn = unsafe extern "C" fn(i32) -> i64;
        let Some(oracle) = LibLercOracle::open() else {
            return;
        };
        let libc = DynLibrary::open_first(&["libc.so.6"]).expect("load libc.so.6");
        let mmap_fn = unsafe { *libc.symbol::<MmapFn>("mmap").unwrap() };
        let mprotect_fn = unsafe { *libc.symbol::<MprotectFn>("mprotect").unwrap() };
        let munmap_fn = unsafe { *libc.symbol::<MunmapFn>("munmap").unwrap() };
        let sysconf_fn = unsafe { *libc.symbol::<SysconfFn>("sysconf").unwrap() };

        // _SC_PAGESIZE = 30 on Linux x86_64
        let page_sz = unsafe { sysconf_fn(30) } as usize;
        let blob = if mode.starts_with("67_") {
            build_bug_codec_001_lerc1_blob(&[0x01])
        } else {
            build_bug_codec_001_lerc1_blob(&[0x41, 0x00])
        };

        // PROT_READ | PROT_WRITE = 3, MAP_PRIVATE | MAP_ANONYMOUS = 0x22
        let base = unsafe { mmap_fn(std::ptr::null_mut(), page_sz * 2, 3, 0x22, -1, 0) };
        assert_ne!(base as isize, -1, "mmap failed");
        let guard = unsafe { base.cast::<u8>().add(page_sz) };
        // PROT_NONE = 0
        assert_eq!(
            unsafe { mprotect_fn(guard.cast::<c_void>(), page_sz, 0) },
            0
        );

        let dst = unsafe { guard.sub(blob.len()) };
        unsafe {
            std::ptr::copy_nonoverlapping(blob.as_ptr(), dst, blob.len());
        }
        if mode.ends_with("_info") {
            let mut info = [0u32; 10];
            let mut dr = [0.0f64; 3];
            let _ = unsafe {
                (oracle.get_blob_info)(
                    dst,
                    blob.len() as u32,
                    info.as_mut_ptr(),
                    dr.as_mut_ptr(),
                    10,
                    3,
                )
            };
        } else {
            let mut out = [0.0f32; 4];
            let _ = unsafe {
                (oracle.decode)(
                    dst,
                    blob.len() as u32,
                    0,
                    std::ptr::null_mut(),
                    1,
                    2,
                    2,
                    1,
                    DataType::Float as u32,
                    out.as_mut_ptr().cast::<c_void>(),
                )
            };
        }
        unsafe {
            munmap_fn(base, page_sz * 2);
        }
        return;
    }

    let Some(_) = LibLercOracle::open() else {
        return;
    };
    let blob67 = build_bug_codec_001_lerc1_blob(&[0x01]);
    let blob68 = build_bug_codec_001_lerc1_blob(&[0x41, 0x00]);
    assert_eq!(blob67.len(), 67);
    assert_eq!(blob68.len(), 68);

    // Safe Rust must reject both truncated LERC1 blobs with Err(...) without panics or OOB reads.
    assert!(parse_blob_info(&blob67).is_err());
    assert!(parse_blob_info(&blob68).is_err());
    let mut out = [0.0f32; 4];
    assert!(decode(&blob67, 1, 2, 2, 1, 0, None, &mut out).is_err());
    assert!(decode(&blob68, 1, 2, 2, 1, 0, None, &mut out).is_err());

    let exe = std::env::current_exe().expect("current_exe");
    for case in ["67_info", "67_dec", "68_info", "68_dec"] {
        let output = std::process::Command::new(&exe)
            .args(["--exact", "verify_bug_codec_001_guard_page_oob_read"])
            .env("LERC_BUG001_CHILD", case)
            .output()
            .expect("spawn child");
        assert_eq!(
            output.status.signal(),
            Some(11),
            "expected libLerc.so.4 SIGSEGV (11) for BUG-CODEC-001 case {case}, got {:?}",
            output.status
        );
    }
}

fn build_bug_codec_004_numbits_zero_blob() -> Vec<u8> {
    let mut data = [0.0f32; 8 * 8];
    data[63] = 1.0;
    let mut blob = encode(&data, 1, 8, 8, 1, 0, None, 0.01, CodecVersion::Lerc2V4).unwrap();
    // Replace tile payload after the 70-byte v4 header + 8-byte per-depth zMin/zMax.
    let payload_start = lerc_rs::header::Lerc2Header::header_len(CodecVersion::Lerc2V4) + 8;
    blob.truncate(payload_start);
    // payload mode = 0 (tiled), block 0: flags=0x81 (u8 offset, col_tag=0, mode=1 bit-stuffed),
    // u8 offset=0, bitstuffer header=0x80 (len_bytes=1, numBits=0), cnt=64 (0x40), trailing pad.
    blob.extend_from_slice(&[0x00, 0x81, 0x00, 0x80, 0x40, 0x00, 0x00, 0x00, 0x00]);
    lerc_rs::header::Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut blob)
        .unwrap();
    blob
}

#[cfg(unix)]
#[test]
fn verify_bug_codec_004_liblerc_numbits_zero_sigsegv() {
    use std::os::unix::process::ExitStatusExt;

    let mut crafted = build_bug_codec_004_numbits_zero_blob();
    if std::env::var_os("LERC_BUG004_CHILD").is_some() {
        let Some(oracle) = LibLercOracle::open() else {
            return;
        };
        let orig_len = crafted.len() as u32;
        crafted.extend_from_slice(&[0u8; 64]);
        let mut out = [0.0f32; 64];
        let _ = unsafe {
            (oracle.decode)(
                crafted.as_ptr(),
                orig_len,
                0,
                std::ptr::null_mut(),
                1,
                8,
                8,
                1,
                DataType::Float as u32,
                out.as_mut_ptr().cast::<c_void>(),
            )
        };
        return;
    }

    let Some(oracle) = LibLercOracle::open() else {
        return;
    };

    // Assert Rust rejects the malformed 0x80 (numBits=0) blob cleanly.
    let mut out = [0.0f32; 64];
    assert!(matches!(
        decode(&crafted, 1, 8, 8, 1, 0, None, &mut out),
        Err(LercError::CorruptData(_))
    ));

    // Assert Rust never emits 0x80 (numBits=0) when all residuals quantize to 0 (e.g. non-zero constant
    // or values within +/- max_z_error where residuals all round to 0), and C decodes Rust's output.
    let near_const: Vec<f32> = (0..64).map(|i| 42.125 + ((i % 3) as f32) * 0.001).collect();
    for ver in [CodecVersion::Lerc2V4, CodecVersion::Lerc2V6] {
        let r_blob = encode(&near_const, 1, 8, 8, 1, 0, None, 0.25, ver).unwrap();
        let (c_dec, _) = oracle.c_decode::<f32>(&r_blob, 1, 8, 8, 1, 0).unwrap();
        let mut r_dec = [0.0f32; 64];
        decode(&r_blob, 1, 8, 8, 1, 0, None, &mut r_dec).unwrap();
        assert_eq!(r_dec.as_slice(), c_dec.as_slice());
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(&exe)
        .args([
            "--exact",
            "verify_bug_codec_004_liblerc_numbits_zero_sigsegv",
        ])
        .env("LERC_BUG004_CHILD", "1")
        .output()
        .expect("spawn child");
    assert_eq!(
        output.status.signal(),
        Some(11),
        "expected libLerc.so.4 SIGSEGV (11) for BUG-CODEC-004 0x80 block, got {:?}",
        output.status
    );
}

#[test]
fn differential_r1_conformance_edge_cases() {
    let Some(oracle) = LibLercOracle::open() else {
        return;
    };

    // 1. CONF-001: 17x13 masked u8 and i8 with nDepth=1 and nDepth=3 (Huffman mode 1 masked fallback)
    let (w, h) = (17usize, 13usize);
    let npix = w * h;
    let mut mask = vec![1u8; npix];
    for r in 0..h {
        for c in 0..w {
            if (r < 2 && c < 4) || (c == 0 && r % 3 == 1) || (c > 4 && c < 10 && r % 2 == 0) {
                mask[r * w + c] = 0;
            }
        }
    }
    for nd in [1usize, 3] {
        let data_u8: Vec<u8> = (0..npix * nd)
            .map(|i| ((i / nd) % 13 + (i % nd) * 3) as u8)
            .collect();
        let data_i8: Vec<i8> = data_u8
            .iter()
            .map(|&b| (b as i8).wrapping_sub(64))
            .collect();
        let versions: &[CodecVersion] = if nd == 1 {
            &[
                CodecVersion::Lerc2V2,
                CodecVersion::Lerc2V4,
                CodecVersion::Lerc2V6,
            ]
        } else {
            &[CodecVersion::Lerc2V4, CodecVersion::Lerc2V6]
        };
        for &ver in versions {
            let v_num = ver.as_u32() as i32;
            let c_u8 = oracle
                .c_encode_for_version(&data_u8, v_num, nd, w, h, 1, 1, Some(&mask), 0.0)
                .unwrap();
            let r_u8 = encode(&data_u8, nd, w, h, 1, 1, Some(&mask), 0.0, ver).unwrap();
            let mut dec_c_u8 = vec![0u8; npix * nd];
            let mut dec_m = vec![0u8; npix];
            decode(&c_u8, nd, w, h, 1, 1, Some(&mut dec_m), &mut dec_c_u8).unwrap();
            let (c_dec_r_u8, _) = oracle.c_decode::<u8>(&r_u8, nd, w, h, 1, 1).unwrap();
            for px in 0..npix {
                if mask[px] != 0 {
                    for d in 0..nd {
                        assert_eq!(dec_c_u8[px * nd + d], data_u8[px * nd + d]);
                        assert_eq!(c_dec_r_u8[px * nd + d], data_u8[px * nd + d]);
                    }
                }
            }
            let c_i8 = oracle
                .c_encode_for_version(&data_i8, v_num, nd, w, h, 1, 1, Some(&mask), 0.0)
                .unwrap();
            let r_i8 = encode(&data_i8, nd, w, h, 1, 1, Some(&mask), 0.0, ver).unwrap();
            let mut dec_c_i8 = vec![0i8; npix * nd];
            decode(&c_i8, nd, w, h, 1, 1, Some(&mut dec_m), &mut dec_c_i8).unwrap();
            let (c_dec_r_i8, _) = oracle.c_decode::<i8>(&r_i8, nd, w, h, 1, 1).unwrap();
            for px in 0..npix {
                if mask[px] != 0 {
                    for d in 0..nd {
                        assert_eq!(dec_c_i8[px * nd + d], data_i8[px * nd + d]);
                        assert_eq!(c_dec_r_i8[px * nd + d], data_i8[px * nd + d]);
                    }
                }
            }
        }
    }

    // 2. CONF-002: v6 BitPlane lossless f32 nDepth=1 (gradual float surface) & f64 31x8 nDepth=4
    let (bp_w, bp_h) = (64usize, 48);
    let bp_f32: Vec<f32> = (0..(bp_w * bp_h))
        .map(|i| {
            500.0
                + ((i % bp_w) as f32) * 0.125
                + ((i / bp_w) as f32) * 0.0625
                + 1e-4 * (i as f32).sin()
        })
        .collect();
    let c_bp32 = oracle
        .c_encode_for_version(&bp_f32, 6, 1, bp_w, bp_h, 1, 0, None, 0.0)
        .unwrap();
    let r_bp32 = encode(
        &bp_f32,
        1,
        bp_w,
        bp_h,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(r_bp32.len() <= c_bp32.len());
    let mut r_dec32 = vec![0.0f32; bp_f32.len()];
    decode(&c_bp32, 1, bp_w, bp_h, 1, 0, None, &mut r_dec32).unwrap();
    assert_eq!(r_dec32, bp_f32);
    let (c_dec32, _) = oracle
        .c_decode::<f32>(&r_bp32, 1, bp_w, bp_h, 1, 0)
        .unwrap();
    assert_eq!(c_dec32, bp_f32);

    let bp_f64: Vec<f64> = (0..(31 * 8 * 4))
        .map(|i| 1.0 + (i as f64) * 1e-7 + ((i * 7) as f64).cos() * 1e-3)
        .collect();
    let c_bp64 = oracle
        .c_encode_for_version(&bp_f64, 6, 4, 31, 8, 1, 0, None, 0.0)
        .unwrap();
    let r_bp64 = encode(&bp_f64, 4, 31, 8, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut r_dec64 = vec![0.0f64; bp_f64.len()];
    decode(&c_bp64, 4, 31, 8, 1, 0, None, &mut r_dec64).unwrap();
    for (a, b) in r_dec64.iter().zip(bp_f64.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let (c_dec64, _) = oracle.c_decode::<f64>(&r_bp64, 4, 31, 8, 1, 0).unwrap();
    for (a, b) in c_dec64.iter().zip(bp_f64.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // 3. CONF-004: BitStuffer2 LUT {100, 1100, 4000} & empty 8x8 blocks with nc=17, nDepth=1..3, v2..v6
    let lut_u16: Vec<u16> = (0..16 * 16)
        .map(|i| match i % 5 {
            0 | 1 => 100,
            2 | 3 => 1100,
            _ => 4000,
        })
        .collect();
    for ver in [CodecVersion::Lerc2V4, CodecVersion::Lerc2V6] {
        let r_lut = encode(&lut_u16, 1, 16, 16, 1, 0, None, 0.0, ver).unwrap();
        let c_lut = oracle
            .c_encode_for_version(&lut_u16, ver.as_u32() as i32, 1, 16, 16, 1, 0, None, 0.0)
            .unwrap();
        let mut dec_from_c = vec![0u16; 256];
        decode(&c_lut, 1, 16, 16, 1, 0, None, &mut dec_from_c).unwrap();
        assert_eq!(dec_from_c, lut_u16);
        let (c_from_r, _) = oracle.c_decode::<u16>(&r_lut, 1, 16, 16, 1, 0).unwrap();
        assert_eq!(c_from_r, lut_u16);
    }

    let (mw, mh) = (17usize, 17usize);
    let mut empty_mask = vec![1u8; mw * mh];
    for r in 0..8 {
        for c in 0..8 {
            empty_mask[r * mw + c] = 0; // top-left 8x8 block completely invalid
        }
        for c in 16..17 {
            empty_mask[r * mw + c] = 0; // rightmost 1x8 partial block completely invalid (nc=17)
        }
    }
    for nd in [1usize, 2, 3] {
        let vals_u16: Vec<u16> = (0..mw * mh * nd).map(|i| ((i * 37) % 500) as u16).collect();
        let versions: &[CodecVersion] = if nd == 1 {
            &[
                CodecVersion::Lerc2V2,
                CodecVersion::Lerc2V3,
                CodecVersion::Lerc2V4,
                CodecVersion::Lerc2V5,
                CodecVersion::Lerc2V6,
            ]
        } else {
            &[
                CodecVersion::Lerc2V4,
                CodecVersion::Lerc2V5,
                CodecVersion::Lerc2V6,
            ]
        };
        for &ver in versions {
            let r_emp = encode(&vals_u16, nd, mw, mh, 1, 1, Some(&empty_mask), 0.0, ver).unwrap();
            let c_emp = oracle
                .c_encode_for_version(
                    &vals_u16,
                    ver.as_u32() as i32,
                    nd,
                    mw,
                    mh,
                    1,
                    1,
                    Some(&empty_mask),
                    0.0,
                )
                .unwrap();
            let mut dec_from_c = vec![0u16; vals_u16.len()];
            let mut m_out = vec![0u8; mw * mh];
            decode(&c_emp, nd, mw, mh, 1, 1, Some(&mut m_out), &mut dec_from_c).unwrap();
            let (c_from_r, _) = oracle.c_decode::<u16>(&r_emp, nd, mw, mh, 1, 1).unwrap();
            for px in 0..mw * mh {
                if empty_mask[px] != 0 {
                    for d in 0..nd {
                        assert_eq!(dec_from_c[px * nd + d], vals_u16[px * nd + d]);
                        assert_eq!(c_from_r[px * nd + d], vals_u16[px * nd + d]);
                    }
                }
            }
        }
    }

    // 4. CONF-005: v6 is_int Float/Double promotes max_z_error to 0.5 when < 0.5
    let int_f32: Vec<f32> = (0..64).map(|i| (i as f32) - 20.0).collect();
    let r_is_int = encode(&int_f32, 1, 8, 8, 1, 0, None, 0.25, CodecVersion::Lerc2V6).unwrap();
    let c_is_int = oracle
        .c_encode_for_version(&int_f32, 6, 1, 8, 8, 1, 0, None, 0.25)
        .unwrap();
    assert_eq!(
        lerc_rs::header::Lerc2Header::parse(&r_is_int, false)
            .unwrap()
            .max_z_error,
        lerc_rs::header::Lerc2Header::parse(&c_is_int, false)
            .unwrap()
            .max_z_error
    );
    assert_eq!(
        lerc_rs::header::Lerc2Header::parse(&r_is_int, false)
            .unwrap()
            .max_z_error,
        0.5
    );

    // 5. CONF-007: trailing bytes in parse_blob_info, nvp==0 first band zMin/zMax, LERC1->all 8 T,
    //    LERC2 signed/unsigned cross-type decode, and n_masks checks.
    let mut trail = r_is_int.clone();
    trail.extend_from_slice(b"EXTRA_TRAILING_BYTES");
    let r_tinfo = parse_blob_info(&trail).unwrap();
    let (c_tinfo, _) = oracle.c_get_blob_info(&trail).unwrap();
    assert_eq!(r_tinfo.to_c_info_array(), c_tinfo);
    assert_eq!(r_tinfo.blob_size, r_is_int.len());

    // Multi-band where band 0 has 0 valid pixels and band 1 has values: compare zMin/zMax vs C.
    let mb_data = [0i16, 0, 0, 0, 10, 20, 30, 40];
    let mb_masks = [0u8, 0, 0, 0, 1, 1, 1, 1];
    let r_mb = encode(
        &mb_data,
        1,
        2,
        2,
        2,
        2,
        Some(&mb_masks),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let r_mb_info = parse_blob_info(&r_mb).unwrap();
    let (_, c_mb_dr) = oracle.c_get_blob_info(&r_mb).unwrap();
    assert_eq!(r_mb_info.z_min, c_mb_dr[0]);
    assert_eq!(r_mb_info.z_max, c_mb_dr[1]);

    // LERC1 cross-type decode to all 8 types matching libLerc.so.4
    let l1_src = [1.0f32, 2.25, 3.75, 4.0];
    let l1_blob = encode(&l1_src, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc1).unwrap();
    macro_rules! check_l1_xtype {
        ($ty:ty) => {{
            let (c_dec, _) = oracle.c_decode::<$ty>(&l1_blob, 1, 2, 2, 1, 0).unwrap();
            let mut r_dec = [0 as $ty; 4];
            decode(&l1_blob, 1, 2, 2, 1, 0, None, &mut r_dec).unwrap();
            assert_eq!(r_dec.as_slice(), c_dec.as_slice());
        }};
    }
    check_l1_xtype!(i8);
    check_l1_xtype!(u8);
    check_l1_xtype!(i16);
    check_l1_xtype!(u16);
    check_l1_xtype!(i32);
    check_l1_xtype!(u32);
    check_l1_xtype!(f32);
    check_l1_xtype!(f64);

    // LERC2 same-width signed/unsigned bit-cast cross-decoding (both directions)
    let u8_src = [0u8, 127, 128, 255];
    let u8_b = encode(&u8_src, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
    let (c_i8_from_u8, _) = oracle.c_decode::<i8>(&u8_b, 1, 2, 2, 1, 0).unwrap();
    let mut r_i8_from_u8 = [0i8; 4];
    decode(&u8_b, 1, 2, 2, 1, 0, None, &mut r_i8_from_u8).unwrap();
    assert_eq!(r_i8_from_u8.as_slice(), c_i8_from_u8.as_slice());

    let i8_src = [-128i8, -1, 0, 127];
    let i8_b = encode(&i8_src, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
    let (c_u8_from_i8, _) = oracle.c_decode::<u8>(&i8_b, 1, 2, 2, 1, 0).unwrap();
    let mut r_u8_from_i8 = [0u8; 4];
    decode(&i8_b, 1, 2, 2, 1, 0, None, &mut r_u8_from_i8).unwrap();
    assert_eq!(r_u8_from_i8.as_slice(), c_u8_from_i8.as_slice());

    let i16_src = [-10i16, 0, 50, -32768];
    let i16_b = encode(&i16_src, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V5).unwrap();
    let (c_u16_from_i16, _) = oracle.c_decode::<u16>(&i16_b, 1, 2, 2, 1, 0).unwrap();
    let mut r_u16_from_i16 = [0u16; 4];
    decode(&i16_b, 1, 2, 2, 1, 0, None, &mut r_u16_from_i16).unwrap();
    assert_eq!(r_u16_from_i16.as_slice(), c_u16_from_i16.as_slice());

    let u16_src = [0u16, 100, 32768, 65535];
    let u16_b = encode(&u16_src, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V5).unwrap();
    let (c_i16_from_u16, _) = oracle.c_decode::<i16>(&u16_b, 1, 2, 2, 1, 0).unwrap();
    let mut r_i16_from_u16 = [0i16; 4];
    decode(&u16_b, 1, 2, 2, 1, 0, None, &mut r_i16_from_u16).unwrap();
    assert_eq!(r_i16_from_u16.as_slice(), c_i16_from_u16.as_slice());

    let i32_src = [-1i32, 0, 123_456, i32::MIN];
    let i32_b = encode(&i32_src, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let (c_u32_from_i32, _) = oracle.c_decode::<u32>(&i32_b, 1, 2, 2, 1, 0).unwrap();
    let mut r_u32_from_i32 = [0u32; 4];
    decode(&i32_b, 1, 2, 2, 1, 0, None, &mut r_u32_from_i32).unwrap();
    assert_eq!(r_u32_from_i32.as_slice(), c_u32_from_i32.as_slice());

    let u32_src = [0u32, 42, 0x8000_0000, u32::MAX];
    let u32_b = encode(&u32_src, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let (c_i32_from_u32, _) = oracle.c_decode::<i32>(&u32_b, 1, 2, 2, 1, 0).unwrap();
    let mut r_i32_from_u32 = [0i32; 4];
    decode(&u32_b, 1, 2, 2, 1, 0, None, &mut r_i32_from_u32).unwrap();
    assert_eq!(r_i32_from_u32.as_slice(), c_i32_from_u32.as_slice());
}

#[test]
fn differential_r2_conformance_regressions() {
    let Some(oracle) = LibLercOracle::open() else {
        return;
    };

    // 1. S1-T07-CONF-R2-001 / SPEC-S1T07-R2-002: Pre-v3 (BitStuffer V2) LUT decoding.
    // Repro c2r_rerr_2526: 4x90, 3-band u8 with 4-value tile LUT encoded at version=2.
    let palette = [46u8, 66, 153, 237];
    let mut v2_nb3 = Vec::with_capacity(4 * 90 * 3);
    for b in 0..3 {
        for i in 0..360 {
            v2_nb3.push(palette[(i + b + (i / 13)) % palette.len()]);
        }
    }
    let c_v2_nb3 = oracle
        .c_encode_for_version(&v2_nb3, 2, 1, 4, 90, 3, 0, None, 1.0)
        .unwrap();
    let (c_dec_nb3, _) = oracle.c_decode::<u8>(&c_v2_nb3, 1, 4, 90, 3, 0).unwrap();
    let mut r_dec_nb3 = vec![0u8; v2_nb3.len()];
    decode(&c_v2_nb3, 1, 4, 90, 3, 0, None, &mut r_dec_nb3).unwrap();
    assert_eq!(r_dec_nb3, c_dec_nb3, "c2r_rerr_2526 V2 LUT nb=3 mismatch");
    let mut r_dec_nb3_f64 = vec![0.0f64; v2_nb3.len()];
    decode_to_f64(&c_v2_nb3, 1, 4, 90, 3, 0, None, &mut r_dec_nb3_f64).unwrap();
    assert_eq!(
        r_dec_nb3_f64,
        c_dec_nb3.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()
    );

    // Repro mx_rerr_21103: 64x64 i8 LERC2 v2 masked LUT tiles.
    let mut mx_i8 = Vec::with_capacity(64 * 64);
    let mut mx_i8_mask = Vec::with_capacity(64 * 64);
    for r in 0..64 {
        for c in 0..64 {
            mx_i8_mask.push(u8::from((r * 7 + c * 11) % 10 != 0));
            mx_i8.push(59 + ((((r / 4) * 3 + (c / 4)) % 17) as i8) * 4);
        }
    }
    let c_v2_i8 = oracle
        .c_encode_for_version(&mx_i8, 2, 1, 64, 64, 1, 1, Some(&mx_i8_mask), 2.0)
        .unwrap();
    let (c_dec_i8, c_m_i8) = oracle.c_decode::<i8>(&c_v2_i8, 1, 64, 64, 1, 1).unwrap();
    let mut r_dec_i8 = vec![0i8; 64 * 64];
    let mut r_m_i8 = vec![0u8; 64 * 64];
    decode(&c_v2_i8, 1, 64, 64, 1, 1, Some(&mut r_m_i8), &mut r_dec_i8).unwrap();
    assert_eq!(r_m_i8, c_m_i8);
    for px in 0..64 * 64 {
        if c_m_i8[px] != 0 {
            assert_eq!(r_dec_i8[px], c_dec_i8[px], "mx_rerr_21103 px={px}");
        }
    }

    // 2. S1-T07-CONF-R2-002 / SPEC-S1T07-R2-001: v6 lossless float BitPlane flg > 1 + CONF-R2-006 masked values.
    let mut bp_f32 = Vec::with_capacity(64 * 64 * 3);
    let mut bp_f64 = Vec::with_capacity(64 * 64 * 3);
    let mut bp_mask = Vec::with_capacity(64 * 64);
    for r in 0..64 {
        for c in 0..64 {
            let valid = ((r * 3 + c * 5) % 11) != 0;
            bp_mask.push(u8::from(valid));
            for d in 0..3 {
                let ramp = (r as f64) * 1.25 + (c as f64) * 0.625 + (d as f64) * 3.5;
                bp_f32.push(494.5f32 + (ramp as f32));
                bp_f64.push(111.15f64 + ramp * 0.05);
            }
        }
    }
    let c_bp32 = oracle
        .c_encode_for_version(&bp_f32, 6, 3, 64, 64, 1, 1, Some(&bp_mask), 0.0)
        .unwrap();
    let r_bp32 = encode(
        &bp_f32,
        3,
        64,
        64,
        1,
        1,
        Some(&bp_mask),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let (c_dec_bp32, _) = oracle.c_decode::<f32>(&c_bp32, 3, 64, 64, 1, 1).unwrap();
    let mut r_dec_bp32 = vec![-1.0f32; bp_f32.len()];
    let mut m_bp32 = vec![0u8; 64 * 64];
    decode(&c_bp32, 3, 64, 64, 1, 1, Some(&mut m_bp32), &mut r_dec_bp32).unwrap();
    assert_eq!(m_bp32, bp_mask);
    for (i, (&rv, &cv)) in r_dec_bp32.iter().zip(c_dec_bp32.iter()).enumerate() {
        assert_eq!(
            rv.to_bits(),
            cv.to_bits(),
            "mx_rerr_663103 f32 bit mismatch at {i}"
        );
    }
    let (c_from_r_bp32, _) = oracle.c_decode::<f32>(&r_bp32, 3, 64, 64, 1, 1).unwrap();
    for px in 0..64 * 64 {
        if bp_mask[px] != 0 {
            for d in 0..3 {
                assert_eq!(
                    c_from_r_bp32[px * 3 + d].to_bits(),
                    bp_f32[px * 3 + d].to_bits()
                );
            }
        }
    }

    let c_bp64 = oracle
        .c_encode_for_version(&bp_f64, 6, 3, 64, 64, 1, 1, Some(&bp_mask), 0.0)
        .unwrap();
    let r_bp64 = encode(
        &bp_f64,
        3,
        64,
        64,
        1,
        1,
        Some(&bp_mask),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let (c_dec_bp64, _) = oracle.c_decode::<f64>(&c_bp64, 3, 64, 64, 1, 1).unwrap();
    let mut r_dec_bp64 = vec![-1.0f64; bp_f64.len()];
    let mut m_bp64 = vec![0u8; 64 * 64];
    decode(&c_bp64, 3, 64, 64, 1, 1, Some(&mut m_bp64), &mut r_dec_bp64).unwrap();
    for (i, (&rv, &cv)) in r_dec_bp64.iter().zip(c_dec_bp64.iter()).enumerate() {
        assert_eq!(
            rv.to_bits(),
            cv.to_bits(),
            "mx_rerr_763103 f64 bit mismatch at {i}"
        );
    }
    let (c_from_r_bp64, _) = oracle.c_decode::<f64>(&r_bp64, 3, 64, 64, 1, 1).unwrap();
    for px in 0..64 * 64 {
        if bp_mask[px] != 0 {
            for d in 0..3 {
                assert_eq!(
                    c_from_r_bp64[px * 3 + d].to_bits(),
                    bp_f64[px * 3 + d].to_bits()
                );
            }
        }
    }

    // 3. S1-T07-CONF-R2-003 / SPEC-S1T07-R2-003: Rust->C interoperability repros (888, 389, 550, 1399).
    // Repro r2c_cfail_888: 68x33 f64 v5 maxZ=1e-6 with large dynamic range (would overflow mode=1 num_bits=32).
    let mut f64_888 = Vec::with_capacity(68 * 33);
    for r in 0..33 {
        for c in 0..68 {
            let v = match (r * 68 + c) % 4 {
                0 => 4_943.772_823_764_911,
                1 => -4_337.983_108_993_063,
                2 => 3_357.022_373_622_284_7,
                _ => -123.456_789_012_345,
            };
            f64_888.push(v);
        }
    }
    let r_888 = encode(&f64_888, 1, 68, 33, 1, 0, None, 1e-6, CodecVersion::Lerc2V5).unwrap();
    let (c_dec_888, _) = oracle.c_decode::<f64>(&r_888, 1, 68, 33, 1, 0).unwrap();
    for (&got, &exp) in c_dec_888.iter().zip(f64_888.iter()) {
        assert!(
            (got - exp).abs() <= 1e-6 + 1e-12,
            "r2c_cfail_888 got={got} exp={exp}"
        );
    }

    // Repro r2c_cfail_389: 2x90 u16 nb=3 nm=3 Lerc2V2 with all-valid middle band breaking band-0 mask sharing.
    let mut m389 = vec![1u8; 2 * 90 * 3];
    m389[5] = 0; // band 0 partial (179 valid)
    // band 1 all-valid (180 valid), band 2 has different partial pattern (179 valid)
    m389[2 * 90 * 2 + 11] = 0;
    let d389: Vec<u16> = (0..2 * 90 * 3).map(|i| (i * 19 % 5000) as u16).collect();
    let r_389 = encode(
        &d389,
        1,
        2,
        90,
        3,
        3,
        Some(&m389),
        0.0,
        CodecVersion::Lerc2V2,
    )
    .unwrap();
    let (c_389, cm_389) = oracle.c_decode::<u16>(&r_389, 1, 2, 90, 3, 3).unwrap();
    assert_eq!(cm_389, m389);
    for i in 0..d389.len() {
        if cm_389[i] != 0 {
            assert_eq!(c_389[i], d389[i], "r2c_cfail_389 idx={i}");
        }
    }

    // Repro r2c_cfail_550: 4x1 u8 nb=3 nm=3 Lerc2V6 with partial -> empty -> partial mask transitions.
    let m550 = [1u8, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0];
    let d550 = [11u8, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132];
    let r_550 = encode(
        &d550,
        1,
        4,
        1,
        3,
        3,
        Some(&m550),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let (c_550, cm_550) = oracle.c_decode::<u8>(&r_550, 1, 4, 1, 3, 3).unwrap();
    assert_eq!(cm_550, m550);
    for i in 0..12 {
        if cm_550[i] != 0 {
            assert_eq!(c_550[i], d550[i], "r2c_cfail_550 idx={i}");
        }
    }

    // Repro r2c_cfail_1399: 2x90 nd=2 f32 nb=3 nm=3 Lerc2V5 with partial/all-valid/partial transitions.
    let d1399: Vec<f32> = (0..2 * 90 * 2 * 3)
        .map(|i| (i as f32) * 0.25 - 10.0)
        .collect();
    let r_1399 = encode(
        &d1399,
        2,
        2,
        90,
        3,
        3,
        Some(&m389),
        0.0,
        CodecVersion::Lerc2V5,
    )
    .unwrap();
    let (c_1399, cm_1399) = oracle.c_decode::<f32>(&r_1399, 2, 2, 90, 3, 3).unwrap();
    assert_eq!(cm_1399, m389);
    for px in 0..180 * 3 {
        if cm_1399[px] != 0 {
            assert_eq!(c_1399[px * 2], d1399[px * 2]);
            assert_eq!(c_1399[px * 2 + 1], d1399[px * 2 + 1]);
        }
    }

    // 4. S1-T07-CONF-R2-004 & CONF-R2-006: c2r_info_423 all-invalid band0 + valid band1 metadata & ranges.
    let info_d = [0i32, 0, 2_105_734_080, 2_105_734_080];
    let info_m = [0u8, 0, 1, 1];
    let c_info_blob = oracle
        .c_encode_for_version(&info_d, 6, 1, 1, 2, 2, 2, Some(&info_m), 0.0)
        .unwrap();
    let r_info_blob = encode(
        &info_d,
        1,
        1,
        2,
        2,
        2,
        Some(&info_m),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    for blob in [&c_info_blob, &r_info_blob] {
        let (c_i, c_r) = oracle.c_get_blob_info(blob).unwrap();
        let r_i = parse_blob_info(blob).unwrap();
        assert_eq!(r_i.to_c_info_array(), c_i);
        assert_eq!(r_i.z_min, c_r[0]);
        assert_eq!(r_i.z_max, c_r[1]);
        let (c_mins, c_maxs) = oracle.c_get_data_ranges(blob, 1, 2).unwrap();
        let r_ranges = get_data_ranges(blob, 1, 2).unwrap();
        assert_eq!(r_ranges.mins, c_mins);
        assert_eq!(r_ranges.maxs, c_maxs);
    }

    // Also verify LERC1 max_z_in_img clamping parity against libLerc.so.4.
    let l1_clamp: Vec<f32> = (0..64).map(|i| (i as f32) * 0.7 - 15.0).collect();
    let r_l1 = encode(&l1_clamp, 1, 8, 8, 1, 0, None, 0.25, CodecVersion::Lerc1).unwrap();
    let (c_out, _) = oracle.c_decode::<f32>(&r_l1, 1, 8, 8, 1, 0).unwrap();
    let mut r_out = vec![0.0f32; 64];
    decode(&r_l1, 1, 8, 8, 1, 0, None, &mut r_out).unwrap();
    assert_eq!(r_out, c_out);
}

#[test]
fn differential_r2_randomized_bidirectional() {
    let Some(oracle) = LibLercOracle::open() else {
        return;
    };
    let mut state = 0x5EED_F00D_CAFE_BABEu64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for iter in 0..80usize {
        let dt_idx = (next_u64() % 8) as usize;
        let ver_idx = (next_u64() % 6) as usize;
        let version = match ver_idx {
            0 => CodecVersion::Lerc1,
            1 => CodecVersion::Lerc2V2,
            2 => CodecVersion::Lerc2V3,
            3 => CodecVersion::Lerc2V4,
            4 => CodecVersion::Lerc2V5,
            _ => CodecVersion::Lerc2V6,
        };
        if version == CodecVersion::Lerc1 && dt_idx != 6 {
            continue;
        }
        let n_cols = ((next_u64() % 29) + 1) as usize;
        let n_rows = ((next_u64() % 29) + 1) as usize;
        let (n_depth, n_bands) = if version == CodecVersion::Lerc1 {
            (1, 1)
        } else if version <= CodecVersion::Lerc2V3 {
            (1, ((next_u64() % 3) + 1) as usize)
        } else {
            (
                ((next_u64() % 3) + 1) as usize,
                ((next_u64() % 3) + 1) as usize,
            )
        };
        let n_masks = match next_u64() % 3 {
            0 => 0,
            1 => 1,
            _ => n_bands,
        };
        let mask_opt = if n_masks > 0 {
            let mut m = Vec::with_capacity(n_cols * n_rows * n_masks);
            for _ in 0..n_masks {
                let mode = next_u64() % 5;
                for _ in 0..n_cols * n_rows {
                    m.push(match mode {
                        0 => 1,
                        1 => 0,
                        _ => u8::from((next_u64() % 4) != 0),
                    });
                }
            }
            Some(m)
        } else {
            None
        };
        let max_z_err = match next_u64() % 4 {
            0 => 0.0,
            1 => 0.01,
            2 => 0.5,
            _ => 2.0,
        };
        let total = n_depth * n_cols * n_rows * n_bands;
        let m_ref = mask_opt.as_deref();

        macro_rules! run_type {
            ($ty:ty, $gen:expr, $eq_tol:expr) => {{
                let data: Vec<$ty> = (0..total).map(|_| $gen).collect();
                let r_blob = encode(
                    &data, n_depth, n_cols, n_rows, n_bands, n_masks, m_ref, max_z_err, version,
                )
                .unwrap();

                let (c_info, c_rng) = oracle.c_get_blob_info(&r_blob).unwrap();
                let r_info = parse_blob_info(&r_blob).unwrap();
                assert_eq!(r_info.to_c_info_array(), c_info, "iter={iter} info r_blob");
                assert_eq!(r_info.z_min, c_rng[0]);
                assert_eq!(r_info.z_max, c_rng[1]);

                let (c_from_r, cm_from_r) = oracle
                    .c_decode::<$ty>(&r_blob, n_depth, n_cols, n_rows, n_bands, n_masks)
                    .unwrap();
                let mut r_from_r = vec![<$ty as LercSample>::zero(); total];
                let mut rm_from_r = vec![0u8; n_cols * n_rows * n_masks];
                decode(
                    &r_blob,
                    n_depth,
                    n_cols,
                    n_rows,
                    n_bands,
                    n_masks,
                    (n_masks > 0).then_some(rm_from_r.as_mut_slice()),
                    &mut r_from_r,
                )
                .unwrap();
                assert_eq!(rm_from_r, cm_from_r);

                let n_px = n_cols * n_rows;
                for b in 0..n_bands {
                    let b_mask_r = (n_masks > 0).then(|| {
                        let mi = if n_masks == 1 { 0 } else { b };
                        &cm_from_r[mi * n_px..(mi + 1) * n_px]
                    });
                    for px in 0..n_px {
                        if b_mask_r.is_none_or(|m| m[px] != 0) {
                            for d in 0..n_depth {
                                let idx = (b * n_px + px) * n_depth + d;
                                assert_eq!(
                                    r_from_r[idx].to_f64(),
                                    c_from_r[idx].to_f64(),
                                    "iter={iter} r_blob idx={idx}"
                                );
                                $eq_tol(c_from_r[idx].to_f64(), data[idx].to_f64());
                            }
                        }
                    }
                }

                if version != CodecVersion::Lerc1 {
                    let c_blob = oracle
                        .c_encode_for_version(
                            &data,
                            version.as_u32() as i32,
                            n_depth,
                            n_cols,
                            n_rows,
                            n_bands,
                            n_masks,
                            m_ref,
                            max_z_err,
                        )
                        .unwrap();

                    let (c_info_c, _) = oracle.c_get_blob_info(&c_blob).unwrap();
                    let r_info_c = parse_blob_info(&c_blob).unwrap();
                    assert_eq!(
                        r_info_c.to_c_info_array(),
                        c_info_c,
                        "iter={iter} info c_blob"
                    );

                    let (c_from_c, cm_from_c) = oracle
                        .c_decode::<$ty>(&c_blob, n_depth, n_cols, n_rows, n_bands, n_masks)
                        .unwrap();
                    let mut r_from_c = vec![<$ty as LercSample>::zero(); total];
                    let mut rm_from_c = vec![0u8; n_cols * n_rows * n_masks];
                    decode(
                        &c_blob,
                        n_depth,
                        n_cols,
                        n_rows,
                        n_bands,
                        n_masks,
                        (n_masks > 0).then_some(rm_from_c.as_mut_slice()),
                        &mut r_from_c,
                    )
                    .unwrap();
                    assert_eq!(rm_from_c, cm_from_c);

                    for b in 0..n_bands {
                        let b_mask_c = (n_masks > 0).then(|| {
                            let mi = if n_masks == 1 { 0 } else { b };
                            &cm_from_c[mi * n_px..(mi + 1) * n_px]
                        });
                        for px in 0..n_px {
                            if b_mask_c.is_none_or(|m| m[px] != 0) {
                                for d in 0..n_depth {
                                    let idx = (b * n_px + px) * n_depth + d;
                                    assert_eq!(
                                        r_from_c[idx].to_f64(),
                                        c_from_c[idx].to_f64(),
                                        "iter={iter} c_blob idx={idx}"
                                    );
                                }
                            }
                        }
                    }
                }
            }};
        }

        let check_bound = |got: f64, exp: f64| {
            let tol = max_z_err + 1e-6 * exp.abs().max(1.0);
            assert!(
                (got - exp).abs() <= tol,
                "iter={iter} ver={version:?} dt={dt_idx} bound miss: got={got} exp={exp} tol={tol}"
            );
        };
        match dt_idx {
            0 => run_type!(i8, ((next_u64() % 200) as i32 - 100) as i8, check_bound),
            1 => run_type!(u8, (next_u64() % 200) as u8, check_bound),
            2 => run_type!(
                i16,
                ((next_u64() % 20_000) as i32 - 10_000) as i16,
                check_bound
            ),
            3 => run_type!(u16, (next_u64() % 40_000) as u16, check_bound),
            4 => run_type!(
                i32,
                ((next_u64() % 2_000_000) as i64 - 1_000_000) as i32,
                check_bound
            ),
            5 => run_type!(u32, (next_u64() % 2_000_000) as u32, check_bound),
            6 => run_type!(
                f32,
                ((next_u64() % 10_000) as f32) * 0.125 - 500.0,
                check_bound
            ),
            _ => run_type!(
                f64,
                ((next_u64() % 100_000) as f64) * 0.0625 - 2500.0,
                check_bound
            ),
        }
    }
}
