// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential verification against system `libwebp.so.7` and `libsharpyuv.so.0`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::struct_field_names,
    clippy::too_many_arguments
)]

use core::ffi::{c_float, c_int, c_void};
use std::time::Instant;

use diff_harness::{DynError, DynLibrary};
use webp_rs::sharpyuv::{SharpYuvConfig, rgb_to_yuv420_fast, rgb_to_yuv420_sharp, yuv420_to_rgb};
use webp_rs::{
    DecodeOptions, EncodeOptions, PixelFormat, decode_rgb, decode_rgba, decode_with_options,
    encode_lossless_rgb, encode_lossless_rgba, encode_lossy_rgb, encode_lossy_rgba,
    encode_with_options,
};

const WEBP_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libwebp.so.7",
    "/usr/lib/aarch64-linux-gnu/libwebp.so.7",
    "/usr/lib64/libwebp.so.7",
    "libwebp.so.7",
];

const SHARPYUV_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libsharpyuv.so.0",
    "/usr/lib/aarch64-linux-gnu/libsharpyuv.so.0",
    "/usr/lib64/libsharpyuv.so.0",
    "libsharpyuv.so.0",
];

const WEBP_ENCODER_ABI_VERSION: c_int = 0x0210;

#[repr(C)]
struct CWebPConfig {
    lossless: c_int,
    quality: c_float,
    method: c_int,
    image_hint: c_int,
    target_size: c_int,
    target_psnr: c_float,
    segments: c_int,
    sns_strength: c_int,
    filter_strength: c_int,
    filter_sharpness: c_int,
    filter_type: c_int,
    autofilter: c_int,
    alpha_compression: c_int,
    alpha_filtering: c_int,
    alpha_quality: c_int,
    pass: c_int,
    show_compressed: c_int,
    preprocessing: c_int,
    partitions: c_int,
    partition_limit: c_int,
    emulate_jpeg_size: c_int,
    thread_level: c_int,
    low_memory: c_int,
    near_lossless: c_int,
    exact: c_int,
    use_delta_palette: c_int,
    use_sharp_yuv: c_int,
    qmin: c_int,
    qmax: c_int,
}

#[repr(C)]
struct CWebPMemoryWriter {
    mem: *mut u8,
    size: usize,
    max_size: usize,
    pad: [u32; 1],
}

#[repr(C)]
struct CWebPPicture {
    use_argb: c_int,
    colorspace: c_int,
    width: c_int,
    height: c_int,
    y: *mut u8,
    u: *mut u8,
    v: *mut u8,
    y_stride: c_int,
    uv_stride: c_int,
    a: *mut u8,
    a_stride: c_int,
    pad1: [u32; 2],
    argb: *mut u32,
    argb_stride: c_int,
    pad2: [u32; 3],
    writer: *const c_void,
    custom_ptr: *mut c_void,
    extra_info_type: c_int,
    extra_info: *mut u8,
    stats: *mut c_void,
    error_code: c_int,
    progress_hook: *const c_void,
    user_data: *mut c_void,
    pad3: [u32; 3],
    pad4: *mut u8,
    pad5: *mut u8,
    pad6: [u32; 8],
    memory_: *mut c_void,
    memory_argb_: *mut c_void,
    pad7: [*mut c_void; 2],
}

#[repr(C)]
struct CSharpYuvMatrix {
    rgb_to_y: [c_int; 4],
    rgb_to_u: [c_int; 4],
    rgb_to_v: [c_int; 4],
}

struct LibWebpOracle {
    _lib: DynLibrary,
    decode_rgba: unsafe extern "C" fn(*const u8, usize, *mut c_int, *mut c_int) -> *mut u8,
    decode_rgb: unsafe extern "C" fn(*const u8, usize, *mut c_int, *mut c_int) -> *mut u8,
    encode_rgba:
        unsafe extern "C" fn(*const u8, c_int, c_int, c_int, c_float, *mut *mut u8) -> usize,
    encode_rgb:
        unsafe extern "C" fn(*const u8, c_int, c_int, c_int, c_float, *mut *mut u8) -> usize,
    encode_lossless_rgba:
        unsafe extern "C" fn(*const u8, c_int, c_int, c_int, *mut *mut u8) -> usize,
    encode_lossless_rgb:
        unsafe extern "C" fn(*const u8, c_int, c_int, c_int, *mut *mut u8) -> usize,
    free: unsafe extern "C" fn(*mut c_void),
    get_info: unsafe extern "C" fn(*const u8, usize, *mut c_int, *mut c_int) -> c_int,
    decode_yuv: unsafe extern "C" fn(
        *const u8,
        usize,
        *mut c_int,
        *mut c_int,
        *mut *mut u8,
        *mut *mut u8,
        *mut c_int,
        *mut c_int,
    ) -> *mut u8,
    config_init: unsafe extern "C" fn(*mut CWebPConfig, c_int, c_float, c_int) -> c_int,
    picture_init: unsafe extern "C" fn(*mut CWebPPicture, c_int) -> c_int,
    picture_import_rgba: unsafe extern "C" fn(*mut CWebPPicture, *const u8, c_int) -> c_int,
    picture_free: unsafe extern "C" fn(*mut CWebPPicture),
    mem_writer_init: unsafe extern "C" fn(*mut CWebPMemoryWriter),
    mem_writer_clear: unsafe extern "C" fn(*mut CWebPMemoryWriter),
    mem_write_fn: *const c_void,
    encode: unsafe extern "C" fn(*const CWebPConfig, *mut CWebPPicture) -> c_int,
}

impl LibWebpOracle {
    fn open() -> Result<Self, DynError> {
        let lib = DynLibrary::open_first(WEBP_CANDIDATES)?;
        unsafe {
            Ok(Self {
                decode_rgba: *lib.symbol("WebPDecodeRGBA")?,
                decode_rgb: *lib.symbol("WebPDecodeRGB")?,
                encode_rgba: *lib.symbol("WebPEncodeRGBA")?,
                encode_rgb: *lib.symbol("WebPEncodeRGB")?,
                encode_lossless_rgba: *lib.symbol("WebPEncodeLosslessRGBA")?,
                encode_lossless_rgb: *lib.symbol("WebPEncodeLosslessRGB")?,
                free: *lib.symbol("WebPFree")?,
                get_info: *lib.symbol("WebPGetInfo")?,
                decode_yuv: *lib.symbol("WebPDecodeYUV")?,
                config_init: *lib.symbol("WebPConfigInitInternal")?,
                picture_init: *lib.symbol("WebPPictureInitInternal")?,
                picture_import_rgba: *lib.symbol("WebPPictureImportRGBA")?,
                picture_free: *lib.symbol("WebPPictureFree")?,
                mem_writer_init: *lib.symbol("WebPMemoryWriterInit")?,
                mem_writer_clear: *lib.symbol("WebPMemoryWriterClear")?,
                mem_write_fn: lib.resolve_raw("WebPMemoryWrite")?,
                encode: *lib.symbol("WebPEncode")?,
                _lib: lib,
            })
        }
    }

    fn decode_rgba(&self, data: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
        let (mut w, mut h) = (0, 0);
        let ptr = unsafe { (self.decode_rgba)(data.as_ptr(), data.len(), &raw mut w, &raw mut h) };
        if ptr.is_null() {
            return None;
        }
        let slice = unsafe { core::slice::from_raw_parts(ptr, (w as usize) * (h as usize) * 4) };
        let out = slice.to_vec();
        unsafe { (self.free)(ptr.cast()) };
        Some((w as u32, h as u32, out))
    }

    fn decode_rgb(&self, data: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
        let (mut w, mut h) = (0, 0);
        let ptr = unsafe { (self.decode_rgb)(data.as_ptr(), data.len(), &raw mut w, &raw mut h) };
        if ptr.is_null() {
            return None;
        }
        let slice = unsafe { core::slice::from_raw_parts(ptr, (w as usize) * (h as usize) * 3) };
        let out = slice.to_vec();
        unsafe { (self.free)(ptr.cast()) };
        Some((w as u32, h as u32, out))
    }

    fn get_info(&self, data: &[u8]) -> Option<(u32, u32)> {
        let (mut w, mut h) = (0, 0);
        // SAFETY: `self.get_info` is the live `WebPGetInfo` symbol from `libwebp`, and `data`/`w`/`h` point to valid initialized Rust memory for the call.
        let ok = unsafe { (self.get_info)(data.as_ptr(), data.len(), &raw mut w, &raw mut h) };
        (ok != 0).then_some((w as u32, h as u32))
    }

    #[allow(clippy::type_complexity)]
    fn decode_yuv(&self, data: &[u8]) -> Option<(u32, u32, Vec<u8>, Vec<u8>, Vec<u8>)> {
        let (mut w, mut h, mut stride, mut uv_stride) = (0, 0, 0, 0);
        let mut u_ptr: *mut u8 = core::ptr::null_mut();
        let mut v_ptr: *mut u8 = core::ptr::null_mut();
        // SAFETY: `self.decode_yuv` is the live `WebPDecodeYUV` symbol from `libwebp`, and all out-pointers point to stack locals valid for the call.
        let y_ptr = unsafe {
            (self.decode_yuv)(
                data.as_ptr(),
                data.len(),
                &raw mut w,
                &raw mut h,
                &raw mut u_ptr,
                &raw mut v_ptr,
                &raw mut stride,
                &raw mut uv_stride,
            )
        };
        if y_ptr.is_null() {
            return None;
        }
        let wu = w as usize;
        let hu = h as usize;
        let uw = wu.div_ceil(2);
        let uh = hu.div_ceil(2);
        let y_s = stride as usize;
        let uv_s = uv_stride as usize;
        let mut y = Vec::with_capacity(wu * hu);
        let mut u = Vec::with_capacity(uw * uh);
        let mut v = Vec::with_capacity(uw * uh);
        // SAFETY: Non-null `y_ptr` returned by `WebPDecodeYUV` points to a contiguous `libwebp`-allocated YUV buffer valid for `hu`/`uh` rows at `y_s`/`uv_s` strides until released by `self.free`.
        unsafe {
            for r in 0..hu {
                y.extend_from_slice(core::slice::from_raw_parts(y_ptr.add(r * y_s), wu));
            }
            for r in 0..uh {
                u.extend_from_slice(core::slice::from_raw_parts(u_ptr.add(r * uv_s), uw));
                v.extend_from_slice(core::slice::from_raw_parts(v_ptr.add(r * uv_s), uw));
            }
            (self.free)(y_ptr.cast());
        }
        Some((w as u32, h as u32, y, u, v))
    }

    fn encode_rgb(&self, rgb: &[u8], w: u32, h: u32, q: f32) -> Vec<u8> {
        let mut out_ptr: *mut u8 = core::ptr::null_mut();
        let sz = unsafe {
            (self.encode_rgb)(
                rgb.as_ptr(),
                w as c_int,
                h as c_int,
                (w * 3) as c_int,
                q,
                &raw mut out_ptr,
            )
        };
        assert!(sz > 0 && !out_ptr.is_null());
        let out = unsafe { core::slice::from_raw_parts(out_ptr, sz) }.to_vec();
        unsafe { (self.free)(out_ptr.cast()) };
        out
    }

    fn encode_rgba(&self, rgba: &[u8], w: u32, h: u32, q: f32) -> Vec<u8> {
        let mut out_ptr: *mut u8 = core::ptr::null_mut();
        let sz = unsafe {
            (self.encode_rgba)(
                rgba.as_ptr(),
                w as c_int,
                h as c_int,
                (w * 4) as c_int,
                q,
                &raw mut out_ptr,
            )
        };
        assert!(sz > 0 && !out_ptr.is_null());
        let out = unsafe { core::slice::from_raw_parts(out_ptr, sz) }.to_vec();
        unsafe { (self.free)(out_ptr.cast()) };
        out
    }

    fn encode_lossless_rgb(&self, rgb: &[u8], w: u32, h: u32) -> Vec<u8> {
        let mut out_ptr: *mut u8 = core::ptr::null_mut();
        let sz = unsafe {
            (self.encode_lossless_rgb)(
                rgb.as_ptr(),
                w as c_int,
                h as c_int,
                (w * 3) as c_int,
                &raw mut out_ptr,
            )
        };
        assert!(sz > 0 && !out_ptr.is_null());
        let out = unsafe { core::slice::from_raw_parts(out_ptr, sz) }.to_vec();
        unsafe { (self.free)(out_ptr.cast()) };
        out
    }

    fn encode_lossless_rgba(&self, rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
        let mut out_ptr: *mut u8 = core::ptr::null_mut();
        let sz = unsafe {
            (self.encode_lossless_rgba)(
                rgba.as_ptr(),
                w as c_int,
                h as c_int,
                (w * 4) as c_int,
                &raw mut out_ptr,
            )
        };
        assert!(sz > 0 && !out_ptr.is_null());
        let out = unsafe { core::slice::from_raw_parts(out_ptr, sz) }.to_vec();
        unsafe { (self.free)(out_ptr.cast()) };
        out
    }

    fn encode_rgba_configured(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        lossless: bool,
        quality: f32,
        exact: bool,
        sharp_yuv: bool,
    ) -> Vec<u8> {
        let mut cfg = unsafe { core::mem::zeroed::<CWebPConfig>() };
        assert_ne!(
            unsafe { (self.config_init)(&raw mut cfg, 0, quality, WEBP_ENCODER_ABI_VERSION) },
            0
        );
        cfg.lossless = c_int::from(lossless);
        cfg.exact = c_int::from(exact);
        cfg.use_sharp_yuv = c_int::from(sharp_yuv);

        let mut pic = unsafe { core::mem::zeroed::<CWebPPicture>() };
        assert_ne!(
            unsafe { (self.picture_init)(&raw mut pic, WEBP_ENCODER_ABI_VERSION) },
            0
        );
        pic.use_argb = 1;
        pic.width = w as c_int;
        pic.height = h as c_int;
        assert_ne!(
            unsafe { (self.picture_import_rgba)(&raw mut pic, rgba.as_ptr(), (w * 4) as c_int) },
            0
        );

        let mut writer = unsafe { core::mem::zeroed::<CWebPMemoryWriter>() };
        unsafe { (self.mem_writer_init)(&raw mut writer) };
        pic.writer = self.mem_write_fn;
        pic.custom_ptr = (&raw mut writer).cast();

        let ok = unsafe { (self.encode)(&raw const cfg, &raw mut pic) };
        assert_ne!(ok, 0, "libwebp WebPEncode failed: {}", pic.error_code);
        let out = unsafe { core::slice::from_raw_parts(writer.mem, writer.size) }.to_vec();
        unsafe {
            (self.mem_writer_clear)(&raw mut writer);
            (self.picture_free)(&raw mut pic);
        }
        out
    }
}

fn open_optional<T>(res: Result<T, DynError>, name: &str) -> Option<T> {
    match res {
        Ok(v) => Some(v),
        Err(err)
            if std::env::var("LIBTIFF_ORACLE_OPTIONAL")
                .is_ok_and(|v| !v.is_empty() && v != "0") =>
        {
            eprintln!("Skipping optional system {name} oracle: {err}");
            None
        }
        Err(err) => panic!("system {name} must be installed: {err}"),
    }
}

fn make_natural_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64 / w.max(1) as f64;
            let fy = y as f64 / h.max(1) as f64;
            let r = (128.0 + 110.0 * (fx * 9.0).sin() * (fy * 5.0).cos()).clamp(0.0, 255.0) as u8;
            let g = (120.0 + 100.0 * (fx * 4.0 + fy * 7.0).cos()).clamp(0.0, 255.0) as u8;
            let b = (130.0 + 105.0 * (fy * 11.0).sin()).clamp(0.0, 255.0) as u8;
            rgb.extend_from_slice(&[r, g, b]);
        }
    }
    rgb
}

fn make_sharp_edges_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let block = ((x / 7) ^ (y / 7)) & 3;
            let px = match block {
                0 => [240, 20, 20],
                1 => [20, 230, 220],
                2 => [245, 240, 30],
                _ => [25, 25, 190],
            };
            rgb.extend_from_slice(&px);
        }
    }
    rgb
}

fn make_rgba_with_zero_alpha_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let a = if (x + y) % 5 == 0 {
                0
            } else if (x * y) % 7 == 0 {
                128
            } else {
                255
            };
            let r = ((x * 13 + y * 5) & 0xFF) as u8;
            let g = ((x * 7 + y * 19) & 0xFF) as u8;
            let b = ((x * 23 + y * 3 + 41) & 0xFF) as u8;
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    rgba
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        return 99.9;
    }
    10.0 * (255.0_f64 * 255.0 / mse).log10()
}

fn mean_ssim(a: &[u8], b: &[u8], width: u32, height: u32, channels: usize) -> f64 {
    let w = width as usize;
    let h = height as usize;
    let mut sum = 0.0;
    let mut count = 0usize;
    let c1 = (0.01_f64 * 255.0).powi(2);
    let c2 = (0.03_f64 * 255.0).powi(2);
    for ch in 0..channels {
        for y in (0..h.saturating_sub(7)).step_by(4) {
            for x in (0..w.saturating_sub(7)).step_by(4) {
                let mut mx = 0.0;
                let mut my = 0.0;
                for dy in 0..8 {
                    for dx in 0..8 {
                        let i = ((y + dy) * w + (x + dx)) * channels + ch;
                        mx += f64::from(a[i]);
                        my += f64::from(b[i]);
                    }
                }
                mx /= 64.0;
                my /= 64.0;
                let (mut vx, mut vy, mut cov) = (0.0, 0.0, 0.0);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let i = ((y + dy) * w + (x + dx)) * channels + ch;
                        let dxv = f64::from(a[i]) - mx;
                        let dyv = f64::from(b[i]) - my;
                        vx += dxv * dxv;
                        vy += dyv * dyv;
                        cov += dxv * dyv;
                    }
                }
                vx /= 63.0;
                vy /= 63.0;
                cov /= 63.0;
                let num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
                let den = (mx * mx + my * my + c1) * (vx + vy + c2);
                sum += num / den;
                count += 1;
            }
        }
    }
    if count == 0 { 1.0 } else { sum / count as f64 }
}

#[test]
fn test_differential_lossy_rgb_and_rgba_against_libwebp() {
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };

    for (w, h) in [(17, 13), (32, 32), (64, 48), (128, 96)] {
        let rgb = make_natural_rgb(w, h);
        for q in [20.0f32, 75.0, 95.0] {
            // Rust encode -> C decode AND Rust decode
            let r_webp = encode_lossy_rgb(&rgb, w, h, q).unwrap();
            let (cw, ch, c_dec) = oracle.decode_rgb(&r_webp).expect("C WebPDecodeRGB failed");
            let (rw, rh, r_dec) = decode_rgb(&r_webp).unwrap();
            assert_eq!((cw, ch), (w, h));
            assert_eq!((rw, rh), (w, h));
            assert_eq!(
                c_dec, r_dec,
                "Rust vs C decode mismatch on Rust bitstream ({w}x{h} q={q})"
            );
            // C encode -> Rust decode vs C decode
            let c_webp = oracle.encode_rgb(&rgb, w, h, q);
            let (_, _, c_self) = oracle.decode_rgb(&c_webp).unwrap();
            let (_, _, r_from_c) = decode_rgb(&c_webp).unwrap();
            assert_eq!(
                c_self, r_from_c,
                "Rust decoder diverged from C libwebp on C bitstream ({w}x{h} q={q})"
            );

            let r_psnr = psnr(&rgb, &c_dec);
            let r_ssim = mean_ssim(&rgb, &c_dec, w, h, 3);
            let c_psnr = psnr(&rgb, &c_self);
            let c_ssim = mean_ssim(&rgb, &c_self, w, h, 3);
            assert!(
                r_psnr >= c_psnr - 3.5 && r_ssim >= c_ssim - 0.04,
                "Rust lossy quality gap too large at {w}x{h} q={q}: rust=({r_psnr:.2}dB, {r_ssim:.4}) vs c=({c_psnr:.2}dB, {c_ssim:.4})"
            );
        }

        // RGBA lossy with ALPH chunk
        let rgba = make_rgba_with_zero_alpha_rgb(w, h);
        for q in [20.0f32, 75.0, 95.0] {
            let r_webp = encode_lossy_rgba(&rgba, w, h, q).unwrap();
            let (cw, ch, c_dec) = oracle
                .decode_rgba(&r_webp)
                .expect("C WebPDecodeRGBA failed");
            let (rw, rh, r_dec) = decode_rgba(&r_webp).unwrap();
            assert_eq!((cw, ch), (w, h));
            assert_eq!((rw, rh), (w, h));
            assert_eq!(
                c_dec, r_dec,
                "Rust vs C RGBA decode mismatch on Rust bitstream ({w}x{h} q={q})"
            );
            for i in 0..(w * h) as usize {
                assert_eq!(
                    r_dec[i * 4 + 3],
                    rgba[i * 4 + 3],
                    "alpha mismatch vs Rust decode"
                );
            }

            let c_webp = oracle.encode_rgba(&rgba, w, h, q);
            let (_, _, c_self) = oracle.decode_rgba(&c_webp).unwrap();
            let (_, _, r_from_c) = decode_rgba(&c_webp).unwrap();
            assert_eq!(
                c_self, r_from_c,
                "C->Rust lossy RGBA mismatch at {w}x{h} q={q}"
            );
        }
    }
}

#[test]
fn test_differential_lossless_exact_and_palette_against_libwebp() {
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };

    // 1. RGB lossless across complex gradient + odd dims
    for (w, h) in [(1, 1), (17, 13), (64, 64), (128, 96)] {
        let rgb = make_natural_rgb(w, h);
        for level in [0u8, 3, 6, 9] {
            let r_webp = encode_lossless_rgb(&rgb, w, h, level).unwrap();
            let (_, _, c_dec) = oracle.decode_rgb(&r_webp).unwrap_or_else(|| {
                panic!(
                    "C failed on Rust VP8L at {w}x{h} level={level}, len={}",
                    r_webp.len()
                )
            });
            let (_, _, r_dec) = decode_rgb(&r_webp).unwrap();
            assert_eq!(
                c_dec, rgb,
                "Rust->C lossless RGB mismatch at {w}x{h} level={level}"
            );
            assert_eq!(r_dec, rgb, "Rust->Rust lossless RGB mismatch");
        }
        let c_webp = oracle.encode_lossless_rgb(&rgb, w, h);
        let (_, _, r_from_c) = decode_rgb(&c_webp).unwrap();
        assert_eq!(r_from_c, rgb, "C->Rust lossless RGB mismatch at {w}x{h}");
    }

    // 2. RGBA lossless exact=true vs exact=false on pixels with alpha == 0 and non-zero RGB
    let rgba = make_rgba_with_zero_alpha_rgb(64, 48);
    let r_exact = encode_lossless_rgba(&rgba, 64, 48, 6, true).unwrap();
    let (_, _, c_dec_exact) = oracle.decode_rgba(&r_exact).unwrap();
    let (_, _, r_dec_exact) = decode_rgba(&r_exact).unwrap();
    assert_eq!(
        c_dec_exact, rgba,
        "exact=true failed to preserve A=0 RGB in C decode"
    );
    assert_eq!(
        r_dec_exact, rgba,
        "exact=true failed to preserve A=0 RGB in Rust decode"
    );

    let c_exact = oracle.encode_rgba_configured(&rgba, 64, 48, true, 75.0, true, false);
    let (_, _, r_from_c_exact) = decode_rgba(&c_exact).unwrap();
    assert_eq!(r_from_c_exact, rgba, "C exact=1 -> Rust decode mismatch");

    let r_inexact = encode_lossless_rgba(&rgba, 64, 48, 6, false).unwrap();
    let (_, _, c_dec_inexact) = oracle.decode_rgba(&r_inexact).unwrap();
    let (_, _, r_dec_inexact) = decode_rgba(&r_inexact).unwrap();
    assert_eq!(c_dec_inexact, r_dec_inexact);
    let c_inexact = oracle.encode_lossless_rgba(&rgba, 64, 48);
    let (_, _, c_self_inexact) = oracle.decode_rgba(&c_inexact).unwrap();
    let (_, _, r_from_c_inexact) = decode_rgba(&c_inexact).unwrap();
    assert_eq!(r_from_c_inexact, c_self_inexact);
    for (i, chunk) in r_dec_inexact.chunks_exact(4).enumerate() {
        if rgba[i * 4 + 3] == 0 {
            assert_eq!(
                chunk,
                &[0, 0, 0, 0],
                "exact=false must zero RGB where alpha==0"
            );
        } else {
            assert_eq!(chunk, &rgba[i * 4..i * 4 + 4]);
        }
    }

    // 3. Palette images (2, 4, 16, 200 colors) -> 1-bit, 2-bit, 4-bit, 8-bit ColorIndexing
    for num_colors in [2usize, 4, 16, 200] {
        let mut pal_rgba = vec![0u8; 45 * 37 * 4];
        for i in 0..45 * 37 {
            let idx = (i * 7 + (i / 45) * 3) % num_colors;
            pal_rgba[i * 4] = ((idx * 37) & 0xFF) as u8;
            pal_rgba[i * 4 + 1] = ((idx * 73) & 0xFF) as u8;
            pal_rgba[i * 4 + 2] = ((idx * 19) & 0xFF) as u8;
            pal_rgba[i * 4 + 3] = if idx % 4 == 0 { 180 } else { 255 };
        }
        let r_pal = encode_lossless_rgba(&pal_rgba, 45, 37, 6, true).unwrap();
        let (_, _, c_dec_pal) = oracle.decode_rgba(&r_pal).unwrap();
        let (_, _, r_dec_pal) = decode_rgba(&r_pal).unwrap();
        assert_eq!(
            c_dec_pal, pal_rgba,
            "C decode mismatch on {num_colors}-color palette"
        );
        assert_eq!(
            r_dec_pal, pal_rgba,
            "Rust decode mismatch on {num_colors}-color palette"
        );

        let c_pal = oracle.encode_lossless_rgba(&pal_rgba, 45, 37);
        let (_, _, r_from_c_pal) = decode_rgba(&c_pal).unwrap();
        assert_eq!(
            r_from_c_pal, pal_rgba,
            "C->Rust mismatch on {num_colors}-color palette"
        );
    }
}

#[test]
fn test_sharpyuv_improves_edge_psnr_and_matches_libsharpyuv() {
    let Some(sy_lib) = open_optional(DynLibrary::open_first(SHARPYUV_CANDIDATES), "libsharpyuv")
    else {
        return;
    };
    let Some(webp_oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };

    let (w, h) = (96u32, 96u32);
    let sharp_rgb = make_sharp_edges_rgb(w, h);

    let yuv_fast = rgb_to_yuv420_fast(&sharp_rgb, w, h, (w * 3) as usize).unwrap();
    let yuv_sharp = rgb_to_yuv420_sharp(
        &sharp_rgb,
        w,
        h,
        (w * 3) as usize,
        &SharpYuvConfig::default(),
    )
    .unwrap();

    let rec_fast = yuv420_to_rgb(&yuv_fast, true).unwrap();
    let rec_sharp = yuv420_to_rgb(&yuv_sharp, true).unwrap();
    let psnr_fast = psnr(&sharp_rgb, &rec_fast);
    let psnr_sharp = psnr(&sharp_rgb, &rec_sharp);
    assert!(
        psnr_sharp > psnr_fast,
        "SharpYUV should beat box downsampling on sharp color edges: sharp={psnr_sharp:.2} vs fast={psnr_fast:.2}"
    );

    // Compare against C libsharpyuv SharpYuvConvert
    let get_matrix: unsafe extern "C" fn(c_int) -> *const CSharpYuvMatrix =
        *unsafe { sy_lib.symbol("SharpYuvGetConversionMatrix") }.unwrap();
    let convert: unsafe extern "C" fn(
        *const u8,
        *const u8,
        *const u8,
        c_int,
        c_int,
        c_int,
        *mut u8,
        c_int,
        *mut u8,
        c_int,
        *mut u8,
        c_int,
        c_int,
        c_int,
        c_int,
        *const CSharpYuvMatrix,
    ) -> c_int = *unsafe { sy_lib.symbol("SharpYuvConvert") }.unwrap();

    let mat = unsafe { get_matrix(0) }; // kSharpYuvMatrixWebp
    let mut cy = vec![0u8; (w * h) as usize];
    let mut cu = vec![0u8; ((w / 2) * (h / 2)) as usize];
    let mut cv = vec![0u8; ((w / 2) * (h / 2)) as usize];
    let ok = unsafe {
        convert(
            sharp_rgb.as_ptr(),
            sharp_rgb.as_ptr().add(1),
            sharp_rgb.as_ptr().add(2),
            3,
            (w * 3) as c_int,
            8,
            cy.as_mut_ptr(),
            w as c_int,
            cu.as_mut_ptr(),
            (w / 2) as c_int,
            cv.as_mut_ptr(),
            (w / 2) as c_int,
            8,
            w as c_int,
            h as c_int,
            mat,
        )
    };
    assert_ne!(ok, 0);
    assert_eq!(
        yuv_sharp.y, cy,
        "SharpYUV Y plane mismatch against libsharpyuv.so.0"
    );
    assert_eq!(
        yuv_sharp.u, cu,
        "SharpYUV U plane mismatch against libsharpyuv.so.0"
    );
    assert_eq!(
        yuv_sharp.v, cv,
        "SharpYUV V plane mismatch against libsharpyuv.so.0"
    );

    // Compare end-to-end lossy sharp encoding vs libwebp use_sharp_yuv=1
    let mut sharp_rgba = Vec::with_capacity((w * h * 4) as usize);
    for px in sharp_rgb.chunks_exact(3) {
        sharp_rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    let c_sharp_webp =
        webp_oracle.encode_rgba_configured(&sharp_rgba, w, h, false, 90.0, false, true);
    let r_sharp_webp = encode_with_options(
        &sharp_rgb,
        w,
        h,
        (w * 3) as usize,
        PixelFormat::Rgb,
        &EncodeOptions {
            lossless: false,
            quality: 90.0,
            use_sharp_yuv: true,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let (_, _, c_dec) = webp_oracle.decode_rgb(&c_sharp_webp).unwrap();
    let (_, _, r_dec) = webp_oracle.decode_rgb(&r_sharp_webp).unwrap();
    let c_edge_psnr = psnr(&sharp_rgb, &c_dec);
    let r_edge_psnr = psnr(&sharp_rgb, &r_dec);
    let r_box_webp = encode_with_options(
        &sharp_rgb,
        w,
        h,
        (w * 3) as usize,
        PixelFormat::Rgb,
        &EncodeOptions {
            lossless: false,
            quality: 90.0,
            use_sharp_yuv: false,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let (_, _, r_box_dec) = webp_oracle.decode_rgb(&r_box_webp).unwrap();
    let r_box_edge_psnr = psnr(&sharp_rgb, &r_box_dec);
    assert!(
        r_edge_psnr > r_box_edge_psnr,
        "SharpYUV end-to-end WebP edge PSNR ({r_edge_psnr:.2}) did not beat box ({r_box_edge_psnr:.2})"
    );
    assert!(
        r_edge_psnr >= c_edge_psnr - 4.0,
        "SharpYUV WebP edge PSNR gap too large: rust={r_edge_psnr:.2}, c={c_edge_psnr:.2}"
    );
}

#[test]
fn test_benchmark_summary_vs_libwebp() {
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };

    let (w, h) = (256u32, 256u32);
    let rgb = make_natural_rgb(w, h);
    let rgba = make_rgba_with_zero_alpha_rgb(w, h);

    // Lossy q=75 benchmark
    let t0 = Instant::now();
    let r_lossy = encode_lossy_rgb(&rgb, w, h, 75.0).unwrap();
    let r_enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let (_, _, r_dec) = decode_rgba(&r_lossy).unwrap();
    let r_dec_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let c_lossy = oracle.encode_rgb(&rgb, w, h, 75.0);
    let c_enc_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let t3 = Instant::now();
    let (_, _, c_dec) = oracle.decode_rgb(&c_lossy).unwrap();
    let c_dec_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let mut r_dec_rgb = Vec::with_capacity(rgb.len());
    for px in r_dec.chunks_exact(4) {
        r_dec_rgb.extend_from_slice(&px[..3]);
    }
    let r_psnr = psnr(&rgb, &r_dec_rgb);
    let c_psnr = psnr(&rgb, &c_dec);
    let r_ssim = mean_ssim(&rgb, &r_dec_rgb, w, h, 3);
    let c_ssim = mean_ssim(&rgb, &c_dec, w, h, 3);

    // Lossless benchmark
    let t4 = Instant::now();
    let r_ll = encode_lossless_rgba(&rgba, w, h, 6, true).unwrap();
    let r_ll_enc_ms = t4.elapsed().as_secs_f64() * 1000.0;
    let t5 = Instant::now();
    let _ = decode_with_options(&r_ll, PixelFormat::Rgba, &DecodeOptions::default()).unwrap();
    let r_ll_dec_ms = t5.elapsed().as_secs_f64() * 1000.0;

    let t6 = Instant::now();
    let c_ll = oracle.encode_lossless_rgba(&rgba, w, h);
    let c_ll_enc_ms = t6.elapsed().as_secs_f64() * 1000.0;
    let t7 = Instant::now();
    let _ = oracle.decode_rgba(&c_ll).unwrap();
    let c_ll_dec_ms = t7.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "BENCH 256x256 lossy(q=75): rust_sz={}B psnr={r_psnr:.2}dB ssim={r_ssim:.4} enc={r_enc_ms:.2}ms dec={r_dec_ms:.2}ms | \
         c_sz={}B psnr={c_psnr:.2}dB ssim={c_ssim:.4} enc={c_enc_ms:.2}ms dec={c_dec_ms:.2}ms",
        r_lossy.len(),
        c_lossy.len(),
    );
    eprintln!(
        "BENCH 256x256 lossless: rust_sz={}B enc={r_ll_enc_ms:.2}ms dec={r_ll_dec_ms:.2}ms | \
         c_sz={}B enc={c_ll_enc_ms:.2}ms dec={c_ll_dec_ms:.2}ms",
        r_ll.len(),
        c_ll.len(),
    );
}

#[test]
fn test_sharpyuv_gradients_and_sinusoids_match_libsharpyuv() {
    type GetMatrixFn = unsafe extern "C" fn(c_int) -> *const CSharpYuvMatrix;
    type ConvertFn = unsafe extern "C" fn(
        *const u8,
        *const u8,
        *const u8,
        c_int,
        c_int,
        c_int,
        *mut u8,
        c_int,
        *mut u8,
        c_int,
        *mut u8,
        c_int,
        c_int,
        c_int,
        c_int,
        *const CSharpYuvMatrix,
    ) -> c_int;
    let Some(sharp_lib) = open_optional(DynLibrary::open_first(SHARPYUV_CANDIDATES), "libsharpyuv")
    else {
        return;
    };
    let (get_matrix, convert) = unsafe {
        (
            *sharp_lib
                .symbol::<GetMatrixFn>("SharpYuvGetConversionMatrix")
                .unwrap(),
            *sharp_lib.symbol::<ConvertFn>("SharpYuvConvert").unwrap(),
        )
    };
    let mat = unsafe { get_matrix(0) };
    assert!(!mat.is_null());

    for (kind, w, h) in [
        ("gradient", 27u32, 58u32),
        ("sinusoid", 27, 58),
        ("gradient", 65, 37),
        ("sinusoid", 65, 37),
        ("sinusoid", 48, 32),
    ] {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        if kind == "gradient" {
            for y in 0..h {
                for x in 0..w {
                    let r = ((x * 255) / w.saturating_sub(1).max(1)) as u8;
                    let g = ((y * 255) / h.saturating_sub(1).max(1)) as u8;
                    let b = (((x + y) * 255) / (w + h - 1).max(1)) as u8;
                    rgb.extend_from_slice(&[r, g, b]);
                }
            }
        } else {
            rgb = make_natural_rgb(w, h);
        }

        let stride = (w * 3) as usize;
        let yuv_sharp =
            rgb_to_yuv420_sharp(&rgb, w, h, stride, &SharpYuvConfig::default()).unwrap();
        let fast = rgb_to_yuv420_fast(&rgb, w, h, stride).unwrap();
        assert_eq!(fast.y.len(), (w * h) as usize);

        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut cy = vec![0u8; (w * h) as usize];
        let mut cu = vec![0u8; (cw * ch) as usize];
        let mut cv = vec![0u8; (cw * ch) as usize];
        let ok = unsafe {
            convert(
                rgb.as_ptr(),
                rgb.as_ptr().add(1),
                rgb.as_ptr().add(2),
                3,
                stride as c_int,
                8,
                cy.as_mut_ptr(),
                w as c_int,
                cu.as_mut_ptr(),
                cw as c_int,
                cv.as_mut_ptr(),
                cw as c_int,
                8,
                w as c_int,
                h as c_int,
                mat,
            )
        };
        assert_eq!(ok, 1, "libsharpyuv failed on {kind} {w}x{h}");
        assert_eq!(
            yuv_sharp.y, cy,
            "SharpYUV Y mismatch on {kind} {w}x{h} against libsharpyuv.so.0"
        );
        assert_eq!(
            yuv_sharp.u, cu,
            "SharpYUV U mismatch on {kind} {w}x{h} against libsharpyuv.so.0"
        );
        assert_eq!(
            yuv_sharp.v, cv,
            "SharpYUV V mismatch on {kind} {w}x{h} against libsharpyuv.so.0"
        );
    }
}

#[test]
fn test_repro2_differential_oracle_parity() {
    const VP8_RESIDUAL_DIFF_A: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x5c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x50, 0x00, 0x00, 0x00, 0x50, 0x03, 0x00, 0x9d, 0x01, 0x2a, 0x06, 0x00, 0x1f, 0x00,
        0x3f, 0x75, 0xa0, 0xc4, 0x4f, 0x2e, 0x06, 0x01, 0x00, 0x38, 0x05, 0xd1, 0x3d, 0x80, 0x13,
        0xa5, 0xeb, 0xad, 0x9f, 0xfb, 0xa0, 0x00, 0x73, 0x98, 0x40, 0x00, 0xff, 0x77, 0xc2, 0xd7,
        0xd3, 0x83, 0xf1, 0x4c, 0xe7, 0xf6, 0x13, 0x0d, 0x5d, 0xdc, 0xe9, 0xd4, 0x8b, 0xc4, 0xbf,
        0x42, 0xb2, 0xbf, 0x75, 0x12, 0xb2, 0x66, 0x5e, 0xef, 0x5c, 0xa8, 0x58, 0x0d, 0xfc, 0x83,
        0x1f, 0x92, 0x3d, 0x54, 0x0d, 0xfe, 0x81, 0xe0, 0x00, 0x00,
    ];
    const VP8_RESIDUAL_DIFF_B: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x6c, 0x02, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x60, 0x02, 0x00, 0x00, 0x10, 0x13, 0x00, 0x9d, 0x01, 0x2a, 0x2a, 0x00, 0x3e, 0x00,
        0x02, 0x00, 0x34, 0x03, 0xf8, 0x17, 0xe0, 0xd6, 0x5f, 0xd1, 0x3f, 0x80, 0xfe, 0xdc, 0x7f,
        0x55, 0xf5, 0x84, 0xe8, 0xbf, 0xa0, 0xbf, 0x8c, 0x7f, 0x01, 0xfd, 0xc1, 0xfe, 0xf7, 0xff,
        0xff, 0xff, 0xfe, 0x10, 0x2f, 0xff, 0xfe, 0x9f, 0xa8, 0x1b, 0xfe, 0x4b, 0xf8, 0x0f, 0xef,
        0xfe, 0xe0, 0x2f, 0xc4, 0x7f, 0xd0, 0x7f, 0x58, 0xfd, 0xff, 0xff, 0xff, 0xd2, 0x07, 0xf8,
        0x0f, 0xf0, 0x5f, 0xc1, 0x5f, 0x8f, 0xfc, 0x1f, 0xd9, 0xc1, 0x07, 0x81, 0xfe, 0x03, 0xa0,
        0x03, 0xf6, 0x03, 0x62, 0x03, 0xfd, 0x9b, 0x35, 0x8b, 0xf3, 0x1f, 0xcc, 0x4f, 0xe0, 0x31,
        0x6b, 0xe9, 0x06, 0x99, 0xf2, 0x3f, 0x30, 0x9a, 0x37, 0xf8, 0x0f, 0x14, 0x1c, 0xe1, 0xc5,
        0xf7, 0x66, 0xde, 0xf9, 0x3d, 0x00, 0xf9, 0x7b, 0x7a, 0x7c, 0xf4, 0x2b, 0xcc, 0x03, 0xfe,
        0x03, 0xf8, 0x0f, 0xff, 0xff, 0xff, 0xff, 0xc0, 0x73, 0x80, 0x7f, 0x80, 0xff, 0x7d, 0xff,
        0xff, 0xfc, 0x1b, 0xf8, 0x6f, 0xc7, 0xff, 0x57, 0xf8, 0x4f, 0x90, 0x77, 0x5a, 0xf1, 0x47,
        0x60, 0x00, 0xfe, 0xf3, 0xf4, 0xf7, 0xfb, 0x6f, 0xfe, 0xd1, 0xff, 0x95, 0x3f, 0xff, 0xc7,
        0x97, 0x53, 0xf1, 0x6b, 0x01, 0xfe, 0x74, 0x1a, 0x1c, 0xb6, 0x73, 0xcc, 0x53, 0x54, 0x1c,
        0x89, 0x72, 0xc4, 0x90, 0x7b, 0x41, 0xf5, 0xe9, 0xdc, 0xdd, 0x2a, 0x91, 0x3f, 0x7d, 0xfb,
        0xec, 0x7b, 0xf8, 0xd8, 0x1f, 0xee, 0x20, 0x4f, 0xfd, 0xb4, 0x4d, 0x7f, 0xb4, 0x7f, 0xd1,
        0xac, 0x1f, 0xa2, 0xd5, 0x14, 0x8f, 0xba, 0x75, 0xfc, 0x57, 0xe8, 0x05, 0x22, 0x7e, 0xe0,
        0xd6, 0x5d, 0xd4, 0xdf, 0xa5, 0x2f, 0x6d, 0x8b, 0xfc, 0xef, 0x46, 0x9d, 0xb9, 0x0a, 0xfd,
        0x61, 0x3a, 0x9b, 0xf7, 0x7d, 0xe5, 0x27, 0x5e, 0xbe, 0x97, 0xfd, 0x7c, 0xd8, 0x7e, 0x5d,
        0x6a, 0x35, 0xbc, 0xdc, 0xe1, 0x49, 0x1f, 0xfb, 0x23, 0x43, 0x63, 0x51, 0x65, 0xcd, 0x43,
        0xbd, 0xc3, 0xa1, 0xc0, 0x17, 0x90, 0x4f, 0xb6, 0x64, 0x0b, 0x4c, 0xbc, 0x91, 0x5e, 0xd7,
        0xe4, 0x30, 0x73, 0x9b, 0x7c, 0x9c, 0xb3, 0x45, 0x84, 0xec, 0xfc, 0x76, 0xe0, 0x4d, 0xf2,
        0x85, 0x55, 0x36, 0x23, 0x6c, 0xe9, 0x2f, 0x29, 0x6b, 0x4c, 0x1d, 0x78, 0x41, 0xc0, 0x0e,
        0x23, 0xe0, 0xec, 0x9e, 0xe3, 0xb1, 0xc2, 0x15, 0x2e, 0x66, 0x7b, 0xe6, 0x91, 0x02, 0xe5,
        0x12, 0x56, 0x8f, 0xc7, 0x13, 0x03, 0x07, 0xa0, 0x0b, 0x38, 0x16, 0x5d, 0x7e, 0x50, 0x46,
        0xd2, 0x72, 0x74, 0x94, 0xcb, 0x3d, 0x32, 0x93, 0xef, 0xef, 0xed, 0x3c, 0x65, 0x74, 0xb1,
        0x20, 0x8c, 0xbf, 0x80, 0x69, 0x13, 0xd0, 0x08, 0xce, 0xcd, 0xc7, 0xa4, 0x57, 0x3d, 0x80,
        0xfb, 0x40, 0x38, 0x09, 0xf3, 0xd4, 0xe3, 0xc3, 0x45, 0xed, 0xcf, 0xff, 0xdc, 0x21, 0x4f,
        0xab, 0xba, 0x9e, 0xda, 0x0b, 0x2f, 0xde, 0x5d, 0x9b, 0xb5, 0x0f, 0x72, 0xf8, 0x80, 0x87,
        0xa8, 0xdf, 0x62, 0x35, 0x6a, 0x40, 0x98, 0x9b, 0xad, 0x19, 0x80, 0x61, 0x33, 0x15, 0x87,
        0xd6, 0xc5, 0xc3, 0x98, 0x40, 0x69, 0xe0, 0x7e, 0xd3, 0x42, 0x35, 0x41, 0x89, 0xc5, 0x01,
        0x72, 0xcb, 0x88, 0xe3, 0x2d, 0x93, 0xfa, 0xbe, 0x41, 0x22, 0x99, 0x3d, 0x81, 0x65, 0xbe,
        0x26, 0x88, 0xa4, 0x8a, 0xfd, 0x43, 0x06, 0xe7, 0x9a, 0x19, 0xa9, 0x74, 0xac, 0x2f, 0xd7,
        0xd5, 0xed, 0xb7, 0x88, 0x70, 0x1b, 0x35, 0xfe, 0x7f, 0x9f, 0x8b, 0xc5, 0x9f, 0x06, 0x8f,
        0x75, 0xe3, 0xfa, 0x4a, 0xe7, 0x01, 0x71, 0xaf, 0x45, 0xdb, 0x9a, 0x69, 0x50, 0xde, 0x83,
        0xff, 0xfd, 0xd3, 0xe5, 0xf8, 0x87, 0x1f, 0xd3, 0xd9, 0x75, 0x2c, 0x3f, 0xa1, 0x74, 0x26,
        0x41, 0x59, 0x40, 0x82, 0xc2, 0x0a, 0x1f, 0x35, 0x7c, 0x04, 0x9f, 0x33, 0x58, 0x3a, 0xf0,
        0x83, 0x80, 0x1c, 0x31, 0x17, 0xe5, 0x83, 0xeb, 0x4a, 0xa1, 0x2c, 0x37, 0x60, 0x29, 0xd9,
        0xdc, 0xfc, 0xd8, 0x15, 0x65, 0x1b, 0x1b, 0x42, 0x21, 0x23, 0x08, 0x3a, 0x1d, 0x87, 0xd5,
        0x4c, 0xe6, 0xbf, 0x77, 0xed, 0x9a, 0x06, 0x73, 0x32, 0x31, 0x54, 0xa0, 0xb0, 0x2f, 0x35,
        0x8b, 0xbf, 0x9f, 0x7e, 0xdd, 0xb8, 0x75, 0x77, 0x8d, 0x5f, 0xe7, 0xf9, 0x90, 0x71, 0xab,
        0xc0, 0x66, 0xc9, 0x5c, 0x66, 0x29, 0xad, 0xbe, 0x49, 0x25, 0x65, 0xa8, 0x00,
    ];
    const ALPH_CORRUPT_RGB_IGNORED: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x68, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x58, 0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x34, 0x00, 0x00,
        0x41, 0x4c, 0x50, 0x48, 0x1f, 0x00, 0x00, 0x00, 0x11, 0x0f, 0x30, 0xff, 0x11, 0x11, 0x42,
        0x4d, 0x00, 0x10, 0x8c, 0x2d, 0x86, 0xfe, 0xad, 0x34, 0x99, 0xaf, 0x10, 0x11, 0xfd, 0x1f,
        0x87, 0xf4, 0x53, 0x7c, 0x42, 0xce, 0xdb, 0x89, 0x00, 0x00, 0x56, 0x50, 0x38, 0x20, 0x22,
        0x01, 0x00, 0x00, 0x72, 0x07, 0x00, 0x9d, 0x01, 0x2a, 0x0b, 0x00, 0x35, 0x00, 0x3e, 0x45,
        0x1a, 0x83, 0x48, 0xa2, 0xa1, 0x91, 0x5b, 0xfd, 0x52, 0x2b, 0x44, 0x44, 0xf6, 0x32, 0x87,
        0xe0, 0x2f, 0xd7, 0x03, 0x79, 0x16, 0x18, 0x21, 0x3c, 0x8b, 0xf1, 0x8f, 0x90, 0x33, 0x69,
        0xfb, 0x8d, 0x92, 0x4f, 0x00, 0x0c, 0x16, 0xbf, 0xd6, 0x6d, 0x60, 0x0f, 0x40, 0x0f, 0xd4,
        0x0e, 0xb7, 0x6f, 0xf8, 0x01, 0x25, 0x93, 0x21, 0x79, 0x84, 0x00, 0x00, 0x51, 0x00, 0x00,
        0x1f, 0x00, 0x00, 0x25, 0x00, 0x00, 0xfe, 0xe7, 0x19, 0xfc, 0x7f, 0xf9, 0x84, 0xb7, 0xff,
        0x0d, 0x7e, 0x36, 0x7f, 0xd5, 0x7c, 0x9d, 0x15, 0x56, 0x15, 0x22, 0x73, 0x21, 0xbf, 0xe3,
        0xfc, 0x0a, 0x78, 0xd8, 0xd5, 0x37, 0x32, 0x58, 0x16, 0xfa, 0x8f, 0xc3, 0x0b, 0xc2, 0x47,
        0x25, 0x81, 0xe3, 0x3f, 0x27, 0x52, 0x5c, 0x5d, 0x1f, 0xdb, 0x52, 0xc4, 0xbf, 0xff, 0xec,
        0xc6, 0xff, 0x59, 0xdf, 0xde, 0x45, 0xbd, 0x60, 0x94, 0xe6, 0x1a, 0x0f, 0xff, 0xeb, 0xda,
        0x68, 0x93, 0xef, 0xe6, 0x35, 0x41, 0x38, 0x0d, 0x87, 0x4e, 0x30, 0x00, 0xfa, 0x48, 0x17,
        0x1f, 0x71, 0x75, 0x2f, 0x92, 0xd0, 0xa7, 0x6b, 0xa5, 0x97, 0xf2, 0x30, 0xf7, 0x50, 0xe5,
        0xf0, 0x8d, 0x57, 0xc2, 0xc9, 0x68, 0x6a, 0x1e, 0xae, 0x26, 0x71, 0x00, 0x00, 0xfe, 0xe6,
        0xa7, 0xf8, 0xc8, 0xc5, 0xac, 0xf5, 0xa7, 0x2f, 0x3d, 0x49, 0x7d, 0xb0, 0xce, 0xdf, 0x24,
        0xdb, 0x39, 0x9c, 0x06, 0xd3, 0x8a, 0xab, 0x40, 0x84, 0xef, 0xd9, 0x36, 0xb3, 0x8d, 0xd7,
        0xf3, 0x55, 0xd1, 0x90, 0x00, 0xfe, 0xee, 0x13, 0xf9, 0x5f, 0x92, 0xb4, 0x3f, 0xae, 0x06,
        0x78, 0x80, 0xb9, 0xe3, 0xe9, 0x57, 0x84, 0xb7, 0xd0, 0x93, 0x06, 0x9c, 0x80, 0xe9, 0x2a,
        0x4d, 0xd2, 0xc4, 0x09, 0xae, 0xe5, 0x73, 0xaf, 0x9b, 0xa9, 0x3f, 0x06, 0xae, 0x03, 0x22,
        0x57, 0x53, 0x04, 0xf9, 0x81, 0xec, 0x70, 0x76, 0xae, 0xa3, 0xb5, 0xae, 0x34, 0x89, 0xd5,
        0x76, 0x27, 0xa2, 0x66, 0xda, 0x40, 0x00, 0x00,
    ];
    const VP8_TRUNCATED_ACCEPTED: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x7e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x71, 0x00, 0x00, 0x00, 0xb0, 0x03, 0x00, 0x9d, 0x01, 0x2a, 0x34, 0x00, 0x0c, 0x00,
        0x06, 0x68, 0x8c, 0x11, 0x95, 0x5e, 0x27, 0xf2, 0x83, 0xbc, 0xb1, 0xd2, 0x24, 0x40, 0xa1,
        0x01, 0x83, 0x1d, 0xbc, 0x01, 0xd4, 0x81, 0xe7, 0xfe, 0x10, 0x94, 0x50, 0xac, 0x00, 0xfd,
        0x31, 0xa3, 0xea, 0xba, 0xc6, 0x89, 0xca, 0x9b, 0x10, 0x27, 0x67, 0xa8, 0x28, 0xa7, 0x45,
        0x0f, 0x7b, 0x96, 0x5e, 0x08, 0xf5, 0xba, 0xb4, 0x35, 0x80, 0x8e, 0x54, 0x7c, 0xa2, 0xff,
        0x76, 0xff, 0x4a, 0x7e, 0x16, 0x10, 0xbf, 0x65, 0x42, 0xa7, 0x7f, 0x54, 0x79, 0xec, 0xfa,
        0xee, 0x95, 0xf4, 0xb6, 0xe7, 0x9b, 0x57, 0xfe, 0x88, 0x7d, 0x0d, 0x3a, 0xfc, 0x02, 0xa7,
        0xb9, 0x67, 0xed, 0xa4, 0x27, 0xfc, 0x98, 0x8b, 0x38, 0x3e, 0x5f, 0x69, 0x16, 0x00,
    ];
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };

    for (name, bytes) in [
        ("vp8_residual_diff_a", VP8_RESIDUAL_DIFF_A),
        ("vp8_residual_diff_b", VP8_RESIDUAL_DIFF_B),
    ] {
        let (cw, ch, c_rgb) = oracle.decode_rgb(bytes).unwrap();
        let (rw, rh, r_rgb) = decode_rgb(bytes).unwrap();
        assert_eq!((rw, rh), (cw, ch), "{name} rgb dims");
        assert_eq!(r_rgb, c_rgb, "{name} rgb pixels");

        let (cw_a, ch_a, c_rgba) = oracle.decode_rgba(bytes).unwrap();
        let (rw_a, rh_a, r_rgba) = decode_rgba(bytes).unwrap();
        assert_eq!((rw_a, rh_a), (cw_a, ch_a), "{name} rgba dims");
        assert_eq!(r_rgba, c_rgba, "{name} rgba pixels");
    }

    for (name, bytes) in [
        ("alph_corrupt_rgb_ignored", ALPH_CORRUPT_RGB_IGNORED),
        ("vp8_truncated_accepted", VP8_TRUNCATED_ACCEPTED),
    ] {
        assert!(
            oracle.decode_rgba(bytes).is_none(),
            "{name} C RGBA must fail"
        );
        assert!(decode_rgba(bytes).is_err(), "{name} Rust RGBA must fail");
        assert!(decode_rgb(bytes).is_err(), "{name} Rust RGB must fail");
    }
}

#[test]
fn test_vp8_idct_pass1_wrap16_parity() {
    const VP8_IDCT_PASS1_WRAP16_REPRO: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x80, 0x08, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x73, 0x08, 0x00, 0x00, 0x30, 0x24, 0x00, 0x9D, 0x01, 0x2A, 0x38, 0x00, 0x33, 0x00,
        0x3E, 0x8D, 0x40, 0x9B, 0x4B, 0xA5, 0xA4, 0xAA, 0xA9, 0x08, 0x09, 0x40, 0x11, 0x8D, 0x69,
        0x3B, 0x91, 0x78, 0x6E, 0x9A, 0xC8, 0x2F, 0xAE, 0x9F, 0x15, 0xD8, 0x33, 0x40, 0xFF, 0x28,
        0xFE, 0xB1, 0xE8, 0x0B, 0xF9, 0xD7, 0xF6, 0x9E, 0xD1, 0x7E, 0x53, 0xFB, 0x0F, 0xD0, 0x43,
        0x94, 0x7F, 0x68, 0xF5, 0x03, 0xF9, 0x57, 0xF6, 0x03, 0xBB, 0x67, 0x90, 0x4F, 0x75, 0xFA,
        0x33, 0x7E, 0xB8, 0xFF, 0xB7, 0xF6, 0x77, 0xFB, 0xBF, 0xEC, 0x4F, 0xF9, 0x2F, 0x50, 0x9F,
        0x27, 0xFE, 0xF9, 0xFA, 0xD3, 0xEE, 0x07, 0xF3, 0x67, 0xA2, 0xBF, 0xD9, 0xFF, 0xF4, 0xFF,
        0x9F, 0xFF, 0x7B, 0xE8, 0x17, 0xF3, 0xBF, 0xED, 0x5F, 0xFB, 0xBF, 0xBD, 0xFB, 0x81, 0xFE,
        0x61, 0xFD, 0x9B, 0xFF, 0x57, 0xF7, 0xFF, 0xF6, 0x7F, 0xFF, 0xFF, 0xFF, 0xFC, 0x96, 0xFF,
        0xFF, 0xF7, 0x24, 0xFD, 0x53, 0xF6, 0x3A, 0xFE, 0x03, 0xFB, 0xE4, 0x39, 0x82, 0xFC, 0xD3,
        0xE6, 0x71, 0x36, 0xD9, 0x12, 0x83, 0xD9, 0x04, 0xD8, 0xDF, 0xC9, 0x6B, 0x12, 0x11, 0x7B,
        0x71, 0xFF, 0x75, 0xF5, 0x03, 0xE5, 0x57, 0xE5, 0x5F, 0xEA, 0x07, 0xFA, 0x4F, 0xFB, 0x3F,
        0x50, 0x3F, 0xB2, 0x9E, 0xB0, 0x5F, 0xE9, 0x7D, 0x40, 0xFA, 0x00, 0xFF, 0x35, 0xFF, 0x7B,
        0xEB, 0x07, 0xFF, 0x37, 0xD8, 0x17, 0xFA, 0x1F, 0xF9, 0x1F, 0x60, 0xCF, 0xD9, 0x0F, 0x4B,
        0xBF, 0xDD, 0xBF, 0x80, 0xFF, 0xEC, 0x5F, 0xF1, 0xBF, 0x74, 0x7D, 0xB2, 0x3F, 0xFF, 0xFB,
        0x00, 0xFA, 0x00, 0xDE, 0x9A, 0x17, 0xDF, 0x52, 0x74, 0x81, 0xE2, 0x83, 0xFA, 0x6F, 0x86,
        0x1F, 0xC3, 0xFC, 0xA7, 0x79, 0xD0, 0x7C, 0xBD, 0xE7, 0x13, 0xE6, 0x2F, 0x60, 0x1F, 0xD6,
        0xBF, 0x45, 0x5F, 0x54, 0xDF, 0xB2, 0xFE, 0xC6, 0xBF, 0xAD, 0x8A, 0xF2, 0xD6, 0x09, 0x18,
        0x49, 0x38, 0xAF, 0x19, 0x22, 0x51, 0xA5, 0x3C, 0x71, 0xE1, 0xCE, 0x7F, 0x85, 0x1A, 0x03,
        0x0C, 0x02, 0xA7, 0x74, 0xD5, 0xB0, 0x4D, 0x2B, 0x62, 0x28, 0xAD, 0xDD, 0x52, 0x3C, 0x89,
        0x71, 0x88, 0x09, 0xB8, 0xFE, 0x4B, 0x9F, 0x2C, 0xFE, 0x99, 0xB8, 0xF8, 0x5F, 0x07, 0x17,
        0xFE, 0x70, 0xD9, 0x08, 0x91, 0xAA, 0x83, 0x9A, 0x98, 0x6A, 0x55, 0x49, 0x4B, 0x2F, 0x5A,
        0xAC, 0x42, 0x4A, 0x93, 0x7D, 0x5C, 0xA6, 0x7A, 0x63, 0x2F, 0xF1, 0x83, 0x69, 0xE2, 0xAA,
        0x14, 0xEA, 0xE4, 0x76, 0xBF, 0x72, 0x87, 0x8F, 0xC7, 0x28, 0x19, 0x15, 0x42, 0x9A, 0xBE,
        0x17, 0xC8, 0x71, 0x0E, 0xE1, 0x9E, 0x9D, 0xD1, 0x8F, 0xB0, 0x19, 0x52, 0x14, 0x73, 0xCF,
        0x30, 0x0A, 0xCF, 0x3F, 0xD3, 0xDF, 0x21, 0xEC, 0x76, 0x34, 0xF8, 0x24, 0x82, 0x37, 0x3F,
        0x8F, 0x97, 0xF2, 0x40, 0x28, 0xB1, 0x91, 0x29, 0x83, 0xF9, 0xAF, 0x20, 0x90, 0x66, 0x20,
        0x5D, 0xA5, 0x94, 0xD3, 0x3A, 0x76, 0x23, 0xED, 0x56, 0xC1, 0xAA, 0xC6, 0x06, 0xD1, 0xED,
        0xD1, 0xAD, 0x55, 0x3E, 0xDF, 0x7B, 0x7F, 0xBE, 0x87, 0xEF, 0x22, 0x49, 0xD4, 0xB0, 0x3C,
        0x42, 0xA7, 0x65, 0xCB, 0x01, 0x7E, 0x60, 0xA8, 0x6C, 0xD5, 0x68, 0x5F, 0x32, 0xAE, 0x64,
        0x54, 0xFE, 0xD7, 0x85, 0xDE, 0xF9, 0xDC, 0x1B, 0xB8, 0x03, 0x37, 0x34, 0x9C, 0xAD, 0x32,
        0x93, 0x9F, 0xFE, 0x57, 0xF7, 0xE4, 0x69, 0x45, 0xE8, 0xD8, 0xBD, 0x19, 0x01, 0xFE, 0x96,
        0xDD, 0xA5, 0x5C, 0xB0, 0xA6, 0x39, 0xEF, 0x37, 0x19, 0xFC, 0xD2, 0xDD, 0xB8, 0xB6, 0xC9,
        0xF2, 0x48, 0xE5, 0x81, 0x73, 0x7F, 0xD0, 0x45, 0xDF, 0xC9, 0xCA, 0x34, 0xFA, 0x7D, 0x90,
        0xCE, 0xA9, 0x0D, 0xC9, 0xA8, 0x9F, 0xD8, 0x92, 0x20, 0x8F, 0x5D, 0x86, 0x0C, 0x46, 0xFD,
        0xB8, 0x8E, 0x1A, 0xF9, 0xA8, 0xBB, 0xEE, 0x58, 0x12, 0x08, 0xA8, 0x83, 0x26, 0xF5, 0x87,
        0xAB, 0x17, 0xAC, 0x91, 0x61, 0x60, 0x4B, 0x52, 0x17, 0xCE, 0xAF, 0x08, 0x89, 0x1B, 0x93,
        0x39, 0x69, 0xE3, 0x34, 0x67, 0x71, 0x85, 0x99, 0x7B, 0xC7, 0x8D, 0xD1, 0xAA, 0x34, 0x86,
        0xFE, 0xB8, 0x3D, 0xF2, 0xE6, 0x70, 0xE1, 0xAE, 0xF3, 0x4C, 0xF6, 0xCC, 0x7E, 0x9E, 0x07,
        0x98, 0x4C, 0x9D, 0x96, 0xC8, 0xB0, 0x3C, 0x17, 0x5C, 0x13, 0xDC, 0x6D, 0xE9, 0x7A, 0x95,
        0xD0, 0xAA, 0x1B, 0x5E, 0x58, 0xEA, 0x49, 0x58, 0x3D, 0x79, 0xC2, 0x7E, 0x11, 0x4C, 0xA7,
        0xAD, 0xE7, 0x8F, 0x64, 0x04, 0x09, 0x9E, 0x53, 0xBC, 0xA1, 0x07, 0x77, 0x1F, 0xD6, 0xAC,
        0xC1, 0x5F, 0x4A, 0xA1, 0xFB, 0x3A, 0xF4, 0x61, 0xFD, 0x70, 0xF4, 0x19, 0x8A, 0xC6, 0xA2,
        0x1E, 0x50, 0xF8, 0x22, 0x00, 0x9A, 0xA6, 0x30, 0x38, 0x02, 0x63, 0x1E, 0x8C, 0x42, 0x96,
        0x53, 0xF4, 0xDB, 0xFD, 0x6A, 0xB0, 0x24, 0x09, 0x98, 0x1B, 0x7D, 0x1B, 0xB9, 0x01, 0x3C,
        0x12, 0xA4, 0xA6, 0xFE, 0x1B, 0x7D, 0xBB, 0x4B, 0xD2, 0x2D, 0x95, 0xCD, 0xC2, 0xBC, 0x2B,
        0xA7, 0x1B, 0x57, 0xC0, 0xD6, 0x48, 0x0C, 0x8E, 0x5A, 0xDE, 0x9E, 0x3D, 0xDC, 0x6D, 0xE1,
        0x2D, 0xC5, 0xC4, 0xA5, 0xC6, 0xB2, 0x5A, 0x2F, 0xB2, 0xC5, 0x77, 0x76, 0xD5, 0xCB, 0x2E,
        0x33, 0x5E, 0x0F, 0x7D, 0xDA, 0x6D, 0x7C, 0x9C, 0x0D, 0xEC, 0x33, 0x61, 0xC2, 0x9D, 0xE1,
        0x10, 0x9D, 0xE9, 0xBC, 0x3F, 0xEC, 0xA9, 0x69, 0x12, 0x85, 0xC5, 0x06, 0xE3, 0xB3, 0xFF,
        0xA1, 0x7A, 0x1A, 0x16, 0xB5, 0xB5, 0xDB, 0xA1, 0x08, 0xEE, 0xA3, 0x57, 0x77, 0x5E, 0x6A,
        0xA9, 0xA0, 0x27, 0x13, 0x95, 0xC9, 0x48, 0x09, 0x7D, 0x3D, 0x82, 0xEA, 0x7F, 0x80, 0xDA,
        0x4B, 0xBF, 0x3A, 0x96, 0x7A, 0x86, 0x23, 0xE9, 0xDA, 0x8B, 0x39, 0xE6, 0x23, 0x90, 0xEB,
        0x65, 0x32, 0x8E, 0x26, 0xBA, 0x6A, 0x26, 0x6F, 0x3D, 0xD5, 0xB2, 0xE8, 0xA4, 0x9A, 0x01,
        0xBA, 0xDA, 0x27, 0x16, 0x22, 0x16, 0x0E, 0xB0, 0xBA, 0x42, 0x05, 0x74, 0x64, 0x72, 0xBB,
        0x9B, 0x73, 0x7C, 0x86, 0xAF, 0x70, 0x90, 0x1E, 0x7D, 0xF2, 0x02, 0xBF, 0xFD, 0xA3, 0x19,
        0x97, 0x6C, 0x61, 0xCC, 0xFB, 0x49, 0x31, 0xE0, 0x41, 0x47, 0x71, 0x97, 0xE2, 0xC7, 0xB7,
        0xBA, 0x50, 0x5F, 0x3F, 0xCA, 0x25, 0xDF, 0x5F, 0xE0, 0x55, 0xC2, 0x67, 0x9E, 0x21, 0x82,
        0xB6, 0x28, 0x29, 0x79, 0xB7, 0xFF, 0x81, 0x16, 0xC9, 0x38, 0x27, 0x04, 0xB8, 0x95, 0x3E,
        0xDA, 0xC2, 0x41, 0x13, 0x7F, 0x43, 0x6D, 0x4A, 0x38, 0xF6, 0xF6, 0xF8, 0xA9, 0x8A, 0x09,
        0x50, 0xCC, 0x32, 0x1A, 0x40, 0xDE, 0x9B, 0x91, 0xCD, 0x54, 0x14, 0x76, 0xCB, 0xC4, 0x63,
        0xEA, 0x23, 0x84, 0xB3, 0x63, 0x54, 0x9D, 0xDF, 0xD7, 0xFC, 0xB8, 0x7B, 0xAC, 0x25, 0x57,
        0x25, 0x3B, 0xCA, 0x46, 0x92, 0x4E, 0x27, 0x0F, 0xC7, 0xF1, 0xC9, 0x0F, 0xCA, 0x78, 0x27,
        0x9F, 0x09, 0x56, 0x48, 0x63, 0x7C, 0x4F, 0x0F, 0xC2, 0xC3, 0x83, 0x24, 0x80, 0x41, 0xB7,
        0xB2, 0xBE, 0xA0, 0x2A, 0x2E, 0x87, 0x04, 0x17, 0x66, 0x86, 0xA9, 0xDD, 0x86, 0x49, 0x54,
        0xC7, 0x42, 0x04, 0xA3, 0x47, 0x18, 0x7A, 0x8A, 0xEC, 0x24, 0x09, 0x34, 0xA4, 0xD6, 0x75,
        0xD7, 0x42, 0x76, 0x27, 0x8E, 0xDB, 0x20, 0x13, 0xCC, 0x11, 0xCB, 0x4F, 0x36, 0x29, 0x2C,
        0x68, 0x1F, 0xE7, 0x6A, 0xA7, 0xB0, 0x38, 0xF7, 0xDF, 0x76, 0x4F, 0x2A, 0xA5, 0xCA, 0xFA,
        0x4C, 0x5D, 0x29, 0xFC, 0x7C, 0x3D, 0xE4, 0x5B, 0xAC, 0x28, 0xE8, 0x61, 0xDA, 0x17, 0xFC,
        0x74, 0x6E, 0x23, 0x27, 0xB3, 0xC0, 0xCD, 0x05, 0x11, 0x74, 0x48, 0xC0, 0xA4, 0xC9, 0xAE,
        0x13, 0xE1, 0xF3, 0x2A, 0x65, 0x9B, 0x0E, 0x33, 0x71, 0x94, 0x88, 0xC3, 0x12, 0x10, 0xE2,
        0x79, 0x23, 0x86, 0x0D, 0x2C, 0x42, 0x29, 0x1B, 0x1B, 0xAB, 0xCC, 0x2D, 0x05, 0xF0, 0xCF,
        0x6E, 0xA5, 0xAF, 0x91, 0x4A, 0x26, 0x86, 0x13, 0x1E, 0x6E, 0x9F, 0x70, 0xE9, 0x3C, 0x14,
        0xBA, 0x36, 0xE2, 0x7D, 0x1E, 0xBD, 0x2A, 0x95, 0xFA, 0x7E, 0x27, 0x98, 0xE2, 0x5F, 0x28,
        0x71, 0x2E, 0x5F, 0x49, 0xE4, 0x10, 0x9C, 0xD8, 0xD7, 0x0B, 0x8C, 0x1C, 0x7A, 0xEF, 0x29,
        0x00, 0x45, 0xCD, 0xCB, 0xA2, 0xC7, 0xF0, 0x01, 0xB8, 0x66, 0x7B, 0xE9, 0x41, 0x55, 0x2D,
        0x97, 0xED, 0x41, 0x6E, 0xB1, 0x8D, 0xFB, 0xAB, 0xFD, 0x71, 0x1F, 0xCA, 0xA2, 0x35, 0x2A,
        0x1D, 0xA4, 0x05, 0x57, 0x04, 0x54, 0x58, 0x90, 0x74, 0x05, 0x03, 0x09, 0x8B, 0x78, 0x48,
        0x17, 0x56, 0xB6, 0xAC, 0x39, 0xC8, 0xA9, 0x90, 0x5B, 0x5A, 0x5B, 0x27, 0x8F, 0xF2, 0xFF,
        0x59, 0x2F, 0x81, 0x58, 0x2F, 0x0D, 0x1C, 0x26, 0xB2, 0xFC, 0xEA, 0xBE, 0xCA, 0x2E, 0xB3,
        0x55, 0xC4, 0xA6, 0xC3, 0xD9, 0x1F, 0x59, 0x45, 0x97, 0x02, 0xD7, 0x5F, 0x69, 0xEF, 0x2D,
        0x8E, 0xDE, 0x35, 0x96, 0xBB, 0x27, 0x13, 0xB5, 0xFF, 0x1E, 0xA8, 0x87, 0x0D, 0xED, 0x0D,
        0xE4, 0x3B, 0xDB, 0x92, 0xA5, 0xD0, 0x7D, 0xC9, 0xB2, 0xF7, 0xC9, 0xD4, 0x09, 0x11, 0xFA,
        0xE9, 0x9F, 0x51, 0xBB, 0x50, 0x05, 0x62, 0x17, 0x24, 0x2D, 0xFA, 0x93, 0xB2, 0xEA, 0x72,
        0xDB, 0xE5, 0xAC, 0xD6, 0x0C, 0x9C, 0x33, 0xE3, 0xE0, 0x01, 0x0A, 0x93, 0x56, 0x8A, 0xF5,
        0xA5, 0x0D, 0x54, 0x4A, 0x70, 0xD9, 0xDF, 0x0F, 0xFF, 0x94, 0x1C, 0xB8, 0x9C, 0x19, 0xA8,
        0x34, 0xA8, 0xE0, 0x80, 0x4B, 0x4C, 0x1A, 0x6A, 0x67, 0xD8, 0x0D, 0x0E, 0xBA, 0xCD, 0x80,
        0xA8, 0xBF, 0xCC, 0x6A, 0x03, 0xC4, 0xE9, 0x2E, 0xAE, 0x9A, 0x06, 0x33, 0x48, 0x2B, 0x9E,
        0x5B, 0x5A, 0x53, 0x5F, 0x22, 0x0F, 0x9A, 0x9E, 0xEA, 0xCF, 0xF9, 0x06, 0x04, 0xD4, 0x96,
        0xA8, 0xA2, 0x88, 0x6B, 0xBC, 0xF9, 0x2B, 0x40, 0x14, 0x01, 0xD8, 0xE6, 0xC3, 0x21, 0xF7,
        0xCD, 0xE4, 0x81, 0x53, 0x82, 0xFE, 0x84, 0xBA, 0x4C, 0xCD, 0xE4, 0x9B, 0x50, 0x3F, 0x46,
        0xBF, 0x78, 0x30, 0xDB, 0xF0, 0x95, 0x3A, 0x27, 0x5E, 0x4F, 0x27, 0xD7, 0x8C, 0x41, 0x80,
        0xB2, 0x84, 0x7F, 0xDC, 0xBB, 0xDF, 0x0E, 0xD6, 0x9B, 0x63, 0x82, 0x46, 0x3A, 0x98, 0xB5,
        0x52, 0x81, 0x43, 0x6B, 0xF6, 0xBE, 0x5F, 0xC9, 0x71, 0xD2, 0xD9, 0x9D, 0x64, 0x2D, 0x7E,
        0x6E, 0x33, 0x90, 0x6E, 0xCA, 0x80, 0x77, 0x43, 0x2D, 0xFD, 0x37, 0x18, 0xD8, 0xA4, 0x9D,
        0xEE, 0xDC, 0x6F, 0xF9, 0x08, 0x50, 0x67, 0xF2, 0xEC, 0x11, 0x37, 0xCD, 0x99, 0x92, 0x32,
        0x18, 0xDB, 0xE7, 0x2D, 0xAA, 0xB5, 0x81, 0xA7, 0x1A, 0x20, 0xC0, 0xF2, 0x13, 0x72, 0x22,
        0x51, 0xA4, 0xFA, 0x64, 0x56, 0x78, 0x44, 0x1F, 0xFE, 0x53, 0x7D, 0x2D, 0xAF, 0x94, 0x08,
        0x66, 0x53, 0xB4, 0x93, 0x9E, 0x58, 0xBD, 0x6A, 0xC0, 0xF3, 0x02, 0xD3, 0xA4, 0x77, 0xB2,
        0x0F, 0xB2, 0xB0, 0x47, 0xE6, 0x57, 0x05, 0xE5, 0x7F, 0xF1, 0xB4, 0xA0, 0x12, 0xBF, 0xA0,
        0x36, 0x61, 0x0B, 0xAC, 0xB8, 0x3B, 0x80, 0x04, 0x79, 0x4F, 0xDF, 0x57, 0xC8, 0x93, 0x4F,
        0x78, 0x5A, 0xBD, 0xD3, 0x03, 0x84, 0xC9, 0xFC, 0x7C, 0x88, 0x32, 0xA1, 0x28, 0x05, 0xAE,
        0xD3, 0x74, 0xBE, 0x19, 0x72, 0xDC, 0xA5, 0xA3, 0xFF, 0xE7, 0xF9, 0x86, 0x73, 0xD7, 0xEA,
        0xA1, 0x3C, 0x3C, 0x2F, 0x72, 0x3E, 0xC0, 0x39, 0x1A, 0xA8, 0x81, 0x4A, 0x75, 0x67, 0x5F,
        0x5D, 0xAB, 0x2B, 0xAB, 0xC2, 0x56, 0x6E, 0xE4, 0x2B, 0xA6, 0x5A, 0xEC, 0xCB, 0xAE, 0xCD,
        0x7D, 0xB9, 0xFD, 0xD2, 0x7E, 0x1C, 0xE0, 0x7B, 0xD2, 0xB9, 0x1A, 0xA7, 0x11, 0x00, 0x8A,
        0x6B, 0xE4, 0xE7, 0xBF, 0xD4, 0x2E, 0xAD, 0x99, 0x43, 0x11, 0x9F, 0x9B, 0xAB, 0xEE, 0x16,
        0x25, 0xCD, 0xEF, 0xD1, 0x4E, 0xD1, 0xA4, 0xAB, 0x90, 0xCC, 0x92, 0x61, 0x8E, 0x69, 0xDC,
        0x6D, 0x8E, 0xD7, 0xB9, 0x65, 0x2C, 0x7B, 0x37, 0x36, 0xB4, 0x33, 0x63, 0x9F, 0x96, 0x8E,
        0x02, 0x93, 0x77, 0x33, 0x76, 0xC0, 0xB7, 0xE7, 0x5F, 0x50, 0xD4, 0x71, 0x68, 0xD3, 0xAC,
        0xC5, 0xB7, 0x61, 0x4D, 0x09, 0x9F, 0x6F, 0x7C, 0x6D, 0xB9, 0x89, 0x7C, 0x6C, 0x5F, 0x47,
        0xD1, 0xFF, 0xBB, 0x6F, 0x35, 0xC9, 0x82, 0xD2, 0x99, 0xD7, 0xC4, 0x62, 0xBC, 0x67, 0xB1,
        0x3E, 0x82, 0xA9, 0x22, 0xD9, 0xB1, 0xBC, 0x07, 0xCB, 0xD0, 0x3D, 0xEF, 0xBA, 0x2E, 0x3C,
        0xE1, 0xBA, 0x1A, 0x1E, 0x59, 0x66, 0x89, 0x5E, 0xDB, 0x23, 0x1E, 0x8D, 0x6A, 0xBD, 0x91,
        0xEF, 0xC6, 0xCA, 0x14, 0xE1, 0xE8, 0x86, 0xD7, 0x63, 0x00, 0xC1, 0x9E, 0x93, 0x1D, 0x1A,
        0x6D, 0xB1, 0x17, 0xFD, 0xB4, 0x78, 0x2D, 0x4F, 0xEA, 0xF7, 0x8F, 0x17, 0x01, 0x8F, 0xD1,
        0xF9, 0xA9, 0xC2, 0xA9, 0x6C, 0x1A, 0xF2, 0xC1, 0x29, 0xF5, 0x5A, 0x7C, 0xB9, 0xC6, 0xAA,
        0x8E, 0xF3, 0x98, 0xFD, 0xC0, 0xA5, 0xAC, 0xFA, 0xAF, 0x09, 0xA7, 0x1D, 0x3B, 0x02, 0x56,
        0x59, 0xCC, 0xF5, 0xC4, 0x4F, 0xA9, 0x83, 0xCF, 0xAD, 0x1E, 0xF5, 0xEA, 0x6A, 0x8B, 0x03,
        0x47, 0xC6, 0xDC, 0x5B, 0xAD, 0x7C, 0x2F, 0xB1, 0xA9, 0xEF, 0xDA, 0x73, 0x16, 0x97, 0x7B,
        0xA1, 0x35, 0x92, 0x70, 0xCB, 0x7C, 0x8B, 0x9C, 0xB4, 0x63, 0xBE, 0x0D, 0x46, 0x60, 0xBB,
        0x2A, 0x5E, 0x8B, 0xE7, 0x71, 0x8B, 0x0C, 0x5E, 0xF0, 0x59, 0x54, 0xD6, 0xA6, 0xAF, 0xB9,
        0x2D, 0x08, 0xF7, 0x23, 0xCF, 0xEF, 0xA7, 0xE0, 0xF4, 0x6D, 0x7E, 0x8A, 0x53, 0x4B, 0x50,
        0xC6, 0x7E, 0xA3, 0xB9, 0xD7, 0xAA, 0x17, 0xEA, 0x22, 0x8D, 0x42, 0x3F, 0x23, 0x7D, 0xA4,
        0x4A, 0x02, 0x52, 0x7A, 0x53, 0xE0, 0xEA, 0x1E, 0x7A, 0xAA, 0x30, 0xD4, 0xFD, 0x47, 0x43,
        0x69, 0xB7, 0x37, 0x7A, 0xB9, 0x43, 0xF8, 0xF8, 0x0B, 0xC1, 0x91, 0x96, 0xBF, 0x37, 0x2C,
        0xCD, 0x76, 0xDF, 0x1D, 0x32, 0x4C, 0xC9, 0x07, 0xD4, 0xEE, 0xD7, 0xC0, 0x63, 0x03, 0xE0,
        0x60, 0x51, 0x71, 0x1C, 0x1F, 0x12, 0x7D, 0xCF, 0xCF, 0xC4, 0xB9, 0xB4, 0x72, 0xC0, 0x83,
        0xB3, 0x11, 0x91, 0x90, 0x4C, 0x32, 0xF9, 0xBE, 0x38, 0xE4, 0x91, 0x63, 0x34, 0x05, 0x85,
        0x7F, 0xAE, 0xCE, 0x98, 0xA6, 0x6F, 0x6B, 0xAF, 0x2E, 0x0A, 0x6D, 0xF3, 0x85, 0xEB, 0xD3,
        0x14, 0xA1, 0x94, 0xE4, 0x22, 0x74, 0x5F, 0x5D, 0x36, 0x9E, 0xF6, 0x0B, 0x28, 0xA8, 0x34,
        0x82, 0xE5, 0x5B, 0xAD, 0xE9, 0xF9, 0x8A, 0x90, 0x12, 0xE8, 0x11, 0xF3, 0x82, 0x19, 0xB1,
        0x5D, 0x2F, 0xCC, 0x41, 0x33, 0xD6, 0x9C, 0x72, 0x3D, 0xE8, 0x6B, 0x98, 0x81, 0xFD, 0x1D,
        0x5E, 0x6A, 0x19, 0xBE, 0x05, 0x75, 0xC6, 0x21, 0x60, 0x3A, 0xCD, 0x51, 0xCE, 0x60, 0x28,
        0xAF, 0xCA, 0x06, 0x0C, 0x22, 0xE4, 0x8F, 0xD4, 0x57, 0x50, 0x14, 0x14, 0xF3, 0xEE, 0x6C,
        0xAF, 0x58, 0x26, 0xD2, 0x7F, 0xB2, 0x1D, 0x9B, 0x37, 0x31, 0xE2, 0x4C, 0x7A, 0x9E, 0xE5,
        0x50, 0xD9, 0x3F, 0x22, 0x98, 0xCD, 0x3D, 0x58, 0xC2, 0xF3, 0x44, 0x6C, 0x18, 0xC9, 0x91,
        0xC3, 0xDD, 0x2C, 0x64, 0xBF, 0xE2, 0xB1, 0xA7, 0xF2, 0x3F, 0x55, 0xC6, 0xD3, 0x13, 0x3B,
        0x40, 0x1F, 0xF4, 0xA4, 0xEF, 0x59, 0xC0, 0xF8, 0x1F, 0x8A, 0x2D, 0x67, 0xFE, 0x3E, 0x4F,
        0xAF, 0x81, 0x99, 0x92, 0x81, 0x5F, 0x4D, 0xB1, 0x58, 0xA7, 0x8A, 0x95, 0x7F, 0x2B, 0xA1,
        0x09, 0x46, 0x5D, 0xC6, 0xC6, 0xFA, 0x9C, 0xF5, 0xB5, 0x56, 0x3C, 0x19, 0x34, 0xC8, 0x03,
        0xDD, 0x6C, 0x44, 0x76, 0x9B, 0xDD, 0x34, 0x3E, 0x26, 0xC9, 0xC8, 0xB1, 0xB1, 0x49, 0x94,
        0x63, 0xCD, 0xF0, 0x5B, 0x31, 0x20, 0x7A, 0xE1, 0x12, 0x0D, 0xC7, 0x32, 0xA0, 0x13, 0x4D,
        0x20, 0xBE, 0x5E, 0xF4, 0x11, 0x3F, 0x6C, 0x4B, 0xDE, 0x33, 0x63, 0x59, 0x26, 0xC7, 0x24,
        0x2E, 0x09, 0xAD, 0x26, 0x99, 0x25, 0x80, 0x00, 0x00,
    ];
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };
    let (cw, ch, c_rgb) = oracle.decode_rgb(VP8_IDCT_PASS1_WRAP16_REPRO).unwrap();
    let (rw, rh, r_rgb) = decode_rgb(VP8_IDCT_PASS1_WRAP16_REPRO).unwrap();
    assert_eq!((rw, rh), (cw, ch));
    assert_eq!(r_rgb, c_rgb);

    let (cw_a, ch_a, c_rgba) = oracle.decode_rgba(VP8_IDCT_PASS1_WRAP16_REPRO).unwrap();
    let (rw_a, rh_a, r_rgba) = decode_rgba(VP8_IDCT_PASS1_WRAP16_REPRO).unwrap();
    assert_eq!((rw_a, rh_a), (cw_a, ch_a));
    assert_eq!(r_rgba, c_rgba);
}

#[rustfmt::skip]
const RFC_DEFAULT_COEFF_PROBS: [u8; 1056] = [
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128, 189, 129, 242, 255,
    227, 213, 255, 219, 128, 128, 128, 106, 126, 227, 252, 214, 209, 255, 255, 128,
    128, 128, 1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128, 181, 133, 238,
    254, 221, 234, 255, 154, 128, 128, 128, 78, 134, 202, 247, 198, 180, 255, 219,
    128, 128, 128, 1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128, 184, 150,
    247, 255, 236, 224, 128, 128, 128, 128, 128, 77, 110, 216, 255, 236, 230, 128,
    128, 128, 128, 128, 1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128, 170,
    139, 241, 252, 236, 209, 255, 255, 128, 128, 128, 37, 116, 196, 243, 228, 255,
    255, 255, 128, 128, 128, 1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128,
    207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128, 102, 103, 231, 255, 211,
    171, 128, 128, 128, 128, 128, 1, 152, 252, 255, 240, 255, 128, 128, 128, 128,
    128, 177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128, 80, 129, 211, 255,
    194, 224, 128, 128, 128, 128, 128, 1, 1, 255, 128, 128, 128, 128, 128, 128,
    128, 128, 246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128, 255, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 198, 35, 237, 223, 193, 187, 162, 160,
    145, 155, 62, 131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1, 68, 47,
    146, 208, 149, 167, 221, 162, 255, 223, 128, 1, 149, 241, 255, 221, 224, 255,
    255, 128, 128, 128, 184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128, 81,
    99, 181, 242, 176, 190, 249, 202, 255, 255, 128, 1, 129, 232, 253, 214, 197,
    242, 196, 255, 255, 128, 99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128,
    23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128, 1, 200, 246, 255, 234,
    255, 128, 128, 128, 128, 128, 109, 178, 241, 255, 231, 245, 255, 255, 128, 128,
    128, 44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128, 1, 132, 239, 251,
    219, 209, 255, 165, 128, 128, 128, 94, 136, 225, 251, 218, 190, 255, 255, 128,
    128, 128, 22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128, 1, 182, 249,
    255, 232, 235, 128, 128, 128, 128, 128, 124, 143, 241, 255, 227, 234, 128, 128,
    128, 128, 128, 35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128, 1, 157,
    247, 255, 236, 231, 255, 255, 128, 128, 128, 121, 141, 235, 255, 225, 227, 255,
    255, 128, 128, 128, 45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128, 1,
    1, 251, 255, 213, 255, 128, 128, 128, 128, 128, 203, 1, 248, 255, 255, 128,
    128, 128, 128, 128, 128, 137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128,
    253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128, 175, 13, 224, 243, 193,
    185, 249, 198, 255, 255, 128, 73, 17, 171, 221, 161, 179, 236, 167, 255, 234,
    128, 1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128, 239, 90, 244, 250,
    211, 209, 255, 255, 128, 128, 128, 155, 77, 195, 248, 188, 195, 255, 255, 128,
    128, 128, 1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128, 201, 51, 219,
    255, 196, 186, 128, 128, 128, 128, 128, 69, 46, 190, 239, 201, 218, 255, 228,
    128, 128, 128, 1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128, 223, 165,
    249, 255, 213, 255, 128, 128, 128, 128, 128, 141, 124, 248, 255, 255, 128, 128,
    128, 128, 128, 128, 1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128, 190,
    36, 230, 255, 236, 255, 128, 128, 128, 128, 128, 149, 1, 255, 128, 128, 128,
    128, 128, 128, 128, 128, 1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128, 240, 128, 255, 128, 128,
    128, 128, 128, 128, 128, 128, 1, 134, 252, 255, 255, 128, 128, 128, 128, 128,
    128, 213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128, 55, 93, 255, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 202, 24, 213, 235, 186, 191, 220, 160,
    240, 175, 255, 126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128, 61, 46,
    138, 219, 151, 178, 240, 170, 255, 216, 128, 1, 112, 230, 250, 199, 191, 247,
    159, 255, 255, 128, 166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128, 39,
    77, 162, 232, 172, 180, 245, 178, 255, 255, 128, 1, 52, 220, 246, 198, 199,
    249, 220, 255, 255, 128, 124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128,
    24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128, 1, 182, 225, 249, 219,
    240, 255, 224, 128, 128, 128, 149, 150, 226, 252, 216, 205, 255, 171, 128, 128,
    128, 28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128, 1, 81, 230, 252,
    204, 203, 255, 192, 128, 128, 128, 123, 102, 209, 247, 188, 196, 255, 233, 128,
    128, 128, 20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128, 1, 222, 248,
    255, 216, 213, 128, 128, 128, 128, 128, 168, 175, 246, 252, 235, 205, 255, 255,
    128, 128, 128, 47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128, 1, 121,
    236, 253, 212, 214, 255, 255, 128, 128, 128, 141, 84, 213, 252, 201, 202, 255,
    219, 128, 128, 128, 42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128, 1,
    1, 255, 128, 128, 128, 128, 128, 128, 128, 128, 244, 1, 255, 128, 128, 128,
    128, 128, 128, 128, 128, 238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
];

#[rustfmt::skip]
const RFC_COEFF_UPDATE_PROBS: [u8; 1056] = [
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255, 223, 241, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 249, 253, 253, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255, 234, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255, 239, 253,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 254, 253, 255, 254, 255, 255, 255, 255, 255,
    255, 250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 217, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255, 234, 250,
    241, 250, 253, 255, 253, 254, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 238,
    253, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 248, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 247, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255, 234, 251, 244, 254, 255,
    255, 255, 255, 255, 255, 255, 251, 251, 243, 253, 254, 255, 254, 255, 255, 255,
    255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 236, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 251, 253, 253, 254, 254, 255, 255, 255, 255,
    255, 255, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 248, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255, 248, 254,
    249, 253, 255, 255, 255, 255, 255, 255, 255, 255, 253, 253, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 252,
    254, 251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 254, 252, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 245, 251, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 251, 253, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 253, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 249, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

fn synth_16x16_webp(show_frame: bool, i16_mode: bool, lf_level: u8, tok_bytes: &[u8]) -> Vec<u8> {
    let mut p0 = webp_rs::bool_coder::Vp8BitWriter::new();
    p0.write_bit(0, 128);
    p0.write_bit(0, 128);
    p0.write_bit(0, 128);
    p0.write_bit(0, 128);
    p0.write_literal(u32::from(lf_level & 63), 6);
    p0.write_literal(0, 3);
    p0.write_bit(0, 128);
    p0.write_literal(0, 2);
    p0.write_literal(0, 7);
    for _ in 0..5 {
        p0.write_bit(0, 128);
    }
    p0.write_bit(0, 128);
    for &p in &RFC_COEFF_UPDATE_PROBS {
        p0.write_bit(0, p);
    }
    p0.write_bit(0, 128);
    if i16_mode {
        p0.write_bit(1, 145);
        p0.write_bit(0, 156);
        p0.write_bit(0, 163);
    } else {
        p0.write_bit(0, 145);
        for _ in 0..16 {
            p0.write_bit(0, 231);
        }
    }
    p0.write_bit(0, 142);
    let p0_b = p0.finish();
    let tag = (u32::from(show_frame) << 4) | ((p0_b.len() as u32) << 5);
    let mut vp8 = Vec::new();
    vp8.extend_from_slice(&tag.to_le_bytes()[0..3]);
    vp8.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    vp8.extend_from_slice(&16u16.to_le_bytes());
    vp8.extend_from_slice(&16u16.to_le_bytes());
    vp8.extend_from_slice(&p0_b);
    vp8.extend_from_slice(tok_bytes);
    webp_rs::riff::mux_vp8(&vp8, None, 16, 16, &webp_rs::riff::MuxOptions::default()).unwrap()
}

fn check_yuv_and_rgb_oracle(oracle: &LibWebpOracle, webp: &[u8], tag: &str) {
    let (cw, ch, cy, cu, cv) = oracle.decode_yuv(webp).expect(tag);
    let dm = webp_rs::riff::demux_webp(webp).unwrap();
    let webp_rs::riff::ImagePayload::Lossy { vp8, .. } = dm.payload else {
        panic!("expected lossy");
    };
    let ryuv = webp_rs::vp8::decode_vp8_yuv(vp8, false).expect(tag);
    assert_eq!((ryuv.width, ryuv.height), (cw, ch), "{tag}");
    let wu = cw as usize;
    let hu = ch as usize;
    for r in 0..hu {
        assert_eq!(
            &ryuv.y[r * ryuv.y_stride..r * ryuv.y_stride + wu],
            &cy[r * wu..(r + 1) * wu],
            "{tag} Y row {r}"
        );
    }
    let uw = wu.div_ceil(2);
    let uh = hu.div_ceil(2);
    for r in 0..uh {
        assert_eq!(
            &ryuv.u[r * ryuv.uv_stride..r * ryuv.uv_stride + uw],
            &cu[r * uw..(r + 1) * uw],
            "{tag} U row {r}"
        );
        assert_eq!(
            &ryuv.v[r * ryuv.uv_stride..r * ryuv.uv_stride + uw],
            &cv[r * uw..(r + 1) * uw],
            "{tag} V row {r}"
        );
    }
    let (_, _, crgb) = oracle.decode_rgb(webp).expect(tag);
    let (_, _, rrgb) = decode_rgb(webp).expect(tag);
    assert_eq!(rrgb, crgb, "{tag} RGB");
}

#[test]
fn diff_vp8_show_frame_zero_matches_libwebp() {
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };
    let mut tok = webp_rs::bool_coder::Vp8BitWriter::new();
    for _ in 0..32 {
        tok.write_bit(0, 128);
    }
    let webp = synth_16x16_webp(false, true, 0, &tok.finish());
    assert!(oracle.get_info(&webp).is_none());
    assert!(oracle.decode_rgb(&webp).is_none());
    assert!(webp_rs::probe_info(&webp).is_err());
    assert!(decode_rgb(&webp).is_err());
}

#[test]
fn diff_vp8_dct0_end_of_block_cases() {
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };
    #[allow(clippy::items_after_statements)]
    const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];
    let t3 = &RFC_DEFAULT_COEFF_PROBS[3 * 264..4 * 264];
    let t0 = &RFC_DEFAULT_COEFF_PROBS[0..264];
    let t1 = &RFC_DEFAULT_COEFF_PROBS[264..528];

    // (a1) FIRST=0 (I4x4) all-zero DCT_0 hitting n=16, followed by nonzero block 1 (ctx=1 per libwebp GetCoeffsFast)
    let mut tok_a0_exact = webp_rs::bool_coder::Vp8BitWriter::new();
    tok_a0_exact.write_bit(1, t3[0]);
    tok_a0_exact.write_bit(0, t3[1]);
    for &b in &BANDS[1..16] {
        tok_a0_exact.write_bit(0, t3[b * 33 + 1]);
    }
    // Block 1 sees ctx=1 (`GetCoeffsFast` returns 16 -> first < 16 => nz=1): encode DC=+1, EOB at n=1 (ctx=1)
    tok_a0_exact.write_bit(1, t3[11]);
    tok_a0_exact.write_bit(1, t3[12]);
    tok_a0_exact.write_bit(0, t3[13]);
    tok_a0_exact.write_bit(0, 128);
    tok_a0_exact.write_bit(0, t3[33 + 11]);
    for _ in 0..48 {
        tok_a0_exact.write_bit(0, 128);
    }
    check_yuv_and_rgb_oracle(
        &oracle,
        &synth_16x16_webp(true, false, 16, &tok_a0_exact.finish()),
        "case_a_first0",
    );

    // (a2) FIRST=1 (I16, Y2=0) all-zero DCT_0 from n=1..16, followed by nonzero Y1 block 1 with ctx=1
    let mut tok_a1 = webp_rs::bool_coder::Vp8BitWriter::new();
    tok_a1.write_bit(0, t1[0]); // Y2 EOB=0
    tok_a1.write_bit(1, t0[33]); // Y1 block 0 not EOB at n=1 (ctx=0)
    for &b in &BANDS[1..16] {
        tok_a1.write_bit(0, t0[b * 33 + 1]);
    }
    // Y1 block 1 sees ctx=1 (`GetCoeffsFast` returns 16 -> 1 < 16 => nz=1): AC[1]=+1, EOB at n=2 ctx=1
    tok_a1.write_bit(1, t0[33 + 11]);
    tok_a1.write_bit(1, t0[33 + 12]);
    tok_a1.write_bit(0, t0[33 + 13]);
    tok_a1.write_bit(0, 128);
    tok_a1.write_bit(0, t0[2 * 33 + 11]);
    for _ in 0..48 {
        tok_a1.write_bit(0, 128);
    }
    check_yuv_and_rgb_oracle(
        &oracle,
        &synth_16x16_webp(true, true, 16, &tok_a1.finish()),
        "case_a_first1",
    );

    // (b1) FIRST=0: nonzero DC=1 at n=0, EOB=1 at n=1 (ctx=1!), then 15 DCT_0s to n=16 without trailing EOB
    let mut tok_b0 = webp_rs::bool_coder::Vp8BitWriter::new();
    tok_b0.write_bit(1, t3[0]);
    tok_b0.write_bit(1, t3[1]);
    tok_b0.write_bit(0, t3[2]); // DC = 1 -> next_ctx = 1
    tok_b0.write_bit(0, 128);
    tok_b0.write_bit(1, t3[33 + 11]); // NOT EOB at n=1 (ctx=1)
    for (idx, &b) in BANDS[1..16].iter().enumerate() {
        let ctx_off = if idx == 0 { 11 } else { 0 };
        tok_b0.write_bit(0, t3[b * 33 + ctx_off + 1]);
    }
    for _ in 0..48 {
        tok_b0.write_bit(0, 128);
    }
    check_yuv_and_rgb_oracle(
        &oracle,
        &synth_16x16_webp(true, false, 16, &tok_b0.finish()),
        "case_b_first0_dc",
    );

    // (b2) FIRST=1: Y2=0, Y1 block 0 has AC[1]=1, EOB=1 at n=2 (ctx=1!), then 14 DCT_0s to n=16 without trailing EOB
    let mut tok_b1 = webp_rs::bool_coder::Vp8BitWriter::new();
    tok_b1.write_bit(0, t1[0]); // Y2 EOB=0
    tok_b1.write_bit(1, t0[33]); // Y1 block 0 not EOB
    tok_b1.write_bit(1, t0[33 + 1]); // n=1 nonzero
    tok_b1.write_bit(0, t0[33 + 2]); // lit 1 -> next_ctx = 1
    tok_b1.write_bit(0, 128);
    tok_b1.write_bit(1, t0[2 * 33 + 11]); // NOT EOB at n=2 (ctx=1)
    for (idx, &b) in BANDS[2..16].iter().enumerate() {
        let ctx_off = if idx == 0 { 11 } else { 0 };
        tok_b1.write_bit(0, t0[b * 33 + ctx_off + 1]);
    }
    for _ in 0..48 {
        tok_b1.write_bit(0, 128);
    }
    check_yuv_and_rgb_oracle(
        &oracle,
        &synth_16x16_webp(true, true, 16, &tok_b1.finish()),
        "case_b_first1_ac1",
    );
}

#[test]
fn diff_vp8_seg_abs_default_and_ac3_overflow() {
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };
    // 1. Regression for `seg_abs` default = true when `seg_enabled == true && update_data == false`:
    // `qi = 82`, but `seg_abs` stays true so segments use `quant = 0` (`dc_q = 4`), not `82` (`76`).
    let mut p0_seg = webp_rs::bool_coder::Vp8BitWriter::new();
    p0_seg.write_bit(0, 128);
    p0_seg.write_bit(0, 128);
    p0_seg.write_bit(1, 128); // seg_enabled = 1
    p0_seg.write_bit(0, 128); // update_seg_map = 0
    p0_seg.write_bit(0, 128); // update_data = 0 (seg_abs stays default true)
    p0_seg.write_bit(0, 128);
    p0_seg.write_literal(0, 6);
    p0_seg.write_literal(0, 3);
    p0_seg.write_bit(0, 128);
    p0_seg.write_literal(0, 2);
    p0_seg.write_literal(82, 7); // y_ac_qi = 82
    for _ in 0..5 {
        p0_seg.write_bit(0, 128);
    }
    p0_seg.write_bit(0, 128);
    for _ in 0..1056 {
        p0_seg.write_bit(0, 255);
    }
    p0_seg.write_bit(0, 128);
    p0_seg.write_bit(0, 145); // B_PRED
    for _ in 0..16 {
        p0_seg.write_bit(0, 231);
    }
    p0_seg.write_bit(0, 142);
    let p0_b = p0_seg.finish();
    let t3 = &RFC_DEFAULT_COEFF_PROBS[3 * 264..4 * 264];
    let mut tok_seg = webp_rs::bool_coder::Vp8BitWriter::new();
    tok_seg.write_bit(1, t3[0]);
    tok_seg.write_bit(1, t3[1]);
    tok_seg.write_bit(0, t3[2]); // DC = +1 (+4 with seg_abs=true vs +76 if buggy!)
    tok_seg.write_bit(0, 128);
    tok_seg.write_bit(0, t3[33 + 11]);
    for _ in 0..48 {
        tok_seg.write_bit(0, 128);
    }
    let tb = tok_seg.finish();
    let tag = (1u32 << 4) | ((p0_b.len() as u32) << 5);
    let mut vp8 = Vec::new();
    vp8.extend_from_slice(&tag.to_le_bytes()[0..3]);
    vp8.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    vp8.extend_from_slice(&16u16.to_le_bytes());
    vp8.extend_from_slice(&16u16.to_le_bytes());
    vp8.extend_from_slice(&p0_b);
    vp8.extend_from_slice(&tb);
    let webp_seg =
        webp_rs::riff::mux_vp8(&vp8, None, 16, 16, &webp_rs::riff::MuxOptions::default()).unwrap();
    check_yuv_and_rgb_oracle(&oracle, &webp_seg, "seg_abs_default_true");

    // 2. Regression for `idct4x4_add_ac3` (`eob == 3` with large CAT6 coeffs overflowing i16 sums):
    let mut p0_ac3 = webp_rs::bool_coder::Vp8BitWriter::new();
    p0_ac3.write_bit(0, 128);
    p0_ac3.write_bit(0, 128);
    p0_ac3.write_bit(0, 128);
    p0_ac3.write_bit(0, 128);
    p0_ac3.write_literal(0, 6);
    p0_ac3.write_literal(0, 3);
    p0_ac3.write_bit(0, 128);
    p0_ac3.write_literal(0, 2);
    p0_ac3.write_literal(77, 7); // dc_q=72, ac_q=104
    for _ in 0..5 {
        p0_ac3.write_bit(0, 128);
    }
    p0_ac3.write_bit(0, 128);
    for _ in 0..1056 {
        p0_ac3.write_bit(0, 255);
    }
    p0_ac3.write_bit(0, 128);
    p0_ac3.write_bit(0, 145);
    for _ in 0..16 {
        p0_ac3.write_bit(0, 231);
    }
    p0_ac3.write_bit(0, 142);
    let p0_ac3_b = p0_ac3.finish();
    #[allow(clippy::items_after_statements)]
    const CAT6_PROBS: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];
    let mut tok_ac3 = webp_rs::bool_coder::Vp8BitWriter::new();
    // n=0 (DC): mag=2114 (-152208 as i16 = -21136)
    tok_ac3.write_bit(1, t3[0]);
    tok_ac3.write_bit(1, t3[1]);
    tok_ac3.write_bit(1, t3[2]);
    tok_ac3.write_bit(1, t3[3]);
    tok_ac3.write_bit(1, t3[6]);
    tok_ac3.write_bit(1, t3[8]);
    tok_ac3.write_bit(1, t3[10]);
    for &p in &CAT6_PROBS {
        tok_ac3.write_bit(1, p);
    }
    tok_ac3.write_bit(1, 128); // negative
    // n=1 (AC[1]): mag=2114 (+219856 as i16 = +23248), ctx=2 at band 1 (base 33 + 22)
    tok_ac3.write_bit(1, t3[33 + 22]);
    tok_ac3.write_bit(1, t3[33 + 22 + 1]);
    tok_ac3.write_bit(1, t3[33 + 22 + 2]);
    tok_ac3.write_bit(1, t3[33 + 22 + 3]);
    tok_ac3.write_bit(1, t3[33 + 22 + 6]);
    tok_ac3.write_bit(1, t3[33 + 22 + 8]);
    tok_ac3.write_bit(1, t3[33 + 22 + 10]);
    for &p in &CAT6_PROBS {
        tok_ac3.write_bit(1, p);
    }
    tok_ac3.write_bit(0, 128); // positive
    // n=2 (AC[4]): mag=1 (+104), EOB at n=3 (band 3 = 99, ctx=1 = +11)
    tok_ac3.write_bit(1, t3[66 + 22]);
    tok_ac3.write_bit(1, t3[66 + 22 + 1]);
    tok_ac3.write_bit(0, t3[66 + 22 + 2]);
    tok_ac3.write_bit(0, 128);
    tok_ac3.write_bit(0, t3[99 + 11]);
    for _ in 0..48 {
        tok_ac3.write_bit(0, 128);
    }
    let tb_ac3 = tok_ac3.finish();
    let tag_ac3 = (1u32 << 4) | ((p0_ac3_b.len() as u32) << 5);
    let mut vp8_ac3 = Vec::new();
    vp8_ac3.extend_from_slice(&tag_ac3.to_le_bytes()[0..3]);
    vp8_ac3.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    vp8_ac3.extend_from_slice(&16u16.to_le_bytes());
    vp8_ac3.extend_from_slice(&16u16.to_le_bytes());
    vp8_ac3.extend_from_slice(&p0_ac3_b);
    vp8_ac3.extend_from_slice(&tb_ac3);
    let webp_ac3 = webp_rs::riff::mux_vp8(
        &vp8_ac3,
        None,
        16,
        16,
        &webp_rs::riff::MuxOptions::default(),
    )
    .unwrap();
    check_yuv_and_rgb_oracle(&oracle, &webp_ac3, "ac3_large_coeff_eob3");
}

#[test]
fn diff_vp8_mutation_fuzz_10000_cases() {
    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };
    let mut seeds = Vec::new();
    for (w, h, q) in [
        (21u32, 41u32, 75.0f32),
        (16, 16, 40.0),
        (17, 19, 85.0),
        (33, 25, 60.0),
    ] {
        let rgb = make_natural_rgb(w, h);
        seeds.push(oracle.encode_rgb(&rgb, w, h, q));
        seeds.push(encode_lossy_rgb(&rgb, w, h, q).unwrap());
    }

    let mut state: u64 = 0x1357_2468_9ABC_DEF0;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut both_ok = 0usize;
    let mut diffs = 0usize;
    for iter in 0..10_000usize {
        let base = &seeds[iter % seeds.len()];
        let mut mutated = base.clone();
        // Keep RIFF container + 10-byte VP8 frame header valid so mutations target VP8 bitstreams
        let vp8_off = 20usize;
        let payload_start = vp8_off + 10;
        if mutated.len() > payload_start {
            let n_flips = 1 + ((next_u64() as usize) % 3);
            for _ in 0..n_flips {
                let idx = payload_start + ((next_u64() as usize) % (mutated.len() - payload_start));
                let bit = (next_u64() & 7) as u32;
                mutated[idx] ^= 1u8 << bit;
            }
        }
        let c_res = oracle.decode_yuv(&mutated);
        let r_res = decode_rgb(&mutated);
        if let (Some((cw, ch, cy, cu, cv)), Ok((rw, rh, rrgb))) = (c_res, r_res) {
            both_ok += 1;
            let dm = webp_rs::riff::demux_webp(&mutated).unwrap();
            let webp_rs::riff::ImagePayload::Lossy { vp8, .. } = dm.payload else {
                unreachable!();
            };
            let ryuv = webp_rs::vp8::decode_vp8_yuv(vp8, false).unwrap();
            assert_eq!((rw, rh), (cw, ch));
            let wu = cw as usize;
            let hu = ch as usize;
            let uw = wu.div_ceil(2);
            let uh = hu.div_ceil(2);
            let mut yuv_match = true;
            for r in 0..hu {
                if ryuv.y[r * ryuv.y_stride..r * ryuv.y_stride + wu] != cy[r * wu..(r + 1) * wu] {
                    yuv_match = false;
                    break;
                }
            }
            if yuv_match {
                for r in 0..uh {
                    if ryuv.u[r * ryuv.uv_stride..r * ryuv.uv_stride + uw]
                        != cu[r * uw..(r + 1) * uw]
                        || ryuv.v[r * ryuv.uv_stride..r * ryuv.uv_stride + uw]
                            != cv[r * uw..(r + 1) * uw]
                    {
                        yuv_match = false;
                        break;
                    }
                }
            }
            let (_, _, crgb) = oracle.decode_rgb(&mutated).unwrap();
            if !yuv_match || rrgb != crgb {
                diffs += 1;
            }
        }
    }
    assert!(both_ok > 100, "expected valid mutated decodes: {both_ok}");
    assert_eq!(
        diffs, 0,
        "found {diffs} YUV/RGB diffs across {both_ok} valid decodes"
    );
}

#[test]
fn diff_vp8l_simple2_unsorted_symbols() {
    struct LsbWriter {
        out: Vec<u8>,
        buf: u64,
        bits: u8,
    }
    impl LsbWriter {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                buf: 0,
                bits: 0,
            }
        }
        fn write_bits(&mut self, val: u32, n: u8) {
            self.buf |= (u64::from(val) & ((1u64 << n) - 1)) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.buf & 0xFF) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.buf & 0xFF) as u8);
            }
            self.out
        }
    }

    fn write_simple_tree(w: &mut LsbWriter, sym0: u8, sym1_opt: Option<u8>, first_8bits: bool) {
        w.write_bits(1, 1); // is_simple = 1
        match sym1_opt {
            None => {
                w.write_bits(0, 1); // num_symbols = 1
                w.write_bits(u32::from(first_8bits), 1);
                w.write_bits(u32::from(sym0), if first_8bits { 8 } else { 1 });
            }
            Some(sym1) => {
                w.write_bits(1, 1); // num_symbols = 2
                w.write_bits(u32::from(first_8bits), 1);
                w.write_bits(u32::from(sym0), if first_8bits { 8 } else { 1 });
                w.write_bits(u32::from(sym1), 8);
            }
        }
    }

    fn build_vp8l_webp(
        width: u32,
        height: u32,
        g_spec: (u8, Option<u8>, bool),
        r_spec: (u8, Option<u8>, bool),
        pixel_codes: &[(u8, Option<u8>)],
    ) -> Vec<u8> {
        let mut w = LsbWriter::new();
        w.out.push(0x2F);
        let hdr = (width - 1) | ((height - 1) << 14);
        w.out.extend_from_slice(&hdr.to_le_bytes());
        w.write_bits(0, 1); // no transforms
        w.write_bits(0, 1); // no color cache
        w.write_bits(0, 1); // no meta prefix
        write_simple_tree(&mut w, g_spec.0, g_spec.1, g_spec.2);
        write_simple_tree(&mut w, r_spec.0, r_spec.1, r_spec.2);
        write_simple_tree(&mut w, 0, None, false); // B = 0
        write_simple_tree(&mut w, 255, None, true); // A = 255
        write_simple_tree(&mut w, 0, None, false); // Distance = 0
        for &(g_bit, r_bit) in pixel_codes {
            w.write_bits(u32::from(g_bit), 1);
            if let Some(rb) = r_bit {
                w.write_bits(u32::from(rb), 1);
            }
        }
        let vp8l = w.finish();
        webp_rs::riff::mux_vp8l(
            &vp8l,
            width,
            height,
            false,
            &webp_rs::riff::MuxOptions::default(),
        )
        .unwrap()
    }

    let Some(oracle) = open_optional(LibWebpOracle::open(), "libwebp") else {
        return;
    };

    // 1. 8-bit unsorted simple-2 prefix code (`sym0=26 > sym1=20` on Green, `sym0=200 > sym1=50` on Red).
    let webp_8bit = build_vp8l_webp(
        4,
        1,
        (26, Some(20), true),
        (200, Some(50), true),
        &[(0, Some(1)), (1, Some(0)), (1, Some(1)), (0, Some(0))],
    );
    let (cw8, ch8, c_rgba8) = oracle.decode_rgba(&webp_8bit).unwrap();
    let (rw8, rh8, r_rgba8) = decode_rgba(&webp_8bit).unwrap();
    assert_eq!((rw8, rh8), (cw8, ch8));
    assert_eq!(
        r_rgba8, c_rgba8,
        "8-bit simple2 unsorted sym0>sym1 RGBA mismatch vs libwebp"
    );
    assert_eq!(
        r_rgba8,
        vec![
            200, 20, 0, 255, 50, 26, 0, 255, 200, 26, 0, 255, 50, 20, 0, 255
        ]
    );
    let (_, _, c_rgb8) = oracle.decode_rgb(&webp_8bit).unwrap();
    let (_, _, r_rgb8) = decode_rgb(&webp_8bit).unwrap();
    assert_eq!(r_rgb8, c_rgb8);

    // 2. 1-bit unsorted simple-2 prefix code (`is_first_8bits=0`, `sym0=1 > sym1=0`).
    let webp_1bit = build_vp8l_webp(
        4,
        1,
        (1, Some(0), false),
        (0, None, false),
        &[(0, None), (1, None), (1, None), (0, None)],
    );
    let (cw1, ch1, c_rgba1) = oracle.decode_rgba(&webp_1bit).unwrap();
    let (rw1, rh1, r_rgba1) = decode_rgba(&webp_1bit).unwrap();
    assert_eq!((rw1, rh1), (cw1, ch1));
    assert_eq!(
        r_rgba1, c_rgba1,
        "1-bit simple2 unsorted sym0>sym1 RGBA mismatch vs libwebp"
    );
    assert_eq!(
        r_rgba1,
        vec![0, 0, 0, 255, 0, 1, 0, 255, 0, 1, 0, 255, 0, 0, 0, 255]
    );
    let (_, _, c_rgb1) = oracle.decode_rgb(&webp_1bit).unwrap();
    let (_, _, r_rgb1) = decode_rgb(&webp_1bit).unwrap();
    assert_eq!(r_rgb1, c_rgb1);
}
