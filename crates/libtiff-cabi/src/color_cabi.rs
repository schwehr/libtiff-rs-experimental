// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `YCbCr` and `CIELab`/`XYZ` C ABI conversion routines backed by `tiff-color`.

use std::ffi::{c_int, c_long};
use std::mem::{align_of, size_of};

use crate::abi_types::{TiffCieLabToRgb, TiffDisplay as AbiTiffDisplay, TiffYCbCrToRgb};

const fn align_up(value: usize, align: usize) -> usize {
    (value + (align - 1)) & !(align - 1)
}
use crate::core_bridge::{catch_c, color};

fn display_to_core(d: &AbiTiffDisplay) -> color::TiffDisplay {
    color::TiffDisplay {
        d_mat: d.d_mat,
        d_ycr: d.d_ycr,
        d_ycg: d.d_ycg,
        d_ycb: d.d_ycb,
        d_vrwr: d.d_vrwr,
        d_vrwg: d.d_vrwg,
        d_vrwb: d.d_vrwb,
        d_y0r: d.d_y0r,
        d_y0g: d.d_y0g,
        d_y0b: d.d_y0b,
        d_gamma_r: d.d_gamma_r,
        d_gamma_g: d.d_gamma_g,
        d_gamma_b: d.d_gamma_b,
    }
}

/// Initializes a single-buffer `TIFFYCbCrToRGB` state from `luma` and `refBlackWhite`.
///
/// Matches `<tiffio.h>`'s single-allocation contract: the caller provides one contiguous
/// allocation of at least [`TiffYCbCrToRgb::required_single_buffer_bytes`] starting at `ycbcr`.
///
/// # Safety
///
/// `ycbcr` must point to a writable contiguous buffer of at least
/// `TIFFroundup_64(sizeof(TIFFYCbCrToRGB), sizeof(long)) + 4*256 + 2*256*sizeof(int) + 3*256*sizeof(int32_t)`
/// bytes. `luma` (3 floats) and `ref_black_white` (6 floats) may be null to use BT.601 defaults.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFYCbCrToRGBInit(
    ycbcr: *mut TiffYCbCrToRgb,
    luma: *const f32,
    ref_black_white: *const f32,
) -> c_int {
    catch_c(-1, || {
        if ycbcr.is_null() {
            return -1;
        }
        let luma_arr = if luma.is_null() {
            [0.299_f32, 0.587, 0.114]
        } else {
            // SAFETY: Caller guarantees `luma` is valid for 3 readable `f32` elements.
            unsafe { [luma.read(), luma.add(1).read(), luma.add(2).read()] }
        };
        let rbw_arr = if ref_black_white.is_null() {
            [0.0_f32, 255.0, 128.0, 255.0, 128.0, 255.0]
        } else {
            // SAFETY: Caller guarantees `ref_black_white` is valid for 6 readable `f32` elements.
            unsafe {
                [
                    ref_black_white.read(),
                    ref_black_white.add(1).read(),
                    ref_black_white.add(2).read(),
                    ref_black_white.add(3).read(),
                    ref_black_white.add(4).read(),
                    ref_black_white.add(5).read(),
                ]
            }
        };

        let conv = color::YCbCrToRgb::new(luma_arr, rbw_arr);
        let tbl = conv.table();

        let base = ycbcr.cast::<u8>();
        let hdr_padded = align_up(size_of::<TiffYCbCrToRgb>(), size_of::<c_long>());
        // SAFETY: Caller provides single contiguous allocation of `required_single_buffer_bytes()`.
        let clamp_base = unsafe { base.add(hdr_padded) };
        // Populate 1024-byte clamp LUT: [0..256]=0, [256..512]=0..=255, [512..1024]=255.
        // SAFETY: `clamp_base` covers 1024 writable bytes within caller's single buffer.
        let clamp_slice = unsafe { std::slice::from_raw_parts_mut(clamp_base, 4 * 256) };
        clamp_slice[..256].fill(0);
        for (idx, slot) in clamp_slice[256..512].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = idx as u8;
            }
        }
        clamp_slice[512..].fill(255);

        // SAFETY: `clamp_base.add(256)` lies strictly inside the 1024-byte clamp region.
        let clamptab = unsafe { clamp_base.add(256) };
        // SAFETY: `cr_r_tab` begins after the 1024-byte clamp region; `hdr_padded` is `long`-aligned.
        #[allow(clippy::cast_ptr_alignment)]
        let cr_r_tab = unsafe { clamp_base.add(4 * 256) }.cast::<c_int>();
        // SAFETY: Follows `cr_r_tab` (256 `c_int` entries) inside caller's allocation.
        let cb_b_tab = unsafe { cr_r_tab.add(256) };
        // SAFETY: Follows `cb_b_tab` (256 `c_int` entries) inside caller's allocation.
        #[allow(clippy::cast_ptr_alignment)]
        let cr_g_tab = unsafe { cb_b_tab.add(256) }.cast::<i32>();
        // SAFETY: Follows `cr_g_tab` (256 `i32` entries) inside caller's allocation.
        let cb_g_tab = unsafe { cr_g_tab.add(256) };
        // SAFETY: Follows `cb_g_tab` (256 `i32` entries) inside caller's allocation.
        let y_tab = unsafe { cb_g_tab.add(256) };

        debug_assert!(align_of::<c_int>() <= size_of::<c_long>());
        for i in 0..256usize {
            // SAFETY: Each LUT slice has capacity 256 elements within caller's buffer.
            unsafe {
                cr_r_tab.add(i).write(tbl.cr_r_tab()[i] as c_int);
                cb_b_tab.add(i).write(tbl.cb_b_tab()[i] as c_int);
                cr_g_tab.add(i).write(tbl.cr_g_tab()[i]);
                cb_g_tab.add(i).write(tbl.cb_g_tab()[i]);
                y_tab.add(i).write(tbl.y_tab()[i]);
            }
        }

        // SAFETY: `ycbcr` points to the writable `TiffYCbCrToRgb` header at the start of caller's buffer.
        unsafe {
            ycbcr.write(TiffYCbCrToRgb {
                clamptab,
                cr_r_tab,
                cb_b_tab,
                cr_g_tab,
                cb_g_tab,
                y_tab,
            });
        }
        0
    })
}

/// Converts a single `(Y, Cb, Cr)` pixel to `(R, G, B)` using initialized `ycbcr` LUTs.
///
/// # Safety
///
/// `ycbcr` must point to a `TIFFYCbCrToRGB` struct initialized by [`TIFFYCbCrToRGBInit`].
/// `r`, `g`, and `b` must be null or valid writable `u32` pointers.
#[unsafe(no_mangle)]
#[allow(clippy::cast_sign_loss)]
pub unsafe extern "C" fn TIFFYCbCrtoRGB(
    ycbcr: *mut TiffYCbCrToRgb,
    y: u32,
    cb: i32,
    cr: i32,
    r: *mut u32,
    g: *mut u32,
    b: *mut u32,
) {
    catch_c((), || {
        if ycbcr.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `ycbcr` points to an initialized `TiffYCbCrToRgb`.
        let st = unsafe { *ycbcr };
        if st.clamptab.is_null()
            || st.cr_r_tab.is_null()
            || st.cb_b_tab.is_null()
            || st.cr_g_tab.is_null()
            || st.cb_g_tab.is_null()
            || st.y_tab.is_null()
        {
            return;
        }
        let yi = y.min(255) as usize;
        let cbi = cb.clamp(0, 255) as usize;
        let cri = cr.clamp(0, 255) as usize;

        // SAFETY: All 5 LUTs hold 256 elements and `clamptab` supports offset `-256..=767`.
        unsafe {
            let y_val = *st.y_tab.add(yi);
            let cr_r = *st.cr_r_tab.add(cri);
            let cb_b = *st.cb_b_tab.add(cbi);
            let cr_g = *st.cr_g_tab.add(cri);
            let cb_g = *st.cb_g_tab.add(cbi);

            let ri = (y_val + cr_r).clamp(-256, 767) as isize;
            let gi = (y_val + ((cr_g + cb_g) >> 16)).clamp(-256, 767) as isize;
            let bi = (y_val + cb_b).clamp(-256, 767) as isize;

            if !r.is_null() {
                *r = u32::from(*st.clamptab.offset(ri));
            }
            if !g.is_null() {
                *g = u32::from(*st.clamptab.offset(gi));
            }
            if !b.is_null() {
                *b = u32::from(*st.clamptab.offset(bi));
            }
        }
    });
}

/// Initializes a `TIFFCIELabToRGB` conversion state from `display` and `refWhite`.
///
/// # Safety
///
/// `cielab`, `display`, and `ref_white` (3 floats) must be valid pointers or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCIELabToRGBInit(
    cielab: *mut TiffCieLabToRgb,
    display: *const AbiTiffDisplay,
    ref_white: *mut f32,
) -> c_int {
    catch_c(-1, || {
        if cielab.is_null() || display.is_null() || ref_white.is_null() {
            return -1;
        }
        // SAFETY: Caller guarantees non-null `display` and 3-element `ref_white` are readable.
        let (abi_disp, rw) = unsafe {
            (
                *display,
                [
                    ref_white.read(),
                    ref_white.add(1).read(),
                    ref_white.add(2).read(),
                ],
            )
        };
        let core_disp = display_to_core(&abi_disp);
        let Ok(init) = color::CieLabToRgb::init(&core_disp, rw) else {
            return -1;
        };
        let steps = init.steps();
        let white = init.ref_white();
        // SAFETY: Caller guarantees `cielab` is writable.
        unsafe {
            cielab.write(TiffCieLabToRgb {
                range: c_int::try_from(init.range()).unwrap_or(1500),
                rstep: steps[0],
                gstep: steps[1],
                bstep: steps[2],
                x0: white[0],
                y0: white[1],
                z0: white[2],
                display: abi_disp,
                yr2r: *init.yr2r(),
                yg2g: *init.yg2g(),
                yb2b: *init.yb2b(),
            });
        }
        0
    })
}

/// Converts 8-bit `CIELab` `(l in 0..=255, a, b)` to CIE `(X, Y, Z)`.
///
/// # Safety
///
/// `cielab` must point to an initialized `TIFFCIELabToRGB`, and `x_out`/`y_out`/`z_out`
/// must be null or writable `f32` pointers.
#[unsafe(no_mangle)]
#[allow(clippy::cast_precision_loss)]
pub unsafe extern "C" fn TIFFCIELabToXYZ(
    cielab: *mut TiffCieLabToRgb,
    l_in: u32,
    a_in: i32,
    b_in: i32,
    x_out: *mut f32,
    y_out: *mut f32,
    z_out: *mut f32,
) {
    catch_c((), || {
        if cielab.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `cielab` points to initialized `TiffCieLabToRgb`.
        let st = unsafe { &*cielab };
        let l_star = (l_in as f32) * 100.0_f32 / 255.0_f32;
        let a_star = a_in as f32;
        let b_star = b_in as f32;

        let (y_val, cby) = if l_star < 8.856_f32 {
            let y_lin = (l_star * st.y0) / 903.292_f32;
            let cby_lin = 7.787_f32 * (y_lin / st.y0) + 16.0_f32 / 116.0_f32;
            (y_lin, cby_lin)
        } else {
            let cby_nl = (l_star + 16.0_f32) / 116.0_f32;
            let y_nl = st.y0 * cby_nl * cby_nl * cby_nl;
            (y_nl, cby_nl)
        };
        let tmp_a = a_star / 500.0_f32 + cby;
        let x_val = if tmp_a < 0.206_893_f32 {
            st.x0 * (tmp_a - 16.0_f32 / 116.0_f32) / 7.787_f32
        } else {
            st.x0 * tmp_a * tmp_a * tmp_a
        };
        let tmp_b = cby - b_star / 200.0_f32;
        let z_val = if tmp_b < 0.206_893_f32 {
            st.z0 * (tmp_b - 16.0_f32 / 116.0_f32) / 7.787_f32
        } else {
            st.z0 * tmp_b * tmp_b * tmp_b
        };

        // SAFETY: Non-null output pointers are guaranteed writable by caller.
        unsafe {
            if !x_out.is_null() {
                *x_out = x_val;
            }
            if !y_out.is_null() {
                *y_out = y_val;
            }
            if !z_out.is_null() {
                *z_out = z_val;
            }
        }
    });
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn lookup_cielab_channel(
    val: f32,
    y_min: f32,
    y_max: f32,
    step: f32,
    lut: &[f32; 1501],
    range: usize,
    max_code: u32,
) -> u32 {
    let clamped = if val.is_nan() {
        y_min
    } else {
        val.clamp(y_min, y_max)
    };
    let idx = if step > 0.0 {
        (((clamped - y_min) / step) as usize).min(range).min(1500)
    } else {
        0
    };
    let rounded = (lut[idx] + 0.5_f32).floor();
    if rounded <= 0.0 {
        0
    } else {
        (rounded as u32).min(max_code)
    }
}

/// Converts CIE `(X, Y, Z)` to display `(r, g, b)` using initialized `cielab` LUTs.
///
/// # Safety
///
/// `cielab` must point to an initialized `TIFFCIELabToRGB`, and `r`/`g`/`b` must be
/// null or writable `u32` pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFXYZToRGB(
    cielab: *mut TiffCieLabToRgb,
    x_cie: f32,
    y_cie: f32,
    z_cie: f32,
    r: *mut u32,
    g: *mut u32,
    b: *mut u32,
) {
    catch_c((), || {
        if cielab.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `cielab` points to initialized `TiffCieLabToRgb`.
        let st = unsafe { &*cielab };
        let range = usize::try_from(st.range).unwrap_or(1500).min(1500);
        let mat = &st.display.d_mat;
        let yr = mat[0][0] * x_cie + mat[0][1] * y_cie + mat[0][2] * z_cie;
        let yg = mat[1][0] * x_cie + mat[1][1] * y_cie + mat[1][2] * z_cie;
        let yb = mat[2][0] * x_cie + mat[2][1] * y_cie + mat[2][2] * z_cie;

        let red = lookup_cielab_channel(
            yr,
            st.display.d_y0r,
            st.display.d_ycr,
            st.rstep,
            &st.yr2r,
            range,
            st.display.d_vrwr,
        );
        let green = lookup_cielab_channel(
            yg,
            st.display.d_y0g,
            st.display.d_ycg,
            st.gstep,
            &st.yg2g,
            range,
            st.display.d_vrwg,
        );
        let blue = lookup_cielab_channel(
            yb,
            st.display.d_y0b,
            st.display.d_ycb,
            st.bstep,
            &st.yb2b,
            range,
            st.display.d_vrwb,
        );

        // SAFETY: Non-null output pointers are guaranteed writable by caller.
        unsafe {
            if !r.is_null() {
                *r = red;
            }
            if !g.is_null() {
                *g = green;
            }
            if !b.is_null() {
                *b = blue;
            }
        }
    });
}
