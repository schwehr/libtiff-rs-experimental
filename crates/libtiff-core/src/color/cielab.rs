// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! CIE `L*a*b*` (`Photometric = 8`), ICC `L*a*b*` (`9`), and ITU `L*a*b*` (`10`)
//! to CIE `XYZ` and display `sRGB` lookup-table conversions matching `LibTIFF`'s
//! `TIFFCIELabToRGBInit`, `TIFFCIELabToXYZ`, and `TIFFXYZToRGB`.

#![allow(clippy::cast_precision_loss)]

use crate::common::{Photometric, Result, TiffError};

/// Lookup table resolution matching `LibTIFF` `CIELABTORGB_TABLE_RANGE`.
pub const CIELAB_TABLE_RANGE: usize = 1500;

/// CIE `D65` reference white `(X0, Y0, Z0)` matching `<tiffio.h>`.
pub const D65_WHITE: [f32; 3] = [95.0470, 100.0, 108.8827];

/// CIE `D50` reference white `(X0, Y0, Z0)` matching `<tiffio.h>` and TIFF `CIELab` default.
pub const D50_WHITE: [f32; 3] = [96.4250, 100.0, 82.4680];

/// Lab sample encoding variant corresponding to TIFF `PhotometricInterpretation` values `8..=10`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LabEncoding {
    /// TIFF 6.0 CIE `L*a*b*` (`Photometric = 8`): unsigned `L*`, two's-complement signed `a*`, `b*`.
    #[default]
    CieLab,
    /// Adobe Tech Note 4 ICC `L*a*b*` (`Photometric = 9`): unsigned `L*`, offset-binary `a*`, `b*`.
    IccLab,
    /// ITU-T T.42 / TIFF-FX ITU `L*a*b*` (`Photometric = 10`): scaled/offset `L*`, `a*`, `b*`.
    ItuLab,
}

impl LabEncoding {
    /// Converts a [`Photometric`] interpretation (`CieLab`, `IccLab`, `ItuLab`) into [`LabEncoding`].
    pub fn from_photometric(photo: Photometric) -> Result<Self> {
        match photo {
            Photometric::CieLab => Ok(Self::CieLab),
            Photometric::IccLab => Ok(Self::IccLab),
            Photometric::ItuLab => Ok(Self::ItuLab),
            _ => Err(TiffError::InvalidTag(262)),
        }
    }
}

/// Optional `Decode` tag range `[l_min, l_max, a_min, a_max, b_min, b_max]` for `ITULab`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItuLabDecode {
    /// Minimum `L*` value corresponding to code `0`.
    pub l_min: f32,
    /// Maximum `L*` value corresponding to maximum sample code.
    pub l_max: f32,
    /// Minimum `a*` value corresponding to code `0`.
    pub a_min: f32,
    /// Maximum `a*` value corresponding to maximum sample code.
    pub a_max: f32,
    /// Minimum `b*` value corresponding to code `0`.
    pub b_min: f32,
    /// Maximum `b*` value corresponding to maximum sample code.
    pub b_max: f32,
}

impl Default for ItuLabDecode {
    /// Default ITU-T Rec. T.42 / RFC 2301 `ITULab` dynamic range (`L=[0,100], a=[-85,85], b=[-75,125]`).
    fn default() -> Self {
        Self {
            l_min: 0.0,
            l_max: 100.0,
            a_min: -85.0,
            a_max: 85.0,
            b_min: -75.0,
            b_max: 125.0,
        }
    }
}

/// Display device characterization matching C `TIFFDisplay` in `<tiffio.h>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TiffDisplay {
    /// `3x3` CIE `XYZ` -> linear RGB luminance matrix.
    pub d_mat: [[f32; 3]; 3],
    /// Light output for reference white (red channel).
    pub d_ycr: f32,
    /// Light output for reference white (green channel).
    pub d_ycg: f32,
    /// Light output for reference white (blue channel).
    pub d_ycb: f32,
    /// Maximum pixel code value for reference white (red).
    pub d_vrwr: u32,
    /// Maximum pixel code value for reference white (green).
    pub d_vrwg: u32,
    /// Maximum pixel code value for reference white (blue).
    pub d_vrwb: u32,
    /// Residual light output for black pixel (red).
    pub d_y0r: f32,
    /// Residual light output for black pixel (green).
    pub d_y0g: f32,
    /// Residual light output for black pixel (blue).
    pub d_y0b: f32,
    /// Display gamma exponent (red).
    pub d_gamma_r: f32,
    /// Display gamma exponent (green).
    pub d_gamma_g: f32,
    /// Display gamma exponent (blue).
    pub d_gamma_b: f32,
}

impl TiffDisplay {
    /// Returns `LibTIFF`'s canonical `display_sRGB` profile used by `TIFFRGBAImage`.
    #[must_use]
    pub const fn srgb() -> Self {
        Self {
            d_mat: [
                [3.2410, -1.5374, -0.4986],
                [-0.9692, 1.8760, 0.0416],
                [0.0556, -0.2040, 1.0570],
            ],
            d_ycr: 100.0,
            d_ycg: 100.0,
            d_ycb: 100.0,
            d_vrwr: 255,
            d_vrwg: 255,
            d_vrwb: 255,
            d_y0r: 1.0,
            d_y0g: 1.0,
            d_y0b: 1.0,
            d_gamma_r: 2.4,
            d_gamma_g: 2.4,
            d_gamma_b: 2.4,
        }
    }
}

impl Default for TiffDisplay {
    fn default() -> Self {
        Self::srgb()
    }
}

/// Converts TIFF `WhitePoint` `(x, y)` chromaticity coordinates to CIE `(X0, Y0=100, Z0)`.
pub fn white_point_xy_to_xyz(x: f32, y: f32) -> Result<[f32; 3]> {
    if !x.is_finite() || !y.is_finite() || y <= 0.0 || x < 0.0 || (x + y) > 1.0 {
        return Err(TiffError::InvalidTag(318));
    }
    let xyz = [x * 100.0 / y, 100.0, (1.0 - x - y) * 100.0 / y];
    if !xyz.iter().all(|&v| v.is_finite() && v >= 0.0) {
        return Err(TiffError::InvalidTag(318));
    }
    Ok(xyz)
}

/// Precomputed CIE `L*a*b*` -> `XYZ` -> display `RGB` converter matching `LibTIFF`'s `TIFFCIELabToRGB`.
#[derive(Debug, Clone)]
pub struct CieLabToRgb {
    range: usize,
    rstep: f32,
    gstep: f32,
    bstep: f32,
    x0: f32,
    y0: f32,
    z0: f32,
    display: TiffDisplay,
    yr2r: [f32; CIELAB_TABLE_RANGE + 1],
    yg2g: [f32; CIELAB_TABLE_RANGE + 1],
    yb2b: [f32; CIELAB_TABLE_RANGE + 1],
}

fn validate_channel_params(y_c: f32, y_0: f32, gamma: f32, name: &str) -> Result<f32> {
    if !y_c.is_finite() || !y_0.is_finite() || !gamma.is_finite() || gamma <= 0.0 || y_c <= y_0 {
        return Err(TiffError::InvalidParameter(format!(
            "invalid {name} display parameters: y_c={y_c}, y_0={y_0}, gamma={gamma}"
        )));
    }
    let step = (y_c - y_0) / (CIELAB_TABLE_RANGE as f32);
    if !step.is_finite() || step <= 0.0 {
        return Err(TiffError::InvalidParameter(format!(
            "invalid {name} display step: step={step}"
        )));
    }
    Ok(step)
}

fn build_gamma_lut(vrw: u32, gamma_val: f32) -> [f32; CIELAB_TABLE_RANGE + 1] {
    let mut lut = [0.0_f32; CIELAB_TABLE_RANGE + 1];
    let inv_gamma = 1.0_f64 / f64::from(gamma_val);
    let vrw_f = vrw as f32;
    let range_f = CIELAB_TABLE_RANGE as f64;
    for (idx, slot) in lut.iter_mut().enumerate() {
        // Match `tif_color.c`: `d_Vrw* * (float)pow((double)i / range, 1.0 / d_gamma*)`.
        #[allow(clippy::cast_possible_truncation)]
        let normalized = ((idx as f64) / range_f).powf(inv_gamma) as f32;
        *slot = vrw_f * normalized;
    }
    lut
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn lookup_channel(
    val: f32,
    y_min: f32,
    y_max: f32,
    step: f32,
    lut: &[f32; CIELAB_TABLE_RANGE + 1],
    max_code: u32,
) -> u32 {
    let clamped = if val.is_nan() {
        y_min
    } else {
        val.clamp(y_min, y_max)
    };
    let idx = (((clamped - y_min) / step) as usize).min(CIELAB_TABLE_RANGE);
    let rounded = (lut[idx] + 0.5_f32).floor();
    if rounded <= 0.0 {
        0
    } else {
        (rounded as u32).min(max_code)
    }
}

impl CieLabToRgb {
    /// Initializes LUTs matching C `TIFFCIELabToRGBInit(cielab, display, refWhite)`.
    pub fn init(display: &TiffDisplay, ref_white: [f32; 3]) -> Result<Self> {
        if ref_white.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(TiffError::InvalidParameter(format!(
                "invalid CIELab reference white: {ref_white:?}"
            )));
        }
        let rstep =
            validate_channel_params(display.d_ycr, display.d_y0r, display.d_gamma_r, "red")?;
        let gstep =
            validate_channel_params(display.d_ycg, display.d_y0g, display.d_gamma_g, "green")?;
        let bstep =
            validate_channel_params(display.d_ycb, display.d_y0b, display.d_gamma_b, "blue")?;
        Ok(Self {
            range: CIELAB_TABLE_RANGE,
            rstep,
            gstep,
            bstep,
            x0: ref_white[0],
            y0: ref_white[1],
            z0: ref_white[2],
            display: *display,
            yr2r: build_gamma_lut(display.d_vrwr, display.d_gamma_r),
            yg2g: build_gamma_lut(display.d_vrwg, display.d_gamma_g),
            yb2b: build_gamma_lut(display.d_vrwb, display.d_gamma_b),
        })
    }

    /// Initializes the standard `sRGB` display profile with CIE `D50` white point.
    #[must_use]
    pub fn srgb_d50() -> Self {
        Self::init(&TiffDisplay::srgb(), D50_WHITE)
            .expect("canonical sRGB + D50 parameters are valid")
    }

    /// Initializes the standard `sRGB` display profile with CIE `D65` white point.
    #[must_use]
    pub fn srgb_d65() -> Self {
        Self::init(&TiffDisplay::srgb(), D65_WHITE)
            .expect("canonical sRGB + D65 parameters are valid")
    }

    /// Returns the lookup table range (`1500`).
    #[must_use]
    pub const fn range(&self) -> usize {
        self.range
    }

    /// Returns `(rstep, gstep, bstep)`.
    #[must_use]
    pub const fn steps(&self) -> [f32; 3] {
        [self.rstep, self.gstep, self.bstep]
    }

    /// Returns `(X0, Y0, Z0)` reference white coordinates.
    #[must_use]
    pub const fn ref_white(&self) -> [f32; 3] {
        [self.x0, self.y0, self.z0]
    }

    /// Returns the display characterization.
    #[must_use]
    pub const fn display(&self) -> &TiffDisplay {
        &self.display
    }

    /// Returns the precomputed red gamma LUT (`Yr2r`).
    #[must_use]
    pub const fn yr2r(&self) -> &[f32; CIELAB_TABLE_RANGE + 1] {
        &self.yr2r
    }

    /// Returns the precomputed green gamma LUT (`Yg2g`).
    #[must_use]
    pub const fn yg2g(&self) -> &[f32; CIELAB_TABLE_RANGE + 1] {
        &self.yg2g
    }

    /// Returns the precomputed blue gamma LUT (`Yb2b`).
    #[must_use]
    pub const fn yb2b(&self) -> &[f32; CIELAB_TABLE_RANGE + 1] {
        &self.yb2b
    }

    /// Converts 8-bit `CIELab` integer coordinates `(l in 0..=255, a, b in i32)` to CIE `XYZ`,
    /// matching C `TIFFCIELabToXYZ` bit-for-bit.
    #[must_use]
    pub fn cielab_to_xyz(&self, l: u32, a: i32, b: i32) -> [f32; 3] {
        let l_star = (l as f32) * 100.0_f32 / 255.0_f32;
        self.lab_star_to_xyz(l_star, a as f32, b as f32)
    }

    /// Converts floating-point `(L* in 0..100, a*, b*)` to CIE `XYZ` using `LibTIFF` constants.
    #[must_use]
    pub fn lab_star_to_xyz(&self, l_star: f32, a_star: f32, b_star: f32) -> [f32; 3] {
        let (y, cby) = if l_star < 8.856_f32 {
            let y = (l_star * self.y0) / 903.292_f32;
            let cby = 7.787_f32 * (y / self.y0) + 16.0_f32 / 116.0_f32;
            (y, cby)
        } else {
            let cby = (l_star + 16.0_f32) / 116.0_f32;
            let y = self.y0 * cby * cby * cby;
            (y, cby)
        };

        let tmp_a = a_star / 500.0_f32 + cby;
        let x = if tmp_a < 0.206_893_f32 {
            // Match C `tif_color.c` `TIFFCIELabToXYZ` literal `0.13793F` (5-digit `16/116`)
            // for bit-exact parity at LUT bin boundaries.
            self.x0 * (tmp_a - 0.137_93_f32) / 7.787_f32
        } else {
            self.x0 * tmp_a * tmp_a * tmp_a
        };

        let tmp_b = cby - b_star / 200.0_f32;
        let z = if tmp_b < 0.206_893_f32 {
            self.z0 * (tmp_b - 0.137_93_f32) / 7.787_f32
        } else {
            self.z0 * tmp_b * tmp_b * tmp_b
        };

        [x, y, z]
    }

    /// Converts CIE `XYZ` to display `RGB` `[0..=d_Vrw*]`, matching C `TIFFXYZToRGB`.
    #[must_use]
    pub fn xyz_to_rgb(&self, x_cie: f32, y_cie: f32, z_cie: f32) -> [u32; 3] {
        let mat = &self.display.d_mat;
        let yr = mat[0][0] * x_cie + mat[0][1] * y_cie + mat[0][2] * z_cie;
        let yg = mat[1][0] * x_cie + mat[1][1] * y_cie + mat[1][2] * z_cie;
        let yb = mat[2][0] * x_cie + mat[2][1] * y_cie + mat[2][2] * z_cie;

        let red = lookup_channel(
            yr,
            self.display.d_y0r,
            self.display.d_ycr,
            self.rstep,
            &self.yr2r,
            self.display.d_vrwr,
        );
        let green = lookup_channel(
            yg,
            self.display.d_y0g,
            self.display.d_ycg,
            self.gstep,
            &self.yg2g,
            self.display.d_vrwg,
        );
        let blue = lookup_channel(
            yb,
            self.display.d_y0b,
            self.display.d_ycb,
            self.bstep,
            &self.yb2b,
            self.display.d_vrwb,
        );
        [red, green, blue]
    }

    /// Converts CIE `XYZ` to 8-bit `sRGB` `[r, g, b]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn xyz_to_rgb8(&self, x_cie: f32, y_cie: f32, z_cie: f32) -> [u8; 3] {
        let [red, green, blue] = self.xyz_to_rgb(x_cie, y_cie, z_cie);
        [
            red.min(255) as u8,
            green.min(255) as u8,
            blue.min(255) as u8,
        ]
    }

    /// Converts one 8-bit Lab sample triple `(l, a_raw, b_raw)` according to [`LabEncoding`]
    /// into 8-bit `[R, G, B]`.
    #[must_use]
    pub fn lab_u8_to_rgb8(
        &self,
        encoding: LabEncoding,
        l_raw: u8,
        a_raw: u8,
        b_raw: u8,
        itu_decode: Option<&ItuLabDecode>,
    ) -> [u8; 3] {
        let [x, y, z] = match encoding {
            LabEncoding::CieLab => {
                let a = i32::from(a_raw.cast_signed());
                let b = i32::from(b_raw.cast_signed());
                self.cielab_to_xyz(u32::from(l_raw), a, b)
            }
            LabEncoding::IccLab => {
                let a = i32::from(a_raw) - 128;
                let b = i32::from(b_raw) - 128;
                self.cielab_to_xyz(u32::from(l_raw), a, b)
            }
            LabEncoding::ItuLab => {
                let (l_star, a_star, b_star) = if let Some(dec) = itu_decode {
                    let nl = f32::from(l_raw) / 255.0_f32;
                    let na = f32::from(a_raw) / 255.0_f32;
                    let nb = f32::from(b_raw) / 255.0_f32;
                    (
                        dec.l_min + nl * (dec.l_max - dec.l_min),
                        dec.a_min + na * (dec.a_max - dec.a_min),
                        dec.b_min + nb * (dec.b_max - dec.b_min),
                    )
                } else {
                    // ITU-T Rec. T.42 8-bit encoding: L*=(100/255)*N_L, a*=(170/255)*(N_a-128), b*=(200/255)*(N_b-96)
                    let l_star = f32::from(l_raw) * 100.0_f32 / 255.0_f32;
                    let a_star = (f32::from(a_raw) - 128.0_f32) * 170.0_f32 / 255.0_f32;
                    let b_star = (f32::from(b_raw) - 96.0_f32) * 200.0_f32 / 255.0_f32;
                    (l_star, a_star, b_star)
                };
                self.lab_star_to_xyz(l_star, a_star, b_star)
            }
        };
        self.xyz_to_rgb8(x, y, z)
    }

    /// Converts one 16-bit Lab sample triple `(l_raw, a_raw, b_raw)` according to [`LabEncoding`]
    /// into 8-bit `[R, G, B]`.
    #[must_use]
    pub fn lab_u16_to_rgb8(
        &self,
        encoding: LabEncoding,
        l_raw: u16,
        a_raw: u16,
        b_raw: u16,
        itu_decode: Option<&ItuLabDecode>,
    ) -> [u8; 3] {
        let [x, y, z] = match encoding {
            LabEncoding::CieLab => {
                // TIFF 6.0 / LibTIFF 16-bit CIELab: L in 0..=65535 -> 0..=100; signed 8.8 fixed-point a*, b*.
                let l_star = f32::from(l_raw) * 100.0_f32 / 65535.0_f32;
                let a_star = f32::from(a_raw.cast_signed()) / 256.0_f32;
                let b_star = f32::from(b_raw.cast_signed()) / 256.0_f32;
                self.lab_star_to_xyz(l_star, a_star, b_star)
            }
            LabEncoding::IccLab => {
                // Adobe Tech Note 4 16-bit ICCLab: L in 0..=65535 -> 0..=100; offset-0x8000 / 256.
                let l_star = f32::from(l_raw) * 100.0_f32 / 65535.0_f32;
                let a_star = (i32::from(a_raw) - 32768) as f32 / 256.0_f32;
                let b_star = (i32::from(b_raw) - 32768) as f32 / 256.0_f32;
                self.lab_star_to_xyz(l_star, a_star, b_star)
            }
            LabEncoding::ItuLab => {
                let (l_star, a_star, b_star) = if let Some(dec) = itu_decode {
                    let nl = f32::from(l_raw) / 65535.0_f32;
                    let na = f32::from(a_raw) / 65535.0_f32;
                    let nb = f32::from(b_raw) / 65535.0_f32;
                    (
                        dec.l_min + nl * (dec.l_max - dec.l_min),
                        dec.a_min + na * (dec.a_max - dec.a_min),
                        dec.b_min + nb * (dec.b_max - dec.b_min),
                    )
                } else {
                    let l_star = f32::from(l_raw) * 100.0_f32 / 65535.0_f32;
                    let a_star = (f32::from(a_raw) - 32768.0_f32) * 170.0_f32 / 65535.0_f32;
                    let b_star = (f32::from(b_raw) - 24576.0_f32) * 200.0_f32 / 65535.0_f32;
                    (l_star, a_star, b_star)
                };
                self.lab_star_to_xyz(l_star, a_star, b_star)
            }
        };
        self.xyz_to_rgb8(x, y, z)
    }
}
