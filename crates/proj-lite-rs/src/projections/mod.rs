// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Cartographic map projections covering all `GeoTIFF` `CT_*` coordinate
//! transformation methods per IOGP Guidance Note 7-2.

use crate::{ProjError, check_finite_2d};

pub mod azimuthal;
pub mod conic_cylindrical;
pub mod equal_area;
pub mod lambert_conformal;
pub mod mercator;
pub mod misc_proj;
pub mod oblique_mercator;
pub mod pseudocylindrical;
pub mod stereographic;
pub mod transverse_mercator;

pub use azimuthal::{AzimuthalEquidistant, Gnomonic, Orthographic};
pub use conic_cylindrical::{CassiniSoldner, EquidistantConic, Equirectangular, Miller, Polyconic};
pub use equal_area::{AlbersEqualArea, CylindricalEqualArea, LambertAzimuthalEqualArea};
pub use lambert_conformal::LambertConformalConic;
pub use mercator::{Mercator, WebMercator};
pub use misc_proj::{AlaskaConformal, NewZealandMapGrid, SwissObliqueCylindrical, VanDerGrinten};
pub use oblique_mercator::{Laborde, ObliqueMercator};
pub use pseudocylindrical::{EckertIV, EckertVI, Mollweide, Robinson, Sinusoidal};
pub use stereographic::{ObliqueStereographic, PolarStereographic, Stereographic};
pub use transverse_mercator::{TransverseMercator, TransverseMercatorSouthOrientated, Utm};

/// Check that `(a, b)` are finite and wrap them in `Ok((a, b))`.
#[inline]
pub(super) fn ok_finite_2d(a: f64, b: f64) -> Result<(f64, f64), ProjError> {
    check_finite_2d(a, b)?;
    Ok((a, b))
}

/// Validate a strictly positive, finite projection scale constant.
#[inline]
pub(super) fn check_positive_scale(val: f64, proj_name: &'static str) -> Result<f64, ProjError> {
    if val.is_finite() && val > 0.0 {
        Ok(val)
    } else {
        Err(ProjError::InvalidParameter(format!(
            "{proj_name} scale constant is non-finite or underflowed"
        )))
    }
}

/// Forward and inverse 2D cartographic projection interface.
///
/// Angles are in radians (`lon_rad`, `lat_rad`) and projected coordinates are
/// in meters (`x`, `y`) with false easting/northing applied.
pub trait Projection {
    /// Project geodetic `(lon_rad, lat_rad)` in radians to `(x, y)` in meters.
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError>;

    /// Unproject `(x, y)` in meters back to geodetic `(lon_rad, lat_rad)` in radians.
    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError>;
}

/// Shared minimal complex arithmetic helper for conformal polynomial projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
    pub fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
    pub fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
    pub fn div(self, rhs: Self) -> Self {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        )
    }
    pub fn scale(self, factor: f64) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }
    pub fn abs_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn atan(self) -> Self {
        let iz = Self::new(-self.im, self.re);
        let num = Self::new(1.0 - iz.re, -iz.im);
        let den = Self::new(1.0 + iz.re, iz.im);
        let ratio = num.div(den);
        let ln_q = Self::new(ratio.re.hypot(ratio.im).ln(), ratio.im.atan2(ratio.re));
        Self::new(-0.5 * ln_q.im, 0.5 * ln_q.re)
    }
    pub fn tan(self) -> Self {
        let x2 = 2.0 * self.re;
        let y2 = 2.0 * self.im;
        let denom = x2.cos() + y2.cosh();
        Self::new(x2.sin() / denom, y2.sinh() / denom)
    }
}

/// `GeoTIFF` `ProjCoordTransGeoKey` (`CT_*`) numeric method codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum GeoTiffMethod {
    /// `CT_TransverseMercator` (`1`).
    TransverseMercator = 1,
    /// `CT_TransvMercator_Modified_Alaska` (`2`).
    TransvMercatorModifiedAlaska = 2,
    /// `CT_ObliqueMercator` / Hotine Variant A (`3`).
    ObliqueMercator = 3,
    /// `CT_ObliqueMercator_Laborde` (`4`).
    ObliqueMercatorLaborde = 4,
    /// `CT_ObliqueMercator_Rosenmund` / Swiss Oblique Cylindrical (`5`).
    ObliqueMercatorRosenmund = 5,
    /// `CT_ObliqueMercator_Spherical` (`6`).
    ObliqueMercatorSpherical = 6,
    /// `CT_Mercator` (`7`).
    Mercator = 7,
    /// `CT_LambertConfConic_2SP` (`8`).
    LambertConfConic2SP = 8,
    /// `CT_LambertConfConic_1SP` (`9`).
    LambertConfConic1SP = 9,
    /// `CT_LambertAzimEqualArea` (`10`).
    LambertAzimEqualArea = 10,
    /// `CT_AlbersEqualArea` (`11`).
    AlbersEqualArea = 11,
    /// `CT_AzimuthalEquidistant` (`12`).
    AzimuthalEquidistant = 12,
    /// `CT_EquidistantConic` (`13`).
    EquidistantConic = 13,
    /// `CT_Stereographic` (`14`).
    Stereographic = 14,
    /// `CT_PolarStereographic` (`15`).
    PolarStereographic = 15,
    /// `CT_ObliqueStereographic` (`16`).
    ObliqueStereographic = 16,
    /// `CT_Equirectangular` (`17`).
    Equirectangular = 17,
    /// `CT_CassiniSoldner` (`18`).
    CassiniSoldner = 18,
    /// `CT_Gnomonic` (`19`).
    Gnomonic = 19,
    /// `CT_MillerCylindrical` (`20`).
    MillerCylindrical = 20,
    /// `CT_Orthographic` (`21`).
    Orthographic = 21,
    /// `CT_Polyconic` (`22`).
    Polyconic = 22,
    /// `CT_Robinson` (`23`).
    Robinson = 23,
    /// `CT_Sinusoidal` (`24`).
    Sinusoidal = 24,
    /// `CT_VanDerGrinten` (`25`).
    VanDerGrinten = 25,
    /// `CT_NewZealandMapGrid` (`26`).
    NewZealandMapGrid = 26,
    /// `CT_TransvMercator_SouthOrientated` (`27`).
    TransvMercatorSouthOrientated = 27,
    /// `CT_CylindricalEqualArea` (`28`).
    CylindricalEqualArea = 28,
    /// `CT_HotineObliqueMercatorAzimuthCenter` / Hotine Variant B (`9815`).
    HotineObliqueMercatorAzimuthCenter = 9815,
}

impl GeoTiffMethod {
    /// Convert a numeric `GeoTIFF` `CT_*` code to [`GeoTiffMethod`].
    #[must_use]
    pub const fn from_code(code: u16) -> Option<Self> {
        match code {
            1 => Some(Self::TransverseMercator),
            2 => Some(Self::TransvMercatorModifiedAlaska),
            3 => Some(Self::ObliqueMercator),
            4 => Some(Self::ObliqueMercatorLaborde),
            5 => Some(Self::ObliqueMercatorRosenmund),
            6 => Some(Self::ObliqueMercatorSpherical),
            7 => Some(Self::Mercator),
            8 => Some(Self::LambertConfConic2SP),
            9 => Some(Self::LambertConfConic1SP),
            10 => Some(Self::LambertAzimEqualArea),
            11 => Some(Self::AlbersEqualArea),
            12 => Some(Self::AzimuthalEquidistant),
            13 => Some(Self::EquidistantConic),
            14 => Some(Self::Stereographic),
            15 => Some(Self::PolarStereographic),
            16 => Some(Self::ObliqueStereographic),
            17 => Some(Self::Equirectangular),
            18 => Some(Self::CassiniSoldner),
            19 => Some(Self::Gnomonic),
            20 => Some(Self::MillerCylindrical),
            21 => Some(Self::Orthographic),
            22 => Some(Self::Polyconic),
            23 => Some(Self::Robinson),
            24 => Some(Self::Sinusoidal),
            25 => Some(Self::VanDerGrinten),
            26 => Some(Self::NewZealandMapGrid),
            27 => Some(Self::TransvMercatorSouthOrientated),
            28 => Some(Self::CylindricalEqualArea),
            9815 => Some(Self::HotineObliqueMercatorAzimuthCenter),
            _ => None,
        }
    }

    /// Return the numeric `GeoTIFF` `CT_*` code.
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// Enum-dispatched wrapper holding any supported concrete cartographic projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectionSpec {
    /// Transverse Mercator (`etmerc` / Karney).
    TransverseMercator(TransverseMercator),
    /// Universal Transverse Mercator (`zones 1..=60`, North or South).
    Utm(Utm),
    /// Transverse Mercator South Orientated (`TMSO`).
    TransverseMercatorSouthOrientated(TransverseMercatorSouthOrientated),
    /// Modified Transverse Mercator / Alaska Conformal (`alsk`).
    AlaskaConformal(AlaskaConformal),
    /// Mercator (1SP or 2SP).
    Mercator(Mercator),
    /// Web Mercator / Pseudo-Mercator (`EPSG:3857`).
    WebMercator(WebMercator),
    /// Hotine Oblique Mercator (Variants A & B, two-point, spherical).
    ObliqueMercator(ObliqueMercator),
    /// Laborde Oblique Mercator (`Madagascar`).
    Laborde(Laborde),
    /// Swiss Oblique Cylindrical (`somerc` / Rosenmund).
    SwissObliqueCylindrical(SwissObliqueCylindrical),
    /// Lambert Conformal Conic (1SP, 2SP, and 2SP Belgium).
    LambertConformalConic(LambertConformalConic),
    /// Lambert Azimuthal Equal Area (`laea`).
    LambertAzimuthalEqualArea(LambertAzimuthalEqualArea),
    /// Albers Equal Area (`aea`).
    AlbersEqualArea(AlbersEqualArea),
    /// Cylindrical Equal Area (`cea`).
    CylindricalEqualArea(CylindricalEqualArea),
    /// General Stereographic (`stere`).
    Stereographic(Stereographic),
    /// Polar Stereographic (Variants A, B, and C).
    PolarStereographic(PolarStereographic),
    /// Oblique Stereographic Alternative / Roussilhe (`sterea`).
    ObliqueStereographic(ObliqueStereographic),
    /// Equirectangular / Equidistant Cylindrical (`eqc`).
    Equirectangular(Equirectangular),
    /// Cassini-Soldner (`cass`).
    CassiniSoldner(CassiniSoldner),
    /// American Polyconic (`poly`).
    Polyconic(Polyconic),
    /// Equidistant Conic (`eqdc`).
    EquidistantConic(EquidistantConic),
    /// Miller Cylindrical (`mill`).
    Miller(Miller),
    /// Azimuthal Equidistant (`aeqd`).
    AzimuthalEquidistant(AzimuthalEquidistant),
    /// Orthographic (`ortho`).
    Orthographic(Orthographic),
    /// Gnomonic (`gnom`).
    Gnomonic(Gnomonic),
    /// Sinusoidal (`sinu`).
    Sinusoidal(Sinusoidal),
    /// Robinson (`robin`).
    Robinson(Robinson),
    /// Mollweide (`moll`).
    Mollweide(Mollweide),
    /// Eckert IV (`eck4`).
    EckertIV(EckertIV),
    /// Eckert VI (`eck6`).
    EckertVI(EckertVI),
    /// New Zealand Map Grid (`nzmg`).
    NewZealandMapGrid(NewZealandMapGrid),
    /// Van der Grinten I (`vandg`).
    VanDerGrinten(VanDerGrinten),
}

impl ProjectionSpec {
    #[inline]
    pub(crate) fn forward_validated(
        &self,
        lon_rad: f64,
        phi: f64,
    ) -> Result<(f64, f64), ProjError> {
        match self {
            Self::TransverseMercator(p) => p.forward_validated(lon_rad, phi),
            Self::Utm(p) => p.forward_validated(lon_rad, phi),
            _ => self.forward_other(lon_rad, phi),
        }
    }

    #[inline(never)]
    fn forward_other(&self, lon_rad: f64, phi: f64) -> Result<(f64, f64), ProjError> {
        self.forward(lon_rad, phi)
    }
}

impl Projection for ProjectionSpec {
    #[inline]
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let (x, y) = match self {
            Self::TransverseMercator(p) => p.forward(lon_rad, lat_rad),
            Self::Utm(p) => p.forward(lon_rad, lat_rad),
            Self::TransverseMercatorSouthOrientated(p) => p.forward(lon_rad, lat_rad),
            Self::AlaskaConformal(p) => p.forward(lon_rad, lat_rad),
            Self::Mercator(p) => p.forward(lon_rad, lat_rad),
            Self::WebMercator(p) => p.forward(lon_rad, lat_rad),
            Self::ObliqueMercator(p) => p.forward(lon_rad, lat_rad),
            Self::Laborde(p) => p.forward(lon_rad, lat_rad),
            Self::SwissObliqueCylindrical(p) => p.forward(lon_rad, lat_rad),
            Self::LambertConformalConic(p) => p.forward(lon_rad, lat_rad),
            Self::LambertAzimuthalEqualArea(p) => p.forward(lon_rad, lat_rad),
            Self::AlbersEqualArea(p) => p.forward(lon_rad, lat_rad),
            Self::CylindricalEqualArea(p) => p.forward(lon_rad, lat_rad),
            Self::Stereographic(p) => p.forward(lon_rad, lat_rad),
            Self::PolarStereographic(p) => p.forward(lon_rad, lat_rad),
            Self::ObliqueStereographic(p) => p.forward(lon_rad, lat_rad),
            Self::Equirectangular(p) => p.forward(lon_rad, lat_rad),
            Self::CassiniSoldner(p) => p.forward(lon_rad, lat_rad),
            Self::Polyconic(p) => p.forward(lon_rad, lat_rad),
            Self::EquidistantConic(p) => p.forward(lon_rad, lat_rad),
            Self::Miller(p) => p.forward(lon_rad, lat_rad),
            Self::AzimuthalEquidistant(p) => p.forward(lon_rad, lat_rad),
            Self::Orthographic(p) => p.forward(lon_rad, lat_rad),
            Self::Gnomonic(p) => p.forward(lon_rad, lat_rad),
            Self::Sinusoidal(p) => p.forward(lon_rad, lat_rad),
            Self::Robinson(p) => p.forward(lon_rad, lat_rad),
            Self::Mollweide(p) => p.forward(lon_rad, lat_rad),
            Self::EckertIV(p) => p.forward(lon_rad, lat_rad),
            Self::EckertVI(p) => p.forward(lon_rad, lat_rad),
            Self::NewZealandMapGrid(p) => p.forward(lon_rad, lat_rad),
            Self::VanDerGrinten(p) => p.forward(lon_rad, lat_rad),
        }?;
        ok_finite_2d(x, y)
    }

    #[inline]
    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        let (lon, lat) = match self {
            Self::TransverseMercator(p) => p.inverse(x, y),
            Self::Utm(p) => p.inverse(x, y),
            Self::TransverseMercatorSouthOrientated(p) => p.inverse(x, y),
            Self::AlaskaConformal(p) => p.inverse(x, y),
            Self::Mercator(p) => p.inverse(x, y),
            Self::WebMercator(p) => p.inverse(x, y),
            Self::ObliqueMercator(p) => p.inverse(x, y),
            Self::Laborde(p) => p.inverse(x, y),
            Self::SwissObliqueCylindrical(p) => p.inverse(x, y),
            Self::LambertConformalConic(p) => p.inverse(x, y),
            Self::LambertAzimuthalEqualArea(p) => p.inverse(x, y),
            Self::AlbersEqualArea(p) => p.inverse(x, y),
            Self::CylindricalEqualArea(p) => p.inverse(x, y),
            Self::Stereographic(p) => p.inverse(x, y),
            Self::PolarStereographic(p) => p.inverse(x, y),
            Self::ObliqueStereographic(p) => p.inverse(x, y),
            Self::Equirectangular(p) => p.inverse(x, y),
            Self::CassiniSoldner(p) => p.inverse(x, y),
            Self::Polyconic(p) => p.inverse(x, y),
            Self::EquidistantConic(p) => p.inverse(x, y),
            Self::Miller(p) => p.inverse(x, y),
            Self::AzimuthalEquidistant(p) => p.inverse(x, y),
            Self::Orthographic(p) => p.inverse(x, y),
            Self::Gnomonic(p) => p.inverse(x, y),
            Self::Sinusoidal(p) => p.inverse(x, y),
            Self::Robinson(p) => p.inverse(x, y),
            Self::Mollweide(p) => p.inverse(x, y),
            Self::EckertIV(p) => p.inverse(x, y),
            Self::EckertVI(p) => p.inverse(x, y),
            Self::NewZealandMapGrid(p) => p.inverse(x, y),
            Self::VanDerGrinten(p) => p.inverse(x, y),
        }?;
        ok_finite_2d(lon, lat)
    }
}
