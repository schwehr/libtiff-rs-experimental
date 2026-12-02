// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `#[repr(C)]` Rust ABI mirror types, callback pointer definitions, layout
//! constants, compile-time size/alignment/offset assertions, and safe layout
//! descriptor / validation constructors matching `LibGeoTIFF` 1.7.4.

use core::ffi::{c_char, c_int, c_long, c_short, c_uint, c_ushort, c_void};
use core::fmt;
use core::marker::{PhantomData, PhantomPinned};
use core::mem::{align_of, offset_of, size_of};

const PTR_SIZE: usize = size_of::<*const ()>();
const PTR_ALIGN: usize = align_of::<*const ()>();
const INT_SIZE: usize = size_of::<c_int>();
const INT_ALIGN: usize = align_of::<c_int>();
const LONG_SIZE: usize = size_of::<c_long>();
const LONG_ALIGN: usize = align_of::<c_long>();
const SIZE_T_SIZE: usize = size_of::<usize>();
const SIZE_T_ALIGN: usize = align_of::<usize>();
const DOUBLE_SIZE: usize = size_of::<f64>();
const DOUBLE_ALIGN: usize = align_of::<f64>();

const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// `LibGeoTIFF` major version (`LIBGEOTIFF_MAJOR_VERSION = 1`).
pub const LIBGEOTIFF_MAJOR_VERSION: c_int = 1;
/// `LibGeoTIFF` minor version (`LIBGEOTIFF_MINOR_VERSION = 7`).
pub const LIBGEOTIFF_MINOR_VERSION: c_int = 7;
/// `LibGeoTIFF` patch version (`LIBGEOTIFF_PATCH_VERSION = 4`).
pub const LIBGEOTIFF_PATCH_VERSION: c_int = 4;
/// `LibGeoTIFF` revision version (`LIBGEOTIFF_REV_VERSION = 0`).
pub const LIBGEOTIFF_REV_VERSION: c_int = 0;
/// Encoded numeric library version (`LIBGEOTIFF_VERSION = 1740`).
pub const LIBGEOTIFF_VERSION: c_int = 1740;
/// Semantic version string (`LIBGEOTIFF_STRING_VERSION = "1.7.4"`).
pub const LIBGEOTIFF_STRING_VERSION: &str = "1.7.4";

/// Current `GeoKey` directory structure version (`GvCurrentVersion = 1`).
pub const GV_CURRENT_VERSION: u16 = 1;
/// Current `GeoKey` major revision (`GvCurrentRevision = 1`).
pub const GV_CURRENT_REVISION: u16 = 1;
/// Default `GeoKey` minor revision (`GvCurrentMinorRev = 0`).
pub const GV_CURRENT_MINOR_REV: u16 = 0;

/// `GeoTIFF` 1.0 specification version (`1`).
pub const GEOTIFF_SPEC_1_0_VERSION: u16 = 1;
/// `GeoTIFF` 1.0 key revision (`1`).
pub const GEOTIFF_SPEC_1_0_KEY_REVISION: u16 = 1;
/// `GeoTIFF` 1.0 minor revision (`0`).
pub const GEOTIFF_SPEC_1_0_MINOR_REVISION: u16 = 0;

/// OGC `GeoTIFF` 1.1 specification version (`1`).
pub const GEOTIFF_SPEC_1_1_VERSION: u16 = 1;
/// OGC `GeoTIFF` 1.1 key revision (`1`).
pub const GEOTIFF_SPEC_1_1_KEY_REVISION: u16 = 1;
/// OGC `GeoTIFF` 1.1 minor revision (`1`).
pub const GEOTIFF_SPEC_1_1_MINOR_REVISION: u16 = 1;

/// Universal `GeoKey` undefined sentinel (`KvUndefined = 0`).
pub const KV_UNDEFINED: u16 = 0;
/// Universal `GeoKey` user-defined sentinel (`KvUserDefined = 32767`).
pub const KV_USER_DEFINED: u16 = 32767;

/// Diagnostic callback warning level (`LIBGEOTIFF_WARNING = 0`).
pub const LIBGEOTIFF_WARNING: c_int = 0;
/// Diagnostic callback error level (`LIBGEOTIFF_ERROR = 1`).
pub const LIBGEOTIFF_ERROR: c_int = 1;

/// Largest addressable `GeoKey` index (`MAX_KEYINDEX = 65535`).
pub const MAX_KEYINDEX: c_int = 65535;
/// Maximum keys allowed in a `GTIF` directory (`MAX_KEYS = 100`).
pub const MAX_KEYS: usize = 100;
/// Maximum values allowed per `GeoKey` or param array (`MAX_VALUES = 1000`).
pub const MAX_VALUES: usize = 1000;
/// Number of projection parameter slots in `GTIFDefn` (`MAX_GTIF_PROJPARMS = 10`).
pub const MAX_GTIF_PROJPARMS: usize = 10;

/// Local inline storage location sentinel (`GTIFF_LOCAL = 0`).
pub const GTIFF_LOCAL: u16 = 0;

/// `ModelPixelScaleTag` (`TIFFTAG_GEOPIXELSCALE = 33550`).
pub const TIFFTAG_GEOPIXELSCALE: u16 = 33550;
/// Deprecated Intergraph matrix tag (`TIFFTAG_INTERGRAPH_MATRIX = 33920`).
pub const TIFFTAG_INTERGRAPH_MATRIX: u16 = 33920;
/// `ModelTiepointTag` (`TIFFTAG_GEOTIEPOINTS = 33922`).
pub const TIFFTAG_GEOTIEPOINTS: u16 = 33922;
/// `ModelTransformationTag` (`TIFFTAG_GEOTRANSMATRIX = 34264`).
pub const TIFFTAG_GEOTRANSMATRIX: u16 = 34264;
/// `GeoKeyDirectoryTag` (`TIFFTAG_GEOKEYDIRECTORY = 34735`).
pub const TIFFTAG_GEOKEYDIRECTORY: u16 = 34735;
/// `GeoDoubleParamsTag` (`TIFFTAG_GEODOUBLEPARAMS = 34736`).
pub const TIFFTAG_GEODOUBLEPARAMS: u16 = 34736;
/// `GeoAsciiParamsTag` (`TIFFTAG_GEOASCIIPARAMS = 34737`).
pub const TIFFTAG_GEOASCIIPARAMS: u16 = 34737;

/// Directory print flag for `GeoKeyDirectoryTag` (`TIFFPRINT_GEOKEYDIRECTORY`).
pub const TIFFPRINT_GEOKEYDIRECTORY: u32 = 0x8000_0000;
/// Directory print flag for `GeoDoubleParams` / `GeoAsciiParams` (`TIFFPRINT_GEOKEYPARAMS`).
pub const TIFFPRINT_GEOKEYPARAMS: u32 = 0x4000_0000;

/// `SimpleTags` short tag type (`STT_SHORT = 1`).
pub const STT_SHORT: c_int = 1;
/// `SimpleTags` double tag type (`STT_DOUBLE = 2`).
pub const STT_DOUBLE: c_int = 2;
/// `SimpleTags` ASCII tag type (`STT_ASCII = 3`).
pub const STT_ASCII: c_int = 3;

/// `MapSys_UTM_North` (`-9001`).
pub const MAPSYS_UTM_NORTH: c_int = -9001;
/// `MapSys_UTM_South` (`-9002`).
pub const MAPSYS_UTM_SOUTH: c_int = -9002;
/// `MapSys_State_Plane_27` (`-9003`).
pub const MAPSYS_STATE_PLANE_27: c_int = -9003;
/// `MapSys_State_Plane_83` (`-9004`).
pub const MAPSYS_STATE_PLANE_83: c_int = -9004;

/// `CPLE_AppDefined` (`1`).
pub const CPLE_APP_DEFINED: c_int = 1;
/// `CPLE_OutOfMemory` (`2`).
pub const CPLE_OUT_OF_MEMORY: c_int = 2;
/// `CPLE_FileIO` (`3`).
pub const CPLE_FILE_IO: c_int = 3;
/// `CPLE_OpenFailed` (`4`).
pub const CPLE_OPEN_FAILED: c_int = 4;
/// `CPLE_IllegalArg` (`5`).
pub const CPLE_ILLEGAL_ARG: c_int = 5;
/// `CPLE_NotSupported` (`6`).
pub const CPLE_NOT_SUPPORTED: c_int = 6;
/// `CPLE_AssertionFailed` (`7`).
pub const CPLE_ASSERTION_FAILED: c_int = 7;
/// `CPLE_NoWriteAccess` (`8`).
pub const CPLE_NO_WRITE_ACCESS: c_int = 8;

/// TIFF tag ID alias (`tifftag_t`).
pub type TiffTagT = c_ushort;
/// `GeoTIFF` code alias (`geocode_t`).
pub type GeoCodeT = c_ushort;
/// Double parameter alias (`dblparam_t`).
pub type DblParamT = f64;
/// 16-bit parameter/info alias (`pinfo_t`).
pub type PinfoT = c_ushort;
/// Untyped data pointer (`gdata_t`).
pub type GdataT = *mut c_void;
/// Signed allocation/buffer size matching `<tiffio.h>` `tsize_t` (`gsize_t`).
pub type GsizeT = isize;
/// Opaque `SimpleTags` alias (`STIFF`).
pub type StiffHandle = *mut c_void;

/// Byte-size lookup table matching exported `LibGeoTIFF` `_gtiff_size[12]`.
pub const GTIFF_SIZE: [GsizeT; 12] = [0, 1, 2, 4, 8, 1, 4, 8, 1, 2, 4, 1];

/// Opaque C `TIFF` (`tiff_t`) handle marker.
#[repr(C)]
pub struct Tiff {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque C `PJ_CONTEXT` (`struct pj_ctx`) handle marker.
#[repr(C)]
pub struct PjContext {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque C `FILE` handle marker.
#[repr(C)]
pub struct CFile {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// `GTErrorCallback` diagnostic callback pointer.
pub type GtErrorCallback =
    Option<unsafe extern "C" fn(gtif: *mut Gtiff, level: c_int, fmt: *const c_char, ...)>;
/// `GTIFPrintMethod` callback pointer.
pub type GtifPrintMethod =
    Option<unsafe extern "C" fn(string: *mut c_char, aux: *mut c_void) -> c_int>;
/// `GTIFReadMethod` callback pointer.
pub type GtifReadMethod =
    Option<unsafe extern "C" fn(string: *mut c_char, aux: *mut c_void) -> c_int>;
/// `GTGetFunction` tag getter vtable callback.
pub type GtGetFunction = Option<
    unsafe extern "C" fn(
        tif: *mut Tiff,
        tag: PinfoT,
        count: *mut c_int,
        value: *mut c_void,
    ) -> c_int,
>;
/// `GTSetFunction` tag setter vtable callback.
pub type GtSetFunction = Option<
    unsafe extern "C" fn(tif: *mut Tiff, tag: PinfoT, count: c_int, value: *mut c_void) -> c_int,
>;
/// `GTTypeFunction` tag type query vtable callback.
pub type GtTypeFunction = Option<unsafe extern "C" fn(tif: *mut Tiff, tag: PinfoT) -> TagTypeRaw>;
/// `gtCPLSetErrorHandler` callback signature.
pub type CplErrorHandler =
    Option<unsafe extern "C" fn(err_class: CplErr, err_no: c_int, msg: *const c_char)>;
/// `gtSetCSVFilenameHook` callback signature.
pub type CsvFilenameHook = Option<unsafe extern "C" fn(psz_input: *const c_char) -> *const c_char>;

/// Overall struct size and alignment descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbiLayoutDescriptor {
    /// Total `size_of::<T>()` in bytes.
    pub size: usize,
    /// Minimum `align_of::<T>()` in bytes.
    pub align: usize,
}

/// Single struct field layout descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbiFieldDescriptor {
    /// C field identifier.
    pub name: &'static str,
    /// Byte offset from start of struct (`offset_of!`).
    pub offset: usize,
    /// Byte width of the field on the current target.
    pub size: usize,
}

/// Errors returned by `#[repr(C)]` validation constructors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiValidationError {
    /// Unrecognized `CPLErr` code.
    InvalidCplErr(c_uint),
    /// Unrecognized `tagtype_t` code (`1..=11`).
    InvalidTagType(c_uint),
    /// Unrecognized `SimpleTags` type (`1..=3`).
    InvalidSimpleTagType(c_int),
    /// Unrecognized `modeltype_t` value (`1..=3`).
    InvalidModelType(c_uint),
    /// Unrecognized `rastertype_t` value (`1..=2`).
    InvalidRasterType(c_uint),
    /// Unrecognized `MapSys` code.
    InvalidMapSys(c_int),
    /// Invalid `GeoKeyDirectory` version (`!= 1`).
    UnsupportedVersion(u16),
    /// Invalid `gt_num_keys` or `hdr_num_keys` (`> MAX_KEYS`).
    TooManyKeys(usize),
    /// Invalid `GeoKey` count or `nParms`.
    InvalidCount(c_long),
    /// Invalid `SimpleTags` or `KeyInfo` tag/key ID.
    InvalidIdentifier(c_int),
    /// Null pointer in a required C ABI slot.
    NullPointer(&'static str),
}

impl fmt::Display for AbiValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCplErr(v) => write!(f, "invalid CPLErr value {v}"),
            Self::InvalidTagType(v) => write!(f, "invalid tagtype_t value {v}"),
            Self::InvalidSimpleTagType(v) => write!(f, "invalid STT_* tag type {v}"),
            Self::InvalidModelType(v) => write!(f, "invalid modeltype_t value {v}"),
            Self::InvalidRasterType(v) => write!(f, "invalid rastertype_t value {v}"),
            Self::InvalidMapSys(v) => write!(f, "invalid MapSys value {v}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GeoTIFF version {v}"),
            Self::TooManyKeys(n) => write!(f, "key count {n} exceeds MAX_KEYS ({MAX_KEYS})"),
            Self::InvalidCount(n) => write!(f, "invalid negative or out-of-range count {n}"),
            Self::InvalidIdentifier(id) => write!(f, "invalid identifier {id}"),
            Self::NullPointer(field) => write!(f, "required pointer `{field}` is null"),
        }
    }
}

impl std::error::Error for AbiValidationError {}

/// C `CPLErr` enum mirror (`0..=4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CplErr {
    /// `CE_None = 0`.
    None = 0,
    /// `CE_Log = 1`.
    Log = 1,
    /// `CE_Warning = 2`.
    Warning = 2,
    /// `CE_Failure = 3`.
    Failure = 3,
    /// `CE_Fatal = 4`.
    Fatal = 4,
}

impl CplErr {
    /// Decodes a raw C `CPLErr` integer.
    pub const fn from_raw(raw: c_uint) -> Result<Self, AbiValidationError> {
        match raw {
            0 => Ok(Self::None),
            1 => Ok(Self::Log),
            2 => Ok(Self::Warning),
            3 => Ok(Self::Failure),
            4 => Ok(Self::Fatal),
            _ => Err(AbiValidationError::InvalidCplErr(raw)),
        }
    }

    /// Returns the raw C enum discriminant.
    #[must_use]
    pub const fn as_raw(self) -> c_uint {
        self as c_uint
    }
}

/// C `tagtype_t` enum mirror (`1..=11`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TagType {
    /// `TYPE_BYTE = 1`.
    Byte = 1,
    /// `TYPE_SHORT = 2`.
    Short = 2,
    /// `TYPE_LONG = 3`.
    Long = 3,
    /// `TYPE_RATIONAL = 4`.
    Rational = 4,
    /// `TYPE_ASCII = 5`.
    Ascii = 5,
    /// `TYPE_FLOAT = 6`.
    Float = 6,
    /// `TYPE_DOUBLE = 7`.
    Double = 7,
    /// `TYPE_SBYTE = 8`.
    SByte = 8,
    /// `TYPE_SSHORT = 9`.
    SShort = 9,
    /// `TYPE_SLONG = 10`.
    SLong = 10,
    /// `TYPE_UNKNOWN = 11`.
    Unknown = 11,
}

impl TagType {
    /// Decodes a raw C `tagtype_t` integer.
    pub const fn from_raw(raw: c_uint) -> Result<Self, AbiValidationError> {
        match raw {
            1 => Ok(Self::Byte),
            2 => Ok(Self::Short),
            3 => Ok(Self::Long),
            4 => Ok(Self::Rational),
            5 => Ok(Self::Ascii),
            6 => Ok(Self::Float),
            7 => Ok(Self::Double),
            8 => Ok(Self::SByte),
            9 => Ok(Self::SShort),
            10 => Ok(Self::SLong),
            11 => Ok(Self::Unknown),
            _ => Err(AbiValidationError::InvalidTagType(raw)),
        }
    }

    /// Returns the raw C enum discriminant.
    #[must_use]
    pub const fn as_raw(self) -> c_uint {
        self as c_uint
    }

    /// Returns the element byte width matching `_gtiff_size[tag_type]`.
    #[must_use]
    pub const fn element_size(self) -> GsizeT {
        GTIFF_SIZE[self as usize]
    }
}

/// Returns `_gtiff_size[index]` when `index < 12`, or `None` if out of bounds.
#[must_use]
pub const fn gtiff_size_at(index: usize) -> Option<GsizeT> {
    if index < GTIFF_SIZE.len() {
        Some(GTIFF_SIZE[index])
    } else {
        None
    }
}

/// FFI-safe `tagtype_t` integer wrapper preventing discriminant UB in C structs.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TagTypeRaw(pub c_uint);

impl TagTypeRaw {
    /// Wraps a validated [`TagType`].
    #[must_use]
    pub const fn from_type(tt: TagType) -> Self {
        Self(tt.as_raw())
    }

    /// Validates and converts into [`TagType`].
    pub const fn try_into_type(self) -> Result<TagType, AbiValidationError> {
        TagType::from_raw(self.0)
    }
}

impl From<TagType> for TagTypeRaw {
    fn from(value: TagType) -> Self {
        Self::from_type(value)
    }
}

/// C `gtiff_flags` enum mirror (`FLAG_FILE_OPEN = 1`, `FLAG_FILE_MODIFIED = 2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GtiffFlags {
    /// `FLAG_FILE_OPEN = 1`.
    FileOpen = 1,
    /// `FLAG_FILE_MODIFIED = 2`.
    FileModified = 2,
}

impl GtiffFlags {
    /// Returns the numeric flag bit.
    #[must_use]
    pub const fn bit(self) -> c_int {
        self as c_int
    }
}

/// FFI-safe `geokey_t` (`unsigned int` C enum) wrapper carrying all `GeoTIFF` 1.0 and 1.1 key IDs.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GeoKeyId(pub c_uint);

impl GeoKeyId {
    /// `BaseGeoKey = 1024`.
    pub const BASE_GEO_KEY: Self = Self(1024);
    /// `GTModelTypeGeoKey = 1024`.
    pub const GT_MODEL_TYPE: Self = Self(1024);
    /// `GTRasterTypeGeoKey = 1025`.
    pub const GT_RASTER_TYPE: Self = Self(1025);
    /// `GTCitationGeoKey = 1026`.
    pub const GT_CITATION: Self = Self(1026);
    /// `GeographicTypeGeoKey` / `GeodeticCRSGeoKey = 2048`.
    pub const GEOGRAPHIC_TYPE: Self = Self(2048);
    /// `GeogCitationGeoKey` / `GeodeticCitationGeoKey = 2049`.
    pub const GEOG_CITATION: Self = Self(2049);
    /// `GeogGeodeticDatumGeoKey` / `GeodeticDatumGeoKey = 2050`.
    pub const GEOG_GEODETIC_DATUM: Self = Self(2050);
    /// `GeogPrimeMeridianGeoKey` / `PrimeMeridianGeoKey = 2051`.
    pub const GEOG_PRIME_MERIDIAN: Self = Self(2051);
    /// `GeogLinearUnitsGeoKey = 2052`.
    pub const GEOG_LINEAR_UNITS: Self = Self(2052);
    /// `GeogLinearUnitSizeGeoKey = 2053`.
    pub const GEOG_LINEAR_UNIT_SIZE: Self = Self(2053);
    /// `GeogAngularUnitsGeoKey = 2054`.
    pub const GEOG_ANGULAR_UNITS: Self = Self(2054);
    /// `GeogAngularUnitSizeGeoKey = 2055`.
    pub const GEOG_ANGULAR_UNIT_SIZE: Self = Self(2055);
    /// `GeogEllipsoidGeoKey` / `EllipsoidGeoKey = 2056`.
    pub const GEOG_ELLIPSOID: Self = Self(2056);
    /// `GeogSemiMajorAxisGeoKey` / `EllipsoidSemiMajorAxisGeoKey = 2057`.
    pub const GEOG_SEMI_MAJOR_AXIS: Self = Self(2057);
    /// `GeogSemiMinorAxisGeoKey` / `EllipsoidSemiMinorAxisGeoKey = 2058`.
    pub const GEOG_SEMI_MINOR_AXIS: Self = Self(2058);
    /// `GeogInvFlatteningGeoKey` / `EllipsoidInvFlatteningGeoKey = 2059`.
    pub const GEOG_INV_FLATTENING: Self = Self(2059);
    /// `GeogAzimuthUnitsGeoKey = 2060`.
    pub const GEOG_AZIMUTH_UNITS: Self = Self(2060);
    /// `GeogPrimeMeridianLongGeoKey` / `PrimeMeridianLongitudeGeoKey = 2061`.
    pub const GEOG_PRIME_MERIDIAN_LONG: Self = Self(2061);
    /// `GeogTOWGS84GeoKey = 2062`.
    pub const GEOG_TOWGS84: Self = Self(2062);
    /// `ProjectedCSTypeGeoKey` / `ProjectedCRSGeoKey = 3072`.
    pub const PROJECTED_CS_TYPE: Self = Self(3072);
    /// `PCSCitationGeoKey` / `ProjectedCitationGeoKey = 3073`.
    pub const PCS_CITATION: Self = Self(3073);
    /// `ProjectionGeoKey = 3074`.
    pub const PROJECTION: Self = Self(3074);
    /// `ProjCoordTransGeoKey` / `ProjMethodGeoKey = 3075`.
    pub const PROJ_COORD_TRANS: Self = Self(3075);
    /// `ProjLinearUnitsGeoKey = 3076`.
    pub const PROJ_LINEAR_UNITS: Self = Self(3076);
    /// `ProjLinearUnitSizeGeoKey = 3077`.
    pub const PROJ_LINEAR_UNIT_SIZE: Self = Self(3077);
    /// `ProjStdParallel1GeoKey` / `ProjStdParallelGeoKey = 3078`.
    pub const PROJ_STD_PARALLEL1: Self = Self(3078);
    /// `ProjStdParallel2GeoKey = 3079`.
    pub const PROJ_STD_PARALLEL2: Self = Self(3079);
    /// `ProjNatOriginLongGeoKey` / `ProjOriginLongGeoKey = 3080`.
    pub const PROJ_NAT_ORIGIN_LONG: Self = Self(3080);
    /// `ProjNatOriginLatGeoKey` / `ProjOriginLatGeoKey = 3081`.
    pub const PROJ_NAT_ORIGIN_LAT: Self = Self(3081);
    /// `ProjFalseEastingGeoKey = 3082`.
    pub const PROJ_FALSE_EASTING: Self = Self(3082);
    /// `ProjFalseNorthingGeoKey = 3083`.
    pub const PROJ_FALSE_NORTHING: Self = Self(3083);
    /// `ProjFalseOriginLongGeoKey = 3084`.
    pub const PROJ_FALSE_ORIGIN_LONG: Self = Self(3084);
    /// `ProjFalseOriginLatGeoKey = 3085`.
    pub const PROJ_FALSE_ORIGIN_LAT: Self = Self(3085);
    /// `ProjFalseOriginEastingGeoKey = 3086`.
    pub const PROJ_FALSE_ORIGIN_EASTING: Self = Self(3086);
    /// `ProjFalseOriginNorthingGeoKey = 3087`.
    pub const PROJ_FALSE_ORIGIN_NORTHING: Self = Self(3087);
    /// `ProjCenterLongGeoKey = 3088`.
    pub const PROJ_CENTER_LONG: Self = Self(3088);
    /// `ProjCenterLatGeoKey = 3089`.
    pub const PROJ_CENTER_LAT: Self = Self(3089);
    /// `ProjCenterEastingGeoKey = 3090`.
    pub const PROJ_CENTER_EASTING: Self = Self(3090);
    /// `ProjCenterNorthingGeoKey = 3091`.
    pub const PROJ_CENTER_NORTHING: Self = Self(3091);
    /// `ProjScaleAtNatOriginGeoKey` / `ProjScaleAtOriginGeoKey = 3092`.
    pub const PROJ_SCALE_AT_NAT_ORIGIN: Self = Self(3092);
    /// `ProjScaleAtCenterGeoKey = 3093`.
    pub const PROJ_SCALE_AT_CENTER: Self = Self(3093);
    /// `ProjAzimuthAngleGeoKey = 3094`.
    pub const PROJ_AZIMUTH_ANGLE: Self = Self(3094);
    /// `ProjStraightVertPoleLongGeoKey = 3095`.
    pub const PROJ_STRAIGHT_VERT_POLE_LONG: Self = Self(3095);
    /// `ProjRectifiedGridAngleGeoKey = 3096`.
    pub const PROJ_RECTIFIED_GRID_ANGLE: Self = Self(3096);
    /// `VerticalCSTypeGeoKey` / `VerticalGeoKey = 4096`.
    pub const VERTICAL_CS_TYPE: Self = Self(4096);
    /// `VerticalCitationGeoKey = 4097`.
    pub const VERTICAL_CITATION: Self = Self(4097);
    /// `VerticalDatumGeoKey = 4098`.
    pub const VERTICAL_DATUM: Self = Self(4098);
    /// `VerticalUnitsGeoKey = 4099`.
    pub const VERTICAL_UNITS: Self = Self(4099);
    /// `CoordinateEpochGeoKey = 5120`.
    pub const COORDINATE_EPOCH: Self = Self(5120);
    /// `ReservedEndGeoKey = 32767`.
    pub const RESERVED_END_GEO_KEY: Self = Self(32767);
    /// `PrivateBaseGeoKey = 32768`.
    pub const PRIVATE_BASE_GEO_KEY: Self = Self(32768);
    /// `PrivateEndGeoKey` / `EndGeoKey = 65535`.
    pub const END_GEO_KEY: Self = Self(65535);

    /// Wraps a raw `geokey_t` integer.
    #[must_use]
    pub const fn from_raw(raw: c_uint) -> Self {
        Self(raw)
    }

    /// Returns the raw `geokey_t` integer.
    #[must_use]
    pub const fn as_raw(self) -> c_uint {
        self.0
    }

    /// Returns `true` for standard/reserved range `1024..=32767`.
    #[must_use]
    pub const fn is_reserved_standard(self) -> bool {
        self.0 >= Self::BASE_GEO_KEY.0 && self.0 <= Self::RESERVED_END_GEO_KEY.0
    }

    /// Returns `true` for private-use range `32768..=65535`.
    #[must_use]
    pub const fn is_private(self) -> bool {
        self.0 >= Self::PRIVATE_BASE_GEO_KEY.0 && self.0 <= Self::END_GEO_KEY.0
    }
}

/// `SimpleTags` type discriminants (`STT_SHORT`, `STT_DOUBLE`, `STT_ASCII`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimpleTagType {
    /// `STT_SHORT = 1`.
    Short = 1,
    /// `STT_DOUBLE = 2`.
    Double = 2,
    /// `STT_ASCII = 3`.
    Ascii = 3,
}

impl SimpleTagType {
    /// Decodes a raw `STT_*` integer code.
    pub const fn from_raw(raw: c_int) -> Result<Self, AbiValidationError> {
        match raw {
            1 => Ok(Self::Short),
            2 => Ok(Self::Double),
            3 => Ok(Self::Ascii),
            _ => Err(AbiValidationError::InvalidSimpleTagType(raw)),
        }
    }

    /// Returns the raw `c_int` discriminant.
    #[must_use]
    pub const fn as_raw(self) -> c_int {
        self as c_int
    }
}

/// C `modeltype_t` enum mirror (`1..=3`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelType {
    /// `ModelTypeProjected` (`1`).
    Projected = 1,
    /// `ModelTypeGeographic` (`2`).
    Geographic = 2,
    /// `ModelTypeGeocentric` (`3`).
    Geocentric = 3,
}

impl ModelType {
    /// Decodes a raw `modeltype_t` value.
    pub const fn from_raw(raw: c_uint) -> Result<Self, AbiValidationError> {
        match raw {
            1 => Ok(Self::Projected),
            2 => Ok(Self::Geographic),
            3 => Ok(Self::Geocentric),
            _ => Err(AbiValidationError::InvalidModelType(raw)),
        }
    }

    /// Returns the raw `c_uint` discriminant.
    #[must_use]
    pub const fn as_raw(self) -> c_uint {
        self as c_uint
    }
}

/// C `rastertype_t` enum mirror (`1..=2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RasterType {
    /// `RasterPixelIsArea` (`1`).
    PixelIsArea = 1,
    /// `RasterPixelIsPoint` (`2`).
    PixelIsPoint = 2,
}

impl RasterType {
    /// Decodes a raw `rastertype_t` value.
    pub const fn from_raw(raw: c_uint) -> Result<Self, AbiValidationError> {
        match raw {
            1 => Ok(Self::PixelIsArea),
            2 => Ok(Self::PixelIsPoint),
            _ => Err(AbiValidationError::InvalidRasterType(raw)),
        }
    }

    /// Returns the raw `c_uint` discriminant.
    #[must_use]
    pub const fn as_raw(self) -> c_uint {
        self as c_uint
    }
}

/// Normalized map projection system classification (`MapSys_*` in `geo_normalize.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapSys {
    /// `MapSys_UTM_North` (`-9001`).
    UtmNorth = -9001,
    /// `MapSys_UTM_South` (`-9002`).
    UtmSouth = -9002,
    /// `MapSys_State_Plane_27` (`-9003`).
    StatePlane27 = -9003,
    /// `MapSys_State_Plane_83` (`-9004`).
    StatePlane83 = -9004,
}

impl MapSys {
    /// Decodes a raw `MapSys_*` code.
    pub const fn from_raw(raw: c_int) -> Result<Self, AbiValidationError> {
        match raw {
            -9001 => Ok(Self::UtmNorth),
            -9002 => Ok(Self::UtmSouth),
            -9003 => Ok(Self::StatePlane27),
            -9004 => Ok(Self::StatePlane83),
            _ => Err(AbiValidationError::InvalidMapSys(raw)),
        }
    }

    /// Returns the raw `c_int` value.
    #[must_use]
    pub const fn as_raw(self) -> c_int {
        self as c_int
    }
}

/// C `TIFFMethod` / `struct _TIFFMethod` / `TIFFMethod_t` vtable.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TiffMethod {
    /// `GTGetFunction get`.
    pub get: GtGetFunction,
    /// `GTSetFunction set`.
    pub set: GtSetFunction,
    /// `GTTypeFunction type`.
    pub tag_type: GtTypeFunction,
}

impl TiffMethod {
    /// Byte offset of `get`.
    pub const OFFSET_GET: usize = offset_of!(Self, get);
    /// Byte offset of `set`.
    pub const OFFSET_SET: usize = offset_of!(Self, set);
    /// Byte offset of `type`.
    pub const OFFSET_TYPE: usize = offset_of!(Self, tag_type);

    /// Returns layout size and alignment for [`TiffMethod`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`TiffMethod`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 3] {
        [
            AbiFieldDescriptor {
                name: "get",
                offset: Self::OFFSET_GET,
                size: size_of::<GtGetFunction>(),
            },
            AbiFieldDescriptor {
                name: "set",
                offset: Self::OFFSET_SET,
                size: size_of::<GtSetFunction>(),
            },
            AbiFieldDescriptor {
                name: "type",
                offset: Self::OFFSET_TYPE,
                size: size_of::<GtTypeFunction>(),
            },
        ]
    }

    /// Constructs a [`TiffMethod`] requiring all three callbacks to be present.
    pub fn new_validated(
        get: GtGetFunction,
        set: GtSetFunction,
        tag_type: GtTypeFunction,
    ) -> Result<Self, AbiValidationError> {
        if get.is_none() {
            return Err(AbiValidationError::NullPointer("get"));
        }
        if set.is_none() {
            return Err(AbiValidationError::NullPointer("set"));
        }
        if tag_type.is_none() {
            return Err(AbiValidationError::NullPointer("type"));
        }
        Ok(Self { get, set, tag_type })
    }
}

/// C `struct GeoKey` (`geo_keyp.h`).
///
/// Note on `LP64` vs `Windows LLP64`: `gk_count` has C type `long` (`8` bytes on
/// `LP64`, `4` bytes on Windows `LLP64` and 32-bit `ILP32`), so `sizeof(GeoKey)`
/// is `40` on `LP64`, `32` on `LLP64`, and `20` on `ILP32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeoKey {
    /// `int gk_key`.
    pub gk_key: c_int,
    /// `size_t gk_size`.
    pub gk_size: usize,
    /// `tagtype_t gk_type`.
    pub gk_type: TagTypeRaw,
    /// `long gk_count`.
    pub gk_count: c_long,
    /// `char *gk_data`.
    pub gk_data: *mut c_char,
}

impl GeoKey {
    /// Byte offset of `gk_key`.
    pub const OFFSET_GK_KEY: usize = offset_of!(Self, gk_key);
    /// Byte offset of `gk_size`.
    pub const OFFSET_GK_SIZE: usize = offset_of!(Self, gk_size);
    /// Byte offset of `gk_type`.
    pub const OFFSET_GK_TYPE: usize = offset_of!(Self, gk_type);
    /// Byte offset of `gk_count`.
    pub const OFFSET_GK_COUNT: usize = offset_of!(Self, gk_count);
    /// Byte offset of `gk_data`.
    pub const OFFSET_GK_DATA: usize = offset_of!(Self, gk_data);

    /// Computes exact `(size, align, offset_gk_count, offset_gk_data)` for arbitrary ABI widths.
    #[must_use]
    pub const fn expected_layout_for_abi(
        int_size: usize,
        size_t_size: usize,
        long_size: usize,
        ptr_size: usize,
    ) -> (usize, usize, usize, usize) {
        let off_size = align_up(int_size, size_t_size);
        let off_type = off_size + size_t_size;
        let off_count = align_up(off_type + int_size, long_size);
        let off_data = align_up(off_count + long_size, ptr_size);
        let max_align = if ptr_size > long_size {
            if ptr_size > size_t_size {
                ptr_size
            } else {
                size_t_size
            }
        } else if long_size > size_t_size {
            long_size
        } else {
            size_t_size
        };
        let total = align_up(off_data + ptr_size, max_align);
        (total, max_align, off_count, off_data)
    }

    /// Returns layout size and alignment for [`GeoKey`] on the current target.
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`GeoKey`] on the current target.
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 5] {
        [
            AbiFieldDescriptor {
                name: "gk_key",
                offset: Self::OFFSET_GK_KEY,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "gk_size",
                offset: Self::OFFSET_GK_SIZE,
                size: size_of::<usize>(),
            },
            AbiFieldDescriptor {
                name: "gk_type",
                offset: Self::OFFSET_GK_TYPE,
                size: size_of::<TagTypeRaw>(),
            },
            AbiFieldDescriptor {
                name: "gk_count",
                offset: Self::OFFSET_GK_COUNT,
                size: size_of::<c_long>(),
            },
            AbiFieldDescriptor {
                name: "gk_data",
                offset: Self::OFFSET_GK_DATA,
                size: size_of::<*mut c_char>(),
            },
        ]
    }

    /// Constructs and validates a [`GeoKey`] entry.
    pub fn new_validated(
        gk_key: c_int,
        gk_type: TagType,
        gk_count: c_long,
        gk_data: *mut c_char,
    ) -> Result<Self, AbiValidationError> {
        if !(0..=MAX_KEYINDEX).contains(&gk_key) {
            return Err(AbiValidationError::InvalidIdentifier(gk_key));
        }
        if gk_count <= 0 {
            return Err(AbiValidationError::InvalidCount(gk_count));
        }
        if gk_data.is_null() {
            return Err(AbiValidationError::NullPointer("gk_data"));
        }
        Ok(Self {
            gk_key,
            gk_size: usize::try_from(gk_type.element_size()).unwrap_or(0),
            gk_type: TagTypeRaw::from_type(gk_type),
            gk_count,
            gk_data,
        })
    }
}

/// C `struct KeyEntry` (`8` bytes, align `2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyEntry {
    /// `pinfo_t ent_key`.
    pub ent_key: PinfoT,
    /// `pinfo_t ent_location`.
    pub ent_location: PinfoT,
    /// `pinfo_t ent_count`.
    pub ent_count: PinfoT,
    /// `pinfo_t ent_val_offset`.
    pub ent_val_offset: PinfoT,
}

impl KeyEntry {
    /// Byte offset of `ent_key`.
    pub const OFFSET_ENT_KEY: usize = offset_of!(Self, ent_key);
    /// Byte offset of `ent_location`.
    pub const OFFSET_ENT_LOCATION: usize = offset_of!(Self, ent_location);
    /// Byte offset of `ent_count`.
    pub const OFFSET_ENT_COUNT: usize = offset_of!(Self, ent_count);
    /// Byte offset of `ent_val_offset`.
    pub const OFFSET_ENT_VAL_OFFSET: usize = offset_of!(Self, ent_val_offset);

    /// Returns layout size and alignment for [`KeyEntry`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`KeyEntry`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 4] {
        [
            AbiFieldDescriptor {
                name: "ent_key",
                offset: Self::OFFSET_ENT_KEY,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "ent_location",
                offset: Self::OFFSET_ENT_LOCATION,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "ent_count",
                offset: Self::OFFSET_ENT_COUNT,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "ent_val_offset",
                offset: Self::OFFSET_ENT_VAL_OFFSET,
                size: size_of::<PinfoT>(),
            },
        ]
    }
}

/// C `struct KeyHeader` (`8` bytes, align `2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyHeader {
    /// `pinfo_t hdr_version`.
    pub hdr_version: PinfoT,
    /// `pinfo_t hdr_rev_major`.
    pub hdr_rev_major: PinfoT,
    /// `pinfo_t hdr_rev_minor`.
    pub hdr_rev_minor: PinfoT,
    /// `pinfo_t hdr_num_keys`.
    pub hdr_num_keys: PinfoT,
}

impl KeyHeader {
    /// Byte offset of `hdr_version`.
    pub const OFFSET_HDR_VERSION: usize = offset_of!(Self, hdr_version);
    /// Byte offset of `hdr_rev_major`.
    pub const OFFSET_HDR_REV_MAJOR: usize = offset_of!(Self, hdr_rev_major);
    /// Byte offset of `hdr_rev_minor`.
    pub const OFFSET_HDR_REV_MINOR: usize = offset_of!(Self, hdr_rev_minor);
    /// Byte offset of `hdr_num_keys`.
    pub const OFFSET_HDR_NUM_KEYS: usize = offset_of!(Self, hdr_num_keys);

    /// Returns layout size and alignment for [`KeyHeader`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`KeyHeader`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 4] {
        [
            AbiFieldDescriptor {
                name: "hdr_version",
                offset: Self::OFFSET_HDR_VERSION,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "hdr_rev_major",
                offset: Self::OFFSET_HDR_REV_MAJOR,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "hdr_rev_minor",
                offset: Self::OFFSET_HDR_REV_MINOR,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "hdr_num_keys",
                offset: Self::OFFSET_HDR_NUM_KEYS,
                size: size_of::<PinfoT>(),
            },
        ]
    }

    /// Constructs and validates a [`KeyHeader`].
    pub const fn new_validated(
        hdr_version: PinfoT,
        hdr_rev_major: PinfoT,
        hdr_rev_minor: PinfoT,
        hdr_num_keys: PinfoT,
    ) -> Result<Self, AbiValidationError> {
        if hdr_version != GV_CURRENT_VERSION {
            return Err(AbiValidationError::UnsupportedVersion(hdr_version));
        }
        if (hdr_num_keys as usize) > MAX_KEYS {
            return Err(AbiValidationError::TooManyKeys(hdr_num_keys as usize));
        }
        Ok(Self {
            hdr_version,
            hdr_rev_major,
            hdr_rev_minor,
            hdr_num_keys,
        })
    }
}

/// C `struct TempKeyData` (`geo_keyp.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TempKeyData {
    /// `char *tk_asciiParams`.
    pub tk_ascii_params: *mut c_char,
    /// `int tk_asciiParamsLength`.
    pub tk_ascii_params_length: c_int,
    /// `int tk_asciiParamsOffset`.
    pub tk_ascii_params_offset: c_int,
}

impl TempKeyData {
    /// Byte offset of `tk_asciiParams`.
    pub const OFFSET_TK_ASCII_PARAMS: usize = offset_of!(Self, tk_ascii_params);
    /// Byte offset of `tk_asciiParamsLength`.
    pub const OFFSET_TK_ASCII_PARAMS_LENGTH: usize = offset_of!(Self, tk_ascii_params_length);
    /// Byte offset of `tk_asciiParamsOffset`.
    pub const OFFSET_TK_ASCII_PARAMS_OFFSET: usize = offset_of!(Self, tk_ascii_params_offset);

    /// Returns layout size and alignment for [`TempKeyData`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`TempKeyData`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 3] {
        [
            AbiFieldDescriptor {
                name: "tk_asciiParams",
                offset: Self::OFFSET_TK_ASCII_PARAMS,
                size: size_of::<*mut c_char>(),
            },
            AbiFieldDescriptor {
                name: "tk_asciiParamsLength",
                offset: Self::OFFSET_TK_ASCII_PARAMS_LENGTH,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "tk_asciiParamsOffset",
                offset: Self::OFFSET_TK_ASCII_PARAMS_OFFSET,
                size: size_of::<c_int>(),
            },
        ]
    }
}

/// C `struct gtiff` (`GTIF`, `288` bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gtiff {
    /// `tiff_t *gt_tif`.
    pub gt_tif: *mut Tiff,
    /// `struct _TIFFMethod gt_methods`.
    pub gt_methods: TiffMethod,
    /// `int gt_flags`.
    pub gt_flags: c_int,
    /// `pinfo_t gt_version`.
    pub gt_version: PinfoT,
    /// `pinfo_t gt_rev_major`.
    pub gt_rev_major: PinfoT,
    /// `pinfo_t gt_rev_minor`.
    pub gt_rev_minor: PinfoT,
    /// `int gt_num_keys`.
    pub gt_num_keys: c_int,
    /// `GeoKey *gt_keys`.
    pub gt_keys: *mut GeoKey,
    /// `int *gt_keyindex`.
    pub gt_keyindex: *mut c_int,
    /// `int gt_keymin`.
    pub gt_keymin: c_int,
    /// `int gt_keymax`.
    pub gt_keymax: c_int,
    /// `pinfo_t *gt_short`.
    pub gt_short: *mut PinfoT,
    /// `double *gt_double`.
    pub gt_double: *mut f64,
    /// `int gt_nshorts`.
    pub gt_nshorts: c_int,
    /// `int gt_ndoubles`.
    pub gt_ndoubles: c_int,
    /// `GTErrorCallback gt_error_callback`.
    pub gt_error_callback: GtErrorCallback,
    /// `void *gt_user_data`.
    pub gt_user_data: *mut c_void,
    /// `PJ_CONTEXT *pj_context`.
    pub pj_context: *mut PjContext,
    /// `int own_pj_context`.
    pub own_pj_context: c_int,
    /// `char szTmpBufferForGTIFValueNameEx[160]`.
    pub sz_tmp_buffer_for_gtif_value_name_ex: [c_char; 160],
}

impl Gtiff {
    /// Byte offset of `gt_tif`.
    pub const OFFSET_GT_TIF: usize = offset_of!(Self, gt_tif);
    /// Byte offset of `gt_methods`.
    pub const OFFSET_GT_METHODS: usize = offset_of!(Self, gt_methods);
    /// Byte offset of `gt_flags`.
    pub const OFFSET_GT_FLAGS: usize = offset_of!(Self, gt_flags);
    /// Byte offset of `gt_version`.
    pub const OFFSET_GT_VERSION: usize = offset_of!(Self, gt_version);
    /// Byte offset of `gt_rev_major`.
    pub const OFFSET_GT_REV_MAJOR: usize = offset_of!(Self, gt_rev_major);
    /// Byte offset of `gt_rev_minor`.
    pub const OFFSET_GT_REV_MINOR: usize = offset_of!(Self, gt_rev_minor);
    /// Byte offset of `gt_num_keys`.
    pub const OFFSET_GT_NUM_KEYS: usize = offset_of!(Self, gt_num_keys);
    /// Byte offset of `gt_keys`.
    pub const OFFSET_GT_KEYS: usize = offset_of!(Self, gt_keys);
    /// Byte offset of `gt_keyindex`.
    pub const OFFSET_GT_KEYINDEX: usize = offset_of!(Self, gt_keyindex);
    /// Byte offset of `gt_keymin`.
    pub const OFFSET_GT_KEYMIN: usize = offset_of!(Self, gt_keymin);
    /// Byte offset of `gt_keymax`.
    pub const OFFSET_GT_KEYMAX: usize = offset_of!(Self, gt_keymax);
    /// Byte offset of `gt_short`.
    pub const OFFSET_GT_SHORT: usize = offset_of!(Self, gt_short);
    /// Byte offset of `gt_double`.
    pub const OFFSET_GT_DOUBLE: usize = offset_of!(Self, gt_double);
    /// Byte offset of `gt_nshorts`.
    pub const OFFSET_GT_NSHORTS: usize = offset_of!(Self, gt_nshorts);
    /// Byte offset of `gt_ndoubles`.
    pub const OFFSET_GT_NDOUBLES: usize = offset_of!(Self, gt_ndoubles);
    /// Byte offset of `gt_error_callback`.
    pub const OFFSET_GT_ERROR_CALLBACK: usize = offset_of!(Self, gt_error_callback);
    /// Byte offset of `gt_user_data`.
    pub const OFFSET_GT_USER_DATA: usize = offset_of!(Self, gt_user_data);
    /// Byte offset of `pj_context`.
    pub const OFFSET_PJ_CONTEXT: usize = offset_of!(Self, pj_context);
    /// Byte offset of `own_pj_context`.
    pub const OFFSET_OWN_PJ_CONTEXT: usize = offset_of!(Self, own_pj_context);
    /// Byte offset of `szTmpBufferForGTIFValueNameEx`.
    pub const OFFSET_SZ_TMP_BUFFER: usize = offset_of!(Self, sz_tmp_buffer_for_gtif_value_name_ex);

    /// Returns a zero-initialized [`Gtiff`] structure.
    #[must_use]
    pub const fn new_zeroed() -> Self {
        Self {
            gt_tif: core::ptr::null_mut(),
            gt_methods: TiffMethod {
                get: None,
                set: None,
                tag_type: None,
            },
            gt_flags: 0,
            gt_version: GV_CURRENT_VERSION,
            gt_rev_major: GV_CURRENT_REVISION,
            gt_rev_minor: GV_CURRENT_MINOR_REV,
            gt_num_keys: 0,
            gt_keys: core::ptr::null_mut(),
            gt_keyindex: core::ptr::null_mut(),
            gt_keymin: 0,
            gt_keymax: 0,
            gt_short: core::ptr::null_mut(),
            gt_double: core::ptr::null_mut(),
            gt_nshorts: 0,
            gt_ndoubles: 0,
            gt_error_callback: None,
            gt_user_data: core::ptr::null_mut(),
            pj_context: core::ptr::null_mut(),
            own_pj_context: 0,
            sz_tmp_buffer_for_gtif_value_name_ex: [0; 160],
        }
    }

    /// Returns layout size and alignment for [`Gtiff`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for all 20 fields of [`Gtiff`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 20] {
        [
            AbiFieldDescriptor {
                name: "gt_tif",
                offset: Self::OFFSET_GT_TIF,
                size: size_of::<*mut Tiff>(),
            },
            AbiFieldDescriptor {
                name: "gt_methods",
                offset: Self::OFFSET_GT_METHODS,
                size: size_of::<TiffMethod>(),
            },
            AbiFieldDescriptor {
                name: "gt_flags",
                offset: Self::OFFSET_GT_FLAGS,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "gt_version",
                offset: Self::OFFSET_GT_VERSION,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "gt_rev_major",
                offset: Self::OFFSET_GT_REV_MAJOR,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "gt_rev_minor",
                offset: Self::OFFSET_GT_REV_MINOR,
                size: size_of::<PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "gt_num_keys",
                offset: Self::OFFSET_GT_NUM_KEYS,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "gt_keys",
                offset: Self::OFFSET_GT_KEYS,
                size: size_of::<*mut GeoKey>(),
            },
            AbiFieldDescriptor {
                name: "gt_keyindex",
                offset: Self::OFFSET_GT_KEYINDEX,
                size: size_of::<*mut c_int>(),
            },
            AbiFieldDescriptor {
                name: "gt_keymin",
                offset: Self::OFFSET_GT_KEYMIN,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "gt_keymax",
                offset: Self::OFFSET_GT_KEYMAX,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "gt_short",
                offset: Self::OFFSET_GT_SHORT,
                size: size_of::<*mut PinfoT>(),
            },
            AbiFieldDescriptor {
                name: "gt_double",
                offset: Self::OFFSET_GT_DOUBLE,
                size: size_of::<*mut f64>(),
            },
            AbiFieldDescriptor {
                name: "gt_nshorts",
                offset: Self::OFFSET_GT_NSHORTS,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "gt_ndoubles",
                offset: Self::OFFSET_GT_NDOUBLES,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "gt_error_callback",
                offset: Self::OFFSET_GT_ERROR_CALLBACK,
                size: size_of::<GtErrorCallback>(),
            },
            AbiFieldDescriptor {
                name: "gt_user_data",
                offset: Self::OFFSET_GT_USER_DATA,
                size: size_of::<*mut c_void>(),
            },
            AbiFieldDescriptor {
                name: "pj_context",
                offset: Self::OFFSET_PJ_CONTEXT,
                size: size_of::<*mut PjContext>(),
            },
            AbiFieldDescriptor {
                name: "own_pj_context",
                offset: Self::OFFSET_OWN_PJ_CONTEXT,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "szTmpBufferForGTIFValueNameEx",
                offset: Self::OFFSET_SZ_TMP_BUFFER,
                size: size_of::<[c_char; 160]>(),
            },
        ]
    }
}

impl Default for Gtiff {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

impl fmt::Debug for Gtiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gtiff")
            .field("gt_tif", &self.gt_tif)
            .field("gt_flags", &self.gt_flags)
            .field("gt_version", &self.gt_version)
            .field("gt_rev_major", &self.gt_rev_major)
            .field("gt_rev_minor", &self.gt_rev_minor)
            .field("gt_num_keys", &self.gt_num_keys)
            .field("own_pj_context", &self.own_pj_context)
            .finish_non_exhaustive()
    }
}

/// C `KeyInfo` (`struct _KeyInfo`, `16` bytes on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyInfo {
    /// `int ki_key`.
    pub ki_key: c_int,
    /// `const char *ki_name`.
    pub ki_name: *const c_char,
}

impl KeyInfo {
    /// Byte offset of `ki_key`.
    pub const OFFSET_KI_KEY: usize = offset_of!(Self, ki_key);
    /// Byte offset of `ki_name`.
    pub const OFFSET_KI_NAME: usize = offset_of!(Self, ki_name);

    /// Returns layout size and alignment for [`KeyInfo`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`KeyInfo`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 2] {
        [
            AbiFieldDescriptor {
                name: "ki_key",
                offset: Self::OFFSET_KI_KEY,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "ki_name",
                offset: Self::OFFSET_KI_NAME,
                size: size_of::<*const c_char>(),
            },
        ]
    }
}

/// C `ST_KEY` (`geo_simpletags.h`, `24` bytes on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StKey {
    /// `int tag`.
    pub tag: c_int,
    /// `int count`.
    pub count: c_int,
    /// `int type`.
    pub tag_type: c_int,
    /// `void *data`.
    pub data: *mut c_void,
}

impl StKey {
    /// Byte offset of `tag`.
    pub const OFFSET_TAG: usize = offset_of!(Self, tag);
    /// Byte offset of `count`.
    pub const OFFSET_COUNT: usize = offset_of!(Self, count);
    /// Byte offset of `type`.
    pub const OFFSET_TYPE: usize = offset_of!(Self, tag_type);
    /// Byte offset of `data`.
    pub const OFFSET_DATA: usize = offset_of!(Self, data);

    /// Returns layout size and alignment for [`StKey`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`StKey`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 4] {
        [
            AbiFieldDescriptor {
                name: "tag",
                offset: Self::OFFSET_TAG,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "count",
                offset: Self::OFFSET_COUNT,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "type",
                offset: Self::OFFSET_TYPE,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "data",
                offset: Self::OFFSET_DATA,
                size: size_of::<*mut c_void>(),
            },
        ]
    }

    /// Constructs and validates an [`StKey`] entry.
    pub fn new_validated(
        tag: c_int,
        count: c_int,
        tag_type: SimpleTagType,
        data: *mut c_void,
    ) -> Result<Self, AbiValidationError> {
        if tag <= 0 {
            return Err(AbiValidationError::InvalidIdentifier(tag));
        }
        if count <= 0 {
            return Err(AbiValidationError::InvalidCount(c_long::from(count)));
        }
        if data.is_null() {
            return Err(AbiValidationError::NullPointer("data"));
        }
        Ok(Self {
            tag,
            count,
            tag_type: tag_type.as_raw(),
            data,
        })
    }
}

/// C `ST_TIFF` (`geo_simpletags.h`, `16` bytes on 64-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StTiff {
    /// `int key_count`.
    pub key_count: c_int,
    /// `ST_KEY *key_list`.
    pub key_list: *mut StKey,
}

impl StTiff {
    /// Byte offset of `key_count`.
    pub const OFFSET_KEY_COUNT: usize = offset_of!(Self, key_count);
    /// Byte offset of `key_list`.
    pub const OFFSET_KEY_LIST: usize = offset_of!(Self, key_list);

    /// Returns an empty [`StTiff`] handle state.
    #[must_use]
    pub const fn new_empty() -> Self {
        Self {
            key_count: 0,
            key_list: core::ptr::null_mut(),
        }
    }

    /// Returns layout size and alignment for [`StTiff`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for [`StTiff`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 2] {
        [
            AbiFieldDescriptor {
                name: "key_count",
                offset: Self::OFFSET_KEY_COUNT,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "key_list",
                offset: Self::OFFSET_KEY_LIST,
                size: size_of::<*mut StKey>(),
            },
        ]
    }
}

impl Default for StTiff {
    fn default() -> Self {
        Self::new_empty()
    }
}

/// C `GTIFDefn` (`geo_normalize.h` default with `TOWGS84`, `288` bytes, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GtifDefn {
    /// `short Model`.
    pub model: c_short,
    /// `short PCS`.
    pub pcs: c_short,
    /// `short GCS`.
    pub gcs: c_short,
    /// `short UOMLength`.
    pub uom_length: c_short,
    /// `double UOMLengthInMeters`.
    pub uom_length_in_meters: f64,
    /// `short UOMAngle`.
    pub uom_angle: c_short,
    /// `double UOMAngleInDegrees`.
    pub uom_angle_in_degrees: f64,
    /// `short Datum`.
    pub datum: c_short,
    /// `short PM`.
    pub pm: c_short,
    /// `double PMLongToGreenwich`.
    pub pm_long_to_greenwich: f64,
    /// `short Ellipsoid`.
    pub ellipsoid: c_short,
    /// `double SemiMajor`.
    pub semi_major: f64,
    /// `double SemiMinor`.
    pub semi_minor: f64,
    /// `short TOWGS84Count`.
    pub towgs84_count: c_short,
    /// `double TOWGS84[7]`.
    pub towgs84: [f64; 7],
    /// `short ProjCode`.
    pub proj_code: c_short,
    /// `short Projection`.
    pub projection: c_short,
    /// `short CTProjection`.
    pub ct_projection: c_short,
    /// `int nParms`.
    pub n_parms: c_int,
    /// `double ProjParm[10]`.
    pub proj_parm: [f64; MAX_GTIF_PROJPARMS],
    /// `int ProjParmId[10]`.
    pub proj_parm_id: [c_int; MAX_GTIF_PROJPARMS],
    /// `int MapSys`.
    pub map_sys: c_int,
    /// `int Zone`.
    pub zone: c_int,
    /// `int DefnSet`.
    pub defn_set: c_int,
}

impl GtifDefn {
    /// Byte offset of `Model`.
    pub const OFFSET_MODEL: usize = offset_of!(Self, model);
    /// Byte offset of `PCS`.
    pub const OFFSET_PCS: usize = offset_of!(Self, pcs);
    /// Byte offset of `GCS`.
    pub const OFFSET_GCS: usize = offset_of!(Self, gcs);
    /// Byte offset of `UOMLength`.
    pub const OFFSET_UOM_LENGTH: usize = offset_of!(Self, uom_length);
    /// Byte offset of `UOMLengthInMeters`.
    pub const OFFSET_UOM_LENGTH_IN_METERS: usize = offset_of!(Self, uom_length_in_meters);
    /// Byte offset of `UOMAngle`.
    pub const OFFSET_UOM_ANGLE: usize = offset_of!(Self, uom_angle);
    /// Byte offset of `UOMAngleInDegrees`.
    pub const OFFSET_UOM_ANGLE_IN_DEGREES: usize = offset_of!(Self, uom_angle_in_degrees);
    /// Byte offset of `Datum`.
    pub const OFFSET_DATUM: usize = offset_of!(Self, datum);
    /// Byte offset of `PM`.
    pub const OFFSET_PM: usize = offset_of!(Self, pm);
    /// Byte offset of `PMLongToGreenwich`.
    pub const OFFSET_PM_LONG_TO_GREENWICH: usize = offset_of!(Self, pm_long_to_greenwich);
    /// Byte offset of `Ellipsoid`.
    pub const OFFSET_ELLIPSOID: usize = offset_of!(Self, ellipsoid);
    /// Byte offset of `SemiMajor`.
    pub const OFFSET_SEMI_MAJOR: usize = offset_of!(Self, semi_major);
    /// Byte offset of `SemiMinor`.
    pub const OFFSET_SEMI_MINOR: usize = offset_of!(Self, semi_minor);
    /// Byte offset of `TOWGS84Count`.
    pub const OFFSET_TOWGS84_COUNT: usize = offset_of!(Self, towgs84_count);
    /// Byte offset of `TOWGS84`.
    pub const OFFSET_TOWGS84: usize = offset_of!(Self, towgs84);
    /// Byte offset of `ProjCode`.
    pub const OFFSET_PROJ_CODE: usize = offset_of!(Self, proj_code);
    /// Byte offset of `Projection`.
    pub const OFFSET_PROJECTION: usize = offset_of!(Self, projection);
    /// Byte offset of `CTProjection`.
    pub const OFFSET_CT_PROJECTION: usize = offset_of!(Self, ct_projection);
    /// Byte offset of `nParms`.
    pub const OFFSET_N_PARMS: usize = offset_of!(Self, n_parms);
    /// Byte offset of `ProjParm`.
    pub const OFFSET_PROJ_PARM: usize = offset_of!(Self, proj_parm);
    /// Byte offset of `ProjParmId`.
    pub const OFFSET_PROJ_PARM_ID: usize = offset_of!(Self, proj_parm_id);
    /// Byte offset of `MapSys`.
    pub const OFFSET_MAP_SYS: usize = offset_of!(Self, map_sys);
    /// Byte offset of `Zone`.
    pub const OFFSET_ZONE: usize = offset_of!(Self, zone);
    /// Byte offset of `DefnSet`.
    pub const OFFSET_DEFN_SET: usize = offset_of!(Self, defn_set);

    /// Returns a zero-initialized [`GtifDefn`].
    #[must_use]
    pub const fn new_zeroed() -> Self {
        Self {
            model: 0,
            pcs: 0,
            gcs: 0,
            uom_length: 0,
            uom_length_in_meters: 0.0,
            uom_angle: 0,
            uom_angle_in_degrees: 0.0,
            datum: 0,
            pm: 0,
            pm_long_to_greenwich: 0.0,
            ellipsoid: 0,
            semi_major: 0.0,
            semi_minor: 0.0,
            towgs84_count: 0,
            towgs84: [0.0; 7],
            proj_code: 0,
            projection: 0,
            ct_projection: 0,
            n_parms: 0,
            proj_parm: [0.0; MAX_GTIF_PROJPARMS],
            proj_parm_id: [0; MAX_GTIF_PROJPARMS],
            map_sys: 0,
            zone: 0,
            defn_set: 0,
        }
    }

    /// Returns layout size and alignment for [`GtifDefn`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }

    /// Returns field offsets for all 24 fields of [`GtifDefn`].
    #[must_use]
    pub const fn field_offsets() -> [AbiFieldDescriptor; 24] {
        [
            AbiFieldDescriptor {
                name: "Model",
                offset: Self::OFFSET_MODEL,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "PCS",
                offset: Self::OFFSET_PCS,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "GCS",
                offset: Self::OFFSET_GCS,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "UOMLength",
                offset: Self::OFFSET_UOM_LENGTH,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "UOMLengthInMeters",
                offset: Self::OFFSET_UOM_LENGTH_IN_METERS,
                size: size_of::<f64>(),
            },
            AbiFieldDescriptor {
                name: "UOMAngle",
                offset: Self::OFFSET_UOM_ANGLE,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "UOMAngleInDegrees",
                offset: Self::OFFSET_UOM_ANGLE_IN_DEGREES,
                size: size_of::<f64>(),
            },
            AbiFieldDescriptor {
                name: "Datum",
                offset: Self::OFFSET_DATUM,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "PM",
                offset: Self::OFFSET_PM,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "PMLongToGreenwich",
                offset: Self::OFFSET_PM_LONG_TO_GREENWICH,
                size: size_of::<f64>(),
            },
            AbiFieldDescriptor {
                name: "Ellipsoid",
                offset: Self::OFFSET_ELLIPSOID,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "SemiMajor",
                offset: Self::OFFSET_SEMI_MAJOR,
                size: size_of::<f64>(),
            },
            AbiFieldDescriptor {
                name: "SemiMinor",
                offset: Self::OFFSET_SEMI_MINOR,
                size: size_of::<f64>(),
            },
            AbiFieldDescriptor {
                name: "TOWGS84Count",
                offset: Self::OFFSET_TOWGS84_COUNT,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "TOWGS84",
                offset: Self::OFFSET_TOWGS84,
                size: size_of::<[f64; 7]>(),
            },
            AbiFieldDescriptor {
                name: "ProjCode",
                offset: Self::OFFSET_PROJ_CODE,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "Projection",
                offset: Self::OFFSET_PROJECTION,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "CTProjection",
                offset: Self::OFFSET_CT_PROJECTION,
                size: size_of::<c_short>(),
            },
            AbiFieldDescriptor {
                name: "nParms",
                offset: Self::OFFSET_N_PARMS,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "ProjParm",
                offset: Self::OFFSET_PROJ_PARM,
                size: size_of::<[f64; MAX_GTIF_PROJPARMS]>(),
            },
            AbiFieldDescriptor {
                name: "ProjParmId",
                offset: Self::OFFSET_PROJ_PARM_ID,
                size: size_of::<[c_int; MAX_GTIF_PROJPARMS]>(),
            },
            AbiFieldDescriptor {
                name: "MapSys",
                offset: Self::OFFSET_MAP_SYS,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "Zone",
                offset: Self::OFFSET_ZONE,
                size: size_of::<c_int>(),
            },
            AbiFieldDescriptor {
                name: "DefnSet",
                offset: Self::OFFSET_DEFN_SET,
                size: size_of::<c_int>(),
            },
        ]
    }
}

impl Default for GtifDefn {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

/// C `GTIFDefn` compiled with `-DGEO_NORMALIZE_DISABLE_TOWGS84` (`224` bytes, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GtifDefnNoTowgs84 {
    /// `short Model`.
    pub model: c_short,
    /// `short PCS`.
    pub pcs: c_short,
    /// `short GCS`.
    pub gcs: c_short,
    /// `short UOMLength`.
    pub uom_length: c_short,
    /// `double UOMLengthInMeters`.
    pub uom_length_in_meters: f64,
    /// `short UOMAngle`.
    pub uom_angle: c_short,
    /// `double UOMAngleInDegrees`.
    pub uom_angle_in_degrees: f64,
    /// `short Datum`.
    pub datum: c_short,
    /// `short PM`.
    pub pm: c_short,
    /// `double PMLongToGreenwich`.
    pub pm_long_to_greenwich: f64,
    /// `short Ellipsoid`.
    pub ellipsoid: c_short,
    /// `double SemiMajor`.
    pub semi_major: f64,
    /// `double SemiMinor`.
    pub semi_minor: f64,
    /// `short ProjCode`.
    pub proj_code: c_short,
    /// `short Projection`.
    pub projection: c_short,
    /// `short CTProjection`.
    pub ct_projection: c_short,
    /// `int nParms`.
    pub n_parms: c_int,
    /// `double ProjParm[10]`.
    pub proj_parm: [f64; MAX_GTIF_PROJPARMS],
    /// `int ProjParmId[10]`.
    pub proj_parm_id: [c_int; MAX_GTIF_PROJPARMS],
    /// `int MapSys`.
    pub map_sys: c_int,
    /// `int Zone`.
    pub zone: c_int,
    /// `int DefnSet`.
    pub defn_set: c_int,
}

impl GtifDefnNoTowgs84 {
    /// Byte offset of `ProjCode`.
    pub const OFFSET_PROJ_CODE: usize = offset_of!(Self, proj_code);
    /// Byte offset of `Projection`.
    pub const OFFSET_PROJECTION: usize = offset_of!(Self, projection);
    /// Byte offset of `CTProjection`.
    pub const OFFSET_CT_PROJECTION: usize = offset_of!(Self, ct_projection);
    /// Byte offset of `nParms`.
    pub const OFFSET_N_PARMS: usize = offset_of!(Self, n_parms);
    /// Byte offset of `ProjParm`.
    pub const OFFSET_PROJ_PARM: usize = offset_of!(Self, proj_parm);
    /// Byte offset of `ProjParmId`.
    pub const OFFSET_PROJ_PARM_ID: usize = offset_of!(Self, proj_parm_id);
    /// Byte offset of `MapSys`.
    pub const OFFSET_MAP_SYS: usize = offset_of!(Self, map_sys);
    /// Byte offset of `Zone`.
    pub const OFFSET_ZONE: usize = offset_of!(Self, zone);
    /// Byte offset of `DefnSet`.
    pub const OFFSET_DEFN_SET: usize = offset_of!(Self, defn_set);

    /// Returns a zero-initialized [`GtifDefnNoTowgs84`].
    #[must_use]
    pub const fn new_zeroed() -> Self {
        Self {
            model: 0,
            pcs: 0,
            gcs: 0,
            uom_length: 0,
            uom_length_in_meters: 0.0,
            uom_angle: 0,
            uom_angle_in_degrees: 0.0,
            datum: 0,
            pm: 0,
            pm_long_to_greenwich: 0.0,
            ellipsoid: 0,
            semi_major: 0.0,
            semi_minor: 0.0,
            proj_code: 0,
            projection: 0,
            ct_projection: 0,
            n_parms: 0,
            proj_parm: [0.0; MAX_GTIF_PROJPARMS],
            proj_parm_id: [0; MAX_GTIF_PROJPARMS],
            map_sys: 0,
            zone: 0,
            defn_set: 0,
        }
    }

    /// Returns layout size and alignment for [`GtifDefnNoTowgs84`].
    #[must_use]
    pub const fn layout_descriptor() -> AbiLayoutDescriptor {
        AbiLayoutDescriptor {
            size: size_of::<Self>(),
            align: align_of::<Self>(),
        }
    }
}

impl Default for GtifDefnNoTowgs84 {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

// Compile-time ABI size, alignment, and field-offset invariants across LP64, LLP64, and ILP32.
const _: () = {
    assert!(size_of::<CplErr>() == INT_SIZE);
    assert!(align_of::<CplErr>() == INT_ALIGN);
    assert!(size_of::<TagType>() == INT_SIZE);
    assert!(align_of::<TagType>() == INT_ALIGN);
    assert!(size_of::<TagTypeRaw>() == size_of::<TagType>());
    assert!(size_of::<GtiffFlags>() == INT_SIZE);
    assert!(size_of::<GeoKeyId>() == INT_SIZE);
    assert!(size_of::<SimpleTagType>() == INT_SIZE);
    assert!(size_of::<ModelType>() == INT_SIZE);
    assert!(size_of::<RasterType>() == INT_SIZE);
    assert!(size_of::<MapSys>() == INT_SIZE);
    assert!(size_of::<GsizeT>() == PTR_SIZE);

    // TiffMethod
    assert!(size_of::<TiffMethod>() == 3 * PTR_SIZE);
    assert!(align_of::<TiffMethod>() == PTR_ALIGN);
    assert!(TiffMethod::OFFSET_GET == 0);
    assert!(TiffMethod::OFFSET_SET == PTR_SIZE);
    assert!(TiffMethod::OFFSET_TYPE == 2 * PTR_SIZE);

    // KeyEntry & KeyHeader
    assert!(size_of::<KeyEntry>() == 8);
    assert!(align_of::<KeyEntry>() == 2);
    assert!(KeyEntry::OFFSET_ENT_KEY == 0);
    assert!(KeyEntry::OFFSET_ENT_LOCATION == 2);
    assert!(KeyEntry::OFFSET_ENT_COUNT == 4);
    assert!(KeyEntry::OFFSET_ENT_VAL_OFFSET == 6);
    assert!(size_of::<KeyHeader>() == 8);
    assert!(align_of::<KeyHeader>() == 2);
    assert!(KeyHeader::OFFSET_HDR_VERSION == 0);
    assert!(KeyHeader::OFFSET_HDR_REV_MAJOR == 2);
    assert!(KeyHeader::OFFSET_HDR_REV_MINOR == 4);
    assert!(KeyHeader::OFFSET_HDR_NUM_KEYS == 6);

    // GeoKey (LP64 = 40 bytes, Windows LLP64 = 32 bytes, ILP32 = 20 bytes)
    let (gk_total, gk_align, gk_count_off, gk_data_off) =
        GeoKey::expected_layout_for_abi(INT_SIZE, SIZE_T_SIZE, LONG_SIZE, PTR_SIZE);
    assert!(size_of::<GeoKey>() == gk_total);
    assert!(align_of::<GeoKey>() == gk_align);
    assert!(GeoKey::OFFSET_GK_KEY == 0);
    assert!(GeoKey::OFFSET_GK_SIZE == align_up(INT_SIZE, SIZE_T_ALIGN));
    assert!(GeoKey::OFFSET_GK_COUNT == gk_count_off);
    assert!(GeoKey::OFFSET_GK_DATA == gk_data_off);
    assert!(LONG_ALIGN <= LONG_SIZE);

    // Explicit cross-ABI invariants for GeoKey:
    let (lp64_sz, lp64_al, lp64_cnt, lp64_dat) = GeoKey::expected_layout_for_abi(4, 8, 8, 8);
    assert!(lp64_sz == 40 && lp64_al == 8 && lp64_cnt == 24 && lp64_dat == 32);
    let (llp64_sz, llp64_al, llp64_cnt, llp64_dat) = GeoKey::expected_layout_for_abi(4, 8, 4, 8);
    assert!(llp64_sz == 32 && llp64_al == 8 && llp64_cnt == 20 && llp64_dat == 24);
    let (ilp32_sz, ilp32_al, ilp32_cnt, ilp32_dat) = GeoKey::expected_layout_for_abi(4, 4, 4, 4);
    assert!(ilp32_sz == 20 && ilp32_al == 4 && ilp32_cnt == 12 && ilp32_dat == 16);

    // TempKeyData, KeyInfo, StKey, StTiff
    let tk_len_off = PTR_SIZE;
    let tk_total = align_up(tk_len_off + 2 * INT_SIZE, PTR_ALIGN);
    assert!(size_of::<TempKeyData>() == tk_total);
    assert!(align_of::<TempKeyData>() == PTR_ALIGN);
    assert!(TempKeyData::OFFSET_TK_ASCII_PARAMS == 0);
    assert!(TempKeyData::OFFSET_TK_ASCII_PARAMS_LENGTH == tk_len_off);
    assert!(TempKeyData::OFFSET_TK_ASCII_PARAMS_OFFSET == tk_len_off + INT_SIZE);

    let ki_name_off = align_up(INT_SIZE, PTR_ALIGN);
    assert!(size_of::<KeyInfo>() == align_up(ki_name_off + PTR_SIZE, PTR_ALIGN));
    assert!(KeyInfo::OFFSET_KI_KEY == 0);
    assert!(KeyInfo::OFFSET_KI_NAME == ki_name_off);

    let stk_data_off = align_up(3 * INT_SIZE, PTR_ALIGN);
    assert!(size_of::<StKey>() == align_up(stk_data_off + PTR_SIZE, PTR_ALIGN));
    assert!(StKey::OFFSET_TAG == 0);
    assert!(StKey::OFFSET_COUNT == INT_SIZE);
    assert!(StKey::OFFSET_TYPE == 2 * INT_SIZE);
    assert!(StKey::OFFSET_DATA == stk_data_off);

    let stt_list_off = align_up(INT_SIZE, PTR_ALIGN);
    assert!(size_of::<StTiff>() == align_up(stt_list_off + PTR_SIZE, PTR_ALIGN));
    assert!(StTiff::OFFSET_KEY_COUNT == 0);
    assert!(StTiff::OFFSET_KEY_LIST == stt_list_off);

    // GTIFDefn (8-byte double alignment vs 4-byte on x86-32 SysV, exact on 64-bit)
    assert!(DOUBLE_SIZE == 8);
    let defn_towgs_off = align_up(72 + 2, DOUBLE_ALIGN);
    assert!(GtifDefn::OFFSET_TOWGS84_COUNT == 72);
    assert!(GtifDefn::OFFSET_TOWGS84 == defn_towgs_off);
    let defn_proj_code_off = defn_towgs_off + 7 * DOUBLE_SIZE;
    assert!(GtifDefn::OFFSET_PROJ_CODE == defn_proj_code_off);
    let defn_nparms_off = align_up(defn_proj_code_off + 6, INT_ALIGN);
    assert!(GtifDefn::OFFSET_N_PARMS == defn_nparms_off);
    let defn_parm_off = align_up(defn_nparms_off + INT_SIZE, DOUBLE_ALIGN);
    assert!(GtifDefn::OFFSET_PROJ_PARM == defn_parm_off);
    let defn_parmid_off = defn_parm_off + MAX_GTIF_PROJPARMS * DOUBLE_SIZE;
    assert!(GtifDefn::OFFSET_PROJ_PARM_ID == defn_parmid_off);
    let defn_end = defn_parmid_off + (MAX_GTIF_PROJPARMS + 3) * INT_SIZE;
    assert!(size_of::<GtifDefn>() == align_up(defn_end, DOUBLE_ALIGN));

    // GtifDefnNoTowgs84
    assert!(GtifDefnNoTowgs84::OFFSET_PROJ_CODE == 72);
    let nt_nparms_off = align_up(72 + 6, INT_ALIGN);
    assert!(GtifDefnNoTowgs84::OFFSET_N_PARMS == nt_nparms_off);
    let nt_parm_off = align_up(nt_nparms_off + INT_SIZE, DOUBLE_ALIGN);
    assert!(GtifDefnNoTowgs84::OFFSET_PROJ_PARM == nt_parm_off);
    let nt_end =
        nt_parm_off + MAX_GTIF_PROJPARMS * DOUBLE_SIZE + (MAX_GTIF_PROJPARMS + 3) * INT_SIZE;
    assert!(size_of::<GtifDefnNoTowgs84>() == align_up(nt_end, DOUBLE_ALIGN));

    // Gtiff (struct gtiff)
    assert!(Gtiff::OFFSET_GT_TIF == 0);
    assert!(Gtiff::OFFSET_GT_METHODS == PTR_SIZE);
    let gt_flags_off = PTR_SIZE + size_of::<TiffMethod>();
    assert!(Gtiff::OFFSET_GT_FLAGS == gt_flags_off);
    assert!(Gtiff::OFFSET_GT_VERSION == gt_flags_off + INT_SIZE);
    assert!(Gtiff::OFFSET_GT_REV_MAJOR == gt_flags_off + INT_SIZE + 2);
    assert!(Gtiff::OFFSET_GT_REV_MINOR == gt_flags_off + INT_SIZE + 4);
    let gt_num_keys_off = align_up(gt_flags_off + INT_SIZE + 6, INT_ALIGN);
    assert!(Gtiff::OFFSET_GT_NUM_KEYS == gt_num_keys_off);
    let gt_keys_off = align_up(gt_num_keys_off + INT_SIZE, PTR_ALIGN);
    assert!(Gtiff::OFFSET_GT_KEYS == gt_keys_off);
    assert!(Gtiff::OFFSET_GT_KEYINDEX == gt_keys_off + PTR_SIZE);
    let gt_keymin_off = gt_keys_off + 2 * PTR_SIZE;
    assert!(Gtiff::OFFSET_GT_KEYMIN == gt_keymin_off);
    assert!(Gtiff::OFFSET_GT_KEYMAX == gt_keymin_off + INT_SIZE);
    let gt_short_off = align_up(gt_keymin_off + 2 * INT_SIZE, PTR_ALIGN);
    assert!(Gtiff::OFFSET_GT_SHORT == gt_short_off);
    assert!(Gtiff::OFFSET_GT_DOUBLE == gt_short_off + PTR_SIZE);
    let gt_nshorts_off = gt_short_off + 2 * PTR_SIZE;
    assert!(Gtiff::OFFSET_GT_NSHORTS == gt_nshorts_off);
    assert!(Gtiff::OFFSET_GT_NDOUBLES == gt_nshorts_off + INT_SIZE);
    let gt_ecb_off = align_up(gt_nshorts_off + 2 * INT_SIZE, PTR_ALIGN);
    assert!(Gtiff::OFFSET_GT_ERROR_CALLBACK == gt_ecb_off);
    assert!(Gtiff::OFFSET_GT_USER_DATA == gt_ecb_off + PTR_SIZE);
    assert!(Gtiff::OFFSET_PJ_CONTEXT == gt_ecb_off + 2 * PTR_SIZE);
    assert!(Gtiff::OFFSET_OWN_PJ_CONTEXT == gt_ecb_off + 3 * PTR_SIZE);
    assert!(Gtiff::OFFSET_SZ_TMP_BUFFER == gt_ecb_off + 3 * PTR_SIZE + INT_SIZE);
    let gt_end = gt_ecb_off + 3 * PTR_SIZE + INT_SIZE + 160;
    assert!(size_of::<Gtiff>() == align_up(gt_end, PTR_ALIGN));
};
