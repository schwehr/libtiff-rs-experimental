// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! CCITT Fax (`RLE = 2`, `RLEW = 32771`, `Group 3 = 3`, `Group 4 = 4`) codecs.

pub mod decode;
pub mod encode;
pub mod tables;

use crate::common::{FillOrder, Photometric, Result, TiffError, compression};

pub(crate) use decode::CcittDecodeState;
pub use decode::{CcittDecodeReport, CcittDecoder, default_fill_runs};
pub use encode::{CcittEncodeState, CcittEncoder};

/// `Group3Options` (`TIFFTAG_GROUP3OPTIONS = 292`) bitflags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Group3Options(u32);

impl Group3Options {
    /// Default 1D encoding, no fill bits, no uncompressed mode (`0`).
    pub const NONE: Self = Self(0);
    /// `GROUP3OPT_2DENCODING` (`0x1`): 2D Modified READ encoding.
    pub const ENCODING_2D: Self = Self(0x1);
    /// `GROUP3OPT_UNCOMPRESSED` (`0x2`): uncompressed data mode enabled.
    pub const UNCOMPRESSED: Self = Self(0x2);
    /// `GROUP3OPT_FILLBITS` (`0x4`): pad scanlines so each EOL ends on a byte boundary.
    pub const FILLBITS: Self = Self(0x4);

    /// Constructs `Group3Options` from raw tag bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw `u32` flag bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when all bits in `other` are enabled.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Combines two option bitsets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// `Group4Options` (`TIFFTAG_GROUP4OPTIONS = 293`) bitflags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Group4Options(u32);

impl Group4Options {
    /// Default T.6 MMR encoding (`0`).
    pub const NONE: Self = Self(0);
    /// `GROUP4OPT_UNCOMPRESSED` (`0x2`): uncompressed data mode enabled.
    pub const UNCOMPRESSED: Self = Self(0x2);

    /// Constructs `Group4Options` from raw tag bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw `u32` flag bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when all bits in `other` are enabled.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// `FaxMode` (`TIFFTAG_FAXMODE = 65536`) pseudo-tag bitflags controlling EOL/RTC/alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FaxMode(u32);

impl FaxMode {
    /// `FAXMODE_CLASSIC` (`0x0`): default EOL + trailing RTC.
    pub const CLASSIC: Self = Self(0x0);
    /// `FAXMODE_NORTC` (`0x1`): do not emit or expect Return-To-Control (`6 * EOL`).
    pub const NORTC: Self = Self(0x1);
    /// `FAXMODE_NOEOL` (`0x2`): do not emit or expect EOL codes between scanlines.
    pub const NOEOL: Self = Self(0x2);
    /// `FAXMODE_BYTEALIGN` (`0x4`): pad each encoded scanline to an 8-bit byte boundary.
    pub const BYTEALIGN: Self = Self(0x4);
    /// `FAXMODE_WORDALIGN` (`0x8`): pad each encoded scanline to a 16-bit word boundary.
    pub const WORDALIGN: Self = Self(0x8);
    /// `FAXMODE_CLASSF` (`FAXMODE_NORTC = 0x1`): TIFF Class F fax mode.
    pub const CLASSF: Self = Self::NORTC;

    /// Constructs `FaxMode` from raw bitflags.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw `u32` bitflags.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when all bits in `other` are enabled.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Combines two `FaxMode` flag sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// `CleanFaxData` (`TIFFTAG_CLEANFAXDATA = 327`) quality classification.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CleanFaxData {
    /// No errors detected (`0`).
    #[default]
    Clean = 0,
    /// Bad fax lines detected and regenerated from previous good scanline (`1`).
    Regenerated = 1,
    /// Bad fax lines detected and left uncorrected / zeroed (`2`).
    Unclean = 2,
}

impl CleanFaxData {
    /// Parses a numeric `CleanFaxData` tag value.
    pub const fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            0 => Ok(Self::Clean),
            1 => Ok(Self::Regenerated),
            2 => Ok(Self::Unclean),
            _ => Err(TiffError::InvalidTag(327)),
        }
    }
}

/// Supported CCITT compression scheme identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CcittScheme {
    /// `COMPRESSION_CCITTRLE = 2` (1D MH, no EOL, byte-aligned).
    Rle,
    /// `COMPRESSION_CCITTRLEW = 32771` (1D MH, no EOL, 16-bit word-aligned).
    Rlew,
    /// `COMPRESSION_CCITTFAX3 = 3` (T.4 1D MH and 2D MR).
    Fax3,
    /// `COMPRESSION_CCITTFAX4 = 4` (T.6 2D MMR).
    Fax4,
}

impl CcittScheme {
    /// Parses a TIFF `Compression` tag code into [`CcittScheme`].
    pub const fn from_compression(scheme: u16) -> Result<Self> {
        match scheme {
            compression::CCITT_RLE => Ok(Self::Rle),
            compression::CCITT_RLEW => Ok(Self::Rlew),
            compression::CCITT_FAX3 => Ok(Self::Fax3),
            compression::CCITT_FAX4 => Ok(Self::Fax4),
            _ => Err(TiffError::UnsupportedCodec(scheme)),
        }
    }

    /// Returns the TIFF `Compression` tag ID for this scheme.
    #[must_use]
    pub const fn compression_id(self) -> u16 {
        match self {
            Self::Rle => compression::CCITT_RLE,
            Self::Rlew => compression::CCITT_RLEW,
            Self::Fax3 => compression::CCITT_FAX3,
            Self::Fax4 => compression::CCITT_FAX4,
        }
    }
}

/// Custom scanline run-filler callback (`TIFFTAG_FAXFILLFUNC = 65540`).
///
/// Arguments are `(dst_row_bytes, alternating_white_black_runs, row_width_pixels)`.
pub type FaxFillFunc = fn(dst: &mut [u8], runs: &[u32], width_pixels: u32);

/// Configuration options for CCITT Fax encoding and decoding.
#[derive(Debug, Clone, Copy)]
pub struct CcittOptions {
    /// CCITT compression scheme (`Rle`, `Rlew`, `Fax3`, or `Fax4`).
    pub scheme: CcittScheme,
    /// Image or tile scanline width in pixels (`1..`).
    pub width: u32,
    /// Number of scanlines in the strip or tile.
    pub rows: u32,
    /// Compressed bitstream bit fill order (`Msb2Lsb` or `Lsb2Msb`).
    pub fill_order: FillOrder,
    /// Photometric interpretation (`MinIsWhite` or `MinIsBlack`).
    pub photometric: Photometric,
    /// `TIFFTAG_GROUP3OPTIONS` (`292`) bitflags.
    pub group3_options: Group3Options,
    /// `TIFFTAG_GROUP4OPTIONS` (`293`) bitflags.
    pub group4_options: Group4Options,
    /// `TIFFTAG_FAXMODE` (`65536`) behavior flags.
    pub fax_mode: FaxMode,
    /// 2D `k`-factor for `Fax3` with `ENCODING_2D` (`2` standard, `4` fine).
    pub k_factor: u32,
    /// Whether bad fax lines encountered during `Fax3` decoding are regenerated from the previous good line.
    pub regenerate_bad_lines: bool,
    /// Enable `libtiff`-compatible error recovery for RLE/Fax3/Fax4 strips (`CcittTiffCodec`).
    pub tolerant_recovery: bool,
    /// Optional override for emitting Group 3 RTC (`6 * EOL`) at strip end (`None` = `!NORTC`).
    pub emit_rtc: Option<bool>,
    /// Optional custom `TIFFTAG_FAXFILLFUNC` run filler invoked per decoded scanline.
    pub fill_func: Option<FaxFillFunc>,
    /// Optional `OpenOptions::max_single_mem_alloc` cap applied to decoder scratch buffers.
    pub max_single_mem_alloc: Option<u64>,
    /// Optional `OpenOptions::max_cumulated_mem_alloc` cap applied to decoder scratch buffers.
    pub max_cumulated_mem_alloc: Option<u64>,
}

impl CcittOptions {
    /// Creates default CCITT options for `scheme`, `width` pixels, and `rows` scanlines.
    #[must_use]
    pub const fn new(scheme: CcittScheme, width: u32, rows: u32) -> Self {
        let fax_mode = match scheme {
            CcittScheme::Rle => FaxMode(FaxMode::NOEOL.0 | FaxMode::NORTC.0 | FaxMode::BYTEALIGN.0),
            CcittScheme::Rlew => {
                FaxMode(FaxMode::NOEOL.0 | FaxMode::NORTC.0 | FaxMode::WORDALIGN.0)
            }
            CcittScheme::Fax3 | CcittScheme::Fax4 => FaxMode::CLASSF,
        };
        Self {
            scheme,
            width,
            rows,
            fill_order: FillOrder::Msb2Lsb,
            photometric: Photometric::MinIsWhite,
            group3_options: Group3Options::NONE,
            group4_options: Group4Options::NONE,
            fax_mode,
            k_factor: 2,
            regenerate_bad_lines: false,
            tolerant_recovery: false,
            emit_rtc: None,
            fill_func: None,
            max_single_mem_alloc: None,
            max_cumulated_mem_alloc: None,
        }
    }

    pub(crate) fn validate(&self) -> Result<(usize, usize, usize)> {
        if self.width == 0 || self.rows == 0 {
            return Err(TiffError::InvalidDimensions(format!(
                "CCITT requires non-zero dimensions, got {}x{}",
                self.width, self.rows
            )));
        }
        #[cfg(target_pointer_width = "64")]
        let (width_usize, rows_usize, total_bytes) = {
            let width_usize = self.width as usize;
            let rows_usize = self.rows as usize;
            // Max (u32::MAX.div_ceil(8)) * u32::MAX < 2^61 < u64::MAX.
            let total_bytes = width_usize.div_ceil(8) * rows_usize;
            (width_usize, rows_usize, total_bytes)
        };
        #[cfg(not(target_pointer_width = "64"))]
        let (width_usize, rows_usize, total_bytes) = {
            let width_usize =
                usize::try_from(self.width).map_err(|_| TiffError::Overflow("width"))?;
            let rows_usize = usize::try_from(self.rows).map_err(|_| TiffError::Overflow("rows"))?;
            let total_bytes = width_usize
                .div_ceil(8)
                .checked_mul(rows_usize)
                .ok_or(TiffError::Overflow("CCITT raster byte count"))?;
            (width_usize, rows_usize, total_bytes)
        };
        Ok((width_usize, rows_usize, total_bytes))
    }

    pub(crate) const fn effective_fax_mode(&self) -> FaxMode {
        match self.scheme {
            CcittScheme::Rle => FaxMode(
                self.fax_mode.0 | FaxMode::NOEOL.0 | FaxMode::NORTC.0 | FaxMode::BYTEALIGN.0,
            ),
            CcittScheme::Rlew => FaxMode(
                self.fax_mode.0 | FaxMode::NOEOL.0 | FaxMode::NORTC.0 | FaxMode::WORDALIGN.0,
            ),
            CcittScheme::Fax3 | CcittScheme::Fax4 => self.fax_mode,
        }
    }
}
