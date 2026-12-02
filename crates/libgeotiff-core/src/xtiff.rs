// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `XTIFF` tag definitions (`33550`, `33920`, `33922`, `34264`, `34735`, `34736`,
//! `34737`, optional `34263`), extender hook chaining, and directory print helpers (`S2-T05`).

use core::fmt::Write as _;

use crate::host::{GeoTiffError, GeoTiffHost, TagData};

/// Extended `GeoTIFF` TIFF tag numbers matching `xtiffio.h`.
pub mod tags {
    /// `ModelPixelScaleTag` (`33550`, `DOUBLE`, count variable `3`).
    pub const TIFFTAG_GEOPIXELSCALE: u16 = 33550;
    /// `IntergraphTransformationMatrixTag` (`33920`, `DOUBLE`, variable).
    pub const TIFFTAG_INTERGRAPH_MATRIX: u16 = 33920;
    /// `ModelTiepointTag` (`33922`, `DOUBLE`, `6 * N`).
    pub const TIFFTAG_GEOTIEPOINTS: u16 = 33922;
    /// Optional `JPL_CARTO_IFD` tag (`34263`, `LONG` / `IFD`).
    pub const TIFFTAG_JPL_CARTO_IFD: u16 = 34263;
    /// `ModelTransformationTag` (`34264`, `DOUBLE`, `16`).
    pub const TIFFTAG_GEOTRANSMATRIX: u16 = 34264;
    /// `GeoKeyDirectoryTag` (`34735`, `SHORT`, `4 * (1 + num_keys) + ...`).
    pub const TIFFTAG_GEOKEYDIRECTORY: u16 = 34735;
    /// `GeoDoubleParamsTag` (`34736`, `DOUBLE`, variable).
    pub const TIFFTAG_GEODOUBLEPARAMS: u16 = 34736;
    /// `GeoAsciiParamsTag` (`34737`, `ASCII`, variable).
    pub const TIFFTAG_GEOASCIIPARAMS: u16 = 34737;
}

/// Directory printing flags matching `TIFFPRINT_GEOKEY*` in `xtiffio.h`.
pub mod print_flags {
    /// Print full `GeoKeyDirectory` entries.
    pub const TIFFPRINT_GEOKEYDIRECTORY: u64 = 0x8000_0000;
    /// Print full `GeoDoubleParams` / `GeoASCIIParams` values.
    pub const TIFFPRINT_GEOKEYPARAMS: u64 = 0x4000_0000;
}

/// TIFF `TIFFDataType` values used in `TIFFFieldInfo` descriptors.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiffFieldType {
    /// `TIFF_ASCII = 2`.
    Ascii = 2,
    /// `TIFF_SHORT = 3`.
    Short = 3,
    /// `TIFF_LONG = 4`.
    Long = 4,
    /// `TIFF_DOUBLE = 12`.
    Double = 12,
}

/// `TIFF_VARIABLE = -1` marker matching `<tiffio.h>`.
pub const TIFF_VARIABLE: i16 = -1;
/// `FIELD_CUSTOM = 65` marker matching `<tiffio.h>`.
pub const FIELD_CUSTOM: u16 = 65;

/// Pure-Rust representation of C `TIFFFieldInfo` for XTIFF tag registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XtiffFieldInfo {
    /// Numeric TIFF tag ID.
    pub field_tag: u16,
    /// Read element count (`TIFF_VARIABLE = -1`).
    pub field_readcount: i16,
    /// Write element count (`TIFF_VARIABLE = -1`).
    pub field_writecount: i16,
    /// TIFF field data type.
    pub field_type: TiffFieldType,
    /// Fieldset bit index (`FIELD_CUSTOM = 65`).
    pub field_bit: u16,
    /// Whether the field may be modified after writing begins.
    pub field_oktochange: bool,
    /// Whether `TIFFSetField`/`TIFFGetField` pass an explicit count argument.
    pub field_passcount: bool,
    /// Canonical `libtiff` field name.
    pub field_name: &'static str,
}

const BASE_XTIFF_FIELDS: [XtiffFieldInfo; 7] = [
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_GEOPIXELSCALE,
        field_readcount: TIFF_VARIABLE,
        field_writecount: TIFF_VARIABLE,
        field_type: TiffFieldType::Double,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: true,
        field_name: "GeoPixelScale",
    },
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_INTERGRAPH_MATRIX,
        field_readcount: TIFF_VARIABLE,
        field_writecount: TIFF_VARIABLE,
        field_type: TiffFieldType::Double,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: true,
        field_name: "Intergraph TransformationMatrix",
    },
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_GEOTIEPOINTS,
        field_readcount: TIFF_VARIABLE,
        field_writecount: TIFF_VARIABLE,
        field_type: TiffFieldType::Double,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: true,
        field_name: "GeoTiePoints",
    },
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_GEOTRANSMATRIX,
        field_readcount: TIFF_VARIABLE,
        field_writecount: TIFF_VARIABLE,
        field_type: TiffFieldType::Double,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: true,
        field_name: "GeoTransformationMatrix",
    },
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_GEOKEYDIRECTORY,
        field_readcount: TIFF_VARIABLE,
        field_writecount: TIFF_VARIABLE,
        field_type: TiffFieldType::Short,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: true,
        field_name: "GeoKeyDirectory",
    },
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_GEODOUBLEPARAMS,
        field_readcount: TIFF_VARIABLE,
        field_writecount: TIFF_VARIABLE,
        field_type: TiffFieldType::Double,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: true,
        field_name: "GeoDoubleParams",
    },
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_GEOASCIIPARAMS,
        field_readcount: TIFF_VARIABLE,
        field_writecount: TIFF_VARIABLE,
        field_type: TiffFieldType::Ascii,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: false,
        field_name: "GeoASCIIParams",
    },
];

const JPL_XTIFF_FIELDS: [XtiffFieldInfo; 8] = [
    BASE_XTIFF_FIELDS[0],
    BASE_XTIFF_FIELDS[1],
    BASE_XTIFF_FIELDS[2],
    XtiffFieldInfo {
        field_tag: tags::TIFFTAG_JPL_CARTO_IFD,
        field_readcount: 1,
        field_writecount: 1,
        field_type: TiffFieldType::Long,
        field_bit: FIELD_CUSTOM,
        field_oktochange: true,
        field_passcount: false,
        field_name: "JPL Carto IFD",
    },
    BASE_XTIFF_FIELDS[3],
    BASE_XTIFF_FIELDS[4],
    BASE_XTIFF_FIELDS[5],
    BASE_XTIFF_FIELDS[6],
];

/// Returns the standard 7 `XTIFF` tag definitions (`33550`, `33920`, `33922`,
/// `34264`, `34735`, `34736`, `34737`).
#[must_use]
pub const fn xtiff_field_info() -> &'static [XtiffFieldInfo] {
    &BASE_XTIFF_FIELDS
}

/// Returns the 8 `XTIFF` tag definitions including optional `JPL_CARTO_IFD` (`34263`).
#[must_use]
pub const fn xtiff_field_info_with_jpl() -> &'static [XtiffFieldInfo] {
    &JPL_XTIFF_FIELDS
}

/// Abstraction over a TIFF directory / handle receiving `XTIFF` field registration.
pub trait TiffDirectoryTarget {
    /// Merges a slice of [`XtiffFieldInfo`] descriptors into the target TIFF handle.
    fn merge_field_info(&mut self, fields: &[XtiffFieldInfo]);
}

/// Callback type invoked when extending a TIFF directory (`TIFFExtendProc`).
pub type ExtendHook = Box<dyn Fn(&mut dyn TiffDirectoryTarget) + Send + Sync>;

/// Manages idempotent `XTIFFInitialize` registration and chaining to any prior
/// `TIFFExtendProc` hook without infinite recursion or global mutable races.
#[derive(Default)]
pub struct XtiffExtender {
    initialized: bool,
    include_jpl: bool,
    parent_extender: Option<ExtendHook>,
}

impl XtiffExtender {
    /// Creates a new uninitialized [`XtiffExtender`].
    #[must_use]
    pub const fn new(include_jpl: bool) -> Self {
        Self {
            initialized: false,
            include_jpl,
            parent_extender: None,
        }
    }

    /// Returns `true` after [`initialize`](Self::initialize) has been called.
    #[must_use]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Idempotently registers the `XTIFF` extender via `swap_extender` (mirroring
    /// `TIFFSetTagExtender`), saving any prior extender hook to chain after XTIFF fields.
    ///
    /// Returns `true` if this call performed first-time initialization, or `false` if already initialized.
    pub fn initialize(&mut self, swap_extender: &mut dyn FnMut() -> Option<ExtendHook>) -> bool {
        if self.initialized {
            return false;
        }
        self.parent_extender = swap_extender();
        self.initialized = true;
        true
    }

    /// Applies `XTIFF` field registration to `target` and invokes any chained parent extender.
    pub fn extend_directory(&self, target: &mut dyn TiffDirectoryTarget) {
        let fields = if self.include_jpl {
            xtiff_field_info_with_jpl()
        } else {
            xtiff_field_info()
        };
        target.merge_field_info(fields);
        if let Some(parent) = &self.parent_extender {
            parent(target);
        }
    }
}

/// Callback signature for directory printing hooks (`TIFFPrintMethod`).
pub type PrintHook = Box<dyn FnMut(&mut dyn core::fmt::Write, u64) -> core::fmt::Result>;

/// Chains `GeoTIFF` directory printing with any pre-existing `TIFFPrintMethod` hook.
#[derive(Default)]
pub struct PrintHookChain {
    prior: Option<PrintHook>,
}

impl PrintHookChain {
    /// Creates a [`PrintHookChain`] wrapping an optional prior print hook.
    #[must_use]
    pub fn new(prior: Option<PrintHook>) -> Self {
        Self { prior }
    }

    /// Invokes the prior print hook (if any), then appends formatted `GeoTIFF` directory tags.
    pub fn print_directory(
        &mut self,
        host: &mut dyn GeoTiffHost,
        out: &mut dyn core::fmt::Write,
        flags: u64,
    ) -> Result<(), GeoTiffError> {
        if let Some(prior) = &mut self.prior {
            prior(out, flags)
                .map_err(|e| GeoTiffError::HostError(format!("prior print hook failed: {e}")))?;
        }
        let formatted = format_geotiff_directory(host, flags)?;
        out.write_str(&formatted)
            .map_err(|e| GeoTiffError::HostError(format!("write failed: {e}")))?;
        Ok(())
    }
}

fn format_double_list(label: &str, vals: &[f64], out: &mut String) {
    let _ = write!(out, "  {label}: ");
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        if v.is_finite() && v.abs() >= 1.0e15 {
            let _ = write!(out, "{v:.6e}");
        } else {
            let _ = write!(out, "{v:.6}");
        }
    }
    out.push('\n');
}

/// Formats `GeoTIFF` TIFF tags (`33550`, `33920`, `33922`, `34264`, `34735`,
/// `34736`, `34737`) from `host`, honoring `TIFFPRINT_GEOKEYDIRECTORY` and
/// `TIFFPRINT_GEOKEYPARAMS` flags.
pub fn format_geotiff_directory(
    host: &mut dyn GeoTiffHost,
    flags: u64,
) -> Result<String, GeoTiffError> {
    let mut out = String::new();
    let double_tags = [
        (tags::TIFFTAG_GEOPIXELSCALE, "GeoPixelScale"),
        (
            tags::TIFFTAG_INTERGRAPH_MATRIX,
            "Intergraph TransformationMatrix",
        ),
        (tags::TIFFTAG_GEOTIEPOINTS, "GeoTiePoints"),
        (tags::TIFFTAG_GEOTRANSMATRIX, "GeoTransformationMatrix"),
    ];
    for (tag, label) in double_tags {
        if let Some(TagData::Double(vals)) = host.get_tag(tag)? {
            format_double_list(label, &vals, &mut out);
        }
    }

    if let Some(TagData::Short(vals)) = host.get_tag(tags::TIFFTAG_GEOKEYDIRECTORY)? {
        if (flags & print_flags::TIFFPRINT_GEOKEYDIRECTORY) != 0 || flags == 0 {
            out.push_str("  GeoKeyDirectory: ");
            for (idx, v) in vals.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{v}");
            }
            out.push('\n');
        } else {
            let _ = writeln!(out, "  GeoKeyDirectory: ({} shorts)", vals.len());
        }
    }

    if let Some(TagData::Double(vals)) = host.get_tag(tags::TIFFTAG_GEODOUBLEPARAMS)? {
        if (flags & print_flags::TIFFPRINT_GEOKEYPARAMS) != 0 || flags == 0 {
            format_double_list("GeoDoubleParams", &vals, &mut out);
        } else {
            let _ = writeln!(out, "  GeoDoubleParams: ({} doubles)", vals.len());
        }
    }

    if let Some(TagData::Ascii(bytes)) = host.get_tag(tags::TIFFTAG_GEOASCIIPARAMS)? {
        let trimmed = bytes.strip_suffix(&[0]).unwrap_or(&bytes);
        if (flags & print_flags::TIFFPRINT_GEOKEYPARAMS) != 0 || flags == 0 {
            let text = String::from_utf8_lossy(trimmed);
            let _ = writeln!(out, "  GeoASCIIParams: {text}");
        } else {
            let _ = writeln!(out, "  GeoASCIIParams: ({} bytes)", bytes.len());
        }
    }

    Ok(out)
}
