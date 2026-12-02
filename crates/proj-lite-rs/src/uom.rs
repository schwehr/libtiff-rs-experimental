// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit of Measure (`UOM`) definitions, compact EPSG built-in fallback units,
//! and sexagesimal DMS/DM degree decoding (`S2-T02`).

use crate::{DEG_TO_RAD, ProjError};

/// Category of an EPSG / PROJ unit of measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitCategory {
    /// Linear length unit (`"length"` in `proj.db`, `"linear"` in PROJ C API).
    Linear,
    /// Angular unit (`"angle"` in `proj.db`, `"angular"` in PROJ C API).
    Angular,
    /// Dimensionless scale factor unit (`"scale"`).
    Scale,
    /// Temporal unit (`"time"`).
    Time,
}

impl UnitCategory {
    /// Convert from `proj.db` `unit_of_measure.type` string.
    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "length" | "linear" => Some(Self::Linear),
            "angle" | "angular" => Some(Self::Angular),
            "scale" => Some(Self::Scale),
            "time" => Some(Self::Time),
            _ => None,
        }
    }

    /// Return the PROJ 9.x `proj_uom_get_info_from_database` category string.
    #[must_use]
    pub const fn as_proj_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Angular => "angular",
            Self::Scale => "scale",
            Self::Time => "time",
        }
    }
}

/// Metadata describing an EPSG or PROJ unit of measure.
#[derive(Debug, Clone, PartialEq)]
pub struct UomInfo {
    /// Authority name (e.g. `"EPSG"` or `"PROJ"`).
    pub auth_name: String,
    /// Authority code (e.g. `"9001"`, `"9102"`).
    pub code: String,
    /// Official human-readable unit name.
    pub name: String,
    /// Unit category.
    pub category: UnitCategory,
    /// Conversion factor to the SI base unit (`m`, `rad`, `1`, `s`), or `None` for
    /// packed sexagesimal representations (`9107`, `9108`, `9110`, `9111`, etc.).
    pub conv_factor: Option<f64>,
    /// Optional PROJ short name (`"m"`, `"ft"`, `"us-ft"`, `"deg"`, `"grad"`, ...).
    pub proj_short_name: Option<String>,
    /// Whether this UOM record is marked deprecated.
    pub deprecated: bool,
}

#[derive(Debug, Clone, Copy)]
struct BuiltinUomEntry {
    auth_name: &'static str,
    code: &'static str,
    name: &'static str,
    category: UnitCategory,
    conv_factor: Option<f64>,
    proj_short_name: Option<&'static str>,
}

impl BuiltinUomEntry {
    fn to_uom_info(self) -> UomInfo {
        UomInfo {
            auth_name: self.auth_name.to_owned(),
            code: self.code.to_owned(),
            name: self.name.to_owned(),
            category: self.category,
            conv_factor: self.conv_factor,
            proj_short_name: self.proj_short_name.map(str::to_owned),
            deprecated: false,
        }
    }
}

// Compact mathematical / ISO / EPSG UOM definitions aligned with GeoTIFF 1.1 and SI.
const BUILTIN_UOMS: &[BuiltinUomEntry] = &[
    // Linear units
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9001",
        name: "metre",
        category: UnitCategory::Linear,
        conv_factor: Some(1.0),
        proj_short_name: Some("m"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9002",
        name: "foot",
        category: UnitCategory::Linear,
        conv_factor: Some(0.3048),
        proj_short_name: Some("ft"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9003",
        name: "US survey foot",
        category: UnitCategory::Linear,
        conv_factor: Some(1200.0 / 3937.0),
        proj_short_name: Some("us-ft"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9005",
        name: "Clarke's foot",
        category: UnitCategory::Linear,
        conv_factor: Some(0.304_797_265_4),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9014",
        name: "fathom",
        category: UnitCategory::Linear,
        conv_factor: Some(1.8288),
        proj_short_name: Some("fath"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9030",
        name: "nautical mile",
        category: UnitCategory::Linear,
        conv_factor: Some(1852.0),
        proj_short_name: Some("kmi"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9031",
        name: "German legal metre",
        category: UnitCategory::Linear,
        conv_factor: Some(1.000_013_596_5),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9033",
        name: "US survey chain",
        category: UnitCategory::Linear,
        conv_factor: Some(20.116_840_233_680_47),
        proj_short_name: Some("us-ch"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9034",
        name: "US survey link",
        category: UnitCategory::Linear,
        conv_factor: Some(0.201_168_402_336_804_7),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9035",
        name: "US survey mile",
        category: UnitCategory::Linear,
        conv_factor: Some(5280.0 * 1200.0 / 3937.0),
        proj_short_name: Some("us-mi"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9036",
        name: "kilometre",
        category: UnitCategory::Linear,
        conv_factor: Some(1000.0),
        proj_short_name: Some("km"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9037",
        name: "Clarke's yard",
        category: UnitCategory::Linear,
        conv_factor: Some(0.914_391_796_2),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9038",
        name: "Clarke's chain",
        category: UnitCategory::Linear,
        conv_factor: Some(20.116_619_516_4),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9039",
        name: "Clarke's link",
        category: UnitCategory::Linear,
        conv_factor: Some(0.201_166_195_164),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9040",
        name: "British yard (Sears 1922)",
        category: UnitCategory::Linear,
        conv_factor: Some(0.914_398_414_616_028_7),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9041",
        name: "British foot (Sears 1922)",
        category: UnitCategory::Linear,
        conv_factor: Some(0.304_799_471_538_676_2),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9081",
        name: "Indian foot (1937)",
        category: UnitCategory::Linear,
        conv_factor: Some(0.304_798_41),
        proj_short_name: Some("ind-ft"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9085",
        name: "Indian yard (1937)",
        category: UnitCategory::Linear,
        conv_factor: Some(0.914_395_23),
        proj_short_name: Some("ind-yd"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9093",
        name: "Statute mile",
        category: UnitCategory::Linear,
        conv_factor: Some(1609.344),
        proj_short_name: Some("mi"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9094",
        name: "Gold Coast foot",
        category: UnitCategory::Linear,
        conv_factor: Some(0.304_799_710_181_508_8),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9095",
        name: "British foot (1936)",
        category: UnitCategory::Linear,
        conv_factor: Some(0.304_800_749_1),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9096",
        name: "yard",
        category: UnitCategory::Linear,
        conv_factor: Some(0.9144),
        proj_short_name: Some("yd"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9097",
        name: "chain",
        category: UnitCategory::Linear,
        conv_factor: Some(20.1168),
        proj_short_name: Some("ch"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9098",
        name: "link",
        category: UnitCategory::Linear,
        conv_factor: Some(0.201_168),
        proj_short_name: Some("link"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "1025",
        name: "millimetre",
        category: UnitCategory::Linear,
        conv_factor: Some(0.001),
        proj_short_name: Some("mm"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "1033",
        name: "centimetre",
        category: UnitCategory::Linear,
        conv_factor: Some(0.01),
        proj_short_name: Some("cm"),
    },
    BuiltinUomEntry {
        auth_name: "PROJ",
        code: "DM",
        name: "decimeter",
        category: UnitCategory::Linear,
        conv_factor: Some(0.1),
        proj_short_name: Some("dm"),
    },
    // Angular units
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9101",
        name: "radian",
        category: UnitCategory::Angular,
        conv_factor: Some(1.0),
        proj_short_name: Some("rad"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9102",
        name: "degree",
        category: UnitCategory::Angular,
        conv_factor: Some(DEG_TO_RAD),
        proj_short_name: Some("deg"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9103",
        name: "arc-minute",
        category: UnitCategory::Angular,
        conv_factor: Some(DEG_TO_RAD / 60.0),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9104",
        name: "arc-second",
        category: UnitCategory::Angular,
        conv_factor: Some(DEG_TO_RAD / 3600.0),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9105",
        name: "grad",
        category: UnitCategory::Angular,
        conv_factor: Some(core::f64::consts::PI / 200.0),
        proj_short_name: Some("grad"),
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9107",
        name: "degree minute second",
        category: UnitCategory::Angular,
        conv_factor: Some(DEG_TO_RAD),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9108",
        name: "degree minute second hemisphere",
        category: UnitCategory::Angular,
        conv_factor: Some(DEG_TO_RAD),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9109",
        name: "microradian",
        category: UnitCategory::Angular,
        conv_factor: Some(1.0e-6),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9110",
        name: "sexagesimal DMS",
        category: UnitCategory::Angular,
        conv_factor: None,
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9111",
        name: "sexagesimal DM",
        category: UnitCategory::Angular,
        conv_factor: None,
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9112",
        name: "centesimal minute",
        category: UnitCategory::Angular,
        conv_factor: Some(core::f64::consts::PI / 20_000.0),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9113",
        name: "centesimal second",
        category: UnitCategory::Angular,
        conv_factor: Some(core::f64::consts::PI / 2_000_000.0),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9114",
        name: "mil_6400",
        category: UnitCategory::Angular,
        conv_factor: Some(core::f64::consts::TAU / 6400.0),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9122",
        name: "degree (supplier to define representation)",
        category: UnitCategory::Angular,
        conv_factor: Some(DEG_TO_RAD),
        proj_short_name: None,
    },
    // Scale units
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9201",
        name: "unity",
        category: UnitCategory::Scale,
        conv_factor: Some(1.0),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9202",
        name: "parts per million",
        category: UnitCategory::Scale,
        conv_factor: Some(1.0e-6),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "9203",
        name: "coefficient",
        category: UnitCategory::Scale,
        conv_factor: Some(1.0),
        proj_short_name: None,
    },
    // Time units
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "1029",
        name: "year",
        category: UnitCategory::Time,
        conv_factor: Some(31_556_925.445),
        proj_short_name: None,
    },
    BuiltinUomEntry {
        auth_name: "EPSG",
        code: "1040",
        name: "second",
        category: UnitCategory::Time,
        conv_factor: Some(1.0),
        proj_short_name: None,
    },
];

/// Look up a built-in fallback unit of measure by authority and code.
#[must_use]
pub fn lookup_builtin_uom(auth_name: &str, code: &str) -> Option<UomInfo> {
    BUILTIN_UOMS
        .iter()
        .find(|entry| entry.auth_name.eq_ignore_ascii_case(auth_name) && entry.code == code)
        .copied()
        .map(BuiltinUomEntry::to_uom_info)
}

/// Return `true` if `(auth_name, code)` identifies a packed sexagesimal angular unit
/// without a scalar radian conversion factor in PROJ (e.g. `EPSG:9110`, `EPSG:9111`, `EPSG:9115`, `EPSG:9121`).
#[must_use]
pub fn is_sexagesimal_uom(auth_name: &str, code: &str) -> bool {
    auth_name.eq_ignore_ascii_case("EPSG")
        && matches!(
            code,
            "9110" | "9111" | "9115" | "9116" | "9117" | "9118" | "9119" | "9120" | "9121"
        )
}

/// Decode a packed EPSG sexagesimal DMS (`DD.MMSSssss`) value into decimal degrees.
pub fn sexagesimal_dms_to_deg(dms: f64) -> Result<f64, ProjError> {
    if !dms.is_finite() {
        return Err(ProjError::InvalidParameter(
            "non-finite sexagesimal DMS value".to_owned(),
        ));
    }
    let sign = if dms < 0.0 { -1.0 } else { 1.0 };
    let abs = dms.abs();
    let deg = (abs + 1.0e-12).floor();
    let rem_min = (abs - deg).max(0.0) * 100.0;
    let min = (rem_min + 1.0e-10).floor();
    let sec = (rem_min - min).max(0.0) * 100.0;
    Ok(sign * (deg + min / 60.0 + sec / 3600.0))
}

/// Decode a packed EPSG sexagesimal DM (`DD.MMmmmm`) value into decimal degrees.
pub fn sexagesimal_dm_to_deg(dm: f64) -> Result<f64, ProjError> {
    if !dm.is_finite() {
        return Err(ProjError::InvalidParameter(
            "non-finite sexagesimal DM value".to_owned(),
        ));
    }
    let sign = if dm < 0.0 { -1.0 } else { 1.0 };
    let abs = dm.abs();
    let deg = (abs + 1.0e-12).floor();
    let min = (abs - deg).max(0.0) * 100.0;
    Ok(sign * (deg + min / 60.0))
}

/// Convert an angle value encoded in unit `(uom_auth, uom_code)` (with optional `conv_factor` to radians)
/// into decimal degrees.
pub fn angle_to_deg(
    value: f64,
    uom_auth: &str,
    uom_code: &str,
    conv_factor: Option<f64>,
) -> Result<f64, ProjError> {
    if !value.is_finite() {
        return Err(ProjError::InvalidParameter(
            "non-finite angular value".to_owned(),
        ));
    }
    if uom_auth.eq_ignore_ascii_case("EPSG") {
        match uom_code {
            "9110" | "9121" | "9107" | "9108" | "9120" => {
                return sexagesimal_dms_to_deg(value);
            }
            "9111" | "9115" | "9118" | "9119" => {
                return sexagesimal_dm_to_deg(value);
            }
            "9116" | "9117" => return Ok(value),
            _ => {}
        }
    }
    let to_rad = conv_factor
        .or_else(|| lookup_builtin_uom(uom_auth, uom_code).and_then(|u| u.conv_factor))
        .ok_or_else(|| {
            ProjError::UnsupportedMethod(format!("unknown angular UOM {uom_auth}:{uom_code}"))
        })?;
    if !to_rad.is_finite() || to_rad <= 0.0 {
        return Err(ProjError::InvalidParameter(format!(
            "invalid conversion factor for angular UOM {uom_auth}:{uom_code}: {to_rad}"
        )));
    }
    let out = value * (to_rad / DEG_TO_RAD);
    if !out.is_finite() {
        return Err(ProjError::OutOfDomain(
            "scaled angular value overflowed".to_owned(),
        ));
    }
    Ok(out)
}

/// Effective axis-info unit conversion factor matching PROJ `proj_cs_get_axis_info`
/// (`sexagesimal` ellipsoidal axes report `DEG_TO_RAD` rather than `0.0`).
/// Returns `f64::NAN` if `uom` has an invalid or missing non-sexagesimal conversion factor.
#[must_use]
pub fn effective_axis_conv_factor(uom: &UomInfo) -> f64 {
    if let Some(cf) = uom.conv_factor
        && cf.is_finite()
        && cf > 0.0
    {
        return cf;
    }
    if uom.conv_factor.is_none()
        && uom.category == UnitCategory::Angular
        && is_sexagesimal_uom(&uom.auth_name, &uom.code)
    {
        return DEG_TO_RAD;
    }
    f64::NAN
}
