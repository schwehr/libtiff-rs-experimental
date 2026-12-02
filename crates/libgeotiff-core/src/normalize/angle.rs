// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Angular unit conversion and DMS formatting helpers (`GTIFAngleToDD`,
//! `GTIFAngleStringToDD`, `GTIFDecToDMS`).

use proj_lite_rs::ProjContext;

use super::info::{gtif_get_uom_angle_info_ex, with_default_context};

const UOM_DMS_HEMISPHERE: i32 = 9110;

/// Convert a scalar angle in `uom_angle` units to decimal degrees (`GTIFAngleToDD`).
///
/// Handles all `EPSG` angular UOMs resolvable via [`gtif_get_uom_angle_info_ex`] plus
/// sexagesimal `EPSG:9110` (`DD.MMSSsss`), properly preserving the negative sign even
/// when `-100.0 < angle < 0.0` (avoiding `libgeotiff 1.7.4`'s `-100..0` sign-loss bug).
#[must_use]
pub fn gtif_angle_to_dd_with_context(ctx: &ProjContext, angle: f64, uom_angle: i32) -> f64 {
    if !angle.is_finite() || uom_angle <= 0 || uom_angle == 32767 {
        return angle;
    }
    if uom_angle == UOM_DMS_HEMISPHERE {
        return dms_packed_to_dd(angle);
    }
    let Ok(uom_u16) = u16::try_from(uom_angle) else {
        return angle;
    };
    match gtif_get_uom_angle_info_ex(ctx, uom_u16) {
        Ok(info) => angle * info.in_degrees,
        Err(_) => angle,
    }
}

/// Convert a scalar angle in `uom_angle` units to decimal degrees using the default context.
#[must_use]
pub fn gtif_angle_to_dd(angle: f64, uom_angle: i32) -> f64 {
    with_default_context(|ctx| gtif_angle_to_dd_with_context(ctx, angle, uom_angle))
}

fn dms_packed_to_dd(angle: f64) -> f64 {
    if angle == 0.0 {
        return angle;
    }
    let sign = if angle < 0.0 { -1.0 } else { 1.0 };
    let abs = angle.abs();
    let degrees = abs.trunc();
    let frac = abs - degrees;
    let min_scaled = frac * 100.0;
    let minutes = (min_scaled + 1.0e-11).floor();
    let seconds = ((min_scaled - minutes) * 100.0).max(0.0);
    sign * (degrees + minutes / 60.0 + seconds / 3600.0)
}

/// Parse the leading numeric token from `angle_str` (matching C `strtod` semantics)
/// and convert from `uom_angle` to decimal degrees (`GTIFAngleStringToDD`).
#[must_use]
pub fn gtif_angle_string_to_dd_with_context(
    ctx: &ProjContext,
    angle_str: &str,
    uom_angle: i32,
) -> f64 {
    let val = parse_strtod_prefix(angle_str);
    gtif_angle_to_dd_with_context(ctx, val, uom_angle)
}

/// Parse a leading numeric angle string using the default context (`GTIFAngleStringToDD`).
#[must_use]
pub fn gtif_angle_string_to_dd(angle_str: &str, uom_angle: i32) -> f64 {
    with_default_context(|ctx| gtif_angle_string_to_dd_with_context(ctx, angle_str, uom_angle))
}

fn parse_strtod_prefix(raw: &str) -> f64 {
    let s = raw.trim_start();
    if s.is_empty() {
        return 0.0;
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    if matches!(bytes.get(i), Some(b'+' | b'-')) {
        i += 1;
    }
    let mut has_digits = false;
    while matches!(bytes.get(i), Some(b'0'..=b'9')) {
        has_digits = true;
        i += 1;
    }
    if matches!(bytes.get(i), Some(b'.')) {
        i += 1;
        while matches!(bytes.get(i), Some(b'0'..=b'9')) {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return 0.0;
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        let exp_start = i;
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let mut exp_digits = false;
        while matches!(bytes.get(i), Some(b'0'..=b'9')) {
            exp_digits = true;
            i += 1;
        }
        if !exp_digits {
            i = exp_start;
        }
    }
    s[..i].parse::<f64>().unwrap_or(0.0)
}

/// Format decimal degrees `angle` as DMS (`"%3dd%2d'%*.*f\"H"`) matching `GTIFDecToDMS`.
///
/// `axis` selects `'E'`/`'W'` when equal to `"Long"` and `'N'`/`'S'` otherwise. Returns an
/// empty string if `!angle.is_finite() || angle.abs() > 360.0`.
#[must_use]
pub fn gtif_dec_to_dms(angle: f64, axis: &str, precision: usize) -> String {
    if !angle.is_finite() || angle.abs() > 360.0 {
        return String::new();
    }
    let hemi = if axis == "Long" {
        if angle < 0.0 { 'W' } else { 'E' }
    } else if angle < 0.0 {
        'S'
    } else {
        'N'
    };

    let p = precision.min(12);
    let abs_angle = angle.abs();
    let total_seconds = abs_angle * 3600.0;
    let mut deg_f = (abs_angle + 1.0e-12).floor();
    let rem_min = (abs_angle * 60.0 - deg_f * 60.0).max(0.0);
    let mut min_f = (rem_min + 1.0e-11).floor();
    let mut sec = (total_seconds - deg_f * 3600.0 - min_f * 60.0).max(0.0);

    let p_i32 = i32::try_from(p).unwrap_or(12);
    let scale = 10.0_f64.powi(p_i32);
    let mut rounded_sec = (sec * scale).round() / scale;
    if rounded_sec >= 60.0 - 0.5 / scale {
        // Carry over to minutes/degrees when rounded value reaches 60.000...
        rounded_sec = 0.0;
        min_f += 1.0;
        if min_f >= 60.0 {
            min_f = 0.0;
            deg_f += 1.0;
        }
    }
    sec = rounded_sec;

    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let deg = deg_f as u32;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let min = min_f as u32;
    if p == 0 {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let sec_int = sec.round() as u32;
        format!("{deg:3}d{min:2}'{sec_int:3}\"{hemi}")
    } else {
        format!(
            "{deg:3}d{min:2}'{sec:>width$.prec$}\"{hemi}",
            width = 3 + p,
            prec = p
        )
    }
}
