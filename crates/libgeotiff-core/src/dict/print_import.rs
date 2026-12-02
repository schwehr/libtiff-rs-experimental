// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Text metadata formatting (`gtif_print`) and parsing (`gtif_import`) matching
//! `listgeo` / `geotifcp -g` formats.

use std::collections::{HashMap, hash_map::Entry};
use std::fmt::{self, Write as _};

use super::codes::{GeoTiffVersion, TagType, tiff_tags};
use super::names::{
    EpsgNameResolver, key_code, key_name_ex, tag_code, tag_name, type_code, type_name, value_code,
    value_name_ex,
};

const MAX_TAG_VALUES: usize = 1_000_000;
const MAX_KEY_VALUES: usize = 65_535;
const MAX_IMPORT_KEYS: usize = 1024;
const MAX_IMPORT_LINES: usize = 1_100_000;

/// Value stored in a `GeoKey` entry for printing and importing.
#[derive(Debug, Clone, PartialEq)]
pub enum GeoKeyValue {
    /// `SHORT` (`u16`) key value(s). Standard `GeoTIFF` keys hold exactly 1 value.
    Short(Vec<u16>),
    /// `DOUBLE` (`f64`) key value(s).
    Double(Vec<f64>),
    /// `ASCII` key string without trailing NUL terminator.
    Ascii(String),
    /// Non-standard / corrupted key type entry preserved for printing diagnostics.
    Other {
        /// TIFF/`GeoKey` value type.
        tag_type: TagType,
        /// Element count recorded in the directory.
        count: usize,
    },
}

/// Single `GeoKey` record inside [`GeoTiffMetadata`].
#[derive(Debug, Clone, PartialEq)]
pub struct GeoKeyEntry {
    /// `GeoKey` identifier (`1024..=65535`).
    pub key: u16,
    /// `GeoKey` typed value.
    pub value: GeoKeyValue,
}

impl GeoKeyEntry {
    /// Construct a single-value `SHORT` `GeoKey` entry.
    #[must_use]
    pub fn short(key: u16, value: u16) -> Self {
        Self {
            key,
            value: GeoKeyValue::Short(vec![value]),
        }
    }

    /// Construct a `DOUBLE` `GeoKey` entry.
    #[must_use]
    pub fn double(key: u16, values: Vec<f64>) -> Self {
        Self {
            key,
            value: GeoKeyValue::Double(values),
        }
    }

    /// Construct an `ASCII` `GeoKey` entry.
    #[must_use]
    pub fn ascii(key: u16, text: impl Into<String>) -> Self {
        Self {
            key,
            value: GeoKeyValue::Ascii(text.into()),
        }
    }
}

/// Complete `GeoTIFF` text-metadata snapshot used by [`gtif_print`] and [`gtif_import`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GeoTiffMetadata {
    /// `GeoTIFF` specification version triplet.
    pub version: GeoTiffVersion,
    /// `ModelTiepointTag` (`33922`) values (`N * 6` or `rows * 3`).
    pub tiepoints: Option<Vec<f64>>,
    /// `ModelPixelScaleTag` (`33550`) values (`[sx, sy, sz]`).
    pub pixel_scale: Option<Vec<f64>>,
    /// `ModelTransformationTag` (`34264`) values (`16` entries for 4x4 matrix).
    pub transformation: Option<Vec<f64>>,
    /// Ordered `GeoKey` entries.
    pub keys: Vec<GeoKeyEntry>,
}

impl GeoTiffMetadata {
    /// Insert or replace a `GeoKey` entry in [`Self::keys`].
    pub fn set_key(&mut self, entry: GeoKeyEntry) {
        if let Some(existing) = self.keys.iter_mut().find(|k| k.key == entry.key) {
            existing.value = entry.value;
        } else {
            self.keys.push(entry);
        }
    }
}

/// Errors produced when parsing `listgeo` / `geotifcp -g` metadata text with [`gtif_import`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeoTiffImportError {
    /// Input text contained no non-empty lines.
    EmptyInput,
    /// Expected `Geotiff_Information:` header was missing.
    MissingHeader {
        /// 1-based line number encountered.
        line: usize,
        /// Actual trimmed text encountered.
        found: String,
    },
    /// Invalid or unsupported `Version:` or `Key_Revision:` header line.
    InvalidVersion {
        /// 1-based line number.
        line: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Missing or malformed section marker (`Tagged_Information:`, `Keyed_Information:`, etc.).
    InvalidSection {
        /// 1-based line number.
        line: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Malformed tag header inside `Tagged_Information`.
    InvalidTagHeader {
        /// 1-based line number.
        line: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Unrecognized or unsupported TIFF tag inside `Tagged_Information`.
    UnknownTag {
        /// 1-based line number.
        line: usize,
        /// Tag token encountered.
        name: String,
    },
    /// Invalid numeric value or truncated data inside a TIFF tag block.
    InvalidTagData {
        /// 1-based line number.
        line: usize,
        /// Tag name being parsed.
        tag: String,
        /// Diagnostic detail.
        detail: String,
    },
    /// Malformed key header inside `Keyed_Information`.
    InvalidKeyHeader {
        /// 1-based line number.
        line: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Unknown or out-of-range `GeoKey` identifier.
    UnknownKey {
        /// 1-based line number.
        line: usize,
        /// Key token encountered.
        name: String,
    },
    /// `GeoKey` type other than `Short`, `Double`, or `Ascii`.
    UnsupportedKeyType {
        /// 1-based line number.
        line: usize,
        /// Type token encountered.
        type_name: String,
    },
    /// Invalid or mismatched value count for a `GeoKey` entry.
    InvalidKeyCount {
        /// 1-based line number.
        line: usize,
        /// `GeoKey` ID.
        key: u16,
        /// Diagnostic detail.
        detail: String,
    },
    /// Invalid `GeoKey` value syntax or truncated value list.
    InvalidKeyValue {
        /// 1-based line number.
        line: usize,
        /// `GeoKey` ID.
        key: u16,
        /// Diagnostic detail.
        detail: String,
    },
    /// Input ended before the expected section terminator was encountered.
    UnexpectedEof {
        /// Section name expecting closure.
        section: &'static str,
    },
}

impl fmt::Display for GeoTiffImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "empty GeoTIFF metadata input"),
            Self::MissingHeader { line, found } => {
                write!(
                    f,
                    "line {line}: expected 'Geotiff_Information:', found '{found}'"
                )
            }
            Self::InvalidVersion { line, detail } => {
                write!(f, "line {line}: invalid version header: {detail}")
            }
            Self::InvalidSection { line, detail } => {
                write!(f, "line {line}: invalid section: {detail}")
            }
            Self::InvalidTagHeader { line, detail } => {
                write!(f, "line {line}: invalid tag header: {detail}")
            }
            Self::UnknownTag { line, name } => {
                write!(f, "line {line}: unsupported or unknown tag '{name}'")
            }
            Self::InvalidTagData { line, tag, detail } => {
                write!(f, "line {line}: invalid data for {tag}: {detail}")
            }
            Self::InvalidKeyHeader { line, detail } => {
                write!(f, "line {line}: invalid key header: {detail}")
            }
            Self::UnknownKey { line, name } => {
                write!(f, "line {line}: unknown GeoKey '{name}'")
            }
            Self::UnsupportedKeyType { line, type_name } => {
                write!(f, "line {line}: unsupported GeoKey type '{type_name}'")
            }
            Self::InvalidKeyCount { line, key, detail } => {
                write!(f, "line {line}: invalid count for GeoKey {key}: {detail}")
            }
            Self::InvalidKeyValue { line, key, detail } => {
                write!(f, "line {line}: invalid value for GeoKey {key}: {detail}")
            }
            Self::UnexpectedEof { section } => {
                write!(f, "unexpected end of input inside {section}")
            }
        }
    }
}

impl std::error::Error for GeoTiffImportError {}

/// Format an `f64` matching C `printf("%.15g", val)` output (`glibc` semantics).
#[must_use]
pub fn format_g15(val: f64) -> String {
    format_g(val, 15)
}

/// Format an `f64` matching C `printf("%.*g", sig_digits, val)` output (`glibc` semantics).
#[must_use]
pub(crate) fn format_g(val: f64, sig_digits: usize) -> String {
    if val.is_nan() {
        return String::from("nan");
    }
    if val.is_infinite() {
        return if val.is_sign_negative() {
            String::from("-inf")
        } else {
            String::from("inf")
        };
    }
    if val == 0.0 {
        return if val.is_sign_negative() {
            String::from("-0")
        } else {
            String::from("0")
        };
    }

    let sig = sig_digits.max(1);
    let neg = val.is_sign_negative();
    let sci = format!("{:.prec$e}", val.abs(), prec = sig - 1);
    let (mantissa, exp_str) = sci
        .split_once('e')
        .expect("scientific notation always contains 'e'");
    let exp: i32 = exp_str.parse().expect("exponent is valid integer");

    let mut digits = String::with_capacity(sig);
    for ch in mantissa.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        }
    }
    let trimmed_len = digits.trim_end_matches('0').len();
    digits.truncate(trimmed_len);

    let mut out = String::new();
    if neg {
        out.push('-');
    }

    let max_fixed_exp = i32::try_from(sig).unwrap_or(i32::MAX);
    if (-4..max_fixed_exp).contains(&exp) {
        if exp < 0 {
            out.push_str("0.");
            let zeros = usize::try_from(-exp - 1).unwrap_or(0);
            for _ in 0..zeros {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let int_digits = usize::try_from(exp + 1).unwrap_or(1);
            if digits.len() <= int_digits {
                out.push_str(&digits);
                for _ in digits.len()..int_digits {
                    out.push('0');
                }
            } else {
                out.push_str(&digits[..int_digits]);
                out.push('.');
                out.push_str(&digits[int_digits..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let exp_sign = if exp < 0 { '-' } else { '+' };
        let abs_exp = exp.unsigned_abs();
        let _ = write!(out, "e{exp_sign}{abs_exp:02}");
    }

    out
}

fn write_tag_matrix(
    out: &mut dyn fmt::Write,
    tag_id: i32,
    cols: usize,
    values: &[f64],
) -> fmt::Result {
    if values.is_empty() {
        return Ok(());
    }
    let rows = values.len() / cols;
    writeln!(out, "      {} ({rows},{cols}):", tag_name(tag_id))?;
    for row in 0..rows {
        out.write_str("         ")?;
        for col in 0..cols {
            let formatted = format_g15(values[row * cols + col]);
            write!(out, "{formatted:<17}")?;
            if col + 1 < cols {
                out.write_char(' ')?;
            }
        }
        out.write_char('\n')?;
    }
    Ok(())
}

/// Format [`GeoTiffMetadata`] into `listgeo` text output using default static tables.
#[must_use]
pub fn gtif_print(meta: &GeoTiffMetadata) -> String {
    gtif_print_with_resolver(meta, None)
}

/// Format [`GeoTiffMetadata`] into `listgeo` text output using an optional [`EpsgNameResolver`].
#[must_use]
pub fn gtif_print_with_resolver(
    meta: &GeoTiffMetadata,
    resolver: Option<&dyn EpsgNameResolver>,
) -> String {
    let mut out = String::new();
    let _ = gtif_print_to(meta, &mut out, resolver);
    out
}

/// Write [`GeoTiffMetadata`] in `listgeo` text format into any [`fmt::Write`] sink.
pub fn gtif_print_to<W: fmt::Write>(
    meta: &GeoTiffMetadata,
    out: &mut W,
    resolver: Option<&dyn EpsgNameResolver>,
) -> fmt::Result {
    gtif_print_to_dyn(meta, out, resolver)
}

fn gtif_print_to_dyn(
    meta: &GeoTiffMetadata,
    out: &mut dyn fmt::Write,
    resolver: Option<&dyn EpsgNameResolver>,
) -> fmt::Result {
    writeln!(out, "Geotiff_Information:")?;
    writeln!(out, "   Version: {}", meta.version.version)?;
    writeln!(
        out,
        "   Key_Revision: {}.{}",
        meta.version.key_revision, meta.version.minor_revision
    )?;
    writeln!(out, "   Tagged_Information:")?;

    if let Some(tiepoints) = &meta.tiepoints {
        write_tag_matrix(
            out,
            i32::from(tiff_tags::TIFFTAG_GEOTIEPOINTS),
            3,
            tiepoints,
        )?;
    }
    if let Some(scale) = &meta.pixel_scale {
        write_tag_matrix(out, i32::from(tiff_tags::TIFFTAG_GEOPIXELSCALE), 3, scale)?;
    }
    if let Some(matrix) = &meta.transformation {
        write_tag_matrix(out, i32::from(tiff_tags::TIFFTAG_GEOTRANSMATRIX), 4, matrix)?;
    }
    writeln!(out, "      End_Of_Tags.")?;

    writeln!(out, "   Keyed_Information:")?;
    for entry in &meta.keys {
        let kname = key_name_ex(meta.version, entry.key);
        match &entry.value {
            GeoKeyValue::Short(vals) => {
                let tname = type_name(TagType::Short.as_i32());
                if vals.len() == 1 {
                    let vname =
                        value_name_ex(meta.version, entry.key, i32::from(vals[0]), resolver);
                    writeln!(out, "      {kname} ({tname},1): {vname}")?;
                } else {
                    writeln!(
                        out,
                        "      {kname} ({tname},{}): ****Corrupted data****",
                        vals.len()
                    )?;
                }
            }
            GeoKeyValue::Double(vals) => {
                let tname = type_name(TagType::Double.as_i32());
                write!(out, "      {kname} ({tname},{}): ", vals.len())?;
                if vals.is_empty() {
                    writeln!(out, "****Corrupted data****")?;
                } else {
                    for (idx, &v) in vals.iter().enumerate() {
                        if idx > 0 && idx % 3 == 0 {
                            out.write_char('\n')?;
                        }
                        let formatted = format_g15(v);
                        write!(out, "{formatted:<17}")?;
                    }
                    out.write_char('\n')?;
                }
            }
            GeoKeyValue::Ascii(text) => {
                let tname = type_name(TagType::Ascii.as_i32());
                writeln!(
                    out,
                    "      {kname} ({tname},{}): \"{text}\"",
                    text.len() + 1
                )?;
            }
            GeoKeyValue::Other { tag_type, count } => {
                let tname = type_name(tag_type.as_i32());
                writeln!(
                    out,
                    "      {kname} ({tname},{count}): ****Corrupted data****"
                )?;
            }
        }
    }
    writeln!(out, "      End_Of_Keys.")?;
    writeln!(out, "   End_Of_Geotiff.")?;
    Ok(())
}

enum GeoTagKind {
    Tiepoints,
    PixelScale,
    Transformation,
}

struct LineCursor<'a, 'b> {
    lines: &'b mut dyn Iterator<Item = &'a str>,
    line_no: usize,
}

impl<'a, 'b> LineCursor<'a, 'b> {
    fn new(lines: &'b mut dyn Iterator<Item = &'a str>) -> Self {
        Self { lines, line_no: 0 }
    }

    fn next_non_empty(&mut self) -> Result<Option<(usize, &'a str)>, GeoTiffImportError> {
        for raw in &mut *self.lines {
            self.line_no += 1;
            if self.line_no > MAX_IMPORT_LINES {
                return Err(GeoTiffImportError::InvalidSection {
                    line: self.line_no,
                    detail: format!("line count exceeds limit {MAX_IMPORT_LINES}"),
                });
            }
            let trimmed = raw.strip_suffix('\r').unwrap_or(raw).trim();
            if !trimmed.is_empty() {
                return Ok(Some((self.line_no, trimmed)));
            }
        }
        Ok(None)
    }
}

fn push_double_tokens(
    line_no: usize,
    key_id: u16,
    text: &str,
    count: usize,
    doubles: &mut Vec<f64>,
) -> Result<(), GeoTiffImportError> {
    for tok in text.split_ascii_whitespace() {
        if doubles.len() == count {
            return Err(GeoTiffImportError::InvalidKeyValue {
                line: line_no,
                key: key_id,
                detail: format!("expected {count} Double values, found extra token '{tok}'"),
            });
        }
        let parsed: f64 = tok
            .parse()
            .map_err(|_| GeoTiffImportError::InvalidKeyValue {
                line: line_no,
                key: key_id,
                detail: format!("invalid Double token '{tok}'"),
            })?;
        doubles.push(parsed);
    }
    Ok(())
}

fn parse_paren_pair(line_no: usize, expr: &str) -> Result<(&str, &str), GeoTiffImportError> {
    let Some(comma_idx) = expr.find(',') else {
        return Err(GeoTiffImportError::InvalidKeyHeader {
            line: line_no,
            detail: format!("expected '(a,b)' pair in '{expr}'"),
        });
    };
    let left = expr[..comma_idx].trim();
    let right = expr[comma_idx + 1..].trim();
    if left.is_empty() || right.is_empty() {
        return Err(GeoTiffImportError::InvalidKeyHeader {
            line: line_no,
            detail: format!("empty component in '({expr})'"),
        });
    }
    Ok((left, right))
}

fn parse_tag_section(
    cursor: &mut LineCursor<'_, '_>,
    meta: &mut GeoTiffMetadata,
) -> Result<(), GeoTiffImportError> {
    loop {
        let Some((line_no, line)) = cursor.next_non_empty()? else {
            return Err(GeoTiffImportError::UnexpectedEof {
                section: "Tagged_Information",
            });
        };
        if line == "End_Of_Tags." {
            return Ok(());
        }
        let Some(open_paren) = line.find('(') else {
            return Err(GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: format!("missing '(' in '{line}'"),
            });
        };
        let Some(close_colon) = line[open_paren..].find("):") else {
            return Err(GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: format!("missing '):' in '{line}'"),
            });
        };
        let tag_label = line[..open_paren].trim();
        let dims_str = &line[open_paren + 1..open_paren + close_colon];
        let trailing = line[open_paren + close_colon + 2..].trim();
        if !trailing.is_empty() {
            return Err(GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: format!("unexpected trailing text '{trailing}' on tag header"),
            });
        }

        let tag_kind = match u16::try_from(tag_code(tag_label)) {
            Ok(tiff_tags::TIFFTAG_GEOTIEPOINTS) => GeoTagKind::Tiepoints,
            Ok(tiff_tags::TIFFTAG_GEOPIXELSCALE) => GeoTagKind::PixelScale,
            Ok(tiff_tags::TIFFTAG_GEOTRANSMATRIX) => GeoTagKind::Transformation,
            _ => {
                return Err(GeoTiffImportError::UnknownTag {
                    line: line_no,
                    name: tag_label.to_owned(),
                });
            }
        };

        let (rows_str, cols_str) = parse_paren_pair(line_no, dims_str).map_err(|_| {
            GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: format!("invalid dimensions '({dims_str})'"),
            }
        })?;
        let rows: usize = rows_str
            .parse()
            .map_err(|_| GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: format!("invalid row count '{rows_str}'"),
            })?;
        let cols: usize = cols_str
            .parse()
            .map_err(|_| GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: format!("invalid column count '{cols_str}'"),
            })?;
        if cols == 0 {
            return Err(GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: String::from("column count must be positive"),
            });
        }
        let total = rows
            .checked_mul(cols)
            .filter(|&n| n <= MAX_TAG_VALUES)
            .ok_or_else(|| GeoTiffImportError::InvalidTagHeader {
                line: line_no,
                detail: String::from("tag value count exceeds limit"),
            })?;

        let mut values = Vec::with_capacity(total.min(1024));
        while values.len() < total {
            let Some((data_line_no, data_line)) = cursor.next_non_empty()? else {
                return Err(GeoTiffImportError::UnexpectedEof {
                    section: "Tagged_Information",
                });
            };
            if data_line == "End_Of_Tags." {
                return Err(GeoTiffImportError::InvalidTagData {
                    line: data_line_no,
                    tag: tag_label.to_owned(),
                    detail: format!("expected {total} values, found {}", values.len()),
                });
            }
            for tok in data_line.split_ascii_whitespace() {
                if values.len() == total {
                    return Err(GeoTiffImportError::InvalidTagData {
                        line: data_line_no,
                        tag: tag_label.to_owned(),
                        detail: format!("expected {total} values, found extra token '{tok}'"),
                    });
                }
                let parsed: f64 = tok
                    .parse()
                    .map_err(|_| GeoTiffImportError::InvalidTagData {
                        line: data_line_no,
                        tag: tag_label.to_owned(),
                        detail: format!("invalid floating-point token '{tok}'"),
                    })?;
                values.push(parsed);
            }
        }

        match tag_kind {
            GeoTagKind::Tiepoints => meta.tiepoints = Some(values),
            GeoTagKind::PixelScale => meta.pixel_scale = Some(values),
            GeoTagKind::Transformation => meta.transformation = Some(values),
        }
    }
}

fn parse_key_section(
    cursor: &mut LineCursor<'_, '_>,
    meta: &mut GeoTiffMetadata,
) -> Result<(), GeoTiffImportError> {
    let mut key_indices: HashMap<u16, usize> = HashMap::new();
    loop {
        let Some((line_no, line)) = cursor.next_non_empty()? else {
            return Err(GeoTiffImportError::UnexpectedEof {
                section: "Keyed_Information",
            });
        };
        if line == "End_Of_Keys." {
            return Ok(());
        }
        let Some(open_paren) = line.find('(') else {
            return Err(GeoTiffImportError::InvalidKeyHeader {
                line: line_no,
                detail: format!("missing '(' in '{line}'"),
            });
        };
        let Some(close_colon) = line[open_paren..].find("):") else {
            return Err(GeoTiffImportError::InvalidKeyHeader {
                line: line_no,
                detail: format!("missing '):' in '{line}'"),
            });
        };
        let key_label = line[..open_paren].trim();
        let meta_str = &line[open_paren + 1..open_paren + close_colon];
        let rest = line[open_paren + close_colon + 2..].trim();

        let key_id_i32 = key_code(key_label);
        let Ok(key_id) = u16::try_from(key_id_i32) else {
            return Err(GeoTiffImportError::UnknownKey {
                line: line_no,
                name: key_label.to_owned(),
            });
        };

        let (type_label, count_str) = parse_paren_pair(line_no, meta_str)?;
        let count: usize = count_str
            .parse()
            .map_err(|_| GeoTiffImportError::InvalidKeyCount {
                line: line_no,
                key: key_id,
                detail: format!("invalid count '{count_str}'"),
            })?;
        if count > MAX_KEY_VALUES {
            return Err(GeoTiffImportError::InvalidKeyCount {
                line: line_no,
                key: key_id,
                detail: format!("count {count} exceeds {MAX_KEY_VALUES}"),
            });
        }

        let tag_type = TagType::from_i32(type_code(type_label)).ok_or_else(|| {
            GeoTiffImportError::UnsupportedKeyType {
                line: line_no,
                type_name: type_label.to_owned(),
            }
        })?;

        let value = match tag_type {
            TagType::Short => {
                if count != 1 {
                    return Err(GeoTiffImportError::InvalidKeyCount {
                        line: line_no,
                        key: key_id,
                        detail: format!("Short key requires count 1, got {count}"),
                    });
                }
                let val_i32 = value_code(key_id, rest);
                let Ok(val_u16) = u16::try_from(val_i32) else {
                    return Err(GeoTiffImportError::InvalidKeyValue {
                        line: line_no,
                        key: key_id,
                        detail: format!("unrecognized Short value '{rest}'"),
                    });
                };
                GeoKeyValue::Short(vec![val_u16])
            }
            TagType::Double => {
                if count == 0 {
                    return Err(GeoTiffImportError::InvalidKeyCount {
                        line: line_no,
                        key: key_id,
                        detail: String::from("Double key count must be at least 1"),
                    });
                }
                let mut doubles = Vec::with_capacity(count.min(256));
                push_double_tokens(line_no, key_id, rest, count, &mut doubles)?;
                while doubles.len() < count {
                    let Some((cont_line_no, cont_line)) = cursor.next_non_empty()? else {
                        return Err(GeoTiffImportError::UnexpectedEof {
                            section: "Keyed_Information",
                        });
                    };
                    if cont_line == "End_Of_Keys." {
                        return Err(GeoTiffImportError::InvalidKeyValue {
                            line: cont_line_no,
                            key: key_id,
                            detail: format!(
                                "expected {count} Double values, found {}",
                                doubles.len()
                            ),
                        });
                    }
                    push_double_tokens(cont_line_no, key_id, cont_line, count, &mut doubles)?;
                }
                GeoKeyValue::Double(doubles)
            }
            TagType::Ascii => {
                let inner = rest
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .ok_or_else(|| GeoTiffImportError::InvalidKeyValue {
                        line: line_no,
                        key: key_id,
                        detail: format!("Ascii value must be quoted, got '{rest}'"),
                    })?;
                let valid_len = count == inner.len() + 1 || (inner.is_empty() && count == 0);
                if !valid_len {
                    return Err(GeoTiffImportError::InvalidKeyCount {
                        line: line_no,
                        key: key_id,
                        detail: format!(
                            "Ascii count {count} does not match string length {} + 1",
                            inner.len()
                        ),
                    });
                }
                GeoKeyValue::Ascii(inner.to_owned())
            }
            _ => {
                return Err(GeoTiffImportError::UnsupportedKeyType {
                    line: line_no,
                    type_name: type_label.to_owned(),
                });
            }
        };

        match key_indices.entry(key_id) {
            Entry::Occupied(occ) => {
                meta.keys[*occ.get()].value = value;
            }
            Entry::Vacant(vac) => {
                if meta.keys.len() >= MAX_IMPORT_KEYS {
                    return Err(GeoTiffImportError::InvalidKeyCount {
                        line: line_no,
                        key: key_id,
                        detail: format!("key count exceeds limit {MAX_IMPORT_KEYS}"),
                    });
                }
                vac.insert(meta.keys.len());
                meta.keys.push(GeoKeyEntry { key: key_id, value });
            }
        }
    }
}

/// Parse `listgeo` / `geotifcp -g` metadata text into [`GeoTiffMetadata`].
pub fn gtif_import(input: &str) -> Result<GeoTiffMetadata, GeoTiffImportError> {
    gtif_import_lines(input.lines())
}

/// Parse `listgeo` / `geotifcp -g` metadata from an iterator of text lines into
/// [`GeoTiffMetadata`].
pub fn gtif_import_lines<'a, I>(lines: I) -> Result<GeoTiffMetadata, GeoTiffImportError>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut iter = lines.into_iter();
    let mut cursor = LineCursor::new(&mut iter);
    gtif_import_cursor(&mut cursor)
}

fn gtif_import_cursor(
    cursor: &mut LineCursor<'_, '_>,
) -> Result<GeoTiffMetadata, GeoTiffImportError> {
    let Some((hdr_line, hdr)) = cursor.next_non_empty()? else {
        return Err(GeoTiffImportError::EmptyInput);
    };
    if hdr != "Geotiff_Information:" {
        return Err(GeoTiffImportError::MissingHeader {
            line: hdr_line,
            found: hdr.to_owned(),
        });
    }

    let Some((ver_line, ver_str)) = cursor.next_non_empty()? else {
        return Err(GeoTiffImportError::UnexpectedEof {
            section: "Version header",
        });
    };
    let ver_val_str = ver_str
        .strip_prefix("Version:")
        .map(str::trim)
        .ok_or_else(|| GeoTiffImportError::InvalidVersion {
            line: ver_line,
            detail: format!("expected 'Version:', found '{ver_str}'"),
        })?;
    let version: u16 = ver_val_str
        .parse()
        .map_err(|_| GeoTiffImportError::InvalidVersion {
            line: ver_line,
            detail: format!("invalid Version number '{ver_val_str}'"),
        })?;
    if version != 1 {
        return Err(GeoTiffImportError::InvalidVersion {
            line: ver_line,
            detail: format!("unsupported GeoTIFF Version {version}"),
        });
    }

    let Some((rev_line, rev_str)) = cursor.next_non_empty()? else {
        return Err(GeoTiffImportError::UnexpectedEof {
            section: "Key_Revision header",
        });
    };
    let rev_val_str = rev_str
        .strip_prefix("Key_Revision:")
        .map(str::trim)
        .ok_or_else(|| GeoTiffImportError::InvalidVersion {
            line: rev_line,
            detail: format!("expected 'Key_Revision:', found '{rev_str}'"),
        })?;
    let (maj_str, min_str) =
        rev_val_str
            .split_once('.')
            .ok_or_else(|| GeoTiffImportError::InvalidVersion {
                line: rev_line,
                detail: format!("expected '<major>.<minor>' in '{rev_val_str}'"),
            })?;
    let key_revision: u16 =
        maj_str
            .trim()
            .parse()
            .map_err(|_| GeoTiffImportError::InvalidVersion {
                line: rev_line,
                detail: format!("invalid major revision '{maj_str}'"),
            })?;
    let minor_revision: u16 =
        min_str
            .trim()
            .parse()
            .map_err(|_| GeoTiffImportError::InvalidVersion {
                line: rev_line,
                detail: format!("invalid minor revision '{min_str}'"),
            })?;

    let mut meta = GeoTiffMetadata {
        version: GeoTiffVersion::new(version, key_revision, minor_revision),
        ..GeoTiffMetadata::default()
    };

    let Some((tags_line, tags_hdr)) = cursor.next_non_empty()? else {
        return Err(GeoTiffImportError::UnexpectedEof {
            section: "Tagged_Information",
        });
    };
    if tags_hdr != "Tagged_Information:" {
        return Err(GeoTiffImportError::InvalidSection {
            line: tags_line,
            detail: format!("expected 'Tagged_Information:', found '{tags_hdr}'"),
        });
    }
    parse_tag_section(cursor, &mut meta)?;

    let Some((keys_line, keys_hdr)) = cursor.next_non_empty()? else {
        return Err(GeoTiffImportError::UnexpectedEof {
            section: "Keyed_Information",
        });
    };
    if keys_hdr != "Keyed_Information:" {
        return Err(GeoTiffImportError::InvalidSection {
            line: keys_line,
            detail: format!("expected 'Keyed_Information:', found '{keys_hdr}'"),
        });
    }
    parse_key_section(cursor, &mut meta)?;

    let Some((end_line, end_hdr)) = cursor.next_non_empty()? else {
        return Err(GeoTiffImportError::UnexpectedEof {
            section: "End_Of_Geotiff.",
        });
    };
    if end_hdr != "End_Of_Geotiff." {
        return Err(GeoTiffImportError::InvalidSection {
            line: end_line,
            detail: format!("expected 'End_Of_Geotiff.', found '{end_hdr}'"),
        });
    }

    Ok(meta)
}
