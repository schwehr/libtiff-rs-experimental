// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `SQLite` v3 record decoder, typed values, `SQLite` type affinity, and binary/collated comparisons.

use core::cmp::Ordering;
use core::ops::Bound;

use crate::error::{Result, SqliteError};
use crate::header::TextEncoding;
use crate::varint::decode_varint;

/// Dynamically typed `SQLite` column value decoded from a record payload.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// SQL `NULL` (serial type `0`, or `NaN` float normalized to `NULL` per `SQLite` spec).
    Null,
    /// 64-bit signed integer (serial types `1..=6`, `8`, `9`, or table `rowid`).
    Integer(i64),
    /// 64-bit IEEE-754 floating-point number (serial type `7`).
    Real(f64),
    /// Decoded UTF-8 string (serial type `>= 13` and odd).
    Text(String),
    /// Raw byte array (serial type `>= 12` and even).
    Blob(Vec<u8>),
}

impl Value {
    /// Return `true` if this value is [`Value::Null`].
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Borrow string slice if this value is [`Value::Text`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extract signed 64-bit integer if this value is [`Value::Integer`].
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(*i),
            _ => None,
        }
    }

    /// Extract floating-point value if this value is [`Value::Real`] or losslessly/directly numeric.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Real(f) => Some(*f),
            Self::Integer(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// Borrow byte slice if this value is [`Value::Blob`].
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Blob(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    /// Borrow this value as a zero-allocation [`ValueRef`].
    #[must_use]
    pub fn as_ref(&self) -> ValueRef<'_> {
        match self {
            Self::Null => ValueRef::Null,
            Self::Integer(i) => ValueRef::Integer(*i),
            Self::Real(f) => ValueRef::Real(*f),
            Self::Text(s) => ValueRef::Text(s.as_str()),
            Self::Blob(b) => ValueRef::Blob(b.as_slice()),
        }
    }
}

/// Borrowed `SQLite` value reference for zero-allocation key binding and comparisons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ValueRef<'a> {
    /// SQL `NULL`.
    Null,
    /// 64-bit signed integer.
    Integer(i64),
    /// 64-bit IEEE-754 floating-point number.
    Real(f64),
    /// UTF-8 string slice.
    Text(&'a str),
    /// Raw byte slice.
    Blob(&'a [u8]),
}

impl From<i64> for ValueRef<'_> {
    fn from(v: i64) -> Self {
        Self::Integer(v)
    }
}

impl From<i32> for ValueRef<'_> {
    fn from(v: i32) -> Self {
        Self::Integer(i64::from(v))
    }
}

impl From<f64> for ValueRef<'_> {
    fn from(v: f64) -> Self {
        if v.is_nan() {
            Self::Null
        } else {
            Self::Real(v)
        }
    }
}

impl<'a> From<&'a str> for ValueRef<'a> {
    fn from(v: &'a str) -> Self {
        Self::Text(v)
    }
}

impl<'a> From<&'a [u8]> for ValueRef<'a> {
    fn from(v: &'a [u8]) -> Self {
        Self::Blob(v)
    }
}

impl<'a> From<&'a Value> for ValueRef<'a> {
    fn from(v: &'a Value) -> Self {
        v.as_ref()
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Self::Integer(v)
    }
}

impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Self::Integer(i64::from(v))
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        if v.is_nan() {
            Self::Null
        } else {
            Self::Real(v)
        }
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::Text(v.to_owned())
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::Text(v)
    }
}

impl From<Vec<u8>> for Value {
    fn from(v: Vec<u8>) -> Self {
        Self::Blob(v)
    }
}

/// `SQLite` column type affinity determined from declared column type names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Affinity {
    /// `INTEGER` affinity (matches `"INT"` anywhere in declared type, e.g. `INTEGER_OR_TEXT`).
    Integer,
    /// `TEXT` affinity (`"CHAR"`, `"CLOB"`, or `"TEXT"`).
    Text,
    /// `BLOB` / `NONE` affinity (empty declared type or `"BLOB"`).
    Blob,
    /// `REAL` affinity (`"REAL"`, `"FLOA"`, or `"DOUB"`).
    Real,
    /// `NUMERIC` affinity (all other declared type names).
    Numeric,
}

fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

impl Affinity {
    /// Compute `SQLite` column affinity according to section 3.1 of the `SQLite` type affinity spec.
    #[must_use]
    pub fn from_declared_type(declared_type: &str) -> Self {
        if contains_ascii_ci(declared_type, "INT") {
            Self::Integer
        } else if contains_ascii_ci(declared_type, "CHAR")
            || contains_ascii_ci(declared_type, "CLOB")
            || contains_ascii_ci(declared_type, "TEXT")
        {
            Self::Text
        } else if declared_type.trim().is_empty() || contains_ascii_ci(declared_type, "BLOB") {
            Self::Blob
        } else if contains_ascii_ci(declared_type, "REAL")
            || contains_ascii_ci(declared_type, "FLOA")
            || contains_ascii_ci(declared_type, "DOUB")
        {
            Self::Real
        } else {
            Self::Numeric
        }
    }
}

/// Text collation used in B-tree index ordering and comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Collation {
    /// Raw code-unit binary order (`BINARY`, `SQLite` default).
    Binary,
    /// ASCII case-insensitive order (`NOCASE`).
    Nocase,
    /// Trailing ASCII spaces trimmed before `BINARY` comparison (`RTRIM`).
    Rtrim,
}

/// Index column sort direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOrder {
    /// Ascending (`ASC`, default).
    Asc,
    /// Descending (`DESC`).
    Desc,
}

pub(crate) enum CoercedKey<'a> {
    Borrowed(ValueRef<'a>),
    OwnedText(String),
}

impl CoercedKey<'_> {
    #[inline]
    pub(crate) fn as_ref(&self) -> ValueRef<'_> {
        match self {
            Self::Borrowed(v) => *v,
            Self::OwnedText(s) => ValueRef::Text(s.as_str()),
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) fn apply_affinity_key(value: ValueRef<'_>, affinity: Affinity) -> CoercedKey<'_> {
    match (affinity, value) {
        (Affinity::Integer | Affinity::Numeric, ValueRef::Text(s)) => {
            let trimmed = s.trim();
            if let Ok(i) = trimmed.parse::<i64>() {
                return CoercedKey::Borrowed(ValueRef::Integer(i));
            }
            if let Ok(f) = trimmed.parse::<f64>()
                && f.is_finite()
            {
                if affinity == Affinity::Integer
                    && f.fract() == 0.0
                    && (-9_223_372_036_854_775_808.0_f64..9_223_372_036_854_775_808.0_f64)
                        .contains(&f)
                {
                    return CoercedKey::Borrowed(ValueRef::Integer(f as i64));
                }
                return CoercedKey::Borrowed(ValueRef::Real(f));
            }
            CoercedKey::Borrowed(value)
        }
        (Affinity::Integer, ValueRef::Real(f)) => {
            if f.is_finite()
                && f.fract() == 0.0
                && (-9_223_372_036_854_775_808.0_f64..9_223_372_036_854_775_808.0_f64).contains(&f)
            {
                CoercedKey::Borrowed(ValueRef::Integer(f as i64))
            } else {
                CoercedKey::Borrowed(value)
            }
        }
        (Affinity::Real, ValueRef::Text(s)) => {
            if let Ok(f) = s.trim().parse::<f64>()
                && f.is_finite()
            {
                return CoercedKey::Borrowed(ValueRef::Real(f));
            }
            CoercedKey::Borrowed(value)
        }
        (Affinity::Text, ValueRef::Integer(i)) => CoercedKey::OwnedText(i.to_string()),
        (Affinity::Text, ValueRef::Real(f)) => CoercedKey::OwnedText(format!("{f}")),
        _ => CoercedKey::Borrowed(value),
    }
}

/// Apply `SQLite` comparison affinity coercion to an operand value against a target column affinity.
#[must_use]
pub fn apply_affinity(value: &Value, affinity: Affinity) -> Value {
    match apply_affinity_key(value.as_ref(), affinity) {
        CoercedKey::OwnedText(s) => Value::Text(s),
        CoercedKey::Borrowed(vref) => match vref {
            ValueRef::Null => Value::Null,
            ValueRef::Integer(i) => Value::Integer(i),
            ValueRef::Real(f) => Value::Real(f),
            ValueRef::Text(_) | ValueRef::Blob(_) => value.clone(),
        },
    }
}

/// Exact comparison of a 64-bit signed integer and a finite `f64` without 2^53 rounding errors.
#[allow(clippy::cast_possible_truncation)]
fn cmp_int_float(int_val: i64, float_val: f64) -> Ordering {
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
    if float_val < -TWO_POW_63 {
        return Ordering::Greater;
    }
    if float_val >= TWO_POW_63 {
        return Ordering::Less;
    }
    let truncated = float_val as i64;
    match int_val.cmp(&truncated) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            let frac = float_val.fract();
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

#[inline]
fn cmp_text(a: &str, b: &str, collation: Collation, encoding: TextEncoding) -> Ordering {
    match collation {
        Collation::Binary => match encoding {
            TextEncoding::Utf8 => a.as_bytes().cmp(b.as_bytes()),
            TextEncoding::Utf16Le => a
                .encode_utf16()
                .map(u16::swap_bytes)
                .cmp(b.encode_utf16().map(u16::swap_bytes)),
            TextEncoding::Utf16Be => a.encode_utf16().cmp(b.encode_utf16()),
        },
        Collation::Nocase => {
            let mut ia = a.bytes().map(|c| c.to_ascii_lowercase());
            let mut ib = b.bytes().map(|c| c.to_ascii_lowercase());
            loop {
                match (ia.next(), ib.next()) {
                    (Some(ca), Some(cb)) if ca == cb => {}
                    (Some(ca), Some(cb)) => return ca.cmp(&cb),
                    (None, Some(_)) => return Ordering::Less,
                    (Some(_), None) => return Ordering::Greater,
                    (None, None) => return Ordering::Equal,
                }
            }
        }
        Collation::Rtrim => {
            let ta = a.trim_end_matches(' ');
            let tb = b.trim_end_matches(' ');
            ta.as_bytes().cmp(tb.as_bytes())
        }
    }
}

#[inline]
fn storage_rank(v: ValueRef<'_>) -> u8 {
    match v {
        ValueRef::Null => 0,
        ValueRef::Real(f) if f.is_nan() => 0,
        ValueRef::Integer(_) | ValueRef::Real(_) => 1,
        ValueRef::Text(_) => 2,
        ValueRef::Blob(_) => 3,
    }
}

/// Compare two [`ValueRef`] items using `SQLite` B-tree storage-class ordering and collation.
#[must_use]
#[inline]
pub fn cmp_value_refs(
    a: ValueRef<'_>,
    b: ValueRef<'_>,
    collation: Collation,
    encoding: TextEncoding,
) -> Ordering {
    let ra = storage_rank(a);
    let rb = storage_rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    if ra == 0 {
        return Ordering::Equal;
    }
    match (a, b) {
        (ValueRef::Integer(x), ValueRef::Integer(y)) => x.cmp(&y),
        (ValueRef::Real(x), ValueRef::Real(y)) => {
            if x == 0.0 && y == 0.0 {
                Ordering::Equal
            } else {
                x.total_cmp(&y)
            }
        }
        (ValueRef::Integer(x), ValueRef::Real(y)) => cmp_int_float(x, y),
        (ValueRef::Real(x), ValueRef::Integer(y)) => cmp_int_float(y, x).reverse(),
        (ValueRef::Text(x), ValueRef::Text(y)) => cmp_text(x, y, collation, encoding),
        (ValueRef::Blob(x), ValueRef::Blob(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}

/// Compare two [`Value`] items using `SQLite` B-tree storage-class ordering and collation.
#[must_use]
pub fn cmp_values(a: &Value, b: &Value, collation: Collation, encoding: TextEncoding) -> Ordering {
    cmp_value_refs(a.as_ref(), b.as_ref(), collation, encoding)
}

/// Compare two borrowed values in B-tree index order respecting [`SortOrder`].
#[must_use]
#[inline]
pub fn cmp_index_value_ref(
    a: ValueRef<'_>,
    b: ValueRef<'_>,
    collation: Collation,
    order: SortOrder,
    encoding: TextEncoding,
) -> Ordering {
    let ord = cmp_value_refs(a, b, collation, encoding);
    match order {
        SortOrder::Asc => ord,
        SortOrder::Desc => ord.reverse(),
    }
}

/// Compare two values in B-tree index order respecting [`SortOrder`].
#[must_use]
pub fn cmp_index_value(
    a: &Value,
    b: &Value,
    collation: Collation,
    order: SortOrder,
    encoding: TextEncoding,
) -> Ordering {
    cmp_index_value_ref(a.as_ref(), b.as_ref(), collation, order, encoding)
}

#[inline]
fn decode_text_ref<'a>(
    bytes: &'a [u8],
    encoding: TextEncoding,
    utf16_scratch: &'a mut String,
) -> Result<&'a str> {
    match encoding {
        TextEncoding::Utf8 => core::str::from_utf8(bytes)
            .map_err(|e| SqliteError::CorruptRecord(format!("invalid UTF-8 text: {e}"))),
        TextEncoding::Utf16Le | TextEncoding::Utf16Be => {
            if !bytes.len().is_multiple_of(2) {
                return Err(SqliteError::CorruptRecord(format!(
                    "odd byte length {} for UTF-16 text",
                    bytes.len()
                )));
            }
            utf16_scratch.clear();
            let units = bytes.chunks_exact(2).map(|chunk| {
                if encoding == TextEncoding::Utf16Le {
                    u16::from_le_bytes([chunk[0], chunk[1]])
                } else {
                    u16::from_be_bytes([chunk[0], chunk[1]])
                }
            });
            for ch in char::decode_utf16(units) {
                let c = ch
                    .map_err(|e| SqliteError::CorruptRecord(format!("invalid UTF-16 text: {e}")))?;
                utf16_scratch.push(c);
            }
            Ok(utf16_scratch.as_str())
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn parse_record_header(payload: &[u8]) -> Result<(usize, usize)> {
    let (hdr_len_u64, hdr_pos) = decode_varint(payload)?;
    if hdr_len_u64 < hdr_pos as u64 || hdr_len_u64 > payload.len() as u64 {
        return Err(SqliteError::CorruptRecord(format!(
            "invalid record header length {hdr_len_u64} for payload len {}",
            payload.len()
        )));
    }
    Ok((hdr_len_u64 as usize, hdr_pos))
}

#[inline]
fn read_serial_field<'a>(
    st: u64,
    payload: &'a [u8],
    body_pos: &mut usize,
    decode_text: bool,
    encoding: TextEncoding,
    utf16_scratch: &'a mut String,
) -> Result<ValueRef<'a>> {
    match st {
        0 => Ok(ValueRef::Null),
        1 => {
            let slice = take_slice(payload, body_pos, 1)?;
            Ok(ValueRef::Integer(i64::from(slice[0].cast_signed())))
        }
        2 => {
            let slice = take_slice(payload, body_pos, 2)?;
            Ok(ValueRef::Integer(i64::from(i16::from_be_bytes([
                slice[0], slice[1],
            ]))))
        }
        3 => {
            let slice = take_slice(payload, body_pos, 3)?;
            let raw = (i32::from(slice[0]) << 24)
                | (i32::from(slice[1]) << 16)
                | (i32::from(slice[2]) << 8);
            Ok(ValueRef::Integer(i64::from(raw >> 8)))
        }
        4 => {
            let slice = take_slice(payload, body_pos, 4)?;
            Ok(ValueRef::Integer(i64::from(i32::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3],
            ]))))
        }
        5 => {
            let slice = take_slice(payload, body_pos, 6)?;
            let raw = (i64::from(slice[0]) << 56)
                | (i64::from(slice[1]) << 48)
                | (i64::from(slice[2]) << 40)
                | (i64::from(slice[3]) << 32)
                | (i64::from(slice[4]) << 24)
                | (i64::from(slice[5]) << 16);
            Ok(ValueRef::Integer(raw >> 16))
        }
        6 => {
            let slice = take_slice(payload, body_pos, 8)?;
            Ok(ValueRef::Integer(i64::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ])))
        }
        7 => {
            let slice = take_slice(payload, body_pos, 8)?;
            let v = f64::from_be_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]);
            if v.is_nan() {
                Ok(ValueRef::Null)
            } else {
                Ok(ValueRef::Real(v))
            }
        }
        8 => Ok(ValueRef::Integer(0)),
        9 => Ok(ValueRef::Integer(1)),
        10 | 11 => Err(SqliteError::CorruptRecord(format!(
            "reserved serial type {st} in record"
        ))),
        n if n % 2 == 0 => {
            let slice = take_slice_u64(payload, body_pos, (n - 12) / 2)?;
            Ok(ValueRef::Blob(slice))
        }
        n => {
            let slice = take_slice_u64(payload, body_pos, (n - 13) / 2)?;
            if decode_text {
                Ok(ValueRef::Text(decode_text_ref(
                    slice,
                    encoding,
                    utf16_scratch,
                )?))
            } else {
                Ok(ValueRef::Null)
            }
        }
    }
}

/// Decode a complete `SQLite` record payload into typed [`Value`] columns.
pub fn decode_record(payload: &[u8], encoding: TextEncoding) -> Result<Vec<Value>> {
    let (hdr_len, mut hdr_pos) = parse_record_header(payload)?;
    let mut body_pos = hdr_len;
    let mut values = Vec::with_capacity((hdr_len - hdr_pos).min(64));
    let mut utf16_scratch = String::new();

    while hdr_pos < hdr_len {
        let (st, used) = decode_varint(&payload[hdr_pos..hdr_len])?;
        hdr_pos += used;
        let vref = read_serial_field(
            st,
            payload,
            &mut body_pos,
            true,
            encoding,
            &mut utf16_scratch,
        )?;
        let val = match vref {
            ValueRef::Null => Value::Null,
            ValueRef::Integer(i) => Value::Integer(i),
            ValueRef::Real(f) => Value::Real(f),
            ValueRef::Text(s) => Value::Text(s.to_owned()),
            ValueRef::Blob(b) => Value::Blob(b.to_vec()),
        };
        values.push(val);
    }

    if body_pos != payload.len() {
        return Err(SqliteError::CorruptRecord(format!(
            "record body consumed {body_pos} bytes but payload length is {}",
            payload.len()
        )));
    }
    Ok(values)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ProjectionStep {
    pub(crate) phys_col: usize,
    pub(crate) out_slot: usize,
    pub(crate) is_rowid_alias: bool,
    pub(crate) needs_real_affinity: bool,
}

#[inline]
fn assign_projected_value(dst: &mut Value, vref: ValueRef<'_>, needs_real_affinity: bool) {
    match vref {
        ValueRef::Null => *dst = Value::Null,
        ValueRef::Integer(i) => {
            if needs_real_affinity {
                #[allow(clippy::cast_precision_loss)]
                {
                    *dst = Value::Real(i as f64);
                }
            } else {
                *dst = Value::Integer(i);
            }
        }
        ValueRef::Real(f) => *dst = Value::Real(f),
        ValueRef::Text(s) => {
            if let Value::Text(existing) = dst {
                existing.clear();
                existing.push_str(s);
            } else {
                *dst = Value::Text(s.to_owned());
            }
        }
        ValueRef::Blob(b) => {
            if let Value::Blob(existing) = dst {
                existing.clear();
                existing.extend_from_slice(b);
            } else {
                *dst = Value::Blob(b.to_vec());
            }
        }
    }
}

pub(crate) fn decode_projected_into(
    payload: &[u8],
    encoding: TextEncoding,
    steps: &[ProjectionStep],
    rowid: Option<i64>,
    out: &mut [Value],
) -> Result<()> {
    if steps.is_empty() {
        return Ok(());
    }
    let (hdr_len, mut hdr_pos) = parse_record_header(payload)?;
    let mut body_pos = hdr_len;
    let mut utf16_scratch = String::new();
    let mut step_idx = 0;
    let mut phys_col = 0;

    while step_idx < steps.len() && hdr_pos < hdr_len {
        let (st, used) = decode_varint(&payload[hdr_pos..hdr_len])?;
        hdr_pos += used;
        let wanted = steps[step_idx].phys_col == phys_col;
        let decode_text = wanted && !steps[step_idx].is_rowid_alias;
        let vref = read_serial_field(
            st,
            payload,
            &mut body_pos,
            decode_text,
            encoding,
            &mut utf16_scratch,
        )?;
        while step_idx < steps.len() && steps[step_idx].phys_col == phys_col {
            let step = steps[step_idx];
            let effective = if step.is_rowid_alias
                && let Some(rid) = rowid
            {
                ValueRef::Integer(rid)
            } else {
                vref
            };
            assign_projected_value(&mut out[step.out_slot], effective, step.needs_real_affinity);
            step_idx += 1;
        }
        phys_col += 1;
    }

    while step_idx < steps.len() {
        let step = steps[step_idx];
        let fallback = if step.is_rowid_alias
            && let Some(rid) = rowid
        {
            ValueRef::Integer(rid)
        } else {
            ValueRef::Null
        };
        assign_projected_value(&mut out[step.out_slot], fallback, step.needs_real_affinity);
        step_idx += 1;
    }
    Ok(())
}

pub(crate) fn decode_trailing_rowid(
    payload: &[u8],
    page: u32,
    encoding: TextEncoding,
) -> Result<i64> {
    let (hdr_len, mut hdr_pos) = parse_record_header(payload)?;
    let mut body_pos = hdr_len;
    let mut utf16_scratch = String::new();
    let mut last = None;
    while hdr_pos < hdr_len {
        let (st, used) = decode_varint(&payload[hdr_pos..hdr_len])?;
        hdr_pos += used;
        let vref = read_serial_field(
            st,
            payload,
            &mut body_pos,
            false,
            encoding,
            &mut utf16_scratch,
        )?;
        last = Some(vref);
    }
    if let Some(ValueRef::Integer(rid)) = last {
        Ok(rid)
    } else {
        Err(SqliteError::CorruptPage {
            page,
            detail: "secondary index entry missing trailing integer rowid".to_owned(),
        })
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cmp_raw_field_against_target(
    st: u64,
    payload: &[u8],
    body_pos: &mut usize,
    target: ValueRef<'_>,
    coll: Collation,
    ord: SortOrder,
    encoding: TextEncoding,
    utf16_scratch: &mut String,
) -> Result<Ordering> {
    if encoding == TextEncoding::Utf8
        && coll == Collation::Binary
        && st >= 13
        && st % 2 == 1
        && let ValueRef::Text(target_s) = target
    {
        let slice = take_slice_u64(payload, body_pos, (st - 13) / 2)?;
        let c = slice.cmp(target_s.as_bytes());
        return Ok(match ord {
            SortOrder::Asc => c,
            SortOrder::Desc => c.reverse(),
        });
    }
    let actual = read_serial_field(st, payload, body_pos, true, encoding, utf16_scratch)?;
    Ok(cmp_index_value_ref(actual, target, coll, ord, encoding))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmp_record_against_bounds_raw(
    payload: &[u8],
    prefix: &[ValueRef<'_>],
    lower_next: Option<(Bound<ValueRef<'_>>, Collation, SortOrder)>,
    collations: &[Collation],
    orders: &[SortOrder],
    encoding: TextEncoding,
    utf16_scratch: &mut String,
) -> Result<Ordering> {
    let (hdr_len, mut hdr_pos) = parse_record_header(payload)?;
    let mut body_pos = hdr_len;

    for (idx, &target) in prefix.iter().enumerate() {
        if hdr_pos >= hdr_len {
            return Ok(Ordering::Less);
        }
        let (st, used) = decode_varint(&payload[hdr_pos..hdr_len])?;
        hdr_pos += used;
        let coll = collations.get(idx).copied().unwrap_or(Collation::Binary);
        let ord = orders.get(idx).copied().unwrap_or(SortOrder::Asc);
        let c = cmp_raw_field_against_target(
            st,
            payload,
            &mut body_pos,
            target,
            coll,
            ord,
            encoding,
            utf16_scratch,
        )?;
        if c != Ordering::Equal {
            return Ok(c);
        }
    }

    let Some((bound, coll, ord)) = lower_next else {
        return Ok(Ordering::Equal);
    };
    let (excluded, bound_val) = match bound {
        Bound::Included(v) => (false, v),
        Bound::Excluded(v) => (true, v),
        Bound::Unbounded => return Ok(Ordering::Greater),
    };
    if hdr_pos >= hdr_len {
        return Ok(Ordering::Greater);
    }
    let (st, _) = decode_varint(&payload[hdr_pos..hdr_len])?;
    let cmp = cmp_raw_field_against_target(
        st,
        payload,
        &mut body_pos,
        bound_val,
        coll,
        ord,
        encoding,
        utf16_scratch,
    )?;
    let is_before = cmp == Ordering::Less || (excluded && cmp == Ordering::Equal);
    Ok(if is_before {
        Ordering::Less
    } else {
        Ordering::Greater
    })
}

fn take_slice<'a>(payload: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8]> {
    take_slice_u64(payload, pos, len as u64)
}

#[allow(clippy::cast_possible_truncation)]
fn take_slice_u64<'a>(payload: &'a [u8], pos: &mut usize, len_u64: u64) -> Result<&'a [u8]> {
    let rem = (payload.len() - *pos) as u64;
    if len_u64 > rem {
        return Err(SqliteError::CorruptRecord(format!(
            "record value needs {len_u64} bytes at {}, payload len is {}",
            *pos,
            payload.len()
        )));
    }
    let end = *pos + len_u64 as usize;
    let slice = &payload[*pos..end];
    *pos = end;
    Ok(slice)
}
