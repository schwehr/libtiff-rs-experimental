// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust in-memory `SimpleTags` mechanism mirroring `geo_simpletags.h`
//! (`ST_Create`, `ST_SetKey`, `ST_GetKey`, `ST_TagType`, `GTIFSetSimpleTagsMethods`) (`S2-T05`).

use crate::host::{GeoTiffError, GeoTiffHost, TagData, TagType};

/// `SimpleTags` storage tag types matching `STT_SHORT`, `STT_DOUBLE`, `STT_ASCII` in `geo_simpletags.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimpleTagType {
    /// 16-bit unsigned integer array (`STT_SHORT = 1`).
    Short = 1,
    /// 64-bit IEEE floating-point array (`STT_DOUBLE = 2`).
    Double = 2,
    /// ASCII byte buffer (`STT_ASCII = 3`).
    Ascii = 3,
}

impl SimpleTagType {
    /// Converts a raw `STT_*` integer code into [`SimpleTagType`].
    #[must_use]
    pub const fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            1 => Some(Self::Short),
            2 => Some(Self::Double),
            3 => Some(Self::Ascii),
            _ => None,
        }
    }

    /// Returns the integer `STT_*` discriminant.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Converts [`SimpleTagType`] to [`TagType`].
    #[must_use]
    pub const fn to_tag_type(self) -> TagType {
        match self {
            Self::Short => TagType::Short,
            Self::Double => TagType::Double,
            Self::Ascii => TagType::Ascii,
        }
    }

    /// Converts a [`TagType`] into [`SimpleTagType`] if supported by `SimpleTags`.
    #[must_use]
    pub const fn from_tag_type(tt: TagType) -> Option<Self> {
        match tt {
            TagType::Short => Some(Self::Short),
            TagType::Double => Some(Self::Double),
            TagType::Ascii => Some(Self::Ascii),
            _ => None,
        }
    }
}

/// Owned value stored inside a [`SimpleTagKey`].
#[derive(Debug, Clone, PartialEq)]
pub enum SimpleTagValue {
    /// `STT_SHORT` values.
    Short(Vec<u16>),
    /// `STT_DOUBLE` values.
    Double(Vec<f64>),
    /// `STT_ASCII` raw bytes (including trailing NUL when stored via C-string convention).
    Ascii(Vec<u8>),
}

impl SimpleTagValue {
    /// Returns the [`SimpleTagType`] of this value.
    #[must_use]
    pub const fn simple_type(&self) -> SimpleTagType {
        match self {
            Self::Short(_) => SimpleTagType::Short,
            Self::Double(_) => SimpleTagType::Double,
            Self::Ascii(_) => SimpleTagType::Ascii,
        }
    }

    /// Returns the number of elements in this value.
    #[must_use]
    pub fn count(&self) -> usize {
        match self {
            Self::Short(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::Ascii(v) => v.len(),
        }
    }

    /// Converts this value into a [`TagData`] instance.
    #[must_use]
    pub fn to_tag_data(&self) -> TagData {
        match self {
            Self::Short(v) => TagData::Short(v.clone()),
            Self::Double(v) => TagData::Double(v.clone()),
            Self::Ascii(v) => TagData::Ascii(v.clone()),
        }
    }

    /// Attempts to construct a [`SimpleTagValue`] from a [`TagData`] instance.
    pub fn from_tag_data(data: TagData) -> Result<Self, GeoTiffError> {
        Self::from_tag_data_with_expected(data, TagType::Short)
    }

    fn from_tag_data_with_expected(data: TagData, expected: TagType) -> Result<Self, GeoTiffError> {
        match data {
            TagData::Short(v) => Ok(Self::Short(v)),
            TagData::Double(v) => Ok(Self::Double(v)),
            TagData::Ascii(v) => Ok(Self::Ascii(v)),
            other => Err(GeoTiffError::TypeMismatch {
                expected,
                actual: other.tag_type(),
            }),
        }
    }
}

/// Single tag entry stored inside [`SimpleTags`], matching `ST_KEY`.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleTagKey {
    /// TIFF tag identifier.
    pub tag: u16,
    /// Tag payload (`STT_SHORT`, `STT_DOUBLE`, or `STT_ASCII`).
    pub value: SimpleTagValue,
}

/// Pure-Rust in-memory `GeoTIFF` tag store mirroring `ST_TIFF` (`geo_simpletags.h`).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SimpleTags {
    keys: Vec<SimpleTagKey>,
}

impl SimpleTags {
    /// Creates an empty [`SimpleTags`] store (`ST_Create`).
    #[must_use]
    pub const fn create() -> Self {
        Self { keys: Vec::new() }
    }

    /// Returns the canonical [`SimpleTagType`] for a `GeoTIFF` tag ID (`ST_TagType`),
    /// returning `None` for non-GeoTIFF or unrecognized tags (matching `-1` in C).
    #[must_use]
    pub const fn tag_type(tag: u16) -> Option<SimpleTagType> {
        match tag {
            34735 => Some(SimpleTagType::Short),
            33550 | 33922 | 34264 | 34736 => Some(SimpleTagType::Double),
            34737 => Some(SimpleTagType::Ascii),
            _ => None,
        }
    }

    /// Inserts or replaces `tag` with `value` (`ST_SetKey`).
    pub fn set_key(&mut self, tag: u16, value: SimpleTagValue) -> Result<(), GeoTiffError> {
        if let Some(entry) = self.keys.iter_mut().find(|entry| entry.tag == tag) {
            entry.value = value;
        } else {
            self.keys.push(SimpleTagKey { tag, value });
        }
        Ok(())
    }

    /// Convenience helper to store a `SHORT` array for `tag`.
    pub fn set_shorts(&mut self, tag: u16, values: &[u16]) -> Result<(), GeoTiffError> {
        self.set_key(tag, SimpleTagValue::Short(values.to_vec()))
    }

    /// Convenience helper to store a `DOUBLE` array for `tag`.
    pub fn set_doubles(&mut self, tag: u16, values: &[f64]) -> Result<(), GeoTiffError> {
        self.set_key(tag, SimpleTagValue::Double(values.to_vec()))
    }

    /// Stores raw `ASCII` bytes for `tag` (matching `ST_SetKey(..., count > 0, STT_ASCII, ...)`).
    pub fn set_ascii_bytes(&mut self, tag: u16, bytes: &[u8]) -> Result<(), GeoTiffError> {
        self.set_key(tag, SimpleTagValue::Ascii(bytes.to_vec()))
    }

    /// Stores a NUL-terminated `ASCII` string for `tag`
    /// (matching `ST_SetKey(..., count == 0, STT_ASCII, cstr)`).
    pub fn set_ascii_cstr(&mut self, tag: u16, text: &str) -> Result<(), GeoTiffError> {
        let mut bytes = text.as_bytes().to_vec();
        if bytes.last() != Some(&0) {
            bytes.push(0);
        }
        self.set_key(tag, SimpleTagValue::Ascii(bytes))
    }

    /// Retrieves the stored value for `tag` (`ST_GetKey`).
    #[must_use]
    pub fn get_key(&self, tag: u16) -> Option<&SimpleTagValue> {
        self.keys
            .iter()
            .find(|entry| entry.tag == tag)
            .map(|entry| &entry.value)
    }

    /// Removes `tag` if present, returning `true` if removed.
    pub fn remove_key(&mut self, tag: u16) -> bool {
        if let Some(pos) = self.keys.iter().position(|entry| entry.tag == tag) {
            self.keys.remove(pos);
            true
        } else {
            false
        }
    }

    /// Returns the number of stored tags.
    #[must_use]
    pub fn key_count(&self) -> usize {
        self.keys.len()
    }

    /// Returns a slice of all stored [`SimpleTagKey`] entries in insertion order.
    #[must_use]
    pub fn keys(&self) -> &[SimpleTagKey] {
        &self.keys
    }
}

impl GeoTiffHost for SimpleTags {
    fn get_tag(&mut self, tag: u16) -> Result<Option<TagData>, GeoTiffError> {
        Ok(self.get_key(tag).map(SimpleTagValue::to_tag_data))
    }

    fn get_double_tag_into(
        &mut self,
        tag: u16,
        out: &mut [f64],
    ) -> Result<Option<usize>, GeoTiffError> {
        let Some(val) = self.get_key(tag) else {
            return Ok(None);
        };
        match val {
            SimpleTagValue::Double(vals) => {
                let copy_len = vals.len().min(out.len());
                out[..copy_len].copy_from_slice(&vals[..copy_len]);
                Ok(Some(vals.len()))
            }
            other => Err(GeoTiffError::TypeMismatch {
                expected: TagType::Double,
                actual: other.simple_type().to_tag_type(),
            }),
        }
    }

    fn set_tag(&mut self, tag: u16, data: TagData) -> Result<(), GeoTiffError> {
        let expected = Self::tag_type(tag).map_or(TagType::Short, SimpleTagType::to_tag_type);
        let val = SimpleTagValue::from_tag_data_with_expected(data, expected)?;
        self.set_key(tag, val)
    }

    fn remove_tag(&mut self, tag: u16) -> Result<bool, GeoTiffError> {
        Ok(self.remove_key(tag))
    }

    fn tag_type(&self, tag: u16) -> TagType {
        Self::tag_type(tag).map_or(TagType::Unknown, SimpleTagType::to_tag_type)
    }
}
