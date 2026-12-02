// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `GeoKey` Directory 1.0 (`1.1.0`) and OGC `GeoTIFF` 1.1 (`1.1.1`) parser,
//! key accessors/mutators, and binary tag serializer (`S2-T06`).

use crate::host::{ErrorCallback, ErrorLevel, GeoTiffError, GeoTiffHost, TagData, TagType};
use crate::xtiff::tags;

/// Current `GeoKey` directory structure version (`GvCurrentVersion = 1`).
pub const GV_CURRENT_VERSION: u16 = 1;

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

/// Largest possible `GeoKey` ID (`65535`).
pub const MAX_KEY_INDEX: u16 = 65535;
/// Maximum number of `GeoKeys` permitted per directory (`MAX_KEYS = 100`).
pub const MAX_KEYS: usize = 100;
/// Maximum number of values permitted in a single `GeoKey` or param array (`MAX_VALUES = 1000`).
pub const MAX_VALUES: usize = 1000;

/// 4-short header of `GeoKeyDirectoryTag (34735)` matching C `KeyHeader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyHeader {
    /// Directory version (`1`).
    pub version: u16,
    /// Key major revision (`1`).
    pub rev_major: u16,
    /// Key minor revision (`0` for `GeoTIFF` 1.0, `1` for OGC 1.1).
    pub rev_minor: u16,
    /// Number of `KeyEntry` records following the header.
    pub num_keys: u16,
}

/// 4-short key entry inside `GeoKeyDirectoryTag (34735)` matching C `KeyEntry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyEntry {
    /// `GeoKey` numeric ID.
    pub key: u16,
    /// TIFF tag storing values (`0` = inline `SHORT`, `34735`, `34736`, or `34737`).
    pub tiff_tag_location: u16,
    /// Number of values (`1` for inline `SHORT`).
    pub count: u16,
    /// Inline value (when `tiff_tag_location == 0`) or 0-based index into storage tag.
    pub value_offset: u16,
}

/// Metadata returned by [`GeoTiff::key_info`] matching `GTIFKeyInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyInfo {
    /// Number of values (for `Ascii`, includes the 1-byte NUL / `|` terminator).
    pub count: usize,
    /// Single-element byte width matching `_gtiff_size[]` (`2`, `8`, or `1`).
    pub element_size: usize,
    /// `GeoTIFF` [`TagType`] (`Short`, `Double`, or `Ascii`).
    pub tag_type: TagType,
}

/// Typed value stored for a single `GeoKey`.
#[derive(Debug, Clone, PartialEq)]
pub enum GeoKeyValue {
    /// One or more unsigned 16-bit integer values.
    Short(Vec<u16>),
    /// One or more IEEE 754 `f64` values.
    Double(Vec<f64>),
    /// Raw ASCII bytes without trailing `|` or NUL terminator.
    Ascii(Vec<u8>),
}

impl GeoKeyValue {
    /// Returns the [`TagType`] for this value.
    #[must_use]
    pub const fn tag_type(&self) -> TagType {
        match self {
            Self::Short(_) => TagType::Short,
            Self::Double(_) => TagType::Double,
            Self::Ascii(_) => TagType::Ascii,
        }
    }

    /// Returns the value count (`bytes.len() + 1` for `Ascii` matching `GTIFKeyInfo`).
    #[must_use]
    pub fn info_count(&self) -> usize {
        match self {
            Self::Short(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::Ascii(b) => b.len() + 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct StoredKey {
    key: u16,
    value: GeoKeyValue,
}

/// Stateful `GeoTIFF` key directory reader/writer backed by a [`GeoTiffHost`].
pub struct GeoTiff<'a> {
    host: Box<dyn GeoTiffHost + 'a>,
    version: u16,
    rev_major: u16,
    rev_minor: u16,
    keys: Vec<StoredKey>,
    modified: bool,
    error_callback: Option<ErrorCallback>,
}

impl<'a> GeoTiff<'a> {
    /// Opens or initializes a [`GeoTiff`] directory from `host`, parsing existing
    /// `34735`/`34736`/`34737` tags if present or starting empty at version `1.1.0`.
    pub fn new(host: impl GeoTiffHost + 'a) -> Result<Self, GeoTiffError> {
        Self::from_boxed(Box::new(host), None)
    }

    /// Opens or initializes a [`GeoTiff`] directory with an optional diagnostic [`ErrorCallback`].
    pub fn new_with_error_handler(
        host: impl GeoTiffHost + 'a,
        error_callback: Option<ErrorCallback>,
    ) -> Result<Self, GeoTiffError> {
        Self::from_boxed(Box::new(host), error_callback)
    }

    /// Non-generic constructor backing [`GeoTiff::new`] and [`GeoTiff::new_with_error_handler`].
    pub fn from_boxed(
        host: Box<dyn GeoTiffHost + 'a>,
        error_callback: Option<ErrorCallback>,
    ) -> Result<Self, GeoTiffError> {
        let mut gtif = Self {
            host,
            version: GEOTIFF_SPEC_1_0_VERSION,
            rev_major: GEOTIFF_SPEC_1_0_KEY_REVISION,
            rev_minor: GEOTIFF_SPEC_1_0_MINOR_REVISION,
            keys: Vec::new(),
            modified: false,
            error_callback,
        };
        gtif.read_keys()?;
        Ok(gtif)
    }

    /// Returns a shared reference to the underlying host.
    #[must_use]
    pub fn host(&self) -> &dyn GeoTiffHost {
        &*self.host
    }

    /// Returns a mutable reference to the underlying host.
    pub fn host_mut(&mut self) -> &mut dyn GeoTiffHost {
        &mut *self.host
    }

    /// Consumes `self` and returns the boxed host.
    #[must_use]
    pub fn into_host(self) -> Box<dyn GeoTiffHost + 'a> {
        self.host
    }

    /// Sets the `GeoKey` directory header version numbers (`GTIFSetVersionNumbers`),
    /// e.g. `(1, 1, 0)` for `GeoTIFF` 1.0 or `(1, 1, 1)` for OGC `GeoTIFF` 1.1.
    pub fn set_version_numbers(
        &mut self,
        version: u16,
        key_revision: u16,
        minor_revision: u16,
    ) -> Result<(), GeoTiffError> {
        if version != GV_CURRENT_VERSION {
            return Err(GeoTiffError::UnsupportedVersion(version));
        }
        self.version = version;
        self.rev_major = key_revision;
        self.rev_minor = minor_revision;
        self.modified = true;
        Ok(())
    }

    /// Convenience helper selecting `GeoTIFF` 1.0 version triplet `(1, 1, 0)`.
    pub fn set_version_1_0(&mut self) -> Result<(), GeoTiffError> {
        self.set_version_numbers(
            GEOTIFF_SPEC_1_0_VERSION,
            GEOTIFF_SPEC_1_0_KEY_REVISION,
            GEOTIFF_SPEC_1_0_MINOR_REVISION,
        )
    }

    /// Convenience helper selecting OGC `GeoTIFF` 1.1 version triplet `(1, 1, 1)`.
    pub fn set_version_1_1(&mut self) -> Result<(), GeoTiffError> {
        self.set_version_numbers(
            GEOTIFF_SPEC_1_1_VERSION,
            GEOTIFF_SPEC_1_1_KEY_REVISION,
            GEOTIFF_SPEC_1_1_MINOR_REVISION,
        )
    }

    /// Returns `([version, rev_major, rev_minor], key_count)` matching `GTIFDirectoryInfo`.
    #[must_use]
    pub fn directory_info(&self) -> ([u16; 3], usize) {
        (
            [self.version, self.rev_major, self.rev_minor],
            self.keys.len(),
        )
    }

    /// Returns metadata for `key` if present, matching `GTIFKeyInfo`.
    #[must_use]
    pub fn key_info(&self, key: u16) -> Option<KeyInfo> {
        let value = self.key_value(key)?;
        let tag_type = value.tag_type();
        Some(KeyInfo {
            count: value.info_count(),
            element_size: tag_type.byte_size(),
            tag_type,
        })
    }

    /// Borrows the stored [`GeoKeyValue`] for `key` in O(log N) without allocating.
    #[must_use]
    pub fn key_value(&self, key: u16) -> Option<&GeoKeyValue> {
        let idx = self
            .keys
            .binary_search_by_key(&key, |entry| entry.key)
            .ok()?;
        Some(&self.keys[idx].value)
    }

    /// Returns the first `SHORT` value for `key` in O(log N) without allocating or error callbacks.
    #[must_use]
    pub fn key_get_short_first(&self, key: u16) -> Option<u16> {
        match self.key_value(key)? {
            GeoKeyValue::Short(v) => v.first().copied(),
            _ => None,
        }
    }

    /// Returns an iterator over `(key_id, &GeoKeyValue)` sorted in key order.
    pub fn keys(&self) -> impl Iterator<Item = (u16, &GeoKeyValue)> {
        self.keys.iter().map(|entry| (entry.key, &entry.value))
    }

    fn find_key_idx(&self, key: u16) -> Result<usize, GeoTiffError> {
        self.keys
            .binary_search_by_key(&key, |entry| entry.key)
            .map_err(|_| GeoTiffError::KeyNotFound(key))
    }

    fn type_mismatch(
        error_callback: &mut Option<ErrorCallback>,
        key: u16,
        expected: TagType,
        actual: TagType,
    ) -> GeoTiffError {
        if let Some(cb) = error_callback {
            cb(
                ErrorLevel::Warning,
                &format!("Expected key {key} to be {expected:?}, got {actual:?}"),
            );
        }
        GeoTiffError::TypeMismatch { expected, actual }
    }

    /// Retrieves a sliced [`GeoKeyValue`] for `key` (`GTIFKeyGet`).
    ///
    /// For `Short` and `Double`, reads up to `count` values starting at `index`.
    /// For `Ascii`, returns the bytes starting at `index` (clamped to `count`).
    pub fn key_get(
        &mut self,
        key: u16,
        index: usize,
        count: usize,
    ) -> Result<GeoKeyValue, GeoTiffError> {
        if count == 0 {
            return Err(GeoTiffError::InvalidArgument("count must be > 0"));
        }
        let idx = self.find_key_idx(key)?;
        match &self.keys[idx].value {
            GeoKeyValue::Short(v) => {
                Ok(GeoKeyValue::Short(checked_slice(v, index, count)?.to_vec()))
            }
            GeoKeyValue::Double(v) => Ok(GeoKeyValue::Double(
                checked_slice(v, index, count)?.to_vec(),
            )),
            GeoKeyValue::Ascii(b) => {
                if b.is_empty() && index == 0 {
                    Ok(GeoKeyValue::Ascii(Vec::new()))
                } else {
                    Ok(GeoKeyValue::Ascii(checked_slice(b, index, count)?.to_vec()))
                }
            }
        }
    }

    /// Borrows a slice of `SHORT` values for `key` starting at `index` without allocating.
    pub fn key_get_short_slice(
        &mut self,
        key: u16,
        index: usize,
        count: usize,
    ) -> Result<&[u16], GeoTiffError> {
        if count == 0 {
            return Err(GeoTiffError::InvalidArgument("count must be > 0"));
        }
        let idx = self.find_key_idx(key)?;
        match &self.keys[idx].value {
            GeoKeyValue::Short(v) => checked_slice(v, index, count),
            other => {
                let actual = other.tag_type();
                Err(Self::type_mismatch(
                    &mut self.error_callback,
                    key,
                    TagType::Short,
                    actual,
                ))
            }
        }
    }

    /// Copies up to `out.len()` `SHORT` values for `key` starting at `index` into `out`
    /// without heap allocation, returning the number of elements copied.
    pub fn key_get_short_into(
        &mut self,
        key: u16,
        index: usize,
        out: &mut [u16],
    ) -> Result<usize, GeoTiffError> {
        let slice = self.key_get_short_slice(key, index, out.len())?;
        let len = slice.len();
        out[..len].copy_from_slice(slice);
        Ok(len)
    }

    /// Reads `SHORT` values for `key` starting at `index` (`GTIFKeyGetSHORT`).
    pub fn key_get_short(
        &mut self,
        key: u16,
        index: usize,
        count: usize,
    ) -> Result<Vec<u16>, GeoTiffError> {
        self.key_get_short_slice(key, index, count)
            .map(<[u16]>::to_vec)
    }

    /// Borrows a slice of `DOUBLE` values for `key` starting at `index` without allocating.
    pub fn key_get_double_slice(
        &mut self,
        key: u16,
        index: usize,
        count: usize,
    ) -> Result<&[f64], GeoTiffError> {
        if count == 0 {
            return Err(GeoTiffError::InvalidArgument("count must be > 0"));
        }
        let idx = self.find_key_idx(key)?;
        match &self.keys[idx].value {
            GeoKeyValue::Double(v) => checked_slice(v, index, count),
            other => {
                let actual = other.tag_type();
                Err(Self::type_mismatch(
                    &mut self.error_callback,
                    key,
                    TagType::Double,
                    actual,
                ))
            }
        }
    }

    /// Copies up to `out.len()` `DOUBLE` values for `key` starting at `index` into `out`
    /// without heap allocation, returning the number of elements copied.
    pub fn key_get_double_into(
        &mut self,
        key: u16,
        index: usize,
        out: &mut [f64],
    ) -> Result<usize, GeoTiffError> {
        let slice = self.key_get_double_slice(key, index, out.len())?;
        let len = slice.len();
        out[..len].copy_from_slice(slice);
        Ok(len)
    }

    /// Reads `DOUBLE` values for `key` starting at `index` (`GTIFKeyGetDOUBLE`).
    pub fn key_get_double(
        &mut self,
        key: u16,
        index: usize,
        count: usize,
    ) -> Result<Vec<f64>, GeoTiffError> {
        self.key_get_double_slice(key, index, count)
            .map(<[f64]>::to_vec)
    }

    /// Borrows the raw `ASCII` bytes (without trailing `|` or NUL) of `key` without allocating.
    pub fn key_get_ascii_slice(&mut self, key: u16) -> Result<&[u8], GeoTiffError> {
        let idx = self.find_key_idx(key)?;
        match &self.keys[idx].value {
            GeoKeyValue::Ascii(b) => Ok(b),
            other => {
                let actual = other.tag_type();
                Err(Self::type_mismatch(
                    &mut self.error_callback,
                    key,
                    TagType::Ascii,
                    actual,
                ))
            }
        }
    }

    /// Reads the `ASCII` string value of `key` (`GTIFKeyGetASCII`).
    pub fn key_get_ascii(&mut self, key: u16) -> Result<String, GeoTiffError> {
        let bytes = self.key_get_ascii_slice(key)?.to_vec();
        String::from_utf8(bytes).map_err(|e| {
            GeoTiffError::CorruptDirectory(format!("invalid UTF-8/ASCII in key {key}: {e}"))
        })
    }

    /// Reads raw `ASCII` bytes (without trailing `|` or NUL) of `key`.
    pub fn key_get_ascii_bytes(&mut self, key: u16) -> Result<Vec<u8>, GeoTiffError> {
        self.key_get_ascii_slice(key).map(<[u8]>::to_vec)
    }

    /// Writes a NUL-terminated ASCII value into `out` mirroring C `GTIFKeyGetASCII(gtif, key, buf, max_len)`.
    ///
    /// If `out` is empty, returns the required buffer size (`len + 1` including NUL) without writing.
    /// Otherwise copies at most `out.len() - 1` bytes plus a trailing `0` and returns bytes written (including NUL).
    pub fn key_get_ascii_c_buf(&mut self, key: u16, out: &mut [u8]) -> Result<usize, GeoTiffError> {
        let bytes = self.key_get_ascii_slice(key)?;
        let full_len = bytes.len() + 1;
        if out.is_empty() {
            return Ok(full_len);
        }
        let copy_len = bytes.len().min(out.len() - 1);
        out[..copy_len].copy_from_slice(&bytes[..copy_len]);
        out[copy_len] = 0;
        Ok(copy_len + 1)
    }

    fn reserve_key_slot(&mut self, key: u16) -> Result<&mut GeoKeyValue, GeoTiffError> {
        match self.keys.binary_search_by_key(&key, |entry| entry.key) {
            Ok(idx) => Ok(&mut self.keys[idx].value),
            Err(insert_idx) => {
                if self.keys.len() >= MAX_KEYS {
                    return Err(GeoTiffError::TooManyKeys {
                        count: self.keys.len() + 1,
                        max: MAX_KEYS,
                    });
                }
                self.keys.insert(
                    insert_idx,
                    StoredKey {
                        key,
                        value: GeoKeyValue::Short(Vec::new()),
                    },
                );
                Ok(&mut self.keys[insert_idx].value)
            }
        }
    }

    /// Sets a single `SHORT` `GeoKey` (`GTIFKeySet` with `TYPE_SHORT, count=1`).
    pub fn key_set_short(&mut self, key: u16, value: u16) -> Result<(), GeoTiffError> {
        self.key_set_shorts(key, &[value])
    }

    /// Sets a single or multi-element `SHORT` `GeoKey`, reusing capacity in place when possible.
    pub fn key_set_shorts(&mut self, key: u16, values: &[u16]) -> Result<(), GeoTiffError> {
        if values.is_empty() {
            return Err(GeoTiffError::InvalidArgument(
                "SHORT GeoKey must contain at least one value",
            ));
        }
        if values.len() > MAX_VALUES {
            return Err(GeoTiffError::TooManyValues {
                count: values.len(),
                max: MAX_VALUES,
            });
        }
        let slot = self.reserve_key_slot(key)?;
        if let GeoKeyValue::Short(dst) = slot {
            dst.clear();
            dst.extend_from_slice(values);
        } else {
            *slot = GeoKeyValue::Short(values.to_vec());
        }
        self.modified = true;
        Ok(())
    }

    /// Sets a single `DOUBLE` `GeoKey` (`GTIFKeySet` with `TYPE_DOUBLE, count=1`).
    pub fn key_set_double(&mut self, key: u16, value: f64) -> Result<(), GeoTiffError> {
        self.key_set_doubles(key, &[value])
    }

    /// Sets a single or multi-element `DOUBLE` `GeoKey`, reusing capacity in place when possible.
    pub fn key_set_doubles(&mut self, key: u16, values: &[f64]) -> Result<(), GeoTiffError> {
        if values.is_empty() {
            return Err(GeoTiffError::InvalidArgument(
                "DOUBLE GeoKey must contain at least one value",
            ));
        }
        if values.len() > MAX_VALUES {
            return Err(GeoTiffError::TooManyValues {
                count: values.len(),
                max: MAX_VALUES,
            });
        }
        let slot = self.reserve_key_slot(key)?;
        if let GeoKeyValue::Double(dst) = slot {
            dst.clear();
            dst.extend_from_slice(values);
        } else {
            *slot = GeoKeyValue::Double(values.to_vec());
        }
        self.modified = true;
        Ok(())
    }

    /// Sets an `ASCII` `GeoKey` (`GTIFKeySet` with `TYPE_ASCII`), reusing capacity in place when possible.
    pub fn key_set_ascii(&mut self, key: u16, text: &str) -> Result<(), GeoTiffError> {
        let bytes = text.as_bytes();
        let val_count = bytes.len() + 1;
        let max_ascii = usize::from(u16::MAX);
        if val_count > max_ascii {
            return Err(GeoTiffError::TooManyValues {
                count: val_count,
                max: max_ascii,
            });
        }
        if bytes.contains(&0) {
            return Err(GeoTiffError::InvalidArgument(
                "ASCII GeoKey payload cannot contain interior NUL bytes",
            ));
        }
        let slot = self.reserve_key_slot(key)?;
        if let GeoKeyValue::Ascii(dst) = slot {
            dst.clear();
            dst.extend_from_slice(bytes);
        } else {
            *slot = GeoKeyValue::Ascii(bytes.to_vec());
        }
        self.modified = true;
        Ok(())
    }

    /// Inserts or replaces a typed [`GeoKeyValue`] for `key`, maintaining ascending key sort
    /// and enforcing `MAX_KEYS` (`100`), `MAX_VALUES` (`1000`) for numeric keys, and
    /// `u16::MAX` (`65535`) count for `Ascii` keys.
    pub fn key_set(&mut self, key: u16, value: GeoKeyValue) -> Result<(), GeoTiffError> {
        let val_count = value.info_count();
        let max_count = match &value {
            GeoKeyValue::Ascii(_) => usize::from(u16::MAX),
            GeoKeyValue::Short(_) | GeoKeyValue::Double(_) => MAX_VALUES,
        };
        if val_count > max_count {
            return Err(GeoTiffError::TooManyValues {
                count: val_count,
                max: max_count,
            });
        }
        match &value {
            GeoKeyValue::Short(v) if v.is_empty() => {
                return Err(GeoTiffError::InvalidArgument(
                    "SHORT GeoKey must contain at least one value",
                ));
            }
            GeoKeyValue::Double(v) if v.is_empty() => {
                return Err(GeoTiffError::InvalidArgument(
                    "DOUBLE GeoKey must contain at least one value",
                ));
            }
            GeoKeyValue::Ascii(b) if b.contains(&0) => {
                return Err(GeoTiffError::InvalidArgument(
                    "ASCII GeoKey payload cannot contain interior NUL bytes",
                ));
            }
            _ => {}
        }

        *self.reserve_key_slot(key)? = value;
        self.modified = true;
        Ok(())
    }

    /// Removes `key` from the directory if present, returning `true` if removed.
    pub fn key_remove(&mut self, key: u16) -> bool {
        if let Ok(idx) = self.keys.binary_search_by_key(&key, |entry| entry.key) {
            self.keys.remove(idx);
            self.modified = true;
            true
        } else {
            false
        }
    }

    /// Serializes the `GeoKey` directory into TIFF tags `34735`, `34736`, and `34737` (`GTIFWriteKeys`),
    /// sorting keys ascending and packing inline `SHORT`s, `GeoKeyDirectoryTag` multi-`SHORT`s,
    /// `GeoDoubleParamsTag`, and `|`-delimited NUL-terminated `GeoAsciiParamsTag`.
    pub fn write_keys(&mut self) -> Result<(), GeoTiffError> {
        if !self.modified {
            return Ok(());
        }
        if self.keys.is_empty() {
            let _ = self.host.remove_tag(tags::TIFFTAG_GEOKEYDIRECTORY)?;
            let _ = self.host.remove_tag(tags::TIFFTAG_GEODOUBLEPARAMS)?;
            let _ = self.host.remove_tag(tags::TIFFTAG_GEOASCIIPARAMS)?;
            self.modified = false;
            return Ok(());
        }

        self.keys.sort_by_key(|entry| entry.key);
        #[allow(clippy::cast_possible_truncation)]
        let num_keys = self.keys.len() as u16; // key_set/read_keys enforce len <= MAX_KEYS (100)
        let header_and_entries_shorts = 4 + self.keys.len() * 4;

        let mut dir_shorts = Vec::with_capacity(header_and_entries_shorts);
        dir_shorts.push(self.version);
        dir_shorts.push(self.rev_major);
        dir_shorts.push(self.rev_minor);
        dir_shorts.push(num_keys);

        let mut extra_shorts: Vec<u16> = Vec::new();
        let mut doubles: Vec<f64> = Vec::new();
        let mut ascii_bytes: Vec<u8> = Vec::new();

        for entry in &self.keys {
            match &entry.value {
                GeoKeyValue::Short(vals) => {
                    if vals.len() == 1 {
                        dir_shorts.extend_from_slice(&[entry.key, 0, 1, vals[0]]);
                    } else {
                        let (offset, count) = checked_offset_and_count(
                            header_and_entries_shorts + extra_shorts.len(),
                            vals.len(),
                            usize::from(u16::MAX),
                        )?;
                        extra_shorts.extend_from_slice(vals);
                        dir_shorts.extend_from_slice(&[
                            entry.key,
                            tags::TIFFTAG_GEOKEYDIRECTORY,
                            count,
                            offset,
                        ]);
                    }
                }
                GeoKeyValue::Double(vals) => {
                    let (offset, count) =
                        checked_offset_and_count(doubles.len(), vals.len(), MAX_VALUES)?;
                    doubles.extend_from_slice(vals);
                    dir_shorts.extend_from_slice(&[
                        entry.key,
                        tags::TIFFTAG_GEODOUBLEPARAMS,
                        count,
                        offset,
                    ]);
                }
                GeoKeyValue::Ascii(bytes) => {
                    let (offset, count) = checked_offset_and_count(
                        ascii_bytes.len(),
                        bytes.len() + 1,
                        usize::from(u16::MAX),
                    )?;
                    ascii_bytes.extend_from_slice(bytes);
                    ascii_bytes.push(b'|');
                    dir_shorts.extend_from_slice(&[
                        entry.key,
                        tags::TIFFTAG_GEOASCIIPARAMS,
                        count,
                        offset,
                    ]);
                }
            }
        }

        dir_shorts.extend_from_slice(&extra_shorts);
        self.host
            .set_tag(tags::TIFFTAG_GEOKEYDIRECTORY, TagData::Short(dir_shorts))?;

        if doubles.is_empty() {
            let _ = self.host.remove_tag(tags::TIFFTAG_GEODOUBLEPARAMS)?;
        } else {
            self.host
                .set_tag(tags::TIFFTAG_GEODOUBLEPARAMS, TagData::Double(doubles))?;
        }

        if ascii_bytes.is_empty() {
            let _ = self.host.remove_tag(tags::TIFFTAG_GEOASCIIPARAMS)?;
        } else {
            ascii_bytes.push(0);
            self.host
                .set_tag(tags::TIFFTAG_GEOASCIIPARAMS, TagData::Ascii(ascii_bytes))?;
        }

        self.modified = false;
        Ok(())
    }

    fn read_keys(&mut self) -> Result<(), GeoTiffError> {
        let Some(dir_tag) = self.host.get_tag(tags::TIFFTAG_GEOKEYDIRECTORY)? else {
            return Ok(());
        };
        let TagData::Short(shorts) = dir_tag else {
            return Err(GeoTiffError::TypeMismatch {
                expected: TagType::Short,
                actual: dir_tag.tag_type(),
            });
        };

        if shorts.len() < 4 {
            return Err(GeoTiffError::TruncatedDirectory {
                len: shorts.len(),
                expected_min: 4,
            });
        }

        let header = KeyHeader {
            version: shorts[0],
            rev_major: shorts[1],
            rev_minor: shorts[2],
            num_keys: shorts[3],
        };
        if header.version != GV_CURRENT_VERSION {
            return Err(GeoTiffError::UnsupportedVersion(header.version));
        }

        let num_keys = usize::from(header.num_keys);
        if num_keys > MAX_KEYS {
            return Err(GeoTiffError::TooManyKeys {
                count: num_keys,
                max: MAX_KEYS,
            });
        }

        let header_and_entries = 4 + num_keys * 4;
        if shorts.len() < header_and_entries {
            return Err(GeoTiffError::TruncatedDirectory {
                len: shorts.len(),
                expected_min: header_and_entries,
            });
        }

        let doubles = match self.host.get_tag(tags::TIFFTAG_GEODOUBLEPARAMS)? {
            Some(TagData::Double(v)) => Some(v),
            Some(other) => {
                return Err(GeoTiffError::TypeMismatch {
                    expected: TagType::Double,
                    actual: other.tag_type(),
                });
            }
            None => None,
        };

        let ascii = match self.host.get_tag(tags::TIFFTAG_GEOASCIIPARAMS)? {
            Some(TagData::Ascii(b)) => Some(b),
            Some(other) => {
                return Err(GeoTiffError::TypeMismatch {
                    expected: TagType::Ascii,
                    actual: other.tag_type(),
                });
            }
            None => None,
        };

        let mut parsed = Vec::with_capacity(num_keys);
        for i in 0..num_keys {
            let base = 4 + i * 4;
            let entry = KeyEntry {
                key: shorts[base],
                tiff_tag_location: shorts[base + 1],
                count: shorts[base + 2],
                value_offset: shorts[base + 3],
            };

            if parsed.iter().any(|k: &StoredKey| k.key == entry.key) {
                return Err(GeoTiffError::CorruptDirectory(format!(
                    "duplicate GeoKey {}",
                    entry.key
                )));
            }

            let count = usize::from(entry.count);
            let max_count = if entry.tiff_tag_location == tags::TIFFTAG_GEOASCIIPARAMS {
                usize::from(u16::MAX)
            } else {
                MAX_VALUES
            };
            if count == 0 || count > max_count {
                return Err(GeoTiffError::CorruptDirectory(format!(
                    "key {} has invalid count {count}",
                    entry.key
                )));
            }

            let offset = usize::from(entry.value_offset);
            let value = match entry.tiff_tag_location {
                0 => {
                    if count != 1 {
                        return Err(GeoTiffError::CorruptDirectory(format!(
                            "inline SHORT key {} has count {count} != 1",
                            entry.key
                        )));
                    }
                    GeoKeyValue::Short(vec![entry.value_offset])
                }
                tags::TIFFTAG_GEOKEYDIRECTORY => {
                    let end = checked_range(offset, count, shorts.len(), "GeoKeyDirectory")?;
                    if offset < header_and_entries {
                        return Err(GeoTiffError::CorruptDirectory(format!(
                            "key {} offset {offset} overlaps KeyEntry table (< {header_and_entries})",
                            entry.key
                        )));
                    }
                    GeoKeyValue::Short(shorts[offset..end].to_vec())
                }
                tags::TIFFTAG_GEODOUBLEPARAMS => {
                    let vals = doubles.as_deref().ok_or_else(|| {
                        GeoTiffError::CorruptDirectory(format!(
                            "key {} references missing GeoDoubleParamsTag",
                            entry.key
                        ))
                    })?;
                    let end = checked_range(offset, count, vals.len(), "GeoDoubleParams")?;
                    GeoKeyValue::Double(vals[offset..end].to_vec())
                }
                tags::TIFFTAG_GEOASCIIPARAMS => {
                    let bytes = ascii.as_deref().ok_or_else(|| {
                        GeoTiffError::CorruptDirectory(format!(
                            "key {} references missing GeoAsciiParamsTag",
                            entry.key
                        ))
                    })?;
                    let end = checked_range(offset, count, bytes.len(), "GeoAsciiParams")?;
                    let raw_slice = &bytes[offset..end];
                    let nul_pos = raw_slice
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(raw_slice.len());
                    let trimmed = raw_slice[..nul_pos]
                        .strip_suffix(b"|")
                        .unwrap_or(&raw_slice[..nul_pos]);
                    if trimmed.len() >= usize::from(u16::MAX) {
                        return Err(GeoTiffError::CorruptDirectory(format!(
                            "key {} unterminated ASCII length {} exceeds {}",
                            entry.key,
                            trimmed.len(),
                            usize::from(u16::MAX) - 1
                        )));
                    }
                    GeoKeyValue::Ascii(trimmed.to_vec())
                }
                other_tag => {
                    return Err(GeoTiffError::CorruptDirectory(format!(
                        "key {} uses unsupported TIFFTagLocation {other_tag}",
                        entry.key
                    )));
                }
            };

            parsed.push(StoredKey {
                key: entry.key,
                value,
            });
        }

        parsed.sort_by_key(|entry| entry.key);
        self.version = header.version;
        self.rev_major = header.rev_major;
        self.rev_minor = header.rev_minor;
        self.keys = parsed;
        self.modified = false;
        Ok(())
    }
}

fn checked_offset_and_count(
    offset: usize,
    count: usize,
    max: usize,
) -> Result<(u16, u16), GeoTiffError> {
    let limit = max.min(usize::from(u16::MAX));
    let end = offset.saturating_add(count);
    if end > limit {
        return Err(GeoTiffError::TooManyValues { count: end, max });
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok((offset as u16, count as u16))
}

fn checked_slice<T>(vals: &[T], index: usize, count: usize) -> Result<&[T], GeoTiffError> {
    if index >= vals.len() {
        return Err(GeoTiffError::InvalidArgument("key index out of bounds"));
    }
    let avail = vals.len() - index;
    let take = count.min(avail);
    Ok(&vals[index..index + take])
}

fn checked_range(
    offset: usize,
    count: usize,
    total_len: usize,
    tag_name: &str,
) -> Result<usize, GeoTiffError> {
    if offset > total_len || count > total_len - offset {
        return Err(GeoTiffError::CorruptDirectory(format!(
            "{tag_name} slice [{offset}..+{count}] exceeds tag length {total_len}"
        )));
    }
    Ok(offset + count)
}
