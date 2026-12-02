// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Parser and validator for the 100-byte `SQLite` v3 database file header.

use crate::error::{Result, SqliteError};

/// Canonical 16-byte magic prefix at offset 0 of a `SQLite` v3 database file.
pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Minimum usable page payload size mandated by the `SQLite` file format specification.
pub const MIN_USABLE_PAGE_SIZE: u32 = 480;

/// Database text encoding stored in header bytes `56..60`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextEncoding {
    /// UTF-8 (`1`).
    Utf8 = 1,
    /// Little-endian UTF-16 (`2`).
    Utf16Le = 2,
    /// Big-endian UTF-16 (`3`).
    Utf16Be = 3,
}

/// Parsed fields of the 100-byte `SQLite` v3 database header (bytes `0..100` of page 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatabaseHeader {
    /// Database page size in bytes (`512..=65536`, power of two).
    pub page_size: u32,
    /// File format write version (`1` = rollback journal, `2` = WAL).
    pub write_version: u8,
    /// File format read version (`1` = rollback journal, `2` = WAL).
    pub read_version: u8,
    /// Bytes of unused reserved space at the end of every page.
    pub reserved_bytes: u8,
    /// Usable bytes per page (`page_size - reserved_bytes`).
    pub usable_size: u32,
    /// File change counter (bytes `24..28`).
    pub change_counter: u32,
    /// In-header database size in pages (bytes `28..32`).
    pub in_header_page_count: u32,
    /// Page number of the first freelist trunk page (bytes `32..36`).
    pub first_freelist_page: u32,
    /// Total number of freelist pages (bytes `36..40`).
    pub freelist_page_count: u32,
    /// Schema cookie incremented on DDL changes (bytes `40..44`).
    pub schema_cookie: u32,
    /// Schema format number (`0..=4`, bytes `44..48`).
    pub schema_format: u32,
    /// Suggested default page cache size (bytes `48..52`).
    pub default_cache_size: u32,
    /// Largest root B-tree page number in auto-vacuum mode, or `0` (bytes `52..56`).
    pub largest_root_page: u32,
    /// Text encoding for all `TEXT` values in the database (bytes `56..60`).
    pub text_encoding: TextEncoding,
    /// Application-defined user version (`PRAGMA user_version`, bytes `60..64`).
    pub user_version: u32,
    /// Non-zero when incremental-vacuum mode is enabled (bytes `64..68`).
    pub incremental_vacuum: u32,
    /// Application ID (`PRAGMA application_id`, bytes `68..72`).
    pub application_id: u32,
    /// Change counter value for which `in_header_page_count` is valid (bytes `92..96`).
    pub version_valid_for: u32,
    /// `SQLITE_VERSION_NUMBER` that most recently wrote the database (bytes `96..100`).
    pub sqlite_version_number: u32,
}

fn read_be_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_be_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

impl DatabaseHeader {
    /// Parse and validate the 100-byte `SQLite` v3 database header.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 100 {
            return Err(SqliteError::InvalidHeader(format!(
                "expected at least 100 bytes for header, got {}",
                bytes.len()
            )));
        }
        if &bytes[0..16] != SQLITE_MAGIC {
            return Err(SqliteError::InvalidMagic);
        }

        let raw_page_size = read_be_u16(bytes, 16);
        let page_size = if raw_page_size == 1 {
            65_536_u32
        } else if (512..=32_768).contains(&raw_page_size) && raw_page_size.is_power_of_two() {
            u32::from(raw_page_size)
        } else {
            return Err(SqliteError::InvalidHeader(format!(
                "invalid page size {raw_page_size}"
            )));
        };

        let write_version = bytes[18];
        let read_version = bytes[19];
        if !matches!(write_version, 1 | 2) || !matches!(read_version, 1 | 2) {
            return Err(SqliteError::InvalidHeader(format!(
                "unsupported file format versions write={write_version}, read={read_version}"
            )));
        }

        let reserved_bytes = bytes[20];
        let usable_size = page_size - u32::from(reserved_bytes);
        if usable_size < MIN_USABLE_PAGE_SIZE {
            return Err(SqliteError::InvalidHeader(format!(
                "usable page size {usable_size} is below minimum {MIN_USABLE_PAGE_SIZE}"
            )));
        }

        if bytes[21] != 64 || bytes[22] != 32 || bytes[23] != 32 {
            return Err(SqliteError::InvalidHeader(format!(
                "unexpected payload fractions ({}, {}, {})",
                bytes[21], bytes[22], bytes[23]
            )));
        }

        let schema_format = read_be_u32(bytes, 44);
        if schema_format > 4 {
            return Err(SqliteError::InvalidHeader(format!(
                "unsupported schema format {schema_format}"
            )));
        }

        let text_encoding = match read_be_u32(bytes, 56) {
            1 => TextEncoding::Utf8,
            2 => TextEncoding::Utf16Le,
            3 => TextEncoding::Utf16Be,
            other => {
                return Err(SqliteError::InvalidHeader(format!(
                    "invalid text encoding {other}"
                )));
            }
        };

        Ok(Self {
            page_size,
            write_version,
            read_version,
            reserved_bytes,
            usable_size,
            change_counter: read_be_u32(bytes, 24),
            in_header_page_count: read_be_u32(bytes, 28),
            first_freelist_page: read_be_u32(bytes, 32),
            freelist_page_count: read_be_u32(bytes, 36),
            schema_cookie: read_be_u32(bytes, 40),
            schema_format,
            default_cache_size: read_be_u32(bytes, 48),
            largest_root_page: read_be_u32(bytes, 52),
            text_encoding,
            user_version: read_be_u32(bytes, 60),
            incremental_vacuum: read_be_u32(bytes, 64),
            application_id: read_be_u32(bytes, 68),
            version_valid_for: read_be_u32(bytes, 92),
            sqlite_version_number: read_be_u32(bytes, 96),
        })
    }
}
