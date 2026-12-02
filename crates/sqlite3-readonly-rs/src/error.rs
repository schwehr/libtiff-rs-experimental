// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error types returned by `sqlite3-readonly-rs`.

use core::fmt;

/// Result alias using [`SqliteError`].
pub type Result<T> = core::result::Result<T, SqliteError>;

/// Errors produced when opening, parsing, traversing, or querying a `SQLite` v3 database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SqliteError {
    /// Underlying I/O error while reading a database file.
    Io(String),
    /// Database header does not start with `"SQLite format 3\0"`.
    InvalidMagic,
    /// Invalid or unsupported field in the 100-byte `SQLite` database header.
    InvalidHeader(String),
    /// Requested 1-based page number is zero or exceeds the file page count.
    PageOutOfBounds {
        /// Requested 1-based page number.
        page: u32,
        /// Total number of complete pages in the database.
        page_count: u32,
    },
    /// Truncated or malformed `SQLite` 64-bit varint.
    CorruptVarint,
    /// Malformed B-tree or overflow page structure.
    CorruptPage {
        /// 1-based page number where corruption was detected.
        page: u32,
        /// Human-readable description of the structural violation.
        detail: String,
    },
    /// Cycle detected while traversing B-tree interior links or overflow page chains.
    CycleDetected {
        /// Traversal kind (`"btree"` or `"overflow"`).
        kind: &'static str,
        /// Repeated 1-based page number.
        page: u32,
    },
    /// Malformed record header, reserved serial type, truncated payload, or invalid text encoding.
    CorruptRecord(String),
    /// Malformed `sqlite_schema` row or DDL definition.
    CorruptSchema(String),
    /// Requested table or view does not exist in `sqlite_schema`.
    TableNotFound(String),
    /// Requested column does not exist on the target table or view.
    ColumnNotFound {
        /// Target table or view name.
        table: String,
        /// Missing column name.
        column: String,
    },
    /// Invalid query predicate, primary key shape, or view operation.
    InvalidQuery(String),
}

impl fmt::Display for SqliteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::InvalidMagic => write!(f, "invalid SQLite v3 magic header"),
            Self::InvalidHeader(msg) => write!(f, "invalid SQLite header: {msg}"),
            Self::PageOutOfBounds { page, page_count } => {
                write!(f, "page {page} out of bounds (page_count={page_count})")
            }
            Self::CorruptVarint => write!(f, "corrupt or truncated SQLite varint"),
            Self::CorruptPage { page, detail } => write!(f, "corrupt page {page}: {detail}"),
            Self::CycleDetected { kind, page } => {
                write!(f, "{kind} cycle detected at page {page}")
            }
            Self::CorruptRecord(msg) => write!(f, "corrupt record: {msg}"),
            Self::CorruptSchema(msg) => write!(f, "corrupt schema: {msg}"),
            Self::TableNotFound(name) => write!(f, "table or view not found: {name}"),
            Self::ColumnNotFound { table, column } => {
                write!(f, "column '{column}' not found on '{table}'")
            }
            Self::InvalidQuery(msg) => write!(f, "invalid query: {msg}"),
        }
    }
}

impl std::error::Error for SqliteError {}

impl From<std::io::Error> for SqliteError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}
