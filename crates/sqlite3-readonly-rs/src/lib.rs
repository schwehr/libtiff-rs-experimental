// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust read-only `SQLite` v3 binary database file format parser and query engine.

#![forbid(unsafe_code)]

pub mod btree;
pub mod error;
pub mod header;
pub mod pager;
pub mod query;
pub mod record;
pub mod schema;
pub mod varint;

pub use error::{Result, SqliteError};
pub use header::{DatabaseHeader, TextEncoding};
pub use pager::{CacheStats, DEFAULT_CACHE_PAGES, DEFAULT_MAX_PAYLOAD_BYTES, Pager};
pub use query::{
    AccessPath, MAX_JOIN_COMBINATIONS, Predicate, PreparedPkLookup, Query, QueryPlan, Row, SqliteDb,
};
pub use record::{Affinity, Collation, SortOrder, Value, ValueRef};
pub use schema::{ColumnSchema, IndexSchema, MAX_VIEW_JOINS, Schema, TableSchema, ViewSchema};
