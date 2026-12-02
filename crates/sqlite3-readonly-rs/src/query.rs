// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! High-level read-only `SQLite` v3 query engine (`SqliteDb`, `Query`, index selection, and join views).

use std::cmp::Ordering;
use std::ops::Bound;
use std::path::Path;
use std::sync::Arc;

use crate::btree::{
    FoundPayload, IndexSearchSpec, find_index_cell, find_rowid_cell, lookup_rowid, range_rowid,
    scan_index, scan_table, search_index,
};
use crate::error::{Result, SqliteError};
use crate::header::{DatabaseHeader, TextEncoding};
use crate::pager::{CacheStats, DEFAULT_CACHE_PAGES, Pager};
use crate::record::{
    Affinity, CoercedKey, Collation, ProjectionStep, SortOrder, Value, ValueRef, apply_affinity,
    apply_affinity_key, cmp_values, decode_projected_into, decode_record, decode_trailing_rowid,
};
use crate::schema::{JoinViewDef, LeftJoinSpec, MAX_VIEW_JOINS, Schema, TableSchema};

/// Maximum expanded combination count permitted when evaluating `LEFT JOIN` views.
pub const MAX_JOIN_COMBINATIONS: usize = 250_000;

const STACK_PK_COLS: usize = 8;

/// A single decoded row returned by a table scan or query.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    columns: Arc<Vec<String>>,
    rowid: Option<i64>,
    values: Vec<Value>,
}

impl Row {
    /// Return the 64-bit `SQLite` `rowid` for rowid-backed tables, or `None` for `WITHOUT ROWID` / views.
    #[must_use]
    pub fn rowid(&self) -> Option<i64> {
        self.rowid
    }

    /// Return the column names in row order.
    #[must_use]
    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    /// Return the decoded typed column values in row order.
    #[must_use]
    pub fn values(&self) -> &[Value] {
        &self.values
    }

    /// Consume the row and return its owned value vector.
    #[must_use]
    pub fn into_values(self) -> Vec<Value> {
        self.values
    }

    /// Look up a column value by 0-based positional index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&Value> {
        self.values.get(index)
    }

    /// Look up a column value by ASCII case-insensitive column name.
    pub fn get_col(&self, name: &str) -> Result<&Value> {
        let idx = self
            .columns
            .iter()
            .position(|c| c.eq_ignore_ascii_case(name))
            .ok_or_else(|| SqliteError::ColumnNotFound {
                table: "<row>".to_owned(),
                column: name.to_owned(),
            })?;
        Ok(&self.values[idx])
    }

    /// Extract an optional UTF-8 string column value by name.
    pub fn get_str(&self, name: &str) -> Result<Option<&str>> {
        match self.get_col(name)? {
            Value::Null => Ok(None),
            Value::Text(s) => Ok(Some(s.as_str())),
            other => Err(SqliteError::InvalidQuery(format!(
                "column '{name}' expected TEXT or NULL, got {other:?}"
            ))),
        }
    }

    /// Extract an optional 64-bit integer column value by name.
    pub fn get_i64(&self, name: &str) -> Result<Option<i64>> {
        match self.get_col(name)? {
            Value::Null => Ok(None),
            Value::Integer(i) => Ok(Some(*i)),
            other => Err(SqliteError::InvalidQuery(format!(
                "column '{name}' expected INTEGER or NULL, got {other:?}"
            ))),
        }
    }

    /// Extract an optional floating-point column value by name (`Real` or `Integer`).
    pub fn get_f64(&self, name: &str) -> Result<Option<f64>> {
        match self.get_col(name)? {
            Value::Null => Ok(None),
            v => v.as_f64().map(Some).ok_or_else(|| {
                SqliteError::InvalidQuery(format!(
                    "column '{name}' expected REAL/INTEGER or NULL, got {v:?}"
                ))
            }),
        }
    }
}

/// Filter predicate applied to a single column.
#[derive(Debug, Clone, PartialEq)]
pub enum Predicate {
    /// Column `= value` (with `SQLite` column affinity coercion; `= NULL` never matches).
    Eq(Value),
    /// Column `< value`.
    Lt(Value),
    /// Column `<= value`.
    Le(Value),
    /// Column `> value`.
    Gt(Value),
    /// Column `>= value`.
    Ge(Value),
    /// Inclusive range `low <= col <= high`.
    Between {
        /// Inclusive lower bound.
        low: Value,
        /// Inclusive upper bound.
        high: Value,
    },
    /// Column `IS NULL`.
    IsNull,
    /// Column `IS NOT NULL`.
    IsNotNull,
    /// Column `IN (values...)`.
    In(Vec<Value>),
}

/// Declarative query builder against a table or `LEFT JOIN` view.
#[derive(Debug, Clone)]
pub struct Query {
    target: String,
    filters: Vec<(String, Predicate)>,
    order_by: Vec<(String, SortOrder)>,
    limit: Option<usize>,
}

impl Query {
    /// Create a new unfiltered query targeting `table_or_view`.
    #[must_use]
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            target: target.into(),
            filters: Vec::new(),
            order_by: Vec::new(),
            limit: None,
        }
    }

    /// Append an arbitrary [`Predicate`] on `column`.
    #[must_use]
    pub fn filter(mut self, column: impl Into<String>, predicate: Predicate) -> Self {
        self.filters.push((column.into(), predicate));
        self
    }

    /// Append an equality predicate `column = value`.
    #[must_use]
    pub fn eq(self, column: impl Into<String>, value: impl Into<Value>) -> Self {
        self.filter(column, Predicate::Eq(value.into()))
    }

    /// Append a `<` predicate on `column`.
    #[must_use]
    pub fn lt(self, column: impl Into<String>, value: impl Into<Value>) -> Self {
        self.filter(column, Predicate::Lt(value.into()))
    }

    /// Append a `<=` predicate on `column`.
    #[must_use]
    pub fn le(self, column: impl Into<String>, value: impl Into<Value>) -> Self {
        self.filter(column, Predicate::Le(value.into()))
    }

    /// Append a `>` predicate on `column`.
    #[must_use]
    pub fn gt(self, column: impl Into<String>, value: impl Into<Value>) -> Self {
        self.filter(column, Predicate::Gt(value.into()))
    }

    /// Append a `>=` predicate on `column`.
    #[must_use]
    pub fn ge(self, column: impl Into<String>, value: impl Into<Value>) -> Self {
        self.filter(column, Predicate::Ge(value.into()))
    }

    /// Append an inclusive `BETWEEN low AND high` predicate on `column`.
    #[must_use]
    pub fn between(
        self,
        column: impl Into<String>,
        low: impl Into<Value>,
        high: impl Into<Value>,
    ) -> Self {
        self.filter(
            column,
            Predicate::Between {
                low: low.into(),
                high: high.into(),
            },
        )
    }

    /// Append an `IS NULL` predicate on `column`.
    #[must_use]
    pub fn is_null(self, column: impl Into<String>) -> Self {
        self.filter(column, Predicate::IsNull)
    }

    /// Append an `IS NOT NULL` predicate on `column`.
    #[must_use]
    pub fn is_not_null(self, column: impl Into<String>) -> Self {
        self.filter(column, Predicate::IsNotNull)
    }

    /// Append an `IN (...)` predicate on `column`.
    #[must_use]
    pub fn in_list(self, column: impl Into<String>, values: Vec<Value>) -> Self {
        self.filter(column, Predicate::In(values))
    }

    /// Append an `ORDER BY` sort key.
    #[must_use]
    pub fn order_by(mut self, column: impl Into<String>, order: SortOrder) -> Self {
        self.order_by.push((column.into(), order));
        self
    }

    /// Cap the maximum number of returned rows.
    #[must_use]
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }
}

/// Physical B-tree access strategy selected by the query planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccessPath {
    /// Direct O(log N) binary-search point lookup in a rowid table B-tree.
    RowidLookup(i64),
    /// Direct O(log N + K) range scan in a rowid table B-tree.
    RowidRange,
    /// Direct B-tree search on a `WITHOUT ROWID` primary key B-tree.
    PrimaryKeySearch {
        /// Number of leading primary-key equality columns matched.
        eq_cols: usize,
        /// Whether a range bound on the next primary-key column was pushed down.
        has_range: bool,
    },
    /// Secondary B-tree index prefix/range search followed by primary row fetch.
    IndexSearch {
        /// Name of the chosen index in `sqlite_schema`.
        index_name: String,
        /// Number of leading index equality columns matched.
        eq_cols: usize,
        /// Whether a range bound on the next index column was pushed down.
        has_range: bool,
    },
    /// Full sequential B-tree scan.
    FullTableScan,
    /// `LEFT JOIN` view query backed by a planned access path on its base table.
    JoinView {
        /// Selected access path for the base table.
        base_plan: Box<AccessPath>,
    },
}

/// Query plan metadata returned by [`SqliteDb::explain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryPlan {
    /// Target table or view name.
    pub target: String,
    /// Selected B-tree access strategy.
    pub access_path: AccessPath,
}

/// Pure-Rust read-only handle to an opened `SQLite` v3 database.
pub struct SqliteDb {
    pager: Pager,
    schema: Schema,
}

impl SqliteDb {
    /// Open a `SQLite` v3 database file from disk with the default LRU page cache.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        open_path_with_cache(path.as_ref(), DEFAULT_CACHE_PAGES)
    }

    /// Open a `SQLite` v3 database file from disk with an explicit LRU cache page capacity.
    pub fn open_with_cache(path: impl AsRef<Path>, cache_pages: usize) -> Result<Self> {
        open_path_with_cache(path.as_ref(), cache_pages)
    }

    /// Open a `SQLite` v3 database from an in-memory byte slice with the default LRU page cache.
    pub fn open_bytes(bytes: &[u8]) -> Result<Self> {
        open_bytes_with_cache(bytes, DEFAULT_CACHE_PAGES)
    }

    /// Open a `SQLite` v3 database from an in-memory byte slice with an explicit LRU cache capacity.
    pub fn open_bytes_with_cache(bytes: &[u8], cache_pages: usize) -> Result<Self> {
        open_bytes_with_cache(bytes, cache_pages)
    }

    /// Return the parsed 100-byte database header.
    #[must_use]
    pub fn header(&self) -> &DatabaseHeader {
        self.pager.header()
    }

    /// Return the parsed `sqlite_schema` catalog.
    #[must_use]
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Return the underlying page reader.
    #[must_use]
    pub fn pager(&self) -> &Pager {
        &self.pager
    }

    /// Return LRU page-cache hit/miss/eviction statistics.
    #[must_use]
    pub fn cache_stats(&self) -> CacheStats {
        self.pager.cache_stats()
    }

    /// Return the configured maximum record/overflow payload memory budget in bytes.
    #[must_use]
    pub fn max_payload_bytes(&self) -> usize {
        self.pager.max_payload_bytes()
    }

    /// Set the maximum permitted record/overflow payload memory budget in bytes.
    pub fn set_max_payload_bytes(&mut self, max_bytes: usize) {
        self.pager.set_max_payload_bytes(max_bytes);
    }

    /// Look up a base table's schema or return [`SqliteError::TableNotFound`].
    pub fn table(&self, name: &str) -> Result<&TableSchema> {
        self.schema
            .table(name)
            .ok_or_else(|| SqliteError::TableNotFound(name.to_owned()))
    }

    /// Return ordered column names for either a base table or a supported `LEFT JOIN` view.
    pub fn columns(&self, target: &str) -> Result<Vec<&str>> {
        if let Some(tbl) = self.schema.table(target) {
            return Ok(tbl.columns.iter().map(|c| c.name.as_str()).collect());
        }
        if let Some(view) = self.schema.view(target)
            && let Some(jdef) = &view.join_def
        {
            return Ok(jdef
                .projections
                .iter()
                .map(|p| p.output_name.as_str())
                .collect());
        }
        Err(SqliteError::TableNotFound(target.to_owned()))
    }

    /// Perform a full scan of `target` (table or `LEFT JOIN` view) returning all rows.
    pub fn scan(&self, target: &str) -> Result<Vec<Row>> {
        self.query(&Query::new(target))
    }

    /// Look up a single row by exact 64-bit `rowid` on a rowid-backed table.
    pub fn get_by_rowid(&self, table_name: &str, rowid: i64) -> Result<Option<Row>> {
        let table = self.table(table_name)?;
        if table.without_rowid {
            return Err(SqliteError::InvalidQuery(format!(
                "table '{table_name}' is WITHOUT ROWID and has no rowid"
            )));
        }
        let Some(raw) = lookup_rowid(&self.pager, table.root_page, rowid)? else {
            return Ok(None);
        };
        Ok(Some(Row {
            columns: Arc::clone(&table.col_names),
            rowid: Some(rowid),
            values: table.materialize_rowid_record(rowid, raw),
        }))
    }

    /// Prepare a reusable, zero-allocation primary-key lookup plan projecting `columns`.
    pub fn prepare_pk(&self, table_name: &str, columns: &[&str]) -> Result<PreparedPkLookup<'_>> {
        let table = self.table(table_name)?;
        let mode = resolve_pk_mode(table)?;
        let mut steps = Vec::with_capacity(columns.len());
        for (out_slot, &col_name) in columns.iter().enumerate() {
            let Some(logical_idx) = table.column_index(col_name) else {
                return Err(SqliteError::ColumnNotFound {
                    table: table.name.clone(),
                    column: col_name.to_owned(),
                });
            };
            steps.push(ProjectionStep {
                phys_col: table.logical_to_physical[logical_idx],
                out_slot,
                is_rowid_alias: table.rowid_alias_col == Some(logical_idx),
                needs_real_affinity: table.columns[logical_idx].affinity == Affinity::Real,
            });
        }
        steps.sort_unstable_by_key(|s| s.phys_col);
        Ok(PreparedPkLookup {
            db: self,
            table,
            mode,
            steps,
            out_len: columns.len(),
        })
    }

    /// Look up a single row by primary key values (supports `INTEGER PRIMARY KEY`, `WITHOUT ROWID`, and autoindexes).
    pub fn get_by_pk(&self, table_name: &str, pk_values: &[Value]) -> Result<Option<Row>> {
        let table = self.table(table_name)?;
        let mode = resolve_pk_mode(table)?;
        if pk_values.len() != table.pk_columns.len() {
            return Err(SqliteError::InvalidQuery(format!(
                "table '{table_name}' PRIMARY KEY expects {} values, got {}",
                table.pk_columns.len(),
                pk_values.len()
            )));
        }
        let mut stack_refs = [ValueRef::Null; STACK_PK_COLS];
        let mut heap_refs = Vec::new();
        let ref_slice: &mut [ValueRef<'_>] = if pk_values.len() <= STACK_PK_COLS {
            &mut stack_refs[..pk_values.len()]
        } else {
            heap_refs.resize(pk_values.len(), ValueRef::Null);
            &mut heap_refs
        };
        for (dst, src) in ref_slice.iter_mut().zip(pk_values) {
            *dst = src.as_ref();
        }
        let Some((rowid, found)) = self.lookup_pk_cell(table, mode, ref_slice)? else {
            return Ok(None);
        };
        let decoded = decode_record(found.as_slice(), self.pager.header().text_encoding)?;
        let values = match rowid {
            Some(rid) => table.materialize_rowid_record(rid, decoded),
            None => table.reorder_without_rowid_record(decoded),
        };
        Ok(Some(Row {
            columns: Arc::clone(&table.col_names),
            rowid,
            values,
        }))
    }

    fn lookup_pk_cell(
        &self,
        table: &TableSchema,
        mode: PkAccessMode,
        pk_values: &[ValueRef<'_>],
    ) -> Result<Option<(Option<i64>, FoundPayload)>> {
        let n = pk_values.len();
        let mut stack_coerced = [const { CoercedKey::Borrowed(ValueRef::Null) }; STACK_PK_COLS];
        let mut stack_refs = [ValueRef::Null; STACK_PK_COLS];
        let mut heap_coerced = Vec::new();
        let mut heap_refs = Vec::new();
        let (coerced, refs): (&mut [CoercedKey<'_>], &mut [ValueRef<'_>]) = if n <= STACK_PK_COLS {
            (&mut stack_coerced[..n], &mut stack_refs[..n])
        } else {
            heap_coerced.resize_with(n, || CoercedKey::Borrowed(ValueRef::Null));
            heap_refs.resize(n, ValueRef::Null);
            (&mut heap_coerced, &mut heap_refs)
        };
        for ((&val, &aff), dst) in pk_values
            .iter()
            .zip(&table.pk_affinities)
            .zip(coerced.iter_mut())
        {
            *dst = apply_affinity_key(val, aff);
        }
        for (src, dst) in coerced.iter().zip(refs.iter_mut()) {
            let v = src.as_ref();
            if matches!(v, ValueRef::Null) || matches!(v, ValueRef::Real(f) if f.is_nan()) {
                return Ok(None);
            }
            *dst = v;
        }

        match mode {
            PkAccessMode::RowidAlias => {
                let ValueRef::Integer(rid) = refs[0] else {
                    return Ok(None);
                };
                Ok(find_rowid_cell(&self.pager, table.root_page, rid)?.map(|c| (Some(rid), c)))
            }
            PkAccessMode::WithoutRowid => Ok(find_index_cell(
                &self.pager,
                table.root_page,
                refs,
                &table.pk_collations,
                &table.pk_orders,
            )?
            .map(|c| (None, c))),
            PkAccessMode::AutoIndex { index_idx } => {
                let idx_root = table.indexes[index_idx].root_page;
                let Some(idx_cell) = find_index_cell(
                    &self.pager,
                    idx_root,
                    refs,
                    &table.pk_collations,
                    &table.pk_orders,
                )?
                else {
                    return Ok(None);
                };
                let rid = decode_trailing_rowid(
                    idx_cell.as_slice(),
                    table.root_page,
                    self.pager.header().text_encoding,
                )?;
                Ok(find_rowid_cell(&self.pager, table.root_page, rid)?.map(|c| (Some(rid), c)))
            }
        }
    }

    /// Return the physical query execution plan for `query` without scanning data rows.
    pub fn explain(&self, query: &Query) -> Result<QueryPlan> {
        if let Some(table) = self.schema.table(&query.target) {
            let resolved = resolve_table_filters(table, &query.filters)?;
            let plan = plan_table_access(table, &resolved);
            return Ok(QueryPlan {
                target: table.name.clone(),
                access_path: plan.access_path,
            });
        }
        if let Some(view) = self.schema.view(&query.target)
            && let Some(jdef) = &view.join_def
        {
            let (base_query, _) = split_view_query(self, jdef, query)?;
            let base_plan = self.explain(&base_query)?;
            return Ok(QueryPlan {
                target: view.name.clone(),
                access_path: AccessPath::JoinView {
                    base_plan: Box::new(base_plan.access_path),
                },
            });
        }
        Err(SqliteError::TableNotFound(query.target.clone()))
    }

    /// Execute an equality-only query on `target` (`col1 = v1 AND col2 = v2 ...`).
    pub fn query_eq(&self, target: &str, filters: &[(&str, Value)]) -> Result<Vec<Row>> {
        let mut q = Query::new(target);
        for (col, val) in filters {
            q = q.eq(*col, val.clone());
        }
        self.query(&q)
    }

    /// Execute `query` against a table or `LEFT JOIN` view using optimal index/rowid access paths.
    pub fn query(&self, query: &Query) -> Result<Vec<Row>> {
        if let Some(table) = self.schema.table(&query.target) {
            return self.execute_table_query(table, query);
        }
        if let Some(view) = self.schema.view(&query.target)
            && let Some(jdef) = &view.join_def
        {
            return self.execute_join_view_query(jdef, query);
        }
        Err(SqliteError::TableNotFound(query.target.clone()))
    }

    fn execute_table_query(&self, table: &TableSchema, query: &Query) -> Result<Vec<Row>> {
        let resolved = resolve_table_filters(table, &query.filters)?;
        let order_specs = resolve_table_order_by(table, &query.order_by)?;

        // Any `col = NULL` or impossible `In([])` predicate immediately yields empty result per SQL semantics.
        if resolved.iter().any(ResolvedFilter::is_impossible) {
            return Ok(Vec::new());
        }

        let plan = plan_table_access(table, &resolved);
        let col_names = Arc::clone(&table.col_names);
        let early_limit = if order_specs.is_empty() {
            query.limit
        } else {
            None
        };
        let encoding = self.pager.header().text_encoding;
        let mut rows = Vec::new();

        let mut push_if_matches = |rowid: Option<i64>, values: Vec<Value>| -> bool {
            let row = Row {
                columns: Arc::clone(&col_names),
                rowid,
                values,
            };
            if matches_all_filters(&row, &resolved, encoding) {
                rows.push(row);
                if let Some(lim) = early_limit
                    && rows.len() >= lim
                {
                    return false;
                }
            }
            true
        };

        match plan.strategy {
            Strategy::RowidPoint(r) => {
                if let Some(raw) = lookup_rowid(&self.pager, table.root_page, r)? {
                    let vals = table.materialize_rowid_record(r, raw);
                    let _ = push_if_matches(Some(r), vals);
                }
            }
            Strategy::RowidRange { low, high } => {
                range_rowid(&self.pager, table.root_page, low, high, |rid, raw| {
                    let vals = table.materialize_rowid_record(rid, raw);
                    Ok(push_if_matches(Some(rid), vals))
                })?;
            }
            Strategy::PrimaryKey {
                eq_prefix,
                range_low,
                range_high,
            } => {
                let spec = IndexSearchSpec {
                    eq_prefix: &eq_prefix,
                    lower: bound_ref(&range_low),
                    upper: bound_ref(&range_high),
                    collations: &table.pk_collations,
                    orders: &table.pk_orders,
                };
                search_index(&self.pager, table.root_page, &spec, |phys| {
                    let vals = table.reorder_without_rowid_record(phys);
                    Ok(push_if_matches(None, vals))
                })?;
            }
            Strategy::SecondaryIndex {
                index_idx,
                eq_prefix,
                range_low,
                range_high,
            } => {
                let index = &table.indexes[index_idx];
                let spec = IndexSearchSpec {
                    eq_prefix: &eq_prefix,
                    lower: bound_ref(&range_low),
                    upper: bound_ref(&range_high),
                    collations: &index.collations,
                    orders: &index.orders,
                };
                search_index(&self.pager, index.root_page, &spec, |entry| {
                    let fetched =
                        self.fetch_row_by_index_entry(table, &index.column_indices, &entry)?;
                    if let Some((rid, vals)) = fetched {
                        Ok(push_if_matches(rid, vals))
                    } else {
                        Ok(true)
                    }
                })?;
            }
            Strategy::FullScan => {
                if table.without_rowid {
                    scan_index(&self.pager, table.root_page, |phys| {
                        let vals = table.reorder_without_rowid_record(phys);
                        Ok(push_if_matches(None, vals))
                    })?;
                } else {
                    scan_table(&self.pager, table.root_page, |rid, raw| {
                        let vals = table.materialize_rowid_record(rid, raw);
                        Ok(push_if_matches(Some(rid), vals))
                    })?;
                }
            }
        }

        if !order_specs.is_empty() {
            sort_rows(&mut rows, &order_specs, encoding);
        }
        if let Some(lim) = query.limit {
            rows.truncate(lim);
        }
        Ok(rows)
    }

    fn fetch_row_by_index_entry(
        &self,
        table: &TableSchema,
        idx_cols: &[usize],
        entry: &[Value],
    ) -> Result<Option<(Option<i64>, Vec<Value>)>> {
        if !table.without_rowid {
            let Some(rowid) = entry.last().and_then(Value::as_i64) else {
                return Err(SqliteError::CorruptPage {
                    page: table.root_page,
                    detail: "secondary index entry missing trailing integer rowid".to_owned(),
                });
            };
            let Some(raw) = lookup_rowid(&self.pager, table.root_page, rowid)? else {
                return Ok(None);
            };
            return Ok(Some((
                Some(rowid),
                table.materialize_rowid_record(rowid, raw),
            )));
        }

        let mut pk_vals = Vec::with_capacity(table.pk_columns.len());
        let mut trailing_pos = idx_cols.len();
        for &pk_col in &table.pk_columns {
            let src_pos = if let Some(pos) = idx_cols.iter().position(|&c| c == pk_col) {
                pos
            } else {
                let p = trailing_pos;
                trailing_pos += 1;
                p
            };
            let Some(val) = entry.get(src_pos) else {
                return Err(SqliteError::CorruptPage {
                    page: table.root_page,
                    detail: "secondary index entry missing PK column".to_owned(),
                });
            };
            pk_vals.push(val.clone());
        }

        let spec = IndexSearchSpec {
            eq_prefix: &pk_vals,
            lower: Bound::Unbounded,
            upper: Bound::Unbounded,
            collations: &table.pk_collations,
            orders: &table.pk_orders,
        };
        let mut found = None;
        search_index(&self.pager, table.root_page, &spec, |phys| {
            found = Some(table.reorder_without_rowid_record(phys));
            Ok(false)
        })?;
        Ok(found.map(|vals| (None, vals)))
    }

    fn execute_join_view_query(&self, jdef: &JoinViewDef, query: &Query) -> Result<Vec<Row>> {
        if jdef.joins.len() > MAX_VIEW_JOINS {
            return Err(SqliteError::InvalidQuery(format!(
                "join view has {} joins, exceeding maximum {MAX_VIEW_JOINS}",
                jdef.joins.len()
            )));
        }
        let (base_query, post_filters) = split_view_query(self, jdef, query)?;
        let post_resolved = resolve_view_filters(jdef, &post_filters)?;
        if post_resolved.iter().any(ResolvedFilter::is_impossible) {
            return Ok(Vec::new());
        }
        let order_specs = resolve_view_order_by(jdef, &query.order_by)?;

        let base_rows = self.query(&base_query)?;
        let out_col_names: Arc<Vec<String>> = Arc::new(
            jdef.projections
                .iter()
                .map(|p| p.output_name.clone())
                .collect(),
        );
        let encoding = self.pager.header().text_encoding;
        let early_limit = if order_specs.is_empty() {
            query.limit
        } else {
            None
        };
        let mut expanded_combos = 0_usize;
        let mut results = Vec::new();
        let mut slots = Vec::with_capacity(1 + jdef.joins.len());
        let mut stack = Vec::with_capacity(jdef.joins.len());

        for base_row in base_rows {
            slots.clear();
            slots.push(base_row.into_values());
            if !self.expand_join_dfs(
                jdef,
                &mut slots,
                &mut stack,
                &out_col_names,
                &post_resolved,
                encoding,
                early_limit,
                &mut expanded_combos,
                &mut results,
            )? {
                break;
            }
        }

        if !order_specs.is_empty() {
            sort_rows(&mut results, &order_specs, encoding);
        }
        if let Some(lim) = query.limit {
            results.truncate(lim);
        }
        Ok(results)
    }

    fn fetch_join_candidates(
        &self,
        join: &LeftJoinSpec,
        slots: &[Vec<Value>],
    ) -> Result<Vec<Vec<Value>>> {
        let join_table = self.table(&join.table_name)?;
        let mut join_filters = Vec::with_capacity(join.on_pairs.len());
        let mut has_null_key = false;
        for &(left_slot, left_col, right_col) in &join.on_pairs {
            let val = &slots[left_slot][left_col];
            if val.is_null() {
                has_null_key = true;
                break;
            }
            join_filters.push((
                join_table.columns[right_col].name.clone(),
                Predicate::Eq(val.clone()),
            ));
        }

        let mut candidates: Vec<Vec<Value>> = if has_null_key {
            Vec::new()
        } else {
            let jq = Query {
                target: join_table.name.clone(),
                filters: join_filters,
                order_by: Vec::new(),
                limit: None,
            };
            self.execute_table_query(join_table, &jq)?
                .into_iter()
                .map(Row::into_values)
                .collect()
        };
        if candidates.is_empty() {
            candidates.push(vec![Value::Null; join_table.columns.len()]);
        }
        Ok(candidates)
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_join_dfs(
        &self,
        jdef: &JoinViewDef,
        slots: &mut Vec<Vec<Value>>,
        stack: &mut Vec<JoinFrame>,
        out_col_names: &Arc<Vec<String>>,
        post_resolved: &[ResolvedFilter],
        encoding: TextEncoding,
        early_limit: Option<usize>,
        expanded_combos: &mut usize,
        results: &mut Vec<Row>,
    ) -> Result<bool> {
        if jdef.joins.is_empty() {
            return emit_join_row(
                jdef,
                slots,
                out_col_names,
                post_resolved,
                encoding,
                early_limit,
                expanded_combos,
                results,
            );
        }

        stack.clear();
        stack.push(JoinFrame {
            candidates: self.fetch_join_candidates(&jdef.joins[0], slots)?,
            next_idx: 0,
        });

        while let Some(top) = stack.last_mut() {
            if top.next_idx < top.candidates.len() {
                let idx = top.next_idx;
                top.next_idx += 1;
                let row_vals = core::mem::take(&mut top.candidates[idx]);
                slots.push(row_vals);

                let depth = stack.len();
                if depth == jdef.joins.len() {
                    let keep_going = emit_join_row(
                        jdef,
                        slots,
                        out_col_names,
                        post_resolved,
                        encoding,
                        early_limit,
                        expanded_combos,
                        results,
                    )?;
                    let _ = slots.pop();
                    if !keep_going {
                        stack.clear();
                        return Ok(false);
                    }
                } else {
                    let candidates = self.fetch_join_candidates(&jdef.joins[depth], slots)?;
                    stack.push(JoinFrame {
                        candidates,
                        next_idx: 0,
                    });
                }
            } else {
                let _ = stack.pop();
                if !stack.is_empty() {
                    let _ = slots.pop();
                }
            }
        }
        Ok(true)
    }
}

struct JoinFrame {
    candidates: Vec<Vec<Value>>,
    next_idx: usize,
}

#[allow(clippy::too_many_arguments)]
fn emit_join_row(
    jdef: &JoinViewDef,
    slots: &[Vec<Value>],
    out_col_names: &Arc<Vec<String>>,
    post_resolved: &[ResolvedFilter],
    encoding: TextEncoding,
    early_limit: Option<usize>,
    expanded_combos: &mut usize,
    results: &mut Vec<Row>,
) -> Result<bool> {
    *expanded_combos += 1;
    if *expanded_combos > MAX_JOIN_COMBINATIONS {
        return Err(SqliteError::InvalidQuery(format!(
            "join view expansion exceeded {MAX_JOIN_COMBINATIONS} combinations"
        )));
    }
    let mut projected = Vec::with_capacity(jdef.projections.len());
    for proj in &jdef.projections {
        projected.push(slots[proj.source_slot][proj.source_col_idx].clone());
    }
    let row = Row {
        columns: Arc::clone(out_col_names),
        rowid: None,
        values: projected,
    };
    if matches_all_filters(&row, post_resolved, encoding) {
        results.push(row);
        if let Some(lim) = early_limit
            && results.len() >= lim
        {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Debug, Clone, Copy)]
enum PkAccessMode {
    RowidAlias,
    WithoutRowid,
    AutoIndex { index_idx: usize },
}

fn resolve_pk_mode(table: &TableSchema) -> Result<PkAccessMode> {
    if table.pk_columns.is_empty() {
        return Err(SqliteError::InvalidQuery(format!(
            "table '{}' has no PRIMARY KEY",
            table.name
        )));
    }
    if table.without_rowid {
        return Ok(PkAccessMode::WithoutRowid);
    }
    if table.rowid_alias_col.is_some() {
        return Ok(PkAccessMode::RowidAlias);
    }
    let Some(index_idx) = table
        .indexes
        .iter()
        .position(|idx| !idx.is_partial && idx.unique && idx.column_indices == table.pk_columns)
    else {
        return Err(SqliteError::CorruptSchema(format!(
            "table '{}' missing primary key autoindex",
            table.name
        )));
    };
    Ok(PkAccessMode::AutoIndex { index_idx })
}

/// Reusable prepared primary-key lookup plan with column projection.
///
/// Created via [`SqliteDb::prepare_pk`]. Caches the resolved table schema, primary-key
/// access strategy, and physical column projection order so repeated lookups perform zero
/// schema, planner, or column-name allocations.
pub struct PreparedPkLookup<'db> {
    db: &'db SqliteDb,
    table: &'db TableSchema,
    mode: PkAccessMode,
    steps: Vec<ProjectionStep>,
    out_len: usize,
}

impl PreparedPkLookup<'_> {
    /// Return the number of projected output columns configured for this statement.
    #[must_use]
    pub fn column_count(&self) -> usize {
        self.out_len
    }

    /// Execute this prepared PK lookup, writing projected columns into `out`.
    ///
    /// Returns `Ok(true)` if a matching row was found (leaving `out` populated in projected column
    /// order), or `Ok(false)` if no row matched. Existing `Value::Text` and `Value::Blob` buffers
    /// inside `out` are reused without reallocation.
    pub fn lookup_into(&self, pk_values: &[ValueRef<'_>], out: &mut [Value]) -> Result<bool> {
        if pk_values.len() != self.table.pk_columns.len() {
            return Err(SqliteError::InvalidQuery(format!(
                "table '{}' PRIMARY KEY expects {} values, got {}",
                self.table.name,
                self.table.pk_columns.len(),
                pk_values.len()
            )));
        }
        if out.len() != self.out_len {
            return Err(SqliteError::InvalidQuery(format!(
                "prepared lookup for '{}' expects {} output slots, got {}",
                self.table.name,
                self.out_len,
                out.len()
            )));
        }
        let Some((rowid, found)) = self.db.lookup_pk_cell(self.table, self.mode, pk_values)? else {
            return Ok(false);
        };
        decode_projected_into(
            found.as_slice(),
            self.db.pager.header().text_encoding,
            &self.steps,
            rowid,
            out,
        )?;
        Ok(true)
    }

    /// Execute this prepared PK lookup and return projected column values as an owned vector.
    pub fn lookup(&self, pk_values: &[ValueRef<'_>]) -> Result<Option<Vec<Value>>> {
        let mut out = vec![Value::Null; self.out_len];
        if self.lookup_into(pk_values, &mut out)? {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }
}

fn open_path_with_cache(path: &Path, cache_pages: usize) -> Result<SqliteDb> {
    let pager = Pager::open_file(path, cache_pages)?;
    let schema = Schema::load(&pager)?;
    Ok(SqliteDb { pager, schema })
}

fn open_bytes_with_cache(bytes: &[u8], cache_pages: usize) -> Result<SqliteDb> {
    let pager = Pager::open_bytes(bytes, cache_pages)?;
    let schema = Schema::load(&pager)?;
    Ok(SqliteDb { pager, schema })
}

fn find_view_col(jdef: &JoinViewDef, target_name: &str, col_name: &str) -> Result<usize> {
    let Some(idx) = jdef
        .projections
        .iter()
        .position(|p| p.output_name.eq_ignore_ascii_case(col_name))
    else {
        return Err(SqliteError::ColumnNotFound {
            table: target_name.to_owned(),
            column: col_name.to_owned(),
        });
    };
    Ok(idx)
}

fn split_view_query(
    db: &SqliteDb,
    jdef: &JoinViewDef,
    query: &Query,
) -> Result<(Query, Vec<(String, Predicate)>)> {
    let base_table = db.table(&jdef.base_table)?;
    let mut base_filters = Vec::new();
    let mut post_filters = Vec::new();

    for (col_name, pred) in &query.filters {
        let proj_idx = find_view_col(jdef, &query.target, col_name)?;
        let proj = &jdef.projections[proj_idx];
        if proj.source_slot == 0 {
            let base_col_name = base_table.columns[proj.source_col_idx].name.clone();
            base_filters.push((base_col_name, pred.clone()));
        } else {
            post_filters.push((col_name.clone(), pred.clone()));
        }
    }

    let push_limit = if post_filters.is_empty() && query.order_by.is_empty() {
        query.limit
    } else {
        None
    };

    Ok((
        Query {
            target: base_table.name.clone(),
            filters: base_filters,
            order_by: Vec::new(),
            limit: push_limit,
        },
        post_filters,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterTarget {
    Column(usize),
    Rowid,
}

#[derive(Debug, Clone)]
struct ResolvedFilter {
    target: FilterTarget,
    collation: Collation,
    predicate: Predicate,
}

impl ResolvedFilter {
    fn is_impossible(&self) -> bool {
        match &self.predicate {
            Predicate::Eq(v)
            | Predicate::Lt(v)
            | Predicate::Le(v)
            | Predicate::Gt(v)
            | Predicate::Ge(v) => v.is_null(),
            Predicate::Between { low, high } => low.is_null() || high.is_null(),
            Predicate::In(vals) => vals.is_empty() || vals.iter().all(Value::is_null),
            Predicate::IsNull | Predicate::IsNotNull => false,
        }
    }
}

fn coerce_predicate(pred: &Predicate, affinity: Affinity) -> Predicate {
    match pred {
        Predicate::Eq(v) => Predicate::Eq(apply_affinity(v, affinity)),
        Predicate::Lt(v) => Predicate::Lt(apply_affinity(v, affinity)),
        Predicate::Le(v) => Predicate::Le(apply_affinity(v, affinity)),
        Predicate::Gt(v) => Predicate::Gt(apply_affinity(v, affinity)),
        Predicate::Ge(v) => Predicate::Ge(apply_affinity(v, affinity)),
        Predicate::Between { low, high } => Predicate::Between {
            low: apply_affinity(low, affinity),
            high: apply_affinity(high, affinity),
        },
        Predicate::IsNull => Predicate::IsNull,
        Predicate::IsNotNull => Predicate::IsNotNull,
        Predicate::In(vals) => {
            Predicate::In(vals.iter().map(|v| apply_affinity(v, affinity)).collect())
        }
    }
}

fn resolve_table_filters(
    table: &TableSchema,
    filters: &[(String, Predicate)],
) -> Result<Vec<ResolvedFilter>> {
    let mut out = Vec::with_capacity(filters.len());
    for (col_name, pred) in filters {
        if let Some(col_idx) = table.column_index(col_name) {
            let col = &table.columns[col_idx];
            let target = if table.rowid_alias_col == Some(col_idx) {
                FilterTarget::Rowid
            } else {
                FilterTarget::Column(col_idx)
            };
            out.push(ResolvedFilter {
                target,
                collation: col.collation,
                predicate: coerce_predicate(pred, col.affinity),
            });
        } else if !table.without_rowid
            && (col_name.eq_ignore_ascii_case("rowid")
                || col_name.eq_ignore_ascii_case("_rowid_")
                || col_name.eq_ignore_ascii_case("oid"))
        {
            out.push(ResolvedFilter {
                target: FilterTarget::Rowid,
                collation: Collation::Binary,
                predicate: coerce_predicate(pred, Affinity::Integer),
            });
        } else {
            return Err(SqliteError::ColumnNotFound {
                table: table.name.clone(),
                column: col_name.clone(),
            });
        }
    }
    Ok(out)
}

fn resolve_view_filters(
    jdef: &JoinViewDef,
    filters: &[(String, Predicate)],
) -> Result<Vec<ResolvedFilter>> {
    let mut out = Vec::with_capacity(filters.len());
    for (col_name, pred) in filters {
        let idx = find_view_col(jdef, &jdef.base_table, col_name)?;
        let aff = jdef.projections[idx].affinity;
        out.push(ResolvedFilter {
            target: FilterTarget::Column(idx),
            collation: Collation::Binary,
            predicate: coerce_predicate(pred, aff),
        });
    }
    Ok(out)
}

fn resolve_table_order_by(
    table: &TableSchema,
    order_by: &[(String, SortOrder)],
) -> Result<Vec<(usize, Collation, SortOrder)>> {
    let mut out = Vec::with_capacity(order_by.len());
    for (col_name, dir) in order_by {
        let Some(col_idx) = table.column_index(col_name) else {
            return Err(SqliteError::ColumnNotFound {
                table: table.name.clone(),
                column: col_name.clone(),
            });
        };
        out.push((col_idx, table.columns[col_idx].collation, *dir));
    }
    Ok(out)
}

fn resolve_view_order_by(
    jdef: &JoinViewDef,
    order_by: &[(String, SortOrder)],
) -> Result<Vec<(usize, Collation, SortOrder)>> {
    let mut out = Vec::with_capacity(order_by.len());
    for (col_name, dir) in order_by {
        let col_idx = find_view_col(jdef, &jdef.base_table, col_name)?;
        out.push((col_idx, Collation::Binary, *dir));
    }
    Ok(out)
}

fn matches_all_filters(row: &Row, filters: &[ResolvedFilter], encoding: TextEncoding) -> bool {
    filters.iter().all(|f| match f.target {
        FilterTarget::Column(idx) => {
            matches_single_value(&row.values[idx], &f.predicate, f.collation, encoding)
        }
        FilterTarget::Rowid => {
            let rid_val = row.rowid.map_or(Value::Null, Value::Integer);
            matches_single_value(&rid_val, &f.predicate, f.collation, encoding)
        }
    })
}

fn matches_single_value(
    actual: &Value,
    pred: &Predicate,
    collation: Collation,
    encoding: TextEncoding,
) -> bool {
    match pred {
        Predicate::IsNull => actual.is_null(),
        Predicate::IsNotNull => !actual.is_null(),
        Predicate::Eq(rhs) => {
            !actual.is_null()
                && !rhs.is_null()
                && cmp_values(actual, rhs, collation, encoding) == Ordering::Equal
        }
        Predicate::Lt(rhs) => {
            !actual.is_null()
                && !rhs.is_null()
                && cmp_values(actual, rhs, collation, encoding) == Ordering::Less
        }
        Predicate::Le(rhs) => {
            !actual.is_null()
                && !rhs.is_null()
                && cmp_values(actual, rhs, collation, encoding) != Ordering::Greater
        }
        Predicate::Gt(rhs) => {
            !actual.is_null()
                && !rhs.is_null()
                && cmp_values(actual, rhs, collation, encoding) == Ordering::Greater
        }
        Predicate::Ge(rhs) => {
            !actual.is_null()
                && !rhs.is_null()
                && cmp_values(actual, rhs, collation, encoding) != Ordering::Less
        }
        Predicate::Between { low, high } => {
            !actual.is_null()
                && !low.is_null()
                && !high.is_null()
                && cmp_values(actual, low, collation, encoding) != Ordering::Less
                && cmp_values(actual, high, collation, encoding) != Ordering::Greater
        }
        Predicate::In(vals) => {
            !actual.is_null()
                && vals.iter().any(|rhs| {
                    !rhs.is_null()
                        && cmp_values(actual, rhs, collation, encoding) == Ordering::Equal
                })
        }
    }
}

enum Strategy {
    RowidPoint(i64),
    RowidRange {
        low: Bound<i64>,
        high: Bound<i64>,
    },
    PrimaryKey {
        eq_prefix: Vec<Value>,
        range_low: Bound<Value>,
        range_high: Bound<Value>,
    },
    SecondaryIndex {
        index_idx: usize,
        eq_prefix: Vec<Value>,
        range_low: Bound<Value>,
        range_high: Bound<Value>,
    },
    FullScan,
}

struct PlannedTableQuery {
    access_path: AccessPath,
    strategy: Strategy,
}

fn bound_ref(b: &Bound<Value>) -> Bound<&Value> {
    match b {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(v) => Bound::Included(v),
        Bound::Excluded(v) => Bound::Excluded(v),
    }
}

fn find_eq_for_col(
    table: &TableSchema,
    filters: &[ResolvedFilter],
    col_idx: usize,
) -> Option<Value> {
    filters.iter().find_map(|f| {
        let matches_col = match f.target {
            FilterTarget::Column(c) => c == col_idx,
            FilterTarget::Rowid => table.rowid_alias_col == Some(col_idx),
        };
        if matches_col
            && let Predicate::Eq(v) = &f.predicate
            && !v.is_null()
        {
            Some(v.clone())
        } else {
            None
        }
    })
}

fn find_range_for_col(
    table: &TableSchema,
    filters: &[ResolvedFilter],
    col_idx: usize,
) -> (Bound<Value>, Bound<Value>) {
    let mut low = Bound::Unbounded;
    let mut high = Bound::Unbounded;
    for f in filters {
        let matches_col = match f.target {
            FilterTarget::Column(c) => c == col_idx,
            FilterTarget::Rowid => table.rowid_alias_col == Some(col_idx),
        };
        if !matches_col {
            continue;
        }
        match &f.predicate {
            Predicate::Gt(v) if !v.is_null() => low = Bound::Excluded(v.clone()),
            Predicate::Ge(v) if !v.is_null() => low = Bound::Included(v.clone()),
            Predicate::Lt(v) if !v.is_null() => high = Bound::Excluded(v.clone()),
            Predicate::Le(v) if !v.is_null() => high = Bound::Included(v.clone()),
            Predicate::Between { low: l, high: h } if !l.is_null() && !h.is_null() => {
                low = Bound::Included(l.clone());
                high = Bound::Included(h.clone());
            }
            _ => {}
        }
    }
    // Avoid visiting leading NULL index entries when upper-bounded without explicit lower bound.
    if matches!(low, Bound::Unbounded) && !matches!(high, Bound::Unbounded) {
        low = Bound::Excluded(Value::Null);
    }
    (low, high)
}

fn extract_rowid_range(filters: &[ResolvedFilter]) -> Option<(Bound<i64>, Bound<i64>)> {
    let mut low = Bound::Unbounded;
    let mut high = Bound::Unbounded;
    let mut any = false;
    for f in filters {
        if f.target != FilterTarget::Rowid {
            continue;
        }
        match &f.predicate {
            Predicate::Gt(Value::Integer(i)) => {
                low = Bound::Excluded(*i);
                any = true;
            }
            Predicate::Ge(Value::Integer(i)) => {
                low = Bound::Included(*i);
                any = true;
            }
            Predicate::Lt(Value::Integer(i)) => {
                high = Bound::Excluded(*i);
                any = true;
            }
            Predicate::Le(Value::Integer(i)) => {
                high = Bound::Included(*i);
                any = true;
            }
            Predicate::Between {
                low: Value::Integer(l),
                high: Value::Integer(h),
            } => {
                low = Bound::Included(*l);
                high = Bound::Included(*h);
                any = true;
            }
            _ => {}
        }
    }
    any.then_some((low, high))
}

fn plan_table_access(table: &TableSchema, filters: &[ResolvedFilter]) -> PlannedTableQuery {
    if !table.without_rowid {
        for f in filters {
            if f.target == FilterTarget::Rowid
                && let Predicate::Eq(Value::Integer(r)) = f.predicate
            {
                return PlannedTableQuery {
                    access_path: AccessPath::RowidLookup(r),
                    strategy: Strategy::RowidPoint(r),
                };
            }
        }
    }

    // Score candidate B-tree indexes (WITHOUT ROWID primary key + secondary indexes).
    let mut best_score: (usize, u8, u8, u8) = (0, 0, 0, 0);
    let mut best_plan: Option<PlannedTableQuery> = None;

    let mut consider = |cols: &[usize], is_pk: bool, is_unique: bool, index_opt: Option<usize>| {
        let mut eq_prefix = Vec::new();
        for &c in cols {
            if let Some(val) = find_eq_for_col(table, filters, c) {
                eq_prefix.push(val);
            } else {
                break;
            }
        }
        let (range_low, range_high) = if eq_prefix.len() < cols.len() {
            find_range_for_col(table, filters, cols[eq_prefix.len()])
        } else {
            (Bound::Unbounded, Bound::Unbounded)
        };
        let has_range = !matches!(range_low, Bound::Unbounded);
        if eq_prefix.is_empty() && !has_range {
            return;
        }
        let score = (
            eq_prefix.len(),
            u8::from(has_range),
            u8::from(is_pk),
            u8::from(is_unique),
        );
        if score > best_score {
            best_score = score;
            let eq_cols = eq_prefix.len();
            best_plan = Some(if let Some(index_idx) = index_opt {
                PlannedTableQuery {
                    access_path: AccessPath::IndexSearch {
                        index_name: table.indexes[index_idx].name.clone(),
                        eq_cols,
                        has_range,
                    },
                    strategy: Strategy::SecondaryIndex {
                        index_idx,
                        eq_prefix,
                        range_low,
                        range_high,
                    },
                }
            } else {
                PlannedTableQuery {
                    access_path: AccessPath::PrimaryKeySearch { eq_cols, has_range },
                    strategy: Strategy::PrimaryKey {
                        eq_prefix,
                        range_low,
                        range_high,
                    },
                }
            });
        }
    };

    if table.without_rowid && !table.pk_columns.is_empty() {
        consider(&table.pk_columns, true, true, None);
    }
    for (idx_i, index) in table.indexes.iter().enumerate() {
        if !index.is_partial && !index.column_indices.is_empty() {
            consider(&index.column_indices, false, index.unique, Some(idx_i));
        }
    }

    if let Some(plan) = best_plan {
        return plan;
    }

    if !table.without_rowid
        && let Some((low, high)) = extract_rowid_range(filters)
    {
        return PlannedTableQuery {
            access_path: AccessPath::RowidRange,
            strategy: Strategy::RowidRange { low, high },
        };
    }

    PlannedTableQuery {
        access_path: AccessPath::FullTableScan,
        strategy: Strategy::FullScan,
    }
}

fn sort_rows(rows: &mut [Row], specs: &[(usize, Collation, SortOrder)], encoding: TextEncoding) {
    rows.sort_by(|a, b| {
        for &(col_idx, coll, dir) in specs {
            let ord = cmp_values(&a.values[col_idx], &b.values[col_idx], coll, encoding);
            let directed = match dir {
                SortOrder::Asc => ord,
                SortOrder::Desc => ord.reverse(),
            };
            if directed != Ordering::Equal {
                return directed;
            }
        }
        Ordering::Equal
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::SQLITE_MAGIC;

    fn minimal_empty_db() -> SqliteDb {
        let mut page = vec![0_u8; 512];
        page[0..16].copy_from_slice(SQLITE_MAGIC);
        page[16..18].copy_from_slice(&512_u16.to_be_bytes());
        page[18] = 1;
        page[19] = 1;
        page[21] = 64;
        page[22] = 32;
        page[23] = 32;
        page[28..32].copy_from_slice(&1_u32.to_be_bytes());
        page[44..48].copy_from_slice(&4_u32.to_be_bytes());
        page[56..60].copy_from_slice(&1_u32.to_be_bytes());
        page[100] = 0x0D;
        page[105..107].copy_from_slice(&512_u16.to_be_bytes());
        SqliteDb::open_bytes(&page).expect("open minimal empty db")
    }

    #[test]
    fn execute_join_view_query_rejects_excess_joins() {
        let db = minimal_empty_db();
        let joins = (0..=MAX_VIEW_JOINS)
            .map(|i| LeftJoinSpec {
                table_name: "t".to_owned(),
                alias: format!("t{i}"),
                on_pairs: vec![(0, 0, 0)],
            })
            .collect();
        let jdef = JoinViewDef {
            base_table: "t".to_owned(),
            projections: Vec::new(),
            joins,
        };
        let err = db
            .execute_join_view_query(&jdef, &Query::new("v"))
            .expect_err("must reject joins > MAX_VIEW_JOINS");
        assert!(matches!(err, SqliteError::InvalidQuery(_)));
    }
}
