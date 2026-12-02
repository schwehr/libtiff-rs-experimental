// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `sqlite_schema` reader and `SQLite` DDL parser for tables, indexes, `WITHOUT ROWID`, and views.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use crate::btree::scan_table;
use crate::error::{Result, SqliteError};
use crate::pager::Pager;
use crate::record::{Affinity, Collation, SortOrder, Value};

/// Column metadata parsed from a `CREATE TABLE` DDL statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnSchema {
    /// Column name as declared in `CREATE TABLE`.
    pub name: String,
    /// Declared `SQLite` type name (empty string if omitted).
    pub declared_type: String,
    /// `SQLite` type affinity derived from `declared_type`.
    pub affinity: Affinity,
    /// Column default collation (`BINARY` unless `COLLATE` specified).
    pub collation: Collation,
}

/// Metadata for a B-tree secondary index or `sqlite_autoindex_*` on a table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSchema {
    /// Index name in `sqlite_schema`.
    pub name: String,
    /// Owning table name.
    pub table_name: String,
    /// 1-based root page number of this index B-tree.
    pub root_page: u32,
    /// Indexed column indices into [`TableSchema::columns`].
    pub column_indices: Vec<usize>,
    /// Collation for each indexed column.
    pub collations: Vec<Collation>,
    /// Sort direction (`ASC` / `DESC`) for each indexed column.
    pub orders: Vec<SortOrder>,
    /// Whether this index enforces uniqueness.
    pub unique: bool,
    /// Whether this index has a partial `WHERE` filter (cannot serve unfiltered queries directly).
    pub is_partial: bool,
}

/// Metadata for a `SQLite` table parsed from `sqlite_schema`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableSchema {
    /// Table name as stored in `sqlite_schema`.
    pub name: String,
    /// 1-based root page number (`0x05`/`0x0D` for rowid tables, `0x02`/`0x0A` for `WITHOUT ROWID`).
    pub root_page: u32,
    /// Logical column list in `CREATE TABLE` declaration order.
    pub columns: Vec<ColumnSchema>,
    /// Whether the table was created with `WITHOUT ROWID`.
    pub without_rowid: bool,
    /// Column index aliasing `rowid` (`INTEGER PRIMARY KEY` on a rowid table), if any.
    pub rowid_alias_col: Option<usize>,
    /// Logical column indices forming the `PRIMARY KEY` (in PK order).
    pub pk_columns: Vec<usize>,
    /// Sort direction for each `PRIMARY KEY` column.
    pub pk_orders: Vec<SortOrder>,
    /// Physical B-tree column index -> logical `columns` index mapping for `WITHOUT ROWID` tables.
    pub physical_to_logical: Vec<usize>,
    /// Logical `columns` index -> physical B-tree position mapping for `WITHOUT ROWID` tables.
    pub logical_to_physical: Vec<usize>,
    /// Secondary indexes and rowid autoindexes attached to this table.
    pub indexes: Vec<IndexSchema>,
    pub(crate) col_names: Arc<Vec<String>>,
    pub(crate) pk_collations: Vec<Collation>,
    pub(crate) pk_affinities: Vec<Affinity>,
}

impl TableSchema {
    /// Look up a logical column index by ASCII case-insensitive name.
    #[must_use]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.columns
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(name))
    }

    /// Reorder a `WITHOUT ROWID` physical index B-tree record into logical `CREATE TABLE` order.
    #[must_use]
    pub fn reorder_without_rowid_record(&self, physical: Vec<Value>) -> Vec<Value> {
        let mut out = vec![Value::Null; self.columns.len()];
        for (phys_idx, val) in physical.into_iter().enumerate() {
            if let Some(&log_idx) = self.physical_to_logical.get(phys_idx) {
                out[log_idx] = val;
            }
        }
        self.apply_read_affinity(&mut out);
        out
    }

    /// Expand a rowid table record into logical column order, filling `INTEGER PRIMARY KEY` with `rowid`.
    #[must_use]
    pub fn materialize_rowid_record(&self, rowid: i64, mut values: Vec<Value>) -> Vec<Value> {
        if values.len() < self.columns.len() {
            values.resize(self.columns.len(), Value::Null);
        }
        if let Some(pk_col) = self.rowid_alias_col {
            values[pk_col] = Value::Integer(rowid);
        }
        self.apply_read_affinity(&mut values);
        values
    }

    #[allow(clippy::cast_precision_loss)]
    fn apply_read_affinity(&self, values: &mut [Value]) {
        for (col, val) in self.columns.iter().zip(values.iter_mut()) {
            if col.affinity == Affinity::Real
                && let Value::Integer(i) = *val
            {
                *val = Value::Real(i as f64);
            }
        }
    }
}

/// Maximum number of `LEFT JOIN` clauses permitted in a parsed join view (matches `SQLITE_MAX_JOIN`).
pub const MAX_VIEW_JOINS: usize = 64;

/// Output column mapping for a [`JoinViewDef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewProjection {
    /// Output column name exposed by the view.
    pub output_name: String,
    /// `0` for the base table, `1..=joins.len()` for the corresponding `LEFT JOIN` table.
    pub source_slot: usize,
    /// Column index within the source table.
    pub source_col_idx: usize,
    /// Type affinity inherited from the underlying column.
    pub affinity: Affinity,
}

/// Single `LEFT JOIN` step inside a [`JoinViewDef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftJoinSpec {
    /// Joined base table name.
    pub table_name: String,
    /// Alias assigned in the `CREATE VIEW` query.
    pub alias: String,
    /// Equality predicates `(left_slot, left_col_idx, right_col_idx)` in the `ON` clause.
    pub on_pairs: Vec<(usize, usize, usize)>,
}

/// Parsed representation of a `SELECT ... FROM <base> (LEFT JOIN <tbl> ON ...)*` view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinViewDef {
    /// Primary driving table name.
    pub base_table: String,
    /// Output columns in view order.
    pub projections: Vec<ViewProjection>,
    /// Left-joined lookup tables.
    pub joins: Vec<LeftJoinSpec>,
}

/// Parsed `CREATE VIEW` entry from `sqlite_schema`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewSchema {
    /// View name in `sqlite_schema`.
    pub name: String,
    /// Original SQL definition.
    pub sql: String,
    /// Structured join definition when the view matches `FROM <tbl> (LEFT JOIN ...)*`.
    pub join_def: Option<JoinViewDef>,
}

/// Complete database catalog loaded from page 1 (`sqlite_schema`).
#[derive(Debug, Clone)]
pub struct Schema {
    tables: Vec<TableSchema>,
    views: Vec<ViewSchema>,
}

#[inline]
fn cmp_ascii_ci(a: &str, b: &str) -> Ordering {
    a.bytes()
        .map(|c| c.to_ascii_lowercase())
        .cmp(b.bytes().map(|c| c.to_ascii_lowercase()))
}

impl Schema {
    /// Load and parse all table, index, and view definitions from page 1 (`sqlite_schema`).
    pub fn load(pager: &Pager) -> Result<Self> {
        let mut raw_tables: Vec<(String, u32, String)> = Vec::new();
        let mut raw_indexes: Vec<(String, String, u32, Option<String>)> = Vec::new();
        let mut raw_views: Vec<(String, String)> = Vec::new();

        scan_table(pager, 1, |_rowid, row| {
            if row.len() < 5 {
                return Err(SqliteError::CorruptSchema(format!(
                    "sqlite_schema row has {} columns, expected 5",
                    row.len()
                )));
            }
            let Some(obj_type) = row[0].as_str() else {
                return Err(SqliteError::CorruptSchema(
                    "sqlite_schema.type is not TEXT".into(),
                ));
            };
            let Some(name) = row[1].as_str() else {
                return Err(SqliteError::CorruptSchema(
                    "sqlite_schema.name is not TEXT".into(),
                ));
            };
            let Some(tbl_name) = row[2].as_str() else {
                return Err(SqliteError::CorruptSchema(
                    "sqlite_schema.tbl_name is not TEXT".into(),
                ));
            };
            let Some(root_page_i64) = row[3].as_i64() else {
                return Err(SqliteError::CorruptSchema(
                    "sqlite_schema.rootpage is not INTEGER".into(),
                ));
            };
            let Ok(root_page) = u32::try_from(root_page_i64) else {
                return Err(SqliteError::CorruptSchema(format!(
                    "invalid rootpage {root_page_i64}"
                )));
            };
            let sql = match &row[4] {
                Value::Text(s) => Some(s.clone()),
                Value::Null => None,
                _ => {
                    return Err(SqliteError::CorruptSchema(
                        "sqlite_schema.sql must be TEXT or NULL".into(),
                    ));
                }
            };

            match obj_type {
                "table" => {
                    if let Some(ddl) = sql {
                        raw_tables.push((name.to_owned(), root_page, ddl));
                    }
                }
                "index" => {
                    raw_indexes.push((name.to_owned(), tbl_name.to_owned(), root_page, sql));
                }
                "view" => {
                    if let Some(ddl) = sql {
                        raw_views.push((name.to_owned(), ddl));
                    }
                }
                _ => {}
            }
            Ok(true)
        })?;

        let mut tables = BTreeMap::new();
        let mut autoindex_defs: BTreeMap<String, Vec<AutoIndexDef>> = BTreeMap::new();
        for (name, root_page, ddl) in raw_tables {
            let (table, autos) = parse_create_table(&name, root_page, &ddl)?;
            let key = table.name.to_ascii_lowercase();
            autoindex_defs.insert(key.clone(), autos);
            tables.insert(key, table);
        }

        // Attach synthetic `sqlite_schema` metadata descriptor if not explicitly present.
        for (idx_name, tbl_name, root_page, sql_opt) in raw_indexes {
            let tbl_key = tbl_name.to_ascii_lowercase();
            let Some(table) = tables.get_mut(&tbl_key) else {
                continue;
            };
            if let Some(ddl) = sql_opt {
                if let Some(idx) = parse_create_index(&idx_name, table, root_page, &ddl)? {
                    table.indexes.push(idx);
                }
            } else if let Some(defs) = autoindex_defs.get(&tbl_key)
                && let Some(auto_idx) = match_autoindex(&idx_name, table, root_page, defs)
            {
                table.indexes.push(auto_idx);
            }
        }

        let mut views = BTreeMap::new();
        for (view_name, ddl) in raw_views {
            let join_def = try_parse_left_join_view(&ddl, &tables);
            views.insert(
                view_name.to_ascii_lowercase(),
                ViewSchema {
                    name: view_name,
                    sql: ddl,
                    join_def,
                },
            );
        }

        Ok(Self {
            tables: tables.into_values().collect(),
            views: views.into_values().collect(),
        })
    }

    /// Look up a table schema by name (ASCII case-insensitive).
    #[must_use]
    pub fn table(&self, name: &str) -> Option<&TableSchema> {
        self.tables
            .binary_search_by(|t| cmp_ascii_ci(&t.name, name))
            .ok()
            .map(|idx| &self.tables[idx])
    }

    /// Look up a view schema by name (ASCII case-insensitive).
    #[must_use]
    pub fn view(&self, name: &str) -> Option<&ViewSchema> {
        self.views
            .binary_search_by(|v| cmp_ascii_ci(&v.name, name))
            .ok()
            .map(|idx| &self.views[idx])
    }

    /// Iterate over all parsed tables in name order.
    pub fn tables(&self) -> impl Iterator<Item = &TableSchema> {
        self.tables.iter()
    }

    /// Iterate over all parsed views in name order.
    pub fn views(&self) -> impl Iterator<Item = &ViewSchema> {
        self.views.iter()
    }
}

#[derive(Debug, Clone)]
struct AutoIndexDef {
    columns: Vec<usize>,
    orders: Vec<SortOrder>,
}

fn match_autoindex(
    idx_name: &str,
    table: &TableSchema,
    root_page: u32,
    defs: &[AutoIndexDef],
) -> Option<IndexSchema> {
    let suffix = idx_name.rsplit('_').next()?;
    let ordinal = suffix.parse::<usize>().ok()?;
    let def = defs.get(ordinal.checked_sub(1)?)?;
    let collations = def
        .columns
        .iter()
        .map(|&col_idx| table.columns[col_idx].collation)
        .collect();
    Some(IndexSchema {
        name: idx_name.to_owned(),
        table_name: table.name.clone(),
        root_page,
        column_indices: def.columns.clone(),
        collations,
        orders: def.orders.clone(),
        unique: true,
        is_partial: false,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Ident { text: String, quoted: bool },
    StringLit(String),
    LParen,
    RParen,
    Comma,
    Dot,
    Eq,
    Other(char),
}

impl Token {
    fn is_kw(&self, kw: &str) -> bool {
        matches!(self, Self::Ident { text, quoted: false } if text.eq_ignore_ascii_case(kw))
    }

    fn as_ident(&self) -> Option<&str> {
        match self {
            Self::Ident { text, .. } => Some(text.as_str()),
            _ => None,
        }
    }
}

fn tokenize_sql(sql: &str) -> Vec<Token> {
    let bytes = sql.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `-- ...`
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        match b {
            b'(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            b'.' => {
                tokens.push(Token::Dot);
                i += 1;
            }
            b'=' => {
                tokens.push(Token::Eq);
                i += 1;
            }
            b'\'' => {
                let s = read_quoted_sql(sql, &mut i, b'\'');
                tokens.push(Token::StringLit(s));
            }
            b'"' | b'`' => {
                let s = read_quoted_sql(sql, &mut i, b);
                tokens.push(Token::Ident {
                    text: s,
                    quoted: true,
                });
            }
            b'[' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b']' {
                    i += 1;
                }
                let s = sql[start..i].to_owned();
                if i < bytes.len() {
                    i += 1;
                }
                tokens.push(Token::Ident {
                    text: s,
                    quoted: true,
                });
            }
            _ if is_ident_char(b) => {
                let start = i;
                while i < bytes.len() && is_ident_char(bytes[i]) {
                    i += 1;
                }
                tokens.push(Token::Ident {
                    text: sql[start..i].to_owned(),
                    quoted: false,
                });
            }
            _ => {
                let ch = sql[i..].chars().next().unwrap_or(' ');
                tokens.push(Token::Other(ch));
                i += ch.len_utf8();
            }
        }
    }
    tokens
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80
}

fn read_quoted_sql(sql: &str, i: &mut usize, quote: u8) -> String {
    let bytes = sql.as_bytes();
    *i += 1;
    let mut out = String::new();
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == quote {
            if bytes.get(*i + 1) == Some(&quote) {
                out.push(quote as char);
                *i += 2;
                continue;
            }
            *i += 1;
            break;
        }
        let ch = sql[*i..].chars().next().unwrap_or(' ');
        out.push(ch);
        *i += ch.len_utf8();
    }
    out
}

fn find_matching_paren(tokens: &[Token], open_idx: usize) -> Option<usize> {
    let mut depth = 0_usize;
    for (idx, tok) in tokens.iter().enumerate().skip(open_idx) {
        match tok {
            Token::LParen => depth += 1,
            Token::RParen => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_commas(tokens: &[Token]) -> Vec<&[Token]> {
    let mut parts = Vec::new();
    let mut depth = 0_usize;
    let mut start = 0;
    for (idx, tok) in tokens.iter().enumerate() {
        match tok {
            Token::LParen => depth += 1,
            Token::RParen => depth = depth.saturating_sub(1),
            Token::Comma if depth == 0 => {
                parts.push(&tokens[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start < tokens.len() {
        parts.push(&tokens[start..]);
    }
    parts
}

fn parse_collation(name: &str) -> Collation {
    if name.eq_ignore_ascii_case("NOCASE") {
        Collation::Nocase
    } else if name.eq_ignore_ascii_case("RTRIM") {
        Collation::Rtrim
    } else {
        Collation::Binary
    }
}

fn is_col_constraint_start(tok: &Token) -> bool {
    const KWS: &[&str] = &[
        "CONSTRAINT",
        "PRIMARY",
        "NOT",
        "NULL",
        "UNIQUE",
        "CHECK",
        "DEFAULT",
        "COLLATE",
        "REFERENCES",
        "GENERATED",
        "AS",
    ];
    KWS.iter().any(|k| tok.is_kw(k))
}

fn parse_key_col_list(
    tokens: &[Token],
    columns: &[ColumnSchema],
) -> Result<(Vec<usize>, Vec<SortOrder>)> {
    let mut col_indices = Vec::new();
    let mut orders = Vec::new();
    for item in split_top_level_commas(tokens) {
        let Some(col_name) = item.first().and_then(Token::as_ident) else {
            return Err(SqliteError::CorruptSchema(
                "expected column name in key list".into(),
            ));
        };
        let Some(col_idx) = columns
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(col_name))
        else {
            return Err(SqliteError::CorruptSchema(format!(
                "unknown key column '{col_name}'"
            )));
        };
        let mut order = SortOrder::Asc;
        for tok in &item[1..] {
            if tok.is_kw("DESC") {
                order = SortOrder::Desc;
            } else if tok.is_kw("ASC") {
                order = SortOrder::Asc;
            }
        }
        col_indices.push(col_idx);
        orders.push(order);
    }
    Ok((col_indices, orders))
}

fn parse_create_table(
    table_name: &str,
    root_page: u32,
    ddl: &str,
) -> Result<(TableSchema, Vec<AutoIndexDef>)> {
    let tokens = tokenize_sql(ddl);
    let Some(open_idx) = tokens.iter().position(|t| *t == Token::LParen) else {
        return Err(SqliteError::CorruptSchema(format!(
            "CREATE TABLE '{table_name}' missing '('"
        )));
    };
    let Some(close_idx) = find_matching_paren(&tokens, open_idx) else {
        return Err(SqliteError::CorruptSchema(format!(
            "CREATE TABLE '{table_name}' missing ')'"
        )));
    };

    let tail = &tokens[close_idx + 1..];
    let mut without_rowid = false;
    let mut i = 0;
    while i < tail.len() {
        if tail[i].is_kw("WITHOUT") && tail.get(i + 1).is_some_and(|t| t.is_kw("ROWID")) {
            without_rowid = true;
            i += 2;
        } else {
            i += 1;
        }
    }

    let items = split_top_level_commas(&tokens[open_idx + 1..close_idx]);
    let mut columns = Vec::new();
    let mut pk_cols = Vec::new();
    let mut pk_orders = Vec::new();
    let mut raw_autos: Vec<(bool, Vec<usize>, Vec<SortOrder>)> = Vec::new();

    for item in items {
        if item.is_empty() {
            continue;
        }
        let mut pos = 0;
        let starts_table_constraint = item[0].is_kw("CONSTRAINT")
            || item[0].is_kw("PRIMARY")
            || item[0].is_kw("UNIQUE")
            || item[0].is_kw("CHECK")
            || item[0].is_kw("FOREIGN");

        if starts_table_constraint {
            if item[pos].is_kw("CONSTRAINT") {
                pos += 2;
            }
            if pos >= item.len() {
                continue;
            }
            if item[pos].is_kw("PRIMARY")
                && item.get(pos + 1).is_some_and(|t| t.is_kw("KEY"))
                && let Some(lp) = item[pos + 2..].iter().position(|t| *t == Token::LParen)
            {
                let lp_abs = pos + 2 + lp;
                let rp_abs = find_matching_paren(item, lp_abs).unwrap_or(item.len() - 1);
                let (cols, ords) = parse_key_col_list(&item[lp_abs + 1..rp_abs], &columns)?;
                pk_cols.clone_from(&cols);
                pk_orders.clone_from(&ords);
                raw_autos.push((true, cols, ords));
            } else if item[pos].is_kw("UNIQUE")
                && let Some(lp) = item[pos + 1..].iter().position(|t| *t == Token::LParen)
            {
                let lp_abs = pos + 1 + lp;
                let rp_abs = find_matching_paren(item, lp_abs).unwrap_or(item.len() - 1);
                let (cols, ords) = parse_key_col_list(&item[lp_abs + 1..rp_abs], &columns)?;
                raw_autos.push((false, cols, ords));
            }
            continue;
        }

        let Some(col_name) = item[0].as_ident() else {
            return Err(SqliteError::CorruptSchema(format!(
                "expected column name in '{table_name}'"
            )));
        };
        pos = 1;
        let mut type_parts = Vec::new();
        while pos < item.len() && !is_col_constraint_start(&item[pos]) {
            if item[pos] == Token::LParen {
                pos = find_matching_paren(item, pos).unwrap_or(item.len() - 1) + 1;
                continue;
            }
            if let Some(t) = item[pos].as_ident() {
                type_parts.push(t.to_owned());
            }
            pos += 1;
        }
        let declared_type = type_parts.join(" ");
        let affinity = Affinity::from_declared_type(&declared_type);
        let mut collation = Collation::Binary;
        let col_idx = columns.len();

        while pos < item.len() {
            if item[pos] == Token::LParen {
                pos = find_matching_paren(item, pos).unwrap_or(item.len() - 1) + 1;
            } else if item[pos].is_kw("PRIMARY")
                && item.get(pos + 1).is_some_and(|t| t.is_kw("KEY"))
            {
                pos += 2;
                let mut ord = SortOrder::Asc;
                if item.get(pos).is_some_and(|t| t.is_kw("DESC")) {
                    ord = SortOrder::Desc;
                    pos += 1;
                } else if item.get(pos).is_some_and(|t| t.is_kw("ASC")) {
                    pos += 1;
                }
                pk_cols = vec![col_idx];
                pk_orders = vec![ord];
                raw_autos.push((true, vec![col_idx], vec![ord]));
            } else if item[pos].is_kw("UNIQUE") {
                raw_autos.push((false, vec![col_idx], vec![SortOrder::Asc]));
                pos += 1;
            } else if item[pos].is_kw("COLLATE") {
                if let Some(cname) = item.get(pos + 1).and_then(Token::as_ident) {
                    collation = parse_collation(cname);
                    pos += 2;
                } else {
                    pos += 1;
                }
            } else {
                pos += 1;
            }
        }

        columns.push(ColumnSchema {
            name: col_name.to_owned(),
            declared_type,
            affinity,
            collation,
        });
    }

    let rowid_alias_col = if !without_rowid
        && pk_cols.len() == 1
        && pk_orders[0] == SortOrder::Asc
        && columns[pk_cols[0]]
            .declared_type
            .eq_ignore_ascii_case("INTEGER")
    {
        Some(pk_cols[0])
    } else {
        None
    };

    if without_rowid && pk_cols.is_empty() {
        return Err(SqliteError::CorruptSchema(format!(
            "WITHOUT ROWID table '{table_name}' has no PRIMARY KEY"
        )));
    }

    let mut physical_to_logical = Vec::new();
    let mut logical_to_physical = vec![0; columns.len()];
    if without_rowid {
        let mut seen = HashSet::new();
        for &c in &pk_cols {
            if seen.insert(c) {
                physical_to_logical.push(c);
            }
        }
        for c in 0..columns.len() {
            if seen.insert(c) {
                physical_to_logical.push(c);
            }
        }
        for (phys, &log) in physical_to_logical.iter().enumerate() {
            logical_to_physical[log] = phys;
        }
    } else {
        for (c, slot) in logical_to_physical
            .iter_mut()
            .enumerate()
            .take(columns.len())
        {
            physical_to_logical.push(c);
            *slot = c;
        }
    }

    let mut autoindexes = Vec::new();
    for (is_pk, cols, ords) in raw_autos {
        if is_pk && (without_rowid || rowid_alias_col.is_some()) {
            continue;
        }
        autoindexes.push(AutoIndexDef {
            columns: cols,
            orders: ords,
        });
    }

    let col_names = Arc::new(columns.iter().map(|c| c.name.clone()).collect());
    let pk_collations = pk_cols.iter().map(|&c| columns[c].collation).collect();
    let pk_affinities = pk_cols.iter().map(|&c| columns[c].affinity).collect();

    Ok((
        TableSchema {
            name: table_name.to_owned(),
            root_page,
            columns,
            without_rowid,
            rowid_alias_col,
            pk_columns: pk_cols,
            pk_orders,
            physical_to_logical,
            logical_to_physical,
            indexes: Vec::new(),
            col_names,
            pk_collations,
            pk_affinities,
        },
        autoindexes,
    ))
}

fn parse_create_index(
    idx_name: &str,
    table: &TableSchema,
    root_page: u32,
    ddl: &str,
) -> Result<Option<IndexSchema>> {
    let tokens = tokenize_sql(ddl);
    let unique = tokens.iter().take(4).any(|t| t.is_kw("UNIQUE"));
    let Some(open_idx) = tokens.iter().position(|t| *t == Token::LParen) else {
        return Err(SqliteError::CorruptSchema(format!(
            "CREATE INDEX '{idx_name}' missing '('"
        )));
    };
    let Some(close_idx) = find_matching_paren(&tokens, open_idx) else {
        return Err(SqliteError::CorruptSchema(format!(
            "CREATE INDEX '{idx_name}' missing ')'"
        )));
    };

    let is_partial = tokens[close_idx + 1..].iter().any(|t| t.is_kw("WHERE"));
    let mut column_indices = Vec::new();
    let mut collations = Vec::new();
    let mut orders = Vec::new();

    for item in split_top_level_commas(&tokens[open_idx + 1..close_idx]) {
        // Expression indexes contain parens or operators; skip indexing them rather than failing load.
        if item.len() > 1 && item[1] == Token::LParen {
            return Ok(None);
        }
        let Some(col_name) = item.first().and_then(Token::as_ident) else {
            return Ok(None);
        };
        let Some(col_idx) = table.column_index(col_name) else {
            return Ok(None);
        };
        let mut coll = table.columns[col_idx].collation;
        let mut ord = SortOrder::Asc;
        let mut i = 1;
        while i < item.len() {
            if item[i].is_kw("COLLATE")
                && let Some(cname) = item.get(i + 1).and_then(Token::as_ident)
            {
                coll = parse_collation(cname);
                i += 2;
            } else if item[i].is_kw("DESC") {
                ord = SortOrder::Desc;
                i += 1;
            } else if item[i].is_kw("ASC") {
                ord = SortOrder::Asc;
                i += 1;
            } else {
                i += 1;
            }
        }
        column_indices.push(col_idx);
        collations.push(coll);
        orders.push(ord);
    }

    Ok(Some(IndexSchema {
        name: idx_name.to_owned(),
        table_name: table.name.clone(),
        root_page,
        column_indices,
        collations,
        orders,
        unique,
        is_partial,
    }))
}

fn try_parse_left_join_view(
    ddl: &str,
    tables: &BTreeMap<String, TableSchema>,
) -> Option<JoinViewDef> {
    let tokens = tokenize_sql(ddl);
    let as_pos = tokens.iter().position(|t| t.is_kw("AS"))?;
    let select_pos = as_pos + 1;
    if !tokens.get(select_pos)?.is_kw("SELECT") {
        return None;
    }
    let from_pos = tokens[select_pos + 1..]
        .iter()
        .position(|t| t.is_kw("FROM"))?
        + select_pos
        + 1;
    let proj_tokens = &tokens[select_pos + 1..from_pos];

    // Reject UNION / DISTINCT / aggregate / complex expressions
    if tokens[from_pos + 1..].iter().any(|t| t.is_kw("UNION")) {
        return None;
    }

    let mut pos = from_pos + 1;
    let base_table_name = tokens.get(pos)?.as_ident()?.to_owned();
    let base_schema = tables.get(&base_table_name.to_ascii_lowercase())?;
    pos += 1;

    let base_alias = if let Some(tok) = tokens.get(pos)
        && !tok.is_kw("LEFT")
    {
        pos += 1;
        tok.as_ident()?.to_owned()
    } else {
        base_table_name.clone()
    };

    let mut alias_map: Vec<(String, &TableSchema)> = vec![(base_alias, base_schema)];
    let mut joins = Vec::new();

    while pos < tokens.len() {
        if joins.len() >= MAX_VIEW_JOINS {
            return None;
        }
        if !tokens[pos].is_kw("LEFT") {
            return None;
        }
        pos += 1;
        if tokens.get(pos).is_some_and(|t| t.is_kw("OUTER")) {
            pos += 1;
        }
        if !tokens.get(pos)?.is_kw("JOIN") {
            return None;
        }
        pos += 1;
        let join_table_name = tokens.get(pos)?.as_ident()?.to_owned();
        let join_schema = tables.get(&join_table_name.to_ascii_lowercase())?;
        pos += 1;
        let join_alias = if let Some(tok) = tokens.get(pos)
            && !tok.is_kw("ON")
        {
            pos += 1;
            tok.as_ident()?.to_owned()
        } else {
            join_table_name.clone()
        };
        if !tokens.get(pos)?.is_kw("ON") {
            return None;
        }
        pos += 1;

        let join_slot = alias_map.len();
        alias_map.push((join_alias.clone(), join_schema));

        let mut on_pairs = Vec::new();
        loop {
            let (lhs_alias, lhs_col) = parse_qualified_col(&tokens, &mut pos)?;
            if tokens.get(pos) != Some(&Token::Eq) {
                return None;
            }
            pos += 1;
            let (rhs_alias, rhs_col) = parse_qualified_col(&tokens, &mut pos)?;

            let (l_slot, l_schema) = resolve_alias(&alias_map, &lhs_alias)?;
            let (r_slot, r_schema) = resolve_alias(&alias_map, &rhs_alias)?;
            let l_idx = l_schema.column_index(&lhs_col)?;
            let r_idx = r_schema.column_index(&rhs_col)?;

            if r_slot == join_slot && l_slot < join_slot {
                on_pairs.push((l_slot, l_idx, r_idx));
            } else if l_slot == join_slot && r_slot < join_slot {
                on_pairs.push((r_slot, r_idx, l_idx));
            } else {
                return None;
            }

            if tokens.get(pos).is_some_and(|t| t.is_kw("AND")) {
                pos += 1;
            } else {
                break;
            }
        }

        joins.push(LeftJoinSpec {
            table_name: join_schema.name.clone(),
            alias: join_alias,
            on_pairs,
        });
    }

    let mut projections = Vec::new();
    for item in split_top_level_commas(proj_tokens) {
        if item.len() < 3 || item[1] != Token::Dot {
            return None;
        }
        let alias = item[0].as_ident()?;
        let col = item[2].as_ident()?;
        let output_name = if item.len() == 5 && item[3].is_kw("AS") {
            item[4].as_ident()?.to_owned()
        } else if item.len() == 3 {
            col.to_owned()
        } else {
            return None;
        };
        let (slot, schema) = resolve_alias(&alias_map, alias)?;
        let col_idx = schema.column_index(col)?;
        projections.push(ViewProjection {
            output_name,
            source_slot: slot,
            source_col_idx: col_idx,
            affinity: schema.columns[col_idx].affinity,
        });
    }

    Some(JoinViewDef {
        base_table: base_schema.name.clone(),
        projections,
        joins,
    })
}

fn parse_qualified_col(tokens: &[Token], pos: &mut usize) -> Option<(String, String)> {
    let alias = tokens.get(*pos)?.as_ident()?.to_owned();
    if tokens.get(*pos + 1) != Some(&Token::Dot) {
        return None;
    }
    let col = tokens.get(*pos + 2)?.as_ident()?.to_owned();
    *pos += 3;
    Some((alias, col))
}

fn resolve_alias<'a>(
    aliases: &[(String, &'a TableSchema)],
    target: &str,
) -> Option<(usize, &'a TableSchema)> {
    aliases
        .iter()
        .enumerate()
        .find(|(_, (a, _))| a.eq_ignore_ascii_case(target))
        .map(|(i, (_, s))| (i, *s))
}
