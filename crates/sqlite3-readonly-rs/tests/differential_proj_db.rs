// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential verification against `/usr/share/proj/proj.db` and system `libsqlite3.so.0`.

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_void};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};

use diff_harness::DynLibrary;
use sqlite3_readonly_rs::{
    AccessPath, Collation, Query, SortOrder, SqliteDb, TextEncoding, Value, ValueRef,
};

const LIBSQLITE_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libsqlite3.so.0",
    "/usr/lib/aarch64-linux-gnu/libsqlite3.so.0",
    "/usr/lib64/libsqlite3.so.0",
    "libsqlite3.so.0",
];

const PROJ_DB_PATH: &str = "/usr/share/proj/proj.db";

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;

const SQLITE_INTEGER: c_int = 1;
const SQLITE_FLOAT: c_int = 2;
const SQLITE_TEXT: c_int = 3;
const SQLITE_BLOB: c_int = 4;
const SQLITE_NULL: c_int = 5;

struct Sqlite3Api {
    _lib: DynLibrary,
    open_v2: unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, *const c_char) -> c_int,
    close_v2: unsafe extern "C" fn(*mut c_void) -> c_int,
    prepare_v2: unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        c_int,
        *mut *mut c_void,
        *mut *const c_char,
    ) -> c_int,
    step: unsafe extern "C" fn(*mut c_void) -> c_int,
    finalize: unsafe extern "C" fn(*mut c_void) -> c_int,
    column_count: unsafe extern "C" fn(*mut c_void) -> c_int,
    column_type: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    column_int64: unsafe extern "C" fn(*mut c_void, c_int) -> i64,
    column_double: unsafe extern "C" fn(*mut c_void, c_int) -> f64,
    column_text: unsafe extern "C" fn(*mut c_void, c_int) -> *const u8,
    column_blob: unsafe extern "C" fn(*mut c_void, c_int) -> *const c_void,
    column_bytes: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    errmsg: unsafe extern "C" fn(*mut c_void) -> *const c_char,
}

impl Sqlite3Api {
    fn load() -> Self {
        let lib = DynLibrary::open_first(LIBSQLITE_CANDIDATES)
            .expect("system libsqlite3.so.0 must be loadable");
        // SAFETY: All symbol names and signatures match SQLite3 C API in `libsqlite3.so.0`.
        unsafe {
            let open_v2 = *lib.symbol("sqlite3_open_v2").expect("sqlite3_open_v2");
            let close_v2 = *lib.symbol("sqlite3_close_v2").expect("sqlite3_close_v2");
            let prepare_v2 = *lib
                .symbol("sqlite3_prepare_v2")
                .expect("sqlite3_prepare_v2");
            let step = *lib.symbol("sqlite3_step").expect("sqlite3_step");
            let finalize = *lib.symbol("sqlite3_finalize").expect("sqlite3_finalize");
            let column_count = *lib
                .symbol("sqlite3_column_count")
                .expect("sqlite3_column_count");
            let column_type = *lib
                .symbol("sqlite3_column_type")
                .expect("sqlite3_column_type");
            let column_int64 = *lib
                .symbol("sqlite3_column_int64")
                .expect("sqlite3_column_int64");
            let column_double = *lib
                .symbol("sqlite3_column_double")
                .expect("sqlite3_column_double");
            let column_text = *lib
                .symbol("sqlite3_column_text")
                .expect("sqlite3_column_text");
            let column_blob = *lib
                .symbol("sqlite3_column_blob")
                .expect("sqlite3_column_blob");
            let column_bytes = *lib
                .symbol("sqlite3_column_bytes")
                .expect("sqlite3_column_bytes");
            let errmsg = *lib.symbol("sqlite3_errmsg").expect("sqlite3_errmsg");
            Self {
                _lib: lib,
                open_v2,
                close_v2,
                prepare_v2,
                step,
                finalize,
                column_count,
                column_type,
                column_int64,
                column_double,
                column_text,
                column_blob,
                column_bytes,
                errmsg,
            }
        }
    }
}

struct OracleConn<'a> {
    api: &'a Sqlite3Api,
    db: *mut c_void,
}

impl<'a> OracleConn<'a> {
    fn open(api: &'a Sqlite3Api, path: &Path, flags: c_int) -> Self {
        let cpath = CString::new(path.to_str().expect("valid utf8 path")).expect("cpath");
        let mut db: *mut c_void = core::ptr::null_mut();
        // SAFETY: `cpath` is valid NUL-terminated UTF-8 and `db` is an initialized out-pointer.
        let rc = unsafe { (api.open_v2)(cpath.as_ptr(), &raw mut db, flags, core::ptr::null()) };
        assert_eq!(rc, SQLITE_OK, "sqlite3_open_v2 failed with rc={rc}");
        Self { api, db }
    }

    fn exec(&self, sql: &str) {
        let mut rest = sql.trim();
        while !rest.is_empty() {
            let csql = CString::new(rest).expect("sql without interior nul");
            let mut stmt: *mut c_void = core::ptr::null_mut();
            let mut tail: *const c_char = core::ptr::null();
            // SAFETY: `self.db` is open and `csql` is a valid NUL-terminated SQL string.
            let rc = unsafe {
                (self.api.prepare_v2)(self.db, csql.as_ptr(), -1, &raw mut stmt, &raw mut tail)
            };
            assert_eq!(
                rc,
                SQLITE_OK,
                "prepare failed on `{rest}`: {}",
                self.last_error()
            );
            if !stmt.is_null() {
                loop {
                    // SAFETY: `stmt` is a valid prepared statement from `prepare_v2`.
                    let step_rc = unsafe { (self.api.step)(stmt) };
                    if step_rc == SQLITE_DONE {
                        break;
                    }
                    assert_eq!(
                        step_rc,
                        SQLITE_ROW,
                        "step failed on `{rest}`: {}",
                        self.last_error()
                    );
                }
                // SAFETY: `stmt` is finalized once after stepping completes.
                let fin_rc = unsafe { (self.api.finalize)(stmt) };
                assert_eq!(fin_rc, SQLITE_OK);
            }
            if tail.is_null() {
                break;
            }
            // SAFETY: `tail` points inside `csql`'s allocation.
            let consumed = unsafe { tail.offset_from(csql.as_ptr()) }.cast_unsigned();
            rest = rest[consumed..].trim();
        }
    }

    fn query_rows(&self, sql: &str) -> Vec<Vec<Value>> {
        let csql = CString::new(sql).expect("sql");
        let mut stmt: *mut c_void = core::ptr::null_mut();
        // SAFETY: `self.db` is open and `csql` is a valid NUL-terminated SQL query.
        let rc = unsafe {
            (self.api.prepare_v2)(
                self.db,
                csql.as_ptr(),
                -1,
                &raw mut stmt,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(
            rc,
            SQLITE_OK,
            "prepare failed on `{sql}`: {}",
            self.last_error()
        );
        // SAFETY: `stmt` is a valid prepared statement.
        let ncols = unsafe { (self.api.column_count)(stmt) };
        let mut rows = Vec::new();
        loop {
            // SAFETY: `stmt` is valid and has not yet been finalized.
            let step_rc = unsafe { (self.api.step)(stmt) };
            if step_rc == SQLITE_DONE {
                break;
            }
            assert_eq!(step_rc, SQLITE_ROW, "step failed: {}", self.last_error());
            let mut vals = Vec::with_capacity(usize::try_from(ncols).unwrap_or(0));
            for col in 0..ncols {
                // SAFETY: `col` is in `0..ncols` on the current `SQLITE_ROW`.
                let ty = unsafe { (self.api.column_type)(stmt, col) };
                let v = match ty {
                    SQLITE_NULL => Value::Null,
                    SQLITE_INTEGER => {
                        // SAFETY: `col` holds `SQLITE_INTEGER` on the current row.
                        let val = unsafe { (self.api.column_int64)(stmt, col) };
                        Value::Integer(val)
                    }
                    SQLITE_FLOAT => {
                        // SAFETY: `col` holds `SQLITE_FLOAT` on the current row.
                        let val = unsafe { (self.api.column_double)(stmt, col) };
                        Value::Real(val)
                    }
                    SQLITE_TEXT => {
                        // SAFETY: `col` holds `SQLITE_TEXT` on the current row.
                        let ptr = unsafe { (self.api.column_text)(stmt, col) };
                        // SAFETY: `column_bytes` returns byte length of the same text value.
                        let raw_len = unsafe { (self.api.column_bytes)(stmt, col) };
                        let len = usize::try_from(raw_len).expect("non-negative len");
                        let slice = if len == 0 {
                            &[]
                        } else {
                            // SAFETY: `ptr` is valid for `len` bytes until next step/finalize.
                            unsafe { core::slice::from_raw_parts(ptr, len) }
                        };
                        Value::Text(String::from_utf8(slice.to_vec()).expect("utf8 text"))
                    }
                    SQLITE_BLOB => {
                        // SAFETY: `col` holds `SQLITE_BLOB` on the current row.
                        let ptr = unsafe { (self.api.column_blob)(stmt, col) };
                        // SAFETY: `column_bytes` returns byte length of the same blob value.
                        let raw_len = unsafe { (self.api.column_bytes)(stmt, col) };
                        let len = usize::try_from(raw_len).expect("non-negative len");
                        let slice = if len == 0 {
                            &[]
                        } else {
                            // SAFETY: `ptr` is valid for `len` bytes until next step/finalize.
                            unsafe { core::slice::from_raw_parts(ptr.cast::<u8>(), len) }
                        };
                        Value::Blob(slice.to_vec())
                    }
                    other => panic!("unexpected sqlite3 column type {other}"),
                };
                vals.push(v);
            }
            rows.push(vals);
        }
        // SAFETY: `stmt` is finalized once after reading all rows.
        let fin_rc = unsafe { (self.api.finalize)(stmt) };
        assert_eq!(fin_rc, SQLITE_OK);
        rows
    }

    fn last_error(&self) -> String {
        // SAFETY: `self.db` is a valid sqlite3 connection handle.
        let ptr = unsafe { (self.api.errmsg)(self.db) };
        if ptr.is_null() {
            String::new()
        } else {
            // SAFETY: `sqlite3_errmsg` returns a valid NUL-terminated C string.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }
}

impl Drop for OracleConn<'_> {
    fn drop(&mut self) {
        if !self.db.is_null() {
            // SAFETY: `self.db` is closed exactly once on drop.
            unsafe {
                let _ = (self.api.close_v2)(self.db);
            }
        }
    }
}

struct TempDbPath(PathBuf);

impl TempDbPath {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join("sqlite3-readonly-rs-tests");
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir.join(format!("{}-{}.db", name, std::process::id())))
    }
}

impl Drop for TempDbPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn assert_values_match(actual: &[Value], expected: &[Value], context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "col len mismatch in {context}"
    );
    for (idx, (a, e)) in actual.iter().zip(expected).enumerate() {
        match (a, e) {
            (Value::Real(fa), Value::Real(fe)) => {
                if *fa == 0.0 && *fe == 0.0 {
                    continue;
                }
                assert_eq!(
                    fa.to_bits(),
                    fe.to_bits(),
                    "f64 bit mismatch at col {idx} in {context}: {fa} != {fe}"
                );
            }
            _ => assert_eq!(a, e, "value mismatch at col {idx} in {context}"),
        }
    }
}

#[test]
fn proj_db_full_table_and_view_differential_parity() {
    let api = Sqlite3Api::load();
    let oracle = OracleConn::open(&api, Path::new(PROJ_DB_PATH), SQLITE_OPEN_READONLY);
    let db = SqliteDb::open(PROJ_DB_PATH).expect("open proj.db");

    assert_eq!(db.header().page_size, 4096);
    assert_eq!(db.header().text_encoding, TextEncoding::Utf8);

    // Every PROJ table & view requested in the specification.
    let targets = [
        "geodetic_crs",
        "projected_crs",
        "vertical_crs",
        "geodetic_datum",
        "ellipsoid",
        "prime_meridian",
        "unit_of_measure",
        "conversion",
        "conversion_table",
        "helmert_transformation",
        "helmert_transformation_table",
        "grid_transformation",
        "alias_name",
        "deprecation",
    ];

    for target in targets {
        let rust_rows = db
            .scan(target)
            .unwrap_or_else(|e| panic!("scan {target}: {e}"));
        let oracle_rows = oracle.query_rows(&format!("SELECT * FROM {target}"));
        assert_eq!(
            rust_rows.len(),
            oracle_rows.len(),
            "row count mismatch for {target}"
        );
        for (row_idx, (r, o)) in rust_rows.iter().zip(oracle_rows.iter()).enumerate() {
            assert_values_match(r.values(), o, &format!("{target}[{row_idx}]"));
        }
    }

    // Also verify `open_bytes` produces identical results on metadata & projected_crs.
    let raw_bytes = fs::read(PROJ_DB_PATH).expect("read proj.db bytes");
    let mem_db = SqliteDb::open_bytes(&raw_bytes).expect("open proj.db from bytes");
    assert_eq!(
        mem_db.scan("metadata").expect("scan metadata").len(),
        oracle.query_rows("SELECT * FROM metadata").len()
    );
    assert_eq!(mem_db.columns("conversion").expect("cols").len(), 50);
    assert_eq!(mem_db.columns("unit_of_measure").expect("cols").len(), 7);
}

#[test]
fn proj_db_indexed_composite_range_and_rowid_queries_parity() {
    let api = Sqlite3Api::load();
    let oracle = OracleConn::open(&api, Path::new(PROJ_DB_PATH), SQLITE_OPEN_READONLY);
    let db = SqliteDb::open_with_cache(PROJ_DB_PATH, 16).expect("open proj.db with cache 16");

    // 1. Primary key WITHOUT ROWID lookup (`EPSG`, `4326` integer AND string `'4326'` affinity).
    let q_4326 = Query::new("geodetic_crs")
        .eq("auth_name", "EPSG")
        .eq("code", 4326);
    assert_eq!(
        db.explain(&q_4326).expect("explain").access_path,
        AccessPath::PrimaryKeySearch {
            eq_cols: 2,
            has_range: false,
        }
    );
    let r_4326 = db.query(&q_4326).expect("query 4326");
    let o_4326 =
        oracle.query_rows("SELECT * FROM geodetic_crs WHERE auth_name='EPSG' AND code=4326");
    assert_eq!(r_4326.len(), 1);
    assert_values_match(r_4326[0].values(), &o_4326[0], "geodetic_crs 4326");
    assert_eq!(r_4326[0].get_str("name").expect("name"), Some("WGS 84"));

    // Affinity coercion: string "32610" on INTEGER_OR_TEXT matches integer 32610, plus non-numeric code.
    let r_utm = db
        .query_eq(
            "projected_crs",
            &[("auth_name", "EPSG".into()), ("code", "32610".into())],
        )
        .expect("query 32610 by str");
    let o_utm =
        oracle.query_rows("SELECT * FROM projected_crs WHERE auth_name='EPSG' AND code='32610'");
    assert_eq!(r_utm.len(), 1);
    assert_values_match(r_utm[0].values(), &o_utm[0], "projected_crs 32610");

    let r_ignf = db
        .get_by_pk("projected_crs", &["IGNF".into(), "AMANU63UTM7S".into()])
        .expect("pk lookup IGNF")
        .expect("IGNF row exists");
    assert_eq!(r_ignf.get_str("code").expect("code"), Some("AMANU63UTM7S"));

    // 2. Composite equality + range query on WITHOUT ROWID PK + ORDER BY + LIMIT.
    let q_range = Query::new("projected_crs")
        .eq("auth_name", "EPSG")
        .ge("code", 32601)
        .le("code", 32615)
        .order_by("code", SortOrder::Desc)
        .limit(5);
    assert_eq!(
        db.explain(&q_range).expect("explain range").access_path,
        AccessPath::PrimaryKeySearch {
            eq_cols: 1,
            has_range: true,
        }
    );
    let r_range = db.query(&q_range).expect("range query");
    let o_range = oracle.query_rows(
        "SELECT * FROM projected_crs WHERE auth_name='EPSG' AND code >= 32601 AND code <= 32615 ORDER BY code DESC LIMIT 5",
    );
    assert_eq!(r_range.len(), o_range.len());
    for (i, (r, o)) in r_range.iter().zip(o_range.iter()).enumerate() {
        assert_values_match(r.values(), o, &format!("projected_crs range[{i}]"));
    }

    // 3. Secondary index on WITHOUT ROWID table (`geodetic_crs_datum_idx`, `helmert_transformation_idx`, `grid_transformation_idx`).
    let q_datum = Query::new("geodetic_crs")
        .eq("datum_auth_name", "EPSG")
        .eq("datum_code", 6326);
    assert!(matches!(
        db.explain(&q_datum).expect("explain").access_path,
        AccessPath::IndexSearch {
            ref index_name,
            eq_cols: 2,
            has_range: false,
        } if index_name == "geodetic_crs_datum_idx"
    ));
    let r_datum = db.query(&q_datum).expect("datum lookup");
    let o_datum = oracle
        .query_rows("SELECT * FROM geodetic_crs WHERE datum_auth_name='EPSG' AND datum_code=6326");
    assert_eq!(r_datum.len(), o_datum.len());
    for (i, (r, o)) in r_datum.iter().zip(o_datum.iter()).enumerate() {
        assert_values_match(r.values(), o, &format!("geodetic_crs_datum[{i}]"));
    }

    // 4. `conversion` and `helmert_transformation` JOIN views with index pushdown!
    let q_conv = Query::new("conversion")
        .eq("auth_name", "EPSG")
        .eq("code", 16031);
    assert!(matches!(
        db.explain(&q_conv).expect("explain conversion").access_path,
        AccessPath::JoinView { .. }
    ));
    let r_conv = db.query(&q_conv).expect("conversion 16031");
    let o_conv =
        oracle.query_rows("SELECT * FROM conversion WHERE auth_name='EPSG' AND code=16031");
    assert_eq!(r_conv.len(), 1);
    assert_values_match(r_conv[0].values(), &o_conv[0], "conversion 16031");
    assert_eq!(
        r_conv[0].get_str("method_name").expect("method_name"),
        Some("Transverse Mercator")
    );

    let q_helmert = Query::new("helmert_transformation")
        .eq("source_crs_auth_name", "EPSG")
        .eq("source_crs_code", 4267)
        .eq("target_crs_auth_name", "EPSG")
        .eq("target_crs_code", 4326);
    let r_helmert = db.query(&q_helmert).expect("helmert lookup");
    let o_helmert = oracle.query_rows(
        "SELECT * FROM helmert_transformation WHERE source_crs_auth_name='EPSG' AND source_crs_code=4267 AND target_crs_auth_name='EPSG' AND target_crs_code=4326",
    );
    assert_eq!(r_helmert.len(), o_helmert.len());
    assert!(!r_helmert.is_empty());
    for (i, (r, o)) in r_helmert.iter().zip(o_helmert.iter()).enumerate() {
        assert_values_match(r.values(), o, &format!("helmert[{i}]"));
    }

    // 5. Rowid table secondary index (`idx_alias_name_code`, `deprecation_idx`) + rowid binary search & range!
    let q_alias = Query::new("alias_name").eq("code", 4326);
    assert!(matches!(
        db.explain(&q_alias).expect("explain alias").access_path,
        AccessPath::IndexSearch {
            ref index_name,
            eq_cols: 1,
            has_range: false,
        } if index_name == "idx_alias_name_code"
    ));
    let r_alias = db.query(&q_alias).expect("alias 4326");
    let o_alias = oracle.query_rows("SELECT * FROM alias_name WHERE code=4326");
    assert_eq!(r_alias.len(), o_alias.len());
    assert!(!r_alias.is_empty());
    let sample_rid = r_alias[0].rowid().expect("alias rowid");
    let by_rid = db
        .get_by_rowid("alias_name", sample_rid)
        .expect("get_by_rowid")
        .expect("rowid exists");
    assert_eq!(by_rid.values(), r_alias[0].values());

    let q_rid_range = Query::new("alias_name")
        .ge("rowid", sample_rid)
        .le("rowid", sample_rid + 4);
    assert_eq!(
        db.explain(&q_rid_range)
            .expect("explain rid range")
            .access_path,
        AccessPath::RowidRange
    );
    let r_rid_range = db.query(&q_rid_range).expect("rid range");
    let o_rid_range = oracle.query_rows(&format!(
        "SELECT * FROM alias_name WHERE rowid >= {sample_rid} AND rowid <= {}",
        sample_rid + 4
    ));
    assert_eq!(r_rid_range.len(), o_rid_range.len());
    for (i, (r, o)) in r_rid_range.iter().zip(o_rid_range.iter()).enumerate() {
        assert_values_match(r.values(), o, &format!("alias rowid range[{i}]"));
    }

    // `deprecation` indexed lookup + `usage` autoindex lookup.
    let r_dep = db
        .query_eq(
            "deprecation",
            &[
                ("table_name", "projected_crs".into()),
                ("deprecated_auth_name", "EPSG".into()),
            ],
        )
        .expect("deprecation lookup");
    let o_dep = oracle.query_rows(
        "SELECT * FROM deprecation WHERE table_name='projected_crs' AND deprecated_auth_name='EPSG'",
    );
    assert_eq!(r_dep.len(), o_dep.len());
    assert!(!r_dep.is_empty());

    let stats = db.cache_stats();
    assert!(stats.hits > 0 && stats.misses > 0 && stats.evictions > 0);
    assert_eq!(stats.capacity, 16);
}

#[test]
fn synthetic_all_serial_types_overflow_utf16_and_64k_pages_via_libsqlite3() {
    let api = Sqlite3Api::load();

    // 1. All serial types + multi-page overflow chains (512B pages) + WITHOUT ROWID non-prefix PK + DESC + NOCASE/RTRIM.
    let tmp1 = TempDbPath::new("all_types_512");
    {
        let c = OracleConn::open(&api, &tmp1.0, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE);
        c.exec(
            "PRAGMA page_size = 512;
             PRAGMA journal_mode = WAL;
             CREATE TABLE all_types (
                 id INTEGER PRIMARY KEY,
                 v_null TEXT,
                 v_zero INT,
                 v_one INT,
                 v_i8 INT,
                 v_i16 INT,
                 v_i24 INT,
                 v_i32 INT,
                 v_i48 INT,
                 v_i64 INT,
                 v_f64 REAL,
                 v_blob BLOB,
                 v_text TEXT
             );
             INSERT INTO all_types VALUES (
                 1, NULL, 0, 1, -120, -32000, -8000000, -2000000000,
                 -100000000000000, -9223372036854775808, -0.0, X'', ''
             );
             INSERT INTO all_types VALUES (
                 2, NULL, 0, 1, 120, 32000, 8000000, 2000000000,
                 100000000000000, 9223372036854775807, 1234.5625,
                 randomblob(5000), printf('%.*c', 5000, 'x')
             );
             INSERT INTO all_types VALUES (
                 3, 'present', 0, 1, 5, 500, 500000, 500000000,
                 50000000000, 9007199254740993, 9007199254740992.0,
                 X'DEADBEEF', 'short'
             );
             CREATE TABLE wr_custom (
                 tag TEXT COLLATE NOCASE,
                 seq INT,
                 grp TEXT COLLATE RTRIM,
                 payload BLOB,
                 PRIMARY KEY(grp, tag DESC)
             ) WITHOUT ROWID;
             INSERT INTO wr_custom VALUES ('Alpha', 1, 'G1', randomblob(2500));
             INSERT INTO wr_custom VALUES ('beta', 2, 'G1', randomblob(10));
             INSERT INTO wr_custom VALUES ('Gamma', 3, 'G2', NULL);
             CREATE INDEX wr_tag_desc ON wr_custom(tag DESC);
             CREATE INDEX partial_idx ON all_types(v_i8) WHERE v_i8 > 0;
             CREATE INDEX expr_idx ON wr_custom(lower(tag));
             CREATE TABLE int_not_alias (id INT PRIMARY KEY, note TEXT);
             INSERT INTO int_not_alias VALUES (42, 'not rowid alias');
             CREATE VIEW wr_view AS SELECT w.tag, w.seq, a.v_text FROM wr_custom w LEFT JOIN all_types a ON w.seq = a.id;",
        );
    }

    let db = SqliteDb::open(&tmp1.0).expect("open 512B WAL db");
    let oracle = OracleConn::open(&api, &tmp1.0, SQLITE_OPEN_READONLY);
    assert_eq!(db.header().page_size, 512);
    assert_eq!(db.header().write_version, 2);
    assert_eq!(db.header().read_version, 2);

    let r_all = db.scan("all_types").expect("scan all_types");
    let o_all = oracle.query_rows("SELECT * FROM all_types");
    assert_eq!(r_all.len(), 3);
    for (i, (r, o)) in r_all.iter().zip(o_all.iter()).enumerate() {
        assert_values_match(r.values(), o, &format!("all_types[{i}]"));
    }

    // Large i64 > 2^53 vs exact f64 2^53 comparison test: 9007199254740993 > 9007199254740992.0.
    let cmp_rows = db
        .query(&Query::new("all_types").gt("v_i64", 9_007_199_254_740_992.0_f64))
        .expect("int vs float cmp");
    assert_eq!(cmp_rows.len(), 2);

    // WITHOUT ROWID non-prefix PK reordering & DESC index + NOCASE / RTRIM collation check.
    let r_wr = db.scan("wr_custom").expect("scan wr_custom");
    let o_wr = oracle.query_rows("SELECT * FROM wr_custom");
    assert_eq!(r_wr.len(), o_wr.len());
    for (i, (r, o)) in r_wr.iter().zip(o_wr.iter()).enumerate() {
        assert_values_match(r.values(), o, &format!("wr_custom[{i}]"));
    }
    let pk_hit = db
        .get_by_pk("wr_custom", &["G1  ".into(), "ALPHA".into()])
        .expect("pk hit with RTRIM + NOCASE")
        .expect("row present");
    assert_eq!(pk_hit.get_i64("seq").expect("seq"), Some(1));

    // Range query on DESC index (`wr_tag_desc`).
    let desc_rows = db
        .query(
            &Query::new("wr_custom")
                .lt("tag", "gamma")
                .ge("tag", "alpha"),
        )
        .expect("desc index range");
    assert_eq!(desc_rows.len(), 2);

    // Partial & expression index should not break planning (`FullTableScan` fallback).
    let partial_q = Query::new("all_types").eq("v_i8", 5);
    assert_eq!(
        db.explain(&partial_q).expect("explain partial").access_path,
        AccessPath::FullTableScan
    );
    assert_eq!(db.query(&partial_q).expect("exec").len(), 1);

    // Join view with nullable LEFT JOIN and `int_not_alias` autoindex lookup.
    assert_eq!(db.scan("wr_view").expect("scan wr_view").len(), 3);
    assert_eq!(
        db.get_by_pk("int_not_alias", &[42.into()])
            .expect("autoindex pk")
            .expect("exists")
            .get_str("note")
            .expect("note"),
        Some("not rowid alias")
    );

    // 2. UTF-16LE, UTF-16BE, and 65536-byte pages (`raw_page_size = 1`, `content_start = 0`).
    for (enc_pragma, expected_enc) in [
        ("UTF-16le", TextEncoding::Utf16Le),
        ("UTF-16be", TextEncoding::Utf16Be),
    ] {
        let tmp_u16 = TempDbPath::new(enc_pragma);
        {
            let c = OracleConn::open(&api, &tmp_u16.0, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE);
            c.exec(&format!(
                "PRAGMA encoding = '{enc_pragma}';
                 PRAGMA page_size = 65536;
                 CREATE TABLE u16 (k TEXT PRIMARY KEY, v TEXT) WITHOUT ROWID;
                 INSERT INTO u16 VALUES ('hello', 'héllo 世界 🚀');
                 INSERT INTO u16 VALUES ('alpha', 'αβγ');"
            ));
        }
        let udb = SqliteDb::open(&tmp_u16.0).expect("open utf16 64k db");
        assert_eq!(udb.header().page_size, 65_536);
        assert_eq!(udb.header().text_encoding, expected_enc);
        let row = udb
            .get_by_pk("u16", &["hello".into()])
            .expect("u16 pk")
            .expect("row");
        assert_eq!(row.get_str("v").expect("v"), Some("héllo 世界 🚀"));
        let all_u16 = udb.scan("u16").expect("scan u16");
        assert_eq!(all_u16.len(), 2);
    }

    // Validate Collation::Nocase & Collation::Rtrim direct comparison variants.
    assert_eq!(
        sqlite3_readonly_rs::record::cmp_values(
            &Value::Text("abc".into()),
            &Value::Text("ABC".into()),
            Collation::Nocase,
            TextEncoding::Utf8,
        ),
        core::cmp::Ordering::Equal
    );
}

#[test]
fn utf16le_and_utf16be_binary_index_search_and_order_by_parity() {
    let api = Sqlite3Api::load();
    let test_keys = [
        "A",
        "B",
        "\u{0100}",
        "a",
        "\u{1000}",
        "\u{E000}",
        "\u{10000}",
        "A  ",
    ];

    for (enc_pragma, expected_enc) in [
        ("UTF-16le", TextEncoding::Utf16Le),
        ("UTF-16be", TextEncoding::Utf16Be),
    ] {
        let tmp = TempDbPath::new(&format!("u16_coll_{enc_pragma}"));
        {
            let c = OracleConn::open(&api, &tmp.0, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE);
            c.exec(&format!(
                "PRAGMA encoding = '{enc_pragma}';
                 CREATE TABLE t(id INTEGER PRIMARY KEY, s TEXT);
                 CREATE INDEX idx_s ON t(s);
                 CREATE TABLE twr(s TEXT PRIMARY KEY, id INT) WITHOUT ROWID;
                 CREATE TABLE tnc(id INTEGER PRIMARY KEY, s TEXT COLLATE NOCASE);
                 CREATE TABLE trt(id INTEGER PRIMARY KEY, s TEXT COLLATE RTRIM);"
            ));
            for (idx, key) in test_keys.iter().enumerate() {
                let id = idx + 1;
                let escaped = key.replace('\'', "''");
                c.exec(&format!(
                    "INSERT INTO t VALUES ({id}, '{escaped}');
                     INSERT INTO twr VALUES ('{escaped}', {id});
                     INSERT INTO tnc VALUES ({id}, '{escaped}');
                     INSERT INTO trt VALUES ({id}, '{escaped}');"
                ));
            }
        }

        let oracle = OracleConn::open(&api, &tmp.0, SQLITE_OPEN_READONLY);
        let db = SqliteDb::open(&tmp.0).expect("open utf16 db");
        assert_eq!(db.header().text_encoding, expected_enc);

        let stmt_twr = db.prepare_pk("twr", &["id", "s"]).expect("prepare twr");
        let mut out_twr = vec![Value::Null; stmt_twr.column_count()];

        for key in &test_keys {
            let q = Query::new("t").eq("s", *key);
            assert!(matches!(
                db.explain(&q).expect("explain").access_path,
                AccessPath::IndexSearch { ref index_name, eq_cols: 1, has_range: false } if index_name == "idx_s"
            ));
            let r_rows = db.query(&q).expect("query eq");
            let escaped = key.replace('\'', "''");
            let o_rows = oracle.query_rows(&format!("SELECT * FROM t WHERE s='{escaped}'"));
            assert_eq!(r_rows.len(), o_rows.len(), "{enc_pragma} eq `{key}` count");
            for (i, (r, o)) in r_rows.iter().zip(o_rows.iter()).enumerate() {
                assert_values_match(r.values(), o, &format!("{enc_pragma} eq `{key}`[{i}]"));
            }

            let pk_row = db
                .get_by_pk("twr", &[(*key).into()])
                .expect("twr get_by_pk")
                .expect("twr pk exists");
            let o_twr = oracle.query_rows(&format!("SELECT * FROM twr WHERE s='{escaped}'"));
            assert_values_match(pk_row.values(), &o_twr[0], &format!("{enc_pragma} twr"));

            assert!(
                stmt_twr
                    .lookup_into(&[ValueRef::Text(key)], &mut out_twr)
                    .expect("stmt_twr lookup")
            );
            assert_eq!(out_twr[1].as_str(), Some(*key));
        }

        // ORDER BY BINARY, NOCASE, RTRIM
        for (tbl, label) in [("t", "BINARY"), ("tnc", "NOCASE"), ("trt", "RTRIM")] {
            let r_ord = db
                .query(
                    &Query::new(tbl)
                        .order_by("s", SortOrder::Asc)
                        .order_by("id", SortOrder::Asc),
                )
                .expect("order_by");
            let o_ord = oracle.query_rows(&format!("SELECT * FROM {tbl} ORDER BY s, id"));
            assert_eq!(r_ord.len(), o_ord.len());
            for (i, (r, o)) in r_ord.iter().zip(o_ord.iter()).enumerate() {
                assert_values_match(r.values(), o, &format!("{enc_pragma} {label} order[{i}]"));
            }
        }

        // Range scan on UTF-16LE/BE BINARY index
        let r_rng = db
            .query(&Query::new("t").ge("s", "\u{0100}").le("s", "B"))
            .expect("range");
        let o_rng =
            oracle.query_rows("SELECT * FROM t WHERE s >= '\u{0100}' AND s <= 'B' ORDER BY s, id");
        assert_eq!(r_rng.len(), o_rng.len());
        for (i, (r, o)) in r_rng.iter().zip(o_rng.iter()).enumerate() {
            assert_values_match(r.values(), o, &format!("{enc_pragma} range[{i}]"));
        }
    }
}

#[test]
fn prepared_pk_lookup_differential_parity_proj_db() {
    let api = Sqlite3Api::load();
    let oracle = OracleConn::open(&api, Path::new(PROJ_DB_PATH), SQLITE_OPEN_READONLY);
    let db = SqliteDb::open(PROJ_DB_PATH).expect("open proj.db");

    let stmt_geo = db
        .prepare_pk(
            "geodetic_crs",
            &["name", "type", "datum_auth_name", "datum_code"],
        )
        .expect("prepare geodetic_crs");
    let stmt_ell = db
        .prepare_pk(
            "ellipsoid",
            &[
                "name",
                "semi_major_axis",
                "inv_flattening",
                "uom_auth_name",
                "uom_code",
            ],
        )
        .expect("prepare ellipsoid");
    let stmt_uom = db
        .prepare_pk("unit_of_measure", &["name", "type", "conv_factor"])
        .expect("prepare unit_of_measure");
    let stmt_cs = db
        .prepare_pk("coordinate_system", &["type", "dimension"])
        .expect("prepare coordinate_system (autoindex)");

    let mut out_geo = vec![Value::Null; stmt_geo.column_count()];
    for (auth, code) in [("EPSG", "4326"), ("EPSG", "4269"), ("IGNF", "REUN47GEO")] {
        assert!(
            stmt_geo
                .lookup_into(&[ValueRef::Text(auth), ValueRef::Text(code)], &mut out_geo)
                .expect("lookup geo")
        );
        let o = oracle.query_rows(&format!(
            "SELECT name, type, datum_auth_name, datum_code FROM geodetic_crs WHERE auth_name='{auth}' AND code='{code}'"
        ));
        assert_values_match(&out_geo, &o[0], &format!("geo {auth}:{code}"));
    }

    let mut out_ell = vec![Value::Null; stmt_ell.column_count()];
    for code in ["7030", "7019", "7008"] {
        assert!(
            stmt_ell
                .lookup_into(
                    &[ValueRef::Text("EPSG"), ValueRef::Text(code)],
                    &mut out_ell
                )
                .expect("lookup ell")
        );
        let o = oracle.query_rows(&format!(
            "SELECT name, semi_major_axis, inv_flattening, uom_auth_name, uom_code FROM ellipsoid WHERE auth_name='EPSG' AND code={code}"
        ));
        assert_values_match(&out_ell, &o[0], &format!("ell {code}"));
    }

    let mut out_uom = vec![Value::Null; stmt_uom.column_count()];
    for code in [9001_i64, 9002, 9102] {
        assert!(
            stmt_uom
                .lookup_into(
                    &[ValueRef::Text("EPSG"), ValueRef::Integer(code)],
                    &mut out_uom
                )
                .expect("lookup uom")
        );
        let o = oracle.query_rows(&format!(
            "SELECT name, type, conv_factor FROM unit_of_measure WHERE auth_name='EPSG' AND code={code}"
        ));
        assert_values_match(&out_uom, &o[0], &format!("uom {code}"));
    }

    // Autoindex rowid table (`coordinate_system`) + `lookup` owned convenience method + miss
    let cs_hit = stmt_cs
        .lookup(&[ValueRef::Text("EPSG"), ValueRef::Integer(6422)])
        .expect("lookup cs")
        .expect("cs exists");
    let o_cs = oracle.query_rows(
        "SELECT type, dimension FROM coordinate_system WHERE auth_name='EPSG' AND code=6422",
    );
    assert_values_match(&cs_hit, &o_cs[0], "coordinate_system 6422");
    assert!(
        stmt_cs
            .lookup(&[ValueRef::Text("EPSG"), ValueRef::Integer(-999_999)])
            .expect("missing cs")
            .is_none()
    );
}
