// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit, synthetic corruption, B-tree/overflow cycle, and query edge-case tests.

use core::cmp::Ordering;
use core::ops::Bound;
use std::fs;
use std::path::PathBuf;

use sqlite3_readonly_rs::btree::{
    IndexSearchSpec, MAX_BTREE_DEPTH, compute_local_payload_len, lookup_rowid, payload_thresholds,
    range_rowid, scan_index, scan_table, search_index,
};
use sqlite3_readonly_rs::header::SQLITE_MAGIC;
use sqlite3_readonly_rs::pager::Pager;
use sqlite3_readonly_rs::record::{
    apply_affinity, cmp_index_value, cmp_index_value_ref, cmp_value_refs, cmp_values, decode_record,
};
use sqlite3_readonly_rs::varint::{decode_varint, decode_varint_i64};
use sqlite3_readonly_rs::{
    AccessPath, Affinity, Collation, DEFAULT_MAX_PAYLOAD_BYTES, DatabaseHeader, MAX_VIEW_JOINS,
    Predicate, Query, SortOrder, SqliteDb, SqliteError, TextEncoding, Value, ValueRef,
};

fn build_valid_header_page(page_size: u32) -> Vec<u8> {
    let mut page = vec![0_u8; page_size as usize];
    page[0..16].copy_from_slice(SQLITE_MAGIC);
    let raw_ps = if page_size == 65_536 {
        1_u16
    } else {
        u16::try_from(page_size).expect("valid page size")
    };
    page[16..18].copy_from_slice(&raw_ps.to_be_bytes());
    page[18] = 1; // write version
    page[19] = 1; // read version
    page[20] = 0; // reserved
    page[21] = 64;
    page[22] = 32;
    page[23] = 32;
    page[28..32].copy_from_slice(&1_u32.to_be_bytes());
    page[44..48].copy_from_slice(&4_u32.to_be_bytes());
    page[56..60].copy_from_slice(&1_u32.to_be_bytes()); // UTF-8
    // Empty leaf table page header at offset 100
    page[100] = 0x0D;
    let cs = if page_size == 65_536 {
        0_u16
    } else {
        u16::try_from(page_size).expect("u16")
    };
    page[105..107].copy_from_slice(&cs.to_be_bytes());
    page
}

fn write_be_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_be_bytes());
}

fn write_be_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
}

fn encode_varint(mut v: u64) -> Vec<u8> {
    if v <= 0x7F {
        return vec![u8::try_from(v).expect("7bit")];
    }
    let mut parts = Vec::new();
    while v > 0 {
        parts.push(u8::try_from(v & 0x7F).expect("7bit"));
        v >>= 7;
    }
    parts.reverse();
    let n = parts.len() - 1;
    for b in &mut parts[..n] {
        *b |= 0x80;
    }
    parts
}

fn encode_text_record(cols: &[&str]) -> Vec<u8> {
    let mut hdr_body = Vec::new();
    let mut data = Vec::new();
    for s in cols {
        let st = u64::try_from(s.len() * 2 + 13).expect("st");
        hdr_body.extend_from_slice(&encode_varint(st));
        data.extend_from_slice(s.as_bytes());
    }
    let hdr_len = if 1 + hdr_body.len() < 128 {
        1 + hdr_body.len()
    } else {
        2 + hdr_body.len()
    };
    let mut rec = encode_varint(u64::try_from(hdr_len).expect("hdr"));
    rec.extend_from_slice(&hdr_body);
    rec.extend_from_slice(&data);
    rec
}

type SchemaRow<'a> = (i64, &'a str, &'a str, &'a str, u32, Option<&'a str>);

fn make_sqlite_schema_db(schema_rows: &[SchemaRow<'_>], extra_pages: usize) -> Vec<u8> {
    make_sqlite_schema_db_ps(schema_rows, extra_pages, 512)
}

fn make_sqlite_schema_db_ps(
    schema_rows: &[SchemaRow<'_>],
    extra_pages: usize,
    page_size: usize,
) -> Vec<u8> {
    let mut db = vec![0_u8; page_size * (1 + extra_pages)];
    let mut p1 = build_valid_header_page(u32::try_from(page_size).expect("ps"));
    write_be_u32(&mut p1, 28, u32::try_from(1 + extra_pages).expect("pages"));

    let mut content_cursor = page_size;
    let mut ptrs = Vec::new();
    for &(rowid, typ, name, tbl, root, sql_opt) in schema_rows {
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        for s in [typ, name, tbl] {
            hdr.extend_from_slice(&encode_varint(u64::try_from(s.len() * 2 + 13).expect("st")));
            body.extend_from_slice(s.as_bytes());
        }
        // rootpage (i64)
        if root <= 127 {
            hdr.push(1);
            body.push(u8::try_from(root).expect("u8"));
        } else {
            hdr.push(4);
            body.extend_from_slice(&root.to_be_bytes());
        }
        match sql_opt {
            Some(sql) => {
                hdr.extend_from_slice(&encode_varint(
                    u64::try_from(sql.len() * 2 + 13).expect("st"),
                ));
                body.extend_from_slice(sql.as_bytes());
            }
            None => hdr.push(0),
        }
        let hdr_len = if hdr.len() + 1 < 128 {
            hdr.len() + 1
        } else {
            hdr.len() + 2
        };
        let mut rec = encode_varint(u64::try_from(hdr_len).expect("hdr"));
        rec.extend_from_slice(&hdr);
        rec.extend_from_slice(&body);

        let mut cell = encode_varint(u64::try_from(rec.len()).expect("len"));
        cell.extend_from_slice(&encode_varint(rowid.cast_unsigned()));
        cell.extend_from_slice(&rec);

        content_cursor -= cell.len();
        p1[content_cursor..content_cursor + cell.len()].copy_from_slice(&cell);
        ptrs.push(u16::try_from(content_cursor).expect("off"));
    }

    write_be_u16(&mut p1, 103, u16::try_from(ptrs.len()).expect("cnt"));
    write_be_u16(&mut p1, 105, u16::try_from(content_cursor).expect("cs"));
    for (idx, ptr) in ptrs.into_iter().enumerate() {
        write_be_u16(&mut p1, 108 + idx * 2, ptr);
    }
    db[..page_size].copy_from_slice(&p1);
    db
}

#[test]
fn error_formatting_and_conversions() {
    let io_err: SqliteError = std::io::Error::other("disk offline").into();
    let errs = [
        io_err,
        SqliteError::InvalidMagic,
        SqliteError::InvalidHeader("bad".into()),
        SqliteError::PageOutOfBounds {
            page: 9,
            page_count: 2,
        },
        SqliteError::CorruptVarint,
        SqliteError::CorruptPage {
            page: 3,
            detail: "bad".into(),
        },
        SqliteError::CycleDetected {
            kind: "btree",
            page: 4,
        },
        SqliteError::CorruptRecord("bad".into()),
        SqliteError::CorruptSchema("bad".into()),
        SqliteError::TableNotFound("t".into()),
        SqliteError::ColumnNotFound {
            table: "t".into(),
            column: "c".into(),
        },
        SqliteError::InvalidQuery("bad".into()),
    ];
    for e in errs {
        let s = e.to_string();
        assert!(!s.is_empty());
        assert_eq!(e.clone(), e);
    }
}

#[test]
fn varint_decoding_boundaries() {
    assert_eq!(decode_varint(&[0x00]).expect("0"), (0, 1));
    assert_eq!(decode_varint(&[0x7F]).expect("127"), (127, 1));
    assert_eq!(decode_varint(&[0x81, 0x00]).expect("128"), (128, 2));
    assert_eq!(decode_varint(&[0xFF; 9]).expect("max"), (u64::MAX, 9));
    assert_eq!(decode_varint_i64(&[0xFF; 9]).expect("-1"), (-1, 9));
    // 9th byte uses all 8 bits (0x80 continuation bit on byte 9 is NOT stripped).
    let bytes_9 = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80];
    assert_eq!(decode_varint(&bytes_9).expect("9th 0x80"), (0x80, 9));
    assert_eq!(decode_varint(&[]), Err(SqliteError::CorruptVarint));
    assert_eq!(decode_varint(&[0x81; 8]), Err(SqliteError::CorruptVarint));
}

#[test]
fn header_validation_all_branches() {
    assert!(matches!(
        DatabaseHeader::parse(&[0_u8; 99]),
        Err(SqliteError::InvalidHeader(_))
    ));
    let mut hdr = build_valid_header_page(4096);
    assert_eq!(
        DatabaseHeader::parse(&hdr).expect("valid 4096").page_size,
        4096
    );

    let p64k = build_valid_header_page(65_536);
    assert_eq!(
        DatabaseHeader::parse(&p64k).expect("valid 65536").page_size,
        65_536
    );

    // Bad magic
    hdr[0] = b'X';
    assert_eq!(DatabaseHeader::parse(&hdr), Err(SqliteError::InvalidMagic));

    // Bad page sizes: 0, 256, 1000
    for bad_ps in [0_u16, 256, 1000] {
        let mut h = build_valid_header_page(4096);
        write_be_u16(&mut h, 16, bad_ps);
        assert!(matches!(
            DatabaseHeader::parse(&h),
            Err(SqliteError::InvalidHeader(_))
        ));
    }

    // Bad versions
    for (wv, rv) in [(0, 1), (3, 1), (1, 0), (1, 3)] {
        let mut h = build_valid_header_page(4096);
        h[18] = wv;
        h[19] = rv;
        assert!(matches!(
            DatabaseHeader::parse(&h),
            Err(SqliteError::InvalidHeader(_))
        ));
    }

    // Usable size < 480 (512 - 33 = 479)
    let mut h_res = build_valid_header_page(512);
    h_res[20] = 33;
    assert!(matches!(
        DatabaseHeader::parse(&h_res),
        Err(SqliteError::InvalidHeader(_))
    ));

    // Payload fractions
    for (off, val) in [(21, 63), (22, 31), (23, 33)] {
        let mut h = build_valid_header_page(4096);
        h[off] = val;
        assert!(matches!(
            DatabaseHeader::parse(&h),
            Err(SqliteError::InvalidHeader(_))
        ));
    }

    // Schema format > 4
    let mut h_sf = build_valid_header_page(4096);
    write_be_u32(&mut h_sf, 44, 5);
    assert!(matches!(
        DatabaseHeader::parse(&h_sf),
        Err(SqliteError::InvalidHeader(_))
    ));

    // Invalid encoding
    for enc in [0_u32, 4] {
        let mut h = build_valid_header_page(4096);
        write_be_u32(&mut h, 56, enc);
        assert!(matches!(
            DatabaseHeader::parse(&h),
            Err(SqliteError::InvalidHeader(_))
        ));
    }
}

#[test]
fn pager_lru_eviction_and_error_paths() {
    // Non-existent file
    assert!(matches!(
        SqliteDb::open("/tmp/definitely_does_not_exist_sqlite3_readonly.db"),
        Err(SqliteError::Io(_))
    ));

    // File shorter than 100 bytes and shorter than 1 page
    let dir = std::env::temp_dir().join("sqlite3-readonly-rs-tests");
    fs::create_dir_all(&dir).expect("mkdir");
    let short_path: PathBuf = dir.join(format!("short-{}.db", std::process::id()));
    fs::write(&short_path, b"tiny").expect("write");
    assert!(matches!(
        Pager::open_file(&short_path, 4),
        Err(SqliteError::InvalidHeader(_))
    ));
    let mut trunc_page = build_valid_header_page(4096);
    trunc_page.truncate(512);
    fs::write(&short_path, &trunc_page).expect("write");
    assert!(matches!(
        Pager::open_file(&short_path, 4),
        Err(SqliteError::InvalidHeader(_))
    ));
    let _ = fs::remove_file(&short_path);

    // Zero-capacity and bounded LRU eviction / promotion verification
    let mut bytes = vec![0_u8; 512 * 4];
    bytes[..512].copy_from_slice(&build_valid_header_page(512));
    write_be_u32(&mut bytes, 28, 4);

    let p0 = Pager::open_bytes(&bytes, 0).expect("cap 0");
    assert_eq!(p0.page_count(), 4);
    assert_eq!(p0.read_page(1).expect("p1").len(), 512);
    assert_eq!(p0.cache_stats().entries, 0);
    assert!(matches!(
        p0.read_page(0),
        Err(SqliteError::PageOutOfBounds {
            page: 0,
            page_count: 4
        })
    ));
    assert!(matches!(
        p0.read_page(5),
        Err(SqliteError::PageOutOfBounds {
            page: 5,
            page_count: 4
        })
    ));

    let p2 = Pager::open_bytes(&bytes, 2).expect("cap 2");
    let _ = p2.read_page(1).expect("miss 1");
    let _ = p2.read_page(2).expect("miss 2");
    let _ = p2.read_page(1).expect("hit 1, promotes 1");
    let _ = p2.read_page(3).expect("miss 3, evicts 2");
    let _ = p2.read_page(1).expect("still hit 1");
    let st = p2.cache_stats();
    assert_eq!(st.hits, 2);
    assert_eq!(st.misses, 3);
    assert_eq!(st.evictions, 1);
    assert_eq!(st.entries, 2);
}

#[test]
fn record_values_affinity_comparisons_and_corruption() {
    // Value helpers & From impls
    let v_null = Value::Null;
    assert!(v_null.is_null());
    assert_eq!(v_null.as_str(), None);
    assert_eq!(v_null.as_i64(), None);
    assert_eq!(v_null.as_f64(), None);
    assert_eq!(v_null.as_bytes(), None);
    assert_eq!(Value::from(f64::NAN), Value::Null);
    assert_eq!(Value::from(10_i32), Value::Integer(10));
    assert_eq!(Value::from(10_i64).as_f64(), Some(10.0));
    assert_eq!(Value::from("abc".to_owned()).as_str(), Some("abc"));
    assert_eq!(Value::from(vec![1_u8, 2]).as_bytes(), Some(&[1_u8, 2][..]));

    // Affinity parsing & coercion
    assert_eq!(
        Affinity::from_declared_type("INTEGER_OR_TEXT"),
        Affinity::Integer
    );
    assert_eq!(Affinity::from_declared_type("VARCHAR(20)"), Affinity::Text);
    assert_eq!(Affinity::from_declared_type("CLOB"), Affinity::Text);
    assert_eq!(Affinity::from_declared_type(""), Affinity::Blob);
    assert_eq!(Affinity::from_declared_type("BLOB"), Affinity::Blob);
    assert_eq!(Affinity::from_declared_type("DOUBLE"), Affinity::Real);
    assert_eq!(
        Affinity::from_declared_type("DECIMAL(10,2)"),
        Affinity::Numeric
    );

    assert_eq!(
        apply_affinity(&Value::Text(" 42.0 ".into()), Affinity::Integer),
        Value::Integer(42)
    );
    assert_eq!(
        apply_affinity(&Value::Text("3.5".into()), Affinity::Numeric),
        Value::Real(3.5)
    );
    assert_eq!(
        apply_affinity(&Value::Real(7.0), Affinity::Integer),
        Value::Integer(7)
    );
    assert_eq!(
        apply_affinity(&Value::Real(7.25), Affinity::Integer),
        Value::Real(7.25)
    );
    assert_eq!(
        apply_affinity(&Value::Text("1.25".into()), Affinity::Real),
        Value::Real(1.25)
    );
    assert_eq!(
        apply_affinity(&Value::Text("abc".into()), Affinity::Real),
        Value::Text("abc".into())
    );
    assert_eq!(
        apply_affinity(&Value::Integer(9), Affinity::Text),
        Value::Text("9".into())
    );
    assert_eq!(
        apply_affinity(&Value::Real(2.5), Affinity::Text),
        Value::Text("2.5".into())
    );

    // Comparisons across ranks, edge floats, collations, and sort orders
    assert_eq!(
        cmp_values(
            &Value::Null,
            &Value::Integer(0),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Blob(vec![]),
            &Value::Text("z".into()),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_values(
            &Value::Real(-0.0),
            &Value::Real(0.0),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Equal
    );
    assert_eq!(
        cmp_values(
            &Value::Integer(5),
            &Value::Real(-1e30),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_values(
            &Value::Integer(5),
            &Value::Real(1e30),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Integer(5),
            &Value::Real(5.25),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Integer(-5),
            &Value::Real(-5.25),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_values(
            &Value::Real(5.0),
            &Value::Integer(5),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Equal
    );
    assert_eq!(
        cmp_values(
            &Value::Text("ab".into()),
            &Value::Text("abc".into()),
            Collation::Nocase,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Text("abc".into()),
            &Value::Text("ab".into()),
            Collation::Nocase,
            TextEncoding::Utf8
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_values(
            &Value::Text("abc".into()),
            &Value::Text("abd".into()),
            Collation::Nocase,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Text("hi  ".into()),
            &Value::Text("hi".into()),
            Collation::Rtrim,
            TextEncoding::Utf8
        ),
        Ordering::Equal
    );
    assert_eq!(
        cmp_index_value(
            &Value::Text("a".into()),
            &Value::Text("b".into()),
            Collation::Binary,
            SortOrder::Desc,
            TextEncoding::Utf16Le,
        ),
        Ordering::Greater
    );

    // Record NaN normalization to Null + corruption cases
    let mut nan_rec = vec![2, 7];
    nan_rec.extend_from_slice(&f64::NAN.to_be_bytes());
    assert_eq!(
        decode_record(&nan_rec, TextEncoding::Utf8).expect("nan->null"),
        vec![Value::Null]
    );

    assert!(matches!(
        decode_record(&[], TextEncoding::Utf8),
        Err(SqliteError::CorruptVarint)
    ));
    assert!(matches!(
        decode_record(&[0], TextEncoding::Utf8),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[5, 0], TextEncoding::Utf8),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[2, 10], TextEncoding::Utf8),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[2, 11], TextEncoding::Utf8),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[2, 6, 1, 2], TextEncoding::Utf8),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[2, 8, 99], TextEncoding::Utf8),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[2, 17, 0xFF, 0xFF], TextEncoding::Utf8),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[2, 15, 0x41], TextEncoding::Utf16Le),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        decode_record(&[2, 17, 0xD8, 0x00], TextEncoding::Utf16Be),
        Err(SqliteError::CorruptRecord(_))
    ));
}

#[test]
fn corrupt_btree_cycles_overflow_loops_and_schema_errors() {
    // Threshold math check against SQLite formulas
    assert_eq!(payload_thresholds(4096, true), (4061, 489));
    assert_eq!(payload_thresholds(4096, false), (1002, 489));
    assert_eq!(compute_local_payload_len(4061, 4096, true), 4061);
    assert_eq!(compute_local_payload_len(4062, 4096, true), 489);
    assert_eq!(compute_local_payload_len(4582, 4096, true), 490);
    // Force k > max_local on index page (usable=512: max_local=102, min_local=39, chunk=508):
    // payload=547 -> k = 39 + (508 % 508) = 39; payload=547+70 = 617 -> k = 109 > 102 => returns min_local=39
    assert_eq!(compute_local_payload_len(617, 512, false), 39);

    // Wrong page type (page 1 marked as interior index 0x02 instead of table)
    let mut bad_flag = build_valid_header_page(512);
    bad_flag[100] = 0x02;
    assert!(matches!(
        SqliteDb::open_bytes(&bad_flag),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Geometry error: cell_count too large
    let mut bad_geom = build_valid_header_page(512);
    write_be_u16(&mut bad_geom, 103, 300);
    assert!(matches!(
        SqliteDb::open_bytes(&bad_geom),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Cell pointer out of bounds
    let mut bad_cptr = build_valid_header_page(512);
    write_be_u16(&mut bad_cptr, 103, 1);
    write_be_u16(&mut bad_cptr, 105, 500);
    write_be_u16(&mut bad_cptr, 108, 10);
    assert!(matches!(
        SqliteDb::open_bytes(&bad_cptr),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Synthetic DB with table rootpage = 2 and index rootpage = 3 for cycle/overflow/early-stop tests
    let mut db_bytes = make_sqlite_schema_db(
        &[
            (
                1,
                "table",
                "t",
                "t",
                2,
                Some("CREATE TABLE t(id INTEGER PRIMARY KEY, k TEXT)"),
            ),
            (2, "index", "t_k", "t", 3, Some("CREATE INDEX t_k ON t(k)")),
        ],
        4, // pages 2, 3, 4, 5
    );

    // Page 2: interior table page pointing to self (cycle) and right_child = 2
    let p2_off = 512;
    db_bytes[p2_off] = 0x05;
    write_be_u16(&mut db_bytes, p2_off + 3, 1);
    write_be_u16(&mut db_bytes, p2_off + 5, 500);
    write_be_u32(&mut db_bytes, p2_off + 8, 2); // right_child = 2
    write_be_u16(&mut db_bytes, p2_off + 12, 500);
    write_be_u32(&mut db_bytes, p2_off + 500, 2); // left_child = 2 (cycle!)
    db_bytes[p2_off + 504] = 10; // sep rowid = 10

    // Page 3: interior index page pointing to self (cycle)
    let p3_off = 512 * 2;
    db_bytes[p3_off] = 0x02;
    write_be_u16(&mut db_bytes, p3_off + 3, 1);
    write_be_u16(&mut db_bytes, p3_off + 5, 495);
    write_be_u32(&mut db_bytes, p3_off + 8, 3); // right_child = 3
    write_be_u16(&mut db_bytes, p3_off + 12, 495);
    write_be_u32(&mut db_bytes, p3_off + 495, 3); // left_child = 3 (cycle!)
    let idx_rec = encode_text_record(&["abc"]);
    db_bytes[p3_off + 499] = u8::try_from(idx_rec.len()).expect("len");
    db_bytes[p3_off + 500..p3_off + 500 + idx_rec.len()].copy_from_slice(&idx_rec);

    let pager = Pager::open_bytes(&db_bytes, 8).expect("pager");
    assert!(matches!(
        scan_table(&pager, 2, |_, _| Ok(true)),
        Err(SqliteError::CycleDetected {
            kind: "btree",
            page: 2
        })
    ));
    assert!(matches!(
        lookup_rowid(&pager, 2, 5),
        Err(SqliteError::CycleDetected {
            kind: "btree",
            page: 2
        })
    ));
    assert!(matches!(
        range_rowid(
            &pager,
            2,
            Bound::Included(1),
            Bound::Included(20),
            |_, _| Ok(true)
        ),
        Err(SqliteError::CycleDetected {
            kind: "btree",
            page: 2
        })
    ));
    assert!(matches!(
        scan_index(&pager, 3, |_| Ok(true)),
        Err(SqliteError::CycleDetected {
            kind: "btree",
            page: 3
        })
    ));
    let spec = IndexSearchSpec {
        eq_prefix: &[Value::Text("abc".into())],
        lower: Bound::Unbounded,
        upper: Bound::Unbounded,
        collations: &[Collation::Binary],
        orders: &[SortOrder::Asc],
    };
    assert!(matches!(
        search_index(&pager, 3, &spec, |_| Ok(true)),
        Err(SqliteError::CycleDetected {
            kind: "btree",
            page: 3
        })
    ));

    // Now test overflow corruption variants on page 2 (leaf table 0x0D).
    let set_leaf_cell =
        |buf: &mut [u8], payload_sz: u64, local_bytes: &[u8], first_ov: Option<u32>| {
            let base = 512;
            buf[base..base + 512].fill(0);
            buf[base] = 0x0D;
            write_be_u16(&mut buf[base..], 3, 1);
            let mut cell = encode_varint(payload_sz);
            cell.push(1); // rowid = 1
            cell.extend_from_slice(local_bytes);
            if let Some(ov) = first_ov {
                cell.extend_from_slice(&ov.to_be_bytes());
            }
            let off = 512 - cell.len();
            write_be_u16(&mut buf[base..], 5, u16::try_from(off).expect("off"));
            write_be_u16(&mut buf[base..], 8, u16::try_from(off).expect("off"));
            buf[base + off..base + 512].copy_from_slice(&cell);
        };

    // 1. Truncated inline payload
    set_leaf_cell(&mut db_bytes, 50, &[1, 2, 3], None);
    let p = Pager::open_bytes(&db_bytes, 0).expect("pager");
    assert!(matches!(
        scan_table(&p, 2, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // 2. Huge payload_size > max_possible (anti-OOM check)
    set_leaf_cell(&mut db_bytes, 10_000_000, &[1, 2, 3], Some(4));
    let p = Pager::open_bytes(&db_bytes, 0).expect("pager");
    assert!(matches!(
        scan_table(&p, 2, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // 3. Overflow chain terminated early (next_pg = 0)
    let local_len = compute_local_payload_len(600, 512, true);
    set_leaf_cell(&mut db_bytes, 600, &vec![0x41; local_len], Some(0));
    let p = Pager::open_bytes(&db_bytes, 0).expect("pager");
    assert!(matches!(
        scan_table(&p, 2, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // 4. Page 1 referenced as overflow page
    set_leaf_cell(&mut db_bytes, 600, &vec![0x41; local_len], Some(1));
    let p = Pager::open_bytes(&db_bytes, 0).expect("pager");
    assert!(matches!(
        scan_table(&p, 2, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // 5. Overflow cycle (page 4 -> page 5 -> page 4)
    set_leaf_cell(
        &mut db_bytes,
        1500,
        &vec![0x41; compute_local_payload_len(1500, 512, true)],
        Some(4),
    );
    write_be_u32(&mut db_bytes, 512 * 3, 5); // page 4 -> page 5
    write_be_u32(&mut db_bytes, 512 * 4, 4); // page 5 -> page 4 (cycle!)
    let p = Pager::open_bytes(&db_bytes, 0).expect("pager");
    assert!(matches!(
        scan_table(&p, 2, |_, _| Ok(true)),
        Err(SqliteError::CycleDetected {
            kind: "overflow",
            page: 4
        })
    ));

    // 6. Trailing overflow page after payload completes
    set_leaf_cell(&mut db_bytes, 600, &vec![0x41; local_len], Some(4));
    write_be_u32(&mut db_bytes, 512 * 3, 5); // page 4 points to extra page 5 even though 600 bytes fit in local + page 4!
    let p = Pager::open_bytes(&db_bytes, 0).expect("pager");
    assert!(matches!(
        scan_table(&p, 2, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // 7. Corrupt schema: WITHOUT ROWID without PRIMARY KEY
    let bad_schema = make_sqlite_schema_db(
        &[(
            1,
            "table",
            "bad_wr",
            "bad_wr",
            2,
            Some("CREATE TABLE bad_wr(a TEXT) WITHOUT ROWID"),
        )],
        1,
    );
    assert!(matches!(
        SqliteDb::open_bytes(&bad_schema),
        Err(SqliteError::CorruptSchema(_))
    ));
}

#[test]
fn query_builder_row_accessors_comments_and_edge_cases() {
    let db_bytes = make_sqlite_schema_db(
        &[
            (
                1,
                "table",
                "items",
                "items",
                2,
                Some(
                    "CREATE TABLE items(\n-- line comment\n/* block comment */ \"id\" INTEGER PRIMARY KEY, [name] TEXT, `qty` REAL, extra BLOB)",
                ),
            ),
            (
                2,
                "table",
                "kv",
                "kv",
                3,
                Some("CREATE TABLE kv(k TEXT PRIMARY KEY, v TEXT) WITHOUT ROWID"),
            ),
            (
                3,
                "table",
                "nopk",
                "nopk",
                4,
                Some("CREATE TABLE nopk(x INT)"),
            ),
        ],
        3,
    );
    let mut bytes = db_bytes;
    // Populate page 2 (items): 3 rows with rowid 10, 20, 30
    let make_row_rec = |name: Option<&str>, qty: Option<f64>| -> Vec<u8> {
        let mut hdr = vec![0_u8]; // col 0 (INTEGER PRIMARY KEY) stored as NULL
        let mut body = Vec::new();
        match name {
            Some(s) => {
                hdr.extend_from_slice(&encode_varint(u64::try_from(s.len() * 2 + 13).expect("st")));
                body.extend_from_slice(s.as_bytes());
            }
            None => hdr.push(0),
        }
        match qty {
            Some(f) => {
                hdr.push(7);
                body.extend_from_slice(&f.to_be_bytes());
            }
            None => hdr.push(0),
        }
        hdr.push(0); // extra = NULL
        let hdr_len = hdr.len() + 1;
        let mut rec = vec![u8::try_from(hdr_len).expect("len")];
        rec.extend_from_slice(&hdr);
        rec.extend_from_slice(&body);
        rec
    };

    let p2 = 512;
    bytes[p2] = 0x0D;
    let rows_data = [
        (10_u64, make_row_rec(Some("apple"), Some(1.5))),
        (20_u64, make_row_rec(None, Some(2.5))),
        (30_u64, make_row_rec(Some("pear"), None)),
    ];
    let mut cur = 512_usize;
    let mut ptrs = Vec::new();
    for (rid, rec) in &rows_data {
        let mut cell = encode_varint(u64::try_from(rec.len()).expect("len"));
        cell.extend_from_slice(&encode_varint(*rid));
        cell.extend_from_slice(rec);
        cur -= cell.len();
        bytes[p2 + cur..p2 + cur + cell.len()].copy_from_slice(&cell);
        ptrs.push(u16::try_from(cur).expect("off"));
    }
    write_be_u16(&mut bytes, p2 + 3, 3);
    write_be_u16(&mut bytes, p2 + 5, u16::try_from(cur).expect("cs"));
    for (i, ptr) in ptrs.into_iter().enumerate() {
        write_be_u16(&mut bytes, p2 + 8 + i * 2, ptr);
    }

    // Page 3 (kv): 1 row
    let p3 = 512 * 2;
    bytes[p3] = 0x0A;
    let kv_rec = encode_text_record(&["k1", "v1"]);
    let mut kv_cell = encode_varint(u64::try_from(kv_rec.len()).expect("len"));
    kv_cell.extend_from_slice(&kv_rec);
    let kv_off = 512 - kv_cell.len();
    bytes[p3 + kv_off..p3 + 512].copy_from_slice(&kv_cell);
    write_be_u16(&mut bytes, p3 + 3, 1);
    write_be_u16(&mut bytes, p3 + 5, u16::try_from(kv_off).expect("cs"));
    write_be_u16(&mut bytes, p3 + 8, u16::try_from(kv_off).expect("ptr"));

    // Page 4 (nopk): empty leaf table
    let p4 = 512 * 3;
    bytes[p4] = 0x0D;
    write_be_u16(&mut bytes, p4 + 5, 512);

    let db = SqliteDb::open_bytes(&bytes).expect("open");
    assert_eq!(db.schema().tables().count(), 3);
    assert_eq!(db.schema().views().count(), 0);
    assert_eq!(db.pager().page_count(), 4);

    // Row accessors & error branches
    let row = db.get_by_rowid("items", 10).expect("ok").expect("found");
    assert_eq!(row.rowid(), Some(10));
    assert_eq!(row.columns(), &["id", "name", "qty", "extra"]);
    assert_eq!(row.get(0), Some(&Value::Integer(10)));
    assert_eq!(row.get_i64("id").expect("i64"), Some(10));
    assert_eq!(row.get_str("name").expect("str"), Some("apple"));
    assert_eq!(row.get_f64("qty").expect("f64"), Some(1.5));
    assert_eq!(row.get_str("extra").expect("null"), None);
    assert_eq!(row.get_i64("extra").expect("null"), None);
    assert_eq!(row.get_f64("extra").expect("null"), None);
    assert!(matches!(
        row.get_str("id"),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        row.get_i64("name"),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        row.get_f64("name"),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        row.get_col("missing"),
        Err(SqliteError::ColumnNotFound { .. })
    ));

    // Missing rowid & invalid queries
    assert!(db.get_by_rowid("items", 999).expect("ok").is_none());
    assert!(matches!(
        db.get_by_rowid("kv", 1),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        db.get_by_pk("nopk", &[1.into()]),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        db.get_by_pk("kv", &[]),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        db.scan("nonexistent"),
        Err(SqliteError::TableNotFound(_))
    ));
    assert!(matches!(
        db.columns("nonexistent"),
        Err(SqliteError::TableNotFound(_))
    ));
    assert!(matches!(
        db.explain(&Query::new("nonexistent")),
        Err(SqliteError::TableNotFound(_))
    ));
    assert!(matches!(
        db.query(&Query::new("items").eq("nope", 1)),
        Err(SqliteError::ColumnNotFound { .. })
    ));

    // All Query predicates
    assert_eq!(
        db.query(&Query::new("items").is_null("name"))
            .expect("is_null")
            .len(),
        1
    );
    assert_eq!(
        db.query(&Query::new("items").is_not_null("name"))
            .expect("is_not_null")
            .len(),
        2
    );
    assert_eq!(
        db.query(&Query::new("items").gt("id", 10).lt("id", 30))
            .expect("gt/lt")
            .len(),
        1
    );
    assert_eq!(
        db.query(&Query::new("items").between("id", 10, 20))
            .expect("between")
            .len(),
        2
    );
    assert_eq!(
        db.query(&Query::new("items").in_list("name", vec!["apple".into(), "pear".into()]))
            .expect("in")
            .len(),
        2
    );
    assert_eq!(
        db.query(&Query::new("items").eq("name", Value::Null))
            .expect("= NULL empty")
            .len(),
        0
    );
    assert_eq!(
        db.query(&Query::new("items").order_by("qty", SortOrder::Asc).limit(2))
            .expect("order+limit")
            .len(),
        2
    );
    assert_eq!(
        db.explain(&Query::new("items").eq("id", 10))
            .expect("explain")
            .access_path,
        AccessPath::RowidLookup(10)
    );
    assert_eq!(
        db.query(&Query::new("items").filter(
            "rowid",
            Predicate::Between {
                low: 10.into(),
                high: 20.into()
            }
        ))
        .expect("rowid filter")
        .len(),
        2
    );
}

fn make_custom_schema_row_db(cells: &[Vec<u8>], extra_pages: usize) -> Vec<u8> {
    let page_size = 512_usize;
    let mut db = vec![0_u8; page_size * (1 + extra_pages)];
    let mut p1 = build_valid_header_page(512);
    write_be_u32(&mut p1, 28, u32::try_from(1 + extra_pages).expect("pages"));
    let mut cur = page_size;
    let mut ptrs = Vec::new();
    for (idx, rec) in cells.iter().enumerate() {
        let mut cell = encode_varint(u64::try_from(rec.len()).expect("len"));
        cell.push(u8::try_from(idx + 1).expect("rid"));
        cell.extend_from_slice(rec);
        cur -= cell.len();
        p1[cur..cur + cell.len()].copy_from_slice(&cell);
        ptrs.push(u16::try_from(cur).expect("ptr"));
    }
    write_be_u16(&mut p1, 103, u16::try_from(ptrs.len()).expect("cnt"));
    write_be_u16(&mut p1, 105, u16::try_from(cur).expect("cs"));
    for (idx, ptr) in ptrs.into_iter().enumerate() {
        write_be_u16(&mut p1, 108 + idx * 2, ptr);
    }
    db[..page_size].copy_from_slice(&p1);
    db
}

#[test]
fn btree_early_stops_64k_empty_page_and_truncated_cells() {
    // 1. Empty 65,536-byte leaf table page (`raw_content_start = 0`).
    let mut db64 = vec![0_u8; 65_536 * 2];
    let mut p1 = build_valid_header_page(65_536);
    write_be_u32(&mut p1, 28, 2);
    let rec = {
        let cols = [
            "table",
            "empty_t",
            "empty_t",
            "\x02",
            "CREATE TABLE empty_t(x INT)",
        ];
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        for (i, s) in cols.iter().enumerate() {
            if i == 3 {
                hdr.push(1);
                body.push(2);
            } else {
                hdr.extend_from_slice(&encode_varint(u64::try_from(s.len() * 2 + 13).expect("st")));
                body.extend_from_slice(s.as_bytes());
            }
        }
        let mut r = vec![u8::try_from(hdr.len() + 1).expect("hdr")];
        r.extend_from_slice(&hdr);
        r.extend_from_slice(&body);
        r
    };
    let mut cell = encode_varint(u64::try_from(rec.len()).expect("len"));
    cell.push(1);
    cell.extend_from_slice(&rec);
    let off = 65_536 - cell.len();
    p1[off..65_536].copy_from_slice(&cell);
    write_be_u16(&mut p1, 103, 1);
    write_be_u16(&mut p1, 105, u16::try_from(off).expect("off"));
    write_be_u16(&mut p1, 108, u16::try_from(off).expect("off"));
    db64[..65_536].copy_from_slice(&p1);
    db64[65_536] = 0x0D; // empty leaf table with raw_content_start = 0 => 65536
    let db_empty64 = SqliteDb::open_bytes(&db64).expect("open 64k");
    assert!(db_empty64.scan("empty_t").expect("scan empty").is_empty());

    // 2. Multi-page interior table (page 2 -> leaf pages 3 and 4) & interior index (page 5 -> leaf pages 6 and 7)
    // to cover early `Ok(false)` stops, `range_rowid` Unbounded/Excluded/right_child, and truncated cells.
    let mut db = vec![0_u8; 512 * 7];
    db[..512].copy_from_slice(&build_valid_header_page(512));
    write_be_u32(&mut db, 28, 7);

    // Helper to build a leaf table page with 2 rows
    let write_leaf_table = |buf: &mut [u8], pg: usize, rows: &[(u64, &str)]| {
        let base = (pg - 1) * 512;
        buf[base] = 0x0D;
        let mut cur = 512_usize;
        let mut ptrs = Vec::new();
        for &(rid, text) in rows {
            let rec = encode_text_record(&[text]);
            let mut cell = encode_varint(u64::try_from(rec.len()).expect("len"));
            cell.extend_from_slice(&encode_varint(rid));
            cell.extend_from_slice(&rec);
            cur -= cell.len();
            buf[base + cur..base + cur + cell.len()].copy_from_slice(&cell);
            ptrs.push(u16::try_from(cur).expect("off"));
        }
        write_be_u16(&mut buf[base..], 3, u16::try_from(ptrs.len()).expect("cnt"));
        write_be_u16(&mut buf[base..], 5, u16::try_from(cur).expect("cs"));
        for (i, ptr) in ptrs.into_iter().enumerate() {
            write_be_u16(&mut buf[base..], 8 + i * 2, ptr);
        }
    };
    write_leaf_table(&mut db, 3, &[(1, "a"), (2, "b")]);
    write_leaf_table(&mut db, 4, &[(5, "c"), (6, "d")]);

    // Page 2: interior table with 1 cell (left_child=3, sep=2), right_child=4
    let p2 = 512;
    db[p2] = 0x05;
    write_be_u16(&mut db, p2 + 3, 1);
    write_be_u16(&mut db, p2 + 5, 507);
    write_be_u32(&mut db, p2 + 8, 4);
    write_be_u16(&mut db, p2 + 12, 507);
    write_be_u32(&mut db, p2 + 507, 3);
    db[p2 + 511] = 2;

    // Helper to build leaf index page
    let write_leaf_idx = |buf: &mut [u8], pg: usize, entries: &[&str]| {
        let base = (pg - 1) * 512;
        buf[base] = 0x0A;
        let mut cur = 512_usize;
        let mut ptrs = Vec::new();
        for &s in entries {
            let rec = encode_text_record(&[s]);
            let mut cell = encode_varint(u64::try_from(rec.len()).expect("len"));
            cell.extend_from_slice(&rec);
            cur -= cell.len();
            buf[base + cur..base + cur + cell.len()].copy_from_slice(&cell);
            ptrs.push(u16::try_from(cur).expect("off"));
        }
        write_be_u16(&mut buf[base..], 3, u16::try_from(ptrs.len()).expect("cnt"));
        write_be_u16(&mut buf[base..], 5, u16::try_from(cur).expect("cs"));
        for (i, ptr) in ptrs.into_iter().enumerate() {
            write_be_u16(&mut buf[base..], 8 + i * 2, ptr);
        }
    };
    write_leaf_idx(&mut db, 6, &["aa", "ab"]);
    write_leaf_idx(&mut db, 7, &["cc", "dd"]);

    // Page 5: interior index with 1 cell (left_child=6, key="bb"), right_child=7
    let p5 = 512 * 4;
    db[p5] = 0x02;
    let rec_bb = encode_text_record(&["bb"]);
    let mut cell5 = Vec::new();
    cell5.extend_from_slice(&6_u32.to_be_bytes());
    cell5.push(u8::try_from(rec_bb.len()).expect("len"));
    cell5.extend_from_slice(&rec_bb);
    let off5 = 512 - cell5.len();
    db[p5 + off5..p5 + 512].copy_from_slice(&cell5);
    write_be_u16(&mut db, p5 + 3, 1);
    write_be_u16(&mut db, p5 + 5, u16::try_from(off5).expect("cs"));
    write_be_u32(&mut db, p5 + 8, 7);
    write_be_u16(&mut db, p5 + 12, u16::try_from(off5).expect("ptr"));

    let pager = Pager::open_bytes(&db, 8).expect("pager");

    // Early stop in leaf & interior for scan_table
    let mut seen = 0;
    scan_table(&pager, 2, |_, _| {
        seen += 1;
        Ok(false)
    })
    .expect("stop on row 1");
    assert_eq!(seen, 1);
    let mut seen2 = 0;
    scan_table(&pager, 2, |_, _| {
        seen2 += 1;
        Ok(seen2 < 3)
    })
    .expect("stop on row 3 (right_child)");
    assert_eq!(seen2, 3);

    // range_rowid: Unbounded, Excluded, stop in left_child, descend to right_child
    let mut r_cnt = 0;
    range_rowid(&pager, 2, Bound::Unbounded, Bound::Unbounded, |_, _| {
        r_cnt += 1;
        Ok(false)
    })
    .expect("stop in leaf");
    assert_eq!(r_cnt, 1);
    let mut r_right = Vec::new();
    range_rowid(
        &pager,
        2,
        Bound::Excluded(2),
        Bound::Excluded(6),
        |rid, _| {
            r_right.push(rid);
            Ok(true)
        },
    )
    .expect("right child excluded");
    assert_eq!(r_right, vec![5]);

    // scan_index early stop in leaf (entry 1) and interior entry (entry 3 = "bb")
    let mut i1 = 0;
    scan_index(&pager, 5, |_| {
        i1 += 1;
        Ok(false)
    })
    .expect("stop leaf idx");
    assert_eq!(i1, 1);
    let mut i2 = 0;
    scan_index(&pager, 5, |_| {
        i2 += 1;
        Ok(i2 < 3)
    })
    .expect("stop interior entry");
    assert_eq!(i2, 3);

    // search_index early stops + Excluded upper + short entry prefix
    let spec_all = IndexSearchSpec {
        eq_prefix: &[],
        lower: Bound::Unbounded,
        upper: Bound::Excluded(&Value::Text("dd".into())),
        collations: &[],
        orders: &[],
    };
    let mut s1 = 0;
    search_index(&pager, 5, &spec_all, |_| {
        s1 += 1;
        Ok(false)
    })
    .expect("stop search leaf");
    assert_eq!(s1, 1);
    let mut s2 = 0;
    search_index(&pager, 5, &spec_all, |_| {
        s2 += 1;
        Ok(s2 < 3)
    })
    .expect("stop search interior");
    assert_eq!(s2, 3);
    let mut s_all = Vec::new();
    search_index(&pager, 5, &spec_all, |e| {
        s_all.push(e[0].clone());
        Ok(true)
    })
    .expect("search excluded upper");
    assert_eq!(s_all.len(), 4);

    // Prefix length > entry length (2 cols requested on 1-col entry) -> Ordering::Less / false
    let spec_long = IndexSearchSpec {
        eq_prefix: &[Value::Text("aa".into()), Value::Integer(1)],
        lower: Bound::Unbounded,
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    let mut long_hits = 0;
    search_index(&pager, 5, &spec_long, |_| {
        long_hits += 1;
        Ok(true)
    })
    .expect("short entry search");
    assert_eq!(long_hits, 0);

    // Truncated interior table cell, truncated interior index cell, truncated overflow cell
    db[p2 + 12..p2 + 14].copy_from_slice(&509_u16.to_be_bytes());
    let p_bad_t = Pager::open_bytes(&db, 0).expect("pager");
    assert!(matches!(
        scan_table(&p_bad_t, 2, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    db[p5 + 12..p5 + 14].copy_from_slice(&509_u16.to_be_bytes());
    let p_bad_i = Pager::open_bytes(&db, 0).expect("pager");
    assert!(matches!(
        scan_index(&p_bad_i, 5, |_| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Truncated overflow cell on page 3 (payload=600 at offset 500 -> rest len 12 < local_len+4)
    let p3 = 512 * 2;
    db[p3..p3 + 512].fill(0);
    db[p3] = 0x0D;
    write_be_u16(&mut db[p3..], 3, 1);
    write_be_u16(&mut db[p3..], 5, 500);
    write_be_u16(&mut db[p3..], 8, 500);
    let pv = encode_varint(600);
    db[p3 + 500..p3 + 500 + pv.len()].copy_from_slice(&pv);
    db[p3 + 500 + pv.len()] = 1;
    let p_bad_ov = Pager::open_bytes(&db, 0).expect("pager");
    assert!(matches!(
        scan_table(&p_bad_ov, 3, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));
}

#[test]
fn pager_sparse_u32_overflow_check() {
    let dir = std::env::temp_dir().join("sqlite3-readonly-rs-tests");
    fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join(format!("sparse-{}.db", std::process::id()));
    let hdr = build_valid_header_page(512);
    fs::write(&path, &hdr).expect("write");
    {
        let file = fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open");
        // > u32::MAX * 512 bytes (sparse, 0 disk blocks allocated)
        file.set_len(u64::from(u32::MAX) * 512 + 1024)
            .expect("sparse set_len");
    }
    let res = Pager::open_file(&path, 2);
    let _ = fs::remove_file(&path);
    assert!(matches!(res, Err(SqliteError::InvalidHeader(_))));
}

#[test]
fn schema_corruption_ddl_syntax_and_query_edge_coverage() {
    // 1. Corrupt sqlite_schema rows: <5 cols, non-TEXT type, name, tbl_name, non-INT rootpage, neg rootpage, INT sql
    let bad_rows = [
        vec![1_u8], // 0 columns (hdr_len=1, body empty)
        vec![2, 8], // 1 col [0] -> < 5 cols
    ];
    for rec in &bad_rows {
        let d = make_custom_schema_row_db(std::slice::from_ref(rec), 0);
        assert!(matches!(
            SqliteDb::open_bytes(&d),
            Err(SqliteError::CorruptSchema(_))
        ));
    }

    let make_5col = |t: Option<&str>,
                     n: Option<&str>,
                     tn: Option<&str>,
                     rp: Option<i64>,
                     sql: Option<Result<&str, i64>>| {
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        for opt in [t, n, tn] {
            match opt {
                Some(s) => {
                    hdr.extend_from_slice(&encode_varint(
                        u64::try_from(s.len() * 2 + 13).expect("st"),
                    ));
                    body.extend_from_slice(s.as_bytes());
                }
                None => hdr.push(0),
            }
        }
        match rp {
            Some(v) => {
                hdr.push(1);
                body.push(v.to_be_bytes()[7]);
            }
            None => hdr.push(0),
        }
        match sql {
            None => hdr.push(0),
            Some(Ok(s)) => {
                hdr.extend_from_slice(&encode_varint(u64::try_from(s.len() * 2 + 13).expect("st")));
                body.extend_from_slice(s.as_bytes());
            }
            Some(Err(_)) => hdr.push(9), // Integer(1) instead of TEXT/NULL
        }
        let mut rec = encode_varint(u64::try_from(hdr.len() + 1).expect("hdr"));
        rec.extend_from_slice(&hdr);
        rec.extend_from_slice(&body);
        rec
    };

    let bad_schema_records = [
        make_5col(
            None,
            Some("a"),
            Some("a"),
            Some(2),
            Some(Ok("CREATE TABLE a(x)")),
        ),
        make_5col(
            Some("table"),
            None,
            Some("a"),
            Some(2),
            Some(Ok("CREATE TABLE a(x)")),
        ),
        make_5col(
            Some("table"),
            Some("a"),
            None,
            Some(2),
            Some(Ok("CREATE TABLE a(x)")),
        ),
        make_5col(
            Some("table"),
            Some("a"),
            Some("a"),
            None,
            Some(Ok("CREATE TABLE a(x)")),
        ),
        make_5col(
            Some("table"),
            Some("a"),
            Some("a"),
            Some(-1),
            Some(Ok("CREATE TABLE a(x)")),
        ),
        make_5col(Some("table"), Some("a"), Some("a"), Some(2), Some(Err(1))),
    ];
    for r in bad_schema_records {
        let d = make_custom_schema_row_db(&[r], 1);
        assert!(matches!(
            SqliteDb::open_bytes(&d),
            Err(SqliteError::CorruptSchema(_))
        ));
    }

    // 2. Malformed DDL error cases
    let bad_ddls = [
        "CREATE TABLE bad_no_paren",
        "CREATE TABLE bad_unclosed(x INT",
        "CREATE TABLE bad_pk(x INT, PRIMARY KEY(x",
        "CREATE TABLE bad_uniq(x INT, UNIQUE(x",
        "CREATE TABLE bad_col('x' INT)",
        "CREATE TABLE bad_type_paren(x VARCHAR(10)",
        "CREATE TABLE bad_mod(x VARCHAR(10",
        "CREATE TABLE bad_chk(x INT CHECK (x > 0)",
        "CREATE TABLE bad_pk_col(x INT, PRIMARY KEY(missing))",
        "CREATE TABLE bad_pk_empty(x INT, PRIMARY KEY((1)))",
    ];
    for ddl in bad_ddls {
        let d = make_sqlite_schema_db(&[(1, "table", "bad", "bad", 2, Some(ddl))], 1);
        assert!(
            matches!(SqliteDb::open_bytes(&d), Err(SqliteError::CorruptSchema(_))),
            "expected CorruptSchema for `{ddl}`"
        );
    }

    // Index DDL edge cases
    let bad_idx_ddls = ["CREATE INDEX i_no_lp ON t", "CREATE INDEX i_no_rp ON t(a"];
    for iddl in bad_idx_ddls {
        let d = make_sqlite_schema_db(
            &[
                (1, "table", "t", "t", 2, Some("CREATE TABLE t(a INT)")),
                (2, "index", "i", "t", 3, Some(iddl)),
            ],
            2,
        );
        assert!(matches!(
            SqliteDb::open_bytes(&d),
            Err(SqliteError::CorruptSchema(_))
        ));
    }

    // Opaque / fallback views covering all try_parse_left_join_view rejection branches:
    let opaque_view_ddls = [
        "CREATE VIEW v_no_sel AS VALUES(1)",
        "CREATE VIEW v_union AS SELECT t.a FROM t UNION SELECT t.b FROM t",
        "CREATE VIEW v_bad_join AS SELECT t.a FROM t INNER JOIN child ON t.id = child.parent_id",
        "CREATE VIEW v_no_join_kw AS SELECT t.a FROM t LEFT child ON t.id = child.parent_id",
        "CREATE VIEW v_no_on AS SELECT t.a FROM t LEFT OUTER JOIN child",
        "CREATE VIEW v_bad_eq AS SELECT t.a FROM t LEFT JOIN child ON t.id",
        "CREATE VIEW v_bad_slot AS SELECT t.a FROM t LEFT JOIN child ON t.id = t.id",
        "CREATE VIEW v_bad_proj AS SELECT a FROM t",
        "CREATE VIEW v_bad_alias AS SELECT t.a extra FROM t",
        "CREATE VIEW v_missing_dot AS SELECT t.a FROM t LEFT JOIN child ON t_id = child.parent_id",
    ];
    for vddl in opaque_view_ddls {
        let vd = make_sqlite_schema_db(
            &[
                (
                    1,
                    "table",
                    "t",
                    "t",
                    2,
                    Some("CREATE TABLE t(id INT, a TEXT, b TEXT)"),
                ),
                (
                    2,
                    "table",
                    "child",
                    "child",
                    2,
                    Some("CREATE TABLE child(parent_id INT)"),
                ),
                (3, "view", "v", "v", 0, Some(vddl)),
            ],
            1,
        );
        let vdb = SqliteDb::open_bytes(&vd).expect("open opaque view");
        assert!(vdb.schema().view("v").is_some());
        assert!(matches!(vdb.scan("v"), Err(SqliteError::TableNotFound(_))));
    }

    // 3. Rich valid DDL (comments, escaped quotes, ASC/DESC, COLLATE BINARY, inline UNIQUE, table UNIQUE,
    // STRICT, dangling index on missing table, valid LEFT OUTER JOIN + 1-to-many)
    let ps = 4096_usize;
    let mut d = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "t",
                "t",
                2,
                Some(
                    "CREATE TABLE t(id INTEGER PRIMARY KEY ASC, a VARCHAR(10) COLLATE BINARY DEFAULT 'x''y', b TEXT UNIQUE, c INT COLLATE UNKNOWN, PRIMARY KEY (id ASC), UNIQUE(a ASC, b DESC)) STRICT",
                ),
            ),
            (
                2,
                "table",
                "child",
                "child",
                3,
                Some("CREATE TABLE child(parent_id INT, label TEXT)"),
            ),
            (
                3,
                "index",
                "idx_t_a",
                "t",
                4,
                Some("CREATE INDEX idx_t_a ON t(a ASC, b COLLATE BINARY)"),
            ),
            (
                4,
                "index",
                "idx_missing_tbl",
                "no_such_tbl",
                4,
                Some("CREATE INDEX idx_missing_tbl ON no_such_tbl(x)"),
            ),
            (
                5,
                "index",
                "idx_missing_col",
                "t",
                4,
                Some("CREATE INDEX idx_missing_col ON t(missing_col)"),
            ),
            (
                6,
                "index",
                "idx_empty_col",
                "t",
                4,
                Some("CREATE INDEX idx_empty_col ON t('lit')"),
            ),
            // Valid LEFT OUTER JOIN without aliases and flipped ON condition (`child.parent_id = t.id`)
            (
                7,
                "view",
                "v_good",
                "v_good",
                0,
                Some(
                    "CREATE VIEW v_good AS SELECT t.id, t.a, child.label FROM t LEFT OUTER JOIN child ON child.parent_id = t.id",
                ),
            ),
        ],
        3, // pages 2, 3, 4
        ps,
    );

    // Page 2 (t): 2 rows, one with fewer record columns (simulating ALTER TABLE ADD COLUMN)
    let p2 = ps;
    d[p2] = 0x0D;
    let rec_t1 = encode_text_record(&["", "aa", "b1"]); // missing trailing `c` column (3 cols vs 4)!
    let rec_t2 = encode_text_record(&["", "aa", "b2", "99"]);
    let mut cell1 = encode_varint(u64::try_from(rec_t1.len()).expect("len"));
    cell1.push(1);
    cell1.extend_from_slice(&rec_t1);
    let mut cell2 = encode_varint(u64::try_from(rec_t2.len()).expect("len"));
    cell2.push(2);
    cell2.extend_from_slice(&rec_t2);
    let off1 = ps - cell1.len();
    let off2 = off1 - cell2.len();
    d[p2 + off1..p2 + ps].copy_from_slice(&cell1);
    d[p2 + off2..p2 + off1].copy_from_slice(&cell2);
    write_be_u16(&mut d[p2..], 3, 2);
    write_be_u16(&mut d[p2..], 5, u16::try_from(off2).expect("cs"));
    write_be_u16(&mut d[p2..], 8, u16::try_from(off1).expect("p0"));
    write_be_u16(&mut d[p2..], 10, u16::try_from(off2).expect("p1"));

    // Page 3 (child): 2 matching rows for parent_id=1 (1-to-many left join!)
    let p3 = ps * 2;
    d[p3] = 0x0D;
    let make_child = |lbl: &str| -> Vec<u8> {
        let st = u64::try_from(lbl.len() * 2 + 13).expect("st");
        let mut r = vec![3, 9, u8::try_from(st).expect("st")]; // Integer(1), Text(lbl)
        r.extend_from_slice(lbl.as_bytes());
        r
    };
    let c1 = make_child("c1");
    let c2 = make_child("c2");
    let mut cc1 = encode_varint(u64::try_from(c1.len()).expect("len"));
    cc1.push(1);
    cc1.extend_from_slice(&c1);
    let mut cc2 = encode_varint(u64::try_from(c2.len()).expect("len"));
    cc2.push(2);
    cc2.extend_from_slice(&c2);
    let coff1 = ps - cc1.len();
    let coff2 = coff1 - cc2.len();
    d[p3 + coff1..p3 + ps].copy_from_slice(&cc1);
    d[p3 + coff2..p3 + coff1].copy_from_slice(&cc2);
    write_be_u16(&mut d[p3..], 3, 2);
    write_be_u16(&mut d[p3..], 5, u16::try_from(coff2).expect("cs"));
    write_be_u16(&mut d[p3..], 8, u16::try_from(coff1).expect("p0"));
    write_be_u16(&mut d[p3..], 10, u16::try_from(coff2).expect("p1"));

    // Page 4 (idx_t_a): entries with [a, b, rowid=1], [a, b, rowid=999 (missing)], [a, b, "not_int"]
    let p4 = ps * 3;
    d[p4] = 0x0A;
    let make_idx_entry = |a: &str, b: &str, rid_bytes: &[u8], rid_st: u8| -> Vec<u8> {
        let mut r = vec![
            4,
            u8::try_from(a.len() * 2 + 13).expect("st"),
            u8::try_from(b.len() * 2 + 13).expect("st"),
            rid_st,
        ];
        r.extend_from_slice(a.as_bytes());
        r.extend_from_slice(b.as_bytes());
        r.extend_from_slice(rid_bytes);
        r
    };
    let ie1 = make_idx_entry("aa", "b1", &[1], 1);
    let ie2 = make_idx_entry("aa", "b2", &999_i16.to_be_bytes(), 2);
    let ie3 = make_idx_entry("zz", "b3", b"x", 15);
    let mut cur4 = ps;
    let mut ptrs4 = Vec::new();
    for ie in [ie1, ie2, ie3] {
        let mut cell = encode_varint(u64::try_from(ie.len()).expect("len"));
        cell.extend_from_slice(&ie);
        cur4 -= cell.len();
        d[p4 + cur4..p4 + cur4 + cell.len()].copy_from_slice(&cell);
        ptrs4.push(u16::try_from(cur4).expect("ptr"));
    }
    write_be_u16(&mut d[p4..], 3, 3);
    write_be_u16(&mut d[p4..], 5, u16::try_from(cur4).expect("cs"));
    for (i, ptr) in ptrs4.into_iter().enumerate() {
        write_be_u16(&mut d[p4..], 8 + i * 2, ptr);
    }

    let db = SqliteDb::open_bytes_with_cache(&d, 16).expect("open");
    assert!(db.table("t").is_ok());
    assert!(matches!(
        db.table("missing"),
        Err(SqliteError::TableNotFound(_))
    ));
    assert_eq!(
        db.columns("v_good").expect("view cols"),
        vec!["id", "a", "label"]
    );

    // 1-to-many view + post-filter + order_by + limit + errors
    let v_all = db.scan("v_good").expect("scan v_good");
    assert_eq!(v_all.len(), 3); // id=1 matches 2 child rows, id=2 matches 0 (NULL)
    let v_post = db
        .query(
            &Query::new("v_good")
                .eq("label", "c2")
                .order_by("id", SortOrder::Asc)
                .limit(1),
        )
        .expect("post filter on view");
    assert_eq!(v_post.len(), 1);
    let v_lim = db
        .query(&Query::new("v_good").limit(2))
        .expect("early limit on view");
    assert_eq!(v_lim.len(), 2);
    assert!(
        db.query(&Query::new("v_good").eq("label", Value::Null))
            .expect("impossible post filter")
            .is_empty()
    );
    assert!(matches!(
        db.query(&Query::new("v_good").eq("missing", 1)),
        Err(SqliteError::ColumnNotFound { .. })
    ));
    assert!(matches!(
        db.query(&Query::new("v_good").order_by("missing", SortOrder::Asc)),
        Err(SqliteError::ColumnNotFound { .. })
    ));

    // Index search variants: Gt, Between, upper-bounded-only Lt, missing rowid, corrupt rowid
    let gt_rows = db
        .query(&Query::new("t").gt("a", "a").lt("a", "b"))
        .expect("idx gt");
    assert_eq!(gt_rows.len(), 1);
    let lt_rows = db
        .query(&Query::new("t").lt("a", "b"))
        .expect("idx upper only");
    assert_eq!(lt_rows.len(), 1);
    let btw_rows = db
        .query(&Query::new("t").between("a", "aa", "aa"))
        .expect("idx between");
    assert_eq!(btw_rows.len(), 1);
    assert!(matches!(
        db.query(&Query::new("t").eq("a", "zz")),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Multi-column ORDER BY with ties + missing column error + Rowid equality via `rowid` name
    let sorted = db
        .query(
            &Query::new("t")
                .order_by("a", SortOrder::Asc)
                .order_by("a", SortOrder::Desc),
        )
        .expect("multi order tie");
    assert_eq!(sorted.len(), 2);
    assert!(matches!(
        db.query(&Query::new("t").order_by("missing", SortOrder::Asc)),
        Err(SqliteError::ColumnNotFound { .. })
    ));
    assert_eq!(
        db.query(&Query::new("t").eq("rowid", 1))
            .expect("rowid")
            .len(),
        1
    );
}

#[test]
fn remaining_record_schema_query_and_btree_branches() {
    // 1. All record.rs truncation branches & cmp_values edge arms
    assert_eq!(
        cmp_values(
            &Value::Null,
            &Value::Null,
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Equal
    );
    assert_eq!(
        cmp_values(
            &Value::Blob(vec![1]),
            &Value::Blob(vec![2]),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Integer(5),
            &Value::Real(10.0),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Integer(10),
            &Value::Real(5.0),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Greater
    );

    // Truncated header varint inside serial type loop, plus truncated bodies for serial types 1..7, 12, 13
    assert!(matches!(
        decode_record(&[2, 0x81], TextEncoding::Utf8),
        Err(SqliteError::CorruptVarint)
    ));
    for st in [1_u8, 2, 3, 4, 5, 7, 14, 15] {
        assert!(
            matches!(
                decode_record(&[2, st], TextEncoding::Utf8),
                Err(SqliteError::CorruptRecord(_))
            ),
            "expected truncation error for serial type {st}"
        );
    }

    // 2. Schema & DDL remaining branches (trailing comma, empty CONSTRAINT, PRIMARY KEY DESC,
    // trailing COLLATE, unknown index token, sql=NULL table/view, out-of-range autoindex, view rejection branches)
    let edge_views = [
        "CREATE VIEW v1 SELECT t.a FROM t",              // missing AS
        "CREATE VIEW v2 AS VALUES (1)",                  // not SELECT
        "CREATE VIEW v3 AS SELECT t.a",                  // missing FROM
        "CREATE VIEW v4 AS SELECT t.a FROM missing_tbl", // unknown base table
        "CREATE VIEW v5 AS SELECT t.a FROM t LEFT JOIN missing_tbl ON t.a = missing_tbl.a",
        "CREATE VIEW v6 AS SELECT t.a FROM t LEFT JOIN child c WHERE c.p = t.id", // missing ON
        "CREATE VIEW v7 AS SELECT t.a FROM t LEFT JOIN child c ON missing_alias.p = t.id",
        "CREATE VIEW v8 AS SELECT t.a FROM t LEFT JOIN child c ON t.missing = c.p",
        "CREATE VIEW v9 AS SELECT t.a FROM t LEFT JOIN child c ON t.id = c.missing",
        "CREATE VIEW v10 AS SELECT missing_alias.a FROM t",
        "CREATE VIEW v11 AS SELECT t.missing_col FROM t",
        "CREATE VIEW v12 AS SELECT t.a BAD_KW x FROM t",
    ];
    for vddl in edge_views {
        let vd = make_sqlite_schema_db(
            &[
                (
                    1,
                    "table",
                    "t",
                    "t",
                    2,
                    Some("CREATE TABLE t(id INT, a TEXT)"),
                ),
                (
                    2,
                    "table",
                    "child",
                    "child",
                    2,
                    Some("CREATE TABLE child(p INT)"),
                ),
                (3, "view", "v", "v", 0, Some(vddl)),
            ],
            1,
        );
        let vdb = SqliteDb::open_bytes(&vd).expect("open fallback view");
        assert!(vdb.schema().view("v").is_some());
    }

    let misc_ddl = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "desc_t",
                "desc_t",
                2,
                Some(
                    "CREATE TABLE desc_t(id INTEGER PRIMARY KEY DESC, a TEXT COLLATE, , CONSTRAINT c_only)",
                ),
            ),
            (
                2,
                "index",
                "idx_desc_extra",
                "desc_t",
                3,
                Some("CREATE INDEX idx_desc_extra ON desc_t(a EXTRA)"),
            ),
            (3, "index", "sqlite_autoindex_desc_t_99", "desc_t", 3, None),
            (4, "table", "null_sql_t", "null_sql_t", 2, None),
            (5, "view", "null_sql_v", "null_sql_v", 0, None),
            (
                6,
                "table",
                "wr_sec",
                "wr_sec",
                4,
                Some(
                    "CREATE TABLE wr_sec(a TEXT, b TEXT, c TEXT, PRIMARY KEY(a, b)) WITHOUT ROWID",
                ),
            ),
            (
                7,
                "index",
                "wr_sec_c_idx",
                "wr_sec",
                5,
                Some("CREATE INDEX wr_sec_c_idx ON wr_sec(c)"),
            ),
        ],
        4,
        4096,
    );
    let mut md = misc_ddl;
    // Page 2 (desc_t): empty
    md[4096] = 0x0D;
    write_be_u16(&mut md[4096..], 5, 4096);
    // Page 3 (idx_desc_extra): empty
    md[4096 * 2] = 0x0A;
    write_be_u16(&mut md[4096 * 2..], 5, 4096);
    // Page 4 (wr_sec): empty
    md[4096 * 3] = 0x0A;
    write_be_u16(&mut md[4096 * 3..], 5, 4096);
    // Page 5 (wr_sec_c_idx): malformed short entry ["x"] missing trailing PK columns `a, b`!
    let p5 = 4096 * 4;
    md[p5] = 0x0A;
    let short_idx = encode_text_record(&["x"]);
    let mut cell5 = encode_varint(u64::try_from(short_idx.len()).expect("len"));
    cell5.extend_from_slice(&short_idx);
    let off5 = 4096 - cell5.len();
    md[p5 + off5..p5 + 4096].copy_from_slice(&cell5);
    write_be_u16(&mut md[p5..], 3, 1);
    write_be_u16(&mut md[p5..], 5, u16::try_from(off5).expect("cs"));
    write_be_u16(&mut md[p5..], 8, u16::try_from(off5).expect("ptr"));

    let mdb = SqliteDb::open_bytes(&md).expect("open misc ddl");
    // Missing trailing PK column in WITHOUT ROWID secondary index
    assert!(matches!(
        mdb.query(&Query::new("wr_sec").eq("c", "x")),
        Err(SqliteError::CorruptPage { .. })
    ));
    // `ge` lower-only range + `_ => {}` mixed predicate in find_range_for_col & extract_rowid_range
    assert!(
        mdb.query(&Query::new("wr_sec").ge("a", "a").is_not_null("a"))
            .expect("wr ge + is_not_null")
            .is_empty()
    );
    assert!(
        mdb.query(&Query::new("desc_t").gt("rowid", 0).is_not_null("rowid"))
            .expect("rowid gt + is_not_null")
            .is_empty()
    );
    assert!(
        mdb.query(&Query::new("desc_t").eq("rowid", 999))
            .expect("missing rowid query")
            .is_empty()
    );

    // btree entry_after_upper when entry.len() <= eq_prefix.len() (1-col entry queried with 1-col eq + range)
    let pager = mdb.pager();
    let spec_short_range = IndexSearchSpec {
        eq_prefix: &[Value::Text("x".into())],
        lower: Bound::Unbounded,
        upper: Bound::Included(&Value::Text("z".into())),
        collations: &[],
        orders: &[],
    };
    let mut cnt = 0;
    search_index(pager, 5, &spec_short_range, |_| {
        cnt += 1;
        Ok(true)
    })
    .expect("short entry range");
    assert_eq!(cnt, 1);
}

#[test]
fn error_propagation_and_remaining_regions_coverage() {
    // varint.rs: decode_varint_i64 error propagation
    assert_eq!(decode_varint_i64(&[]), Err(SqliteError::CorruptVarint));

    // pager.rs: open_file header parse failure & page_count failure
    let dir = std::env::temp_dir().join("sqlite3-readonly-rs-tests");
    fs::create_dir_all(&dir).expect("mkdir");
    let bad_file = dir.join(format!("bad-hdr-{}.db", std::process::id()));
    fs::write(&bad_file, vec![0_u8; 200]).expect("write bad magic");
    assert_eq!(
        Pager::open_file(&bad_file, 2).err(),
        Some(SqliteError::InvalidMagic)
    );
    let mut trunc_1p = build_valid_header_page(4096);
    trunc_1p.truncate(512);
    fs::write(&bad_file, &trunc_1p).expect("write trunc 1p");
    assert!(matches!(
        Pager::open_file(&bad_file, 2),
        Err(SqliteError::InvalidHeader(_))
    ));
    let _ = fs::remove_file(&bad_file);

    // query.rs: Row typed helpers on missing col, get_by_rowid/pk/explain errors
    let db_base = make_sqlite_schema_db(
        &[
            (
                1,
                "table",
                "t",
                "t",
                2,
                Some("CREATE TABLE t(id INTEGER PRIMARY KEY, a TEXT)"),
            ),
            (
                2,
                "view",
                "v",
                "v",
                0,
                Some("CREATE VIEW v AS SELECT t.id, t.a FROM t"),
            ),
        ],
        1,
    );
    let mut db_b = db_base.clone();
    db_b[512] = 0x0D;
    write_be_u16(&mut db_b[512..], 5, 512);
    let db = SqliteDb::open_bytes(&db_b).expect("open");
    assert!(matches!(
        db.get_by_rowid("missing", 1),
        Err(SqliteError::TableNotFound(_))
    ));
    assert!(matches!(
        db.get_by_pk("missing", &[]),
        Err(SqliteError::TableNotFound(_))
    ));
    assert!(matches!(
        db.explain(&Query::new("v").eq("missing", 1)),
        Err(SqliteError::ColumnNotFound { .. })
    ));

    // Row::get_str/i64/f64 missing column propagation
    let mut one_row = db_b.clone();
    let rrec = encode_text_record(&["", "hi"]);
    let mut cell = vec![u8::try_from(rrec.len()).expect("len"), 1];
    cell.extend_from_slice(&rrec);
    let off = 512 - cell.len();
    one_row[512 + off..1024].copy_from_slice(&cell);
    write_be_u16(&mut one_row[512..], 3, 1);
    write_be_u16(&mut one_row[512..], 5, u16::try_from(off).expect("off"));
    write_be_u16(&mut one_row[512..], 8, u16::try_from(off).expect("off"));
    let db1 = SqliteDb::open_bytes(&one_row).expect("open 1");
    let row = db1.get_by_rowid("t", 1).expect("ok").expect("row");
    assert!(matches!(
        row.get_str("nope"),
        Err(SqliteError::ColumnNotFound { .. })
    ));
    assert!(matches!(
        row.get_i64("nope"),
        Err(SqliteError::ColumnNotFound { .. })
    ));
    assert!(matches!(
        row.get_f64("nope"),
        Err(SqliteError::ColumnNotFound { .. })
    ));

    // btree.rs & query.rs error propagation across scan_table, lookup_rowid, range_rowid, scan_index, search_index, read_payload
    let mut bad_p2 = make_sqlite_schema_db(
        &[
            (
                1,
                "table",
                "t",
                "t",
                99,
                Some("CREATE TABLE t(id INTEGER PRIMARY KEY, a TEXT)"),
            ),
            (
                2,
                "table",
                "wr",
                "wr",
                99,
                Some("CREATE TABLE wr(k TEXT PRIMARY KEY) WITHOUT ROWID"),
            ),
            (3, "index", "idx", "t", 99, Some("CREATE INDEX idx ON t(a)")),
        ],
        1,
    );
    let db_oob = SqliteDb::open_bytes(&bad_p2).expect("open");
    assert!(matches!(
        db_oob.get_by_rowid("t", 1),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        db_oob.scan("t"),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        db_oob.scan("wr"),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        db_oob.query(&Query::new("t").gt("id", 0)),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        db_oob.query(&Query::new("t").eq("a", "x")),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        db_oob.query(&Query::new("wr").eq("k", "x")),
        Err(SqliteError::PageOutOfBounds { .. })
    ));

    // Overflow OOB page number (`next_pg = 99`)
    bad_p2[512] = 0x0D;
    let local_len = compute_local_payload_len(600, 512, true);
    let mut ov_cell = encode_varint(600);
    ov_cell.push(1);
    ov_cell.extend(core::iter::repeat_n(0x41, local_len));
    ov_cell.extend_from_slice(&99_u32.to_be_bytes());
    let ov_off = 512 - ov_cell.len();
    bad_p2[512 + ov_off..1024].copy_from_slice(&ov_cell);
    write_be_u16(&mut bad_p2[512..], 3, 1);
    write_be_u16(&mut bad_p2[512..], 5, u16::try_from(ov_off).expect("off"));
    write_be_u16(&mut bad_p2[512..], 8, u16::try_from(ov_off).expect("off"));
    let p_ov_oob = Pager::open_bytes(&bad_p2, 0).expect("pager");
    assert!(matches!(
        scan_table(&p_ov_oob, 2, |_, _| Ok(true)),
        Err(SqliteError::PageOutOfBounds { page: 99, .. })
    ));

    // Corrupt cell/record inside lookup_rowid, range_rowid, scan_index, search_index + visitor Err
    let mut bad_cells = vec![0_u8; 512 * 5];
    bad_cells[..512].copy_from_slice(&build_valid_header_page(512));
    write_be_u32(&mut bad_cells, 28, 5);
    // Page 2: interior table with bad child ptr / bad varint
    bad_cells[512] = 0x05;
    write_be_u16(&mut bad_cells, 512 + 3, 1);
    write_be_u16(&mut bad_cells, 512 + 5, 505);
    write_be_u32(&mut bad_cells, 512 + 8, 99);
    write_be_u16(&mut bad_cells, 512 + 12, 505);
    write_be_u32(&mut bad_cells, 512 + 505, 3);
    bad_cells[512 + 509] = 0x80; // truncated varint at 509? wait 510,511 are 0, so make off=511? No, off=507 so cell len=5 and last byte is 0x80? Make 511-byte:
    // Actually cell_len must be >= 5: 4B child + varint at 509..512 (3 bytes of 0x80)!
    bad_cells[512 + 509..512 + 512].fill(0x80);
    let p_bc = Pager::open_bytes(&bad_cells, 0).expect("pager");
    assert!(matches!(
        lookup_rowid(&p_bc, 2, 1),
        Err(SqliteError::CorruptVarint)
    ));
    assert!(matches!(
        range_rowid(&p_bc, 2, Bound::Included(1), Bound::Included(5), |_, _| Ok(
            true
        )),
        Err(SqliteError::CorruptVarint)
    ));

    // Page 3: leaf table with bad record + truncated varint cell for lookup_rowid/range_rowid
    let p3 = 512 * 2;
    bad_cells[p3] = 0x0D;
    write_be_u16(&mut bad_cells[p3..], 3, 1);
    write_be_u16(&mut bad_cells[p3..], 5, 508);
    write_be_u16(&mut bad_cells[p3..], 8, 508);
    bad_cells[p3 + 508] = 2; // payload_size=2
    bad_cells[p3 + 509] = 5; // rowid=5
    bad_cells[p3 + 510] = 2; // hdr_len=2
    bad_cells[p3 + 511] = 10; // serial type 10 -> CorruptRecord!
    let p_br = Pager::open_bytes(&bad_cells, 0).expect("pager");
    assert!(matches!(
        lookup_rowid(&p_br, 3, 5),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        range_rowid(&p_br, 3, Bound::Included(5), Bound::Included(5), |_, _| Ok(
            true
        )),
        Err(SqliteError::CorruptRecord(_))
    ));
    // Valid leaf row with visitor returning Err
    bad_cells[p3 + 511] = 0; // NULL
    let p_ok_r = Pager::open_bytes(&bad_cells, 0).expect("pager");
    assert!(matches!(
        scan_table(&p_ok_r, 3, |_, _| Err(SqliteError::InvalidQuery(
            "stop".into()
        ))),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        range_rowid(
            &p_ok_r,
            3,
            Bound::Included(1),
            Bound::Included(9),
            |_, _| Err(SqliteError::InvalidQuery("stop".into()))
        ),
        Err(SqliteError::InvalidQuery(_))
    ));

    // Page 4: leaf index with bad cell pointer & bad varint & visitor Err
    let p4 = 512 * 3;
    bad_cells[p4] = 0x0A;
    write_be_u16(&mut bad_cells[p4..], 3, 1);
    write_be_u16(&mut bad_cells[p4..], 5, 509);
    write_be_u16(&mut bad_cells[p4..], 8, 509);
    bad_cells[p4 + 509] = 2; // payload=2
    bad_cells[p4 + 510] = 2;
    bad_cells[p4 + 511] = 8; // [Integer(0)]
    let p_ok_i = Pager::open_bytes(&bad_cells, 0).expect("pager");
    assert!(matches!(
        scan_index(&p_ok_i, 4, |_| Err(SqliteError::InvalidQuery(
            "stop".into()
        ))),
        Err(SqliteError::InvalidQuery(_))
    ));
    let spec_zero = IndexSearchSpec {
        eq_prefix: &[Value::Integer(0)],
        lower: Bound::Unbounded,
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    assert!(matches!(
        search_index(&p_ok_i, 4, &spec_zero, |_| Err(SqliteError::InvalidQuery(
            "stop".into()
        ))),
        Err(SqliteError::InvalidQuery(_))
    ));
    // Corrupt index record
    bad_cells[p4 + 511] = 10;
    let p_bad_irec = Pager::open_bytes(&bad_cells, 0).expect("pager");
    assert!(matches!(
        scan_index(&p_bad_irec, 4, |_| Ok(true)),
        Err(SqliteError::CorruptRecord(_))
    ));
    assert!(matches!(
        search_index(&p_bad_irec, 4, &spec_zero, |_| Ok(true)),
        Err(SqliteError::CorruptRecord(_))
    ));

    // schema.rs remaining edge tokens & view syntax guards
    let extra_views = [
        "CREATE VIEW v AS",
        "CREATE VIEW v AS SELECT",
        "CREATE VIEW v AS SELECT t.a FROM",
        "CREATE VIEW v AS SELECT t.a FROM 'lit'",
        "CREATE VIEW v AS SELECT t.a FROM t 'lit'",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN child 'lit'",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN child ON 'lit'",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN child ON t.id = 'lit'",
        "CREATE VIEW v AS SELECT 'lit'.a FROM t",
        "CREATE VIEW v AS SELECT t.'lit' FROM t",
        "CREATE VIEW v AS SELECT t.a AS 'lit' FROM t",
        "CREATE TABLE unclosed_blk /* comment",
    ];
    for (idx, ddl) in extra_views.iter().enumerate() {
        let typ = if idx + 1 == extra_views.len() {
            "table"
        } else {
            "view"
        };
        let d = make_sqlite_schema_db(
            &[
                (
                    1,
                    "table",
                    "t",
                    "t",
                    2,
                    Some("CREATE TABLE t(id INT, a TEXT)"),
                ),
                (
                    2,
                    "table",
                    "child",
                    "child",
                    2,
                    Some("CREATE TABLE child(id INT)"),
                ),
                (3, typ, "v_extra", "v_extra", 2, Some(ddl)),
            ],
            1,
        );
        if typ == "table" {
            assert!(matches!(
                SqliteDb::open_bytes(&d),
                Err(SqliteError::CorruptSchema(_))
            ));
        } else {
            let db_v = SqliteDb::open_bytes(&d).expect("open fallback view");
            assert!(db_v.schema().view("v_extra").is_some());
        }
    }

    // autoindex non-numeric suffix & reorder_without_rowid_record with extra physical column
    let auto_d = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "u",
                "u",
                2,
                Some("CREATE TABLE u(a TEXT, PRIMARY KEY(a ASC))"),
            ),
            (2, "index", "sqlite_autoindex_u_bad", "u", 2, None),
            (
                3,
                "table",
                "wr2",
                "wr2",
                3,
                Some("CREATE TABLE wr2(a TEXT PRIMARY KEY) WITHOUT ROWID"),
            ),
        ],
        2,
        4096,
    );
    let mut ad = auto_d;
    ad[4096] = 0x0D;
    write_be_u16(&mut ad[4096..], 5, 4096);
    ad[4096 * 2] = 0x0A;
    // wr2 physical record with 2 columns (extra column beyond schema length)
    let r2 = encode_text_record(&["k1", "extra"]);
    let mut c2 = encode_varint(u64::try_from(r2.len()).expect("len"));
    c2.extend_from_slice(&r2);
    let off2 = 4096 - c2.len();
    ad[4096 * 2 + off2..4096 * 3].copy_from_slice(&c2);
    write_be_u16(&mut ad[4096 * 2..], 3, 1);
    write_be_u16(&mut ad[4096 * 2..], 5, u16::try_from(off2).expect("off"));
    write_be_u16(&mut ad[4096 * 2..], 8, u16::try_from(off2).expect("off"));
    let adb = SqliteDb::open_bytes(&ad).expect("open");
    assert_eq!(adb.scan("wr2").expect("scan wr2").len(), 1);
}

#[test]
fn push_region_coverage_past_99_percent() {
    // 1. query.rs: open_with_cache error, open_bytes_with_cache error, explain/get_by_pk/RowidLookup/JoinView error propagation
    let dir = std::env::temp_dir().join("sqlite3-readonly-rs-tests");
    fs::create_dir_all(&dir).expect("mkdir");
    let bad_schema_path = dir.join(format!("bad-schema-{}.db", std::process::id()));
    let mut bad_p1 = build_valid_header_page(512);
    bad_p1[100] = 0x02; // corrupt page 1 type
    fs::write(&bad_schema_path, &bad_p1).expect("write");
    assert!(matches!(
        SqliteDb::open_with_cache(&bad_schema_path, 4),
        Err(SqliteError::CorruptPage { .. })
    ));
    let _ = fs::remove_file(&bad_schema_path);

    assert!(matches!(
        SqliteDb::open_bytes_with_cache(&[0_u8; 10], 4),
        Err(SqliteError::InvalidHeader(_))
    ));

    let mut oob_db = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "t",
                "t",
                99,
                Some("CREATE TABLE t(id INTEGER PRIMARY KEY, a TEXT)"),
            ),
            (
                2,
                "table",
                "ok_base",
                "ok_base",
                2,
                Some("CREATE TABLE ok_base(id INT, ref_id INT)"),
            ),
            (
                3,
                "index",
                "ok_idx",
                "t",
                3,
                Some("CREATE INDEX ok_idx ON t(a)"),
            ),
            (
                4,
                "view",
                "v_bad_base",
                "v_bad_base",
                0,
                Some("CREATE VIEW v_bad_base AS SELECT t.id, t.a FROM t"),
            ),
            (
                5,
                "view",
                "v_bad_join",
                "v_bad_join",
                0,
                Some(
                    "CREATE VIEW v_bad_join AS SELECT ok_base.id, t.a FROM ok_base LEFT JOIN t ON ok_base.ref_id = t.id",
                ),
            ),
        ],
        2,
        4096,
    );
    // Page 2 (ok_base): 1 row [1, 1]
    let p2 = 4096;
    oob_db[p2] = 0x0D;
    let rec_b = vec![3_u8, 9, 9];
    let mut cell_b = vec![3, 1];
    cell_b.extend_from_slice(&rec_b);
    let off_b = 4096 - cell_b.len();
    oob_db[p2 + off_b..4096 * 2].copy_from_slice(&cell_b);
    write_be_u16(&mut oob_db[p2..], 3, 1);
    write_be_u16(&mut oob_db[p2..], 5, u16::try_from(off_b).expect("off"));
    write_be_u16(&mut oob_db[p2..], 8, u16::try_from(off_b).expect("off"));

    // Page 3 (ok_idx on t): entry ["x", rowid=1] pointing to OOB table `t` (rootpage 99)
    let p3 = 4096 * 2;
    oob_db[p3] = 0x0A;
    let rec_ix = vec![3_u8, 15, 9, b'x'];
    let mut cell_ix = vec![4];
    cell_ix.extend_from_slice(&rec_ix);
    let off_ix = 4096 - cell_ix.len();
    oob_db[p3 + off_ix..4096 * 3].copy_from_slice(&cell_ix);
    write_be_u16(&mut oob_db[p3..], 3, 1);
    write_be_u16(&mut oob_db[p3..], 5, u16::try_from(off_ix).expect("off"));
    write_be_u16(&mut oob_db[p3..], 8, u16::try_from(off_ix).expect("off"));

    let qdb = SqliteDb::open_bytes(&oob_db).expect("open oob_db");
    assert!(matches!(
        qdb.get_by_pk("t", &[Value::Integer(1)]),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        qdb.query(&Query::new("t").eq("id", 1)),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        qdb.query(&Query::new("t").eq("a", "x")),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        qdb.explain(&Query::new("t").eq("missing", 1)),
        Err(SqliteError::ColumnNotFound { .. })
    ));
    assert!(matches!(
        qdb.scan("v_bad_base"),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        qdb.scan("v_bad_join"),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    assert!(matches!(
        qdb.query(&Query::new("v_bad_join").eq("a", "x")),
        Err(SqliteError::PageOutOfBounds { .. })
    ));

    // 2. btree.rs: cell_offset / varint / payload truncation across interior table, leaf table, interior index, leaf index
    let mut bdb = vec![0_u8; 512 * 5];
    bdb[..512].copy_from_slice(&build_valid_header_page(512));
    write_be_u32(&mut bdb, 28, 5);

    // Page 2: interior table with cell ptr = 1 (OOB < ptr_end)
    bdb[512] = 0x05;
    write_be_u16(&mut bdb[512..], 3, 1);
    write_be_u16(&mut bdb[512..], 5, 500);
    write_be_u16(&mut bdb[512..], 12, 1);
    let p_it = Pager::open_bytes(&bdb, 0).expect("pager");
    assert!(matches!(
        lookup_rowid(&p_it, 2, 1),
        Err(SqliteError::CorruptPage { .. })
    ));
    assert!(matches!(
        range_rowid(&p_it, 2, Bound::Included(1), Bound::Included(5), |_, _| Ok(
            true
        )),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Page 3: leaf table with truncated payload varint (0x80 at 511), then truncated rowid varint
    let p3b = 512 * 2;
    bdb[p3b] = 0x0D;
    write_be_u16(&mut bdb[p3b..], 3, 1);
    write_be_u16(&mut bdb[p3b..], 5, 511);
    write_be_u16(&mut bdb[p3b..], 8, 511);
    bdb[p3b + 511] = 0x80;
    let p_lt1 = Pager::open_bytes(&bdb, 0).expect("pager");
    assert!(matches!(
        lookup_rowid(&p_lt1, 3, 1),
        Err(SqliteError::CorruptVarint)
    ));
    assert!(matches!(
        range_rowid(
            &p_lt1,
            3,
            Bound::Included(1),
            Bound::Included(5),
            |_, _| Ok(true)
        ),
        Err(SqliteError::CorruptVarint)
    ));
    write_be_u16(&mut bdb[p3b..], 5, 510);
    write_be_u16(&mut bdb[p3b..], 8, 510);
    bdb[p3b + 510] = 2; // payload_size=2
    bdb[p3b + 511] = 0x80; // truncated rowid varint
    let p_lt2 = Pager::open_bytes(&bdb, 0).expect("pager");
    assert!(matches!(
        lookup_rowid(&p_lt2, 3, 1),
        Err(SqliteError::CorruptVarint)
    ));

    // Page 4: leaf index with bad ptr, truncated varint, truncated inline payload
    let p4b = 512 * 3;
    bdb[p4b] = 0x0A;
    write_be_u16(&mut bdb[p4b..], 3, 1);
    write_be_u16(&mut bdb[p4b..], 5, 500);
    write_be_u16(&mut bdb[p4b..], 8, 1); // bad ptr
    let p_li1 = Pager::open_bytes(&bdb, 0).expect("pager");
    assert!(matches!(
        scan_index(&p_li1, 4, |_| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    write_be_u16(&mut bdb[p4b..], 5, 511);
    write_be_u16(&mut bdb[p4b..], 8, 511);
    bdb[p4b + 511] = 0x80; // truncated payload varint
    let p_li2 = Pager::open_bytes(&bdb, 0).expect("pager");
    assert!(matches!(
        scan_index(&p_li2, 4, |_| Ok(true)),
        Err(SqliteError::CorruptVarint)
    ));

    write_be_u16(&mut bdb[p4b..], 5, 510);
    write_be_u16(&mut bdb[p4b..], 8, 510);
    bdb[p4b + 510] = 50; // payload=50 > rest.len()=1
    let p_li3 = Pager::open_bytes(&bdb, 0).expect("pager");
    assert!(matches!(
        scan_index(&p_li3, 4, |_| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Page 5: interior index -> empty leaf 4 (fix leaf 4 first) for interior visit Err
    bdb[p4b..p4b + 512].fill(0);
    bdb[p4b] = 0x0A;
    write_be_u16(&mut bdb[p4b..], 5, 512);
    let p5b = 512 * 4;
    bdb[p5b] = 0x02;
    let rec_m = encode_text_record(&["mm"]);
    let mut c5 = Vec::new();
    c5.extend_from_slice(&4_u32.to_be_bytes());
    c5.push(u8::try_from(rec_m.len()).expect("len"));
    c5.extend_from_slice(&rec_m);
    let off5 = 512 - c5.len();
    bdb[p5b + off5..512 * 5].copy_from_slice(&c5);
    write_be_u16(&mut bdb[p5b..], 3, 1);
    write_be_u16(&mut bdb[p5b..], 5, u16::try_from(off5).expect("off"));
    write_be_u32(&mut bdb[p5b..], 8, 4);
    write_be_u16(&mut bdb[p5b..], 12, u16::try_from(off5).expect("off"));
    let p_ii = Pager::open_bytes(&bdb, 0).expect("pager");
    assert!(matches!(
        scan_index(&p_ii, 5, |_| Err(SqliteError::InvalidQuery(
            "interior stop".into()
        ))),
        Err(SqliteError::InvalidQuery(_))
    ));
    let spec_m = IndexSearchSpec {
        eq_prefix: &[Value::Text("mm".into())],
        lower: Bound::Unbounded,
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    assert!(matches!(
        search_index(&p_ii, 5, &spec_m, |_| Err(SqliteError::InvalidQuery(
            "interior stop".into()
        ))),
        Err(SqliteError::InvalidQuery(_))
    ));

    // Unsorted leaf index hitting `Ordering::Less => return false` in entry_after_upper: ["aa", "bb", "aa"]
    let mut u_cur = 512_usize;
    let mut u_ptrs = Vec::new();
    for s in ["aa", "bb", "aa"] {
        let r = encode_text_record(&[s]);
        let mut c = vec![u8::try_from(r.len()).expect("len")];
        c.extend_from_slice(&r);
        u_cur -= c.len();
        bdb[p4b + u_cur..p4b + u_cur + c.len()].copy_from_slice(&c);
        u_ptrs.push(u16::try_from(u_cur).expect("off"));
    }
    write_be_u16(&mut bdb[p4b..], 3, 3);
    write_be_u16(&mut bdb[p4b..], 5, u16::try_from(u_cur).expect("cs"));
    write_be_u16(&mut bdb[p4b..], 8, u_ptrs[0]);
    write_be_u16(&mut bdb[p4b..], 10, u_ptrs[1]);
    write_be_u16(&mut bdb[p4b..], 12, u_ptrs[2]);
    let p_unsorted = Pager::open_bytes(&bdb, 0).expect("pager");
    let spec_bb = IndexSearchSpec {
        eq_prefix: &[Value::Text("bb".into())],
        lower: Bound::Unbounded,
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    let mut u_cnt = 0;
    search_index(&p_unsorted, 4, &spec_bb, |_| {
        u_cnt += 1;
        Ok(true)
    })
    .expect("unsorted");
    assert_eq!(u_cnt, 2);

    // 3. schema.rs remaining DDL & view `?` error cases
    let bad_uniq = make_sqlite_schema_db(
        &[(
            1,
            "table",
            "u",
            "u",
            2,
            Some("CREATE TABLE u(a INT, UNIQUE(missing_col))"),
        )],
        1,
    );
    assert!(matches!(
        SqliteDb::open_bytes(&bad_uniq),
        Err(SqliteError::CorruptSchema(_))
    ));

    let more_views = [
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN 'lit'",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN child c ON t.id = nope.id",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN child c ON",
        "CREATE VIEW v AS SELECT t.a FROM t LEFT JOIN child c ON t.",
    ];
    for vddl in more_views {
        let vd = make_sqlite_schema_db(
            &[
                (
                    1,
                    "table",
                    "t",
                    "t",
                    2,
                    Some("CREATE TABLE t(id INT, a TEXT)"),
                ),
                (
                    2,
                    "table",
                    "child",
                    "child",
                    2,
                    Some("CREATE TABLE child(id INT)"),
                ),
                (3, "view", "v", "v", 0, Some(vddl)),
            ],
            1,
        );
        let vdb = SqliteDb::open_bytes(&vd).expect("open fallback view");
        assert!(vdb.schema().view("v").is_some());
    }
}

#[test]
fn btree_depth_cap_page1_child_rejection_and_payload_guards() {
    // 1. SAFE-S2T01-005: payload_thresholds and compute_local_payload_len guards for usable_size < 480 & huge inputs
    for bad_usable in [0_usize, 4, 12, 35, 100, 195, 479] {
        assert_eq!(payload_thresholds(bad_usable, true), (0, 0));
        assert_eq!(payload_thresholds(bad_usable, false), (0, 0));
        assert_eq!(compute_local_payload_len(100, bad_usable, true), 0);
        assert_eq!(compute_local_payload_len(100, bad_usable, false), 0);
    }
    let _ = payload_thresholds(usize::MAX, true);
    let _ = payload_thresholds(usize::MAX, false);
    let _ = compute_local_payload_len(usize::MAX, 4096, true);

    // 2. SAFE-S2T01-001: Deep interior B-tree chains (> MAX_BTREE_DEPTH = 64) fail with CorruptPage instead of stack overflow
    let total_pages = MAX_BTREE_DEPTH + 6;
    let mut deep_db = make_sqlite_schema_db(
        &[
            (
                1,
                "table",
                "t",
                "t",
                2,
                Some("CREATE TABLE t(id INTEGER PRIMARY KEY, k TEXT)"),
            ),
            (
                2,
                "table",
                "wr",
                "wr",
                2,
                Some("CREATE TABLE wr(k TEXT PRIMARY KEY) WITHOUT ROWID"),
            ),
        ],
        total_pages - 1,
    );
    // Table interior chain: page 2 -> 3 -> ... -> total_pages
    for pg in 2..total_pages {
        let base = (pg - 1) * 512;
        deep_db[base] = 0x05;
        write_be_u16(&mut deep_db[base..], 3, 0);
        write_be_u16(&mut deep_db[base..], 5, 512);
        write_be_u32(&mut deep_db[base..], 8, u32::try_from(pg + 1).expect("u32"));
    }
    let leaf_base = (total_pages - 1) * 512;
    deep_db[leaf_base] = 0x0D;
    write_be_u16(&mut deep_db[leaf_base..], 5, 512);

    let deep_pager = Pager::open_bytes(&deep_db, 8).expect("deep pager");
    assert!(matches!(
        scan_table(&deep_pager, 2, |_, _| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));
    assert!(matches!(
        lookup_rowid(&deep_pager, 2, 1),
        Err(SqliteError::CorruptPage { .. })
    ));
    assert!(matches!(
        range_rowid(
            &deep_pager,
            2,
            Bound::Included(1),
            Bound::Included(10),
            |_, _| Ok(true)
        ),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Index interior chain: page 2 -> 3 -> ... -> total_pages
    for pg in 2..total_pages {
        let base = (pg - 1) * 512;
        deep_db[base] = 0x02;
        write_be_u16(&mut deep_db[base..], 3, 0);
        write_be_u16(&mut deep_db[base..], 5, 512);
        write_be_u32(&mut deep_db[base..], 8, u32::try_from(pg + 1).expect("u32"));
    }
    deep_db[leaf_base] = 0x0A;
    write_be_u16(&mut deep_db[leaf_base..], 5, 512);

    let deep_idx_db = SqliteDb::open_bytes(&deep_db).expect("open deep idx db");
    assert!(matches!(
        scan_index(deep_idx_db.pager(), 2, |_| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));
    let spec_a = IndexSearchSpec {
        eq_prefix: &[Value::Text("a".into())],
        lower: Bound::Unbounded,
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    assert!(matches!(
        search_index(deep_idx_db.pager(), 2, &spec_a, |_| Ok(true)),
        Err(SqliteError::CorruptPage { .. })
    ));
    let stmt_wr = deep_idx_db
        .prepare_pk("wr", &["k"])
        .expect("prepare deep wr");
    assert!(matches!(
        stmt_wr.lookup(&[ValueRef::Text("a")]),
        Err(SqliteError::CorruptPage { .. })
    ));

    // 3. S2-T01-CONF-W3C-001: Corrupted non-schema child pointing to page 1 rejected by enter_page
    let mut p1_ref = make_sqlite_schema_db(
        &[
            (
                1,
                "table",
                "t",
                "t",
                2,
                Some("CREATE TABLE t(id INTEGER PRIMARY KEY, k TEXT)"),
            ),
            (
                2,
                "table",
                "wr",
                "wr",
                3,
                Some("CREATE TABLE wr(k TEXT PRIMARY KEY) WITHOUT ROWID"),
            ),
        ],
        2,
    );
    // Page 2: interior table with right_child = 1
    p1_ref[512] = 0x05;
    write_be_u16(&mut p1_ref[512..], 5, 512);
    write_be_u32(&mut p1_ref[512..], 8, 1);
    // Page 3: interior index with right_child = 1
    p1_ref[1024] = 0x02;
    write_be_u16(&mut p1_ref[1024..], 5, 512);
    write_be_u32(&mut p1_ref[1024..], 8, 1);

    let p1_db = SqliteDb::open_bytes(&p1_ref).expect("open p1_ref");
    assert!(matches!(
        p1_db.scan("t"),
        Err(SqliteError::CorruptPage { page: 1, .. })
    ));
    assert!(matches!(
        p1_db.get_by_rowid("t", 1),
        Err(SqliteError::CorruptPage { page: 1, .. })
    ));
    assert!(matches!(
        range_rowid(
            p1_db.pager(),
            2,
            Bound::Included(1),
            Bound::Included(2),
            |_, _| Ok(true)
        ),
        Err(SqliteError::CorruptPage { page: 1, .. })
    ));
    assert!(matches!(
        scan_index(p1_db.pager(), 3, |_| Ok(true)),
        Err(SqliteError::CorruptPage { page: 1, .. })
    ));
    assert!(matches!(
        search_index(p1_db.pager(), 3, &spec_a, |_| Ok(true)),
        Err(SqliteError::CorruptPage { page: 1, .. })
    ));
    assert!(matches!(
        p1_db.get_by_pk("wr", &["a".into()]),
        Err(SqliteError::CorruptPage { page: 1, .. })
    ));

    // 4. SAFE-S2T01-002: Sparse file with huge payload_size & next_pg = 0 must NOT OOM abort, plus configurable budget
    let dir = std::env::temp_dir().join("sqlite3-readonly-rs-tests");
    fs::create_dir_all(&dir).expect("mkdir");
    let sparse_path = dir.join(format!("sparse-oom-{}.db", std::process::id()));
    for (file_len, declared_payload) in [
        (1024_u64 * 1024 * 1024, 600_000_000_u64), // > DEFAULT_MAX_PAYLOAD_BYTES (64 MiB)
        (100_u64 * 1024 * 1024, 50_000_000_u64), // < 64 MiB budget, next_pg == 0 checked pre-alloc
    ] {
        let mut p1 = build_valid_header_page(4096);
        let local_len =
            compute_local_payload_len(usize::try_from(declared_payload).expect("fits"), 4096, true);
        let mut cell = encode_varint(declared_payload);
        cell.push(1);
        cell.resize(cell.len() + local_len + 4, 0); // trailing next_pg = 0
        let off = 4096 - cell.len();
        p1[off..4096].copy_from_slice(&cell);
        write_be_u16(&mut p1, 103, 1);
        write_be_u16(&mut p1, 105, u16::try_from(off).expect("off"));
        write_be_u16(&mut p1, 108, u16::try_from(off).expect("off"));
        fs::write(&sparse_path, &p1).expect("write sparse page 1");
        let f = fs::OpenOptions::new()
            .write(true)
            .open(&sparse_path)
            .expect("open sparse");
        f.set_len(file_len).expect("set_len sparse");
        drop(f);
        assert!(matches!(
            SqliteDb::open(&sparse_path),
            Err(SqliteError::CorruptPage { .. })
        ));
    }
    let _ = fs::remove_file(&sparse_path);

    // Configurable max_payload_bytes on SqliteDb & Pager
    let mut budget_db_bytes = make_sqlite_schema_db_ps(
        &[(
            1,
            "table",
            "t",
            "t",
            2,
            Some("CREATE TABLE t(id INTEGER PRIMARY KEY, b TEXT)"),
        )],
        1,
        4096,
    );
    let big_txt = "x".repeat(600);
    let rec = encode_text_record(&["", &big_txt]);
    let mut cell = encode_varint(u64::try_from(rec.len()).expect("len"));
    cell.push(1);
    cell.extend_from_slice(&rec);
    let off = 4096 - cell.len();
    let p2 = 4096;
    budget_db_bytes[p2] = 0x0D;
    budget_db_bytes[p2 + off..p2 + 4096].copy_from_slice(&cell);
    write_be_u16(&mut budget_db_bytes[p2..], 3, 1);
    write_be_u16(
        &mut budget_db_bytes[p2..],
        5,
        u16::try_from(off).expect("off"),
    );
    write_be_u16(
        &mut budget_db_bytes[p2..],
        8,
        u16::try_from(off).expect("off"),
    );
    let mut budget_db = SqliteDb::open_bytes(&budget_db_bytes).expect("open budget db");
    assert_eq!(budget_db.max_payload_bytes(), DEFAULT_MAX_PAYLOAD_BYTES);
    budget_db.set_max_payload_bytes(500);
    assert_eq!(budget_db.max_payload_bytes(), 500);
    assert!(matches!(
        budget_db.scan("t"),
        Err(SqliteError::CorruptPage { .. })
    ));
}

#[test]
fn safe_without_rowid_short_secondary_index_and_join_view_limits() {
    // 1. SAFE-S2T01-003: WITHOUT ROWID table with secondary index covering PK (idx_cols contains PK col)
    // and a corrupt short 1-column leaf entry [Integer(1)] must return CorruptPage, never panic.
    let mut db_bytes = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "t",
                "t",
                2,
                Some("CREATE TABLE t(k INT, v INT, PRIMARY KEY(k)) WITHOUT ROWID"),
            ),
            (
                2,
                "index",
                "idx",
                "t",
                3,
                Some("CREATE INDEX idx ON t(v, k)"),
            ),
        ],
        2,
        4096,
    );
    // Page 2 (t): empty
    db_bytes[4096] = 0x0A;
    write_be_u16(&mut db_bytes[4096..], 5, 4096);
    // Page 3 (idx): 1-column entry [Integer(1)] (missing column `k`)
    let p3 = 4096 * 2;
    db_bytes[p3] = 0x0A;
    let short_rec = vec![2_u8, 9]; // hdr_len=2, serial_type=9 (Integer(1))
    let mut cell = vec![u8::try_from(short_rec.len()).expect("len")];
    cell.extend_from_slice(&short_rec);
    let off = 4096 - cell.len();
    db_bytes[p3 + off..p3 + 4096].copy_from_slice(&cell);
    write_be_u16(&mut db_bytes[p3..], 3, 1);
    write_be_u16(&mut db_bytes[p3..], 5, u16::try_from(off).expect("off"));
    write_be_u16(&mut db_bytes[p3..], 8, u16::try_from(off).expect("off"));

    let db = SqliteDb::open_bytes(&db_bytes).expect("open short wr idx db");
    assert!(matches!(
        db.query(&Query::new("t").eq("v", 1)),
        Err(SqliteError::CorruptPage { .. })
    ));

    // 2. SAFE-S2T01-004: 8-way Cartesian self-join on 16 rows: limit(1) returns fast, unbounded errors cleanly
    let view_sql = "CREATE VIEW v AS SELECT t0.k AS c0, t1.k AS c1, t2.k AS c2, t3.k AS c3, \
        t4.k AS c4, t5.k AS c5, t6.k AS c6, t7.k AS c7, t8.k AS c8 \
        FROM t t0 \
        LEFT JOIN t t1 ON t0.k = t1.k \
        LEFT JOIN t t2 ON t1.k = t2.k \
        LEFT JOIN t t3 ON t2.k = t3.k \
        LEFT JOIN t t4 ON t3.k = t4.k \
        LEFT JOIN t t5 ON t4.k = t5.k \
        LEFT JOIN t t6 ON t5.k = t6.k \
        LEFT JOIN t t7 ON t6.k = t7.k \
        LEFT JOIN t t8 ON t7.k = t8.k";
    let mut jdb = make_sqlite_schema_db_ps(
        &[
            (1, "table", "t", "t", 2, Some("CREATE TABLE t(k INT)")),
            (2, "view", "v", "v", 0, Some(view_sql)),
        ],
        1,
        4096,
    );
    // Page 2 (t): 16 rows all with k = 1
    let p2 = 4096;
    jdb[p2] = 0x0D;
    let mut cur = 4096_usize;
    let mut ptrs = Vec::new();
    for rid in 1..=16_u64 {
        let mut c = vec![2_u8, u8::try_from(rid).expect("rid"), 2, 9]; // payload [Integer(1)]
        cur -= c.len();
        jdb[p2 + cur..p2 + cur + c.len()].copy_from_slice(&c);
        c.clear();
        ptrs.push(u16::try_from(cur).expect("off"));
    }
    write_be_u16(&mut jdb[p2..], 3, 16);
    write_be_u16(&mut jdb[p2..], 5, u16::try_from(cur).expect("cs"));
    for (i, ptr) in ptrs.into_iter().enumerate() {
        write_be_u16(&mut jdb[p2..], 8 + i * 2, ptr);
    }

    let j_engine = SqliteDb::open_bytes(&jdb).expect("open join explosion db");
    let one = j_engine
        .query(&Query::new("v").limit(1))
        .expect("limit(1) short-circuits DFS");
    assert_eq!(one.len(), 1);
    let one_post = j_engine
        .query(&Query::new("v").eq("c8", 1).limit(1))
        .expect("post-filter limit(1) short-circuits DFS");
    assert_eq!(one_post.len(), 1);
    assert!(matches!(
        j_engine.query(&Query::new("v")),
        Err(SqliteError::InvalidQuery(_))
    ));
}

#[test]
fn prepared_pk_lookup_value_ref_nan_ordering_and_edge_branches() {
    // 1. ValueRef conversions & SAFE-S2T01-007 NaN strict weak ordering
    assert_eq!(ValueRef::from(7_i32), ValueRef::Integer(7));
    assert_eq!(ValueRef::from(9_i64), ValueRef::Integer(9));
    assert_eq!(ValueRef::from(f64::NAN), ValueRef::Null);
    assert_eq!(ValueRef::from(1.5_f64), ValueRef::Real(1.5));
    assert_eq!(ValueRef::from("hi"), ValueRef::Text("hi"));
    assert_eq!(ValueRef::from(&[1_u8, 2][..]), ValueRef::Blob(&[1, 2]));
    let owned_blob = Value::Blob(vec![3, 4]);
    assert_eq!(ValueRef::from(&owned_blob), ValueRef::Blob(&[3, 4]));
    assert_eq!(Value::Real(2.5).as_ref(), ValueRef::Real(2.5));

    // apply_affinity remaining arms on Null/Integer/Real/Blob
    assert_eq!(apply_affinity(&Value::Null, Affinity::Integer), Value::Null);
    assert_eq!(
        apply_affinity(&Value::Integer(4), Affinity::Numeric),
        Value::Integer(4)
    );
    assert_eq!(
        apply_affinity(&Value::Real(2.5), Affinity::Real),
        Value::Real(2.5)
    );
    assert_eq!(
        apply_affinity(&Value::Blob(vec![1]), Affinity::Text),
        Value::Blob(vec![1])
    );

    let ordered_samples = [
        Value::Null,
        Value::Real(f64::NAN),
        Value::Real(f64::NEG_INFINITY),
        Value::Integer(-5),
        Value::Real(-0.0),
        Value::Integer(0),
        Value::Real(1.0),
        Value::Real(f64::INFINITY),
        Value::Text("a".into()),
        Value::Blob(vec![1]),
    ];
    for i in 0..ordered_samples.len() {
        for j in 0..ordered_samples.len() {
            let cij = cmp_values(
                &ordered_samples[i],
                &ordered_samples[j],
                Collation::Binary,
                TextEncoding::Utf8,
            );
            let cji = cmp_values(
                &ordered_samples[j],
                &ordered_samples[i],
                Collation::Binary,
                TextEncoding::Utf8,
            );
            assert_eq!(cij, cji.reverse(), "antisymmetry failed for ({i}, {j})");
        }
    }
    assert_eq!(
        cmp_values(
            &Value::Real(f64::NAN),
            &Value::Integer(0),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_values(
            &Value::Integer(0),
            &Value::Real(f64::NAN),
            Collation::Binary,
            TextEncoding::Utf8
        ),
        Ordering::Greater
    );

    // 2. PreparedPkLookup across RowidAlias, WithoutRowid (interior match + overflow + >8 PK + short/dup/skip), AutoIndex, errors
    let ps = 4096_usize;
    let mut b = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "r_tbl",
                "r_tbl",
                2,
                Some(
                    "CREATE TABLE r_tbl(id INTEGER PRIMARY KEY, name TEXT, score REAL, raw BLOB, extra TEXT)",
                ),
            ),
            (
                2,
                "table",
                "wr_txt",
                "wr_txt",
                3,
                Some("CREATE TABLE wr_txt(k TEXT PRIMARY KEY, skip_t TEXT, v BLOB) WITHOUT ROWID"),
            ),
            (
                3,
                "table",
                "wr_wide",
                "wr_wide",
                5,
                Some(
                    "CREATE TABLE wr_wide(c1 INT, c2 INT, c3 INT, c4 INT, c5 INT, c6 INT, c7 INT, c8 INT, c9 INT, v TEXT, PRIMARY KEY(c1,c2,c3,c4,c5,c6,c7,c8,c9)) WITHOUT ROWID",
                ),
            ),
            (
                4,
                "table",
                "auto_bad",
                "auto_bad",
                6,
                Some("CREATE TABLE auto_bad(k TEXT PRIMARY KEY, v INT)"),
            ),
            (
                5,
                "table",
                "auto_ok",
                "auto_ok",
                7,
                Some("CREATE TABLE auto_ok(k TEXT PRIMARY KEY, v INT)"),
            ),
            (6, "index", "sqlite_autoindex_auto_ok_1", "auto_ok", 8, None),
            (
                7,
                "table",
                "nopk",
                "nopk",
                6,
                Some("CREATE TABLE nopk(x INT)"),
            ),
        ],
        8, // pages 2..=9 (page 9 for overflow)
        ps,
    );

    // Page 2 (r_tbl): rowid=1 full row (score stored as Integer 7 -> Real 7.0), rowid=2 truncated short record [Null] (missing trailing cols & extra), rowid=3 truncated empty record [] (hits rowid_alias fallback)
    let make_r_row1 = || -> Vec<u8> {
        let mut rec = vec![6_u8, 0, 17, 1, 16, 15]; // id=NULL, name(len=2)="aa", score=i8(7), raw(len=2)=[1,2], extra(len=1)="z"
        rec.extend_from_slice(b"aa");
        rec.push(7);
        rec.extend_from_slice(&[1, 2]);
        rec.push(b'z');
        rec
    };
    let make_r_row2 = || -> Vec<u8> {
        let mut rec = vec![3_u8, 0, 17]; // only id, name="bb", missing score/raw/extra
        rec.extend_from_slice(b"bb");
        rec
    };
    let make_r_row3 = || -> Vec<u8> { vec![1_u8] }; // 0 columns (even id omitted -> hits fallback rowid_alias!)
    let p2 = ps;
    b[p2] = 0x0D;
    let mut cur2 = ps;
    let mut ptrs2 = Vec::new();
    for (rid, rec) in [
        (1_u8, make_r_row1()),
        (2, make_r_row2()),
        (3, make_r_row3()),
    ] {
        let mut cell = vec![u8::try_from(rec.len()).expect("len"), rid];
        cell.extend_from_slice(&rec);
        cur2 -= cell.len();
        b[p2 + cur2..p2 + cur2 + cell.len()].copy_from_slice(&cell);
        ptrs2.push(u16::try_from(cur2).expect("off"));
    }
    write_be_u16(&mut b[p2..], 3, 3);
    write_be_u16(&mut b[p2..], 5, u16::try_from(cur2).expect("cs"));
    for (i, ptr) in ptrs2.into_iter().enumerate() {
        write_be_u16(&mut b[p2..], 8 + i * 2, ptr);
    }

    // Page 3 (interior index for wr_txt): key="2" (matched right on interior!) + left_child=4, right_child=4
    let make_wr_rec = |k: &str, skip_t: &str, blob: &[u8]| -> Vec<u8> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&encode_varint(u64::try_from(k.len() * 2 + 13).expect("st")));
        hdr.extend_from_slice(&encode_varint(
            u64::try_from(skip_t.len() * 2 + 13).expect("st"),
        ));
        hdr.extend_from_slice(&encode_varint(
            u64::try_from(blob.len() * 2 + 12).expect("st"),
        ));
        let hdr_len = if hdr.len() + 1 < 128 {
            hdr.len() + 1
        } else {
            hdr.len() + 2
        };
        let mut r = encode_varint(u64::try_from(hdr_len).expect("hdr"));
        r.extend_from_slice(&hdr);
        r.extend_from_slice(k.as_bytes());
        r.extend_from_slice(skip_t.as_bytes());
        r.extend_from_slice(blob);
        r
    };
    let p3 = ps * 2;
    b[p3] = 0x02;
    let rec_int = make_wr_rec("2", "skip_interior", &[0xAA, 0xBB]);
    let mut cell3 = Vec::new();
    cell3.extend_from_slice(&4_u32.to_be_bytes());
    cell3.push(u8::try_from(rec_int.len()).expect("len"));
    cell3.extend_from_slice(&rec_int);
    let off3 = ps - cell3.len();
    b[p3 + off3..p3 + ps].copy_from_slice(&cell3);
    write_be_u16(&mut b[p3..], 3, 1);
    write_be_u16(&mut b[p3..], 5, u16::try_from(off3).expect("cs"));
    write_be_u32(&mut b[p3..], 8, 4);
    write_be_u16(&mut b[p3..], 12, u16::try_from(off3).expect("ptr"));

    // Page 4 (leaf index for wr_txt): entry "1.5" (inline) and entry "9" (overflow onto page 9!)
    let p4 = ps * 3;
    b[p4] = 0x0A;
    let rec_leaf1 = make_wr_rec("1.5", "skip_leaf", &[0xCC]);
    let mut cell4_1 = vec![u8::try_from(rec_leaf1.len()).expect("len")];
    cell4_1.extend_from_slice(&rec_leaf1);

    let big_blob = vec![0xEE_u8; 4500];
    let rec_ov = make_wr_rec("9", "skip_ov", &big_blob);
    let local_ov = compute_local_payload_len(rec_ov.len(), ps, false);
    let mut cell4_2 = encode_varint(u64::try_from(rec_ov.len()).expect("len"));
    cell4_2.extend_from_slice(&rec_ov[..local_ov]);
    cell4_2.extend_from_slice(&9_u32.to_be_bytes()); // overflow page 9
    let p9 = ps * 8;
    write_be_u32(&mut b[p9..], 0, 0); // end of overflow
    let rem_ov = rec_ov.len() - local_ov;
    b[p9 + 4..p9 + 4 + rem_ov].copy_from_slice(&rec_ov[local_ov..]);

    let off4_1 = ps - cell4_1.len();
    let off4_2 = off4_1 - cell4_2.len();
    b[p4 + off4_1..p4 + ps].copy_from_slice(&cell4_1);
    b[p4 + off4_2..p4 + off4_1].copy_from_slice(&cell4_2);
    write_be_u16(&mut b[p4..], 3, 2);
    write_be_u16(&mut b[p4..], 5, u16::try_from(off4_2).expect("cs"));
    write_be_u16(&mut b[p4..], 8, u16::try_from(off4_1).expect("p0"));
    write_be_u16(&mut b[p4..], 10, u16::try_from(off4_2).expect("p1"));

    // Page 5 (wr_wide): 9-column PK [1,2,3,4,5,6,7,8,9, "wide_ok"]
    let p5 = ps * 4;
    b[p5] = 0x0A;
    let rec_w = vec![
        11_u8, 1, 1, 1, 1, 1, 1, 1, 1, 1, 27, 1, 2, 3, 4, 5, 6, 7, 8, 9, b'w', b'i', b'd', b'e',
        b'_', b'o', b'k',
    ];
    let mut cell5 = vec![u8::try_from(rec_w.len()).expect("len")];
    cell5.extend_from_slice(&rec_w);
    let off5 = ps - cell5.len();
    b[p5 + off5..p5 + ps].copy_from_slice(&cell5);
    write_be_u16(&mut b[p5..], 3, 1);
    write_be_u16(&mut b[p5..], 5, u16::try_from(off5).expect("cs"));
    write_be_u16(&mut b[p5..], 8, u16::try_from(off5).expect("ptr"));

    // Page 6 (empty leaf table for auto_bad/nopk)
    let p6 = ps * 5;
    b[p6] = 0x0D;
    write_be_u16(&mut b[p6..], 5, u16::try_from(ps).expect("ps"));

    // Page 7 (auto_ok leaf table): empty (so autoindex points to missing rowid 99!)
    let p7 = ps * 6;
    b[p7] = 0x0D;
    write_be_u16(&mut b[p7..], 5, u16::try_from(ps).expect("ps"));

    // Page 8 (auto_ok autoindex): entry ["k1", Integer(99)] and ["k2", "bad_rid"]
    let p8 = ps * 7;
    b[p8] = 0x0A;
    let ai1 = vec![3_u8, 17, 1, b'k', b'1', 99];
    let ai2 = vec![3_u8, 17, 15, b'k', b'2', b'x'];
    let mut c_ai1 = vec![u8::try_from(ai1.len()).expect("len")];
    c_ai1.extend_from_slice(&ai1);
    let mut c_ai2 = vec![u8::try_from(ai2.len()).expect("len")];
    c_ai2.extend_from_slice(&ai2);
    let o8_1 = ps - c_ai1.len();
    let o8_2 = o8_1 - c_ai2.len();
    b[p8 + o8_1..p8 + ps].copy_from_slice(&c_ai1);
    b[p8 + o8_2..p8 + o8_1].copy_from_slice(&c_ai2);
    write_be_u16(&mut b[p8..], 3, 2);
    write_be_u16(&mut b[p8..], 5, u16::try_from(o8_2).expect("cs"));
    write_be_u16(&mut b[p8..], 8, u16::try_from(o8_1).expect("p0"));
    write_be_u16(&mut b[p8..], 10, u16::try_from(o8_2).expect("p1"));

    let db = SqliteDb::open_bytes(&b).expect("open prepared test db");

    // prepare_pk errors
    assert!(matches!(
        db.prepare_pk("missing", &["id"]),
        Err(SqliteError::TableNotFound(_))
    ));
    assert!(matches!(
        db.prepare_pk("nopk", &["x"]),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        db.prepare_pk("r_tbl", &["missing_col"]),
        Err(SqliteError::ColumnNotFound { .. })
    ));
    assert!(matches!(
        db.prepare_pk("auto_bad", &["k"]),
        Err(SqliteError::CorruptSchema(_))
    ));
    assert!(matches!(
        db.get_by_pk("auto_bad", &["k".into()]),
        Err(SqliteError::CorruptSchema(_))
    ));

    // RowidAlias prepared lookups
    let stmt_r = db
        .prepare_pk("r_tbl", &["id", "score", "raw", "name"])
        .expect("prepare r_tbl");
    let mut out_r = vec![Value::Null; stmt_r.column_count()];
    assert!(matches!(
        stmt_r.lookup_into(&[], &mut out_r),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(matches!(
        stmt_r.lookup_into(&[ValueRef::Integer(1)], &mut []),
        Err(SqliteError::InvalidQuery(_))
    ));
    assert!(
        !stmt_r
            .lookup_into(&[ValueRef::Null], &mut out_r)
            .expect("null")
    );
    assert!(
        !stmt_r
            .lookup_into(&[ValueRef::Real(f64::NAN)], &mut out_r)
            .expect("nan")
    );
    assert!(
        !stmt_r
            .lookup_into(&[ValueRef::Text("not_int")], &mut out_r)
            .expect("non-int")
    );
    assert!(
        !stmt_r
            .lookup_into(&[ValueRef::Real(1.5)], &mut out_r)
            .expect("frac")
    );
    assert!(
        stmt_r
            .lookup_into(&[ValueRef::Integer(1)], &mut out_r)
            .expect("row 1")
    );
    assert_eq!(
        out_r,
        vec![
            Value::Integer(1),
            Value::Real(7.0),
            Value::Blob(vec![1, 2]),
            Value::Text("aa".into())
        ]
    );
    // Reuse out_r on row 2 (short record -> Null for score, raw) & row 3 (empty record -> id=3, Nulls)
    assert!(
        stmt_r
            .lookup_into(&[ValueRef::Text("2")], &mut out_r)
            .expect("row 2")
    );
    assert_eq!(out_r[0], Value::Integer(2));
    assert_eq!(out_r[1], Value::Null);
    assert_eq!(out_r[3], Value::Text("bb".into()));
    assert!(
        stmt_r
            .lookup_into(&[ValueRef::Integer(3)], &mut out_r)
            .expect("row 3")
    );
    assert_eq!(out_r[0], Value::Integer(3));
    assert_eq!(out_r[3], Value::Null);

    // WithoutRowid interior hit ("2" via Integer(2) -> Text("2")), leaf hit ("1.5" via Real(1.5)), overflow hit ("9"), duplicate cols, Blob reuse, 0-col projection
    let stmt_wr = db
        .prepare_pk("wr_txt", &["v", "v", "k"])
        .expect("prepare wr_txt");
    let mut out_wr = vec![Value::Null; stmt_wr.column_count()];
    assert!(
        stmt_wr
            .lookup_into(&[ValueRef::Integer(2)], &mut out_wr)
            .expect("interior hit")
    );
    assert_eq!(out_wr[0], Value::Blob(vec![0xAA, 0xBB]));
    assert_eq!(out_wr[1], Value::Blob(vec![0xAA, 0xBB]));
    assert!(
        stmt_wr
            .lookup_into(&[ValueRef::Real(1.5)], &mut out_wr)
            .expect("leaf hit")
    );
    assert_eq!(out_wr[0], Value::Blob(vec![0xCC]));
    assert!(
        stmt_wr
            .lookup_into(&[ValueRef::Text("9")], &mut out_wr)
            .expect("overflow hit")
    );
    assert_eq!(out_wr[0], Value::Blob(big_blob));

    let stmt_empty = db.prepare_pk("wr_txt", &[]).expect("0 cols");
    assert!(
        stmt_empty
            .lookup(&[ValueRef::Integer(2)])
            .expect("ok")
            .is_some()
    );

    // > STACK_PK_COLS (9-column PK) in both prepare_pk and get_by_pk
    let stmt_w9 = db.prepare_pk("wr_wide", &["v"]).expect("prepare wide");
    let k9_refs: Vec<ValueRef<'_>> = (1..=9).map(ValueRef::Integer).collect();
    assert_eq!(
        stmt_w9.lookup(&k9_refs).expect("wide hit"),
        Some(vec![Value::Text("wide_ok".into())])
    );
    let k9_vals: Vec<Value> = (1..=9).map(Value::Integer).collect();
    assert_eq!(
        db.get_by_pk("wr_wide", &k9_vals)
            .expect("get_by_pk wide")
            .expect("found")
            .get_str("v")
            .expect("v"),
        Some("wide_ok")
    );

    // AutoIndex missing target rowid -> Ok(None), corrupt trailing rowid -> Err(CorruptPage)
    let stmt_ao = db.prepare_pk("auto_ok", &["v"]).expect("prepare auto_ok");
    assert!(
        stmt_ao
            .lookup(&[ValueRef::Text("k1")])
            .expect("missing table rowid")
            .is_none()
    );
    assert!(matches!(
        stmt_ao.lookup(&[ValueRef::Text("k2")]),
        Err(SqliteError::CorruptPage { .. })
    ));

    // Additional edge coverage: get_by_pk miss, Pager open_bytes short & post-open truncation I/O error,
    // WITHOUT ROWID DESC BINARY lookup, corrupt projected/range/autoindex cells, and unsorted short prefix.
    assert!(
        db.get_by_pk("wr_txt", &["nonexistent_key".into()])
            .expect("get_by_pk miss")
            .is_none()
    );
    let hdr_4k = build_valid_header_page(4096);
    assert!(matches!(
        Pager::open_bytes(&hdr_4k[..512], 0),
        Err(SqliteError::InvalidHeader(_))
    ));
    let dir = std::env::temp_dir().join("sqlite3-readonly-rs-tests");
    fs::create_dir_all(&dir).expect("mkdir");
    let trunc_io = dir.join(format!("trunc-io-{}.db", std::process::id()));
    let mut two_p = vec![0_u8; 512 * 2];
    two_p[..512].copy_from_slice(&build_valid_header_page(512));
    write_be_u32(&mut two_p, 28, 2);
    fs::write(&trunc_io, &two_p).expect("write two_p");
    let p_io = Pager::open_file(&trunc_io, 0).expect("open two_p");
    {
        let f = fs::OpenOptions::new()
            .write(true)
            .open(&trunc_io)
            .expect("reopen trunc");
        f.set_len(512).expect("truncate page 2");
    }
    assert!(matches!(p_io.read_page(2), Err(SqliteError::Io(_))));
    let _ = fs::remove_file(&trunc_io);

    // DESC BINARY WITHOUT ROWID + OOB root + corrupt cells for decode_projected_into / decode_trailing_rowid / find_*
    let eps = 4096_usize;
    let mut e = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "desc_bin",
                "desc_bin",
                2,
                Some("CREATE TABLE desc_bin(k TEXT, v INT, PRIMARY KEY(k DESC)) WITHOUT ROWID"),
            ),
            (
                2,
                "table",
                "oob_t",
                "oob_t",
                99,
                Some("CREATE TABLE oob_t(id INTEGER PRIMARY KEY, v TEXT)"),
            ),
            (
                3,
                "table",
                "bad_r",
                "bad_r",
                3,
                Some("CREATE TABLE bad_r(id INTEGER PRIMARY KEY, v TEXT)"),
            ),
            (
                4,
                "table",
                "bad_ai",
                "bad_ai",
                4,
                Some("CREATE TABLE bad_ai(k TEXT PRIMARY KEY, v INT)"),
            ),
            (5, "index", "sqlite_autoindex_bad_ai_1", "bad_ai", 5, None),
            (
                6,
                "table",
                "bad_wr",
                "bad_wr",
                6,
                Some("CREATE TABLE bad_wr(k TEXT PRIMARY KEY, v INT) WITHOUT ROWID"),
            ),
        ],
        8, // pages 2..=9
        eps,
    );
    // Page 2 (desc_bin): ["z", 1], ["a", 2] (descending!)
    let p2_e = eps;
    e[p2_e] = 0x0A;
    let d1 = vec![3_u8, 15, 1, b'z', 1];
    let d2 = vec![3_u8, 15, 1, b'a', 2];
    let mut dc1 = vec![u8::try_from(d1.len()).expect("len")];
    dc1.extend_from_slice(&d1);
    let mut dc2 = vec![u8::try_from(d2.len()).expect("len")];
    dc2.extend_from_slice(&d2);
    let do1 = eps - dc1.len();
    let do2 = do1 - dc2.len();
    e[p2_e + do1..p2_e + eps].copy_from_slice(&dc1);
    e[p2_e + do2..p2_e + do1].copy_from_slice(&dc2);
    write_be_u16(&mut e[p2_e..], 3, 2);
    write_be_u16(&mut e[p2_e..], 5, u16::try_from(do2).expect("cs"));
    write_be_u16(&mut e[p2_e..], 8, u16::try_from(do1).expect("p0"));
    write_be_u16(&mut e[p2_e..], 10, u16::try_from(do2).expect("p1"));

    // Page 3 (bad_r): rowid=1 with corrupt serial type 10 on column `v`
    let p3_e = eps * 2;
    e[p3_e] = 0x0D;
    let br_cell = [3_u8, 1, 3, 0, 10];
    let bo3 = eps - br_cell.len();
    e[p3_e + bo3..p3_e + eps].copy_from_slice(&br_cell);
    write_be_u16(&mut e[p3_e..], 3, 1);
    write_be_u16(&mut e[p3_e..], 5, u16::try_from(bo3).expect("cs"));
    write_be_u16(&mut e[p3_e..], 8, u16::try_from(bo3).expect("p0"));

    // Page 4 (bad_ai table): empty
    e[eps * 3] = 0x0D;
    write_be_u16(&mut e[eps * 3..], 5, u16::try_from(eps).expect("eps"));

    // Page 5 (bad_ai autoindex): entry ["k1", serial_type 10] (corrupt trailing rowid)
    let p5_e = eps * 4;
    e[p5_e] = 0x0A;
    let bai = [4_u8, 3, 17, 10, b'k', b'1'];
    let bo5 = eps - bai.len();
    e[p5_e + bo5..p5_e + eps].copy_from_slice(&bai);
    write_be_u16(&mut e[p5_e..], 3, 1);
    write_be_u16(&mut e[p5_e..], 5, u16::try_from(bo5).expect("cs"));
    write_be_u16(&mut e[p5_e..], 8, u16::try_from(bo5).expect("p0"));

    // Page 6 (bad_wr): truncated inline payload (payload=50 > rest=1) AND page 7: unsorted ["bb", "aa"] for short prefix & corrupt range col
    let p6_e = eps * 5;
    e[p6_e] = 0x0A;
    e[p6_e + eps - 1] = 50;
    write_be_u16(&mut e[p6_e..], 3, 1);
    write_be_u16(&mut e[p6_e..], 5, u16::try_from(eps - 1).expect("cs"));
    write_be_u16(&mut e[p6_e..], 8, u16::try_from(eps - 1).expect("p0"));

    // Page 7: leaf index with ["aa", 1], ["aa", 1], ["aa"] (hits btree.rs:861)
    let p7_e = eps * 6;
    e[p7_e] = 0x0A;
    let c7_a = [5_u8, 3, 17, 9, b'a', b'a'];
    let c7_b = [4_u8, 2, 17, b'a', b'a'];
    let o7_0 = eps - c7_a.len();
    let o7_1 = o7_0 - c7_a.len();
    let o7_2 = o7_1 - c7_b.len();
    e[p7_e + o7_0..p7_e + eps].copy_from_slice(&c7_a);
    e[p7_e + o7_1..p7_e + o7_0].copy_from_slice(&c7_a);
    e[p7_e + o7_2..p7_e + o7_1].copy_from_slice(&c7_b);
    write_be_u16(&mut e[p7_e..], 3, 3);
    write_be_u16(&mut e[p7_e..], 5, u16::try_from(o7_2).expect("cs"));
    write_be_u16(&mut e[p7_e..], 8, u16::try_from(o7_0).expect("p0"));
    write_be_u16(&mut e[p7_e..], 10, u16::try_from(o7_1).expect("p1"));
    write_be_u16(&mut e[p7_e..], 12, u16::try_from(o7_2).expect("p2"));

    // Page 8: leaf index with ["bb", st=10] (hits record.rs:848)
    let p8_e = eps * 7;
    e[p8_e] = 0x0A;
    let c8 = [5_u8, 3, 17, 10, b'b', b'b'];
    let o8 = eps - c8.len();
    e[p8_e + o8..p8_e + eps].copy_from_slice(&c8);
    write_be_u16(&mut e[p8_e..], 3, 1);
    write_be_u16(&mut e[p8_e..], 5, u16::try_from(o8).expect("cs"));
    write_be_u16(&mut e[p8_e..], 8, u16::try_from(o8).expect("p0"));

    // Page 9: leaf index with ["aa"] (hits record.rs:836)
    let p9_e = eps * 8;
    e[p9_e] = 0x0A;
    let o9 = eps - c7_b.len();
    e[p9_e + o9..p9_e + eps].copy_from_slice(&c7_b);
    write_be_u16(&mut e[p9_e..], 3, 1);
    write_be_u16(&mut e[p9_e..], 5, u16::try_from(o9).expect("cs"));
    write_be_u16(&mut e[p9_e..], 8, u16::try_from(o9).expect("p0"));

    let edb = SqliteDb::open_bytes(&e).expect("open edge db");
    let stmt_db = edb.prepare_pk("desc_bin", &["v"]).expect("prep desc_bin");
    assert_eq!(
        stmt_db.lookup(&[ValueRef::Text("a")]).expect("desc hit"),
        Some(vec![Value::Integer(2)])
    );
    assert!(matches!(
        edb.get_by_pk("oob_t", &[1.into()]),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    let stmt_oob = edb.prepare_pk("oob_t", &["v"]).expect("prep oob");
    assert!(matches!(
        stmt_oob.lookup(&[ValueRef::Integer(1)]),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
    let stmt_br = edb.prepare_pk("bad_r", &["v"]).expect("prep bad_r");
    assert!(matches!(
        stmt_br.lookup(&[ValueRef::Integer(1)]),
        Err(SqliteError::CorruptRecord(_))
    ));
    let stmt_bai = edb.prepare_pk("bad_ai", &["v"]).expect("prep bad_ai");
    assert!(matches!(
        stmt_bai.lookup(&[ValueRef::Text("k1")]),
        Err(SqliteError::CorruptRecord(_))
    ));
    let stmt_bwr = edb.prepare_pk("bad_wr", &["v"]).expect("prep bad_wr");
    assert!(matches!(
        stmt_bwr.lookup(&[ValueRef::Text("a")]),
        Err(SqliteError::CorruptPage { .. })
    ));
    // Also bad_r truncated inline payload on leaf table (for find_rowid_cell error propagation)
    let mut e2 = e.clone();
    e2[p3_e + bo3] = 50; // payload_size=50 > rest
    let edb2 = SqliteDb::open_bytes(&e2).expect("open edb2");
    let stmt_br2 = edb2.prepare_pk("bad_r", &["v"]).expect("prep bad_r2");
    assert!(matches!(
        stmt_br2.lookup(&[ValueRef::Integer(1)]),
        Err(SqliteError::CorruptPage { .. })
    ));

    // search_index edge: 2-col spec on 1-col entry ["aa"] with lower Bound::Included (record.rs:836),
    // unsorted ["bb", "aa"] hitting entry_after_upper Ordering::Less (btree.rs:861), and corrupt range col (record.rs:848)
    let spec_short_lower = IndexSearchSpec {
        eq_prefix: &[Value::Text("aa".into())],
        lower: Bound::Included(&Value::Integer(0)),
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    let mut s_cnt = 0;
    search_index(edb.pager(), 9, &spec_short_lower, |_| {
        s_cnt += 1;
        Ok(true)
    })
    .expect("short lower");
    assert_eq!(s_cnt, 1);

    let spec_unsorted_long = IndexSearchSpec {
        eq_prefix: &[Value::Text("aa".into()), Value::Integer(1)],
        lower: Bound::Unbounded,
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    search_index(edb.pager(), 7, &spec_unsorted_long, |_| Ok(true)).expect("unsorted long");

    let spec_bad_rng = IndexSearchSpec {
        eq_prefix: &[Value::Text("bb".into())],
        lower: Bound::Included(&Value::Integer(0)),
        upper: Bound::Unbounded,
        collations: &[],
        orders: &[],
    };
    assert!(matches!(
        search_index(edb.pager(), 8, &spec_bad_rng, |_| Ok(true)),
        Err(SqliteError::CorruptRecord(_))
    ));
}

#[test]
fn cmp_value_refs_nan_null_zero_strict_weak_ordering() {
    let pos_qnan = f64::NAN;
    let neg_qnan = -f64::NAN;
    let payload_pos_nan = f64::from_bits(0x7ff8_0000_0000_0001);
    let payload_neg_nan = f64::from_bits(0xfff8_1234_5678_9abc);
    let signaling_pos_nan = f64::from_bits(0x7ff0_0000_0000_0001);
    let signaling_neg_nan = f64::from_bits(0xfff0_0000_0000_0001);

    // Equivalence-class buckets in strict ascending order.
    let buckets: [&[ValueRef<'_>]; 13] = [
        &[
            ValueRef::Null,
            ValueRef::Real(pos_qnan),
            ValueRef::Real(neg_qnan),
            ValueRef::Real(payload_pos_nan),
            ValueRef::Real(payload_neg_nan),
            ValueRef::Real(signaling_pos_nan),
            ValueRef::Real(signaling_neg_nan),
        ],
        &[ValueRef::Real(f64::NEG_INFINITY)],
        &[ValueRef::Integer(i64::MIN)],
        &[ValueRef::Integer(-5)],
        &[ValueRef::Real(-0.5)],
        &[
            ValueRef::Real(-0.0),
            ValueRef::Integer(0),
            ValueRef::Real(0.0),
        ],
        &[ValueRef::Real(0.5)],
        &[ValueRef::Real(9_007_199_254_740_992.0)],
        &[ValueRef::Integer(9_007_199_254_740_993)],
        &[ValueRef::Integer(i64::MAX)],
        &[ValueRef::Real(f64::INFINITY)],
        &[ValueRef::Text(""), ValueRef::Text("a"), ValueRef::Text("b")],
        &[
            ValueRef::Blob(&[]),
            ValueRef::Blob(&[1]),
            ValueRef::Blob(&[2]),
        ],
    ];

    // Flatten with canonical class index (Text/Blob elements within their bucket are strictly ordered).
    let mut items: Vec<(usize, ValueRef<'_>)> = Vec::new();
    let mut rank = 0_usize;
    for (b_idx, bucket) in buckets.iter().enumerate() {
        if b_idx >= 11 {
            for &v in *bucket {
                items.push((rank, v));
                rank += 1;
            }
        } else {
            for &v in *bucket {
                items.push((rank, v));
            }
            rank += 1;
        }
    }

    for (ri, vi) in &items {
        // Reflexivity
        assert_eq!(
            cmp_value_refs(*vi, *vi, Collation::Binary, TextEncoding::Utf8),
            Ordering::Equal
        );
        for (rj, vj) in &items {
            let expected = ri.cmp(rj);
            let cij = cmp_value_refs(*vi, *vj, Collation::Binary, TextEncoding::Utf8);
            let cji = cmp_value_refs(*vj, *vi, Collation::Binary, TextEncoding::Utf8);
            assert_eq!(cij, expected, "unexpected order for ({vi:?}, {vj:?})");
            assert_eq!(
                cij,
                cji.reverse(),
                "antisymmetry failed for ({vi:?}, {vj:?})"
            );
            assert_eq!(
                cmp_index_value_ref(
                    *vi,
                    *vj,
                    Collation::Binary,
                    SortOrder::Desc,
                    TextEncoding::Utf8
                ),
                cij.reverse()
            );
        }
    }

    // Explicit transitivity check over all triples (x, y, z).
    for &(_, vx) in &items {
        for &(_, vy) in &items {
            let cxy = cmp_value_refs(vx, vy, Collation::Binary, TextEncoding::Utf8);
            for &(_, vz) in &items {
                let cyz = cmp_value_refs(vy, vz, Collation::Binary, TextEncoding::Utf8);
                let cxz = cmp_value_refs(vx, vz, Collation::Binary, TextEncoding::Utf8);
                if cxy == Ordering::Equal && cyz == Ordering::Equal {
                    assert_eq!(
                        cxz,
                        Ordering::Equal,
                        "Equal transitivity failed: ({vx:?}, {vy:?}, {vz:?})"
                    );
                }
                if cxy == Ordering::Less && cyz != Ordering::Greater {
                    assert_eq!(
                        cxz,
                        Ordering::Less,
                        "Less transitivity failed: ({vx:?}, {vy:?}, {vz:?})"
                    );
                }
                if cxy == Ordering::Greater && cyz != Ordering::Less {
                    assert_eq!(
                        cxz,
                        Ordering::Greater,
                        "Greater transitivity failed: ({vx:?}, {vy:?}, {vz:?})"
                    );
                }
            }
        }
    }

    // Verify NaN/Null equivalence also holds across NOCASE/RTRIM and UTF-16 encodings.
    for coll in [Collation::Binary, Collation::Nocase, Collation::Rtrim] {
        for enc in [
            TextEncoding::Utf8,
            TextEncoding::Utf16Le,
            TextEncoding::Utf16Be,
        ] {
            assert_eq!(
                cmp_value_refs(
                    ValueRef::Real(neg_qnan),
                    ValueRef::Real(payload_pos_nan),
                    coll,
                    enc
                ),
                Ordering::Equal
            );
            assert_eq!(
                cmp_value_refs(ValueRef::Null, ValueRef::Real(signaling_neg_nan), coll, enc),
                Ordering::Equal
            );
        }
    }
}

fn make_left_join_chain_sql(view_name: &str, join_count: usize) -> String {
    let mut sql = format!("CREATE VIEW {view_name} AS SELECT t0.k AS c0");
    if join_count > 0 {
        use std::fmt::Write;
        let _ = write!(sql, ", t{join_count}.k AS clast");
    }
    sql.push_str(" FROM t t0");
    for i in 1..=join_count {
        use std::fmt::Write;
        let prev = i - 1;
        let _ = write!(sql, " LEFT JOIN t t{i} ON t{prev}.k = t{i}.k");
    }
    sql
}

#[test]
fn left_join_view_depth_limit_and_iterative_dfs() {
    // 1. Exact MAX_VIEW_JOINS (64) parses and executes iteratively without stack overflow,
    //    while MAX_VIEW_JOINS + 1 (65) and 1,500 joins are rejected cleanly in try_parse_left_join_view.
    let sql_64 = make_left_join_chain_sql("v64", MAX_VIEW_JOINS);
    let sql_65 = make_left_join_chain_sql("v65", MAX_VIEW_JOINS + 1);

    let ps = 8192_usize;
    let mut db_bytes = make_sqlite_schema_db_ps(
        &[
            (1, "table", "t", "t", 2, Some("CREATE TABLE t(k INT)")),
            (2, "view", "v64", "v64", 0, Some(&sql_64)),
            (3, "view", "v65", "v65", 0, Some(&sql_65)),
        ],
        1,
        ps,
    );
    // Page 2 (t): 2 rows: [Integer(1)], [Null]
    let p2 = ps;
    db_bytes[p2] = 0x0D;
    let r1 = [2_u8, 1, 2, 9]; // rowid=1, [Integer(1)]
    let r2 = [2_u8, 2, 2, 0]; // rowid=2, [Null]
    let off1 = ps - r1.len();
    let off2 = off1 - r2.len();
    db_bytes[p2 + off1..p2 + ps].copy_from_slice(&r1);
    db_bytes[p2 + off2..p2 + off1].copy_from_slice(&r2);
    write_be_u16(&mut db_bytes[p2..], 3, 2);
    write_be_u16(&mut db_bytes[p2..], 5, u16::try_from(off2).expect("cs"));
    write_be_u16(&mut db_bytes[p2..], 8, u16::try_from(off1).expect("p0"));
    write_be_u16(&mut db_bytes[p2..], 10, u16::try_from(off2).expect("p1"));

    let db = SqliteDb::open_bytes(&db_bytes).expect("open view depth test db");
    assert!(db.schema().view("v64").expect("v64").join_def.is_some());
    assert!(db.schema().view("v65").expect("v65").join_def.is_none());

    let rows_64 = db.scan("v64").expect("scan 64-join view");
    assert_eq!(rows_64.len(), 2);
    assert_eq!(rows_64[0].values(), &[Value::Integer(1), Value::Integer(1)]);
    assert_eq!(rows_64[1].values(), &[Value::Null, Value::Null]);

    let lim_64 = db
        .query(&Query::new("v64").limit(1))
        .expect("limit(1) on 64-join view");
    assert_eq!(lim_64.len(), 1);

    assert!(matches!(
        db.query(&Query::new("v65").limit(1)),
        Err(SqliteError::TableNotFound(_))
    ));

    // Huge 1,500-join view opens rapidly without quadratic parsing and is rejected cleanly.
    let sql_1500 = make_left_join_chain_sql("v1500", 1500);
    let mut big_db_bytes = make_sqlite_schema_db_ps(
        &[
            (1, "table", "t", "t", 2, Some("CREATE TABLE t(k INT)")),
            (2, "view", "v1500", "v1500", 0, Some(&sql_1500)),
        ],
        1,
        65_536,
    );
    big_db_bytes[65_536] = 0x0D;
    write_be_u16(&mut big_db_bytes[65_536..], 5, 0);
    let big_db = SqliteDb::open_bytes(&big_db_bytes).expect("open 1500-join db");
    assert!(
        big_db
            .schema()
            .view("v1500")
            .expect("v1500")
            .join_def
            .is_none()
    );
    assert!(matches!(
        big_db.query(&Query::new("v1500").limit(1)),
        Err(SqliteError::TableNotFound(_))
    ));

    // 2. 0-join view early limit + multi-level 1-to-many iterative DFS + error propagation at depth > 0.
    let mut err_db = make_sqlite_schema_db_ps(
        &[
            (
                1,
                "table",
                "base",
                "base",
                2,
                Some("CREATE TABLE base(id INT, mid_k INT)"),
            ),
            (
                2,
                "table",
                "mid",
                "mid",
                3,
                Some("CREATE TABLE mid(k INT, leaf_k INT)"),
            ),
            (
                3,
                "table",
                "leaf",
                "leaf",
                4,
                Some("CREATE TABLE leaf(k INT, v INT)"),
            ),
            (
                4,
                "table",
                "oob_leaf",
                "oob_leaf",
                99,
                Some("CREATE TABLE oob_leaf(k INT, v TEXT)"),
            ),
            (
                5,
                "view",
                "v0",
                "v0",
                0,
                Some("CREATE VIEW v0 AS SELECT base.id FROM base"),
            ),
            (
                6,
                "view",
                "v_tree",
                "v_tree",
                0,
                Some(
                    "CREATE VIEW v_tree AS SELECT base.id, leaf.v \
                     FROM base \
                     LEFT JOIN mid ON base.mid_k = mid.k \
                     LEFT JOIN leaf ON mid.leaf_k = leaf.k",
                ),
            ),
            (
                7,
                "view",
                "v_depth_err",
                "v_depth_err",
                0,
                Some(
                    "CREATE VIEW v_depth_err AS SELECT base.id, oob_leaf.v \
                     FROM base \
                     LEFT JOIN mid ON base.mid_k = mid.k \
                     LEFT JOIN oob_leaf ON mid.leaf_k = oob_leaf.k",
                ),
            ),
        ],
        3, // pages 2, 3, 4
        4096,
    );
    // Page 2 (base): 2 rows [1, 10], [2, 99]
    let ep2 = 4096;
    err_db[ep2] = 0x0D;
    let br1 = [5_u8, 1, 3, 1, 1, 1, 10];
    let br2 = [5_u8, 2, 3, 1, 1, 2, 99];
    let bo1 = 4096 - br1.len();
    let bo2 = bo1 - br2.len();
    err_db[ep2 + bo1..ep2 + 4096].copy_from_slice(&br1);
    err_db[ep2 + bo2..ep2 + bo1].copy_from_slice(&br2);
    write_be_u16(&mut err_db[ep2..], 3, 2);
    write_be_u16(&mut err_db[ep2..], 5, u16::try_from(bo2).expect("cs"));
    write_be_u16(&mut err_db[ep2..], 8, u16::try_from(bo1).expect("p0"));
    write_be_u16(&mut err_db[ep2..], 10, u16::try_from(bo2).expect("p1"));

    // Page 3 (mid): 2 rows matching 10 -> [10, 20], [10, 21]
    let ep3 = 4096 * 2;
    err_db[ep3] = 0x0D;
    let mr1 = [5_u8, 1, 3, 1, 1, 10, 20];
    let mr2 = [5_u8, 2, 3, 1, 1, 10, 21];
    let mo1 = 4096 - mr1.len();
    let mo2 = mo1 - mr2.len();
    err_db[ep3 + mo1..ep3 + 4096].copy_from_slice(&mr1);
    err_db[ep3 + mo2..ep3 + mo1].copy_from_slice(&mr2);
    write_be_u16(&mut err_db[ep3..], 3, 2);
    write_be_u16(&mut err_db[ep3..], 5, u16::try_from(mo2).expect("cs"));
    write_be_u16(&mut err_db[ep3..], 8, u16::try_from(mo1).expect("p0"));
    write_be_u16(&mut err_db[ep3..], 10, u16::try_from(mo2).expect("p1"));

    // Page 4 (leaf): 2 rows matching 20 -> [20, 100], [20, 101]; none matching 21 -> NULL fallback
    let ep4 = 4096 * 3;
    err_db[ep4] = 0x0D;
    let lr1 = [5_u8, 1, 3, 1, 1, 20, 100];
    let lr2 = [5_u8, 2, 3, 1, 1, 20, 101];
    let lo1 = 4096 - lr1.len();
    let lo2 = lo1 - lr2.len();
    err_db[ep4 + lo1..ep4 + 4096].copy_from_slice(&lr1);
    err_db[ep4 + lo2..ep4 + lo1].copy_from_slice(&lr2);
    write_be_u16(&mut err_db[ep4..], 3, 2);
    write_be_u16(&mut err_db[ep4..], 5, u16::try_from(lo2).expect("cs"));
    write_be_u16(&mut err_db[ep4..], 8, u16::try_from(lo1).expect("p0"));
    write_be_u16(&mut err_db[ep4..], 10, u16::try_from(lo2).expect("p1"));

    let edb = SqliteDb::open_bytes(&err_db).expect("open err_db");
    let v0_rows = edb.query(&Query::new("v0").limit(1)).expect("v0 limit 1");
    assert_eq!(v0_rows.len(), 1);
    let tree_rows = edb.scan("v_tree").expect("scan 2-level 1-to-many tree");
    assert_eq!(tree_rows.len(), 4);
    assert_eq!(
        tree_rows[0].values(),
        &[Value::Integer(1), Value::Integer(100)]
    );
    assert_eq!(
        tree_rows[1].values(),
        &[Value::Integer(1), Value::Integer(101)]
    );
    assert_eq!(tree_rows[2].values(), &[Value::Integer(1), Value::Null]);
    assert_eq!(tree_rows[3].values(), &[Value::Integer(2), Value::Null]);
    assert!(matches!(
        edb.scan("v_depth_err"),
        Err(SqliteError::PageOutOfBounds { .. })
    ));
}
