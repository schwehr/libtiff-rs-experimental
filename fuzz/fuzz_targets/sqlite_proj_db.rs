// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Clean-room fuzz target for `sqlite3_readonly_rs::SqliteDb::open_bytes`,
//! header/varint decoding, and `proj_lite_rs::ProjDb::open_bytes` / `ProjContext::from_db_bytes`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;

use proj_lite_rs::{
    PjCategory, ProjContext, ProjDb, gtif_get_gcs_info, gtif_get_pcs_info, proj_create,
    proj_create_from_database,
};
use sqlite3_readonly_rs::varint::{decode_varint, decode_varint_i64};
use sqlite3_readonly_rs::{DatabaseHeader, Query, SqliteDb, Value};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn mutate(&mut self, seed: &[u8], max_len: usize) -> Vec<u8> {
        let mut out = if seed.is_empty() {
            vec![0u8; 100]
        } else {
            seed.to_vec()
        };
        let n_ops = 1 + usize::try_from(self.next() % 8).unwrap_or(1);
        for _ in 0..n_ops {
            match self.next() % 4 {
                0 => {
                    let i = usize::try_from(self.next()).unwrap_or(0) % out.len();
                    out[i] ^= u8::try_from(self.next() & 0xFF).unwrap_or(1);
                }
                1 if out.len() < max_len => {
                    let i = usize::try_from(self.next()).unwrap_or(0) % (out.len() + 1);
                    out.insert(i, u8::try_from(self.next() & 0xFF).unwrap_or(0));
                }
                2 if out.len() > 1 => {
                    let i = usize::try_from(self.next()).unwrap_or(0) % out.len();
                    out.remove(i);
                }
                _ => {
                    let n = usize::try_from(self.next()).unwrap_or(0) % (out.len() + 1);
                    out.truncate(n.max(1));
                }
            }
        }
        out
    }
}

/// Fuzz entrypoint exercising `sqlite3_readonly_rs` (`DatabaseHeader`, varint,
/// `SqliteDb::open_bytes`, `Query`) and `proj_lite_rs` (`ProjDb::open_bytes`,
/// `ProjContext::from_db_bytes`).
pub fn fuzz_one(data: &[u8]) {
    let _ = decode_varint(data);
    let _ = decode_varint_i64(data);
    let _ = DatabaseHeader::parse(data);

    if let Ok(db) = SqliteDb::open_bytes_with_cache(data, 64) {
        let _ = db.header();
        let _ = db.cache_stats();
        let tables: Vec<_> = db.schema().tables().take(8).collect();
        for tbl in tables {
            let _ = db.columns(&tbl.name);
            let q = Query::new(&tbl.name).limit(8);
            let _ = db.explain(&q);
            let _ = db.query(&q);
            if !tbl.without_rowid {
                let _ = db.get_by_rowid(&tbl.name, 1);
            }
            if tbl.pk_columns.len() == 2 {
                let _ = db.get_by_pk(
                    &tbl.name,
                    &[
                        Value::Text("EPSG".to_owned()),
                        Value::Text("4326".to_owned()),
                    ],
                );
            }
        }
    }

    if let Ok(pdb) = ProjDb::open_bytes(data) {
        let _ = pdb.metadata();
        let _ = pdb.get_uom("EPSG", "9001");
        let _ = pdb.get_ellipsoid("EPSG", "7030");
        let _ = pdb.get_prime_meridian("EPSG", "8901");
        let _ = pdb.get_geodetic_datum("EPSG", "6326");
        let _ = pdb.get_geodetic_crs("EPSG", "4326");
        let _ = pdb.get_projected_crs("EPSG", "32610");
        let _ = pdb.get_vertical_crs("EPSG", "5703");
        let _ = pdb.get_compound_crs("EPSG", "5498");
        let _ = pdb.get_conversion("EPSG", "16010");
    }

    if let Ok(ctx) = ProjContext::from_db_bytes(data) {
        let _ = proj_create_from_database(&ctx, "EPSG", "4326", PjCategory::Crs, false);
        let _ = proj_create(&ctx, "EPSG:32610");
        let _ = gtif_get_pcs_info(&ctx, 32610);
        let _ = gtif_get_gcs_info(&ctx, 4326);
    }
}

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    if v < 0x80 {
        out.push(u8::try_from(v).unwrap_or(0));
        return;
    }
    let mut tmp = [0u8; 9];
    let mut len = 0usize;
    while v >= 0x80 && len < 8 {
        tmp[len] = u8::try_from(v & 0x7F).unwrap_or(0);
        v >>= 7;
        len += 1;
    }
    tmp[len] = u8::try_from(v & 0x7F).unwrap_or(0);
    len += 1;
    for i in (0..len).rev() {
        let cont = if i > 0 { 0x80 } else { 0 };
        out.push(tmp[i] | cont);
    }
}

fn build_sqlite_seed(page_type: u8, with_cell: bool) -> Vec<u8> {
    let mut page = vec![0u8; 1024];
    page[0..16].copy_from_slice(b"SQLite format 3\0");
    page[16..18].copy_from_slice(&1024_u16.to_be_bytes());
    page[18] = 1;
    page[19] = 1;
    page[21] = 64;
    page[22] = 32;
    page[23] = 32;
    page[28..32].copy_from_slice(&1_u32.to_be_bytes());
    page[44..48].copy_from_slice(&4_u32.to_be_bytes());
    page[56..60].copy_from_slice(&1_u32.to_be_bytes());

    page[100] = page_type;
    if with_cell && page_type == 0x0D {
        // One sqlite_schema leaf row: ('table','t','t',2,'CREATE TABLE t(a INT, b TEXT)')
        let mut rec = Vec::new();
        let ddl = b"CREATE TABLE t(a INT, b TEXT)";
        let mut hdr = vec![0u8]; // patched below
        encode_varint(u64::try_from(13 + 2 * 5).unwrap_or(13), &mut hdr); // 'table'
        encode_varint(15, &mut hdr); // 't'
        encode_varint(15, &mut hdr); // 't'
        encode_varint(1, &mut hdr); // rootpage = 2 (1-byte signed int)
        encode_varint(u64::try_from(13 + 2 * ddl.len()).unwrap_or(13), &mut hdr);
        hdr[0] = u8::try_from(hdr.len()).unwrap_or(6);
        rec.extend_from_slice(&hdr);
        rec.extend_from_slice(b"tablett");
        rec.push(2);
        rec.extend_from_slice(ddl);

        let mut cell = Vec::new();
        encode_varint(u64::try_from(rec.len()).unwrap_or(0), &mut cell);
        encode_varint(1, &mut cell); // rowid = 1
        cell.extend_from_slice(&rec);

        let cell_off = 1024 - cell.len();
        page[cell_off..1024].copy_from_slice(&cell);
        page[103..105].copy_from_slice(&1_u16.to_be_bytes());
        page[105..107].copy_from_slice(&u16::try_from(cell_off).unwrap_or(512).to_be_bytes());
        page[108..110].copy_from_slice(&u16::try_from(cell_off).unwrap_or(512).to_be_bytes());
    } else {
        page[105..107].copy_from_slice(&1024_u16.to_be_bytes());
    }
    page
}

fn seed_corpus() -> Vec<Vec<u8>> {
    let mut seeds = vec![
        Vec::new(),
        b"SQLite format 3\0".to_vec(),
        build_sqlite_seed(0x0D, false),
        build_sqlite_seed(0x0D, true),
        build_sqlite_seed(0x05, false),
        build_sqlite_seed(0x0A, false),
    ];
    let proj_db = Path::new("/usr/share/proj/proj.db");
    if proj_db.is_file()
        && let Ok(bytes) = fs::read(proj_db)
    {
        // Exercise the real proj.db once directly and include its header+page prefix for mutations
        fuzz_one(&bytes);
        seeds.push(bytes[..bytes.len().min(8192)].to_vec());
    }
    seeds
}

fn visit_path(path: &Path, count: &mut usize) {
    if path.is_dir() {
        if let Ok(rd) = fs::read_dir(path) {
            let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
            entries.sort_by_key(fs::DirEntry::path);
            for entry in entries {
                visit_path(&entry.path(), count);
            }
        }
    } else if let Ok(bytes) = fs::read(path) {
        fuzz_one(&bytes);
        *count += 1;
    }
}

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let mut executed = 0usize;
    if args.is_empty() {
        let seeds = seed_corpus();
        for s in &seeds {
            fuzz_one(s);
            executed += 1;
        }
        let mut rng = SplitMix64(0x5A17_DB22_2026_1124);
        for i in 0..300usize {
            let mutated = rng.mutate(&seeds[i % seeds.len()], 8192);
            fuzz_one(&mutated);
            executed += 1;
        }
    } else {
        for arg in args {
            visit_path(Path::new(&arg), &mut executed);
        }
    }
    println!("sqlite_proj_db: executed {executed} inputs cleanly");
}
