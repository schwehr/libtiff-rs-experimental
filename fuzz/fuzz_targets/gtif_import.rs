// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Clean-room fuzz target for `gtif_import` (`listgeo` / `geotifcp -g` metadata text),
//! `GTIFPrint` round-tripping, symbolic dictionary code lookup, angular parsing,
//! and `PROJ.4` / WKT text parsers.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;

use libgeotiff_core::dict::{
    GeoKeyEntry, GeoTiffMetadata, GeoTiffVersion, gtif_import, gtif_import_lines, gtif_print,
    key_code, key_ids, tag_code, type_code, value_code,
};
use libgeotiff_core::normalize::{
    gtif_angle_string_to_dd_with_context, gtif_get_defn_with_context, gtif_get_proj4_defn,
    gtif_print_defn_with_context, gtif_set_from_proj4,
};
use libgeotiff_core::{GeoKeyValue, GeoTiff, SimpleTags, tags};
use proj_lite_rs::{Proj4Def, ProjContext, WktCrs, WktNode, proj_create};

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
            vec![b'a']
        } else {
            seed.to_vec()
        };
        let n_ops = 1 + usize::try_from(self.next() % 6).unwrap_or(1);
        for _ in 0..n_ops {
            match self.next() % 4 {
                0 => {
                    let i = usize::try_from(self.next()).unwrap_or(0) % out.len();
                    out[i] ^= u8::try_from(self.next() & 0xFF).unwrap_or(1);
                }
                1 if out.len() < max_len => {
                    let i = usize::try_from(self.next()).unwrap_or(0) % (out.len() + 1);
                    out.insert(i, u8::try_from(self.next() & 0x7F).unwrap_or(b' '));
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

fn populate_from_metadata(meta: &GeoTiffMetadata, ctx: &ProjContext) {
    let mut st = SimpleTags::create();
    if let Some(ref s) = meta.pixel_scale {
        let _ = st.set_doubles(tags::TIFFTAG_GEOPIXELSCALE, s);
    }
    if let Some(ref t) = meta.tiepoints {
        let _ = st.set_doubles(tags::TIFFTAG_GEOTIEPOINTS, t);
    }
    if let Some(ref m) = meta.transformation {
        let _ = st.set_doubles(tags::TIFFTAG_GEOTRANSMATRIX, m);
    }
    if let Ok(mut gtif) = GeoTiff::new(&mut st) {
        let _ = gtif.set_version_numbers(
            meta.version.version,
            meta.version.key_revision,
            meta.version.minor_revision,
        );
        for entry in &meta.keys {
            match &entry.value {
                libgeotiff_core::dict::GeoKeyValue::Short(v) => {
                    let _ = gtif.key_set(entry.key, GeoKeyValue::Short(v.clone()));
                }
                libgeotiff_core::dict::GeoKeyValue::Double(v) => {
                    let _ = gtif.key_set(entry.key, GeoKeyValue::Double(v.clone()));
                }
                libgeotiff_core::dict::GeoKeyValue::Ascii(s) => {
                    let _ = gtif.key_set(entry.key, GeoKeyValue::Ascii(s.as_bytes().to_vec()));
                }
                libgeotiff_core::dict::GeoKeyValue::Other { .. } => {}
            }
        }
        let _ = gtif.write_keys();
        let defn = gtif_get_defn_with_context(&gtif, ctx);
        let _ = gtif_get_proj4_defn(&defn);
        let _ = gtif_print_defn_with_context(Some(&gtif), &defn, ctx);
    }
}

/// Fuzz entrypoint exercising `gtif_import`, `gtif_print`, symbolic code lookups,
/// DMS angle parsing, and `PROJ.4` / WKT parsing.
pub fn fuzz_one(data: &[u8]) {
    let text = String::from_utf8_lossy(data);
    let ctx = ProjContext::without_database();

    if let Ok(meta) = gtif_import(&text) {
        let printed = gtif_print(&meta);
        let _ = gtif_import(&printed);
        populate_from_metadata(&meta, &ctx);
    }

    let crlf = text.replace('\n', "\r\n");
    let lines: Vec<&str> = crlf.split('\n').collect();
    let _ = gtif_import_lines(lines);

    // Dictionary code lookup & DMS / PROJ.4 / WKT parsers
    let _ = key_code(&text);
    let _ = tag_code(&text);
    let _ = type_code(&text);
    let _ = value_code(key_ids::GTModelTypeGeoKey, &text);
    let _ = value_code(key_ids::ProjCoordTransGeoKey, &text);
    let _ = gtif_angle_string_to_dd_with_context(&ctx, &text, 9102);

    let _ = Proj4Def::parse(&text);
    let _ = WktNode::parse(&text);
    let _ = WktCrs::parse(&text);
    let _ = proj_create(&ctx, &text);
    if let Ok(mut gtif) = GeoTiff::new(SimpleTags::create()) {
        let _ = gtif_set_from_proj4(&mut gtif, &text);
    }
}

fn seed_corpus() -> Vec<Vec<u8>> {
    let mut m1 = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_1,
        tiepoints: Some(vec![0.0, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0]),
        pixel_scale: Some(vec![10.0, 10.0, 0.0]),
        ..GeoTiffMetadata::default()
    };
    m1.set_key(GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1));
    m1.set_key(GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 1));
    m1.set_key(GeoKeyEntry::short(key_ids::ProjectedCRSGeoKey, 32610));
    m1.set_key(GeoKeyEntry::ascii(
        key_ids::GTCitationGeoKey,
        "Seed OGC 1.1",
    ));
    m1.set_key(GeoKeyEntry::double(
        key_ids::GeogTOWGS84GeoKey,
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ));

    let mut m2 = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        transformation: Some(vec![
            10.0,
            0.0,
            0.0,
            500_000.0, //
            0.0,
            -10.0,
            0.0,
            4_200_000.0, //
            0.0,
            0.0,
            0.0,
            0.0, //
            0.0,
            0.0,
            0.0,
            1.0,
        ]),
        ..GeoTiffMetadata::default()
    };
    m2.set_key(GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 2));
    m2.set_key(GeoKeyEntry::short(key_ids::GeographicTypeGeoKey, 4326));

    vec![
        Vec::new(),
        gtif_print(&m1).into_bytes(),
        gtif_print(&m2).into_bytes(),
        b"+proj=utm +zone=10 +datum=WGS84 +units=m".to_vec(),
        b"GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]]".to_vec(),
        b"Geotiff_Information:\nVersion: 1\nKey_Revision: 1.1\nTagged_Information:\nEnd_Of_Tags.\nKeyed_Information:\nEnd_Of_Keys.\nEnd_Of_Geotiff.\n".to_vec(),
    ]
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
        let mut rng = SplitMix64(0x1357_2468_2026_1124);
        for i in 0..320usize {
            let mutated = rng.mutate(&seeds[i % seeds.len()], 2048);
            fuzz_one(&mutated);
            executed += 1;
        }
    } else {
        for arg in args {
            visit_path(Path::new(&arg), &mut executed);
        }
    }
    println!("gtif_import: executed {executed} inputs cleanly");
}
