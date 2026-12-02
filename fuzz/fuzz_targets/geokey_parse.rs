// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Clean-room fuzz target for `GeoKeyDirectory`, `GeoDoubleParams`, `GeoAsciiParams`,
//! and raw TIFF-embedded `GeoTIFF` directory parsing.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;

use libgeotiff_core::normalize::{
    gtif_get_defn_with_context, gtif_get_proj4_defn, gtif_print_defn_with_context,
};
use libgeotiff_core::{
    GeoTiff, GeoTiffHost, MemoryTiffHost, SimpleTags, TagData, TiffFileHost,
    active_transform_method, format_geotiff_directory, image_to_pcs, pcs_to_image, raster_type,
    tags,
};
use libtiff_core::{IfdReadOptions, MemIo, OpenOptions, TagValue, TiffFile};
use proj_lite_rs::ProjContext;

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
            vec![0u8; 16]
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

fn exercise_gtif(gtif: &mut GeoTiff<'_>) {
    let _ = gtif.directory_info();
    let keys: Vec<u16> = gtif.keys().map(|(k, _)| k).collect();
    let mut cbuf = [0u8; 64];
    for key in keys {
        let _ = gtif.key_info(key);
        let _ = gtif.key_get(key, 0, 8);
        let _ = gtif.key_get_short(key, 0, 4);
        let _ = gtif.key_get_double(key, 0, 4);
        let _ = gtif.key_get_ascii(key);
        let _ = gtif.key_get_ascii_c_buf(key, &mut cbuf);
    }
    let _ = raster_type(gtif);
    let _ = active_transform_method(gtif.host_mut());
    let _ = image_to_pcs(gtif.host_mut(), 1.0, 2.0);
    let _ = pcs_to_image(gtif.host_mut(), 500_000.0, 4_200_000.0);
    let _ = format_geotiff_directory(gtif.host_mut(), 0);

    let ctx = ProjContext::without_database();
    let defn = gtif_get_defn_with_context(gtif, &ctx);
    let _ = gtif_get_proj4_defn(&defn);
    let _ = gtif_print_defn_with_context(Some(gtif), &defn, &ctx);
    let _ = gtif.write_keys();
}

/// Fuzz entrypoint exercising `GeoKeyDirectory` / `GeoDoubleParams` / `GeoAsciiParams`
/// parsing across `MemoryTiffHost`, `SimpleTags`, and raw TIFF `TiffFileHost`.
pub fn fuzz_one(data: &[u8]) {
    let flags = data.first().copied().unwrap_or(0);
    let body = data.get(1..).unwrap_or(&[]);
    let dir_end = body.len() / 2;
    let dbl_end = dir_end + (body.len() - dir_end) / 2;

    let shorts: Vec<u16> = body[..dir_end]
        .chunks_exact(2)
        .map(|c| {
            if (flags & 1) == 0 {
                u16::from_le_bytes([c[0], c[1]])
            } else {
                u16::from_be_bytes([c[0], c[1]])
            }
        })
        .collect();
    let doubles: Vec<f64> = body[dir_end..dbl_end]
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect();
    let ascii = body[dbl_end..].to_vec();

    // 1. MemoryTiffHost with raw tag slices
    let mut mem = MemoryTiffHost::new();
    if (flags & 2) != 0 {
        let _ = mem.set_tag(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            TagData::Byte(body[..dir_end].to_vec()),
        );
    } else {
        let _ = mem.set_tag(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            TagData::Short(shorts.clone()),
        );
    }
    if !doubles.is_empty() {
        let _ = mem.set_tag(
            tags::TIFFTAG_GEODOUBLEPARAMS,
            TagData::Double(doubles.clone()),
        );
    }
    if !ascii.is_empty() {
        let _ = mem.set_tag(tags::TIFFTAG_GEOASCIIPARAMS, TagData::Ascii(ascii.clone()));
    }
    if (flags & 4) != 0 {
        let _ = mem.set_tag(
            tags::TIFFTAG_GEOPIXELSCALE,
            TagData::Double(vec![10.0, 10.0, 0.0]),
        );
        let _ = mem.set_tag(
            tags::TIFFTAG_GEOTIEPOINTS,
            TagData::Double(vec![0.0, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0]),
        );
    }
    if let Ok(mut gtif) = GeoTiff::new_with_error_handler(mem, Some(Box::new(|_, _| {}))) {
        exercise_gtif(&mut gtif);
    }

    // 2. SimpleTags path
    let mut st = SimpleTags::create();
    let _ = st.set_shorts(tags::TIFFTAG_GEOKEYDIRECTORY, &shorts);
    if !doubles.is_empty() {
        let _ = st.set_doubles(tags::TIFFTAG_GEODOUBLEPARAMS, &doubles);
    }
    if !ascii.is_empty() {
        let _ = st.set_ascii_bytes(tags::TIFFTAG_GEOASCIIPARAMS, &ascii);
    }
    if let Ok(mut gtif) = GeoTiff::new(&mut st) {
        exercise_gtif(&mut gtif);
    }

    // 3. Full binary TIFF + TiffFileHost path (memory-budget bounded)
    let opts = OpenOptions {
        max_single_mem_alloc: Some(1024 * 1024),
        max_cumulated_mem_alloc: Some(2 * 1024 * 1024),
        ..OpenOptions::default()
    };
    if let Ok(mut tif) = TiffFile::open_with_options(
        MemIo::from_vec(data.to_vec()),
        "r",
        opts,
        IfdReadOptions::default(),
    ) && let Ok(mut gtif) = GeoTiff::new(TiffFileHost(&mut tif))
    {
        exercise_gtif(&mut gtif);
    }
}

fn build_tiff_seed() -> Vec<u8> {
    let mut tif = TiffFile::open(MemIo::new(), "w").expect("open MemIo");
    let _ = tif.set_field(256, TagValue::Longs(vec![4]));
    let _ = tif.set_field(257, TagValue::Longs(vec![4]));
    let _ = tif.set_field(258, TagValue::Shorts(vec![8]));
    let _ = tif.set_field(259, TagValue::Shorts(vec![1]));
    let _ = tif.set_field(262, TagValue::Shorts(vec![1]));
    let _ = tif.set_field(277, TagValue::Shorts(vec![1]));
    let _ = tif.set_field(278, TagValue::Longs(vec![4]));
    let _ = tif.set_field(284, TagValue::Shorts(vec![1]));
    {
        let mut gtif = GeoTiff::new(TiffFileHost(&mut tif)).expect("init GeoTiff");
        let _ = gtif.set_version_1_1();
        let _ = gtif.key_set_short(1024, 1);
        let _ = gtif.key_set_short(1025, 1);
        let _ = gtif.key_set_short(3072, 32610);
        let _ = gtif.key_set_ascii(1026, "FuzzSeed");
        let _ = gtif.key_set_doubles(2062, &[0.0, 0.0, 0.0]);
        let _ = gtif.write_keys();
    }
    let _ = tif.write_encoded_strip(0, &[0u8; 16]);
    tif.close().expect("flush").into_vec()
}

fn seed_corpus() -> Vec<Vec<u8>> {
    let mut dir_bytes = vec![0u8];
    for s in [
        1_u16, 1, 1, 3, 1024, 0, 1, 1, 1026, 34737, 5, 0, 3072, 0, 1, 32610,
    ] {
        dir_bytes.extend_from_slice(&s.to_le_bytes());
    }
    dir_bytes.extend_from_slice(b"ABCD|\0");

    let mut multi_short = vec![4u8];
    for s in [1_u16, 1, 0, 1, 40000, 34735, 3, 8, 10, 20, 30] {
        multi_short.extend_from_slice(&s.to_le_bytes());
    }

    vec![
        Vec::new(),
        vec![0, 1, 0, 1, 0, 0, 0, 0, 0],
        dir_bytes,
        multi_short,
        build_tiff_seed(),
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
        let mut rng = SplitMix64(0x6E0F_0001_2026_1124);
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
    println!("geokey_parse: executed {executed} inputs cleanly");
}
