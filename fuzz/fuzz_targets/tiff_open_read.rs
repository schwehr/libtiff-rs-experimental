// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;

use libtiff_core::common::{OpenOptions, Photometric, PlanarConfig, compression};
use libtiff_core::header::TiffHeader;
use libtiff_core::ifd::{ContainerFormat, IfdReadOptions, read_ifd_tree};
use libtiff_core::io::MemIo;
use libtiff_core::tags::{PrintFlags, TagValue, tag_ids};
use libtiff_core::{TiffFile, format_directory};

const MAX_DECODE_BUF: usize = 256 * 1024;

fn capped_open_options(strip_chop: bool) -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(MAX_DECODE_BUF as u64),
        max_cumulated_mem_alloc: Some((MAX_DECODE_BUF * 4) as u64),
        max_compression_ratio: Some(32.0),
        strip_chop,
    }
}

fn capped_read_options() -> IfdReadOptions {
    IfdReadOptions {
        max_ifd_chain_len: Some(16),
        max_subifd_depth: 6,
        ..IfdReadOptions::default()
    }
}

fn inspect_directory(file: &mut TiffFile<MemIo>) {
    let _ = file.is_tiled();
    let _ = file.is_bigtiff();
    let _ = file.is_big_endian();
    let _ = file.is_byte_swapped();
    let _ = file.is_msb2lsb();
    let _ = file.is_upsampled();
    let _ = file.current_directory();
    let _ = file.current_dir_offset();
    let _ = file.last_directory();

    for &tag in &[
        tag_ids::IMAGEWIDTH,
        tag_ids::IMAGELENGTH,
        tag_ids::BITSPERSAMPLE,
        tag_ids::COMPRESSION,
        tag_ids::PHOTOMETRIC,
        tag_ids::SAMPLESPERPIXEL,
        tag_ids::ROWSPERSTRIP,
        tag_ids::PLANARCONFIG,
        tag_ids::IMAGEDESCRIPTION,
        tag_ids::SUBIFD,
        tag_ids::EXIFIFD,
        tag_ids::GPSIFD,
    ] {
        let _ = file.get_field(tag);
        let _ = file.get_field_defaulted(tag);
    }

    let mut dir_txt = String::new();
    let _ = file.print_directory(&mut dir_txt, PrintFlags::ALL);
    if dir_txt.len() > 4096 {
        dir_txt.truncate(4096);
    }

    if let Ok(n_strips) = file.number_of_strips()
        && !file.is_tiled()
    {
        let cap = file.strip_size().unwrap_or(usize::MAX);
        if cap > 0 && cap <= MAX_DECODE_BUF {
            let mut buf = vec![0u8; cap];
            for s in 0..n_strips.min(4) {
                let _ = file.read_encoded_strip(s, &mut buf);
                let _ = file.read_raw_strip(s, &mut buf);
            }
        }
        if let Ok(scan_sz) = file.scanline_size()
            && scan_sz > 0
            && scan_sz <= MAX_DECODE_BUF
        {
            let mut row_buf = vec![0u8; scan_sz];
            let _ = file.read_scanline(&mut row_buf, 0, 0);
        }
    }

    if let Ok(n_tiles) = file.number_of_tiles()
        && file.is_tiled()
    {
        let cap = file.tile_size().unwrap_or(usize::MAX);
        if cap > 0 && cap <= MAX_DECODE_BUF {
            let mut buf = vec![0u8; cap];
            for t in 0..n_tiles.min(4) {
                let _ = file.read_encoded_tile(t, &mut buf);
                let _ = file.read_raw_tile(t, &mut buf);
            }
        }
    }
}

/// Fuzz entrypoint exercising TIFF header/IFD parsing and multi-mode raster reading.
pub fn fuzz_one(data: &[u8]) {
    if data.len() > 2 * 1024 * 1024 {
        return;
    }
    let _ = TiffHeader::parse_slice(data);

    let io = MemIo::read_only(data.to_vec());
    if let Ok((format, first_off)) = ContainerFormat::read_header(&io)
        && first_off != 0
    {
        let opts = capped_open_options(true);
        let tracker = libtiff_core::AllocTracker::new(&opts);
        if let Ok(nodes) = read_ifd_tree(&io, format, first_off, &tracker, &capped_read_options()) {
            for node in nodes.iter().take(4) {
                let _ = node.ifd.len();
            }
        }
    }

    for mode in ["r", "rc", "rD", "rm"] {
        let strip_chop = !mode.contains('c');
        let io_clone = MemIo::read_only(data.to_vec());
        if let Ok(mut file) = TiffFile::open_with_options(
            io_clone,
            mode,
            capped_open_options(strip_chop),
            capped_read_options(),
        ) {
            let _ = file.number_of_directories();
            let _ = file.read_full_tree();
            for _ in 0..4 {
                inspect_directory(&mut file);
                if !matches!(file.read_directory(), Ok(true)) {
                    break;
                }
            }
            if matches!(file.set_directory(0), Ok(true)) {
                let _ = file.read_sub_ifd(0);
                let _ = file.set_directory(0);
                let _ = file.read_exif_directory();
                let _ = file.set_directory(0);
                let _ = file.read_gps_directory();
                let _ = file.set_directory(0);
                let _ = file.read_interoperability_directory();
            }
            let _ = format_directory(
                &libtiff_core::tags::TagStore::new(libtiff_core::tags::FieldDomain::Main),
                file.field_registry(),
                PrintFlags::NONE,
                None,
            );
            let mut tmp = String::new();
            let _ = writeln!(tmp, "checked");
        }
    }
}

fn build_tiff_seed(bigtiff: bool, big_endian: bool, tiled: bool, scheme: u16) -> Vec<u8> {
    let format = match (bigtiff, big_endian) {
        (false, false) => ContainerFormat::classic_le(),
        (false, true) => ContainerFormat::classic_be(),
        (true, false) => ContainerFormat::bigtiff_le(),
        (true, true) => ContainerFormat::bigtiff_be(),
    };
    let mut file =
        TiffFile::create(MemIo::new(), format, OpenOptions::default()).expect("create seed");
    let _ = file.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]));
    let _ = file.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]));
    let _ = file.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
    let _ = file.set_field(
        tag_ids::SAMPLESPERPIXEL,
        TagValue::Shorts(vec![if scheme == compression::WEBP { 3 } else { 1 }]),
    );
    let photo = if scheme == compression::WEBP {
        Photometric::Rgb as u16
    } else {
        Photometric::MinIsBlack as u16
    };
    let _ = file.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo]));
    let _ = file.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    );
    let _ = file.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![scheme]));
    let _ = file.set_field(tag_ids::IMAGEDESCRIPTION, TagValue::Ascii("seed".into()));
    let spp = if scheme == compression::WEBP { 3 } else { 1 };
    if tiled {
        let _ = file.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]));
        let _ = file.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]));
        let px = vec![0x5Au8; 16 * 16 * spp];
        let _ = file.write_encoded_tile(0, &px);
    } else {
        let _ = file.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]));
        let px = vec![0x3Cu8; 16 * 8 * spp];
        let _ = file.write_encoded_strip(0, &px);
        let _ = file.write_encoded_strip(1, &px);
    }
    let _ = file.write_directory();
    file.close().expect("close seed").into_vec()
}

fn build_seeds() -> Vec<Vec<u8>> {
    let mut seeds = vec![
        Vec::new(),
        b"II*\0".to_vec(),
        b"MM\0*\0\0\0\x08\0\0".to_vec(),
        b"II+\0\x08\0\0\0\x10\0\0\0\0\0\0\0".to_vec(),
        b"EP*\0\0\0\0\0".to_vec(),
        build_tiff_seed(false, false, false, compression::NONE),
        build_tiff_seed(false, true, false, compression::LZW),
        build_tiff_seed(true, false, true, compression::ADOBE_DEFLATE),
        build_tiff_seed(true, true, false, compression::PACKBITS),
        build_tiff_seed(false, false, true, compression::ZSTD),
        build_tiff_seed(false, false, false, compression::LZMA),
        build_tiff_seed(false, false, false, compression::LERC),
        build_tiff_seed(false, false, false, compression::WEBP),
    ];

    // Multi-IFD + EXIF directory seed.
    let mut multi = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("multi seed");
    let _ = multi.create_custom_directory_in(libtiff_core::tags::FieldDomain::Exif);
    let _ = multi.set_field(tag_ids::SOFTWARE, TagValue::Ascii("exif-seed".into()));
    let exif_off = multi.write_custom_directory().expect("write exif");
    let _ = multi.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]));
    let _ = multi.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]));
    let _ = multi.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
    let _ = multi.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
    let _ = multi.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]));
    let _ = multi.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]));
    let _ = multi.set_field(tag_ids::EXIFIFD, TagValue::Ifd8s(vec![exif_off]));
    let _ = multi.write_encoded_strip(0, &[1u8; 16]);
    let _ = multi.write_directory();
    let _ = multi.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]));
    let _ = multi.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
    let _ = multi.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
    let _ = multi.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
    let _ = multi.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]));
    let _ = multi.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]));
    let _ = multi.write_encoded_strip(0, &[9u8; 4]);
    let _ = multi.write_directory();
    seeds.push(multi.close().expect("close multi").into_vec());
    seeds
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            usize::try_from(self.next_u64() % u64::try_from(bound).unwrap_or(1)).unwrap_or(0)
        }
    }
}

fn mutate(base: &[u8], other: &[u8], rng: &mut XorShift64) -> Vec<u8> {
    if base.is_empty() {
        return vec![u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0); 8];
    }
    let mut out = base.to_vec();
    match rng.next_usize(4) {
        0 => {
            for _ in 0..3 {
                let idx = rng.next_usize(out.len());
                let bit = u8::try_from(rng.next_u64() & 7).unwrap_or(0);
                out[idx] ^= 1u8 << bit;
            }
        }
        1 => {
            let new_len = rng.next_usize(out.len() + 1);
            out.truncate(new_len);
        }
        2 => {
            let idx = rng.next_usize(out.len());
            out[idx] = u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0xFF);
        }
        _ => {
            let split_a = rng.next_usize(out.len() + 1);
            out.truncate(split_a);
            if !other.is_empty() {
                let start_b = rng.next_usize(other.len());
                let take = other.len().saturating_sub(start_b).min(64);
                out.extend_from_slice(&other[start_b..start_b + take]);
            }
        }
    }
    out
}

fn run_path(path: &Path) {
    if path.is_file() {
        if let Ok(bytes) = std::fs::read(path) {
            fuzz_one(&bytes);
        }
    } else if path.is_dir()
        && let Ok(entries) = std::fs::read_dir(path)
    {
        for entry in entries.flatten() {
            run_path(&entry.path());
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !args.is_empty() {
        for arg in args {
            run_path(Path::new(&arg));
        }
        return;
    }

    let seeds = build_seeds();
    for s in &seeds {
        fuzz_one(s);
    }
    let mut rng = XorShift64(0x71FF_0001_5EED_CAFE);
    for _ in 0..280 {
        let a = &seeds[rng.next_usize(seeds.len())];
        let b = &seeds[rng.next_usize(seeds.len())];
        let mutated = mutate(a, b, &mut rng);
        fuzz_one(&mutated);
    }
}
