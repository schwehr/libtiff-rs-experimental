// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

use std::path::Path;

use deflate_rs::{
    LibdeflateDecompressor, deflate_decompress_with_limit, gzip_decompress_with_limit,
    zlib_compress, zlib_decompress_with_limit,
};
use jbig1_rs::{Bih, DecodeLimits, decode_bie_with_options, decode_t85_strip, encode_t85_strip};
use libtiff_core::codecs::{Codec, CodecParams, DeflateCodec, JbigCodec, LzmaCodec, ZstdCodec};
use libtiff_core::common::{FillOrder, OpenOptions, compression};
use lzma2_rs::{
    Lzma2DecodeOptions, Lzma2Decoder, StreamAction, XzDecodeOptions, compress as xz_compress,
    decompress_with_options as xz_decompress,
};
use zstd_rs::{
    DecompressOptions as ZstdDecodeOptions, Dictionary as ZstdDictionary,
    compress as zstd_compress, decompress_with_dict_and_limit,
    decompress_with_options as zstd_decompress, find_frame_compressed_size, frame_content_size,
    parse_frame_header,
};

const MAX_OUT: usize = 65_536;
const MAX_DICT: usize = 256 * 1024;

fn capped_open_options() -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(MAX_OUT as u64),
        max_cumulated_mem_alloc: Some((MAX_OUT * 4) as u64),
        max_compression_ratio: Some(64.0),
        strip_chop: true,
    }
}

fn fuzz_zstd(data: &[u8], out: &mut [u8]) {
    let _ = parse_frame_header(data);
    let _ = find_frame_compressed_size(data);
    let _ = frame_content_size(data);
    let z_opts = ZstdDecodeOptions {
        max_window_size: MAX_DICT as u64,
        max_output_size: Some(MAX_OUT),
        verify_checksum: true,
    };
    let _ = zstd_decompress(data, z_opts);
    if ZstdDictionary::parse(data).is_ok() {
        let _ = decompress_with_dict_and_limit(data, data, MAX_OUT);
    }

    let mut zc = ZstdCodec::new();
    let mut params = CodecParams::for_strip(compression::ZSTD, 64, 4, 8, 1)
        .unwrap_or_else(|_| CodecParams::default());
    params.open_options = capped_open_options();
    if zc.setup_decode(&params).is_ok() {
        let _ = zc.decode_strip_or_tile(&params, data, &mut out[..256]);
    }
}

fn fuzz_lzma(data: &[u8], out: &mut [u8]) {
    let xz_opts = XzDecodeOptions {
        max_dict_size: u32::try_from(MAX_DICT).unwrap_or(u32::MAX),
        max_output_size: Some(MAX_OUT),
        ..XzDecodeOptions::default()
    };
    let _ = xz_decompress(data, &xz_opts);

    let l2_opts = Lzma2DecodeOptions {
        max_dict_size: u32::try_from(MAX_DICT).unwrap_or(u32::MAX),
        max_output_size: Some(MAX_OUT),
    };
    if let Ok(mut dec) = Lzma2Decoder::with_options(4096, l2_opts) {
        let _ = dec.decompress(data, out, StreamAction::Finish);
    }

    let mut lc = LzmaCodec::new();
    let mut params = CodecParams::for_strip(compression::LZMA, 64, 4, 8, 1)
        .unwrap_or_else(|_| CodecParams::default());
    params.open_options = capped_open_options();
    if lc.setup_decode(&params).is_ok() {
        let _ = lc.decode_strip_or_tile(&params, data, &mut out[..256]);
    }
}

fn fuzz_jbig_and_deflate(data: &[u8], out: &mut [u8]) {
    let limits = DecodeLimits {
        max_width: 256,
        max_height: 256,
        max_total_pixels: 16_384,
        max_planes: 4,
        max_layers: 4,
        max_alloc_bytes: MAX_DICT,
    };
    let _ = Bih::from_bytes(data, &limits);
    let _ = decode_bie_with_options(data, &limits, None);
    let _ = decode_t85_strip(data, 64, 8);

    let mut jc = JbigCodec::new();
    for fo in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
        let mut params = CodecParams::for_strip(compression::JBIG, 64, 8, 1, 1)
            .unwrap_or_else(|_| CodecParams::default());
        params.fill_order = fo;
        params.open_options = capped_open_options();
        if jc.setup_decode(&params).is_ok() {
            let _ = jc.decode_strip_or_tile(&params, data, &mut out[..64]);
        }
    }

    let _ = zlib_decompress_with_limit(data, MAX_OUT);
    let _ = deflate_decompress_with_limit(data, MAX_OUT);
    let _ = gzip_decompress_with_limit(data, MAX_OUT);
    let mut ldec = LibdeflateDecompressor::new();
    let _ = ldec.zlib_decompress_ex(data, out);

    let mut dc = DeflateCodec::adobe_deflate();
    let mut params = CodecParams::for_strip(compression::ADOBE_DEFLATE, 64, 4, 8, 1)
        .unwrap_or_else(|_| CodecParams::default());
    params.open_options = capped_open_options();
    if dc.setup_decode(&params).is_ok() {
        let _ = dc.decode_strip_or_tile(&params, data, &mut out[..256]);
    }
}

/// Fuzz entrypoint exercising `zstd-rs`, `lzma2-rs`, `jbig1-rs`, `deflate-rs`, and TIFF codecs.
pub fn fuzz_one(data: &[u8]) {
    if data.len() > 1024 * 1024 {
        return;
    }
    let mut out = vec![0u8; MAX_OUT];
    fuzz_zstd(data, &mut out);
    fuzz_lzma(data, &mut out);
    fuzz_jbig_and_deflate(data, &mut out);
}

fn build_seeds() -> Vec<Vec<u8>> {
    let mut seeds = vec![Vec::new()];
    let sample = vec![0x42u8; 256];
    if let Ok(z) = zstd_compress(&sample, 3) {
        seeds.push(z);
    }
    if let Ok(x) = xz_compress(&sample, 1) {
        seeds.push(x);
    }
    if let Ok(zl) = zlib_compress(&sample, 6) {
        seeds.push(zl);
    }
    let bilevel = vec![0x5Au8; 8 * 8];
    if let Ok(bie) = encode_t85_strip(&bilevel, 64, 8, false, false) {
        seeds.push(bie.iter().map(|b| b.reverse_bits()).collect());
        seeds.push(bie);
    }
    // BUG-CODEC-002 27-byte JBIG abort reproducer seed.
    seeds.push(vec![
        0, 0, 1, 0, 255, 5, 0, 0, 0, 17, 0, 0, 252, 11, 0, 0, 0, 51, 0, 0, 0, 2, 8, 0, 13, 40, 255,
    ]);
    // BUG-CODEC-003 fixed Huffman illegal 286/287 raw stream.
    seeds.push(vec![0x4B, 0x1C, 0x03, 0x00]);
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
        return vec![u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0); 28];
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
            let split = rng.next_usize(out.len() + 1);
            out.truncate(split);
            if !other.is_empty() {
                let start = rng.next_usize(other.len());
                let take = other.len().saturating_sub(start).min(48);
                out.extend_from_slice(&other[start..start + take]);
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
    let mut rng = XorShift64(0x257D_12AA_7B16_0006);
    for _ in 0..280 {
        let a = &seeds[rng.next_usize(seeds.len())];
        let b = &seeds[rng.next_usize(seeds.len())];
        let mutated = mutate(a, b, &mut rng);
        fuzz_one(&mutated);
    }
}
