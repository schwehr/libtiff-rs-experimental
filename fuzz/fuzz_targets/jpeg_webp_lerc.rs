// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

use std::path::Path;

use jpeg_rs::{
    ColorSpace, EncodeConfig, decode_raw_mcu, decode_raw_planar, encode_u8, parse_tables_stream,
};
use lerc_rs::{
    AddCompression, LercParameters, compress_tiff_lerc, decode_to_f64_4d, decompress_additional,
    fletcher32, get_data_ranges, parse_blob_info,
};
use libtiff_core::codecs::{Codec, CodecParams, JpegCodec, LercCodec, WebpCodec};
use libtiff_core::common::{OpenOptions, Photometric, SampleFormat, compression};
use webp_rs::{PixelFormat as WebpPixelFormat, encode_lossless_rgba, encode_lossy_rgb};

const MAX_PIXELS: usize = 16_384;
const MAX_MEM: usize = 1024 * 1024;

fn capped_open_options() -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(MAX_MEM as u64),
        max_cumulated_mem_alloc: Some((MAX_MEM * 2) as u64),
        max_compression_ratio: Some(32.0),
        strip_chop: true,
    }
}

fn fuzz_jpeg(data: &[u8]) {
    let opts = jpeg_rs::DecodeOptions {
        max_width: 256,
        max_height: 256,
        max_pixels: MAX_PIXELS,
        max_memory_bytes: MAX_MEM,
        max_components: 4,
        max_scans: 16,
        fancy_upsampling: true,
        strict_restart: false,
        strict: false,
    };
    let _ = jpeg_rs::decode_header(data, &opts);
    let _ = jpeg_rs::decode_with_options(data, &opts);
    let _ = decode_raw_mcu(data, None, &opts);
    let _ = decode_raw_planar(data, None, &opts);
    if let Ok(tables) = parse_tables_stream(data) {
        let _ = jpeg_rs::decode_with_tables(data, &tables, &opts);
    }

    if let Ok(hdr) = jpeg_rs::decode_header(data, &opts)
        && hdr.width > 0
        && hdr.height > 0
        && hdr.width <= 128
        && hdr.height <= 128
        && let Ok(mut params) = CodecParams::for_strip(
            compression::JPEG,
            hdr.width,
            hdr.height,
            8,
            u16::try_from(hdr.components.len().max(1)).unwrap_or(3),
        )
    {
        params.open_options = capped_open_options();
        let mut jc = JpegCodec::new();
        if jc.setup_decode(&params).is_ok() {
            let out_len = (hdr.width as usize)
                .saturating_mul(hdr.height as usize)
                .saturating_mul(hdr.components.len().max(1))
                .min(MAX_MEM);
            let mut out = vec![0u8; out_len];
            let _ = jc.decode_strip_or_tile(&params, data, &mut out);
        }
    }
}

fn fuzz_webp(data: &[u8]) {
    let _ = webp_rs::riff::demux_webp(data);
    let _ = webp_rs::probe_info(data);
    let dec_opts = webp_rs::DecodeOptions {
        bypass_loop_filter: false,
        fancy_upsampling: true,
        max_pixels: MAX_PIXELS as u64,
        max_memory_bytes: Some(MAX_MEM),
        max_single_alloc_bytes: Some(MAX_MEM),
    };
    let _ = webp_rs::decode_with_options(data, WebpPixelFormat::Rgb, &dec_opts);
    let _ = webp_rs::decode_with_options(data, WebpPixelFormat::Rgba, &dec_opts);

    if let Ok(info) = webp_rs::probe_info(data)
        && info.width > 0
        && info.height > 0
        && u64::from(info.width) * u64::from(info.height) <= MAX_PIXELS as u64
    {
        let spp = if info.has_alpha { 4 } else { 3 };
        if let Ok(mut params) =
            CodecParams::for_strip(compression::WEBP, info.width, info.height, 8, spp)
        {
            params.photometric = Photometric::Rgb;
            params.open_options = capped_open_options();
            let mut wc = WebpCodec::new();
            if wc.setup_decode(&params).is_ok() {
                let mut out =
                    vec![0u8; (info.width as usize) * (info.height as usize) * usize::from(spp)];
                let _ = wc.decode_strip_or_tile(&params, data, &mut out);
            }
        }
    }
}

fn fuzz_lerc(data: &[u8]) {
    for add in [
        AddCompression::None,
        AddCompression::Deflate,
        AddCompression::Zstd,
    ] {
        let _ = decompress_additional(data, add, 64 * 1024);
    }

    if let Ok(info) = parse_blob_info(data)
        && info.n_depth > 0
        && info.n_cols > 0
        && info.n_rows > 0
        && info.n_bands > 0
        && info.n_masks <= info.n_bands
        && info
            .n_depth
            .checked_mul(info.n_bands)
            .is_some_and(|n| n <= MAX_PIXELS)
        && let Some(total) = info
            .n_depth
            .checked_mul(info.n_cols)
            .and_then(|v| v.checked_mul(info.n_rows))
            .and_then(|v| v.checked_mul(info.n_bands))
        && total <= MAX_PIXELS
    {
        let _ = get_data_ranges(data, info.n_depth, info.n_bands);
        let n_px = info.n_cols * info.n_rows;
        let mut mask = if info.n_masks > 0 {
            vec![0u8; n_px * info.n_masks]
        } else {
            Vec::new()
        };
        let mut out = vec![0.0f64; total];
        let mut uses_nd = vec![false; info.n_bands];
        let mut nd_vals = vec![0.0f64; info.n_bands];
        let _ = decode_to_f64_4d(
            data,
            info.n_depth,
            info.n_cols,
            info.n_rows,
            info.n_bands,
            info.n_masks,
            (info.n_masks > 0).then_some(mask.as_mut_slice()),
            &mut out,
            &mut uses_nd,
            &mut nd_vals,
        );

        if let (Ok(w), Ok(h), Ok(spp)) = (
            u32::try_from(info.n_cols),
            u32::try_from(info.n_rows),
            u16::try_from(info.n_depth),
        ) && let Ok(mut params) = CodecParams::for_strip(
            compression::LERC,
            w,
            h,
            u16::try_from(info.data_type.byte_size() * 8).unwrap_or(8),
            spp,
        ) {
            params.sample_format = if info.data_type.is_float() {
                SampleFormat::IeeeFp
            } else {
                SampleFormat::Uint
            };
            params.open_options = capped_open_options();
            let mut lc = LercCodec::new();
            if lc.setup_decode(&params).is_ok() {
                let byte_len = total
                    .saturating_mul(info.data_type.byte_size())
                    .min(MAX_MEM);
                let mut raw_out = vec![0u8; byte_len];
                let _ = lc.decode_strip_or_tile(&params, data, &mut raw_out);
            }
        }
    }
}

/// Fuzz entrypoint exercising `jpeg-rs`, `webp-rs`, `lerc-rs`, and their TIFF codec wrappers.
pub fn fuzz_one(data: &[u8]) {
    if data.len() > 1024 * 1024 {
        return;
    }
    fuzz_jpeg(data);
    fuzz_webp(data);
    fuzz_lerc(data);
}

fn build_seeds() -> Vec<Vec<u8>> {
    let mut seeds = vec![Vec::new()];

    let rgb = vec![96u8; 8 * 8 * 3];
    if let Ok(j) = encode_u8(&rgb, &EncodeConfig::new(8, 8, ColorSpace::Rgb)) {
        seeds.push(j);
    }
    if let Ok(w_lossy) = encode_lossy_rgb(&rgb, 8, 8, 75.0) {
        seeds.push(w_lossy);
    }
    let rgba = vec![120u8; 8 * 8 * 4];
    if let Ok(w_lossless) = encode_lossless_rgba(&rgba, 8, 8, 4, true) {
        seeds.push(w_lossless);
    }
    let f_data = vec![1.25f32; 8 * 8];
    if let Ok(lerc_raw) =
        compress_tiff_lerc(&f_data, 1, 8, 8, 1, 0, None, LercParameters::default())
    {
        seeds.push(lerc_raw);
    }
    let lerc_deflate_params = LercParameters {
        add_compression: AddCompression::Deflate,
        ..LercParameters::default()
    };
    if let Ok(lerc_def) = compress_tiff_lerc(&f_data, 1, 8, 8, 1, 0, None, lerc_deflate_params) {
        seeds.push(lerc_def);
    }

    // BUG-CODEC-001 67-byte truncated LERC1 reproducer seed.
    let mut bug_lerc1 = Vec::with_capacity(67);
    bug_lerc1.extend_from_slice(b"CntZImage ");
    bug_lerc1.extend_from_slice(&11i32.to_le_bytes());
    bug_lerc1.extend_from_slice(&8i32.to_le_bytes());
    bug_lerc1.extend_from_slice(&2i32.to_le_bytes());
    bug_lerc1.extend_from_slice(&2i32.to_le_bytes());
    bug_lerc1.extend_from_slice(&0.0f64.to_le_bytes());
    bug_lerc1.extend_from_slice(&[0u8; 16]);
    bug_lerc1.extend_from_slice(&1i32.to_le_bytes());
    bug_lerc1.extend_from_slice(&1i32.to_le_bytes());
    bug_lerc1.extend_from_slice(&1i32.to_le_bytes());
    bug_lerc1.extend_from_slice(&0.0f32.to_le_bytes());
    bug_lerc1.push(0x01);
    seeds.push(bug_lerc1);

    // SAFE-S1T26-W3-002 70-byte LERC2 v4 n_depth=32_000_000 OOM regression seed.
    seeds.push(build_lerc2_depth_bomb_seed());

    seeds
}

fn build_lerc2_depth_bomb_seed() -> Vec<u8> {
    let mut blob = Vec::with_capacity(70);
    blob.extend_from_slice(b"Lerc2 ");
    blob.extend_from_slice(&4i32.to_le_bytes()); // Lerc2V4
    blob.extend_from_slice(&0u32.to_le_bytes()); // checksum placeholder
    blob.extend_from_slice(&1i32.to_le_bytes()); // n_rows
    blob.extend_from_slice(&1i32.to_le_bytes()); // n_cols
    blob.extend_from_slice(&32_000_000i32.to_le_bytes()); // n_depth
    blob.extend_from_slice(&0i32.to_le_bytes()); // num_valid_pixel
    blob.extend_from_slice(&8i32.to_le_bytes()); // micro_block_size
    blob.extend_from_slice(&70i32.to_le_bytes()); // blob_size
    blob.extend_from_slice(&1i32.to_le_bytes()); // data_type = Byte
    blob.extend_from_slice(&0.0f64.to_le_bytes()); // max_z_error
    blob.extend_from_slice(&0.0f64.to_le_bytes()); // z_min
    blob.extend_from_slice(&0.0f64.to_le_bytes()); // z_max
    blob.extend_from_slice(&0i32.to_le_bytes()); // num_bytes_mask
    let csum = fletcher32(&blob[14..]);
    blob[10..14].copy_from_slice(&csum.to_le_bytes());
    blob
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
        return vec![u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0); 32];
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
                let take = other.len().saturating_sub(start).min(64);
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
    let mut rng = XorShift64(0x9E6B_7E5C_1E4C_0005);
    for _ in 0..280 {
        let a = &seeds[rng.next_usize(seeds.len())];
        let b = &seeds[rng.next_usize(seeds.len())];
        let mutated = mutate(a, b, &mut rng);
        fuzz_one(&mutated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lerc2_70_byte_depth_bomb_does_not_oom() {
        let bomb = build_lerc2_depth_bomb_seed();
        assert_eq!(bomb.len(), 70);
        let info = parse_blob_info(&bomb).expect("70-byte LERC2 v4 header parses");
        assert_eq!(info.n_depth, 32_000_000);
        fuzz_one(&bomb);
    }
}
