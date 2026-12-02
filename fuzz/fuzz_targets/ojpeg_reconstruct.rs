// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

use std::path::Path;

use jpeg_rs::{ColorSpace, EncodeConfig, EncodingMode, encode_u8};
use libtiff_core::TiffFile;
use libtiff_core::codec_bridge::{CodecOptionValue, RasterCodec};
use libtiff_core::codecs::{Codec, CodecParams, OjpegCodec};
use libtiff_core::common::{OpenOptions, Photometric, PlanarConfig, compression};
use libtiff_core::ifd::IfdReadOptions;
use libtiff_core::io::MemIo;
use libtiff_core::tags::tag_ids;

const MAX_BUF: usize = 64 * 1024;

fn capped_open_options() -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(MAX_BUF as u64),
        max_cumulated_mem_alloc: Some((MAX_BUF * 4) as u64),
        max_compression_ratio: Some(32.0),
        strip_chop: true,
    }
}

/// Fuzz entrypoint exercising `OjpegCodec` stream reconstruction and OJPEG TIFF decoding.
pub fn fuzz_one(data: &[u8]) {
    if data.len() > 1024 * 1024 {
        return;
    }

    let w = u32::from(data.first().copied().unwrap_or(8) & 0x3F).max(1);
    let h = u32::from(data.get(1).copied().unwrap_or(8) & 0x3F).max(1);
    let spp = if data.get(2).copied().unwrap_or(3) & 1 == 0 {
        1
    } else {
        3
    };
    let photo = match data.get(3).copied().unwrap_or(0) % 3 {
        0 => Photometric::MinIsBlack,
        1 => Photometric::Rgb,
        _ => Photometric::YCbCr,
    };
    let color_mode = i32::from(data.get(4).copied().unwrap_or(0) & 1);

    let mut codec = OjpegCodec::new();
    let _ = codec.set_option(
        tag_ids::JPEGPROC,
        &CodecOptionValue::U32(if data.get(5).copied().unwrap_or(0) & 1 == 0 {
            1
        } else {
            14
        }),
    );
    let _ = codec.set_option(tag_ids::JPEGCOLORMODE, &CodecOptionValue::I32(color_mode));
    let _ = codec.set_option(
        tag_ids::JPEGRESTARTINTERVAL,
        &CodecOptionValue::U32(u32::from(data.get(6).copied().unwrap_or(0) & 7)),
    );

    if data.len() >= 128 {
        let _ = codec.set_q_tables(vec![data[8..72].to_vec()]);
        let split = 72 + ((usize::from(data[7]) % 40) + 16).min(data.len() - 72);
        let payload = &data[split..];
        let mut params = CodecParams::for_strip(compression::OJPEG, w, h, 8, spp)
            .unwrap_or_else(|_| CodecParams::default());
        params.photometric = photo;
        params.planar_config = PlanarConfig::Contig;
        params.open_options = capped_open_options();

        let _ = codec.reconstruct_jpeg_stream(&params, payload, h);
        if codec.setup_decode(&params).is_ok() {
            let mut out = vec![0u8; (w as usize) * (h as usize) * usize::from(spp)];
            let _ = codec.decode_strip_or_tile(&params, payload, &mut out);
        }

        let mut jif_codec = codec.clone();
        jif_codec.set_jif_stream(data[..split].to_vec());
        let _ = jif_codec.reconstruct_jpeg_stream(&params, payload, h);
    }

    let mut direct_params = CodecParams::for_strip(compression::OJPEG, w, h, 8, spp)
        .unwrap_or_else(|_| CodecParams::default());
    direct_params.photometric = photo;
    direct_params.open_options = capped_open_options();
    let _ = codec.reconstruct_jpeg_stream(&direct_params, data, h);
    if codec.setup_decode(&direct_params).is_ok() {
        let mut out = vec![0u8; (w as usize) * (h as usize) * usize::from(spp)];
        let _ = codec.decode_strip_or_tile(&direct_params, data, &mut out);
    }

    // Also open as a full TIFF container to exercise `prepare_ojpeg_from_file`.
    let io = MemIo::read_only(data.to_vec());
    if let Ok(mut file) =
        TiffFile::open_with_options(io, "r", capped_open_options(), IfdReadOptions::default())
        && let Ok(cap) = file.strip_size()
        && cap > 0
        && cap <= MAX_BUF
    {
        let mut buf = vec![0u8; cap];
        let _ = file.read_encoded_strip(0, &mut buf);
    }
}

fn build_seeds() -> Vec<Vec<u8>> {
    let mut seeds = vec![Vec::new(), vec![0xFF, 0xD8, 0xFF, 0xD9]];
    let rgb = vec![128u8; 8 * 8 * 3];
    if let Ok(jpeg) = encode_u8(&rgb, &EncodeConfig::new(8, 8, ColorSpace::Rgb)) {
        seeds.push(jpeg.clone());
        let mut hdr_prefixed = vec![8, 8, 1, 2, 1, 0, 0, 10];
        hdr_prefixed.extend_from_slice(&[16u8; 64]);
        hdr_prefixed.extend_from_slice(&jpeg);
        seeds.push(hdr_prefixed);
    }
    let gray = vec![64u8; 8 * 8];
    let lossless_cfg =
        EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        });
    if let Ok(ljpeg) = encode_u8(&gray, &lossless_cfg) {
        let mut hdr_prefixed = vec![8, 8, 0, 0, 0, 1, 0, 4];
        hdr_prefixed.extend_from_slice(&[8u8; 64]);
        hdr_prefixed.extend_from_slice(&ljpeg);
        seeds.push(hdr_prefixed);
    }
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
        return vec![u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0); 140];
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
    let mut rng = XorShift64(0x09E6_0003_C0DE_BEEF);
    for _ in 0..280 {
        let a = &seeds[rng.next_usize(seeds.len())];
        let b = &seeds[rng.next_usize(seeds.len())];
        let mutated = mutate(a, b, &mut rng);
        fuzz_one(&mutated);
    }
}
