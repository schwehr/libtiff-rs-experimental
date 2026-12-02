// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

use std::path::Path;

use libtiff_core::codecs::ccitt::{
    CcittDecoder, CcittEncoder, CcittOptions, CcittScheme, FaxMode, Group3Options, Group4Options,
};
use libtiff_core::codecs::packbits::decode_packbits;
use libtiff_core::codecs::{
    Codec, CodecParams, LzwCodec, LzwDecodeMode, NextCodec, PackBitsCodec, ThunderScanCodec,
};
use libtiff_core::common::{FillOrder, OpenOptions, PredictorKind, compression};

const MAX_OUT: usize = 4096;

fn bounded_open_options() -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(MAX_OUT as u64),
        max_cumulated_mem_alloc: Some((MAX_OUT * 4) as u64),
        max_compression_ratio: Some(64.0),
        strip_chop: true,
    }
}

fn fuzz_lzw(payload: &[u8], out: &mut [u8], w: u32, h: u32, predictor: PredictorKind) {
    let mut params = CodecParams::for_strip(compression::LZW, w, h, 8, 1)
        .unwrap_or_else(|_| CodecParams::default());
    params.predictor = predictor;
    params.open_options = bounded_open_options();

    for mode in [
        LzwDecodeMode::Auto,
        LzwDecodeMode::StandardMsb,
        LzwDecodeMode::LegacyMsbNoEarlyChange,
        LzwDecodeMode::LegacyLsbCompat,
    ] {
        let mut codec = LzwCodec::with_decode_mode(mode);
        if codec.setup_decode(&params).is_ok() && codec.pre_decode(&params, 0).is_ok() {
            let _ = codec.decode_strip_or_tile(&params, payload, out);
        }
    }
}

fn fuzz_ccitt(payload: &[u8], w: u32, h: u32, fill_order: FillOrder, flags: u8) {
    let row_bytes = (w as usize).div_ceil(8);
    let out_len = row_bytes.saturating_mul(h as usize).min(MAX_OUT);
    let mut out = vec![0u8; out_len];

    for scheme in [
        CcittScheme::Rle,
        CcittScheme::Rlew,
        CcittScheme::Fax3,
        CcittScheme::Fax4,
    ] {
        let mut opts = CcittOptions::new(scheme, w, h);
        opts.fill_order = fill_order;
        opts.regenerate_bad_lines = (flags & 1) != 0;
        if scheme == CcittScheme::Fax3 {
            let mut g3 = Group3Options::NONE;
            if (flags & 2) != 0 {
                g3 = g3.union(Group3Options::ENCODING_2D);
            }
            if (flags & 4) != 0 {
                g3 = g3.union(Group3Options::FILLBITS);
            }
            if (flags & 8) != 0 {
                g3 = g3.union(Group3Options::UNCOMPRESSED);
            }
            opts.group3_options = g3;
            let mut fm = FaxMode::CLASSIC;
            if (flags & 16) != 0 {
                fm = fm.union(FaxMode::NORTC);
            }
            if (flags & 32) != 0 {
                fm = fm.union(FaxMode::NOEOL);
            }
            opts.fax_mode = fm;
        } else if scheme == CcittScheme::Fax4 && (flags & 8) != 0 {
            opts.group4_options = Group4Options::UNCOMPRESSED;
        }
        let _ = CcittDecoder::new(opts).decode(payload, &mut out);
    }
}

/// Fuzz entrypoint exercising `LzwCodec`, `CcittDecoder`, `PackBitsCodec`, `NextCodec`, and `ThunderScanCodec`.
pub fn fuzz_one(data: &[u8]) {
    if data.len() > 512 * 1024 {
        return;
    }

    let hdr0 = data.first().copied().unwrap_or(16);
    let hdr1 = data.get(1).copied().unwrap_or(4);
    let hdr2 = data.get(2).copied().unwrap_or(0);
    let payload = if data.len() > 3 { &data[3..] } else { data };

    let w = u32::from(hdr0 & 0x3F).max(1);
    let h = u32::from(hdr1 & 0x1F).max(1);
    let out_len = (w as usize).saturating_mul(h as usize).min(MAX_OUT);
    let mut out = vec![0u8; out_len];

    let predictor = match hdr2 % 3 {
        0 => PredictorKind::None,
        1 => PredictorKind::Horizontal,
        _ => PredictorKind::FloatingPoint,
    };
    fuzz_lzw(payload, &mut out, w, h, predictor);

    let fill_order = if (hdr2 & 0x80) == 0 {
        FillOrder::Msb2Lsb
    } else {
        FillOrder::Lsb2Msb
    };
    fuzz_ccitt(payload, w, h, fill_order, hdr2);

    let _ = decode_packbits(payload, &mut out);
    let pb_params = CodecParams::for_strip(compression::PACKBITS, w, h, 8, 1)
        .unwrap_or_else(|_| CodecParams::default());
    let mut pb = PackBitsCodec::new();
    if pb.setup_decode(&pb_params).is_ok() {
        let _ = pb.decode_strip_or_tile(&pb_params, payload, &mut out);
    }

    let next_params = CodecParams::for_strip(compression::NEXT, w, h, 2, 1)
        .unwrap_or_else(|_| CodecParams::default());
    let next_len = (w as usize)
        .div_ceil(4)
        .saturating_mul(h as usize)
        .min(MAX_OUT);
    let mut next_out = vec![0u8; next_len];
    let mut next_codec = NextCodec::new();
    if next_codec.setup_decode(&next_params).is_ok() {
        let _ = next_codec.decode_strip_or_tile(&next_params, payload, &mut next_out);
    }

    let th_params = CodecParams::for_strip(compression::THUNDERSCAN, w, h, 4, 1)
        .unwrap_or_else(|_| CodecParams::default());
    let th_len = (w as usize)
        .div_ceil(2)
        .saturating_mul(h as usize)
        .min(MAX_OUT);
    let mut th_out = vec![0u8; th_len];
    let mut th_codec = ThunderScanCodec::new();
    if th_codec.setup_decode(&th_params).is_ok() {
        let _ = th_codec.decode_strip_or_tile(&th_params, payload, &mut th_out);
    }
}

fn build_seeds() -> Vec<Vec<u8>> {
    let mut seeds = vec![Vec::new(), vec![0x80, 0x00, 0x01]];

    let raw_raster: Vec<u8> = (0..128)
        .map(|i| u8::try_from((i * 17) & 0xFF).unwrap_or(0))
        .collect();
    let lzw_params =
        CodecParams::for_strip(compression::LZW, 32, 4, 8, 1).expect("lzw seed params");
    let mut lzw = LzwCodec::new();
    if lzw.setup_encode(&lzw_params).is_ok() && lzw.pre_encode(&lzw_params, 0).is_ok() {
        let mut enc = vec![32, 4, 0];
        let _ = lzw.encode_strip_or_tile(&lzw_params, &raw_raster, &mut enc);
        seeds.push(enc);
    }

    let bilevel = vec![0xAAu8; 4 * 8];
    for scheme in [
        CcittScheme::Rle,
        CcittScheme::Rlew,
        CcittScheme::Fax3,
        CcittScheme::Fax4,
    ] {
        let mut opts = CcittOptions::new(scheme, 32, 8);
        if scheme == CcittScheme::Fax3 {
            opts.group3_options = Group3Options::ENCODING_2D.union(Group3Options::FILLBITS);
        }
        if let Ok(enc) = CcittEncoder::new(opts).encode(&bilevel) {
            let mut full = vec![32, 8, 2];
            full.extend_from_slice(&enc);
            seeds.push(full);
        }
    }

    // Legacy LSB LZW stream prefix + PackBits + ThunderScan run codes.
    seeds.push(vec![16, 4, 0, 0x00, 0x01, 0x02, 0x04, 0x08, 0x10]);
    seeds.push(vec![8, 4, 0, 0xFE, 0x55, 0x02, 0x01, 0x02, 0x03, 0x80]);
    seeds.push(vec![8, 2, 0, 0xC5, 0x40, 0x81, 0x04]);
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
        return vec![u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0); 16];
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
    let mut rng = XorShift64(0x1234_CC17_5EED_0004);
    for _ in 0..280 {
        let a = &seeds[rng.next_usize(seeds.len())];
        let b = &seeds[rng.next_usize(seeds.len())];
        let mutated = mutate(a, b, &mut rng);
        fuzz_one(&mutated);
    }
}
