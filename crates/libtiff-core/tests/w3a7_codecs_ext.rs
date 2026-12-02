// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stage-7 safety remediation tests (`SAFE-S1T19-W3R6-001..004`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::sync::Arc;

use deflate_rs::zlib_compress;
use lerc_rs::{
    AddCompression, CodecVersion, DataType, Lerc2Header, LercParameters, compress_tiff_lerc,
};
use libtiff_core::codec_bridge::{CodecOptionValue, RasterCodec};
use libtiff_core::codecs::deflate::DeflateCodec;
use libtiff_core::codecs::lerc::LercCodec;
use libtiff_core::codecs::webp::WebpCodec;
use libtiff_core::codecs::{Codec, CodecParams};
use libtiff_core::common::{
    ByteOrder, FillOrder, OpenOptions, Photometric, PlanarConfig, PredictorKind, SampleFormat,
    TiffError, compression,
};
use libtiff_core::tags::tag_ids;
use webp_rs::{
    DecodeOptions, EncodeOptions, PixelFormat, decode_with_options, encode_with_options,
};

#[allow(clippy::too_many_arguments)]
fn make_params(
    comp: u16,
    w: u32,
    h: u32,
    spp: u16,
    bps: u16,
    sf: SampleFormat,
    ph: Photometric,
    opts: OpenOptions,
) -> CodecParams {
    CodecParams {
        compression: comp,
        image_width: w,
        image_length: h,
        rows_per_strip: h,
        tile_width: 0,
        tile_length: 0,
        is_tiled: false,
        bits_per_sample: bps,
        samples_per_pixel: spp,
        planar_config: PlanarConfig::Contig,
        fill_order: FillOrder::Msb2Lsb,
        byte_order: ByteOrder::native(),
        photometric: ph,
        sample_format: sf,
        predictor: PredictorKind::None,
        row_bytes: 0,
        alloc_tracker: None,
        open_options: opts,
    }
}

#[allow(clippy::needless_pass_by_value)]
fn assert_alloc_err<T: core::fmt::Debug>(res: libtiff_core::common::Result<T>) {
    assert!(
        matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
        "expected AllocationLimitExceeded, got {res:?}"
    );
}

struct LsbPacker {
    buf: Vec<u8>,
    cur: u64,
    bits: u8,
}

impl LsbPacker {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push(&mut self, val: u32, n: u8) {
        self.cur |= u64::from(val & ((1u32 << n) - 1)) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.buf.push((self.cur & 0xFF) as u8);
            self.cur >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.cur & 0xFF) as u8);
        }
        self.buf
    }
}

fn pack_single_sym(p: &mut LsbPacker, sym: u16) {
    p.push(1, 1);
    p.push(0, 1);
    if sym <= 1 {
        p.push(0, 1);
        p.push(u32::from(sym), 1);
    } else {
        p.push(1, 1);
        p.push(u32::from(sym), 8);
    }
}

fn pack_pow2_normal(p: &mut LsbPacker, bitlen: u8, alphabet_size: usize) {
    const CL_ORDER: [usize; 19] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let count = (1usize << bitlen).min(alphabet_size);
    let mut bcode_lens = [0u8; 19];
    bcode_lens[usize::from(bitlen)] = 1;
    bcode_lens[16] = 1;
    let mut num_cl = 4usize;
    for i in (4..19).rev() {
        if bcode_lens[CL_ORDER[i]] != 0 {
            num_cl = i + 1;
            break;
        }
    }
    let mut code_for = [0u32; 19];
    let mut next_c = 0u32;
    for (s, &l) in bcode_lens.iter().enumerate() {
        if l == 1 {
            code_for[s] = next_c;
            next_c += 1;
        }
    }
    let mut toks: Vec<(bool, u32)> = Vec::new();
    toks.push((false, 0));
    let mut rem = count - 1;
    while rem >= 3 {
        let take = rem.min(6);
        toks.push((true, (take - 3) as u32));
        rem -= take;
    }
    while rem > 0 {
        toks.push((false, 0));
        rem -= 1;
    }
    p.push(0, 1);
    p.push((num_cl - 4) as u32, 4);
    for &s in &CL_ORDER[..num_cl] {
        p.push(u32::from(bcode_lens[s]), 3);
    }
    p.push(1, 1);
    p.push(3, 3);
    p.push((toks.len() - 2) as u32, 8);
    for (is_rep, extra) in toks {
        if is_rep {
            p.push(code_for[16], 1);
            p.push(extra, 2);
        } else {
            p.push(code_for[usize::from(bitlen)], 1);
        }
    }
}

fn wrap_riff_chunk(fourcc: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let pad = payload.len() & 1;
    let riff_size = 4 + 8 + payload.len() + pad;
    let mut out = Vec::with_capacity(8 + riff_size);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if pad == 1 {
        out.push(0);
    }
    out
}

fn make_vp8l_bomb_payload(w: u32, h: u32, include_sig: bool) -> Vec<u8> {
    let mut p = LsbPacker::new();
    if include_sig {
        p.push(0x2F, 8);
        p.push(w - 1, 14);
        p.push(h - 1, 14);
        p.push(1, 1);
        p.push(0, 3);
    }
    p.push(0, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(0, 3);
    p.push(0, 1);
    pack_single_sym(&mut p, 255);
    pack_single_sym(&mut p, 255);
    pack_single_sym(&mut p, 0);
    pack_single_sym(&mut p, 255);
    pack_single_sym(&mut p, 0);
    p.finish()
}

fn make_vp8l_many_groups_riff(width: u32, height: u32, groups: usize) -> Vec<u8> {
    let mut packer = LsbPacker::new();
    packer.push(0x2F, 8);
    packer.push(width - 1, 14);
    packer.push(height - 1, 14);
    packer.push(1, 1);
    packer.push(0, 3);
    packer.push(0, 1);
    packer.push(0, 1);
    packer.push(1, 1);
    let hbits_code = u32::from(width == 64);
    packer.push(hbits_code, 3);
    packer.push(0, 1);
    let (ew, eh) = if width == 64 {
        (8usize, 8usize)
    } else {
        (32usize, 32usize)
    };
    if groups == 64 {
        pack_pow2_normal(&mut packer, 6, 280);
        pack_single_sym(&mut packer, 0);
        pack_single_sym(&mut packer, 0);
        pack_single_sym(&mut packer, 255);
        pack_single_sym(&mut packer, 0);
        for gid in 0..ew * eh {
            let rev = ((gid & 1) << 5)
                | ((gid & 2) << 3)
                | ((gid & 4) << 1)
                | ((gid & 8) >> 1)
                | ((gid & 16) >> 3)
                | ((gid & 32) >> 5);
            packer.push(rev as u32, 6);
        }
    } else {
        pack_pow2_normal(&mut packer, 8, 280);
        packer.push(1, 1);
        packer.push(1, 1);
        packer.push(0, 1);
        packer.push(0, 1);
        packer.push(1, 8);
        pack_single_sym(&mut packer, 0);
        pack_single_sym(&mut packer, 255);
        pack_single_sym(&mut packer, 0);
        for i in 0..ew * eh {
            let gid = i.min(groups - 1);
            let green_ch = gid & 0xFF;
            let red_ch = (gid >> 8) & 1;
            packer.push(u32::from((green_ch as u8).reverse_bits()), 8);
            packer.push(red_ch as u32, 1);
        }
    }
    for _ in 0..groups {
        pack_pow2_normal(&mut packer, 8, 280);
        pack_pow2_normal(&mut packer, 8, 256);
        pack_pow2_normal(&mut packer, 8, 256);
        pack_pow2_normal(&mut packer, 8, 256);
        pack_single_sym(&mut packer, 0);
    }
    for _ in 0..(width as usize * height as usize) {
        packer.push(0, 8);
        packer.push(0, 8);
        packer.push(0, 8);
        packer.push(0, 8);
    }
    wrap_riff_chunk(*b"VP8L", &packer.finish())
}

fn craft_multiband_lerc2(version: CodecVersion, dt: DataType, b1_mbs: usize) -> Vec<u8> {
    let mk_band = |mbs: usize, rem_bands: usize| {
        let hdr = Lerc2Header {
            version,
            checksum: 0,
            n_rows: 256,
            n_cols: 256,
            n_depth: 1,
            num_valid_pixel: 65_536,
            micro_block_size: mbs,
            blob_size: 0,
            data_type: dt,
            n_remaining_bands: rem_bands,
            uses_no_data: false,
            is_int: false,
            max_z_error: 0.0,
            z_min: 0.0,
            z_max: 5.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: 0,
        };
        let mut blob = Vec::new();
        hdr.write(&mut blob).unwrap();
        if dt == DataType::Byte || dt == DataType::Char {
            blob.push(0);
        }
        blob.push(0xC3);
        blob.push(2);
        Lerc2Header::patch_size_and_checksum(version, &mut blob).unwrap();
        blob
    };
    let mut full = mk_band(8, 1);
    full.extend_from_slice(&mk_band(b1_mbs, 0));
    full
}

#[test]
fn s1t19_w3r6_001_webp_vp8l_and_alph_decode_budgets() {
    for (w, h, cap_s, cap_c) in [
        (256u32, 256u32, 262_144u64, 590_000u64),
        (16, 16, 65_536, 90_000),
    ] {
        let bomb = wrap_riff_chunk(*b"VP8L", &make_vp8l_bomb_payload(w, h, true));
        let p = make_params(
            compression::WEBP,
            w,
            h,
            4,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(cap_s),
                max_cumulated_mem_alloc: Some(cap_c),
                ..OpenOptions::default()
            },
        );
        let mut out = vec![0u8; (w * h * 4) as usize];
        assert_alloc_err(WebpCodec::new().decode_strip_or_tile(&p, &bomb, &mut out));
    }

    for (w, h, groups, cap_s, cap_c) in [
        (128u32, 128u32, 512usize, 120_000u64, 220_000u64),
        (64, 64, 64, 32_768, 120_000),
    ] {
        let riff = make_vp8l_many_groups_riff(w, h, groups);
        assert!(decode_with_options(&riff, PixelFormat::Rgba, &DecodeOptions::default()).is_ok());
        let p = make_params(
            compression::WEBP,
            w,
            h,
            4,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(cap_s),
                max_cumulated_mem_alloc: Some(cap_c),
                ..OpenOptions::default()
            },
        );
        let mut out = vec![0u8; (w * h * 4) as usize];
        assert_alloc_err(WebpCodec::new().decode_strip_or_tile(&p, &riff, &mut out));
    }

    // Lossy VP8X + ALPH(VP8L bomb) + VP8: protected in BOTH RGBA and RGB.
    let rgb256 = vec![128u8; 256 * 256 * 3];
    let lossy = encode_with_options(
        &rgb256,
        256,
        256,
        256 * 3,
        PixelFormat::Rgb,
        &EncodeOptions {
            lossless: false,
            quality: 75.0,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let vp8_len = u32::from_le_bytes(lossy[16..20].try_into().unwrap()) as usize;
    let vp8_payload = &lossy[20..20 + vp8_len];
    let mut vp8x = [0u8; 10];
    vp8x[0] = 0x10;
    vp8x[4] = 255;
    vp8x[7] = 255;
    let mut alph = vec![0x01u8];
    alph.extend_from_slice(&make_vp8l_bomb_payload(256, 256, false));
    let mut body = Vec::new();
    for (tag, data) in [
        (b"VP8X", &vp8x[..]),
        (b"ALPH", &alph[..]),
        (b"VP8 ", vp8_payload),
    ] {
        body.extend_from_slice(tag);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        if data.len() & 1 == 1 {
            body.push(0);
        }
    }
    let mut bomb_vp8x = Vec::with_capacity(12 + body.len());
    bomb_vp8x.extend_from_slice(b"RIFF");
    bomb_vp8x.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
    bomb_vp8x.extend_from_slice(b"WEBP");
    bomb_vp8x.extend_from_slice(&body);

    for (ch, cap_c) in [(4usize, 660_000u64), (3, 600_000)] {
        let p = make_params(
            compression::WEBP,
            256,
            256,
            ch as u16,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(262_144),
                max_cumulated_mem_alloc: Some(cap_c),
                ..OpenOptions::default()
            },
        );
        let mut out = vec![0u8; 256 * 256 * ch];
        assert_alloc_err(WebpCodec::new().decode_strip_or_tile(&p, &bomb_vp8x, &mut out));
    }

    // Valid Lossy VP8X + ALPH + VP8 (64x64 RGBA & RGB) passes under tight budgets.
    let valid_rgba: Vec<u8> = (0..64 * 64 * 4)
        .map(|i| ((i * 5) ^ (i >> 2)) as u8)
        .collect();
    let valid_vp8x = encode_with_options(
        &valid_rgba,
        64,
        64,
        64 * 4,
        PixelFormat::Rgba,
        &EncodeOptions {
            lossless: false,
            quality: 75.0,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    for (ch, cap_c) in [(4usize, 64_000u64), (3, 60_000)] {
        let p = make_params(
            compression::WEBP,
            64,
            64,
            ch as u16,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(32_768),
                max_cumulated_mem_alloc: Some(cap_c),
                ..OpenOptions::default()
            },
        );
        let mut out = vec![0u8; 64 * 64 * ch];
        assert_eq!(
            WebpCodec::new()
                .decode_strip_or_tile(&p, &valid_vp8x, &mut out)
                .unwrap(),
            out.len()
        );
    }
}

#[test]
fn s1t19_w3r6_002_lerc2_multiband_micro_block_size() {
    for (ver, dt, bps, sf, cap_s, cap_c) in [
        (
            CodecVersion::Lerc2V6,
            DataType::Byte,
            8,
            SampleFormat::Uint,
            131_072u64,
            147_456u64,
        ),
        (
            CodecVersion::Lerc2V4,
            DataType::Byte,
            8,
            SampleFormat::Uint,
            131_072,
            147_456,
        ),
        (
            CodecVersion::Lerc2V6,
            DataType::Int,
            32,
            SampleFormat::Int,
            524_288,
            540_672,
        ),
    ] {
        let blob = craft_multiband_lerc2(ver, dt, 256);
        let p = make_params(
            compression::LERC,
            256,
            256,
            2,
            bps,
            sf,
            Photometric::MinIsBlack,
            OpenOptions {
                max_single_mem_alloc: Some(cap_s),
                max_cumulated_mem_alloc: Some(cap_c),
                ..OpenOptions::default()
            },
        );
        let mut out = vec![0u8; 256 * 256 * 2 * (bps as usize / 8)];
        assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p, &blob, &mut out));
    }

    // Valid 2-band LERC2 roundtrip under tight budget (verifies multi-band scan loop passes cleanly).
    let band_pixels: Vec<u8> = (0..64 * 64 * 2)
        .map(|i| ((i * 19) ^ (i >> 3)) as u8)
        .collect();
    let p_ok = make_params(
        compression::LERC,
        64,
        64,
        2,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(65_536),
            max_cumulated_mem_alloc: Some(128_000),
            ..OpenOptions::default()
        },
    );
    let mut enc = Vec::new();
    LercCodec::new()
        .encode_strip_or_tile(&p_ok, &band_pixels, &mut enc)
        .unwrap();
    let mut dec = vec![0u8; band_pixels.len()];
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_ok, &enc, &mut dec)
            .unwrap(),
        band_pixels.len()
    );
    assert_eq!(dec, band_pixels);
}

#[test]
fn s1t19_w3r6_003_and_004_deflate_zlib_encode_and_decode_slots() {
    // 1. SAFE-S1T19-W3R6-003: streaming ZlibEncoder roundtrips (0B..2 MiB) & tight single/cum rejection.
    for (sz, lvl, ok_s, ok_c) in [
        (0usize, 6i32, 200_000u64, 760_000u64),
        (65_536, 1, 200_000, 820_000),
        (131_072, 6, 200_000, 885_000),
        (2_097_152, 6, 2_120_000, 3_000_000),
    ] {
        let mut seed = 0x55aa_1234_9876_fedcu64 ^ (sz as u64);
        let inp: Vec<u8> = (0..sz)
            .map(|i| {
                if (i / 1024) % 2 == 0 {
                    (i & 0x0f) as u8
                } else {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (seed >> 32) as u8
                }
            })
            .collect();
        let mut dc = DeflateCodec::adobe_deflate();
        dc.set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::I32(0))
            .unwrap();
        dc.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::I32(lvl))
            .unwrap();
        let p_ok = make_params(
            compression::ADOBE_DEFLATE,
            sz.max(1) as u32,
            1,
            1,
            8,
            SampleFormat::Uint,
            Photometric::MinIsBlack,
            OpenOptions {
                max_single_mem_alloc: Some(ok_s),
                max_cumulated_mem_alloc: Some(ok_c),
                ..OpenOptions::default()
            },
        );
        let mut enc = vec![0xAAu8, 0xBB]; // verify non-empty prefix is preserved
        dc.encode_strip_or_tile(&p_ok, &inp, &mut enc).unwrap();
        assert_eq!(&enc[..2], &[0xAA, 0xBB]);
        let mut dec = vec![0u8; sz];
        assert_eq!(
            dc.decode_strip_or_tile(&p_ok, &enc[2..], &mut dec).unwrap(),
            sz
        );
        assert_eq!(dec, inp);
    }

    // Tight single-alloc cap on 2 MiB rejects cleanly without mutating pre-existing prefix.
    let inp2m = vec![0x42u8; 2_097_152];
    let mut dc_rej = DeflateCodec::adobe_deflate();
    dc_rej
        .set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::I32(0))
        .unwrap();
    let p_2m_rej = make_params(
        compression::ADOBE_DEFLATE,
        2_097_152,
        1,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(2_097_152), // < bound(2 MiB)
            max_cumulated_mem_alloc: Some(4_194_304),
            ..OpenOptions::default()
        },
    );
    let mut prefix_out = vec![1, 2, 3];
    assert_alloc_err(dc_rej.encode_strip_or_tile(&p_2m_rej, &inp2m, &mut prefix_out));
    assert_eq!(prefix_out, &[1, 2, 3]);

    // 2. SAFE-S1T19-W3R6-004: ZLIB_DECODER_WINDOW_BYTES (74_240) + ZLIB_DECODER_TABLES_BYTES (37_376).
    let raw64 = vec![0x5Au8; 64];
    let z64 = zlib_compress(&raw64, 6).unwrap();
    let z64_noadler = z64[..z64.len() - 4].to_vec();
    for (sub, payload, rej_s, rej_c, ok_c) in [
        (0i32, &z64[..], 65_536u64, 65_536u64, 112_000u64),
        (0, &z64[..], 74_240, 98_304, 112_000),
        (1, &z64_noadler[..], 65_536, 98_304, 145_000),
        (1, &z64_noadler[..], 74_240, 98_304, 145_000),
    ] {
        let mut dc = DeflateCodec::adobe_deflate();
        dc.set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::I32(sub))
            .unwrap();
        let p_rej = make_params(
            compression::ADOBE_DEFLATE,
            64,
            1,
            1,
            8,
            SampleFormat::Uint,
            Photometric::MinIsBlack,
            OpenOptions {
                max_single_mem_alloc: Some(rej_s),
                max_cumulated_mem_alloc: Some(rej_c),
                ..OpenOptions::default()
            },
        );
        let mut out = vec![0u8; 64];
        assert_alloc_err(dc.decode_strip_or_tile(&p_rej, payload, &mut out));

        let mut p_ok = p_rej.clone();
        p_ok.open_options.max_single_mem_alloc = Some(74_240);
        p_ok.open_options.max_cumulated_mem_alloc = Some(ok_c);
        let tracker = p_ok.resolved_tracker().unwrap();
        p_ok.alloc_tracker = Some(Arc::clone(&tracker));
        assert_eq!(
            dc.decode_strip_or_tile(&p_ok, payload, &mut out).unwrap(),
            64
        );
        assert_eq!(out, raw64);
        dc.cleanup();
        assert_eq!(tracker.used_bytes(), 0);
    }
}

#[test]
fn s1t19_w3r7_001_lerc2_multiband_mixed_version_bitplane() {
    // Valid 2-band LERC2 where Band 0 is Lerc2V4 (no BitPlane) and Band 1 is Lerc2V6 (BitPlane).
    let make_mixed_f64 = |w: usize, h: usize| -> (Vec<f64>, Vec<u8>) {
        let mut b0 = Vec::with_capacity(w * h);
        let mut b1 = Vec::with_capacity(w * h);
        let mut interleaved = Vec::with_capacity(w * h * 2);
        for i in 0..w * h {
            let v0 = ((i % 251) as f64) * 0.5;
            let v1 =
                f64::from_bits(0x3FF0_0000_0000_0000u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9)));
            b0.push(v0);
            b1.push(v1);
            interleaved.push(v0);
            interleaved.push(v1);
        }
        let mut blob = compress_tiff_lerc(
            &b0,
            1,
            w,
            h,
            1,
            0,
            None,
            LercParameters {
                version: CodecVersion::Lerc2V4,
                add_compression: AddCompression::None,
                ..LercParameters::default()
            },
        )
        .unwrap();
        let b1_blob = compress_tiff_lerc(
            &b1,
            1,
            w,
            h,
            1,
            0,
            None,
            LercParameters {
                version: CodecVersion::Lerc2V6,
                add_compression: AddCompression::None,
                ..LercParameters::default()
            },
        )
        .unwrap();
        blob.extend_from_slice(&b1_blob);
        (interleaved, blob)
    };

    for (w, h, cap_s, cap_c_rej, cap_c_ok) in [
        (
            65_536usize,
            1usize,
            1_048_576u64,
            1_650_000u64,
            2_200_000u64,
        ),
        (256, 256, 1_048_576, 1_064_960, 1_700_000),
    ] {
        let (expected_vals, blob) = make_mixed_f64(w, h);
        let expected_bytes: Vec<u8> = expected_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut p_rej = make_params(
            compression::LERC,
            w as u32,
            h as u32,
            2,
            64,
            SampleFormat::IeeeFp,
            Photometric::MinIsBlack,
            OpenOptions {
                max_single_mem_alloc: Some(cap_s),
                max_cumulated_mem_alloc: Some(cap_c_rej),
                ..OpenOptions::default()
            },
        );
        let mut out = vec![0u8; expected_bytes.len()];
        assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p_rej, &blob, &mut out));

        p_rej.open_options.max_cumulated_mem_alloc = Some(cap_c_ok);
        assert_eq!(
            LercCodec::new()
                .decode_strip_or_tile(&p_rej, &blob, &mut out)
                .unwrap(),
            expected_bytes.len()
        );
        assert_eq!(out, expected_bytes);
    }

    // Mixed V4 + V6 f32 65536x1 BitPlane (finite): rejects 524K/540K, passes at 1.2M.
    let f32_vals: Vec<f32> = (0..65_536)
        .map(|i| f32::from_bits(0x3F80_0000u32 ^ ((i as u32).wrapping_mul(0x9E37) & 0x007F_FFFF)))
        .collect();
    let mut b_f32 = compress_tiff_lerc(
        &f32_vals,
        1,
        65_536,
        1,
        1,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V4,
            add_compression: AddCompression::None,
            ..LercParameters::default()
        },
    )
    .unwrap();
    b_f32.extend_from_slice(
        &compress_tiff_lerc(
            &f32_vals,
            1,
            65_536,
            1,
            1,
            0,
            None,
            LercParameters {
                version: CodecVersion::Lerc2V6,
                add_compression: AddCompression::None,
                ..LercParameters::default()
            },
        )
        .unwrap(),
    );
    let mut p_f32 = make_params(
        compression::LERC,
        65_536,
        1,
        2,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(524_288),
            max_cumulated_mem_alloc: Some(540_672),
            ..OpenOptions::default()
        },
    );
    let mut out_f32 = vec![0u8; 65_536 * 2 * 4];
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p_f32, &b_f32, &mut out_f32));
    p_f32.open_options.max_cumulated_mem_alloc = Some(1_200_000);
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_f32, &b_f32, &mut out_f32)
            .unwrap(),
        out_f32.len()
    );
}

#[test]
fn s1t19_w3r7_002_webp_alph_color_indexing_subtract_green() {
    let craft_vp8x_alph_ci_sg = |w: u32, h: u32| -> Vec<u8> {
        let rgb = vec![120u8; (w * h * 3) as usize];
        let lossy = encode_with_options(
            &rgb,
            w,
            h,
            (w as usize) * 3,
            PixelFormat::Rgb,
            &EncodeOptions {
                lossless: false,
                quality: 75.0,
                ..EncodeOptions::default()
            },
        )
        .unwrap();
        let vp8_len = u32::from_le_bytes(lossy[16..20].try_into().unwrap()) as usize;
        let vp8_payload = &lossy[20..20 + vp8_len];

        let mut p = LsbPacker::new();
        // Transform 1: SubtractGreen (tr_type = 2)
        p.push(1, 1);
        p.push(2, 2);
        // Transform 2: ColorIndexing (tr_type = 3, table_size = 5 => width_bits = 1)
        p.push(1, 1);
        p.push(3, 2);
        p.push(4, 8);
        p.push(0, 1); // palette sub-image: no cache
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0);
        // End transforms, no color cache, no meta
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0);

        let mut alph = vec![0x01u8]; // compression=1 (VP8L)
        alph.extend_from_slice(&p.finish());

        let mut vp8x = [0u8; 10];
        vp8x[0] = 0x10;
        let w_m1 = (w - 1).to_le_bytes();
        let h_m1 = (h - 1).to_le_bytes();
        vp8x[4..7].copy_from_slice(&w_m1[..3]);
        vp8x[7..10].copy_from_slice(&h_m1[..3]);

        let mut body = Vec::new();
        for (tag, data) in [
            (b"VP8X", &vp8x[..]),
            (b"ALPH", &alph[..]),
            (b"VP8 ", vp8_payload),
        ] {
            body.extend_from_slice(tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
            if data.len() & 1 == 1 {
                body.push(0);
            }
        }
        let mut riff = Vec::with_capacity(12 + body.len());
        riff.extend_from_slice(b"RIFF");
        riff.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        riff.extend_from_slice(b"WEBP");
        riff.extend_from_slice(&body);
        riff
    };

    // 256x256 ALPH(VP8L) ColorIndexing(wb=1)+SubtractGreen holds 6*P live (411,648 B):
    // with shared tracker (as in TiffFile), rejects 5*P+18K (346,112 B) and passes >= 6*P+18K (420,000 B).
    let riff_256 = craft_vp8x_alph_ci_sg(256, 256);
    for (ch, cap_rej, cap_ok) in [(4usize, 346_112u64, 420_000u64), (3, 346_112, 420_000)] {
        let mut p_rej = make_params(
            compression::WEBP,
            256,
            256,
            ch as u16,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(262_144),
                max_cumulated_mem_alloc: Some(cap_rej),
                ..OpenOptions::default()
            },
        );
        let t_rej = p_rej.resolved_tracker().unwrap();
        p_rej.alloc_tracker = Some(Arc::clone(&t_rej));
        let mut out = vec![0u8; 256 * 256 * ch];
        assert_alloc_err(WebpCodec::new().decode_strip_or_tile(&p_rej, &riff_256, &mut out));
        assert_eq!(t_rej.used_bytes(), 0);

        let mut p_ok = p_rej.clone();
        p_ok.alloc_tracker = None;
        p_ok.open_options.max_cumulated_mem_alloc = Some(cap_ok);
        let t_ok = p_ok.resolved_tracker().unwrap();
        p_ok.alloc_tracker = Some(Arc::clone(&t_ok));
        assert_eq!(
            WebpCodec::new()
                .decode_strip_or_tile(&p_ok, &riff_256, &mut out)
                .unwrap(),
            out.len()
        );
        assert_eq!(t_ok.used_bytes(), 0);
    }

    // width == 1 (`1x16`) unpacks ColorIndexing in-place with zero extra 4*P allocation.
    let riff_1x16 = craft_vp8x_alph_ci_sg(1, 16);
    let p1 = make_params(
        compression::WEBP,
        1,
        16,
        4,
        8,
        SampleFormat::Uint,
        Photometric::Rgb,
        OpenOptions {
            max_single_mem_alloc: Some(16_384),
            max_cumulated_mem_alloc: Some(32_768),
            ..OpenOptions::default()
        },
    );
    let mut out1 = vec![0u8; 16 * 4];
    assert_eq!(
        WebpCodec::new()
            .decode_strip_or_tile(&p1, &riff_1x16, &mut out1)
            .unwrap(),
        64
    );
}
