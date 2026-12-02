// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit tests covering `Codec` trait lifecycle, `CodecRegistry`,
//! `PredictedCodec` / `PredictorHook`, `DumpModeCodec`, `PackBitsCodec`, `NextCodec`,
//! `ThunderScanCodec`, and `LzwCodec` (including legacy quirks and malformed streams).

use libtiff_core::codecs::lzw::{LzwCodec, LzwDecodeMode};
use libtiff_core::codecs::next::decode_next;
use libtiff_core::codecs::packbits::{decode_packbits, encode_packbits_row};
use libtiff_core::codecs::registry::BUILTIN_SCHEMES;
use libtiff_core::codecs::thunderscan::decode_thunderscan;
use libtiff_core::codecs::{
    Codec, CodecParams, CodecRegistry, DumpModeCodec, NextCodec, NoopPredictor, PackBitsCodec,
    PredictedCodec, PredictorHook, ThunderScanCodec,
};
use libtiff_core::common::{
    OpenOptions, PlanarConfig, PredictorKind, Result, TiffError, compression,
};

struct TestXorDeltaPredictor {
    cleaned: bool,
}

impl PredictorHook for TestXorDeltaPredictor {
    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = params.effective_row_bytes()?;
        Ok(())
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = params.effective_row_bytes()?;
        Ok(())
    }

    fn decode_predict(&mut self, params: &CodecParams, data: &mut [u8]) -> Result<()> {
        let row_bytes = params.effective_row_bytes()?;
        if row_bytes == 0 || !data.len().is_multiple_of(row_bytes) {
            return Err(TiffError::InvalidDimensions(String::from("bad row_bytes")));
        }
        for row in data.chunks_mut(row_bytes) {
            for i in 1..row.len() {
                row[i] = row[i].wrapping_add(row[i - 1]);
            }
        }
        Ok(())
    }

    fn encode_predict(&mut self, params: &CodecParams, data: &mut [u8]) -> Result<()> {
        let row_bytes = params.effective_row_bytes()?;
        if row_bytes == 0 || !data.len().is_multiple_of(row_bytes) {
            return Err(TiffError::InvalidDimensions(String::from("bad row_bytes")));
        }
        for row in data.chunks_mut(row_bytes) {
            for i in (1..row.len()).rev() {
                row[i] = row[i].wrapping_sub(row[i - 1]);
            }
        }
        Ok(())
    }

    fn cleanup(&mut self) {
        self.cleaned = true;
    }
}

struct FailingPredictor;

impl PredictorHook for FailingPredictor {
    fn setup_decode(&mut self, _params: &CodecParams) -> Result<()> {
        Err(TiffError::InvalidTag(317))
    }
    fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
        Err(TiffError::InvalidTag(317))
    }
    fn decode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
        Err(TiffError::CodecError(String::from("pred dec fail")))
    }
    fn encode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
        Err(TiffError::CodecError(String::from("pred enc fail")))
    }
    fn cleanup(&mut self) {}
}

fn build_lzw_bitstream(codes: &[(u16, u8)], lsb_first: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut bit_buf = 0u32;
    let mut bits = 0u8;
    for &(code, nbits) in codes {
        if lsb_first {
            bit_buf |= u32::from(code) << bits;
            bits += nbits;
            while bits >= 8 {
                out.push((bit_buf & 0xff) as u8);
                bit_buf >>= 8;
                bits -= 8;
            }
        } else {
            bit_buf = (bit_buf << nbits) | u32::from(code);
            bits += nbits;
            while bits >= 8 {
                bits -= 8;
                out.push(((bit_buf >> bits) & 0xff) as u8);
                bit_buf &= (1u32 << bits) - 1;
            }
        }
    }
    if bits > 0 {
        if lsb_first {
            out.push((bit_buf & 0xff) as u8);
        } else {
            out.push(((bit_buf << (8 - bits)) & 0xff) as u8);
        }
    }
    out
}

fn encode_lzw_with_options(data: &[u8], lsb: bool, early_change: bool) -> Vec<u8> {
    use std::collections::HashMap;
    let mut codes = Vec::new();
    let mut table: HashMap<(u16, u8), u16> = HashMap::new();
    let mut nbits = 9u8;
    let mut maxcode = (1u16 << nbits) - 1;
    let mut free_ent = 258u16;
    codes.push((256u16, nbits));
    if !data.is_empty() {
        let mut ent = u16::from(data[0]);
        for &b in &data[1..] {
            if let Some(&c) = table.get(&(ent, b)) {
                ent = c;
            } else {
                codes.push((ent, nbits));
                if free_ent < 4095 {
                    table.insert((ent, b), free_ent);
                    free_ent += 1;
                    let thresh = if early_change { maxcode } else { maxcode + 1 };
                    if free_ent > thresh && nbits < 12 {
                        nbits += 1;
                        maxcode = (1u16 << nbits) - 1;
                    }
                } else {
                    codes.push((256, nbits));
                    table.clear();
                    nbits = 9;
                    maxcode = 511;
                    free_ent = 258;
                }
                ent = u16::from(b);
            }
        }
        codes.push((ent, nbits));
    }
    codes.push((257, nbits));
    build_lzw_bitstream(&codes, lsb)
}

#[test]
fn test_codec_params_and_predictor_wrappers() {
    let strip = CodecParams::for_strip(compression::LZW, 17, 4, 8, 3).unwrap();
    assert_eq!(strip.effective_row_width(), 17);
    assert_eq!(strip.row_samples_per_pixel(), 3);
    assert_eq!(strip.effective_row_bytes().unwrap(), 51);
    let sep = strip
        .clone()
        .with_planar_config(PlanarConfig::Separate)
        .unwrap();
    assert_eq!(sep.row_samples_per_pixel(), 1);
    assert_eq!(sep.effective_row_bytes().unwrap(), 17);

    let tile = CodecParams::for_tile(compression::NONE, 16, 16, 4, 1).unwrap();
    assert_eq!(tile.effective_row_width(), 16);
    assert_eq!(tile.effective_row_bytes().unwrap(), 8);

    let zero_row = CodecParams {
        row_bytes: 0,
        ..Default::default()
    };
    assert_eq!(zero_row.effective_row_bytes().unwrap(), 1);

    assert!(CodecParams::for_strip(1, 10, 10, 0, 1).is_err());
    assert!(CodecParams::for_strip(1, 10, 10, 8, 0).is_err());
    assert!(CodecParams::for_tile(1, 10, 10, 0, 1).is_err());
    let mut bad_after = CodecParams::for_strip(1, 10, 10, 8, 1).unwrap();
    bad_after.bits_per_sample = 0;
    bad_after.row_bytes = 0;
    assert!(
        bad_after
            .clone()
            .with_planar_config(PlanarConfig::Separate)
            .is_err()
    );

    // Budget checks
    let mut capped = CodecParams::for_strip(compression::NONE, 100, 1, 8, 1).unwrap();
    capped.open_options = OpenOptions {
        max_single_mem_alloc: Some(64),
        max_cumulated_mem_alloc: None,
        max_compression_ratio: Some(2.0),
        strip_chop: true,
    };
    assert!(matches!(
        capped.check_decompression_budget(60, 65),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    capped.open_options.max_single_mem_alloc = None;
    assert!(matches!(
        capped.check_decompression_budget(10, 21),
        Err(TiffError::CompressionBomb { .. })
    ));
    assert!(capped.check_decompression_budget(10, 20).is_ok());

    // NoopPredictor validates Predictor == None
    let mut noop = NoopPredictor;
    let mut p_horiz = CodecParams::for_strip(compression::LZW, 8, 2, 8, 1).unwrap();
    p_horiz.predictor = PredictorKind::Horizontal;
    assert!(noop.setup_decode(&p_horiz).is_err());
    assert!(noop.setup_encode(&p_horiz).is_err());
    let p_none = CodecParams::for_strip(compression::LZW, 8, 2, 8, 1).unwrap();
    assert!(noop.setup_decode(&p_none).is_ok());
    assert!(noop.setup_encode(&p_none).is_ok());
    assert!(noop.encode_predict(&p_none, &mut [1, 2]).is_ok());
    assert!(noop.decode_predict(&p_none, &mut [1, 2]).is_ok());
    noop.cleanup();

    // PredictedCodec with Predictor=None (zero-copy fast path) and Predictor=Horizontal
    let mut wrapped_none = PredictedCodec::new(DumpModeCodec::new(), NoopPredictor);
    assert_eq!(wrapped_none.name(), "None");
    assert_eq!(wrapped_none.scheme(), compression::NONE);
    assert!(wrapped_none.is_encode_supported());
    assert_eq!(wrapped_none.inner_codec().scheme(), compression::NONE);
    wrapped_none.setup_encode(&p_none).unwrap();
    wrapped_none.pre_encode(&p_none, 0).unwrap();
    let mut enc = Vec::new();
    wrapped_none
        .encode_strip_or_tile(&p_none, b"ABCDEFGH", &mut enc)
        .unwrap();
    wrapped_none.post_encode(&p_none, &mut enc).unwrap();
    wrapped_none.setup_decode(&p_none).unwrap();
    wrapped_none.pre_decode(&p_none, 0).unwrap();
    let mut dec = [0u8; 8];
    assert_eq!(
        wrapped_none
            .decode_strip_or_tile(&p_none, &enc, &mut dec)
            .unwrap(),
        8
    );
    assert_eq!(&dec, b"ABCDEFGH");
    assert!(wrapped_none.setup_decode(&bad_after).is_err());
    assert!(wrapped_none.setup_encode(&bad_after).is_err());
    assert!(wrapped_none.setup_decode(&p_horiz).is_err());
    assert!(wrapped_none.setup_encode(&p_horiz).is_err());
    assert!(
        wrapped_none
            .decode_strip_or_tile(&p_none, b"short", &mut dec)
            .is_err()
    );
    wrapped_none.cleanup();

    // PredictedCodec error propagation on setup/decode/encode/predictor failure
    let mut wrapped_fail = PredictedCodec::new(DumpModeCodec::new(), FailingPredictor);
    assert!(wrapped_fail.setup_decode(&bad_after).is_err()); // inner setup_decode fails
    assert!(wrapped_fail.setup_encode(&bad_after).is_err()); // inner setup_encode fails
    assert!(wrapped_fail.setup_decode(&p_none).is_err()); // predictor setup_decode fails
    assert!(wrapped_fail.setup_encode(&p_none).is_err()); // predictor setup_encode fails
    assert!(
        wrapped_fail
            .decode_strip_or_tile(&p_none, b"short", &mut dec)
            .is_err()
    ); // inner decode fails
    assert!(
        wrapped_fail
            .decode_strip_or_tile(&p_none, b"12345678", &mut dec)
            .is_err()
    ); // pred decode fails
    assert!(
        wrapped_fail
            .encode_strip_or_tile(&p_horiz, b"12345678", &mut Vec::new())
            .is_err()
    ); // pred encode fails

    let mut wrapped_pred =
        PredictedCodec::new(LzwCodec::new(), TestXorDeltaPredictor { cleaned: false });
    wrapped_pred.setup_encode(&p_horiz).unwrap();
    wrapped_pred.pre_encode(&p_horiz, 0).unwrap();
    let src: Vec<u8> = (0..16u8).collect();
    let mut comp = Vec::new();
    wrapped_pred
        .encode_strip_or_tile(&p_horiz, &src, &mut comp)
        .unwrap();
    wrapped_pred.post_encode(&p_horiz, &mut comp).unwrap();
    wrapped_pred.setup_decode(&p_horiz).unwrap();
    wrapped_pred.pre_decode(&p_horiz, 0).unwrap();
    let mut out = vec![0u8; 16];
    assert_eq!(
        wrapped_pred
            .decode_strip_or_tile(&p_horiz, &comp, &mut out)
            .unwrap(),
        16
    );
    assert_eq!(out, src);
    assert!(wrapped_pred.setup_decode(&bad_after).is_err());
    assert!(wrapped_pred.setup_encode(&bad_after).is_err());
    assert!(
        wrapped_pred
            .decode_strip_or_tile(&p_horiz, &[], &mut out)
            .is_err()
    );
    let mut odd_p = p_horiz.clone();
    odd_p.row_bytes = 5; // 16 % 5 != 0 -> decode_predict & encode_predict fail
    assert!(
        wrapped_pred
            .decode_strip_or_tile(&odd_p, &comp, &mut out)
            .is_err()
    );
    assert!(
        wrapped_pred
            .encode_strip_or_tile(&odd_p, &src, &mut Vec::new())
            .is_err()
    );
    wrapped_pred.cleanup();
    assert!(wrapped_pred.predictor_mut().cleaned);
}

#[test]
fn test_codec_registry_builtins_and_overrides() {
    let empty = CodecRegistry::empty();
    assert!(empty.all_known_codecs().is_empty());
    assert!(empty.get_configured_codecs().is_empty());
    assert!(empty.find_codec(compression::LZW).is_none());
    assert!(!empty.is_codec_configured(compression::LZW));
    assert!(matches!(
        empty.create_codec(compression::LZW),
        Err(TiffError::UnsupportedCodec(5))
    ));

    let mut reg = CodecRegistry::default();
    assert!(!format!("{reg:?}").is_empty());
    assert_eq!(reg.all_known_codecs().len(), 21);
    assert_eq!(BUILTIN_SCHEMES.len(), 21);
    assert_eq!(reg.get_configured_codecs().len(), 21);
    assert!(reg.is_codec_configured(compression::NONE));
    assert!(reg.is_codec_configured(compression::LZW));
    assert!(reg.is_codec_configured(compression::NEXT));
    assert!(reg.is_codec_configured(compression::PACKBITS));
    assert!(reg.is_codec_configured(compression::THUNDERSCAN));
    assert!(reg.is_codec_configured(compression::ZSTD));
    assert_eq!(reg.find_codec(compression::ZSTD).unwrap().name, "ZSTD");
    assert_eq!(
        reg.create_codec(compression::ZSTD).unwrap().scheme(),
        compression::ZSTD
    );
    assert!(matches!(
        reg.unregister_codec(compression::LZW),
        Err(TiffError::UnsupportedCodec(5))
    ));

    // Create each of the 21 built-in codecs
    for &(scheme, _) in BUILTIN_SCHEMES {
        assert_eq!(reg.create_codec(scheme).unwrap().scheme(), scheme);
    }

    // Custom registration + duplicate custom registration + LIFO override + restore
    reg.register_codec(50002, "JXL_OLD", || Box::new(DumpModeCodec::new()));
    reg.register_codec(50002, "JXL", || Box::new(DumpModeCodec::new()));
    assert_eq!(reg.find_codec(50002).unwrap().name, "JXL");
    assert!(!reg.find_codec(50002).unwrap().is_builtin);
    assert_eq!(reg.all_known_codecs().len(), 22);
    assert_eq!(reg.get_configured_codecs().len(), 22);
    assert_eq!(reg.create_codec(50002).unwrap().scheme(), compression::NONE);
    reg.unregister_codec(50002).unwrap(); // pops JXL, leaving JXL_OLD
    assert_eq!(reg.find_codec(50002).unwrap().name, "JXL_OLD");

    // Override built-in PackBits twice
    reg.register_codec(compression::PACKBITS, "CustomPB1", || {
        Box::new(DumpModeCodec::new())
    });
    reg.register_codec(compression::PACKBITS, "CustomPB2", || {
        Box::new(DumpModeCodec::new())
    });
    assert_eq!(
        reg.find_codec(compression::PACKBITS).unwrap().name,
        "CustomPB2"
    );
    let known_overridden = reg.all_known_codecs();
    assert_eq!(
        known_overridden
            .iter()
            .find(|c| c.scheme == compression::PACKBITS)
            .unwrap()
            .name,
        "CustomPB2"
    );
    assert_eq!(reg.get_configured_codecs().len(), 22);
    assert_eq!(
        reg.create_codec(compression::PACKBITS).unwrap().scheme(),
        compression::NONE
    );
    reg.unregister_codec(compression::PACKBITS).unwrap();
    assert_eq!(
        reg.find_codec(compression::PACKBITS).unwrap().name,
        "CustomPB1"
    );
    reg.unregister_codec(compression::PACKBITS).unwrap();
    assert_eq!(
        reg.find_codec(compression::PACKBITS).unwrap().name,
        "PackBits"
    );
    assert_eq!(
        reg.create_codec(compression::PACKBITS).unwrap().scheme(),
        compression::PACKBITS
    );

    reg.unregister_codec(50002).unwrap();
    assert!(reg.find_codec(50002).is_none());
}

#[test]
fn test_dump_and_packbits_paths_and_errors() {
    let params = CodecParams::for_strip(compression::NONE, 4, 2, 8, 1).unwrap();
    let mut bad_params = params.clone();
    bad_params.bits_per_sample = 0;
    bad_params.row_bytes = 0;
    let mut budget_params = params.clone();
    budget_params.open_options.max_single_mem_alloc = Some(2);

    let mut dump = DumpModeCodec::new();
    assert!(dump.pre_decode(&bad_params, 0).is_err());
    assert!(dump.pre_encode(&bad_params, 0).is_err());
    assert!(
        dump.decode_strip_or_tile(&params, b"12345678", &mut [0; 8])
            .is_err()
    );
    assert!(
        dump.encode_strip_or_tile(&params, b"12345678", &mut Vec::new())
            .is_err()
    );

    dump.pre_decode(&params, 0).unwrap();
    dump.pre_encode(&params, 0).unwrap();
    assert!(
        dump.decode_strip_or_tile(&budget_params, b"12345678", &mut [0; 8])
            .is_err()
    );
    let mut buf = Vec::new();
    dump.encode_strip_or_tile(&params, b"12345678", &mut buf)
        .unwrap();
    dump.post_encode(&params, &mut buf).unwrap();
    let mut out = [0u8; 8];
    assert_eq!(
        dump.decode_strip_or_tile(&params, &buf, &mut out).unwrap(),
        8
    );
    assert_eq!(&out, b"12345678");
    assert!(
        dump.decode_strip_or_tile(&params, b"short", &mut out)
            .is_err()
    );
    dump.cleanup();
    // Re-calling pre_encode / pre_decode after cleanup re-initializes cleanly
    dump.pre_encode(&params, 0).unwrap();
    dump.pre_decode(&params, 0).unwrap();

    // PackBits codec lifecycle and edge cases
    let pb_params = CodecParams::for_strip(compression::PACKBITS, 135, 2, 8, 1).unwrap();
    let mut bad_pb = pb_params.clone();
    bad_pb.bits_per_sample = 0;
    bad_pb.row_bytes = 0;
    let mut budget_pb = pb_params.clone();
    budget_pb.open_options.max_single_mem_alloc = Some(4);
    let mut pb = PackBitsCodec::new();
    assert_eq!(pb.name(), "PackBits");
    assert_eq!(pb.scheme(), compression::PACKBITS);
    assert!(pb.pre_decode(&bad_pb, 0).is_err());
    assert!(pb.pre_encode(&bad_pb, 0).is_err());
    assert!(
        pb.decode_strip_or_tile(&pb_params, &[], &mut [0; 1])
            .is_err()
    );
    assert!(
        pb.encode_strip_or_tile(&pb_params, &[0], &mut Vec::new())
            .is_err()
    );

    pb.pre_encode(&pb_params, 0).unwrap();
    pb.pre_decode(&pb_params, 0).unwrap();
    assert!(
        pb.decode_strip_or_tile(&budget_pb, &[0x00, 1], &mut [0; 8])
            .is_err()
    );
    // Long literal (>128 bytes) + runs + 2-byte internal repeat + trailing repeat
    let mut row1: Vec<u8> = (0..135u8).collect();
    row1[130] = 7;
    row1[131] = 7;
    let mut row2 = vec![0xEE; 130];
    row2.extend_from_slice(&[1, 2, 2, 3, 4]);
    let mut combined = row1.clone();
    combined.extend_from_slice(&row2);

    let mut comp = Vec::new();
    pb.encode_strip_or_tile(&pb_params, &combined, &mut comp)
        .unwrap();
    pb.post_encode(&pb_params, &mut comp).unwrap();
    let mut dec = vec![0u8; combined.len()];
    assert_eq!(
        pb.decode_strip_or_tile(&pb_params, &comp, &mut dec)
            .unwrap(),
        combined.len()
    );
    assert_eq!(dec, combined);

    // Zero row_bytes fallback in PackBitsCodec
    let mut zero_pb = pb_params.clone();
    zero_pb.row_bytes = 0;
    let mut pb_zero_rb = PackBitsCodec::new();
    pb_zero_rb.setup_encode(&zero_pb).unwrap();
    let mut zcomp = Vec::new();
    pb_zero_rb
        .encode_strip_or_tile(&zero_pb, b"ABBBB", &mut zcomp)
        .unwrap();
    pb_zero_rb.cleanup();
    // Direct row_bytes==0 path inside encode_strip_or_tile
    let mut raw_pb = PackBitsCodec::new();
    let mut zero_direct = pb_params.clone();
    zero_direct.row_bytes = 0;
    zero_direct.image_width = 0;
    raw_pb.setup_encode(&zero_direct).unwrap();
    let mut zcomp2 = Vec::new();
    raw_pb
        .encode_strip_or_tile(&zero_direct, b"XYZ", &mut zcomp2)
        .unwrap();
    assert_eq!(decode_packbits(&zcomp2, &mut [0u8; 3]).unwrap(), 3);

    // PackBits -128 (0x80) NOP byte, empty, truncated, overflow
    let with_nop = [0x80u8, 0x01, b'A', b'B', 0x80, 0xFE, b'C', 0x80];
    let mut nop_out = [0u8; 5];
    assert_eq!(decode_packbits(&with_nop, &mut nop_out).unwrap(), 5);
    assert_eq!(&nop_out, b"ABCCC");
    assert_eq!(decode_packbits(&[], &mut []).unwrap(), 0);

    let mut empty_row = Vec::new();
    encode_packbits_row(&[], &mut empty_row);
    assert!(empty_row.is_empty());

    // Literal followed by >=3 run + 2-byte run at start
    let mut trick = Vec::new();
    encode_packbits_row(&[1, 1, 2, 3, 4, 4, 4], &mut trick);
    let mut trick_out = [0u8; 7];
    assert_eq!(decode_packbits(&trick, &mut trick_out).unwrap(), 7);
    assert_eq!(&trick_out, &[1, 1, 2, 3, 4, 4, 4]);

    // Malformed / overrun PackBits streams
    assert!(decode_packbits(&[0x80], &mut [0u8; 1]).is_err()); // EOF after NOP
    assert!(decode_packbits(&[0x03, b'A', b'B'], &mut [0u8; 4]).is_err()); // truncated literal
    let mut lit_trunc_out = [0u8; 2];
    assert_eq!(
        decode_packbits(&[0x02, b'A', b'B', b'C'], &mut lit_trunc_out).unwrap(),
        2
    ); // literal overrun clamped at row/strip end
    assert_eq!(&lit_trunc_out, b"AB");
    assert!(decode_packbits(&[0xFF], &mut [0u8; 2]).is_err()); // truncated repeat value
    let mut rep_trunc_out = [0u8; 2];
    assert_eq!(
        decode_packbits(&[0xFD, b'Z'], &mut rep_trunc_out).unwrap(),
        2
    ); // repeat overrun clamped at row/strip end
    assert_eq!(&rep_trunc_out, b"ZZ");
}

#[test]
fn test_next_and_thunderscan_decode_only_and_error_paths() {
    // NeXT
    let next_params = CodecParams::for_strip(compression::NEXT, 8, 2, 2, 1).unwrap();
    let mut next = NextCodec::new();
    assert_eq!(next.name(), "NeXT");
    assert_eq!(next.scheme(), compression::NEXT);
    assert!(!next.is_encode_supported());
    assert!(matches!(
        next.setup_encode(&next_params),
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    ));
    assert!(matches!(
        next.pre_encode(&next_params, 0),
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    ));
    assert!(matches!(
        next.encode_strip_or_tile(&next_params, &[], &mut Vec::new()),
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    ));
    assert!(matches!(
        next.post_encode(&next_params, &mut Vec::new()),
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    ));
    assert!(
        next.decode_strip_or_tile(&next_params, &[], &mut [0; 4])
            .is_err()
    );

    let mut bad_bps = next_params.clone();
    bad_bps.bits_per_sample = 8;
    assert!(next.setup_decode(&bad_bps).is_err());
    assert!(next.pre_decode(&bad_bps, 0).is_err());
    let mut zero_row_next = next_params.clone();
    zero_row_next.row_bytes = 0;
    zero_row_next.samples_per_pixel = 0;
    assert!(next.setup_decode(&zero_row_next).is_err());

    next.pre_decode(&next_params, 0).unwrap();
    let mut budget_next = next_params.clone();
    budget_next.open_options.max_single_mem_alloc = Some(2);
    assert!(
        next.decode_strip_or_tile(&budget_next, &[0x00, 1, 2], &mut [0; 4])
            .is_err()
    );
    let stream = [0x00, 0x12, 0x34, 0x40, 0x00, 0x01, 0x00, 0x01, 0xAB];
    let mut out = [0u8; 4];
    assert_eq!(
        next.decode_strip_or_tile(&next_params, &stream, &mut out)
            .unwrap(),
        4
    );
    assert_eq!(out, [0x12, 0x34, 0xFF, 0xAB]);
    next.cleanup();
    next.pre_decode(&next_params, 0).unwrap();

    // Direct decode_next error branches
    assert_eq!(decode_next(&[], &mut [], 2, 8).unwrap(), 0);
    assert!(decode_next(&[], &mut [0; 2], 0, 0).is_err());
    assert!(decode_next(&[], &mut [0; 3], 2, 8).is_err());
    assert!(decode_next(&[], &mut [0; 2], 2, 9).is_err());
    assert!(decode_next(&[], &mut [0; 2], 2, 8).is_err()); // EOF header
    assert!(decode_next(&[0x00, 0x11], &mut [0; 2], 2, 8).is_err()); // truncated LITERALROW
    assert!(decode_next(&[0x40, 0x00, 0x01], &mut [0; 2], 2, 8).is_err()); // truncated LITERALSPAN hdr
    assert!(decode_next(&[0x40, 0x00, 0x02, 0x00, 0x01, 0xAA], &mut [0; 2], 2, 8).is_err()); // span OOB
    assert!(decode_next(&[0x40, 0x00, 0x00, 0x00, 0x02, 0xAA], &mut [0; 2], 2, 8).is_err()); // truncated span payload
    let mut clamped = [0u8; 2];
    assert_eq!(decode_next(&[0x8C], &mut clamped, 2, 8).unwrap(), 2); // RLE run > width clamps like C NeXTDecode
    assert_eq!(clamped, [0xAA, 0xAA]);
    assert!(decode_next(&[0x82], &mut [0; 2], 2, 8).is_err()); // truncated RLE

    // ThunderScan
    let t_params = CodecParams::for_strip(compression::THUNDERSCAN, 6, 1, 4, 1).unwrap();
    let mut ts = ThunderScanCodec::new();
    assert_eq!(ts.name(), "ThunderScan");
    assert_eq!(ts.scheme(), compression::THUNDERSCAN);
    assert!(!ts.is_encode_supported());
    assert!(matches!(
        ts.setup_encode(&t_params),
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    ));
    assert!(matches!(
        ts.pre_encode(&t_params, 0),
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    ));
    assert!(matches!(
        ts.encode_strip_or_tile(&t_params, &[], &mut Vec::new()),
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    ));
    assert!(matches!(
        ts.post_encode(&t_params, &mut Vec::new()),
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    ));
    assert!(
        ts.decode_strip_or_tile(&t_params, &[], &mut [0; 3])
            .is_err()
    );

    let mut bad_t_bps = t_params.clone();
    bad_t_bps.bits_per_sample = 2;
    assert!(ts.setup_decode(&bad_t_bps).is_err());
    assert!(ts.pre_decode(&bad_t_bps, 0).is_err());
    let mut zero_row_ts = t_params.clone();
    zero_row_ts.row_bytes = 0;
    zero_row_ts.samples_per_pixel = 0;
    assert!(ts.setup_decode(&zero_row_ts).is_err());

    ts.pre_decode(&t_params, 0).unwrap();
    let mut budget_ts = t_params.clone();
    budget_ts.open_options.max_single_mem_alloc = Some(1);
    assert!(
        ts.decode_strip_or_tile(&budget_ts, &[0xC1], &mut [0; 3])
            .is_err()
    );
    // 6 pixels: RAW(2), 2BIT(SKIP,+1,-1)->[3,2], 3BIT(SKIP,+2)->[4], RUN(2)->[4,4]
    let t_stream = [
        0xC2,
        0x40 | (2 << 4) | (1 << 2) | 3,
        0x80 | (4 << 3) | 2,
        0x02,
    ];
    let mut t_out = [0u8; 3];
    assert_eq!(
        ts.decode_strip_or_tile(&t_params, &t_stream, &mut t_out)
            .unwrap(),
        3
    );
    assert_eq!(t_out, [0x23, 0x24, 0x44]);
    ts.cleanup();
    ts.pre_decode(&t_params, 0).unwrap();

    // Direct decode_thunderscan error branches
    assert_eq!(decode_thunderscan(&[], &mut [], 3, 6).unwrap(), 0);
    assert!(decode_thunderscan(&[], &mut [0; 3], 0, 0).is_err());
    assert!(decode_thunderscan(&[], &mut [0; 4], 3, 6).is_err());
    assert!(decode_thunderscan(&[], &mut [0; 3], 3, 7).is_err());
    assert!(decode_thunderscan(&[], &mut [0; 3], 3, 6).is_err()); // EOF
    assert!(decode_thunderscan(&[0xC1, 0x0A], &mut [0; 3], 3, 6).is_err()); // run overflow
    let mut ts_delta_out = [0u8; 3];
    assert_eq!(
        decode_thunderscan(&[0xC1, 0x04, 0x40], &mut ts_delta_out, 3, 6).unwrap(),
        3
    ); // trailing 2-bit deltas past width clamped/ignored
    assert_eq!(ts_delta_out, [0x11, 0x11, 0x11]);
    ts_delta_out.fill(0);
    assert_eq!(
        decode_thunderscan(&[0xC1, 0x04, 0x80], &mut ts_delta_out, 3, 6).unwrap(),
        3
    ); // trailing 3-bit deltas past width clamped/ignored
    assert_eq!(ts_delta_out, [0x11, 0x11, 0x11]);
    let mut ts_w1_out = [0u8; 1];
    assert_eq!(
        decode_thunderscan(&[0x40], &mut ts_w1_out, 1, 1).unwrap(),
        1
    );
    assert_eq!(ts_w1_out, [0x00]);
    assert!(decode_thunderscan(&[0xC1, 0xC2], &mut [0; 1], 1, 1).is_ok()); // exact 1 pixel stops loop
}

#[test]
fn test_lzw_modes_streaming_resets_and_cve_guards() {
    let params = CodecParams::for_strip(compression::LZW, 64, 1, 8, 1).unwrap();
    let mut bad_params = params.clone();
    bad_params.bits_per_sample = 0;
    bad_params.row_bytes = 0;
    let mut budget_params = params.clone();
    budget_params.open_options.max_single_mem_alloc = Some(2);

    let mut lzw = LzwCodec::default();
    assert_eq!(lzw.name(), "LZW");
    assert_eq!(lzw.scheme(), compression::LZW);

    // State-machine errors before setup + invalid params on pre_decode/pre_encode
    assert!(lzw.pre_decode(&bad_params, 0).is_err());
    assert!(lzw.pre_encode(&bad_params, 0).is_err());
    assert!(
        lzw.decode_strip_or_tile(&params, &[0x80], &mut [0; 1])
            .is_err()
    );
    assert!(lzw.encode_chunk(b"A", &mut Vec::new()).is_err());
    assert!(lzw.post_encode(&params, &mut Vec::new()).is_err());
    assert!(
        lzw.encode_strip_or_tile(&params, b"A", &mut Vec::new())
            .is_err()
    );

    // Calling setup_encode twice reuses and zeroes existing hash table; test 0-bit-remainder flush
    lzw.setup_encode(&params).unwrap();
    lzw.setup_encode(&params).unwrap();
    lzw.pre_encode(&params, 0).unwrap();
    let mut exact_byte_stream = Vec::new();
    lzw.encode_strip_or_tile(&params, b"ABCDEF", &mut exact_byte_stream)
        .unwrap();
    assert_eq!(exact_byte_stream.len(), 9);

    // Empty input / empty output handling
    lzw.pre_encode(&params, 0).unwrap();
    lzw.encode_chunk(&[], &mut Vec::new()).unwrap();
    let mut empty_stream = Vec::new();
    lzw.post_encode(&params, &mut empty_stream).unwrap();
    lzw.post_encode(&params, &mut empty_stream).unwrap(); // idempotent
    assert!(
        lzw.encode_chunk(b"after_finish", &mut empty_stream)
            .is_err()
    );

    // Streaming encode_chunk across multiple calls
    lzw.pre_encode(&params, 0).unwrap();
    let mut streamed = Vec::new();
    lzw.encode_chunk(b"ABCDABCD", &mut streamed).unwrap();
    lzw.encode_chunk(b"ABCDABCD", &mut streamed).unwrap();
    lzw.post_encode(&params, &mut streamed).unwrap();
    lzw.pre_decode(&params, 0).unwrap();
    assert!(
        lzw.decode_strip_or_tile(&budget_params, &streamed, &mut [0; 16])
            .is_err()
    );
    let mut dec_streamed = vec![0u8; 16];
    assert_eq!(
        lzw.decode_strip_or_tile(&params, &streamed, &mut dec_streamed)
            .unwrap(),
        16
    );
    assert_eq!(&dec_streamed, b"ABCDABCDABCDABCD");

    // Empty output ok, empty input for non-empty output err
    assert_eq!(lzw.decode_strip_or_tile(&params, &[], &mut []).unwrap(), 0);
    assert!(
        lzw.decode_strip_or_tile(&params, &[], &mut [0u8; 1])
            .is_err()
    );

    // Large buffer > 16 KiB exercising dictionary full reset + KwKwK + all bit widths (9..12)
    let mut large = Vec::with_capacity(20_000);
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    for i in 0..20_000usize {
        if i % 500 < 50 {
            large.push(b'X'); // triggers KwKwK repeated-char runs
        } else {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            large.push((seed >> 56) as u8);
        }
    }
    // Also include explicit KwKwK sequence "ABABABA"
    let kw_src = b"ABABABABABABAB";
    let mut kw_comp = Vec::new();
    lzw.pre_encode(&params, 0).unwrap();
    lzw.encode_strip_or_tile(&params, kw_src, &mut kw_comp)
        .unwrap();
    let mut kw_dec = vec![0u8; kw_src.len()];
    assert_eq!(
        lzw.decode_strip_or_tile(&params, &kw_comp, &mut kw_dec)
            .unwrap(),
        kw_src.len()
    );
    assert_eq!(kw_dec, kw_src);

    // Test all 3 legacy/standard decode modes explicitly + Auto fallback
    let std_msb = encode_lzw_with_options(&large, false, true);
    let leg_msb = encode_lzw_with_options(&large, false, false);
    let leg_lsb = encode_lzw_with_options(&large, true, false);

    let mut d_std = LzwCodec::with_decode_mode(LzwDecodeMode::StandardMsb);
    d_std.setup_decode(&params).unwrap();
    let mut out = vec![0u8; large.len()];
    assert_eq!(
        d_std
            .decode_strip_or_tile(&params, &std_msb, &mut out)
            .unwrap(),
        large.len()
    );
    assert_eq!(out, large);

    let mut d_leg_msb = LzwCodec::with_decode_mode(LzwDecodeMode::LegacyMsbNoEarlyChange);
    d_leg_msb.setup_decode(&params).unwrap();
    out.fill(0);
    assert_eq!(
        d_leg_msb
            .decode_strip_or_tile(&params, &leg_msb, &mut out)
            .unwrap(),
        large.len()
    );
    assert_eq!(out, large);

    let mut d_leg_lsb = LzwCodec::with_decode_mode(LzwDecodeMode::LegacyLsbCompat);
    d_leg_lsb.setup_decode(&params).unwrap();
    out.fill(0);
    assert_eq!(
        d_leg_lsb
            .decode_strip_or_tile(&params, &leg_lsb, &mut out)
            .unwrap(),
        large.len()
    );
    assert_eq!(out, large);

    // Auto mode detects LSB compat and strictly rejects non-early-change MSB streams (C16-4)!
    out.fill(0);
    assert_eq!(
        lzw.decode_strip_or_tile(&params, &leg_lsb, &mut out)
            .unwrap(),
        large.len()
    );
    assert_eq!(out, large);
    assert!(
        lzw.decode_strip_or_tile(&params, &leg_msb, &mut out)
            .is_err()
    );
    out.fill(0);
    assert_eq!(
        d_leg_msb
            .decode_strip_or_tile(&params, &leg_msb, &mut out)
            .unwrap(),
        large.len()
    );
    assert_eq!(out, large);

    // Non-resetting 4096-entry stream (continues using frozen dictionary without emitting CLEAR)
    let frozen_stream = {
        use std::collections::HashMap;
        let mut codes = Vec::new();
        let mut table: HashMap<(u16, u8), u16> = HashMap::new();
        let mut nbits = 9u8;
        let mut maxcode = (1u16 << nbits) - 1;
        let mut free_ent = 258u16;
        codes.push((256u16, nbits));
        let mut ent = u16::from(large[0]);
        for &b in &large[1..] {
            if let Some(&c) = table.get(&(ent, b)) {
                ent = c;
            } else {
                codes.push((ent, nbits));
                if free_ent < 4096 {
                    table.insert((ent, b), free_ent);
                    free_ent += 1;
                    if free_ent > maxcode && nbits < 12 {
                        nbits += 1;
                        maxcode = (1u16 << nbits) - 1;
                    }
                }
                ent = u16::from(b);
            }
        }
        codes.push((ent, nbits));
        codes.push((257, nbits));
        build_lzw_bitstream(&codes, false)
    };
    let mut frozen_out = vec![0u8; large.len()];
    assert_eq!(
        lzw.decode_strip_or_tile(&params, &frozen_stream, &mut frozen_out)
            .unwrap(),
        large.len()
    );
    assert_eq!(frozen_out, large);

    // Malformed / CVE-style LZW streams
    // 1. Truncated MSB and LSB streams (EOF before output filled)
    let trunc = build_lzw_bitstream(&[(256, 9), (65, 9)], false);
    assert!(
        lzw.decode_strip_or_tile(&params, &trunc, &mut [0; 4])
            .is_err()
    );
    let trunc_lsb = build_lzw_bitstream(&[(256, 9), (65, 9)], true);
    assert!(
        d_leg_lsb
            .decode_strip_or_tile(&params, &trunc_lsb, &mut [0; 4])
            .is_err()
    );

    // 2. Premature EOI before output filled
    let early_eoi = build_lzw_bitstream(&[(256, 9), (65, 9), (257, 9)], false);
    assert!(
        lzw.decode_strip_or_tile(&params, &early_eoi, &mut [0; 4])
            .is_err()
    );

    // 3. Invalid non-literal code immediately after CLEAR (e.g. 258 after CLEAR)
    let bad_after_clear = build_lzw_bitstream(&[(256, 9), (258, 9), (257, 9)], false);
    assert!(
        lzw.decode_strip_or_tile(&params, &bad_after_clear, &mut [0; 4])
            .is_err()
    );

    // 4. Out-of-range code > free_ent (e.g. CLEAR, 'A', 300)
    let oor_code = build_lzw_bitstream(&[(256, 9), (65, 9), (300, 9), (257, 9)], false);
    assert!(
        lzw.decode_strip_or_tile(&params, &oor_code, &mut [0; 4])
            .is_err()
    );

    // 5. Decoded string exceeds remaining output buffer (e.g. "AA" into 1-byte buffer after "A"):
    // truncates cleanly at strip end (SPEC-S1T16-001 / C16-1).
    let over_out = build_lzw_bitstream(&[(256, 9), (65, 9), (65, 9), (258, 9), (257, 9)], false);
    let mut over_buf = [0u8; 3];
    assert_eq!(
        lzw.decode_strip_or_tile(&params, &over_out, &mut over_buf)
            .unwrap(),
        3
    );
    assert_eq!(&over_buf, b"AAA");

    // Cleanup frees tables cleanly and allows re-setup
    lzw.cleanup();
    assert!(
        lzw.decode_strip_or_tile(&params, &std_msb, &mut [0; 1])
            .is_err()
    );
    lzw.pre_decode(&params, 0).unwrap();
    lzw.pre_encode(&params, 0).unwrap();
}

#[test]
fn wave_r1_s15_s16_regressions() {
    struct FailSetupPredictor;
    impl PredictorHook for FailSetupPredictor {
        fn setup_decode(&mut self, _params: &CodecParams) -> Result<()> {
            Err(TiffError::InvalidParameter(String::from("bad predictor")))
        }
        fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
            Err(TiffError::InvalidParameter(String::from("bad predictor")))
        }
        fn decode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
            Ok(())
        }
        fn encode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }

    // SAFE-S1T15-R1-001: check_decompression_budget rejects NaN/<=0 ratio and enforces max_cumulated.
    for bad_ratio in [f64::NAN, f64::INFINITY, 0.0, -2.0] {
        let mut p = CodecParams::for_strip(compression::PACKBITS, 16, 1, 8, 1).unwrap();
        p.open_options = OpenOptions {
            max_compression_ratio: Some(bad_ratio),
            ..OpenOptions::default()
        };
        assert!(p.check_decompression_budget(16, 16).is_err());
    }
    let mut p_cum = CodecParams::for_strip(compression::PACKBITS, 16, 1, 8, 1).unwrap();
    p_cum.open_options = OpenOptions {
        max_single_mem_alloc: Some(1024),
        max_cumulated_mem_alloc: Some(8),
        ..OpenOptions::default()
    };
    assert!(p_cum.check_decompression_budget(16, 16).is_err());

    // SAFE-S1T15-R1-003: PredictedCodec cleans up inner codec when predictor setup fails.
    let mut pred_lzw = PredictedCodec::new(LzwCodec::new(), FailSetupPredictor);
    let lzw_p = CodecParams::for_strip(compression::LZW, 4, 1, 8, 1).unwrap();
    assert!(pred_lzw.setup_decode(&lzw_p).is_err());
    assert!(
        pred_lzw
            .decode_strip_or_tile(&lzw_p, &[0x80, 0x04, 0x10, 0x20], &mut [0; 4])
            .is_err()
    );
    assert!(pred_lzw.setup_encode(&lzw_p).is_err());
    assert!(
        pred_lzw
            .encode_strip_or_tile(&lzw_p, &[1, 2, 3, 4], &mut Vec::new())
            .is_err()
    );

    // SPEC-S1T15-002: All 21 built-in schemes have active factories in CodecRegistry::with_builtins().
    let reg = CodecRegistry::with_builtins();
    for &(scheme, _) in BUILTIN_SCHEMES {
        assert!(
            reg.create_codec(scheme).is_ok(),
            "missing factory for built-in scheme {scheme}"
        );
    }
    assert!(LzwCodec::new().supports_predictor());
    assert!(!PackBitsCodec::new().supports_predictor());

    // SPEC-S1T15-003: PackBits exact state machine (`41 41 42 41 41`) & literal/repeat overrun truncation.
    let mut pb_enc = Vec::new();
    encode_packbits_row(b"AABAA", &mut pb_enc);
    assert_eq!(pb_enc, [0xFF, b'A', 0x00, b'B', 0xFF, b'A']);
    let mut lit_over = [0u8; 3];
    assert_eq!(
        decode_packbits(&[0x04, 10, 20, 30, 40, 50], &mut lit_over).unwrap(),
        3
    );
    assert_eq!(lit_over, [10, 20, 30]);
    let mut rep_over = [0u8; 2];
    assert_eq!(decode_packbits(&[0xFC, 0x5A], &mut rep_over).unwrap(), 2);
    assert_eq!(rep_over, [0x5A, 0x5A]);

    // SAFE-S1T15-R1-002 / SPEC-S1T15-001: NeXT & ThunderScan validation, clamping, and truncation.
    let bad_spp = CodecParams::for_strip(compression::NEXT, 4, 1, 2, 3).unwrap();
    assert!(NextCodec::new().setup_decode(&bad_spp).is_err());
    assert!(ThunderScanCodec::new().setup_decode(&bad_spp).is_err());

    let mut next_trunc = [0u8; 4]; // 2 rows of 2 bytes; strip has 1 row -> row 1 filled with 0xFF.
    assert_eq!(decode_next(&[0x88], &mut next_trunc, 2, 8).unwrap(), 4);
    assert_eq!(next_trunc, [0xAA, 0xAA, 0xFF, 0xFF]);

    let mut ts_out = [0u8; 3]; // width=5, bps=4, 1 row => extra deltas ignored without error.
    assert_eq!(
        decode_thunderscan(&[0xC1, 0x55, 0x55], &mut ts_out, 3, 5).unwrap(),
        3
    );
    assert_eq!(ts_out, [0x12, 0x34, 0x50]);

    // S1-T16: MSB LZW requires mandatory initial CLEAR; Auto rejects non-early-change MSB;
    // setup_encode resets full encoder state cleanly without pre_encode.
    let no_clear_msb = build_lzw_bitstream(&[(65, 9), (66, 9), (257, 9)], false);
    let mut lzw_auto = LzwCodec::with_decode_mode(LzwDecodeMode::Auto);
    lzw_auto.setup_decode(&lzw_p).unwrap();
    assert!(
        lzw_auto
            .decode_strip_or_tile(&lzw_p, &no_clear_msb, &mut [0; 2])
            .is_err()
    );
    let mut enc_lzw = LzwCodec::new();
    enc_lzw.setup_encode(&lzw_p).unwrap();
    let mut c1 = Vec::new();
    enc_lzw
        .encode_strip_or_tile(&lzw_p, &[1, 2, 3, 4], &mut c1)
        .unwrap();
    enc_lzw.setup_encode(&lzw_p).unwrap();
    let mut c2 = Vec::new();
    enc_lzw
        .encode_strip_or_tile(&lzw_p, &[1, 2, 3, 4], &mut c2)
        .unwrap();
    assert_eq!(c1, c2);
}
