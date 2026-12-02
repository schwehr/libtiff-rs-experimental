// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit & integration tests covering all JPEG modes, bit depths,
//! subsamplings, color transforms, abbreviated `JPEGTables`, restart resync, and error paths.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use jpeg_rs::color::{
    cmyk_to_ycck_planes_8, cmyk_to_ycck_planes_12, pack_planes_to_raw_mcu, raw_mcu_buffer_len,
    rgb_to_ycbcr_planes_8, rgb_to_ycbcr_planes_12, unpack_raw_mcu_to_planes, ycbcr_planes_to_rgb_8,
    ycbcr_planes_to_rgb_12, ycck_planes_to_cmyk_8, ycck_planes_to_cmyk_12,
};
use jpeg_rs::huffman::optimize_huffman_table;
use jpeg_rs::markers::{
    MARKER_COM, MARKER_DAC, MARKER_DHP, MARKER_DHT, MARKER_DNL, MARKER_DQT, MARKER_DRI, MARKER_EOI,
    MARKER_EXP, MARKER_RST0, MARKER_SOF0, MARKER_SOF1, MARKER_SOF2, MARKER_SOF3, MARKER_SOF5,
    MARKER_SOI, MARKER_SOS, MARKER_TEM, STD_LUMA_QUANT,
};
use jpeg_rs::{
    ColorSpace, DecodeOptions, EncodeConfig, EncodingMode, HuffTableSpec, JpegError, QuantTable,
    SampleBuffer, SofKind, Subsampling, Tables, TablesMode, decode, decode_header, decode_raw_mcu,
    decode_raw_planar, decode_with_options, decode_with_tables, decode_with_tables_bytes,
    encode_raw_mcu_u8, encode_raw_mcu_u16, encode_raw_planar_u8, encode_raw_planar_u16,
    encode_tables_only, encode_u8, encode_u16, encode_with_tables_u8, encode_with_tables_u16,
    parse_tables_stream, write_tables_stream,
};

fn fold_u8(v: usize) -> u8 {
    let m = v % 510;
    if m <= 255 { m as u8 } else { (510 - m) as u8 }
}

fn gen_rgb_u8(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let r = fold_u8(x * 7 + y * 5);
            let g = fold_u8(x * 3 + y * 9 + 40);
            let b = fold_u8(x * 11 + y * 4 + 120);
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn gen_gray_u8(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(fold_u8(x * 7 + y * 11));
        }
    }
    out
}

fn gen_cmyk_u8(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let c = fold_u8(x * 9 + y * 4);
            let m = fold_u8(x * 5 + y * 13 + 30);
            let yv = fold_u8(x * 11 + y * 7 + 80);
            let k = fold_u8(x * 3 + y * 15) / 2;
            out.extend_from_slice(&[c, m, yv, k]);
        }
    }
    out
}

fn fold_12(v: usize) -> u16 {
    let m = v % 8190;
    if m <= 4095 {
        m as u16
    } else {
        (8190 - m) as u16
    }
}

fn gen_rgb_12bit(w: usize, h: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let r = fold_12(x * 97 + y * 53);
            let g = fold_12(x * 41 + y * 131 + 500);
            let b = fold_12(x * 173 + y * 29 + 1200);
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / (a.len() as f64);
    if mse == 0.0 {
        99.0
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    }
}

fn psnr_u16(a: &[u16], b: &[u16], max_val: f64) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / (a.len() as f64);
    if mse == 0.0 {
        99.0
    } else {
        10.0 * ((max_val * max_val) / mse).log10()
    }
}

#[test]
fn roundtrip_8bit_baseline_all_colorspaces_and_subsamplings() {
    for &(w, h) in &[(1usize, 1usize), (7, 5), (17, 19), (32, 24), (48, 40)] {
        let gray = gen_gray_u8(w, h);
        let cfg_g = EncodeConfig::new(w as u32, h as u32, ColorSpace::Grayscale).with_quality(95);
        let jpg_g = encode_u8(&gray, &cfg_g).unwrap();
        let dec_g = decode(&jpg_g).unwrap();
        assert_eq!(dec_g.color_space, ColorSpace::Grayscale);
        assert_eq!(dec_g.sof_kind, SofKind::Baseline);
        assert!(psnr_u8(&gray, dec_g.samples.as_u8().unwrap()) > 26.0);

        let rgb = gen_rgb_u8(w, h);
        for &sub in &[
            Subsampling::S444,
            Subsampling::S422,
            Subsampling::S420,
            Subsampling::S440,
            Subsampling::S411,
        ] {
            let cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr)
                .with_subsampling(sub)
                .with_quality(95)
                .with_optimize_huffman(sub != Subsampling::S444);
            let jpg = encode_u8(&rgb, &cfg).unwrap();
            let hdr = decode_header(&jpg, &DecodeOptions::default()).unwrap();
            assert_eq!(hdr.width, w as u32);
            assert_eq!(hdr.height, h as u32);
            assert_eq!(hdr.color_space, ColorSpace::YCbCr);
            assert!(hdr.jfif.is_some());

            let dec_fancy = decode(&jpg).unwrap();
            let dec_box = decode_with_options(
                &jpg,
                &DecodeOptions {
                    fancy_upsampling: false,
                    ..DecodeOptions::default()
                },
            )
            .unwrap();
            assert_eq!(dec_fancy.color_space, ColorSpace::Rgb);
            assert_eq!(dec_fancy.jpeg_color_space, ColorSpace::YCbCr);
            let p_fancy = psnr_u8(&rgb, dec_fancy.samples.as_u8().unwrap());
            let p_box = psnr_u8(&rgb, dec_box.samples.as_u8().unwrap());
            assert!(
                p_fancy > 24.0,
                "YCbCr {w}x{h} {sub:?} fancy PSNR={p_fancy:.2}, in={:?}, out={:?}",
                &rgb[..rgb.len().min(12)],
                &dec_fancy.samples.as_u8().unwrap()[..rgb.len().min(12)]
            );
            assert!(p_box > 22.0, "YCbCr {w}x{h} {sub:?} box PSNR={p_box:.2}");
        }

        // Direct RGB (APP14 transform=0 + component IDs 'R','G','B')
        let cfg_rgb = EncodeConfig::new(w as u32, h as u32, ColorSpace::Rgb).with_quality(95);
        let jpg_rgb = encode_u8(&rgb, &cfg_rgb).unwrap();
        let dec_rgb = decode(&jpg_rgb).unwrap();
        assert_eq!(dec_rgb.color_space, ColorSpace::Rgb);
        assert_eq!(dec_rgb.jpeg_color_space, ColorSpace::Rgb);
        assert!(dec_rgb.adobe.is_some());
        assert!(psnr_u8(&rgb, dec_rgb.samples.as_u8().unwrap()) > 28.0);

        // CMYK & YCCK (including YCCK 4:2:2, 4:4:0, 4:1:1)
        let cmyk = gen_cmyk_u8(w, h);
        for &cs in &[ColorSpace::Cmyk, ColorSpace::Ycck] {
            let subs: &[Subsampling] = if cs == ColorSpace::Ycck {
                &[
                    Subsampling::S444,
                    Subsampling::S422,
                    Subsampling::S420,
                    Subsampling::S440,
                    Subsampling::S411,
                ]
            } else {
                &[Subsampling::S444]
            };
            for &sub in subs {
                let cfg_c = EncodeConfig::new(w as u32, h as u32, cs)
                    .with_subsampling(sub)
                    .with_quality(95);
                let jpg_c = encode_u8(&cmyk, &cfg_c).unwrap();
                let dec_c = decode(&jpg_c).unwrap();
                assert_eq!(dec_c.color_space, ColorSpace::Cmyk);
                assert!(psnr_u8(&cmyk, dec_c.samples.as_u8().unwrap()) > 22.0);
            }
        }
    }
}

#[test]
fn roundtrip_8bit_and_12bit_extended_sequential_and_progressive() {
    // 8-bit Progressive (with odd dimensions, ZRL runs, EOBRUN, DC & AC SA, restart markers)
    let w = 65usize;
    let h = 49usize;
    let rgb = gen_rgb_u8(w, h);
    let mut cfg_p8 = EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr)
        .with_mode(EncodingMode::Progressive)
        .with_subsampling(Subsampling::S420)
        .with_quality(85)
        .with_restart_interval(5);
    let jpg_p8 = encode_u8(&rgb, &cfg_p8).unwrap();
    let dec_p8 = decode(&jpg_p8).unwrap();
    assert_eq!(dec_p8.sof_kind, SofKind::Progressive);
    assert_eq!(dec_p8.restart_interval, 5);
    assert!(psnr_u8(&rgb, dec_p8.samples.as_u8().unwrap()) > 28.0);

    // 8-bit Extended Sequential with custom 16-bit quant table (Pq=1)
    let mut big_q = STD_LUMA_QUANT;
    big_q[63] = 500;
    cfg_p8.mode = EncodingMode::ExtendedSequential;
    cfg_p8.custom_quant_tables = Some([Some(big_q), Some(big_q), None, None]);
    let jpg_e8 = encode_u8(&rgb, &cfg_p8).unwrap();
    let dec_e8 = decode(&jpg_e8).unwrap();
    assert_eq!(dec_e8.sof_kind, SofKind::ExtendedSequential);
    assert!(psnr_u8(&rgb, dec_e8.samples.as_u8().unwrap()) > 26.0);

    // 12-bit Extended Sequential + Progressive (Grayscale, YCbCr 4:2:0/4:2:2/4:4:4, RGB, CMYK, YCCK)
    let rgb12 = gen_rgb_12bit(37, 29);
    for &mode in &[EncodingMode::ExtendedSequential, EncodingMode::Progressive] {
        for &sub in &[Subsampling::S444, Subsampling::S422, Subsampling::S420] {
            let cfg12 = EncodeConfig::new(37, 29, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(mode)
                .with_subsampling(sub)
                .with_quality(95)
                .with_restart_interval(3);
            let jpg12 = encode_u16(&rgb12, &cfg12).unwrap();
            let dec12 = decode(&jpg12).unwrap();
            assert_eq!(dec12.precision, 12);
            let out = dec12.samples.as_u16().unwrap();
            assert!(psnr_u16(&rgb12, out, 4095.0) > 36.0);
        }

        // 12-bit Grayscale, RGB, YCCK
        let gray12: Vec<u16> = (0..(37 * 29)).map(|i| ((i * 73) % 4096) as u16).collect();
        let cfg_g12 = EncodeConfig::new(37, 29, ColorSpace::Grayscale)
            .with_precision(12)
            .with_mode(mode)
            .with_quality(95);
        let jpg_g12 = encode_u16(&gray12, &cfg_g12).unwrap();
        let dec_g12 = decode(&jpg_g12).unwrap();
        assert!(psnr_u16(&gray12, dec_g12.samples.as_u16().unwrap(), 4095.0) > 38.0);

        let cfg_r12 = EncodeConfig::new(37, 29, ColorSpace::Rgb)
            .with_precision(12)
            .with_mode(mode)
            .with_quality(95);
        let jpg_r12 = encode_u16(&rgb12, &cfg_r12).unwrap();
        let dec_r12 = decode(&jpg_r12).unwrap();
        assert!(psnr_u16(&rgb12, dec_r12.samples.as_u16().unwrap(), 4095.0) > 38.0);
    }

    // 12-bit YCCK + CMYK
    let cmyk12: Vec<u16> = (0..(24 * 20 * 4))
        .map(|i| ((i * 113) % 4096) as u16)
        .collect();
    for &cs in &[ColorSpace::Cmyk, ColorSpace::Ycck] {
        let cfg_c12 = EncodeConfig::new(24, 20, cs)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_quality(95);
        let jpg_c12 = encode_u16(&cmyk12, &cfg_c12).unwrap();
        let dec_c12 = decode(&jpg_c12).unwrap();
        assert!(psnr_u16(&cmyk12, dec_c12.samples.as_u16().unwrap(), 4095.0) > 36.0);
    }

    // 12-bit non-optimized Huffman tables fallback (standard_12bit)
    let cfg_12_noopt = EncodeConfig::new(37, 29, ColorSpace::YCbCr)
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential)
        .with_optimize_huffman(false)
        .with_quality(90);
    let jpg_12_noopt = encode_u16(&rgb12, &cfg_12_noopt).unwrap();
    let dec_12_noopt = decode(&jpg_12_noopt).unwrap();
    assert!(psnr_u16(&rgb12, dec_12_noopt.samples.as_u16().unwrap(), 4095.0) > 34.0);
}

#[test]
fn roundtrip_lossless_sof3_all_precisions_and_predictors() {
    let w = 23usize;
    let h = 19usize;

    // 8-bit lossless across all 7 predictors with restart interval
    let rgb8 = gen_rgb_u8(w, h);
    for psv in 1..=7u8 {
        let cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::Rgb)
            .with_mode(EncodingMode::Lossless {
                predictor: psv,
                point_transform: 0,
            })
            .with_restart_interval((w * 2) as u16)
            .with_optimize_huffman(psv % 2 == 0);
        let jpg = encode_u8(&rgb8, &cfg).unwrap();
        let dec = decode(&jpg).unwrap();
        assert_eq!(dec.sof_kind, SofKind::Lossless);
        assert_eq!(dec.samples.as_u8().unwrap(), rgb8.as_slice());
    }

    // Point transform Pt = 2 on 8-bit grayscale
    let gray8 = gen_gray_u8(w, h);
    let cfg_pt = EncodeConfig::new(w as u32, h as u32, ColorSpace::Grayscale).with_mode(
        EncodingMode::Lossless {
            predictor: 4,
            point_transform: 2,
        },
    );
    let jpg_pt = encode_u8(&gray8, &cfg_pt).unwrap();
    let dec_pt = decode(&jpg_pt).unwrap();
    let expected_pt: Vec<u8> = gray8.iter().map(|&v| v & !0b11).collect();
    assert_eq!(dec_pt.samples.as_u8().unwrap(), expected_pt.as_slice());

    // 2..=16-bit lossless including 16-bit extreme -32768 difference wraparound
    for precision in [2u8, 4, 8, 10, 12, 14, 16] {
        let max_v: u32 = (1u32 << precision) - 1;
        let mut pixels = Vec::with_capacity(w * h);
        for i in 0..(w * h) {
            // Alternate 0 and max_v early to force SSSS=16 (-32768) in 16-bit mode.
            let val = if i < 6 {
                if i % 2 == 0 { 0 } else { max_v as u16 }
            } else {
                ((i * 7919) as u32 % (max_v + 1)) as u16
            };
            pixels.push(val);
        }
        // Also ensure exact 32768 delta for 16-bit
        if precision == 16 {
            pixels[0] = 0;
            pixels[1] = 32768;
            pixels[2] = 0;
            pixels[3] = 65535;
        }
        let cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::Grayscale)
            .with_precision(precision)
            .with_mode(EncodingMode::Lossless {
                predictor: 5,
                point_transform: 0,
            });
        let jpg = encode_u16(&pixels, &cfg).unwrap();
        let dec = decode(&jpg).unwrap();
        if precision <= 8 {
            let expected_u8: Vec<u8> = pixels.iter().map(|&v| v as u8).collect();
            assert_eq!(dec.samples.as_u8().unwrap(), expected_u8.as_slice());
        } else {
            assert_eq!(dec.samples.as_u16().unwrap(), pixels.as_slice());
        }
    }

    // Interleaved 12-bit Lossless RGB
    let rgb12 = gen_rgb_12bit(w, h);
    let cfg12 = EncodeConfig::new(w as u32, h as u32, ColorSpace::Rgb)
        .with_precision(12)
        .with_mode(EncodingMode::Lossless {
            predictor: 7,
            point_transform: 0,
        });
    let jpg12 = encode_u16(&rgb12, &cfg12).unwrap();
    let dec12 = decode(&jpg12).unwrap();
    assert_eq!(dec12.samples.as_u16().unwrap(), rgb12.as_slice());
}

#[test]
fn abbreviated_jpegtables_and_raw_planar_mcu_roundtrips() {
    let w = 31u32;
    let h = 23u32;
    let rgb = gen_rgb_u8(w as usize, h as usize);
    let cfg = EncodeConfig::new(w, h, ColorSpace::YCbCr)
        .with_subsampling(Subsampling::S420)
        .with_quality(85)
        .with_optimize_huffman(false);

    // TablesMode::BOTH in JPEGTables + TablesMode::NONE in strip
    let jtables_both = encode_tables_only(&cfg, TablesMode::BOTH).unwrap();
    let parsed_both = parse_tables_stream(&jtables_both).unwrap();
    let strip_none =
        encode_with_tables_u8(&rgb, &cfg, Some(&parsed_both), TablesMode::NONE).unwrap();
    // Verify strip contains neither DQT (0xFF 0xDB) nor DHT (0xFF 0xC4).
    assert!(!strip_none.windows(2).any(|w| w == [0xFF, MARKER_DQT]));
    assert!(!strip_none.windows(2).any(|w| w == [0xFF, MARKER_DHT]));

    let dec1 = decode_with_tables(&strip_none, &parsed_both, &DecodeOptions::default()).unwrap();
    let dec2 =
        decode_with_tables_bytes(&strip_none, &jtables_both, &DecodeOptions::default()).unwrap();
    assert_eq!(dec1.samples, dec2.samples);
    assert!(psnr_u8(&rgb, dec1.samples.as_u8().unwrap()) > 27.0);

    // TablesMode::QUANT in JPEGTables + TablesMode::HUFF in strip
    let jtables_q = encode_tables_only(&cfg, TablesMode::QUANT).unwrap();
    let parsed_q = parse_tables_stream(&jtables_q).unwrap();
    let strip_h = encode_with_tables_u8(&rgb, &cfg, Some(&parsed_q), TablesMode::HUFF).unwrap();
    assert!(!strip_h.windows(2).any(|w| w == [0xFF, MARKER_DQT]));
    assert!(strip_h.windows(2).any(|w| w == [0xFF, MARKER_DHT]));
    let dec_qh = decode_with_tables(&strip_h, &parsed_q, &DecodeOptions::default()).unwrap();
    assert!(psnr_u8(&rgb, dec_qh.samples.as_u8().unwrap()) > 27.0);

    // TablesMode::HUFF in JPEGTables + TablesMode::QUANT in strip
    let jtables_h = encode_tables_only(&cfg, TablesMode::HUFF).unwrap();
    let parsed_h = parse_tables_stream(&jtables_h).unwrap();
    let strip_q = encode_with_tables_u8(&rgb, &cfg, Some(&parsed_h), TablesMode::QUANT).unwrap();
    let dec_hq = decode_with_tables(&strip_q, &parsed_h, &DecodeOptions::default()).unwrap();
    assert!(psnr_u8(&rgb, dec_hq.samples.as_u8().unwrap()) > 27.0);

    // 12-bit JPEGTables + abbreviated strip
    let rgb12 = gen_rgb_12bit(w as usize, h as usize);
    let cfg12 = EncodeConfig::new(w, h, ColorSpace::YCbCr)
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential)
        .with_subsampling(Subsampling::S422)
        .with_quality(90)
        .with_optimize_huffman(false);
    let jtables12 = encode_tables_only(&cfg12, TablesMode::BOTH).unwrap();
    let parsed12 = parse_tables_stream(&jtables12).unwrap();
    let strip12 =
        encode_with_tables_u16(&rgb12, &cfg12, Some(&parsed12), TablesMode::NONE).unwrap();
    let dec12 = decode_with_tables(&strip12, &parsed12, &DecodeOptions::default()).unwrap();
    assert!(psnr_u16(&rgb12, dec12.samples.as_u16().unwrap(), 4095.0) > 35.0);

    // Raw planar + raw MCU I/O (8-bit and 12-bit)
    for &sub in &[
        Subsampling::S444,
        Subsampling::S422,
        Subsampling::S420,
        Subsampling::S440,
        Subsampling::S411,
    ] {
        let cfg_raw = EncodeConfig::new(32, 24, ColorSpace::YCbCr)
            .with_subsampling(sub)
            .with_quality(95);
        let jpg_std = encode_u8(&gen_rgb_u8(32, 24), &cfg_raw).unwrap();
        let raw_p = decode_raw_planar(&jpg_std, None, &DecodeOptions::default()).unwrap();
        let p0 = raw_p.planes[0].as_u8().unwrap();
        let p1 = raw_p.planes[1].as_u8().unwrap();
        let p2 = raw_p.planes[2].as_u8().unwrap();
        let re_p = encode_raw_planar_u8(&[p0, p1, p2], &cfg_raw, None, TablesMode::BOTH).unwrap();
        let dec_re_p = decode_raw_planar(&re_p, None, &DecodeOptions::default()).unwrap();
        assert!(psnr_u8(p0, dec_re_p.planes[0].as_u8().unwrap()) > 34.0);

        let raw_m = decode_raw_mcu(&jpg_std, None, &DecodeOptions::default()).unwrap();
        let mcu_buf = raw_m.samples.as_u8().unwrap();
        let re_m = encode_raw_mcu_u8(mcu_buf, &cfg_raw, None, TablesMode::BOTH).unwrap();
        let dec_re_m = decode_raw_mcu(&re_m, None, &DecodeOptions::default()).unwrap();
        assert!(psnr_u8(mcu_buf, dec_re_m.samples.as_u8().unwrap()) > 34.0);
    }

    // 12-bit raw planar & raw MCU
    let cfg_raw12 = EncodeConfig::new(24, 16, ColorSpace::YCbCr)
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential)
        .with_subsampling(Subsampling::S420)
        .with_quality(95);
    let y12 = vec![2048u16; 24 * 16];
    let cb12 = vec![1800u16; 12 * 8];
    let cr12 = vec![2200u16; 12 * 8];
    let jpg_r12 =
        encode_raw_planar_u16(&[&y12, &cb12, &cr12], &cfg_raw12, None, TablesMode::BOTH).unwrap();
    let dec_r12 = decode_raw_planar(&jpg_r12, None, &DecodeOptions::default()).unwrap();
    assert_eq!(dec_r12.planes[0].as_u16().unwrap().len(), 24 * 16);

    let mcu12 = pack_planes_to_raw_mcu(&y12, &cb12, &cr12, 24, 16, 2, 2).unwrap();
    let jpg_m12 = encode_raw_mcu_u16(&mcu12, &cfg_raw12, None, TablesMode::BOTH).unwrap();
    let dec_m12 = decode_raw_mcu(&jpg_m12, None, &DecodeOptions::default()).unwrap();
    assert_eq!(dec_m12.samples.as_u16().unwrap().len(), mcu12.len());
}

#[test]
fn restart_marker_resync_and_strict_mode() {
    let rgb = gen_rgb_u8(32, 32);
    let cfg = EncodeConfig::new(32, 32, ColorSpace::YCbCr)
        .with_subsampling(Subsampling::S444)
        .with_restart_interval(4);
    let mut jpg = encode_u8(&rgb, &cfg).unwrap();

    // Locate first RST0 (0xFF 0xD0) and corrupt it to RST5 (0xFF 0xD5).
    let pos = jpg
        .windows(2)
        .position(|w| w == [0xFF, MARKER_RST0])
        .expect("RST0 must be present");
    jpg[pos + 1] = MARKER_RST0 + 5;

    // Permissive resync succeeds and counts resync.
    let dec = decode(&jpg).unwrap();
    assert!(dec.restart_resyncs >= 1);

    // Strict restart rejects wrong RST marker.
    let err = decode_with_options(
        &jpg,
        &DecodeOptions {
            strict_restart: true,
            ..DecodeOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, JpegError::InvalidRestartMarker { .. }));

    // Also test garbage bytes before RST marker triggering byte-scan resync.
    let mut with_garbage = jpg.clone();
    with_garbage.insert(pos, 0xAA);
    with_garbage.insert(pos, 0x55);
    let dec2 = decode(&with_garbage).unwrap();
    assert!(dec2.restart_resyncs >= 1);
}

#[test]
fn custom_subsampling_and_unknown_colorspace() {
    // Custom non-power-of-two sampling (3x1, 2x1, 1x1) exercises general downsampling/upsampling.
    let rgb = gen_rgb_u8(19, 13);
    let cfg = EncodeConfig::new(19, 13, ColorSpace::YCbCr).with_subsampling(Subsampling::Custom([
        (3, 1),
        (2, 1),
        (1, 1),
        (1, 1),
    ]));
    let jpg = encode_u8(&rgb, &cfg).unwrap();
    let dec = decode(&jpg).unwrap();
    assert!(psnr_u8(&rgb, dec.samples.as_u8().unwrap()) > 22.0);

    // Custom Unknown(2) color space
    let two_ch: Vec<u8> = (0..(16 * 16 * 2)).map(|i| (i * 13 % 256) as u8).collect();
    let cfg2 = EncodeConfig::new(16, 16, ColorSpace::Unknown(2));
    let jpg2 = encode_u8(&two_ch, &cfg2).unwrap();
    let dec2 = decode(&jpg2).unwrap();
    assert_eq!(dec2.color_space, ColorSpace::Unknown(2));

    // Unknown(2) 12-bit
    let two_ch12: Vec<u16> = (0..(16 * 16 * 2))
        .map(|i| (i * 113 % 4096) as u16)
        .collect();
    let cfg2_12 = EncodeConfig::new(16, 16, ColorSpace::Unknown(2))
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential);
    let jpg2_12 = encode_u16(&two_ch12, &cfg2_12).unwrap();
    let dec2_12 = decode(&jpg2_12).unwrap();
    assert_eq!(dec2_12.color_space, ColorSpace::Unknown(2));

    // Color module buffer error checks
    let mut dummy1 = vec![0u8; 3];
    let mut dummy2 = vec![0u8; 3];
    let mut dummy3 = vec![0u8; 3];
    assert!(rgb_to_ycbcr_planes_8(&[0u8; 6], &mut dummy1, &mut dummy2, &mut dummy3).is_err());
    assert!(ycbcr_planes_to_rgb_8(&[0u8; 2], &[0u8; 1], &[0u8; 1], &mut dummy1).is_err());
    assert!(
        cmyk_to_ycck_planes_8(
            &[0u8; 4],
            &mut [0u8; 2],
            &mut [0u8; 2],
            &mut [0u8; 2],
            &mut [0u8; 2]
        )
        .is_err()
    );
    assert!(
        ycck_planes_to_cmyk_8(&[0u8; 2], &[0u8; 1], &[0u8; 2], &[0u8; 2], &mut [0u8; 8]).is_err()
    );
    assert!(
        rgb_to_ycbcr_planes_12(&[0u16; 3], &mut [0u16; 2], &mut [0u16; 2], &mut [0u16; 2]).is_err()
    );
    assert!(ycbcr_planes_to_rgb_12(&[0u16; 2], &[0u16; 1], &[0u16; 2], &mut [0u16; 6]).is_err());
    assert!(
        cmyk_to_ycck_planes_12(
            &[0u16; 4],
            &mut [0u16; 2],
            &mut [0u16; 2],
            &mut [0u16; 2],
            &mut [0u16; 2]
        )
        .is_err()
    );
    assert!(
        ycck_planes_to_cmyk_12(
            &[0u16; 2],
            &[0u16; 1],
            &[0u16; 2],
            &[0u16; 2],
            &mut [0u16; 8]
        )
        .is_err()
    );
    assert!(raw_mcu_buffer_len(16, 16, 0, 2).is_none());
    assert!(unpack_raw_mcu_to_planes::<u8>(&[0u8; 3], 4, 4, 2, 2).is_err());
    assert!(pack_planes_to_raw_mcu::<u8>(&[0u8; 4], &[0u8; 1], &[0u8; 1], 4, 4, 0, 1).is_err());
    assert!(pack_planes_to_raw_mcu::<u8>(&[0u8; 4], &[0u8; 1], &[0u8; 1], 4, 4, 2, 2).is_err());
}

#[test]
fn huffman_optimizer_and_marker_error_paths() {
    // Edge cases of optimize_huffman_table: 0 symbols, 1 symbol, >16 bit deep skewed tree
    let empty_freqs = [0u64; 257];
    let empty_spec = optimize_huffman_table(&empty_freqs);
    assert!(empty_spec.values.is_empty());

    let mut one_freq = [0u64; 257];
    one_freq[42] = 100;
    let one_spec = optimize_huffman_table(&one_freq);
    assert_eq!(one_spec.values, vec![42]);
    assert!(one_spec.validate().is_ok());

    let mut fib_freqs = [0u64; 257];
    let mut a = 1u64;
    let mut b = 1u64;
    for slot in fib_freqs.iter_mut().take(33) {
        *slot = a;
        let next = a.saturating_add(b);
        a = b;
        b = next;
    }
    let fib_spec = optimize_huffman_table(&fib_freqs);
    assert!(fib_spec.validate().is_ok());
    assert_eq!(fib_spec.values.len(), 33);

    // Error Display coverage across every JpegError variant
    let errs = [
        JpegError::UnexpectedEof,
        JpegError::InvalidMarker {
            offset: 2,
            marker: 0xAA,
        },
        JpegError::UnsupportedFeature("arith"),
        JpegError::InvalidSof("bad sof"),
        JpegError::InvalidDht("bad dht"),
        JpegError::InvalidDqt("bad dqt"),
        JpegError::InvalidSos("bad sos"),
        JpegError::InvalidHuffmanCode,
        JpegError::InvalidRestartMarker {
            expected: 1,
            found: 0xD2,
        },
        JpegError::InvalidParameter("bad param"),
        JpegError::BufferSizeMismatch {
            expected: 10,
            actual: 5,
        },
        JpegError::LimitExceeded("too big"),
        JpegError::MissingTables("no dqt"),
        JpegError::CorruptData("bad ac"),
    ];
    for e in &errs {
        assert!(!e.to_string().is_empty());
    }

    // Encode validation error paths
    let bad_dim = EncodeConfig::new(0, 10, ColorSpace::Grayscale);
    assert!(matches!(
        encode_u8(&[], &bad_dim),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_base12 = EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_precision(12);
    assert!(matches!(
        encode_u16(&[0u16; 64], &bad_base12),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_prec_u8 = EncodeConfig::new(8, 8, ColorSpace::Grayscale)
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential);
    assert!(matches!(
        encode_u8(&[0u8; 64], &bad_prec_u8),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_sample_range = EncodeConfig::new(8, 8, ColorSpace::Grayscale)
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential);
    assert!(matches!(
        encode_u16(&[5000u16; 64], &bad_sample_range),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_sub =
        EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_subsampling(Subsampling::S420);
    assert!(matches!(
        encode_u8(&[0u8; 64], &bad_sub),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_mcu = EncodeConfig::new(8, 8, ColorSpace::YCbCr)
        .with_subsampling(Subsampling::Custom([(4, 2), (2, 2), (1, 1), (1, 1)]));
    assert!(matches!(
        encode_u8(&[0u8; 8 * 8 * 3], &bad_mcu),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_lossless =
        EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_mode(EncodingMode::Lossless {
            predictor: 9,
            point_transform: 0,
        });
    assert!(matches!(
        encode_u8(&[0u8; 64], &bad_lossless),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_pt = EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_mode(EncodingMode::Lossless {
        predictor: 1,
        point_transform: 8,
    });
    assert!(matches!(
        encode_u8(&[0u8; 64], &bad_pt),
        Err(JpegError::InvalidParameter(_))
    ));
    let bad_len = EncodeConfig::new(8, 8, ColorSpace::Grayscale);
    assert!(matches!(
        encode_u8(&[0u8; 10], &bad_len),
        Err(JpegError::BufferSizeMismatch { .. })
    ));

    // Corrupt marker / DHT / DQT / SOF / SOS / DoS tests
    assert!(matches!(decode(&[]), Err(JpegError::UnexpectedEof)));
    assert!(matches!(
        decode(&[0x00, 0x01]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode(&[0xFF, 0xD8, 0xFF, 0xD9]),
        Err(JpegError::UnexpectedEof)
    ));
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF5,
            0x00,
            0x08,
            8,
            0,
            8,
            0,
            8,
            1
        ]),
        Err(JpegError::UnsupportedFeature(_))
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DAC, 0x00, 0x04, 0, 0]),
        Err(JpegError::UnsupportedFeature(_))
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DHP, 0x00, 0x02]),
        Err(JpegError::UnsupportedFeature(_))
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_EXP, 0x00, 0x02]),
        Err(JpegError::UnsupportedFeature(_))
    ));

    // Invalid DQT (zero quant value, bad Pq, bad Tq, empty DQT)
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DQT, 0x00, 0x02]),
        Err(JpegError::InvalidDqt(_))
    ));
    let strict_opts = DecodeOptions {
        strict: true,
        strict_restart: true,
        ..DecodeOptions::default()
    };
    let mut bad_dqt = vec![0xFF, MARKER_SOI, 0xFF, MARKER_DQT, 0x00, 67, 0x00];
    bad_dqt.extend_from_slice(&[0u8; 64]); // zero entry
    assert!(matches!(
        decode_with_options(&bad_dqt, &strict_opts),
        Err(JpegError::InvalidDqt(_))
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DQT, 0x00, 0x03, 0x20]),
        Err(JpegError::InvalidDqt(_))
    ));

    // Invalid DHT (oversubscribed tree, empty DHT, Tc>1, >256 symbols)
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DHT, 0x00, 0x02]),
        Err(JpegError::InvalidDht(_))
    ));
    let mut over_dht = vec![0xFF, MARKER_SOI, 0xFF, MARKER_DHT, 0x00, 22, 0x00];
    over_dht.extend_from_slice(&[3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    over_dht.extend_from_slice(&[0, 1, 2]);
    assert!(matches!(decode(&over_dht), Err(JpegError::InvalidDht(_))));

    let bad_spec = HuffTableSpec {
        bits: [0; 16],
        values: vec![1],
    };
    assert!(bad_spec.validate().is_err());

    // Invalid SOF (height==0 -> UnsupportedFeature DNL; width==0 -> InvalidSof)
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            11,
            8,
            0,
            0,
            0,
            8,
            1,
            1,
            0x11,
            0
        ]),
        Err(JpegError::UnsupportedFeature(_))
    ));
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            11,
            8,
            0,
            8,
            0,
            0,
            1,
            1,
            0x11,
            0
        ]),
        Err(JpegError::InvalidSof(_))
    ));
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            11,
            12,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            0
        ]),
        Err(JpegError::InvalidSof(_))
    ));
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF1,
            0x00,
            11,
            10,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            0
        ]),
        Err(JpegError::InvalidSof(_))
    ));
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF3,
            0x00,
            11,
            1,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            0
        ]),
        Err(JpegError::InvalidSof(_))
    ));
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            14,
            8,
            0,
            8,
            0,
            8,
            2,
            1,
            0x11,
            0,
            1,
            0x11,
            0
        ]),
        Err(JpegError::InvalidSof(_))
    ));
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            11,
            8,
            0,
            8,
            0,
            8,
            1,
            1,
            0x01,
            0
        ]),
        Err(JpegError::InvalidSof(_))
    ));

    // SOS before SOF
    assert!(matches!(
        decode(&[
            0xFF, MARKER_SOI, 0xFF, MARKER_SOS, 0x00, 8, 1, 1, 0, 0, 63, 0
        ]),
        Err(JpegError::InvalidSos(_))
    ));

    // Abbreviated strip without external tables fails with MissingTables
    let cfg = EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_optimize_huffman(false);
    let tables = encode_tables_only(&cfg, TablesMode::BOTH).unwrap();
    let parsed_t = parse_tables_stream(&tables).unwrap();
    let strip =
        encode_with_tables_u8(&[128u8; 256], &cfg, Some(&parsed_t), TablesMode::NONE).unwrap();
    assert!(matches!(decode(&strip), Err(JpegError::MissingTables(_))));

    // DoS Limits check
    let full = encode_u8(
        &[128u8; 64 * 64],
        &EncodeConfig::new(64, 64, ColorSpace::Grayscale),
    )
    .unwrap();
    assert!(matches!(
        decode_with_options(
            &full,
            &DecodeOptions {
                max_width: 32,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));
    assert!(matches!(
        decode_with_options(
            &full,
            &DecodeOptions {
                max_pixels: 100,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));
    assert!(matches!(
        decode_with_options(
            &full,
            &DecodeOptions {
                max_memory_bytes: 64,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));
    let prog = encode_u8(
        &[128u8; 64 * 64],
        &EncodeConfig::new(64, 64, ColorSpace::Grayscale).with_mode(EncodingMode::Progressive),
    )
    .unwrap();
    assert!(matches!(
        decode_with_options(
            &prog,
            &DecodeOptions {
                max_scans: 2,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));

    // parse_tables_stream / write_tables_stream edge cases
    assert!(matches!(
        parse_tables_stream(&[]),
        Err(JpegError::UnexpectedEof)
    ));
    assert!(matches!(
        parse_tables_stream(&[0x00, 0x00]),
        Err(JpegError::InvalidMarker { .. })
    ));
    let valid_t = write_tables_stream(&Tables::standard_8bit(75), TablesMode::BOTH).unwrap();
    assert!(parse_tables_stream(&valid_t).is_ok());

    // Miscellaneous markers between scans / before SOF (COM, DRI, TEM, DNL)
    let mut with_com = vec![
        0xFF, MARKER_SOI, 0xFF, MARKER_COM, 0x00, 5, b'h', b'i', 0, 0xFF, MARKER_TEM,
    ];
    with_com.extend_from_slice(&full[2..]);
    assert!(decode(&with_com).is_ok());
}

#[test]
fn exhaustive_edge_cases_and_error_coverage() {
    // 1. SampleBuffer mismatches, SofKind::from_marker, Tables::merge_from with restart_interval
    let u8_buf = SampleBuffer::U8(vec![1, 2]);
    let u16_buf = SampleBuffer::U16(vec![1, 2]);
    assert!(u8_buf.as_u16().is_none());
    assert!(u16_buf.as_u8().is_none());
    assert_eq!(SofKind::from_marker(0xFF), None);

    let mut t_merge = Tables::standard_8bit(75);
    let t_other = Tables {
        restart_interval: Some(12),
        ..Tables::default()
    };
    t_merge.merge_from(&t_other);
    assert_eq!(t_merge.restart_interval, Some(12));
    let t_bytes = write_tables_stream(&t_merge, TablesMode::BOTH).unwrap();
    let mut t_with_extras = vec![
        0xFF, MARKER_SOI, 0xFF, 0xE0, 0x00, 6, b'J', b'F', b'X', b'X', 0xFF, MARKER_TEM,
    ];
    t_with_extras.extend_from_slice(&t_bytes[2..t_bytes.len() - 2]); // omit EOI to test EOF termination
    let parsed_extras = parse_tables_stream(&t_with_extras).unwrap();
    assert_eq!(parsed_extras.restart_interval, Some(12));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, MARKER_SOF0, 0x00, 2]),
        Err(JpegError::InvalidMarker { .. })
    ));

    // 2. Super-increasing frequencies forcing Adjust_BITS (> 16-bit Huffman tree folding)
    let mut deep_freqs = [0u64; 257];
    for (i, slot) in deep_freqs.iter_mut().enumerate().take(26) {
        *slot = 1u64 << i;
    }
    let deep_spec = optimize_huffman_table(&deep_freqs);
    assert!(deep_spec.validate().is_ok());

    // 3. 12-bit Custom non-divisible sampling + general upsampling (4:1:1 and Custom 3x1)
    let rgb12 = gen_rgb_12bit(19, 13);
    let cfg12_custom = EncodeConfig::new(19, 13, ColorSpace::YCbCr)
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential)
        .with_subsampling(Subsampling::Custom([(3, 1), (2, 1), (1, 1), (1, 1)]))
        .with_quality(95);
    let jpg12_c = encode_u16(&rgb12, &cfg12_custom).unwrap();
    let dec12_c = decode(&jpg12_c).unwrap();
    assert_eq!(dec12_c.samples.as_u16().unwrap().len(), 19 * 13 * 3);

    // 4. Odd-dimension raw MCU (17x15 with 4:2:0) covering edge skip in unpack_raw_mcu_to_planes
    let mcu_odd = vec![128u8; raw_mcu_buffer_len(17, 15, 2, 2).unwrap()];
    let cfg_odd = EncodeConfig::new(17, 15, ColorSpace::YCbCr).with_subsampling(Subsampling::S420);
    let jpg_odd = encode_raw_mcu_u8(&mcu_odd, &cfg_odd, None, TablesMode::BOTH).unwrap();
    let dec_odd_mcu = decode_raw_mcu(&jpg_odd, None, &DecodeOptions::default()).unwrap();
    assert_eq!(dec_odd_mcu.samples.as_u8().unwrap().len(), mcu_odd.len());

    // decode_raw_mcu error paths (1-component Grayscale & 4:2:0 with non-1x1 chroma)
    let jpg_gray = encode_u8(
        &[100u8; 64],
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
    )
    .unwrap();
    assert!(matches!(
        decode_raw_mcu(&jpg_gray, None, &DecodeOptions::default()),
        Err(JpegError::InvalidParameter(_))
    ));
    let jpg_21_chroma = encode_u8(
        &[100u8; 16 * 8 * 3],
        &EncodeConfig::new(16, 8, ColorSpace::YCbCr).with_subsampling(Subsampling::Custom([
            (2, 1),
            (2, 1),
            (1, 1),
            (1, 1),
        ])),
    )
    .unwrap();
    assert!(matches!(
        decode_raw_mcu(&jpg_21_chroma, None, &DecodeOptions::default()),
        Err(JpegError::UnsupportedFeature(_))
    ));

    // 5. EncodeConfig and raw API validation error paths
    assert!(matches!(
        encode_u8(&[], &EncodeConfig::new(8, 8, ColorSpace::Unknown(0))),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_u8(
            &[0u8; 64 * 5],
            &EncodeConfig::new(8, 8, ColorSpace::Unknown(5))
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    for &bad_sub in &[Subsampling::S422, Subsampling::S440, Subsampling::S411] {
        assert!(matches!(
            encode_u8(
                &[0u8; 64],
                &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_subsampling(bad_sub)
            ),
            Err(JpegError::InvalidParameter(_))
        ));
    }
    assert!(matches!(
        encode_u8(
            &[0u8; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_subsampling(Subsampling::Custom([(0, 1), (1, 1), (1, 1), (1, 1)]))
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    let mut zero_q = STD_LUMA_QUANT;
    zero_q[0] = 0;
    let mut cfg_zq = EncodeConfig::new(8, 8, ColorSpace::Grayscale);
    cfg_zq.custom_quant_tables = Some([Some(zero_q), None, None, None]);
    assert!(matches!(
        encode_u8(&[0u8; 64], &cfg_zq),
        Err(JpegError::InvalidDqt(_))
    ));
    assert!(matches!(
        encode_u16(
            &[0u16; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(10)
                .with_mode(EncodingMode::ExtendedSequential)
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_u16(
            &[0u16; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(1)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_u16(
            &[0u16; 10],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
        ),
        Err(JpegError::BufferSizeMismatch { .. })
    ));
    assert!(matches!(
        encode_raw_planar_u8(
            &[&[0u8; 64]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_planar_u8(
            &[&[0u8; 64], &[0u8; 64]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_planar_u8(
            &[&[0u8; 10]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::BufferSizeMismatch { .. })
    ));
    assert!(matches!(
        encode_raw_planar_u16(
            &[&[0u16; 64], &[0u16; 64]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_planar_u16(
            &[&[0u16; 10]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::BufferSizeMismatch { .. })
    ));
    assert!(matches!(
        encode_raw_mcu_u8(
            &[0u8; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_mcu_u16(
            &[0u16; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    // Sparse encode Huffman table triggering write_huff len == 0 error
    let mut bad_enc_tbls = Tables::standard_8bit(75);
    bad_enc_tbls.dc_huff[0] = Some(HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![15],
    });
    assert!(matches!(
        encode_with_tables_u8(
            &[128u8; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_optimize_huffman(false),
            Some(&bad_enc_tbls),
            TablesMode::NONE
        ),
        Err(JpegError::InvalidHuffmanCode)
    ));
    // Lossless with emit_tables = NONE and non-optimized fallback
    let cfg_ll_none = EncodeConfig::new(8, 8, ColorSpace::Rgb)
        .with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        })
        .with_optimize_huffman(false);
    let ll_no_dht =
        encode_with_tables_u8(&[10u8; 8 * 8 * 3], &cfg_ll_none, None, TablesMode::NONE).unwrap();
    assert!(matches!(
        decode(&ll_no_dht),
        Err(JpegError::MissingTables(_))
    ));

    // 6. Large flat progressive image (> 32767 blocks) exercising eobrun == 0x7FFF flush in AC first & AC refine,
    // plus single-block ZRL (>= 16 consecutive zero AC coeffs in Ss..=Se)
    let mut large_prog = vec![128u8; 1456 * 1456];
    // Introduce a high-frequency checkerboard in block 0 so ZRL (0xF0) triggers in Ss=6..=63
    for y in 0..8 {
        for x in 0..8 {
            if (x + y) % 2 == 0 {
                large_prog[y * 1456 + x] = 240;
            }
        }
    }
    let cfg_lp = EncodeConfig::new(1456, 1456, ColorSpace::Grayscale)
        .with_mode(EncodingMode::Progressive)
        .with_quality(95);
    let jpg_lp = encode_u8(&large_prog, &cfg_lp).unwrap();
    let dec_lp = decode(&jpg_lp).unwrap();
    assert_eq!(dec_lp.width, 1456);

    // 7. Progressive restart resyncs across DC first, DC refine, AC first, AC refine
    let rgb_pr = gen_rgb_u8(32, 32);
    let mut jpg_pr = encode_u8(
        &rgb_pr,
        &EncodeConfig::new(32, 32, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_restart_interval(1),
    )
    .unwrap();
    // Corrupt one RST0 in every scan by flipping 0xD0 -> 0xD4
    for i in 0..jpg_pr.len() - 1 {
        if jpg_pr[i] == 0xFF && jpg_pr[i + 1] == MARKER_RST0 {
            jpg_pr[i + 1] = MARKER_RST0 + 4;
        }
    }
    let dec_pr = decode(&jpg_pr).unwrap();
    assert!(dec_pr.restart_resyncs >= 4);

    // 8. Exhaustive marker parser error paths (DQT, DHT, DRI, SOF, SOS, BitReader, Lossless)
    // DQT Tq > 3
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DQT, 0x00, 3, 0x05]),
        Err(JpegError::InvalidDqt(_))
    ));
    // DHT Tc > 1, Th > 3, sum > 256
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DHT, 0x00, 3, 0x20]),
        Err(JpegError::InvalidDht(_))
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DHT, 0x00, 3, 0x04]),
        Err(JpegError::InvalidDht(_))
    ));
    let mut over256_dht = vec![0xFF, MARKER_SOI, 0xFF, MARKER_DHT, 0x00, 19, 0x00, 255, 2];
    over256_dht.extend_from_slice(&[0u8; 14]);
    assert!(matches!(
        decode(&over256_dht),
        Err(JpegError::InvalidDht(_))
    ));

    // DRI bad length, MarkerReader 0xFF fill + 0xFF 0x00 error + seg_len < 2
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_DRI, 0x00, 0x03, 0x00]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode(&[0xFF, 0xFF, MARKER_SOI, 0xFF, 0x00]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_COM, 0x00, 0x01]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, MARKER_COM, 0x00, 0x02]),
        Err(JpegError::UnexpectedEof)
    ));
    // Duplicate SOF and unknown marker before SOS
    assert!(matches!(
        decode(&[
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            11,
            8,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            0,
            0xFF,
            MARKER_SOF0,
            0x00,
            11,
            8,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            0,
        ]),
        Err(JpegError::InvalidSof(_))
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_SOI, 0xFF, 0x02]),
        Err(JpegError::InvalidMarker { .. })
    ));

    // SOF malformed cases
    for bad_sof in [
        vec![0xFF, MARKER_SOI, 0xFF, MARKER_SOF0, 0x00, 5, 8, 0, 8],
        vec![
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            8,
            8,
            0,
            8,
            0,
            8,
            0,
        ],
        vec![
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            12,
            8,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            0,
            0,
        ],
        vec![
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF0,
            0x00,
            11,
            8,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            5,
        ],
    ] {
        assert!(matches!(decode(&bad_sof), Err(JpegError::InvalidSof(_))));
    }

    // SOS malformed cases (with valid SOF0/SOF1/SOF2/SOF3 header prefix)
    let sof0_prefix = [
        0xFF,
        MARKER_SOI,
        0xFF,
        MARKER_SOF0,
        0x00,
        14,
        8,
        0,
        8,
        0,
        8,
        2,
        1,
        0x11,
        0,
        2,
        0x11,
        0,
    ];
    let bad_sos_payloads: &[&[u8]] = &[
        &[0x00, 4, 1, 1],                     // len < 4
        &[0x00, 6, 0, 0, 63, 0],              // ns == 0
        &[0x00, 9, 1, 1, 0, 0, 63, 0, 0],     // length mismatch
        &[0x00, 8, 1, 1, 0x40, 0, 63, 0],     // selector > 3
        &[0x00, 8, 1, 1, 0x20, 0, 63, 0],     // baseline selector > 1
        &[0x00, 8, 1, 9, 0x00, 0, 63, 0],     // unknown comp id
        &[0x00, 10, 2, 1, 0, 1, 0, 0, 63, 0], // duplicate comp
        &[0x00, 8, 1, 1, 0x00, 1, 63, 0],     // sequential Ss != 0
    ];
    for p in bad_sos_payloads {
        let mut s = sof0_prefix.to_vec();
        s.extend_from_slice(&[0xFF, MARKER_SOS]);
        s.extend_from_slice(p);
        assert!(matches!(decode(&s), Err(JpegError::InvalidSos(_))));
    }

    // >10 MCU blocks in SOF1
    let bad_mcu_sos = [
        0xFF,
        MARKER_SOI,
        0xFF,
        MARKER_SOF1,
        0x00,
        17,
        8,
        0,
        8,
        0,
        8,
        3,
        1,
        0x22,
        0,
        2,
        0x22,
        0,
        3,
        0x22,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        12,
        3,
        1,
        0,
        2,
        0,
        3,
        0,
        0,
        63,
        0,
    ];
    assert!(matches!(
        decode(&bad_mcu_sos),
        Err(JpegError::InvalidSos(_))
    ));

    // Progressive invalid SOS cases
    let sof2_prefix = [
        0xFF,
        MARKER_SOI,
        0xFF,
        MARKER_SOF2,
        0x00,
        14,
        8,
        0,
        8,
        0,
        8,
        2,
        1,
        0x11,
        0,
        2,
        0x11,
        0,
    ];
    for p in [
        &[0x00, 8, 1, 1, 0, 5, 2, 0][..],        // Ss > Se
        &[0x00, 8, 1, 1, 0, 0, 5, 0][..],        // Ss=0, Se != 0
        &[0x00, 10, 2, 1, 0, 2, 0, 1, 5, 0][..], // AC with Ns > 1
        &[0x00, 8, 1, 1, 0, 1, 5, 0xEF][..],     // Ah/Al > 13
        &[0x00, 8, 1, 1, 0, 1, 5, 0x31][..],     // Ah != Al + 1
    ] {
        let mut s = sof2_prefix.to_vec();
        s.extend_from_slice(&[0xFF, MARKER_SOS]);
        s.extend_from_slice(p);
        assert!(matches!(decode(&s), Err(JpegError::InvalidSos(_))));
    }

    // Lossless invalid SOS + missing DHT + invalid Huff symbol 17 + restart resync
    let sof3_bad_sos = [
        0xFF,
        MARKER_SOI,
        0xFF,
        MARKER_SOF3,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0,
        0,
        0,
        0, // predictor 0 invalid
    ];
    assert!(matches!(
        decode(&sof3_bad_sos),
        Err(JpegError::InvalidSos(_))
    ));

    let sof3_valid = encode_u8(
        &[42u8; 16 * 16],
        &EncodeConfig::new(16, 16, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            })
            .with_restart_interval(16),
    )
    .unwrap();
    let mut sof3_bad_rst = sof3_valid.clone();
    let rst_p = sof3_bad_rst
        .windows(2)
        .position(|w| w == [0xFF, MARKER_RST0])
        .unwrap();
    sof3_bad_rst[rst_p + 1] = MARKER_RST0 + 3;
    let dec_ll_resync = decode(&sof3_bad_rst).unwrap();
    assert!(dec_ll_resync.restart_resyncs >= 1);

    // Corrupt Huffman code / AC index / truncated stream / BitReader edge cases
    let valid_1blk = encode_u8(
        &gen_gray_u8(8, 8),
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
    )
    .unwrap();
    let sos_hdr_end = valid_1blk
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap()
        + 10;
    let strict_opts = DecodeOptions {
        strict: true,
        strict_restart: true,
        ..DecodeOptions::default()
    };
    let mut trunc_1blk = valid_1blk[..=sos_hdr_end].to_vec();
    trunc_1blk.push(0xFF); // trailing lone 0xFF
    assert!(decode_with_options(&trunc_1blk, &strict_opts).is_err());
    assert!(decode(&trunc_1blk).unwrap().warnings > 0);

    // 16 all-1 bits triggering InvalidHuffmanCode in decode_huff_slow
    let mut bad_huff_stream = valid_1blk[..sos_hdr_end].to_vec();
    bad_huff_stream.extend_from_slice(&[0xFF, 0x00, 0xFF, 0x00, 0xFF, 0xD9]);
    assert!(matches!(
        decode_with_options(&bad_huff_stream, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));
    assert!(decode(&bad_huff_stream).unwrap().warnings > 0);

    // Sequential stream without trailing EOI (finish_scan returns None) and with padding 0xFF 0x00 before EOI
    let mut no_eoi = valid_1blk[..valid_1blk.len() - 2].to_vec();
    assert!(decode(&no_eoi).is_ok());
    no_eoi.extend_from_slice(&[0xFF, 0x00, 0xFF, 0xFF, MARKER_EOI]);
    assert!(decode(&no_eoi).is_ok());

    // 3-component YCbCr without JFIF/Adobe (IDs 1,2,3) & 4-component CMYK without Adobe
    let raw_3comp = encode_raw_planar_u8(
        &[&[128u8; 64], &[128u8; 64], &[128u8; 64]],
        &EncodeConfig::new(8, 8, ColorSpace::YCbCr).with_subsampling(Subsampling::S444),
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    assert_eq!(
        decode(&raw_3comp).unwrap().jpeg_color_space,
        ColorSpace::YCbCr
    );

    let mut cfg_cmyk_no_app14 = EncodeConfig::new(8, 8, ColorSpace::Cmyk);
    cfg_cmyk_no_app14.write_adobe_app14 = false;
    let raw_4comp = encode_u8(&[50u8; 8 * 8 * 4], &cfg_cmyk_no_app14).unwrap();
    assert_eq!(
        decode(&raw_4comp).unwrap().jpeg_color_space,
        ColorSpace::Cmyk
    );

    // Strip missing DQT only -> MissingTables
    let jt_huff = encode_tables_only(
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_optimize_huffman(false),
        TablesMode::HUFF,
    )
    .unwrap();
    let parsed_jh = parse_tables_stream(&jt_huff).unwrap();
    let strip_no_dqt = encode_with_tables_u8(
        &[100u8; 64],
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_optimize_huffman(false),
        Some(&parsed_jh),
        TablesMode::NONE,
    )
    .unwrap();
    assert!(matches!(
        decode_with_tables(&strip_no_dqt, &parsed_jh, &DecodeOptions::default()),
        Err(JpegError::MissingTables(_))
    ));
    let _ = (
        MARKER_SOF2,
        MARKER_SOF1,
        MARKER_DNL,
        MARKER_DRI,
        MARKER_EOI,
        QuantTable {
            values: STD_LUMA_QUANT,
        },
    );
}

fn build_single_symbol_dht_segment(tc_th: u8, sym: u8) -> Vec<u8> {
    let mut seg = vec![0xFF, MARKER_DHT, 0x00, 20, tc_th, 1];
    seg.extend_from_slice(&[0u8; 15]);
    seg.push(sym);
    seg
}

#[test]
fn exhaustive_resync_multiscan_and_decoder_errors() {
    use std::f64::consts::PI;

    // 1. Subsampling factor error when component count is 0 or > 4
    assert!(matches!(
        Subsampling::S444.resolve_factors(ColorSpace::Grayscale, 0, false),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        Subsampling::S444.resolve_factors(ColorSpace::Rgb, 5, false),
        Err(JpegError::InvalidParameter(_))
    ));

    // 2. HuffTableSpec total > 256 & parse_tables_stream / write_tables_stream / SofKind / QuantTable
    assert_eq!(SofKind::from_marker(MARKER_SOF0), Some(SofKind::Baseline));
    assert_eq!(
        SofKind::from_marker(MARKER_SOF1),
        Some(SofKind::ExtendedSequential)
    );
    assert_eq!(
        SofKind::from_marker(MARKER_SOF2),
        Some(SofKind::Progressive)
    );
    assert_eq!(SofKind::from_marker(MARKER_SOF3), Some(SofKind::Lossless));
    let low_q = QuantTable::scaled(&STD_LUMA_QUANT, 10, true);
    assert!(low_q.values[0] > STD_LUMA_QUANT[0]);
    let bad_spec = HuffTableSpec {
        bits: [255, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: Vec::new(),
    };
    assert!(matches!(bad_spec.validate(), Err(JpegError::InvalidDht(_))));
    let mut bad_tbl_write = Tables::default();
    bad_tbl_write.dc_huff[0] = Some(bad_spec.clone());
    assert!(matches!(
        write_tables_stream(&bad_tbl_write, TablesMode::BOTH),
        Err(JpegError::InvalidDht(_))
    ));
    let mut bad_tbl_ac = Tables::standard_8bit(75);
    bad_tbl_ac.ac_huff[0] = Some(bad_spec);
    assert!(matches!(
        parse_tables_stream(&[0x00, 0x00]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_EOI]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF]),
        Err(JpegError::UnexpectedEof)
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, MARKER_DHT, 0x00, 4]),
        Err(JpegError::UnexpectedEof)
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, MARKER_DRI, 0x00, 4]),
        Err(JpegError::UnexpectedEof)
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, MARKER_DQT, 0x00, 3, 5]),
        Err(JpegError::InvalidDqt(_))
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, MARKER_DHT, 0x00, 3, 0x20]),
        Err(JpegError::InvalidDht(_))
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, MARKER_DRI, 0x00, 3, 0]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, MARKER_COM, 0x00, 1]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        parse_tables_stream(&[0xFF, MARKER_SOI, 0xFF, 0x02]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode_with_tables_bytes(
            &[],
            &[0xFF, MARKER_SOI, 0xFF, MARKER_DQT, 0x00, 4],
            &DecodeOptions::default()
        ),
        Err(JpegError::UnexpectedEof)
    ));

    // 3. Encoder error paths: encode_tables_only, raw MCU validation, sparse AC/lossless tables
    assert!(matches!(
        encode_tables_only(
            &EncodeConfig::new(0, 8, ColorSpace::Grayscale),
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_mcu_u8(
            &[0u8; 3],
            &EncodeConfig::new(8, 8, ColorSpace::YCbCr),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::BufferSizeMismatch { .. })
    ));
    assert!(matches!(
        encode_raw_mcu_u16(
            &[0u16; 3],
            &EncodeConfig::new(8, 8, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::BufferSizeMismatch { .. })
    ));
    assert!(matches!(
        encode_raw_mcu_u8(
            &[0u8; 64 * 3],
            &EncodeConfig::new(8, 8, ColorSpace::YCbCr).with_subsampling(Subsampling::Custom([
                (0, 1),
                (1, 1),
                (1, 1),
                (1, 1)
            ])),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_mcu_u16(
            &[0u16; 64 * 3],
            &EncodeConfig::new(8, 8, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(Subsampling::Custom([(0, 1), (1, 1), (1, 1), (1, 1)])),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));

    // High-frequency (4,4) cosine tile -> quantized energy only at zigzag 50 => ZRL (0xF0) guaranteed!
    let mut zrl_tile = vec![0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let v = 128.0
                + 90.0
                    * ((2 * x + 1) as f64 * 4.0 * PI / 16.0).cos()
                    * ((2 * y + 1) as f64 * 4.0 * PI / 16.0).cos();
            zrl_tile[y * 8 + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    // Progressive AC first ZRL roundtrip
    let zrl_prog = encode_u8(
        &zrl_tile,
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Progressive)
            .with_quality(95),
    )
    .unwrap();
    let dec_zp = decode(&zrl_prog).unwrap();
    assert!(psnr_u8(&zrl_tile, dec_zp.samples.as_u8().unwrap()) > 28.0);

    // Sequential sparse AC Huffman tables failing on 0xF0 (ZRL), non-zero AC, and EOB (0x00)
    let mut ac_missing_zrl = Tables::standard_8bit(95);
    ac_missing_zrl.ac_huff[0] = Some(HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x00],
    });
    assert!(matches!(
        encode_with_tables_u8(
            &zrl_tile,
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_quality(95)
                .with_optimize_huffman(false),
            Some(&ac_missing_zrl),
            TablesMode::NONE
        ),
        Err(JpegError::InvalidHuffmanCode)
    ));
    let mut ac_missing_sym = Tables::standard_8bit(95);
    ac_missing_sym.ac_huff[0] = Some(HuffTableSpec {
        bits: [0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x00, 0xF0],
    });
    assert!(matches!(
        encode_with_tables_u8(
            &zrl_tile,
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_quality(95)
                .with_optimize_huffman(false),
            Some(&ac_missing_sym),
            TablesMode::NONE
        ),
        Err(JpegError::InvalidHuffmanCode)
    ));
    let mut flat_ac_missing_eob = Tables::standard_8bit(75);
    flat_ac_missing_eob.ac_huff[0] = Some(HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0xF0],
    });
    assert!(matches!(
        encode_with_tables_u8(
            &[128u8; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_optimize_huffman(false),
            Some(&flat_ac_missing_eob),
            TablesMode::NONE
        ),
        Err(JpegError::InvalidHuffmanCode)
    ));
    // Lossless sparse external dc_huff[0]
    let mut ll_bad_tbl = Tables::standard_8bit(75);
    ll_bad_tbl.dc_huff[0] = Some(HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![15],
    });
    assert!(matches!(
        encode_with_tables_u8(
            &[10u8; 64],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&ll_bad_tbl),
            TablesMode::NONE
        ),
        Err(JpegError::InvalidHuffmanCode)
    ));

    // 4. Decoder header/raw_planar/raw_mcu/max_scans errors + prefix parse_segment_payload truncation
    assert!(matches!(
        decode(&[0x00, 0x00]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode(&[0xFF, MARKER_EOI]),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode_header(&[0x00, 0x00], &DecodeOptions::default()),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode_header(
            &[0xFF, MARKER_SOI, 0xFF, MARKER_SOI],
            &DecodeOptions::default()
        ),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode_header(
            &[0xFF, MARKER_SOI, 0xFF, MARKER_EOI],
            &DecodeOptions::default()
        ),
        Err(JpegError::UnexpectedEof)
    ));
    assert!(matches!(
        decode_raw_planar(&[0x00, 0x00], None, &DecodeOptions::default()),
        Err(JpegError::InvalidMarker { .. })
    ));
    assert!(matches!(
        decode_raw_mcu(&[0x00, 0x00], None, &DecodeOptions::default()),
        Err(JpegError::InvalidMarker { .. })
    ));
    // Truncated segment payloads on each marker type inside parse_until_sof_or_sos
    for &m in &[
        MARKER_DQT,
        MARKER_DHT,
        MARKER_DRI,
        0xE0u8,
        0xEEu8,
        MARKER_SOF0,
    ] {
        assert!(matches!(
            decode(&[0xFF, MARKER_SOI, 0xFF, m, 0x00, 0x04]),
            Err(JpegError::UnexpectedEof)
        ));
    }
    let truncated_sos = [
        0xFF,
        MARKER_SOI,
        0xFF,
        MARKER_SOF0,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        0x08,
    ];
    assert!(matches!(
        decode(&truncated_sos),
        Err(JpegError::UnexpectedEof)
    ));

    // decode_raw_mcu wrong component count (1) and non-1x1 chroma sampling, plus invalid decode_with_tables
    let gray_jpg = encode_u8(
        &[128u8; 64],
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
    )
    .unwrap();
    let gray_no_dht = encode_with_tables_u8(
        &[128u8; 64],
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_optimize_huffman(false),
        None,
        TablesMode::QUANT,
    )
    .unwrap();
    assert!(matches!(
        decode_with_tables(&gray_no_dht, &bad_tbl_write, &DecodeOptions::default()),
        Err(JpegError::InvalidDht(_))
    ));
    assert!(matches!(
        decode_with_tables(&gray_no_dht, &bad_tbl_ac, &DecodeOptions::default()),
        Err(JpegError::InvalidDht(_))
    ));
    assert!(matches!(
        decode_raw_mcu(&gray_jpg, None, &DecodeOptions::default()),
        Err(JpegError::InvalidParameter(_))
    ));
    let sub_2x2_chroma = encode_raw_planar_u8(
        &[&[128u8; 64], &[128u8; 64], &[128u8; 16]],
        &EncodeConfig::new(8, 8, ColorSpace::YCbCr).with_subsampling(Subsampling::Custom([
            (2, 2),
            (2, 2),
            (1, 1),
            (0, 0),
        ])),
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    assert!(matches!(
        decode_raw_mcu(&sub_2x2_chroma, None, &DecodeOptions::default()),
        Err(JpegError::UnsupportedFeature(_))
    ));
    let cfg_12_raw = EncodeConfig::new(8, 8, ColorSpace::YCbCr)
        .with_precision(12)
        .with_mode(EncodingMode::ExtendedSequential)
        .with_subsampling(Subsampling::S420);
    let mcu12 = vec![2048u16; raw_mcu_buffer_len(8, 8, 2, 2).unwrap()];
    let jpg12_mcu = encode_raw_mcu_u16(&mcu12, &cfg_12_raw, None, TablesMode::BOTH).unwrap();
    let dec12_mcu = decode_raw_mcu(&jpg12_mcu, None, &DecodeOptions::default()).unwrap();
    assert_eq!(dec12_mcu.precision, 12);

    // 5. Infer color space: APP14 color_transform != 0 + non-JFIF APP0 + non-Adobe APP14 + duplicate JFIF/Adobe
    let mut app14_ycc = vec![0xFF, MARKER_SOI];
    app14_ycc.extend_from_slice(&[0xFF, 0xE0, 0x00, 6, b'X', b'Y', b'Z', 0]); // short APP0 -> None
    app14_ycc.extend_from_slice(&[0xFF, 0xEE, 0x00, 6, b'N', b'o', b'A', 0]); // short APP14 -> None
    app14_ycc.extend_from_slice(&[0xFF, 0xEE, 0x00, 14]);
    app14_ycc.extend_from_slice(b"Adobe");
    app14_ycc.extend_from_slice(&[0, 100, 0, 0, 0, 0, 1]); // color_transform = 1 -> YCbCr
    app14_ycc.extend_from_slice(&[0xFF, 0xEE, 0x00, 14]);
    app14_ycc.extend_from_slice(b"Adobe");
    app14_ycc.extend_from_slice(&[0, 100, 0, 0, 0, 0, 0]); // duplicate Adobe -> ignored
    let mut cfg_ycc_bare = EncodeConfig::new(8, 8, ColorSpace::YCbCr);
    cfg_ycc_bare.write_jfif = false;
    cfg_ycc_bare.write_adobe_app14 = false;
    let ycc_body = encode_u8(&gen_rgb_u8(8, 8), &cfg_ycc_bare).unwrap();
    app14_ycc.extend_from_slice(&ycc_body[2..]);
    assert_eq!(
        decode_header(&app14_ycc, &DecodeOptions::default())
            .unwrap()
            .color_space,
        ColorSpace::YCbCr
    );
    let mut dup_jfif = vec![0xFF, MARKER_SOI];
    let jfif_seg = [
        0xFF, 0xE0, 0x00, 16, b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
    ];
    dup_jfif.extend_from_slice(&jfif_seg);
    dup_jfif.extend_from_slice(&jfif_seg); // duplicate JFIF -> ignored
    dup_jfif.extend_from_slice(&ycc_body[2..]);
    assert_eq!(
        decode_header(&dup_jfif, &DecodeOptions::default())
            .unwrap()
            .color_space,
        ColorSpace::YCbCr
    );

    // 6. Lossless & DCT max_scans = 0 limit + Multi-scan SOF3 Lossless stream
    let ll_single = encode_u8(
        &gen_gray_u8(8, 8),
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    assert!(matches!(
        decode_with_options(
            &ll_single,
            &DecodeOptions {
                max_scans: 0,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));
    assert!(matches!(
        decode_with_options(
            &zrl_prog,
            &DecodeOptions {
                max_scans: 0,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));

    // Build a 2-scan RGB SOF3 lossless JPEG (scan 1: comp 1, COM marker, scan 2: comp 2 & 3)
    let mut ms_ll = vec![0xFF, MARKER_SOI];
    ms_ll.extend_from_slice(&build_single_symbol_dht_segment(0x00, 0));
    ms_ll.extend_from_slice(&[
        0xFF,
        MARKER_SOF3,
        0x00,
        14,
        8,
        0,
        4,
        0,
        4,
        2,
        1,
        0x11,
        0,
        2,
        0x11,
        0,
    ]);
    // Scan 1: comp 1, 16 zeros (all 0-bits -> [0x00, 0x00]), COM marker, Scan 2: comp 2, 16 zeros + EOI
    ms_ll.extend_from_slice(&[0xFF, MARKER_SOS, 0x00, 8, 1, 1, 0x00, 1, 0, 0]);
    ms_ll.extend_from_slice(&[0x00, 0x00]);
    ms_ll.extend_from_slice(&[0xFF, MARKER_COM, 0x00, 4, b'o', b'k']);
    ms_ll.extend_from_slice(&[0xFF, MARKER_SOS, 0x00, 8, 1, 2, 0x00, 1, 0, 0]);
    ms_ll.extend_from_slice(&[0x00, 0x00, 0xFF, MARKER_EOI]);
    let dec_ms_ll = decode(&ms_ll).unwrap();
    assert_eq!(dec_ms_ll.sof_kind, SofKind::Lossless);
    // Multi-scan SOF3 inter-scan error (`0xFF 0x02` right after `COM`) & truncated SOS2 (`strict: true`).
    let mut ms_ll_bad = ms_ll[..ms_ll.len() - 14].to_vec();
    ms_ll_bad.extend_from_slice(&[0xFF, 0x02]);
    assert!(decode(&ms_ll_bad).is_err());
    let mut ms_ll_trunc_sos = ms_ll[..ms_ll.len() - 12].to_vec();
    ms_ll_trunc_sos.extend_from_slice(&[0xFF, 0x02]);
    assert!(
        decode_with_options(
            &ms_ll_trunc_sos,
            &DecodeOptions {
                strict: true,
                ..DecodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(decode(&ms_ll_trunc_sos).unwrap().warnings > 0);

    // 7. Multi-scan inter-scan markers (DQT, DHT, DRI, DNL, COM, TEM, RST0, 0xFF fill) & errors
    let first_sos_pos = zrl_prog
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let second_sos_pos = first_sos_pos
        + 2
        + zrl_prog[first_sos_pos + 2..]
            .windows(2)
            .position(|w| w == [0xFF, MARKER_SOS])
            .unwrap();
    // Inject COM, APP0, DQT, DHT, DRI, DNL, TEM, RST0, 0xFF fill right before second SOS
    let mut inter_scan_extra = Vec::new();
    inter_scan_extra.extend_from_slice(&[0xFF, MARKER_COM, 0x00, 4, b'h', b'i']);
    inter_scan_extra.extend_from_slice(&[0xFF, 0xE0, 0x00, 4, 0, 0]);
    inter_scan_extra.extend_from_slice(&[0xFF, MARKER_DRI, 0x00, 4, 0, 0]);
    inter_scan_extra.extend_from_slice(&[0xFF, MARKER_DNL, 0x00, 4, 0, 8]);
    inter_scan_extra.extend_from_slice(&[0xFF, MARKER_TEM, 0xFF, MARKER_RST0, 0xFF, 0xFF]);
    // Also re-emit a DQT & DHT segment before scan 2 to hit rebuild_huff_decoders
    inter_scan_extra.extend_from_slice(&build_single_symbol_dht_segment(0x13, 0x00));
    let q_seg = encode_tables_only(
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
        TablesMode::QUANT,
    )
    .unwrap();
    inter_scan_extra.extend_from_slice(&q_seg[2..q_seg.len() - 2]);

    let mut prog_inter = zrl_prog[..second_sos_pos].to_vec();
    prog_inter.extend_from_slice(&inter_scan_extra);
    prog_inter.extend_from_slice(&zrl_prog[second_sos_pos..]);
    let dec_inter = decode(&prog_inter).unwrap();
    assert_eq!(dec_inter.width, 8);

    // Inter-scan error paths right before second SOS
    let mut inter_eoi_after_com = zrl_prog[..second_sos_pos].to_vec();
    inter_eoi_after_com.extend_from_slice(&[0xFF, MARKER_COM, 0x00, 2, 0xFF, MARKER_EOI]);
    assert!(decode(&inter_eoi_after_com).is_ok());

    let mut inter_eof_after_com = zrl_prog[..second_sos_pos].to_vec();
    inter_eof_after_com.extend_from_slice(&[0xFF, MARKER_COM, 0x00, 2]);
    assert!(decode(&inter_eof_after_com).is_ok());

    let strict_inter = DecodeOptions {
        strict: true,
        ..DecodeOptions::default()
    };
    for bad_tail in [
        vec![0xFF, MARKER_DNL, 0x00, 5, 0, 8, 0], // invalid DNL payload len != 2
        vec![0xFF, 0x02],                         // invalid marker after scan
        vec![0xFF, MARKER_COM, 0x00, 0x01],       // len < 2
        vec![0xFF, MARKER_DQT, 0x00, 3, 5],       // invalid DQT between scans
        vec![0xFF, MARKER_DHT, 0x00, 3, 0x20],    // invalid DHT between scans
        vec![0xFF, MARKER_DRI, 0x00, 3, 0],       // invalid DRI between scans
        vec![0x12, 0x34],                         // non-0xFF after scan
        vec![0xFF, 0x00],                         // invalid 0xFF 0x00 marker byte
    ] {
        let mut bad = zrl_prog[..second_sos_pos].to_vec();
        bad.extend_from_slice(&bad_tail);
        assert!(decode(&bad).is_err());
    }
    for eof_tail in [
        vec![0xFF, MARKER_COM, 0x00],          // payload len EOF
        vec![0xFF, MARKER_COM, 0x00, 0x04, 0], // payload EOF
        vec![0xFF, MARKER_DQT, 0x00, 4],       // truncated DQT between scans
        vec![0xFF, MARKER_DHT, 0x00, 4],       // truncated DHT between scans
        vec![0xFF, MARKER_DRI, 0x00, 4],       // truncated DRI between scans
        vec![0xFF, MARKER_DNL, 0x00, 4],       // truncated DNL between scans
        vec![0xFF, MARKER_SOS, 0x00, 4],       // truncated SOS between scans
        vec![0xFF, 0xFF],                      // trailing 0xFF at EOF
    ] {
        let mut trunc = zrl_prog[..second_sos_pos].to_vec();
        trunc.extend_from_slice(&eof_tail);
        assert!(decode_with_options(&trunc, &strict_inter).is_err());
        assert!(decode(&trunc).unwrap().warnings > 0);
    }

    // 8. Sequential, Progressive & Lossless Huffman / BitReader / Resync edge cases
    // 8a. Missing AC Huffman table in sequential scan, Missing DC in progressive
    let q_only = encode_tables_only(
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
        TablesMode::QUANT,
    )
    .unwrap();
    let mut seq_no_ac = q_only[..q_only.len() - 2].to_vec();
    seq_no_ac.extend_from_slice(&build_single_symbol_dht_segment(0x00, 0));
    seq_no_ac.extend_from_slice(&[
        0xFF,
        MARKER_SOF0,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x01,
        0,
        63,
        0, // ac_tbl_no = 1 missing!
    ]);
    let strict_opts = DecodeOptions {
        strict: true,
        strict_restart: true,
        ..DecodeOptions::default()
    };
    assert!(matches!(
        decode_with_options(&seq_no_ac, &strict_opts),
        Err(JpegError::MissingTables(_))
    ));

    let mut prog_no_dc = q_only[..q_only.len() - 2].to_vec();
    prog_no_dc.extend_from_slice(&[
        0xFF,
        MARKER_SOF2,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x10,
        0,
        0,
        0, // dc_tbl_no = 1 missing!
    ]);
    assert!(matches!(
        decode_with_options(&prog_no_dc, &strict_opts),
        Err(JpegError::MissingTables(_))
    ));

    // 8b. dc_cat > 15 in Sequential & Progressive, cat > 16 in Lossless, AC k >= 64 in Sequential
    let mut seq_cat16 = q_only[..q_only.len() - 2].to_vec();
    seq_cat16.extend_from_slice(&build_single_symbol_dht_segment(0x00, 16));
    seq_cat16.extend_from_slice(&build_single_symbol_dht_segment(0x10, 0x00));
    seq_cat16.extend_from_slice(&[
        0xFF,
        MARKER_SOF0,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x00,
        0,
        63,
        0,
        0x00,
        0xFF,
        MARKER_EOI,
    ]);
    assert!(matches!(
        decode_with_options(&seq_cat16, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));

    let mut prog_cat16 = q_only[..q_only.len() - 2].to_vec();
    prog_cat16.extend_from_slice(&build_single_symbol_dht_segment(0x00, 16));
    prog_cat16.extend_from_slice(&[
        0xFF,
        MARKER_SOF2,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x00,
        0,
        0,
        0,
        0x00,
        0xFF,
        MARKER_EOI,
    ]);
    assert!(matches!(
        decode_with_options(&prog_cat16, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));

    let mut ll_cat17 = vec![0xFF, MARKER_SOI];
    ll_cat17.extend_from_slice(&build_single_symbol_dht_segment(0x00, 17));
    ll_cat17.extend_from_slice(&[
        0xFF,
        MARKER_SOF3,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x00,
        1,
        0,
        0,
        0x00,
        0xFF,
        MARKER_EOI,
    ]);
    assert!(matches!(
        decode(&ll_cat17),
        Err(JpegError::InvalidHuffmanCode)
    ));

    // Sequential AC k >= 64 (DC=0 (1-bit '0'), AC=0xF1 repeated 4x with 0-bit '0' => k=64)
    let mut seq_ac_oob = q_only[..q_only.len() - 2].to_vec();
    seq_ac_oob.extend_from_slice(&build_single_symbol_dht_segment(0x00, 0));
    seq_ac_oob.extend_from_slice(&build_single_symbol_dht_segment(0x10, 0xF1));
    seq_ac_oob.extend_from_slice(&[
        0xFF,
        MARKER_SOF0,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x00,
        0,
        63,
        0,
        0x00,
        0x00,
        0x00,
        0x00,
        0xFF,
        MARKER_EOI,
    ]);
    assert!(matches!(
        decode_with_options(&seq_ac_oob, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));
    assert!(decode(&seq_ac_oob).unwrap().warnings > 0);

    // 8c. Progressive AC error branches: AC first k > se, AC refine s != 1, AC refine k > se, AC refine ZRL k > se
    let base_prog_hdr = {
        let mut v = q_only[..q_only.len() - 2].to_vec();
        v.extend_from_slice(&build_single_symbol_dht_segment(0x00, 0));
        v.extend_from_slice(&[
            0xFF,
            MARKER_SOF2,
            0x00,
            11,
            8,
            0,
            8,
            0,
            8,
            1,
            1,
            0x11,
            0,
            0xFF,
            MARKER_SOS,
            0x00,
            8,
            1,
            1,
            0x00,
            0,
            0,
            0,
            0x00, // DC scan = 0
        ]);
        v
    };
    for &(sym, ss, se, ah_al) in &[
        (0x31u8, 1u8, 2u8, 0x01u8), // AC first k > se
        (0x02u8, 1u8, 2u8, 0x10u8), // AC refine s != 1
        (0x31u8, 1u8, 2u8, 0x10u8), // AC refine k > se
        (0xF0u8, 1u8, 2u8, 0x10u8), // AC refine ZRL k > se
    ] {
        let mut s = base_prog_hdr.clone();
        if (ah_al >> 4) > 0 {
            // Supply a valid AC first pass (`ah=0, al=1`) so the progressive scan order is valid.
            s.extend_from_slice(&build_single_symbol_dht_segment(0x10, 0x00));
            s.extend_from_slice(&[0xFF, MARKER_SOS, 0x00, 8, 1, 1, 0x00, ss, se, 0x01, 0x00]);
        }
        s.extend_from_slice(&build_single_symbol_dht_segment(0x10, sym));
        s.extend_from_slice(&[
            0xFF, MARKER_SOS, 0x00, 8, 1, 1, 0x00, ss, se, ah_al, 0x00, 0x00, 0xFF, MARKER_EOI,
        ]);
        assert!(matches!(
            decode_with_options(&s, &strict_opts),
            Err(JpegError::CorruptData(_))
        ));
    }

    // 8d. BitReader edge cases: decode_huff self.bits < len, refill trailing 0xFF, restart extra 0xFF,
    //     resync EOI/fill/0xFF00/EOF, and finish_scan padding junk / 0xFF 0x00 / 0xFF EOF
    let mut br_lut2 = q_only[..q_only.len() - 2].to_vec();
    // DHT DC: bits=[0, 3, 1, 1, 1, 1, 1, 1, 1, 0..], vals=[0..=9] -> code 111111110 (len 9) = sym 9!
    // (leaves space > 0 per T.81 §C.2).
    br_lut2.extend_from_slice(&[
        0xFF, MARKER_DHT, 0x00, 29, 0x00, 0, 3, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2,
        3, 4, 5, 6, 7, 8, 9,
    ]);
    br_lut2.extend_from_slice(&build_single_symbol_dht_segment(0x10, 0x00));
    br_lut2.extend_from_slice(&[
        0xFF,
        MARKER_SOF0,
        0x00,
        11,
        8,
        0,
        16,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x00,
        0,
        63,
        0,
        // `00` (DC=0 block 0), `0` (AC=EOB block 0) => 3 bits used, 5 bits left `11111` -> len > 5 bits!
        0b000_11111,
        0xFF,
        0xFF, // also hits trailing 0xFF, 0xFF inside refill!
    ]);
    assert!(matches!(
        decode_with_options(&br_lut2, &strict_opts),
        Err(JpegError::UnexpectedEof)
    ));

    // Trailing 0xFF, 0xFF inside refill cleanly
    let mut seq_trail_ff = q_only[..q_only.len() - 2].to_vec();
    seq_trail_ff.extend_from_slice(&build_single_symbol_dht_segment(0x00, 15));
    seq_trail_ff.extend_from_slice(&build_single_symbol_dht_segment(0x10, 0x00));
    seq_trail_ff.extend_from_slice(&[
        0xFF,
        MARKER_SOF0,
        0x00,
        11,
        8,
        0,
        8,
        0,
        8,
        1,
        1,
        0x11,
        0,
        0xFF,
        MARKER_SOS,
        0x00,
        8,
        1,
        1,
        0x00,
        0,
        63,
        0,
        0x00,
        0xFF,
        0xFF,
    ]);
    assert!(matches!(
        decode_with_options(&seq_trail_ff, &strict_opts),
        Err(JpegError::UnexpectedEof)
    ));

    // Restart resync edge cases on 16x8 RI=1 grayscale baseline (2 MCUs: 1 restart interval):
    let ri_16x8 = encode_u8(
        &[128u8; 16 * 8],
        &EncodeConfig::new(16, 8, ColorSpace::Grayscale).with_restart_interval(1),
    )
    .unwrap();
    let rst0_idx = ri_16x8
        .windows(2)
        .position(|w| w == [0xFF, MARKER_RST0])
        .unwrap();
    // Case A: Exact boundary with multiple 0xFF fill bytes before RST0 -> clean Ok, 0 resyncs
    let mut fill_rst = ri_16x8[..rst0_idx].to_vec();
    fill_rst.extend_from_slice(&[0xFF, 0xFF, 0xFF, MARKER_RST0]);
    fill_rst.extend_from_slice(&ri_16x8[rst0_idx + 2..]);
    assert_eq!(decode(&fill_rst).unwrap().restart_resyncs, 0);

    // Case B: Permissive resync encounters EOI immediately (both in seen_marker and after >=12 junk bytes + 0xFF00)
    let mut resync_to_eoi = ri_16x8[..rst0_idx].to_vec();
    resync_to_eoi.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert_eq!(decode(&resync_to_eoi).unwrap().restart_resyncs, 1);

    let mut resync_scan_to_eoi = ri_16x8[..rst0_idx].to_vec();
    resync_scan_to_eoi.extend_from_slice(&[0x12; 12]);
    resync_scan_to_eoi.extend_from_slice(&[0xFF, 0x00, 0xFF, MARKER_EOI]);
    assert_eq!(decode(&resync_scan_to_eoi).unwrap().restart_resyncs, 1);

    // Case C: >=12 junk bytes + 0xFF 0x00 + extra 0xFF + RST0 before MCU 2, plus finish_scan junk/0xFF00/fill before EOI
    let mut resync_skip_stuff = ri_16x8[..rst0_idx].to_vec();
    resync_skip_stuff.extend_from_slice(&[0x12; 12]);
    resync_skip_stuff.extend_from_slice(&[0xFF, 0x00, 0xFF, 0xFF, MARKER_RST0]);
    let eoi_tail = &ri_16x8[rst0_idx + 2..ri_16x8.len() - 2];
    resync_skip_stuff.extend_from_slice(eoi_tail);
    resync_skip_stuff.extend_from_slice(&[0x34; 12]);
    resync_skip_stuff.extend_from_slice(&[0xFF, 0x00, 0xFF, 0xFF, MARKER_EOI]);
    assert_eq!(decode(&resync_skip_stuff).unwrap().restart_resyncs, 1);

    // Case D: Permissive resync hits 0xFF, 0xFF at EOF (after >=12 junk bytes) -> UnexpectedEof under strict_restart
    let mut resync_eof = ri_16x8[..rst0_idx].to_vec();
    resync_eof.extend_from_slice(&[0x12; 12]);
    resync_eof.extend_from_slice(&[0xFF, 0xFF]);
    assert!(matches!(
        decode_with_options(&resync_eof, &strict_opts),
        Err(JpegError::InvalidRestartMarker { .. } | JpegError::UnexpectedEof)
    ));

    // Case E: finish_scan hits trailing >=12 junk + 0xFF 0x00 + 0xFF, 0xFF at EOF without EOI -> Ok (finish_scan returns None)
    let valid_8x8 = encode_u8(
        &[128u8; 64],
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
    )
    .unwrap();
    let mut finish_ff_eof = valid_8x8[..valid_8x8.len() - 2].to_vec();
    finish_ff_eof.extend_from_slice(&[0x34; 12]);
    finish_ff_eof.extend_from_slice(&[0xFF, 0x00, 0xFF, 0xFF]);
    assert!(decode(&finish_ff_eof).is_ok());

    // 9. Byte-by-byte truncation sweep & strict-restart error sweep across every Progressive scan
    let mut mixed32 = vec![128u8; 32 * 32];
    for y in 0..16 {
        for x in 0..32 {
            if x < 8 && y < 8 {
                let v = 128.0
                    + 90.0
                        * ((2 * x + 1) as f64 * 4.0 * PI / 16.0).cos()
                        * ((2 * y + 1) as f64 * 4.0 * PI / 16.0).cos();
                mixed32[y * 32 + x] = v.round().clamp(0.0, 255.0) as u8;
            } else if x < 16 && y < 8 {
                let v = 128.0
                    + 10.0
                        * ((2 * x + 1) as f64 * 4.0 * PI / 16.0).cos()
                        * ((2 * y + 1) as f64 * 4.0 * PI / 16.0).cos();
                mixed32[y * 32 + x] = v.round().clamp(0.0, 255.0) as u8;
            } else {
                mixed32[y * 32 + x] = fold_u8(x * 13 + y * 7);
            }
        }
    }
    let prog_mixed = encode_u8(
        &mixed32,
        &EncodeConfig::new(32, 32, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Progressive)
            .with_quality(95)
            .with_restart_interval(2),
    )
    .unwrap();
    // Corrupt one RST0 in each scan and decode with strict_restart = true
    let strict_opts = DecodeOptions {
        strict_restart: true,
        ..DecodeOptions::default()
    };
    let mut scan_start_search = 0usize;
    while let Some(rel) = prog_mixed[scan_start_search..]
        .windows(2)
        .position(|w| w == [0xFF, MARKER_RST0])
    {
        let idx = scan_start_search + rel;
        let mut corrupted = prog_mixed.clone();
        corrupted[idx + 1] = MARKER_RST0 + 4;
        assert!(matches!(
            decode_with_options(&corrupted, &strict_opts),
            Err(JpegError::InvalidRestartMarker { .. })
        ));
        scan_start_search = idx + 2;
    }

    let rgb16 = gen_rgb_u8(16, 16);
    for jpg_ref in [
        prog_mixed,
        encode_u8(
            &rgb16,
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_mode(EncodingMode::Progressive)
                .with_restart_interval(1),
        )
        .unwrap(),
        encode_u8(
            &rgb16,
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_mode(EncodingMode::Baseline)
                .with_restart_interval(1),
        )
        .unwrap(),
        encode_u8(
            &rgb16,
            &EncodeConfig::new(16, 16, ColorSpace::Rgb)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0,
                })
                .with_restart_interval(16),
        )
        .unwrap(),
    ] {
        // Leave out the final bytes (EOI) since trailing-EOI-omitted streams are permissively accepted
        for cut in 0..jpg_ref.len().saturating_sub(4) {
            let _ = decode(&jpg_ref[..cut]);
        }
    }
}

#[test]
fn round1_spec_safety_and_fuzz_regressions() {
    // 1. T.81 Table F.1: 12-bit DCT DC tables use categories 0..=15 ONLY (0..=16 is SOF3 lossless).
    let t12 = Tables::standard_12bit(75);
    assert_eq!(
        t12.dc_huff[0].as_ref().unwrap().values,
        (0u8..=15).collect::<Vec<_>>()
    );
    assert_eq!(
        t12.dc_huff[1].as_ref().unwrap().values,
        (0u8..=15).collect::<Vec<_>>()
    );

    // 2. Lossless SOF3 forbids lossy YCbCr/YCCK and enforces restart_interval % mcu_cols == 0.
    let ll_cfg_bad_ycc =
        EncodeConfig::new(8, 8, ColorSpace::YCbCr).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        });
    assert!(matches!(
        encode_u8(&[128u8; 64 * 3], &ll_cfg_bad_ycc),
        Err(JpegError::InvalidParameter(_))
    ));
    let ll_cfg_bad_ri = EncodeConfig::new(9, 5, ColorSpace::Rgb)
        .with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        })
        .with_restart_interval(4);
    assert!(matches!(
        encode_u8(&[100u8; 9 * 5 * 3], &ll_cfg_bad_ri),
        Err(JpegError::InvalidParameter(_))
    ));
    let ll_cfg_ok_ri = ll_cfg_bad_ri.with_restart_interval(9);
    let ll_ok = encode_u8(&gen_rgb_u8(9, 5), &ll_cfg_ok_ri).unwrap();
    assert_eq!(
        decode(&ll_ok).unwrap().samples.as_u8().unwrap(),
        &gen_rgb_u8(9, 5)
    );

    // 3. encode_u16/raw with precision=8 uses 8-bit level-shift (-128), and sample range is checked.
    let gray8_as_u16: Vec<u16> = gen_gray_u8(16, 16).into_iter().map(u16::from).collect();
    let cfg_u16_p8 = EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_quality(90);
    let jpg_u16_p8 = encode_u16(&gray8_as_u16, &cfg_u16_p8).unwrap();
    let jpg_u8_p8 = encode_u8(&gen_gray_u8(16, 16), &cfg_u16_p8).unwrap();
    assert_eq!(
        decode(&jpg_u16_p8).unwrap().samples.as_u8().unwrap(),
        decode(&jpg_u8_p8).unwrap().samples.as_u8().unwrap()
    );
    assert!(matches!(
        encode_u16(&[256u16; 16 * 16], &cfg_u16_p8),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_planar_u16(
            &[&[256u16; 64]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale),
            None,
            TablesMode::BOTH
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    assert!(matches!(
        encode_raw_mcu_u16(
            &vec![4096u16; raw_mcu_buffer_len(16, 16, 2, 2).unwrap()],
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(Subsampling::S420),
            None,
            TablesMode::BOTH,
        ),
        Err(JpegError::InvalidParameter(_))
    ));
    let sub8_ll = EncodeConfig::new(8, 8, ColorSpace::Grayscale)
        .with_precision(6)
        .with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        });
    assert!(matches!(
        encode_u8(&[64u8; 64], &sub8_ll),
        Err(JpegError::InvalidParameter(_))
    ));

    // 4. Progressive honors TablesMode::NONE / QUANT_ONLY (no DHT emitted when external tables given).
    let prog_cfg = EncodeConfig::new(16, 16, ColorSpace::YCbCr)
        .with_mode(EncodingMode::Progressive)
        .with_optimize_huffman(false);
    let ext_tbls = Tables::standard_8bit(75);
    let prog_none = encode_with_tables_u8(
        &gen_rgb_u8(16, 16),
        &prog_cfg,
        Some(&ext_tbls),
        TablesMode::NONE,
    )
    .unwrap();
    assert!(!prog_none.windows(2).any(|w| w == [0xFF, MARKER_DHT]));
    assert!(decode_with_tables(&prog_none, &ext_tbls, &DecodeOptions::default()).is_ok());

    // 5. Zero DQT rejection in merge_from + write_tables_stream + encode.
    let mut bad_tbls = Tables::standard_8bit(75);
    bad_tbls.quant[0] = Some(QuantTable { values: [0; 64] });
    assert!(matches!(
        write_tables_stream(&bad_tbls, TablesMode::QUANT),
        Err(JpegError::InvalidDqt(_))
    ));
    let mut base_tbls = Tables::standard_8bit(75);
    base_tbls.merge_from(&bad_tbls);
    assert!(matches!(
        encode_with_tables_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr),
            Some(&base_tbls),
            TablesMode::NONE,
        ),
        Err(JpegError::InvalidDqt(_))
    ));

    // 6. force_baseline = false at q=5 promotes Baseline to SOF1 with 16-bit DQT (`Pq=1`).
    let mut fb_cfg = EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_quality(5);
    fb_cfg.force_baseline = false;
    let fb_jpg = encode_u8(&[128u8; 64], &fb_cfg).unwrap();
    let dqt_pos = fb_jpg
        .windows(2)
        .position(|w| w == [0xFF, MARKER_DQT])
        .unwrap();
    assert_eq!(fb_jpg[dqt_pos + 4] >> 4, 1);
    assert_eq!(
        decode(&fb_jpg).unwrap().sof_kind,
        SofKind::ExtendedSequential
    );

    // 7. DNL Lp!=4 and lenient MJPEG / truncated 4:2:0 & 4:4:0 regressions (zero panics).
    let dnl_bad = vec![0xFF, MARKER_SOI, 0xFF, MARKER_DNL, 0x00, 0x06, 0, 8, 0, 0];
    assert!(decode(&dnl_bad).is_err());
    for (sub, w, h) in [(Subsampling::S420, 17, 20), (Subsampling::S440, 17, 20)] {
        let j = encode_u8(
            &gen_rgb_u8(w, h),
            &EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr)
                .with_subsampling(sub)
                .with_optimize_huffman(false),
        )
        .unwrap();
        let sos = j.windows(2).position(|x| x == [0xFF, MARKER_SOS]).unwrap();
        for cut in (sos + 14)..j.len().saturating_sub(2) {
            let dec = decode(&j[..cut]).unwrap();
            assert_eq!((dec.width, dec.height), (w as u32, h as u32));
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn exhaustive_remaining_codec_and_error_paths() {
    use jpeg_rs::markers::{
        MARKER_APP14, STD_AC_LUMA_BITS, STD_AC_LUMA_VALS, STD_DC_LUMA_BITS, STD_DC_LUMA_VALS,
    };

    fn push_marker_seg(dst: &mut Vec<u8>, marker: u8, payload: &[u8]) {
        dst.push(0xFF);
        dst.push(marker);
        let len = (payload.len() + 2) as u16;
        dst.extend_from_slice(&len.to_be_bytes());
        dst.extend_from_slice(payload);
    }

    fn push_dht_seg(dst: &mut Vec<u8>, class_id: u8, spec: &HuffTableSpec) {
        let mut p = vec![class_id];
        p.extend_from_slice(&spec.bits);
        p.extend_from_slice(&spec.values);
        push_marker_seg(dst, MARKER_DHT, &p);
    }

    fn build_bit_encoder(spec: &HuffTableSpec) -> [(u32, u8); 256] {
        let mut out = [(0u32, 0u8); 256];
        let mut code = 0u32;
        let mut k = 0usize;
        for (len_idx, &count) in spec.bits.iter().enumerate() {
            let len = (len_idx + 1) as u8;
            for _ in 0..count {
                let sym = usize::from(spec.values[k]);
                out[sym] = (code, len);
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        out
    }

    struct RawBitWriter(Vec<u8>, u32, u8);
    impl RawBitWriter {
        fn new() -> Self {
            Self(Vec::new(), 0, 0)
        }
        fn push_bits(&mut self, bits: u32, len: u8) {
            for i in (0..len).rev() {
                self.1 = (self.1 << 1) | ((bits >> i) & 1);
                self.2 += 1;
                if self.2 == 8 {
                    let b = self.1 as u8;
                    self.0.push(b);
                    if b == 0xFF {
                        self.0.push(0x00);
                    }
                    self.1 = 0;
                    self.2 = 0;
                }
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.2 > 0 {
                let rem = 8 - self.2;
                self.push_bits((1u32 << rem) - 1, rem);
            }
            self.0
        }
    }

    fn strip_markers(jpg: &[u8], marker_to_strip: u8) -> Vec<u8> {
        let mut out = vec![0xFF, MARKER_SOI];
        let mut i = 2usize;
        while i + 1 < jpg.len() {
            if jpg[i] != 0xFF {
                out.extend_from_slice(&jpg[i..]);
                break;
            }
            let m = jpg[i + 1];
            if m == MARKER_EOI {
                out.push(0xFF);
                out.push(MARKER_EOI);
                break;
            }
            if m == MARKER_SOS {
                out.extend_from_slice(&jpg[i..]);
                break;
            }
            let len = u16::from_be_bytes([jpg[i + 2], jpg[i + 3]]) as usize;
            if m != marker_to_strip {
                out.extend_from_slice(&jpg[i..i + 2 + len]);
            }
            i += 2 + len;
        }
        out
    }

    // 1. Direct color.rs 8-bit valid conversions (>1024 px chunking + tail).
    let rgb_big = gen_rgb_u8(48, 32);
    let px_cnt = 48 * 32;
    let (mut y8, mut cb8, mut cr8, mut rgb_rt) = (
        vec![0u8; px_cnt],
        vec![0u8; px_cnt],
        vec![0u8; px_cnt],
        vec![0u8; px_cnt * 3],
    );
    rgb_to_ycbcr_planes_8(&rgb_big, &mut y8, &mut cb8, &mut cr8).unwrap();
    ycbcr_planes_to_rgb_8(&y8, &cb8, &cr8, &mut rgb_rt).unwrap();
    assert!(psnr_u8(&rgb_big, &rgb_rt) > 45.0);
    let mut cmyk_rt = vec![0u8; px_cnt * 4];
    ycck_planes_to_cmyk_8(&y8, &cb8, &cr8, &y8, &mut cmyk_rt).unwrap();
    assert_eq!(cmyk_rt.len(), px_cnt * 4);
    let cmyk_big = gen_cmyk_u8(48, 32);
    let mut k8 = vec![0u8; px_cnt];
    cmyk_to_ycck_planes_8(&cmyk_big, &mut y8, &mut cb8, &mut cr8, &mut k8).unwrap();

    // Valid 12-bit color.rs roundtrips (> 512 px chunking + tail).
    let rgb12_big: Vec<u16> = rgb_big.iter().map(|&b| u16::from(b) << 4).collect();
    let (mut y12, mut cb12, mut cr12, mut rgb12_rt) = (
        vec![0u16; px_cnt],
        vec![0u16; px_cnt],
        vec![0u16; px_cnt],
        vec![0u16; px_cnt * 3],
    );
    rgb_to_ycbcr_planes_12(&rgb12_big, &mut y12, &mut cb12, &mut cr12).unwrap();
    ycbcr_planes_to_rgb_12(&y12, &cb12, &cr12, &mut rgb12_rt).unwrap();
    let cmyk12_big: Vec<u16> = cmyk_big.iter().map(|&b| u16::from(b) << 4).collect();
    let mut k12 = vec![0u16; px_cnt];
    let mut cmyk12_rt = vec![0u16; px_cnt * 4];
    cmyk_to_ycck_planes_12(&cmyk12_big, &mut y12, &mut cb12, &mut cr12, &mut k12).unwrap();
    ycck_planes_to_cmyk_12(&y12, &cb12, &cr12, &k12, &mut cmyk12_rt).unwrap();
    assert_eq!(cmyk12_rt.len(), px_cnt * 4);

    let strict_opts = DecodeOptions {
        strict: true,
        ..DecodeOptions::default()
    };
    let box_opts = DecodeOptions {
        fancy_upsampling: false,
        ..DecodeOptions::default()
    };

    // 2. Progressive reconstruction across all upsampling paths, colorspaces, and h > 16.
    for sub in [
        Subsampling::S444,
        Subsampling::S422,
        Subsampling::S440,
        Subsampling::S420,
        Subsampling::Custom([(4, 1), (1, 1), (1, 1), (1, 1)]),
    ] {
        let img = encode_u8(
            &gen_rgb_u8(48, 36),
            &EncodeConfig::new(48, 36, ColorSpace::YCbCr)
                .with_mode(EncodingMode::Progressive)
                .with_subsampling(sub)
                .with_quality(80),
        )
        .unwrap();
        let d_fancy = decode(&img).unwrap();
        assert!(psnr_u8(&gen_rgb_u8(48, 36), d_fancy.samples.as_u8().unwrap()) > 25.0);
        let d_box = decode_with_options(&img, &box_opts).unwrap();
        assert_eq!(d_box.color_space, ColorSpace::Rgb);
    }
    let g_prog = encode_u8(
        &gen_gray_u8(19, 13),
        &EncodeConfig::new(19, 13, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Progressive)
            .with_quality(85),
    )
    .unwrap();
    assert_eq!(decode(&g_prog).unwrap().color_space, ColorSpace::Grayscale);

    let rgb_prog = encode_u8(
        &gen_rgb_u8(21, 19),
        &EncodeConfig::new(21, 19, ColorSpace::Rgb)
            .with_mode(EncodingMode::Progressive)
            .with_quality(85),
    )
    .unwrap();
    assert_eq!(decode(&rgb_prog).unwrap().color_space, ColorSpace::Rgb);

    let cmyk_src = gen_cmyk_u8(24, 20);
    for cs in [ColorSpace::Cmyk, ColorSpace::Ycck] {
        let j = encode_u8(
            &cmyk_src,
            &EncodeConfig::new(24, 20, cs)
                .with_mode(EncodingMode::Progressive)
                .with_quality(85),
        )
        .unwrap();
        let d = decode(&j).unwrap();
        assert_eq!(d.color_space, ColorSpace::Cmyk);
    }

    // 3. Large baseline encodings (w >= 64 -> batch8 + 444_mcu8_row + stage drain) & restart intervals.
    for (cs, sub) in [
        (ColorSpace::Grayscale, Subsampling::S444),
        (ColorSpace::YCbCr, Subsampling::S444),
        (ColorSpace::YCbCr, Subsampling::S420),
        (ColorSpace::YCbCr, Subsampling::S422),
    ] {
        let nc = if cs == ColorSpace::Grayscale { 1 } else { 3 };
        let px: Vec<u8> = if nc == 1 {
            gen_gray_u8(75, 19)
        } else {
            gen_rgb_u8(75, 19)
        };
        for ri in [0u16, 3] {
            let j = encode_u8(
                &px,
                &EncodeConfig::new(75, 19, cs)
                    .with_subsampling(sub)
                    .with_optimize_huffman(false)
                    .with_restart_interval(ri),
            )
            .unwrap();
            let d = decode(&j).unwrap();
            assert_eq!((d.width, d.height), (75, 19));
        }
    }
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let noisy_rgb: Vec<u8> = (0..(128 * 64 * 3))
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 24) as u8
        })
        .collect();
    let j_noisy_444 = encode_u8(
        &noisy_rgb,
        &EncodeConfig::new(128, 64, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S444)
            .with_quality(95)
            .with_optimize_huffman(false),
    )
    .unwrap();
    assert!(decode(&j_noisy_444).is_ok());
    let j_noisy_opt = encode_u8(
        &noisy_rgb,
        &EncodeConfig::new(128, 64, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_quality(100)
            .with_optimize_huffman(true),
    )
    .unwrap();
    assert!(decode(&j_noisy_opt).is_ok());

    // 4. `encode_raw_planar_u8` (`optimize=false` & `true`, `batch8`, `ri`), `encode_raw_planar_u16`/`mcu_u16` (p=8), `with_force_baseline`.
    let raw_y = gen_gray_u8(72, 16);
    let raw_c = gen_gray_u8(36, 8);
    let cfg_raw_std = EncodeConfig::new(72, 16, ColorSpace::YCbCr)
        .with_subsampling(Subsampling::S420)
        .with_optimize_huffman(false)
        .with_restart_interval(2)
        .with_force_baseline(true);
    let j_raw_std = encode_raw_planar_u8(
        &[&raw_y, &raw_c, &raw_c],
        &cfg_raw_std,
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    assert!(decode(&j_raw_std).is_ok());
    let j_raw_opt = encode_raw_planar_u8(
        &[&raw_y, &raw_c, &raw_c],
        &cfg_raw_std
            .with_optimize_huffman(true)
            .with_restart_interval(0),
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    assert!(decode(&j_raw_opt).is_ok());
    let ry_edge = gen_gray_u8(13, 11);
    let rc_edge = gen_gray_u8(7, 6);
    let cfg_edge = EncodeConfig::new(13, 11, ColorSpace::YCbCr)
        .with_subsampling(Subsampling::S420)
        .with_optimize_huffman(false);
    assert!(
        encode_raw_planar_u8(
            &[&ry_edge, &rc_edge, &rc_edge],
            &cfg_edge,
            None,
            TablesMode::BOTH
        )
        .is_ok()
    );
    let ry16_edge: Vec<u16> = ry_edge.iter().map(|&b| u16::from(b)).collect();
    let rc16_edge: Vec<u16> = rc_edge.iter().map(|&b| u16::from(b)).collect();
    assert!(
        encode_raw_planar_u16(
            &[&ry16_edge, &rc16_edge, &rc16_edge],
            &cfg_edge,
            None,
            TablesMode::BOTH
        )
        .is_ok()
    );
    let mcu_u8 = pack_planes_to_raw_mcu(&ry_edge, &rc_edge, &rc_edge, 13, 11, 2, 2).unwrap();
    let mcu_u16: Vec<u16> = mcu_u8.iter().map(|&b| u16::from(b)).collect();
    assert!(encode_raw_mcu_u16(&mcu_u16, &cfg_edge, None, TablesMode::BOTH).is_ok());
    let mut big_qt = Tables::standard_8bit(75);
    big_qt.quant[0] = Some(QuantTable { values: [2000; 64] });
    let j_nofb = encode_with_tables_u8(
        &gen_gray_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_force_baseline(false),
        Some(&big_qt),
        TablesMode::BOTH,
    )
    .unwrap();
    assert_eq!(
        decode(&j_nofb).unwrap().sof_kind,
        SofKind::ExtendedSequential
    );

    // 4b. `encode_raw_planar_u8` in Lossless mode (`encode_planes_internal_u8` Lossless arm + closures)
    // and Progressive RGB with `TablesMode::NONE` and `dc_huff[1] = None` (fallback `e0.clone()`).
    let raw_ll = gen_gray_u8(12, 8);
    let j_raw_ll = encode_raw_planar_u8(
        &[&raw_ll, &raw_ll, &raw_ll],
        &EncodeConfig::new(12, 8, ColorSpace::Rgb).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    assert!(decode(&j_raw_ll).is_ok());

    let mut prog_rgb_tbl = Tables::standard_8bit(75);
    prog_rgb_tbl.dc_huff[1] = None;
    let j_prog_rgb_fallback = encode_with_tables_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Rgb)
            .with_mode(EncodingMode::Progressive)
            .with_optimize_huffman(false),
        Some(&prog_rgb_tbl),
        TablesMode::NONE,
    )
    .unwrap();
    assert!(
        decode_with_tables(
            &j_prog_rgb_fallback,
            &prog_rgb_tbl,
            &DecodeOptions::default()
        )
        .is_ok()
    );

    // Large 512x128 gradient+noise baseline forces `BitWriter::drain_stage()` inside `flush_u32_stuffed()`.
    let big_rgb = gen_rgb_u8(512, 128);
    let j_big = encode_u8(
        &big_rgb,
        &EncodeConfig::new(512, 128, ColorSpace::YCbCr)
            .with_quality(95)
            .with_optimize_huffman(false),
    )
    .unwrap();
    assert_eq!(decode(&j_big).unwrap().width, 512);

    // 5. Progressive Grayscale with fixed external AC table having EOBn (`0x10`, `0x20`) + uniform EOB overflow.
    let mut eob_tbl = Tables::standard_8bit(75);
    let mut ac_spec = HuffTableSpec {
        bits: [0; 16],
        values: vec![0x00, 0x10, 0x20, 0x01],
    };
    ac_spec.bits[1] = 3;
    ac_spec.bits[2] = 1;
    eob_tbl.ac_huff[0] = Some(ac_spec.clone());
    eob_tbl.ac_huff[1] = Some(ac_spec);
    let j_prog_eob = encode_with_tables_u8(
        &[128u8; 64 * 64],
        &EncodeConfig::new(64, 64, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Progressive)
            .with_optimize_huffman(false)
            .with_restart_interval(2),
        Some(&eob_tbl),
        TablesMode::NONE,
    )
    .unwrap();
    assert!(decode_with_tables(&j_prog_eob, &eob_tbl, &DecodeOptions::default()).is_ok());

    // 6. Lossless SOF3: all predictors 1..=7 on 8-bit Gray, 16-bit Gray, 16-bit RGB, 8-bit CMYK, + padded 2x2 pt=1.
    let g8 = gen_gray_u8(19, 13);
    let g16: Vec<u16> = g8
        .iter()
        .enumerate()
        .map(|(i, &b)| ((b as u16) << 8) | ((i as u16 * 17) & 0xFF))
        .collect();
    let rgb16: Vec<u16> = gen_rgb_u8(15, 11)
        .iter()
        .enumerate()
        .map(|(i, &b)| ((b as u16) << 8) | ((i as u16 * 13) & 0xFF))
        .collect();
    for psv in 1..=7u8 {
        let jg8 = encode_u8(
            &g8,
            &EncodeConfig::new(19, 13, ColorSpace::Grayscale).with_mode(EncodingMode::Lossless {
                predictor: psv,
                point_transform: 0,
            }),
        )
        .unwrap();
        assert_eq!(decode(&jg8).unwrap().samples.as_u8().unwrap(), &g8);

        let jg16 = encode_u16(
            &g16,
            &EncodeConfig::new(19, 13, ColorSpace::Grayscale)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: psv,
                    point_transform: 0,
                }),
        )
        .unwrap();
        assert_eq!(decode(&jg16).unwrap().samples.as_u16().unwrap(), &g16);

        let jr16 = encode_u16(
            &rgb16,
            &EncodeConfig::new(15, 11, ColorSpace::Rgb)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: psv,
                    point_transform: 0,
                }),
        )
        .unwrap();
        assert_eq!(decode(&jr16).unwrap().samples.as_u16().unwrap(), &rgb16);
    }
    let jcmyk_ll = encode_u8(
        &gen_cmyk_u8(15, 11),
        &EncodeConfig::new(15, 11, ColorSpace::Cmyk).with_mode(EncodingMode::Lossless {
            predictor: 5,
            point_transform: 0,
        }),
    )
    .unwrap();
    assert_eq!(
        decode(&jcmyk_ll).unwrap().samples.as_u8().unwrap(),
        &gen_cmyk_u8(15, 11)
    );
    let ll_sub = encode_u8(
        &gen_rgb_u8(9, 5),
        &EncodeConfig::new(9, 5, ColorSpace::Rgb)
            .with_subsampling(Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]))
            .with_restart_interval(5)
            .with_mode(EncodingMode::Lossless {
                predictor: 4,
                point_transform: 1,
            }),
    )
    .unwrap();
    assert!(decode(&ll_sub).is_ok());

    // 7. Incomplete external Huffman table errors across encode paths (`0x01` only, missing `0x00` EOB!).
    let incomplete_huff = HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x01],
    };
    let mut bad_enc_tbls = Tables::standard_8bit(75);
    bad_enc_tbls.dc_huff[0] = Some(incomplete_huff.clone());
    bad_enc_tbls.ac_huff[0] = Some(incomplete_huff);
    for (cs, sub, mode) in [
        (
            ColorSpace::Grayscale,
            Subsampling::S444,
            EncodingMode::Baseline,
        ),
        (ColorSpace::YCbCr, Subsampling::S444, EncodingMode::Baseline),
        (ColorSpace::YCbCr, Subsampling::S420, EncodingMode::Baseline),
        (ColorSpace::YCbCr, Subsampling::S422, EncodingMode::Baseline),
        (
            ColorSpace::Grayscale,
            Subsampling::S444,
            EncodingMode::Progressive,
        ),
        (
            ColorSpace::Grayscale,
            Subsampling::S444,
            EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            },
        ),
        (
            ColorSpace::Rgb,
            Subsampling::S444,
            EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            },
        ),
    ] {
        let nc = if cs == ColorSpace::Grayscale { 1 } else { 3 };
        let px: Vec<u8> = if nc == 1 {
            gen_gray_u8(64, 16)
        } else {
            gen_rgb_u8(64, 16)
        };
        let mut t = bad_enc_tbls.clone();
        if mode == EncodingMode::Baseline && nc == 3 {
            t.dc_huff[1] = t.dc_huff[0].clone();
            t.ac_huff[1] = t.ac_huff[0].clone();
        }
        assert!(
            encode_with_tables_u8(
                &px,
                &EncodeConfig::new(64, 16, cs)
                    .with_subsampling(sub)
                    .with_mode(mode)
                    .with_optimize_huffman(false),
                Some(&t),
                TablesMode::NONE,
            )
            .is_err()
        );
    }

    // 8. MJPEG (no DHT -> std_dct_huff_table all 4 slots), zero DQT warning, and all-1s DHT error.
    let full_420 = encode_u8(
        &gen_rgb_u8(24, 24),
        &EncodeConfig::new(24, 24, ColorSpace::YCbCr).with_optimize_huffman(false),
    )
    .unwrap();
    let mjpeg_no_dht = strip_markers(&full_420, MARKER_DHT);
    assert!(decode_with_options(&mjpeg_no_dht, &strict_opts).is_err());
    let dec_mjpeg = decode(&mjpeg_no_dht).unwrap();
    assert!(dec_mjpeg.warnings >= 4);

    let mut bad_dht_jpg = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut bad_dht_jpg,
        0,
        &HuffTableSpec {
            bits: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            values: vec![0, 1],
        },
    );
    assert!(matches!(
        decode(&bad_dht_jpg),
        Err(JpegError::InvalidDht(_))
    ));

    let mut zero_dqt_jpg = full_420;
    let dqt_off = zero_dqt_jpg
        .windows(2)
        .position(|w| w == [0xFF, MARKER_DQT])
        .unwrap();
    zero_dqt_jpg[dqt_off + 5] = 0;
    let dec_zdqt = decode(&zero_dqt_jpg).unwrap();
    assert!(dec_zdqt.warnings > 0);
    assert!(decode_with_options(&zero_dqt_jpg, &strict_opts).is_err());

    // 9. Truncation & restart error branches across Gray, 1x1, 4:2:0/4:4:0/YCCK (`h=64` for `has_held_row`), 4:2:2, CMYK, Custom.
    for (cs, sub, w, h, ri) in [
        (
            ColorSpace::Grayscale,
            Subsampling::S444,
            24usize,
            24usize,
            1u16,
        ),
        (ColorSpace::YCbCr, Subsampling::S444, 24, 24, 0),
        (ColorSpace::YCbCr, Subsampling::S420, 48, 64, 0),
        (ColorSpace::YCbCr, Subsampling::S440, 48, 64, 0),
        (ColorSpace::YCbCr, Subsampling::S422, 32, 16, 1),
        (ColorSpace::Ycck, Subsampling::S420, 48, 64, 0),
        (ColorSpace::Cmyk, Subsampling::S444, 24, 48, 0),
        (
            ColorSpace::YCbCr,
            Subsampling::Custom([(1, 2), (2, 1), (1, 1), (1, 1)]),
            16,
            32,
            0,
        ),
        (
            ColorSpace::YCbCr,
            Subsampling::Custom([(1, 4), (1, 2), (1, 1), (1, 1)]),
            32,
            64,
            0,
        ),
    ] {
        let px: Vec<u8> = match cs {
            ColorSpace::Grayscale => gen_gray_u8(w, h),
            ColorSpace::Cmyk | ColorSpace::Ycck => gen_cmyk_u8(w, h),
            _ => gen_rgb_u8(w, h),
        };
        let j = encode_u8(
            &px,
            &EncodeConfig::new(w as u32, h as u32, cs)
                .with_subsampling(sub)
                .with_restart_interval(ri)
                .with_optimize_huffman(false),
        )
        .unwrap();
        let d_full = decode(&j).unwrap();
        assert_eq!((d_full.width, d_full.height), (w as u32, h as u32));
        // Truncate scan data cleanly between `[sos+12..eoi]` so `has_held_row == true` paths always fire!
        let sos = j.windows(2).position(|x| x == [0xFF, MARKER_SOS]).unwrap();
        let scan_start = sos + 12;
        let scan_end = j.len().saturating_sub(2);
        if scan_end > scan_start + 8 {
            for frac in [25usize, 50, 75] {
                let cut = scan_start + (scan_end - scan_start) * frac / 100;
                let d_trunc = decode(&j[..cut]).unwrap();
                assert!(d_trunc.warnings > 0);
                assert!(decode_with_options(&j[..cut], &strict_opts).is_err());
            }
        }
    }
    // 4:2:2 restart marker (`FF D0`) replaced with `EOI` (`FF D9`) and truncated with trailing `FF FF`.
    let j422_ri = encode_u8(
        &gen_rgb_u8(32, 16),
        &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S422)
            .with_restart_interval(1)
            .with_optimize_huffman(false),
    )
    .unwrap();
    if let Some(rst_pos) = j422_ri.windows(2).position(|x| x == [0xFF, MARKER_RST0]) {
        let mut bad_rst = j422_ri.clone();
        bad_rst[rst_pos + 1] = MARKER_EOI;
        assert!(decode(&bad_rst).unwrap().warnings > 0);
        let mut ff_eof = j422_ri[..rst_pos].to_vec();
        ff_eof.extend_from_slice(&[0xFF, 0xFF]);
        assert!(decode(&ff_eof).unwrap().warnings > 0);
    }
    // Grayscale `ri = 1` truncated before `RST0` (`decode_seq_fast_gray` `L846-852`).
    let jg_ri = encode_u8(
        &gen_gray_u8(24, 24),
        &EncodeConfig::new(24, 24, ColorSpace::Grayscale)
            .with_restart_interval(1)
            .with_optimize_huffman(false),
    )
    .unwrap();
    if let Some(grst) = jg_ri.windows(2).position(|x| x == [0xFF, MARKER_RST0]) {
        assert!(decode(&jg_ri[..grst]).unwrap().warnings > 0);
    }

    // 16-bit SOF3 `diff = -32768` (`cat == 16`) via general `decode_lossless_scan` (`ri = 4`).
    let ll16_ext = vec![
        0x0000u16, 0x8000, 0x0000, 0x8000, 0x8000, 0x0000, 0x8000, 0x0000, 0x0000, 0x8000, 0x0000,
        0x8000, 0x8000, 0x0000, 0x8000, 0x0000,
    ];
    let j_ll16_ext = encode_u16(
        &ll16_ext,
        &EncodeConfig::new(4, 4, ColorSpace::Grayscale)
            .with_precision(16)
            .with_restart_interval(4)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    assert_eq!(
        decode(&j_ll16_ext).unwrap().samples.as_u16().unwrap(),
        &ll16_ext
    );

    // 10. Trailing COM marker before EOI (baseline & lossless) + single-comp 2x2 Grayscale + JFIF/APP14 SOF3 + missing DC slot.
    let g_base = encode_u8(
        &gen_gray_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_optimize_huffman(false),
    )
    .unwrap();
    // Trailing COM marker before EOI (valid) AND trailing corrupt DHT before EOI (`Err` from `advance_to_next_scan`).
    let mut g_with_com = g_base[..g_base.len() - 2].to_vec();
    push_marker_seg(&mut g_with_com, MARKER_COM, b"hi");
    g_with_com.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&g_with_com).is_ok());
    let mut g_bad_trail = g_base[..g_base.len() - 2].to_vec();
    push_marker_seg(&mut g_bad_trail, MARKER_DHT, &[0x00, 1]);
    g_bad_trail.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&g_bad_trail).is_err());

    let ll_base = encode_u8(
        &gen_gray_u8(8, 8),
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    let mut ll_with_com = ll_base[..ll_base.len() - 2].to_vec();
    push_marker_seg(&mut ll_with_com, MARKER_COM, b"hi");
    ll_with_com.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&ll_with_com).is_ok());
    let mut ll_bad_trail = ll_base[..ll_base.len() - 2].to_vec();
    push_marker_seg(&mut ll_bad_trail, MARKER_DHT, &[0x00, 1]);
    ll_bad_trail.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&ll_bad_trail).is_err());

    let dc_enc = build_bit_encoder(&HuffTableSpec {
        bits: STD_DC_LUMA_BITS,
        values: STD_DC_LUMA_VALS.to_vec(),
    });
    let ac_enc = build_bit_encoder(&HuffTableSpec {
        bits: STD_AC_LUMA_BITS,
        values: STD_AC_LUMA_VALS.to_vec(),
    });

    let mut g2x2 = vec![0xFF, MARKER_SOI];
    let mut dqt_p = vec![0u8];
    dqt_p.extend_from_slice(&[1u8; 64]);
    push_marker_seg(&mut g2x2, MARKER_DQT, &dqt_p);
    push_dht_seg(
        &mut g2x2,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(
        &mut g2x2,
        0x10,
        &HuffTableSpec {
            bits: STD_AC_LUMA_BITS,
            values: STD_AC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(&mut g2x2, MARKER_SOF0, &[8, 0, 16, 0, 16, 1, 1, 0x22, 0]);
    push_marker_seg(&mut g2x2, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut bw = RawBitWriter::new();
    for _ in 0..4 {
        bw.push_bits(dc_enc[0].0, dc_enc[0].1);
        bw.push_bits(ac_enc[0].0, ac_enc[0].1);
    }
    g2x2.extend_from_slice(&bw.finish());
    g2x2.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert_eq!(decode(&g2x2).unwrap().color_space, ColorSpace::Grayscale);

    let mut ycbcr_ll = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut ycbcr_ll,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(
        &mut ycbcr_ll,
        MARKER_SOF3,
        &[8, 0, 4, 0, 4, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0],
    );
    push_marker_seg(&mut ycbcr_ll, MARKER_SOS, &[3, 1, 0, 2, 0, 3, 0, 1, 0, 0]);
    let mut bw_ll = RawBitWriter::new();
    for _ in 0..(4 * 4 * 3) {
        bw_ll.push_bits(dc_enc[0].0, dc_enc[0].1);
    }
    ycbcr_ll.extend_from_slice(&bw_ll.finish());
    ycbcr_ll.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert_eq!(decode(&ycbcr_ll).unwrap().color_space, ColorSpace::Rgb);

    let mut ycck_ll = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut ycck_ll, MARKER_APP14, b"Adobe\0\x64\0\0\0\0\x02");
    push_dht_seg(
        &mut ycck_ll,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(
        &mut ycck_ll,
        MARKER_SOF3,
        &[
            8, 0, 4, 0, 4, 4, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 4, 0x11, 0,
        ],
    );
    push_marker_seg(
        &mut ycck_ll,
        MARKER_SOS,
        &[4, 1, 0, 2, 0, 3, 0, 4, 0, 1, 0, 0],
    );
    let mut bw_ycck = RawBitWriter::new();
    for _ in 0..(4 * 4 * 4) {
        bw_ycck.push_bits(dc_enc[0].0, dc_enc[0].1);
    }
    ycck_ll.extend_from_slice(&bw_ycck.finish());
    ycck_ll.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert_eq!(decode(&ycck_ll).unwrap().color_space, ColorSpace::Cmyk);

    let mut ll_notbl = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut ll_notbl,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(&mut ll_notbl, MARKER_SOF3, &[8, 0, 4, 0, 4, 1, 1, 0x11, 0]);
    push_marker_seg(&mut ll_notbl, MARKER_SOS, &[1, 1, 0x10, 1, 0, 0]);
    ll_notbl.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode(&ll_notbl),
        Err(JpegError::MissingTables(_))
    ));

    // 11. 16-bit Huffman codes (decode_huff_long_regs + decode_huff_slow) & AC k>=64 OOB errors.
    let long_bits = [1u8; 16];
    let long_ac_spec = HuffTableSpec {
        bits: long_bits,
        values: vec![
            0x00, 0x01, 0x11, 0x21, 0x31, 0x41, 0x51, 0x61, 0x71, 0x81, 0x91, 0xA1, 0xB1, 0xC1,
            0xD1, 0xF1,
        ],
    };
    let long_ac_enc = build_bit_encoder(&long_ac_spec);
    let long_dc_spec = HuffTableSpec {
        bits: long_bits,
        values: (0..=15u8).collect(),
    };
    let long_dc_enc = build_bit_encoder(&long_dc_spec);

    let build_custom_gray =
        |ac_syms: &[(u8, u16, u8)], dc_sym: u8, dc_bits: u16, extra_pad: bool| {
            let mut out = vec![0xFF, MARKER_SOI];
            let mut dp = vec![0u8];
            dp.extend_from_slice(&[1u8; 64]);
            push_marker_seg(&mut out, MARKER_DQT, &dp);
            push_dht_seg(&mut out, 0x00, &long_dc_spec);
            push_dht_seg(&mut out, 0x10, &long_ac_spec);
            push_marker_seg(&mut out, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
            push_marker_seg(&mut out, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
            let mut b = RawBitWriter::new();
            b.push_bits(
                long_dc_enc[dc_sym as usize].0,
                long_dc_enc[dc_sym as usize].1,
            );
            if dc_sym > 0 {
                b.push_bits(u32::from(dc_bits), dc_sym);
            }
            for &(sym, val_bits, vlen) in ac_syms {
                b.push_bits(long_ac_enc[sym as usize].0, long_ac_enc[sym as usize].1);
                if vlen > 0 {
                    b.push_bits(u32::from(val_bits), vlen);
                }
            }
            b.push_bits(long_ac_enc[0].0, long_ac_enc[0].1);
            if extra_pad {
                b.push_bits(0xFFFF, 16);
            }
            out.extend_from_slice(&b.finish());
            out.extend_from_slice(&[0xFF, MARKER_EOI]);
            out
        };

    let j_long_valid = build_custom_gray(&[(0xD1, 1, 1)], 15, 0x4000, true);
    assert!(decode(&j_long_valid).is_ok());

    // Short-code `0x71` (len 3, run 7, size 1 -> hits fast_lut `(entry & 0x20) != 0` OOB) + `0x20` invalid sym + missing all-1s prefix.
    let mut fast_ac_bits = [0u8; 16];
    fast_ac_bits[1] = 1; // 2-bit: 00 -> 0x41
    fast_ac_bits[2] = 1; // 3-bit: 100 -> 0x71
    for b in &mut fast_ac_bits[3..15] {
        *b = 1;
    }
    fast_ac_bits[15] = 2; // 16-bit codes: 0x20 invalid sym & 0x00 EOB!
    let fast_ac_spec = HuffTableSpec {
        bits: fast_ac_bits,
        values: vec![
            0x41, 0x71, 0x01, 0x11, 0x21, 0x31, 0x51, 0x61, 0x81, 0x91, 0xA1, 0xB1, 0xC1, 0xD1,
            0x20, 0x00,
        ],
    };
    let fast_ac_enc = build_bit_encoder(&fast_ac_spec);
    let dc_cat16_spec = HuffTableSpec {
        bits: [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![16, 0], // short code '0' -> invalid DCT DC category 16 (> 15)!
    };
    let dc_cat16_enc = build_bit_encoder(&dc_cat16_spec);
    let dp_u8 = {
        let mut p = vec![0u8];
        p.extend_from_slice(&[1u8; 64]);
        p
    };

    // Fast-LUT AC OOB (`0x71` x 9) + 16-bit EOB (`0x00`).
    let mut j_fast_oob = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_fast_oob, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_fast_oob, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_fast_oob, 0x10, &fast_ac_spec);
    push_marker_seg(
        &mut j_fast_oob,
        MARKER_SOF0,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut j_fast_oob, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut bfo = RawBitWriter::new();
    bfo.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    for _ in 0..9 {
        bfo.push_bits(fast_ac_enc[0x71].0, fast_ac_enc[0x71].1);
        bfo.push_bits(1, 1);
    }
    bfo.push_bits(fast_ac_enc[0x00].0, fast_ac_enc[0x00].1);
    bfo.push_bits(0xFFFF, 16);
    j_fast_oob.extend_from_slice(&bfo.finish());
    j_fast_oob.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&j_fast_oob).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&j_fast_oob, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));

    // DC cat 16 (>15) in SOF0 & SOF2 with >= 27 buffered bits -> `Err(InvalidHuffmanCode)` at `L783`/`L698`.
    let mut j_dc16 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_dc16, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_dc16, 0x00, &dc_cat16_spec);
    push_dht_seg(&mut j_dc16, 0x10, &fast_ac_spec);
    push_marker_seg(&mut j_dc16, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_dc16, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut bdc16 = RawBitWriter::new();
    bdc16.push_bits(dc_cat16_enc[16].0, dc_cat16_enc[16].1);
    bdc16.push_bits(0xFFFF_FFFF, 32);
    let bdc16_bytes = bdc16.finish();
    j_dc16.extend_from_slice(&bdc16_bytes);
    j_dc16.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode_with_options(&j_dc16, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));
    let mut p_dc16 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_dc16, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut p_dc16, 0x00, &dc_cat16_spec);
    push_marker_seg(&mut p_dc16, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_dc16, MARKER_SOS, &[1, 1, 0x00, 0, 0, 0]);
    p_dc16.extend_from_slice(&bdc16_bytes);
    p_dc16.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode_with_options(&p_dc16, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));

    // 16-bit EOB (`0x00`), 16-bit invalid sym (`0x20` size=0), unmatched all-1s long code, & `<27`-bit EOF tail invalid sym.
    let mut j_16eob = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_16eob, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_16eob, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_16eob, 0x10, &fast_ac_spec);
    push_marker_seg(&mut j_16eob, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_16eob, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut b16 = RawBitWriter::new();
    b16.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    b16.push_bits(fast_ac_enc[0x41].0, fast_ac_enc[0x41].1);
    b16.push_bits(1, 1);
    b16.push_bits(fast_ac_enc[0x00].0, fast_ac_enc[0x00].1);
    b16.push_bits(0xFFFF, 16);
    j_16eob.extend_from_slice(&b16.finish());
    j_16eob.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&j_16eob).is_ok());

    let mut j_inv20 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_inv20, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_inv20, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_inv20, 0x10, &fast_ac_spec);
    push_marker_seg(&mut j_inv20, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_inv20, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut b20 = RawBitWriter::new();
    b20.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    b20.push_bits(fast_ac_enc[0x41].0, fast_ac_enc[0x41].1);
    b20.push_bits(1, 1);
    b20.push_bits(fast_ac_enc[0x20].0, fast_ac_enc[0x20].1);
    b20.push_bits(0xFFFF, 16);
    j_inv20.extend_from_slice(&b20.finish());
    j_inv20.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode_with_options(&j_inv20, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));
    // `< 27`-bit EOF tail reaching `decode_seq_ac_tail`: NO extra 16-bit padding after `0x20`!
    let mut j_tail20 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_tail20, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_tail20, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_tail20, 0x10, &fast_ac_spec);
    push_marker_seg(&mut j_tail20, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_tail20, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut bt20 = RawBitWriter::new();
    bt20.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    bt20.push_bits(fast_ac_enc[0x41].0, fast_ac_enc[0x41].1);
    bt20.push_bits(1, 1);
    bt20.push_bits(fast_ac_enc[0x20].0, fast_ac_enc[0x20].1);
    j_tail20.extend_from_slice(&bt20.finish());
    j_tail20.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode_with_options(&j_tail20, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));

    // Unmatched 16-bit all-1s prefix in sparse table (`decode_huff_long_regs -> None`).
    let mut j_unmatched = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_unmatched, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_unmatched, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_unmatched, 0x10, &long_ac_spec);
    push_marker_seg(
        &mut j_unmatched,
        MARKER_SOF0,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut j_unmatched, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut bu = RawBitWriter::new();
    bu.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    bu.push_bits(long_ac_enc[0x11].0, long_ac_enc[0x11].1);
    bu.push_bits(1, 1);
    bu.push_bits(0xFFFF_FFFF, 32);
    j_unmatched.extend_from_slice(&bu.finish());
    j_unmatched.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode_with_options(&j_unmatched, &strict_opts),
        Err(JpegError::InvalidHuffmanCode)
    ));

    // `bits < size` EOF mid-extra-bits in `decode_seq_block_natural_regs` (15-bit value truncated at 5 bits).
    let mut ac_size15_spec = long_ac_spec.clone();
    ac_size15_spec.values[15] = 0x1F; // 16-bit sym with run=1, size=15!
    let ac_size15_enc = build_bit_encoder(&ac_size15_spec);
    let mut j_eof_extra = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_eof_extra, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_eof_extra, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_eof_extra, 0x10, &ac_size15_spec);
    push_marker_seg(
        &mut j_eof_extra,
        MARKER_SOF0,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut j_eof_extra, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut bee = RawBitWriter::new();
    bee.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    bee.push_bits(ac_size15_enc[0x1F].0, ac_size15_enc[0x1F].1);
    // Emit only 2 extra bits (Wait: `bits` after sym leaves < 15 remaining!).
    bee.push_bits(0, 2);
    j_eof_extra.extend_from_slice(&bee.finish());
    j_eof_extra.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode_with_options(&j_eof_extra, &strict_opts),
        Err(JpegError::UnexpectedEof)
    ));

    // Exact `bits = 30` -> `16-bit 0x1F` (`size = 15`) leaves `bits = 14 < 15` (hits `L895-901` in `decode_seq_block_natural_regs`)!
    let mut j_exact30 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_exact30, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_exact30, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_exact30, 0x10, &ac_size15_spec);
    push_marker_seg(&mut j_exact30, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_exact30, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut b30 = RawBitWriter::new();
    b30.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    b30.push_bits(ac_size15_enc[0x1F].0, ac_size15_enc[0x1F].1);
    b30.push_bits(0, 11); // 1 + 16 + 11 = 28 -> pads to 32 bits (`30 >= 27` after DC, `14 < 15` after AC!)
    j_exact30.extend_from_slice(&b30.finish());
    assert!(matches!(
        decode_with_options(&j_exact30, &strict_opts),
        Err(JpegError::UnexpectedEof)
    ));

    // `bits = 29` at OOB `0xFF` (`run=15, size=15`) -> hits `L882-888`!
    let mut ac_ff_spec = fast_ac_spec.clone();
    ac_ff_spec.values[15] = 0xFF;
    let ac_ff_enc = build_bit_encoder(&ac_ff_spec);
    let mut j_oob_extra = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_oob_extra, MARKER_DQT, &dp_u8);
    push_dht_seg(&mut j_oob_extra, 0x00, &long_dc_spec);
    push_dht_seg(&mut j_oob_extra, 0x10, &ac_ff_spec);
    push_marker_seg(
        &mut j_oob_extra,
        MARKER_SOF0,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut j_oob_extra, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut boo = RawBitWriter::new();
    boo.push_bits(long_dc_enc[0].0, long_dc_enc[0].1);
    for _ in 0..4 {
        boo.push_bits(ac_ff_enc[0x41].0, ac_ff_enc[0x41].1);
        boo.push_bits(1, 1);
    }
    boo.push_bits(ac_ff_enc[0xFF].0, ac_ff_enc[0xFF].1);
    boo.push_bits(0, 8);
    j_oob_extra.extend_from_slice(&boo.finish());
    assert!(matches!(
        decode_with_options(&j_oob_extra, &strict_opts),
        Err(JpegError::UnexpectedEof)
    ));

    let j_long_oob = build_custom_gray(
        &[
            (0xD1, 1, 1),
            (0xD1, 1, 1),
            (0xD1, 1, 1),
            (0xD1, 1, 1),
            (0xF1, 1, 1),
        ],
        0,
        0,
        true,
    );
    assert!(decode(&j_long_oob).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&j_long_oob, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));

    let j_short_oob = build_custom_gray(
        &[
            (0xD1, 1, 1),
            (0xD1, 1, 1),
            (0xD1, 1, 1),
            (0xD1, 1, 1),
            (0xD1, 1, 1),
        ],
        0,
        0,
        false,
    );
    assert!(decode(&j_short_oob).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&j_short_oob, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));

    // 12. Progressive errors, OOB coefficients, truncation, & missing DQT.
    let prog_sample = encode_u8(
        &gen_gray_u8(32, 32),
        &EncodeConfig::new(32, 32, ColorSpace::Grayscale).with_mode(EncodingMode::Progressive),
    )
    .unwrap();
    let first_sos = prog_sample
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    // Dense byte-by-byte progressive truncation sweep on small 16x16 JPEG (`3387`, `3559`, `3626`, `3666`).
    let prog_small = encode_u8(
        &gen_gray_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_mode(EncodingMode::Progressive),
    )
    .unwrap();
    let first_small_sos = prog_small
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    for cut in (first_small_sos + 10)..prog_small.len().saturating_sub(2) {
        let _ = decode(&prog_small[..cut]);
        let _ = decode_with_options(&prog_small[..cut], &strict_opts);
    }
    let mut saw_prog_warn = false;
    let mut saw_prog_strict_err = false;
    for cut in (first_sos + 12..prog_sample.len().saturating_sub(2)).step_by(7) {
        if let Ok(d) = decode(&prog_sample[..cut])
            && d.warnings > 0
        {
            saw_prog_warn = true;
        }
        if decode_with_options(&prog_sample[..cut], &strict_opts).is_err() {
            saw_prog_strict_err = true;
        }
    }
    assert!(saw_prog_warn && saw_prog_strict_err);

    // Progressive AC using 16-bit Huffman codes (`decode_huff_cached` -> `decode_huff_slow` `huffman.rs:654-655`).
    let mut p_16bit_ac = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_16bit_ac, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut p_16bit_ac,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut p_16bit_ac, 0x10, &fast_ac_spec);
    push_marker_seg(
        &mut p_16bit_ac,
        MARKER_SOF2,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut p_16bit_ac, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bp16d = RawBitWriter::new();
    bp16d.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_16bit_ac.extend_from_slice(&bp16d.finish());
    push_marker_seg(&mut p_16bit_ac, MARKER_SOS, &[1, 1, 0, 1, 63, 0]);
    let mut bp16a = RawBitWriter::new();
    bp16a.push_bits(fast_ac_enc[0x00].0, fast_ac_enc[0x00].1);
    p_16bit_ac.extend_from_slice(&bp16a.finish());
    p_16bit_ac.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&p_16bit_ac).is_ok());

    let mut p_dup = vec![0xFF, MARKER_SOI];
    let mut dp = vec![0u8];
    dp.extend_from_slice(&[1u8; 64]);
    push_marker_seg(&mut p_dup, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_dup,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(
        &mut p_dup,
        0x10,
        &HuffTableSpec {
            bits: STD_AC_LUMA_BITS,
            values: STD_AC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(&mut p_dup, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_dup, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bw1 = RawBitWriter::new();
    bw1.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_dup.extend_from_slice(&bw1.finish());
    push_marker_seg(&mut p_dup, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    p_dup.extend_from_slice(&[0x00, 0xFF, MARKER_EOI]);
    assert!(matches!(decode(&p_dup), Err(JpegError::InvalidSos(_))));

    let mut p_ooo = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_ooo, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_ooo,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(&mut p_ooo, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_ooo, MARKER_SOS, &[1, 1, 0, 0, 0, 0x21]);
    p_ooo.extend_from_slice(&[0x00, 0xFF, MARKER_EOI]);
    assert!(matches!(decode(&p_ooo), Err(JpegError::InvalidSos(_))));

    let mut p_no_dqt = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut p_no_dqt,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(&mut p_no_dqt, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_no_dqt, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bwd = RawBitWriter::new();
    bwd.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_no_dqt.extend_from_slice(&bwd.finish());
    p_no_dqt.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode(&p_no_dqt),
        Err(JpegError::MissingTables(_))
    ));

    let mut p_ac_oob = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_ac_oob, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_ac_oob,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut p_ac_oob, 0x10, &fast_ac_spec);
    push_marker_seg(&mut p_ac_oob, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_ac_oob, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bwd2 = RawBitWriter::new();
    bwd2.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_ac_oob.extend_from_slice(&bwd2.finish());
    // Short-code (`fast_lut` 0x41 -> run=4, size=1) past Se=3 WITH >= 32 pad bits (`bc.bits >= 27`)!
    push_marker_seg(&mut p_ac_oob, MARKER_SOS, &[1, 1, 0x00, 1, 3, 0]);
    let mut bw_oob = RawBitWriter::new();
    bw_oob.push_bits(fast_ac_enc[0x41].0, fast_ac_enc[0x41].1);
    bw_oob.push_bits(1, 1);
    bw_oob.push_bits(0xFFFF_FFFF, 32);
    p_ac_oob.extend_from_slice(&bw_oob.finish());
    p_ac_oob.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&p_ac_oob).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&p_ac_oob, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));

    // 11-bit (`fast_lut` `entry != 0`, non-combined: `0x91` `len 11 + size 1 = 12 > 11`) OOB past Se=5!
    let mut p_ac_oob11 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_ac_oob11, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_ac_oob11,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut p_ac_oob11, 0x10, &fast_ac_spec);
    push_marker_seg(
        &mut p_ac_oob11,
        MARKER_SOF2,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut p_ac_oob11, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bwd2b = RawBitWriter::new();
    bwd2b.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_ac_oob11.extend_from_slice(&bwd2b.finish());
    push_marker_seg(&mut p_ac_oob11, MARKER_SOS, &[1, 1, 0x00, 1, 5, 0]);
    let mut bw_oob11 = RawBitWriter::new();
    bw_oob11.push_bits(fast_ac_enc[0x91].0, fast_ac_enc[0x91].1);
    bw_oob11.push_bits(1, 1);
    bw_oob11.push_bits(0xFFFF_FFFF, 32);
    p_ac_oob11.extend_from_slice(&bw_oob11.finish());
    p_ac_oob11.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&p_ac_oob11).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&p_ac_oob11, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));

    // Progressive AC EOBn (`0x10`) truncated mid-extra-bits (`UnexpectedEof` strict & lenient).
    let mut eob1_bits = [0u8; 16];
    eob1_bits[0] = 1;
    let eob1_spec = HuffTableSpec {
        bits: eob1_bits,
        values: vec![0x10],
    };
    let mut p_eob_eof = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_eob_eof, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_eob_eof,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut p_eob_eof, 0x10, &eob1_spec);
    push_marker_seg(&mut p_eob_eof, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_eob_eof, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bwde = RawBitWriter::new();
    bwde.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_eob_eof.extend_from_slice(&bwde.finish());
    push_marker_seg(&mut p_eob_eof, MARKER_SOS, &[1, 1, 0x00, 1, 63, 0]);
    // Put a 0-length entropy stream or single byte `0x00` with EOF before reading the 1 extra bit of `0x10`:
    // Wait: padded byte `0x00` gives 8 bits; after consuming 1 bit ('0' -> 0x10), 7 bits remain? Wait BitWriter pads 1s so we use `len=8` code `bits[7]=1` -> leaves 0 bits!
    p_eob_eof.pop();
    p_eob_eof.pop();
    let mut eob8_bits = [0u8; 16];
    eob8_bits[7] = 1;
    let eob8_spec = HuffTableSpec {
        bits: eob8_bits,
        values: vec![0x10],
    };
    let mut p_eob8 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_eob8, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_eob8,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut p_eob8, 0x10, &eob8_spec);
    push_marker_seg(&mut p_eob8, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_eob8, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bwd8 = RawBitWriter::new();
    bwd8.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_eob8.extend_from_slice(&bwd8.finish());
    push_marker_seg(&mut p_eob8, MARKER_SOS, &[1, 1, 0x00, 1, 63, 0]);
    p_eob8.push(0x00); // 8 bits -> matches 8-bit `0x10`, leaves 0 bits -> reading 1 EOB extra bit hits EOF!
    assert!(decode(&p_eob8).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&p_eob8, &strict_opts),
        Err(JpegError::UnexpectedEof)
    ));

    // Progressive AC refinement ZRL (`0xF0`) & non-zero OOB past `se = 5` (strict vs lenient).
    let mut p_ref_oob = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_ref_oob, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_ref_oob,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(
        &mut p_ref_oob,
        0x10,
        &HuffTableSpec {
            bits: STD_AC_LUMA_BITS,
            values: STD_AC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(&mut p_ref_oob, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_ref_oob, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bwd3 = RawBitWriter::new();
    bwd3.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_ref_oob.extend_from_slice(&bwd3.finish());
    push_marker_seg(&mut p_ref_oob, MARKER_SOS, &[1, 1, 0, 1, 5, 0x01]);
    let mut bwa3 = RawBitWriter::new();
    bwa3.push_bits(ac_enc[0].0, ac_enc[0].1);
    p_ref_oob.extend_from_slice(&bwa3.finish());
    // Refine ss=1, se=5 with `0xF0` ZRL (16 zeros > se=5!) -> hits refine ZRL OOB strict & lenient.
    let mut p_ref_zrl = p_ref_oob.clone();
    push_marker_seg(&mut p_ref_zrl, MARKER_SOS, &[1, 1, 0, 1, 5, 0x10]);
    let mut bw_z = RawBitWriter::new();
    bw_z.push_bits(ac_enc[0xF0].0, ac_enc[0xF0].1);
    p_ref_zrl.extend_from_slice(&bw_z.finish());
    p_ref_zrl.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&p_ref_zrl).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&p_ref_zrl, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));
    // Refine ss=1, se=5 with `0x61` (run=6, s=1) > se=5!
    let mut p_ref_nz = p_ref_oob;
    push_marker_seg(&mut p_ref_nz, MARKER_SOS, &[1, 1, 0, 1, 5, 0x10]);
    let mut bw_nz = RawBitWriter::new();
    bw_nz.push_bits(ac_enc[0x61].0, ac_enc[0x61].1);
    bw_nz.push_bits(1, 1);
    p_ref_nz.extend_from_slice(&bw_nz.finish());
    p_ref_nz.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&p_ref_nz).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(&p_ref_nz, &strict_opts),
        Err(JpegError::CorruptData(_))
    ));

    let mut p_ref_bad_s = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_ref_bad_s, MARKER_DQT, &dp);
    push_dht_seg(
        &mut p_ref_bad_s,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(
        &mut p_ref_bad_s,
        0x10,
        &HuffTableSpec {
            bits: STD_AC_LUMA_BITS,
            values: STD_AC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(
        &mut p_ref_bad_s,
        MARKER_SOF2,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut p_ref_bad_s, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    let mut bw_dc0 = RawBitWriter::new();
    bw_dc0.push_bits(dc_enc[0].0, dc_enc[0].1);
    p_ref_bad_s.extend_from_slice(&bw_dc0.finish());
    push_marker_seg(&mut p_ref_bad_s, MARKER_SOS, &[1, 1, 0, 1, 63, 0x01]);
    let mut bw_ac0 = RawBitWriter::new();
    bw_ac0.push_bits(ac_enc[0].0, ac_enc[0].1);
    p_ref_bad_s.extend_from_slice(&bw_ac0.finish());
    push_marker_seg(&mut p_ref_bad_s, MARKER_SOS, &[1, 1, 0, 1, 63, 0x10]);
    let mut bw_badref = RawBitWriter::new();
    bw_badref.push_bits(ac_enc[0x02].0, ac_enc[0x02].1);
    p_ref_bad_s.extend_from_slice(&bw_badref.finish());
    p_ref_bad_s.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(matches!(
        decode(&p_ref_bad_s),
        Err(JpegError::CorruptData(_))
    ));

    // 13. Non-streaming 12-bit sequential SOF1 truncation, unexpected EOI on restart, strict restart, & AC OOB.
    let px12: Vec<u16> = gen_rgb_u8(24, 24)
        .into_iter()
        .map(|b| u16::from(b) << 4)
        .collect();
    let j12_ri = encode_u16(
        &px12,
        &EncodeConfig::new(24, 24, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_restart_interval(1),
    )
    .unwrap();
    let sos12 = j12_ri
        .windows(2)
        .position(|x| x == [0xFF, MARKER_SOS])
        .unwrap();
    assert!(decode(&j12_ri[..sos12 + 30]).unwrap().warnings > 0);
    assert!(decode_with_options(&j12_ri[..sos12 + 30], &strict_opts).is_err());
    if let Some(rst12) = j12_ri.windows(2).position(|x| x == [0xFF, MARKER_RST0]) {
        let mut j12_eoi = j12_ri.clone();
        j12_eoi[rst12 + 1] = MARKER_EOI;
        assert!(decode(&j12_eoi).is_ok());
        let strict_res_opts = DecodeOptions {
            strict_restart: true,
            ..DecodeOptions::default()
        };
        assert!(decode_with_options(&j12_ri[..rst12], &strict_res_opts).is_err());
        assert!(decode(&j12_ri[..rst12]).unwrap().warnings > 0);
    }
    // Crafted 12-bit SOF1 with `k >= 64` AC OOB (`strict: false` -> warning recorded).
    let mut j12_oob = vec![0xFF, MARKER_SOI];
    let mut dp12 = vec![0x10u8];
    dp12.extend_from_slice(&[0u8, 1].repeat(64));
    push_marker_seg(&mut j12_oob, MARKER_DQT, &dp12);
    push_dht_seg(
        &mut j12_oob,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut j12_oob, 0x10, &fast_ac_spec);
    push_marker_seg(&mut j12_oob, MARKER_SOF1, &[12, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j12_oob, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    let mut b12o = RawBitWriter::new();
    b12o.push_bits(dc_enc[0].0, dc_enc[0].1);
    for _ in 0..9 {
        b12o.push_bits(fast_ac_enc[0x71].0, fast_ac_enc[0x71].1);
        b12o.push_bits(1, 1);
    }
    j12_oob.extend_from_slice(&b12o.finish());
    j12_oob.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&j12_oob).unwrap().warnings > 0);
    // 4:2:2 `k >= 64` OOB inside `decode_streaming_sequential_u8` (`warnings += 1`).
    let mut j422_oob = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j422_oob, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut j422_oob,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut j422_oob, 0x10, &fast_ac_spec);
    push_marker_seg(
        &mut j422_oob,
        MARKER_SOF0,
        &[8, 0, 8, 0, 16, 3, 1, 0x21, 0, 2, 0x11, 0, 3, 0x11, 0],
    );
    push_marker_seg(&mut j422_oob, MARKER_SOS, &[3, 1, 0, 2, 0, 3, 0, 0, 63, 0]);
    let mut b422 = RawBitWriter::new();
    for blk in 0..4 {
        b422.push_bits(dc_enc[0].0, dc_enc[0].1);
        if blk == 0 {
            for _ in 0..9 {
                b422.push_bits(fast_ac_enc[0x71].0, fast_ac_enc[0x71].1);
                b422.push_bits(1, 1);
            }
        } else {
            b422.push_bits(fast_ac_enc[0x00].0, fast_ac_enc[0x00].1);
        }
    }
    j422_oob.extend_from_slice(&b422.finish());
    j422_oob.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&j422_oob).unwrap().warnings > 0);

    // 14. Baseline 8-bit `ColorSpace::Rgb` (hits `decode_seq_fast_444` Rgb path), `decode_header` missing SOF,
    // `encode_tables_only` bad DQT, `encode_raw_planar_u8` / `encode_raw_mcu_u8` errors & 16-bit lossless error paths,
    // SOF3 truncations, and `color` overflow checks.
    assert!(
        decode_header(
            &[0xFF, MARKER_SOI, 0xFF, MARKER_EOI],
            &DecodeOptions::default()
        )
        .is_err()
    );
    assert!(raw_mcu_buffer_len(usize::MAX, 2, 2, 2).is_none());
    assert!(unpack_raw_mcu_to_planes::<u8>(&[], usize::MAX, 2, 2, 2).is_err());
    assert!(unpack_raw_mcu_to_planes::<u16>(&[], usize::MAX, 2, 2, 2).is_err());
    assert!(pack_planes_to_raw_mcu::<u8>(&[], &[], &[], usize::MAX, 2, 2, 2).is_err());
    assert!(pack_planes_to_raw_mcu::<u16>(&[], &[], &[], usize::MAX, 2, 2, 2).is_err());

    let j_rgb_base = encode_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Rgb),
    )
    .unwrap();
    assert_eq!(decode(&j_rgb_base).unwrap().color_space, ColorSpace::Rgb);

    assert!(
        encode_tables_only(
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_precision(7),
            TablesMode::BOTH,
        )
        .is_err()
    );
    assert!(
        encode_raw_planar_u8(
            &[&[0u8; 64]],
            &EncodeConfig::new(0, 8, ColorSpace::Grayscale),
            None,
            TablesMode::BOTH
        )
        .is_err()
    );
    assert!(
        encode_raw_planar_u8(
            &[&[64u8; 64]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_precision(6),
            None,
            TablesMode::BOTH
        )
        .is_err()
    );
    assert!(
        encode_raw_mcu_u8(
            &[64u8; 384],
            &EncodeConfig::new(8, 8, ColorSpace::YCbCr).with_precision(6),
            None,
            TablesMode::BOTH
        )
        .is_err()
    );

    // Oversubscribed external `dc_huff[1]` in `encode_lossless_u8_interleaved_stream` (`L533`).
    let mut bad_ll_tbls = Tables::standard_8bit(75);
    bad_ll_tbls.dc_huff[1] = Some(HuffTableSpec {
        bits: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0, 1],
    });
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(8, 8),
            &EncodeConfig::new(8, 8, ColorSpace::Rgb)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&bad_ll_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );

    // Missing EOB (`0x01`-only AC) on zero-pixel `64x16 4:4:4` (hits `huffman.rs:1459-1462` + `encode.rs:1750`),
    // `128x16 4:2:0` (`dc[1]`=`[0x01]` -> `encode.rs:1627, 1665, 1680`), `raw_planar_u8`, `12-bit SOF1`, & `16-bit SOF3`!
    let only01 = HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x01],
    };
    let only00 = HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x00],
    };
    let mut ac01_tbls = Tables::standard_8bit(75);
    ac01_tbls.ac_huff[0] = Some(only01.clone());
    ac01_tbls.ac_huff[1] = Some(only01.clone());
    assert!(
        encode_with_tables_u8(
            &vec![0u8; 72 * 16 * 3],
            &EncodeConfig::new(72, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S444)
                .with_optimize_huffman(false),
            Some(&ac01_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &vec![0u8; 128 * 16 * 3],
            &EncodeConfig::new(128, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S420)
                .with_optimize_huffman(false),
            Some(&ac01_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(128, 16),
            &EncodeConfig::new(128, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S420)
                .with_optimize_huffman(false),
            Some(&ac01_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    // Oversubscribed external Huffman tables across Baseline, Progressive, Raw, and 16-bit Lossless (`HuffEncodeTable::from_spec` errors).
    let mut bad_kraft_tbls = Tables::standard_8bit(75);
    let bad_kraft = HuffTableSpec {
        bits: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0, 1],
    };
    bad_kraft_tbls.dc_huff[1] = Some(bad_kraft.clone());
    assert!(
        encode_with_tables_u16(
            &rgb16,
            &EncodeConfig::new(15, 11, ColorSpace::Rgb)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&bad_kraft_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    bad_kraft_tbls.dc_huff[0] = Some(bad_kraft.clone());
    bad_kraft_tbls.ac_huff[0] = Some(bad_kraft);
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_mode(EncodingMode::Progressive)
                .with_optimize_huffman(false),
            Some(&bad_kraft_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_raw_planar_u8(
            &[&gen_gray_u8(16, 16), &gen_gray_u8(8, 8), &gen_gray_u8(8, 8)],
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_optimize_huffman(false),
            Some(&bad_kraft_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_optimize_huffman(false),
            Some(&bad_kraft_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u16(
            &vec![0u16; 16 * 16 * 3],
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_optimize_huffman(false),
            Some(&bad_kraft_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );

    // Malformed DQT/DHT length errors (`markers.rs:648, 651, 706`), empty DHT (`huffman.rs:189`), and RGB SOF3 missing DC table (`decode.rs:1932, 1941`).
    let mut bad_dqt_trunc = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut bad_dqt_trunc, MARKER_DQT, &[0x00, 1, 2, 3]);
    assert!(decode(&bad_dqt_trunc).is_err());
    let mut bad_dqt_over = vec![0xFF, MARKER_SOI];
    let mut ov_p = vec![0x00];
    ov_p.extend_from_slice(&[1u8; 64]);
    ov_p.push(0x01); // starts second table with zero data bytes -> DQT overflow!
    push_marker_seg(&mut bad_dqt_over, MARKER_DQT, &ov_p);
    assert!(decode(&bad_dqt_over).is_err());
    let mut bad_dht_vals = vec![0xFF, MARKER_SOI];
    push_marker_seg(
        &mut bad_dht_vals,
        MARKER_DHT,
        &[0x00, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    );
    assert!(decode(&bad_dht_vals).is_err());
    let mut empty_dht_jpg = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut empty_dht_jpg,
        0x00,
        &HuffTableSpec {
            bits: [0; 16],
            values: Vec::new(),
        },
    );
    let _ = decode(&empty_dht_jpg);
    let mut ll_notbl_rgb = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut ll_notbl_rgb,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(
        &mut ll_notbl_rgb,
        MARKER_SOF3,
        &[8, 0, 4, 0, 4, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0],
    );
    push_marker_seg(
        &mut ll_notbl_rgb,
        MARKER_SOS,
        &[3, 1, 0x00, 2, 0x10, 3, 0x10, 1, 0, 0],
    );
    assert!(decode(&ll_notbl_rgb).is_err());
    let mut ll_notbl_c0 = ll_notbl_rgb.clone();
    if let Some(p) = ll_notbl_c0
        .windows(2)
        .rposition(|w| w == [0xFF, MARKER_SOS])
    {
        ll_notbl_c0[p + 6] = 0x20; // missing comp 0 DC slot 2!
    }
    assert!(decode(&ll_notbl_c0).is_err());

    let mut only_cb_bad = Tables::standard_8bit(75);
    only_cb_bad.ac_huff[1] = Some(only01.clone());
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S420)
                .with_optimize_huffman(false),
            Some(&only_cb_bad),
            TablesMode::NONE,
        )
        .is_err()
    );
    let mut ac00_tbls = Tables::standard_8bit(75);
    ac00_tbls.ac_huff[0] = Some(only00.clone());
    assert!(
        encode_with_tables_u8(
            &noisy_rgb[..16 * 16 * 3],
            &EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_optimize_huffman(false),
            Some(&ac00_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_raw_planar_u8(
            &[&gen_gray_u8(16, 16), &gen_gray_u8(8, 8), &gen_gray_u8(8, 8)],
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_optimize_huffman(false),
            Some(&ac01_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    let mut ll16_bad = Tables::standard_12bit(75);
    ll16_bad.dc_huff[0] = Some(only01.clone());
    ll16_bad.dc_huff[1] = Some(only01);
    ll16_bad.ac_huff[0] = Some(only00.clone());
    assert!(
        encode_with_tables_u16(
            &vec![0u16; 16 * 16 * 3],
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_optimize_huffman(false),
            Some(&ll16_bad),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u16(
            &g16,
            &EncodeConfig::new(19, 13, ColorSpace::Grayscale)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&ll16_bad),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u16(
            &rgb16,
            &EncodeConfig::new(15, 11, ColorSpace::Rgb)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&ll16_bad),
            TablesMode::NONE,
        )
        .is_err()
    );

    // SOF3 lossless truncations (`lossless.rs:309, 348-357, 902, 906`).
    let j_ll_g8 = encode_u8(
        &g8,
        &EncodeConfig::new(19, 13, ColorSpace::Grayscale).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    let j_ll_r8 = encode_u8(
        &gen_rgb_u8(15, 11),
        &EncodeConfig::new(15, 11, ColorSpace::Rgb).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    let j_ll_g16 = encode_u16(
        &g16,
        &EncodeConfig::new(19, 13, ColorSpace::Grayscale)
            .with_precision(16)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    let strict_trunc = DecodeOptions {
        strict: true,
        strict_restart: true,
        ..DecodeOptions::default()
    };
    for j in [&j_ll_g8, &j_ll_r8, &j_ll_g16] {
        let sos_ll = j.windows(2).position(|x| x == [0xFF, MARKER_SOS]).unwrap();
        let sos_end = sos_ll + 2 + usize::from(u16::from_be_bytes([j[sos_ll + 2], j[sos_ll + 3]]));
        for off in [sos_ll + 12, j.len() - 4] {
            if off < j.len() {
                assert!(decode_with_options(&j[..off], &strict_trunc).is_err());
                if off >= sos_end {
                    assert!(decode(&j[..off]).unwrap().warnings > 0);
                } else {
                    assert!(decode(&j[..off]).is_err());
                }
            }
        }
    }

    // Lossless `16-bit` Gray `incomplete_huff` with `only00` failing at `x=1` (`lossless.rs:533`) + `ri=4` (`lossless.rs:862`).
    assert!(
        encode_with_tables_u16(
            &[32768u16, 32868, 32968, 33068],
            &EncodeConfig::new(4, 1, ColorSpace::Grayscale)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&ac00_tbls), // ac00_tbls still has full dc_huff, override dc_huff[0] below:
            TablesMode::NONE,
        )
        .is_ok()
    );
    let mut dc00_only = Tables::standard_12bit(75);
    dc00_only.dc_huff[0] = Some(only00.clone());
    assert!(
        encode_with_tables_u16(
            &[32768u16, 32868, 32968, 33068],
            &EncodeConfig::new(4, 1, ColorSpace::Grayscale)
                .with_precision(16)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&dc00_only),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &[0u8; 16],
            &EncodeConfig::new(4, 4, ColorSpace::Grayscale)
                .with_restart_interval(4)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0
                })
                .with_optimize_huffman(false),
            Some(&ll16_bad),
            TablesMode::NONE,
        )
        .is_err()
    );

    // Dense lossless truncations across 8-bit Gray/RGB, 16-bit Gray/RGB, and 4-comp CMYK (`lossless.rs:348-357, 902, 1043-1141`).
    let jr16_sample = encode_u16(
        &rgb16,
        &EncodeConfig::new(15, 11, ColorSpace::Rgb)
            .with_precision(16)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    for j in [&j_ll_g8, &j_ll_r8, &j_ll_g16, &jr16_sample, &jcmyk_ll] {
        let sos_ll = j.windows(2).position(|x| x == [0xFF, MARKER_SOS]).unwrap();
        let sos_end = sos_ll + 2 + usize::from(u16::from_be_bytes([j[sos_ll + 2], j[sos_ll + 3]]));
        for off in (sos_ll + 6)..(sos_ll + 28).min(j.len()) {
            assert!(decode_with_options(&j[..off], &strict_trunc).is_err());
            if off >= sos_end {
                assert!(decode(&j[..off]).unwrap().warnings > 0);
            } else {
                assert!(decode(&j[..off]).is_err());
            }
        }
    }

    // Progressive AC slow-tail OOB & EOF + ZRL `read_bit` EOF + EOB `read_bits` EOF (`decode.rs:3480-3494, 3639, 3658`).
    let mut p_slow_oob = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_slow_oob, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut p_slow_oob,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut p_slow_oob, 0x10, &fast_ac_spec);
    push_marker_seg(
        &mut p_slow_oob,
        MARKER_SOF2,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut p_slow_oob, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    p_slow_oob.extend_from_slice(&[0x00]); // DC=0
    push_marker_seg(&mut p_slow_oob, MARKER_SOS, &[1, 1, 0x00, 1, 5, 0]);
    let mut bw_so = RawBitWriter::new();
    bw_so.push_bits(fast_ac_enc[0x91].0, fast_ac_enc[0x91].1);
    bw_so.push_bits(1, 1); // < 27 bits total -> slow tail `L3480`!
    p_slow_oob.extend_from_slice(&bw_so.finish());
    assert!(decode(&p_slow_oob).unwrap().warnings > 0);
    // Slow-tail `read_bits_cached(&mut bc, s)` EOF (`L3486-3494`)
    let mut p_slow_eof = p_slow_oob.clone();
    p_slow_eof.pop();
    assert!(decode_with_options(&p_slow_eof, &strict_opts).is_err());
    let mut ac9f = fast_ac_spec.clone();
    ac9f.values[9] = 0x9F; // run=9 (>5), size=15
    let ac9f_enc = build_bit_encoder(&ac9f);
    let mut p_seof = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_seof, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut p_seof,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(&mut p_seof, 0x10, &ac9f);
    push_marker_seg(&mut p_seof, MARKER_SOF2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut p_seof, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    p_seof.push(0x00);
    push_marker_seg(&mut p_seof, MARKER_SOS, &[1, 1, 0x00, 1, 5, 0]);
    let mut bse = RawBitWriter::new();
    bse.push_bits(ac9f_enc[0x9F].0, ac9f_enc[0x9F].1);
    p_seof.extend_from_slice(&bse.finish()); // 11 bits -> leaves 5 pad bits < 15 = size!
    assert!(decode_with_options(&p_seof, &strict_opts).is_err());

    // AC refine ZRL (`0xF0`) over existing non-zero block[1] truncated before `read_bit_cached` (`L3639`).
    let mut p_ref_zrl_eof = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_ref_zrl_eof, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut p_ref_zrl_eof,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    push_dht_seg(
        &mut p_ref_zrl_eof,
        0x10,
        &HuffTableSpec {
            bits: STD_AC_LUMA_BITS,
            values: STD_AC_LUMA_VALS.to_vec(),
        },
    );
    push_marker_seg(
        &mut p_ref_zrl_eof,
        MARKER_SOF2,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut p_ref_zrl_eof, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    p_ref_zrl_eof.push(0x00);
    push_marker_seg(&mut p_ref_zrl_eof, MARKER_SOS, &[1, 1, 0, 1, 63, 0x01]);
    let mut b_nz = RawBitWriter::new();
    b_nz.push_bits(ac_enc[0x01].0, ac_enc[0x01].1);
    b_nz.push_bits(1, 1);
    b_nz.push_bits(ac_enc[0x00].0, ac_enc[0x00].1);
    p_ref_zrl_eof.extend_from_slice(&b_nz.finish());
    // 11-bit `0xF0` ZRL followed by 0 bits -> `read_bit_cached` fails at `block[1] != 0` (`L3639`) and refine EOBn `0x10` (`L3658`)!
    let mut ref_zrl8 = [0u8; 16];
    ref_zrl8[7] = 1;
    let zrl8_spec = HuffTableSpec {
        bits: ref_zrl8,
        values: vec![0xF0],
    };
    push_dht_seg(&mut p_ref_zrl_eof, 0x10, &zrl8_spec);
    push_marker_seg(&mut p_ref_zrl_eof, MARKER_SOS, &[1, 1, 0x00, 1, 63, 0x10]);
    p_ref_zrl_eof.push(0x00);
    assert!(decode_with_options(&p_ref_zrl_eof, &strict_trunc).is_err());
    assert!(decode(&p_ref_zrl_eof).unwrap().warnings > 0);

    // `decode(&p_seof)` non-strict -> hits `L3481` (`read_bits_cached` EOF after `k > se` warning).
    assert!(decode_with_options(&p_seof, &strict_trunc).is_err());
    assert!(decode(&p_seof).unwrap().warnings > 0);

    // AC refine EOBn `0x10` (`bits[7]=1`) with 0 extra bits -> `decode.rs:3658` `?`.
    let mut p_ref_eob1 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut p_ref_eob1, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut p_ref_eob1,
        0x00,
        &HuffTableSpec {
            bits: STD_DC_LUMA_BITS,
            values: STD_DC_LUMA_VALS.to_vec(),
        },
    );
    let mut eob1_b = [0u8; 16];
    eob1_b[7] = 1;
    push_dht_seg(
        &mut p_ref_eob1,
        0x10,
        &HuffTableSpec {
            bits: eob1_b,
            values: vec![0x10],
        },
    );
    push_marker_seg(
        &mut p_ref_eob1,
        MARKER_SOF2,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut p_ref_eob1, MARKER_SOS, &[1, 1, 0, 0, 0, 0]);
    p_ref_eob1.push(0x00);
    push_marker_seg(&mut p_ref_eob1, MARKER_SOS, &[1, 1, 0x00, 1, 63, 0x01]);
    p_ref_eob1.extend_from_slice(&[0x00, 0x00]);
    push_marker_seg(&mut p_ref_eob1, MARKER_SOS, &[1, 1, 0x00, 1, 63, 0x10]);
    p_ref_eob1.push(0x00);
    assert!(decode_with_options(&p_ref_eob1, &strict_trunc).is_err());
    assert!(decode(&p_ref_eob1).unwrap().warnings > 0);

    // AC refine EOBrun>0 `read_bit_cached` strict EOF (`decode.rs:3546-3549`):
    let p_ref_valid = encode_u8(
        &vec![128u8, 255, 128, 255, 128, 255, 128, 255]
            .into_iter()
            .cycle()
            .take(16 * 8)
            .collect::<Vec<_>>(),
        &EncodeConfig::new(16, 8, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Progressive)
            .with_quality(90),
    )
    .unwrap();
    // Truncate inside the final AC refine SOS payload and decode strictly:
    if let Some(last_sos) = p_ref_valid
        .windows(2)
        .rposition(|w| w == [0xFF, MARKER_SOS])
    {
        for len in (last_sos + 8)..p_ref_valid.len() {
            let _ = decode_with_options(&p_ref_valid[..len], &strict_opts);
        }
    }

    // `huffman.rs:882-888` (`decode_seq_block_natural_regs` `k>=64 && bits<size` slow refill ok & EOF):
    let mut seq_oob_ac_bits = [0u8; 16];
    seq_oob_ac_bits[7] = 1;
    seq_oob_ac_bits[15] = 1;
    let mut seq_oob_dc_bits = [0u8; 16];
    seq_oob_dc_bits[4] = 1;
    let mut s_oob_eof = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut s_oob_eof, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut s_oob_eof,
        0x00,
        &HuffTableSpec {
            bits: seq_oob_dc_bits,
            values: vec![0],
        },
    );
    push_dht_seg(
        &mut s_oob_eof,
        0x10,
        &HuffTableSpec {
            bits: seq_oob_ac_bits,
            values: vec![0xF0, 0xFF],
        },
    );
    push_marker_seg(&mut s_oob_eof, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut s_oob_eof, MARKER_SOS, &[1, 1, 0, 0, 63, 0]);
    s_oob_eof.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00]);
    assert!(decode(&s_oob_eof).unwrap().warnings > 0);
    let mut s_oob_ok = s_oob_eof.clone();
    s_oob_ok.push(0x00);
    assert!(decode(&s_oob_ok).unwrap().warnings > 0);

    // `huffman.rs:1003` (`decode_seq_ac_tail` OOB `!strict` `read_bits` EOF & ok):
    let mut tail_dc_b = [0u8; 16];
    tail_dc_b[3] = 1;
    let mut tail_ac_b = [0u8; 16];
    tail_ac_b[3] = 1;
    tail_ac_b[7] = 1;
    let mut s_tail_eof = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut s_tail_eof, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut s_tail_eof,
        0x00,
        &HuffTableSpec {
            bits: tail_dc_b,
            values: vec![0],
        },
    );
    push_dht_seg(
        &mut s_tail_eof,
        0x10,
        &HuffTableSpec {
            bits: tail_ac_b,
            values: vec![0xF0, 0xF1],
        },
    );
    push_marker_seg(
        &mut s_tail_eof,
        MARKER_SOF0,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut s_tail_eof, MARKER_SOS, &[1, 1, 0, 0, 63, 0]);
    s_tail_eof.extend_from_slice(&[0x00, 0x00, 0x10]);
    assert!(decode(&s_tail_eof).unwrap().warnings > 0);
    let mut s_tail_ok = s_tail_eof.clone();
    s_tail_ok.push(0x00);
    assert!(decode(&s_tail_ok).unwrap().warnings > 0);

    // `huffman.rs:946` (`decode_dc_diff_cold` `use_lut=false` in 12-bit SOF1):
    let mut dc10_b = [0u8; 16];
    dc10_b[9] = 1;
    let mut ac1_b = [0u8; 16];
    ac1_b[0] = 1;
    let mut s_sof1_cold = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut s_sof1_cold, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut s_sof1_cold,
        0x00,
        &HuffTableSpec {
            bits: dc10_b,
            values: vec![0],
        },
    );
    push_dht_seg(
        &mut s_sof1_cold,
        0x10,
        &HuffTableSpec {
            bits: ac1_b,
            values: vec![0x00],
        },
    );
    push_marker_seg(&mut s_sof1_cold, 0xC1, &[12, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut s_sof1_cold, MARKER_SOS, &[1, 1, 0, 0, 63, 0]);
    s_sof1_cold.extend_from_slice(&[0x00, 0x00]);
    assert!(decode(&s_sof1_cold).is_ok());

    // `huffman.rs:573, 576, 586` (`decode_diff` fast `cat==16`, fast `cat>16`, slow `cat>16` in SOF3):
    let mut ll_cat16_b = [0u8; 16];
    ll_cat16_b[0] = 1;
    let mut j_cat16_wide = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut j_cat16_wide,
        0x00,
        &HuffTableSpec {
            bits: ll_cat16_b,
            values: vec![16],
        },
    );
    push_marker_seg(&mut j_cat16_wide, 0xC3, &[16, 0, 1, 0, 32, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_cat16_wide, MARKER_SOS, &[1, 1, 0, 1, 0, 0]);
    j_cat16_wide.extend_from_slice(&[0x00; 4]);
    assert!(decode(&j_cat16_wide).is_ok());

    let mut j_cat17_fast = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut j_cat17_fast,
        0x00,
        &HuffTableSpec {
            bits: ll_cat16_b,
            values: vec![17],
        },
    );
    push_marker_seg(&mut j_cat17_fast, 0xC3, &[8, 0, 1, 0, 32, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_cat17_fast, MARKER_SOS, &[1, 1, 0, 1, 0, 0]);
    j_cat17_fast.extend_from_slice(&[0x00; 4]);
    assert!(decode(&j_cat17_fast).is_err());

    let mut ll_cat17_slow_b = [0u8; 16];
    ll_cat17_slow_b[10] = 1;
    let mut j_cat17_slow = vec![0xFF, MARKER_SOI];
    push_dht_seg(
        &mut j_cat17_slow,
        0x00,
        &HuffTableSpec {
            bits: ll_cat17_slow_b,
            values: vec![17],
        },
    );
    push_marker_seg(&mut j_cat17_slow, 0xC3, &[8, 0, 1, 0, 1, 1, 1, 0x11, 0]);
    push_marker_seg(&mut j_cat17_slow, MARKER_SOS, &[1, 1, 0, 1, 0, 0]);
    j_cat17_slow.extend_from_slice(&[0x00, 0x00]);
    assert!(decode(&j_cat17_slow).is_err());

    // `huffman.rs:1458-1463` (EOB missing in `encode_seq_block` on 8x8 gray with AC[1]!=0 and AC[63]==0):
    let mut no_eob_vals = STD_AC_LUMA_VALS.to_vec();
    for v in &mut no_eob_vals {
        if *v == 0x00 {
            *v = 0xFE;
        }
    }
    let mut no_eob_tbls = Tables::standard_8bit(75);
    no_eob_tbls.ac_huff[0] = Some(HuffTableSpec {
        bits: STD_AC_LUMA_BITS,
        values: no_eob_vals,
    });
    let smooth8: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
    assert!(
        encode_with_tables_u8(
            &smooth8,
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale).with_optimize_huffman(false),
            Some(&no_eob_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );

    // `lossless.rs:757-762` (16-bit 3-comp lossless row0 incomplete DC table failures):
    let mut dc01_only = dc00_only.clone();
    dc01_only.dc_huff[1] = Some(only00.clone());
    let ll_fail_cases: &[&[u16]] = &[
        &[32768, 32769, 32768],
        &[32768, 32768, 32769],
        &[32768, 32768, 32768, 32769, 32768, 32768],
        &[32768, 32768, 32768, 32768, 32769, 32768],
        &[32768, 32768, 32768, 32768, 32768, 32769],
    ];
    for pixels in ll_fail_cases {
        let w = (pixels.len() / 3) as u32;
        assert!(
            encode_with_tables_u16(
                pixels,
                &EncodeConfig::new(w, 1, ColorSpace::Rgb)
                    .with_precision(16)
                    .with_mode(EncodingMode::Lossless {
                        predictor: 1,
                        point_transform: 0
                    })
                    .with_optimize_huffman(false),
                Some(&dc01_only),
                TablesMode::NONE,
            )
            .is_err()
        );
    }

    // `encode.rs:3215-3217, 3326-3328` (progressive AC first & refine `eobrun >= 0x7FFF` with trailing zeros):
    let mut big_prog = vec![128u8; 2048 * 1024];
    for y in 0..1024 {
        for bx in 0..256 {
            big_prog[y * 2048 + bx * 8] = 130;
        }
    }
    assert!(
        encode_u8(
            &big_prog,
            &EncodeConfig::new(2048, 1024, ColorSpace::Grayscale)
                .with_mode(EncodingMode::Progressive)
                .with_quality(95),
        )
        .is_ok()
    );

    // 14. Round-2 conformance, safety, coverage, and performance path tests:
    let strict_res_opts = DecodeOptions {
        strict_restart: true,
        ..DecodeOptions::default()
    };
    // S1-T05-CONF-R2-001: Mixed chroma sampling (8-bit & 12-bit >16px tall crossing MCU held row 15)
    for &mixed_sub in &[
        Subsampling::Custom([(2, 2), (1, 2), (1, 1), (1, 1)]),
        Subsampling::Custom([(2, 2), (2, 1), (1, 1), (1, 1)]),
        Subsampling::Custom([(2, 2), (1, 1), (1, 2), (1, 1)]),
        Subsampling::Custom([(4, 2), (1, 1), (1, 1), (1, 1)]),
    ] {
        let mrgb8 = gen_rgb_u8(25, 25);
        let jpg8 = encode_u8(
            &mrgb8,
            &EncodeConfig::new(25, 25, ColorSpace::YCbCr)
                .with_subsampling(mixed_sub)
                .with_quality(90),
        )
        .unwrap();
        let dec8 = decode(&jpg8).unwrap();
        assert!(psnr_u8(&mrgb8, dec8.samples.as_u8().unwrap()) > 26.0);

        let mrgb12 = gen_rgb_12bit(25, 25);
        let jpg12 = encode_u16(
            &mrgb12,
            &EncodeConfig::new(25, 25, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(mixed_sub)
                .with_quality(90),
        )
        .unwrap();
        let dec12 = decode(&jpg12).unwrap();
        assert_eq!(dec12.precision, 12);
        assert!(psnr_u16(&mrgb12, dec12.samples.as_u16().unwrap(), 4095.0) > 28.0);
    }

    // S1-T05-CONF-R2-002: Lossless SOF3 with subsampled Custom chroma (downsampling box-average)
    for &ll_sub in &[
        Subsampling::Custom([(2, 1), (1, 1), (1, 1), (1, 1)]),
        Subsampling::Custom([(1, 2), (1, 1), (1, 1), (1, 1)]),
        Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]),
    ] {
        let smooth_rgb: Vec<u8> = (0..(16 * 16 * 3)).map(|i| 100 + ((i % 7) as u8)).collect();
        let ll_jpg = encode_u8(
            &smooth_rgb,
            &EncodeConfig::new(16, 16, ColorSpace::Rgb)
                .with_subsampling(ll_sub)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0,
                }),
        )
        .unwrap();
        let ll_raw = decode_raw_planar(&ll_jpg, None, &DecodeOptions::default()).unwrap();
        assert_eq!(ll_raw.planes[0].as_u8().unwrap().len(), 16 * 16);
        assert!(ll_raw.planes[1].as_u8().unwrap().len() <= 16 * 8);
    }

    // SAFE-S1T05-R2-001: decode_raw_mcu sampling validation before MCU padding across SOF0/SOF2/SOF3
    let raw_g = encode_u8(
        &gen_gray_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Grayscale),
    )
    .unwrap();
    assert!(decode_raw_mcu(&raw_g, None, &DecodeOptions::default()).is_err());
    let bad_s_12_22 = Subsampling::Custom([(1, 1), (2, 2), (1, 1), (1, 1)]);
    let bad_s_22_21 = Subsampling::Custom([(2, 2), (2, 1), (1, 1), (1, 1)]);
    for &mode in &[
        EncodingMode::Baseline,
        EncodingMode::Progressive,
        EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        },
    ] {
        let cs = if matches!(mode, EncodingMode::Lossless { .. }) {
            ColorSpace::Rgb
        } else {
            ColorSpace::YCbCr
        };
        for &sub in &[bad_s_12_22, bad_s_22_21] {
            let j = encode_u8(
                &gen_rgb_u8(16, 16),
                &EncodeConfig::new(16, 16, cs)
                    .with_subsampling(sub)
                    .with_mode(mode),
            )
            .unwrap();
            assert!(
                decode_raw_mcu(&j, None, &DecodeOptions::default()).is_err(),
                "decode_raw_mcu must reject {mode:?} {sub:?}"
            );
        }
    }

    // SAFE-S1T05-R2-002: BitWriter::stage stress with high-entropy Q=95 / Q=100 noisy blocks across all batched modes
    let n97_33: Vec<u8> = (0..(97 * 33 * 3))
        .map(|i| (((i * 2_654_435_761usize) >> 24) ^ (i * 17)) as u8)
        .collect();
    let ng97_33: Vec<u8> = n97_33.iter().step_by(3).copied().collect();
    for &q in &[95u8, 100u8] {
        for &ri in &[0u16, 1u16, 3u16] {
            let jg = encode_u8(
                &ng97_33,
                &EncodeConfig::new(97, 33, ColorSpace::Grayscale)
                    .with_quality(q)
                    .with_restart_interval(ri)
                    .with_optimize_huffman(false),
            )
            .unwrap();
            assert_eq!(decode(&jg).unwrap().width, 97);
            for &sub in &[
                Subsampling::S420,
                Subsampling::S422,
                Subsampling::S440,
                Subsampling::S444,
            ] {
                let jc = encode_u8(
                    &n97_33,
                    &EncodeConfig::new(97, 33, ColorSpace::YCbCr)
                        .with_subsampling(sub)
                        .with_quality(q)
                        .with_restart_interval(ri)
                        .with_optimize_huffman(false),
                )
                .unwrap();
                assert_eq!(decode(&jc).unwrap().width, 97);
            }
        }
    }

    // encode_raw_planar_u8 batched & generic coverage (1c, 420, 422, 440, 444, Custom(3,1), ri>0, islow custom quant)
    let p_y: Vec<u8> = n97_33[..97 * 33].to_vec();
    let p_half_h: Vec<u8> = n97_33[..49 * 33].to_vec();
    let p_half_v: Vec<u8> = n97_33[..97 * 17].to_vec();
    let p_q: Vec<u8> = n97_33[..49 * 17].to_vec();
    let p_3x1: Vec<u8> = n97_33[..33 * 33].to_vec();
    for &(sub, ps) in &[
        (Subsampling::S420, [&p_y[..], &p_q[..], &p_q[..]]),
        (Subsampling::S422, [&p_y[..], &p_half_h[..], &p_half_h[..]]),
        (Subsampling::S440, [&p_y[..], &p_half_v[..], &p_half_v[..]]),
        (Subsampling::S444, [&p_y[..], &p_y[..], &p_y[..]]),
        (
            Subsampling::Custom([(3, 1), (1, 1), (1, 1), (1, 1)]),
            [&p_y[..], &p_3x1[..], &p_3x1[..]],
        ),
    ] {
        for &ri in &[0u16, 3u16] {
            let j_raw = encode_raw_planar_u8(
                &ps,
                &EncodeConfig::new(97, 33, ColorSpace::YCbCr)
                    .with_subsampling(sub)
                    .with_quality(92)
                    .with_restart_interval(ri)
                    .with_optimize_huffman(false),
                None,
                TablesMode::BOTH,
            )
            .unwrap();
            let rp = decode_raw_planar(&j_raw, None, &DecodeOptions::default()).unwrap();
            assert_eq!(rp.width, 97);
        }
    }
    let j_raw_1c = encode_raw_planar_u8(
        &[&p_y],
        &EncodeConfig::new(97, 33, ColorSpace::Grayscale)
            .with_quality(90)
            .with_restart_interval(3)
            .with_optimize_huffman(false),
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    assert_eq!(
        decode_raw_planar(&j_raw_1c, None, &DecodeOptions::default())
            .unwrap()
            .planes[0]
            .as_u8()
            .unwrap()
            .len(),
        97 * 33
    );

    // Non-AAN custom quant tables (`qval=2000`, `qval=20000` -> `dct::fits_u32 == false` + ISLOW batch8 row)
    for &qval in &[2000u16, 20000u16] {
        let mut custom_qt = Tables::standard_8bit(75);
        custom_qt.quant[0] = Some(QuantTable { values: [qval; 64] });
        custom_qt.quant[1] = Some(QuantTable { values: [qval; 64] });
        let jq = encode_with_tables_u8(
            &gen_rgb_u8(80, 16),
            &EncodeConfig::new(80, 16, ColorSpace::YCbCr)
                .with_optimize_huffman(false)
                .with_force_baseline(false),
            Some(&custom_qt),
            TablesMode::BOTH,
        )
        .unwrap();
        assert_eq!(decode(&jq).unwrap().width, 80);
    }

    // SAFE-S1T05-R2-003: max_memory_bytes enforcement across Ns=1 SOF0, SOF3 padded, SOF2, & decode_raw_planar
    let tiny_mem = DecodeOptions {
        max_memory_bytes: 512,
        ..DecodeOptions::default()
    };
    let j_prog_64 = encode_u8(
        &gen_rgb_u8(64, 64),
        &EncodeConfig::new(64, 64, ColorSpace::YCbCr).with_mode(EncodingMode::Progressive),
    )
    .unwrap();
    assert!(matches!(
        decode_with_options(&j_prog_64, &tiny_mem),
        Err(JpegError::LimitExceeded(_))
    ));
    let j_raw_64 = encode_u8(
        &gen_rgb_u8(64, 64),
        &EncodeConfig::new(64, 64, ColorSpace::YCbCr),
    )
    .unwrap();
    assert!(matches!(
        decode_raw_planar(&j_raw_64, None, &tiny_mem),
        Err(JpegError::LimitExceeded(_))
    ));
    // SOF3 4-comp 5x5 (2x2 padded > unpadded) hitting `lossless.rs:1289-1291` & `decode.rs:4052`
    let j_ll_4c = encode_u8(
        &gen_cmyk_u8(5, 5),
        &EncodeConfig::new(5, 5, ColorSpace::Cmyk)
            .with_subsampling(Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]))
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    assert!(matches!(
        decode_with_options(
            &j_ll_4c,
            &DecodeOptions {
                max_memory_bytes: 80,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));

    // SAFE-S1T05-R2-006: empty raw_mcu pack/unpack & illegal DC run entry (0x11 in <=9 bits & >9 bits)
    assert_eq!(raw_mcu_buffer_len(0, 8, 2, 2), Some(0));
    assert_eq!(
        unpack_raw_mcu_to_planes::<u8>(&[], 0, 8, 2, 2).unwrap(),
        [Vec::new(), Vec::new(), Vec::new()]
    );
    assert_eq!(
        pack_planes_to_raw_mcu::<u8>(&[], &[], &[], 0, 8, 2, 2).unwrap(),
        Vec::<u8>::new()
    );
    let mut bad_dc11 = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut bad_dc11, MARKER_DQT, &dp_u8);
    let mut b11 = [0u8; 16];
    b11[0] = 1;
    push_dht_seg(
        &mut bad_dc11,
        0x00,
        &HuffTableSpec {
            bits: b11,
            values: vec![0x11],
        },
    );
    push_dht_seg(&mut bad_dc11, 0x10, &only00);
    push_marker_seg(&mut bad_dc11, MARKER_SOF0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    push_marker_seg(&mut bad_dc11, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    bad_dc11.extend_from_slice(&[0x00, 0x00]);
    assert!(decode_with_options(&bad_dc11, &strict_opts).is_err());

    // Incomplete canonical DHT + illegal AC/DC sym in conceal (`!strict`) vs `strict: true` (`huffman.rs:566-578, 842, 939, 977, 1084`)
    let mut j_bad_huff = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_bad_huff, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut j_bad_huff,
        0x00,
        &HuffTableSpec {
            bits: b11,
            values: vec![0x00],
        },
    );
    let mut ac_ill_b = [0u8; 16];
    ac_ill_b[11] = 2; // length 12 > LUT_BITS (11) -> `decode_huff_slow` + illegal AC sym `0x20`
    push_dht_seg(
        &mut j_bad_huff,
        0x10,
        &HuffTableSpec {
            bits: ac_ill_b,
            values: vec![0x20, 0x00],
        },
    );
    push_marker_seg(
        &mut j_bad_huff,
        MARKER_SOF0,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut j_bad_huff, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    j_bad_huff.extend_from_slice(&[0x00, 0x01, 0xFF, 0x00, 0xFF]); // ends with trailing bare 0xFF!
    assert!(decode_with_options(&j_bad_huff, &strict_opts).is_err());
    assert!(decode(&j_bad_huff).unwrap().warnings > 0);
    // Also fast-LUT illegal AC `0x20` in `strict: false` and `strict: true`:
    let mut j_bad_fast_ac = vec![0xFF, MARKER_SOI];
    push_marker_seg(&mut j_bad_fast_ac, MARKER_DQT, &dp_u8);
    push_dht_seg(
        &mut j_bad_fast_ac,
        0x00,
        &HuffTableSpec {
            bits: b11,
            values: vec![0x00],
        },
    );
    let mut ac20_b = [0u8; 16];
    ac20_b[0] = 1;
    push_dht_seg(
        &mut j_bad_fast_ac,
        0x10,
        &HuffTableSpec {
            bits: ac20_b,
            values: vec![0x20],
        },
    );
    push_marker_seg(
        &mut j_bad_fast_ac,
        MARKER_SOF0,
        &[8, 0, 8, 0, 8, 1, 1, 0x11, 0],
    );
    push_marker_seg(&mut j_bad_fast_ac, MARKER_SOS, &[1, 1, 0x00, 0, 63, 0]);
    j_bad_fast_ac.extend_from_slice(&[0x00, 0x00]);
    assert!(decode_with_options(&j_bad_fast_ac, &strict_opts).is_err());
    assert!(decode(&j_bad_fast_ac).unwrap().warnings > 0);

    // S1-T05-CONF-R2-003: Lenient truncation + restart resync + DC-only across raw_planar, 8-bit streaming, 12-bit streaming (incl YCCK), lossless, & progressive SOF2!
    for &sub in &[
        Subsampling::S420,
        Subsampling::S422,
        Subsampling::S440,
        Subsampling::S444,
        Subsampling::S411,
    ] {
        let j = encode_u8(
            &gen_rgb_u8(20, 20),
            &EncodeConfig::new(20, 20, ColorSpace::YCbCr)
                .with_subsampling(sub)
                .with_restart_interval(1)
                .with_quality(75),
        )
        .unwrap();
        let sos = j.windows(2).position(|x| x == [0xFF, MARKER_SOS]).unwrap();
        let sos_end = sos + 2 + usize::from(u16::from_be_bytes([j[sos + 2], j[sos + 3]]));
        for off in (sos_end + 1)..(sos_end + 28).min(j.len()) {
            assert!(decode(&j[..off]).unwrap().warnings > 0);
            assert!(decode_with_options(&j[..off], &strict_opts).is_err());
            if sub != Subsampling::S411 {
                assert!(
                    decode_raw_planar(&j[..off], None, &DecodeOptions::default())
                        .unwrap()
                        .warnings
                        > 0
                );
                assert!(decode_raw_planar(&j[..off], None, &strict_opts).is_err());
            }
        }
        if let Some(rst) = j.windows(2).position(|x| x == [0xFF, MARKER_RST0]) {
            let mut jeoi = j.clone();
            jeoi[rst + 1] = MARKER_EOI;
            assert!(decode(&jeoi).unwrap().warnings > 0);
            assert!(decode_with_options(&j[..rst], &strict_res_opts).is_err());
            if sub != Subsampling::S411 {
                assert!(
                    decode_raw_planar(&jeoi, None, &DecodeOptions::default())
                        .unwrap()
                        .warnings
                        > 0
                );
                assert!(decode_raw_planar(&j[..rst], None, &strict_res_opts).is_err());
            }
        }
    }
    // DC-only edge block raw_planar (`20x20` constant) + trailing APPn/COM before SOS in raw_planar + missing DQT
    let j_const_20 = encode_u8(
        &vec![128u8; 20 * 20 * 3],
        &EncodeConfig::new(20, 20, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
    )
    .unwrap();
    assert_eq!(
        decode_raw_planar(&j_const_20, None, &DecodeOptions::default())
            .unwrap()
            .planes[0]
            .as_u8()
            .unwrap()
            .len(),
        400
    );
    let j_raw_no_q = encode_with_tables_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr),
        None,
        TablesMode::NONE,
    )
    .unwrap();
    assert!(matches!(
        decode_raw_planar(&j_raw_no_q, None, &DecodeOptions::default()),
        Err(JpegError::MissingTables(_))
    ));
    let j12_no_q = encode_with_tables_u16(
        &gen_rgb_12bit(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential),
        None,
        TablesMode::NONE,
    )
    .unwrap();
    assert!(matches!(
        decode(&j12_no_q),
        Err(JpegError::MissingTables(_))
    ));

    // 12-bit streaming YCCK & Grayscale with restart + truncation
    let cmyk12: Vec<u16> = gen_cmyk_u8(20, 20)
        .into_iter()
        .map(|b| u16::from(b) << 4)
        .collect();
    let j12_ycck = encode_u16(
        &cmyk12,
        &EncodeConfig::new(20, 20, ColorSpace::Ycck)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_restart_interval(1),
    )
    .unwrap();
    assert_eq!(decode(&j12_ycck).unwrap().color_space, ColorSpace::Cmyk);
    let sos_yk = j12_ycck
        .windows(2)
        .position(|x| x == [0xFF, MARKER_SOS])
        .unwrap();
    assert!(decode(&j12_ycck[..sos_yk + 20]).unwrap().warnings > 0);
    assert!(decode_with_options(&j12_ycck[..sos_yk + 20], &strict_opts).is_err());

    let gray12: Vec<u16> = gen_gray_u8(20, 20)
        .into_iter()
        .map(|b| u16::from(b) << 4)
        .collect();
    let j12_g = encode_u16(
        &gray12,
        &EncodeConfig::new(20, 20, ColorSpace::Grayscale)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_restart_interval(1),
    )
    .unwrap();
    if let Some(rst_g12) = j12_g.windows(2).position(|x| x == [0xFF, MARKER_RST0]) {
        let mut j12_g_eoi = j12_g.clone();
        j12_g_eoi[rst_g12 + 1] = MARKER_EOI;
        assert!(decode(&j12_g_eoi).unwrap().warnings > 0);
        assert!(decode_with_options(&j12_g[..rst_g12], &strict_opts).is_err());
        assert!(decode(&j12_g[..rst_g12]).unwrap().warnings > 0);
    }

    // Progressive SOF2 lenient truncation sweep across DC, AC first, & AC refine scans (strict=Err, !strict=Ok)
    let j_prog_ri = encode_u8(
        &gen_rgb_u8(24, 24),
        &EncodeConfig::new(24, 24, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_restart_interval(1),
    )
    .unwrap();
    let sos_positions: Vec<usize> = j_prog_ri
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| {
            if w == [0xFF, MARKER_SOS] {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    for &sp in &sos_positions {
        let send = sp + 2 + usize::from(u16::from_be_bytes([j_prog_ri[sp + 2], j_prog_ri[sp + 3]]));
        let mut scan_end = send;
        while scan_end + 1 < j_prog_ri.len() {
            if j_prog_ri[scan_end] == 0xFF
                && j_prog_ri[scan_end + 1] != 0x00
                && !(MARKER_RST0..=0xD7).contains(&j_prog_ri[scan_end + 1])
            {
                break;
            }
            scan_end += 1;
        }
        assert!(decode(&j_prog_ri[..send]).unwrap().warnings > 0);
        assert!(decode_with_options(&j_prog_ri[..send], &strict_opts).is_err());
        if scan_end > send + 2 {
            for cut in [send + 1, send + (scan_end - send) / 2] {
                assert!(decode(&j_prog_ri[..cut]).is_ok());
                assert!(decode_with_options(&j_prog_ri[..cut], &strict_opts).is_err());
            }
        }
    }

    // Lossless subsampled SOF3 with ri > 0 truncated mid-MCU (`lossless.rs:1381-1414`)
    let j_ll_sub_ri = encode_u8(
        &gen_rgb_u8(17, 17),
        &EncodeConfig::new(17, 17, ColorSpace::Rgb)
            .with_subsampling(Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]))
            .with_restart_interval(9)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    if let Some(rst_ll) = j_ll_sub_ri
        .windows(2)
        .position(|x| x == [0xFF, MARKER_RST0])
    {
        assert!(decode(&j_ll_sub_ri[..rst_ll]).unwrap().warnings > 0);
        assert!(decode_with_options(&j_ll_sub_ri[..rst_ll], &strict_res_opts).is_err());
    }

    // Huffman encode `bad_huff` branches in write_dct_blocks_1c_row (`L1525-1583`) and encode_row_slots_64 (`L1850-1872`)
    // Replace 0xF0 with 0xFD keeping Kraft sum valid
    let mut no_zrl_vals_full = STD_AC_LUMA_VALS.to_vec();
    for v in &mut no_zrl_vals_full {
        if *v == 0xF0 {
            *v = 0xFD;
        }
    }
    let mut no_zrl_tbls = Tables::standard_8bit(95);
    no_zrl_tbls.ac_huff[0] = Some(HuffTableSpec {
        bits: STD_AC_LUMA_BITS,
        values: no_zrl_vals_full,
    });
    // Construct checkerboard pattern whose quantized DCT has >16 consecutive zeros before high-freq nonzero
    let mut zrl_img = vec![128u8; 16 * 16 * 3];
    for y in 0..16 {
        for x in 0..16 {
            let v = if ((x + y) & 1) == 0 { 240 } else { 16 };
            let idx = (y * 16 + x) * 3;
            zrl_img[idx] = v;
            zrl_img[idx + 1] = v;
            zrl_img[idx + 2] = v;
        }
    }
    no_zrl_tbls.quant[0] = Some(QuantTable {
        values: {
            let mut q = [255u16; 64];
            q[0] = 8;
            q[63] = 1;
            q
        },
    });
    assert!(
        encode_with_tables_u8(
            &zrl_img,
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_force_baseline(false)
                .with_optimize_huffman(false),
            Some(&no_zrl_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    let _ = encode_with_tables_u8(
        &vec![128u8; 16 * 16],
        &EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_optimize_huffman(false),
        Some(&ac01_tbls),
        TablesMode::NONE,
    );
    let mut dc01_tbls = Tables::standard_8bit(75);
    dc01_tbls.dc_huff[0] = Some(HuffTableSpec {
        bits: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x01],
    });
    assert!(
        encode_with_tables_u8(
            &vec![128u8; 16 * 16],
            &EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_optimize_huffman(false),
            Some(&dc01_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &gen_gray_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::Grayscale).with_optimize_huffman(false),
            Some(&ac00_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    let mut zrl_gray = vec![0u8; 16 * 16];
    zrl_gray[7 * 16 + 7] = 255;
    assert!(
        encode_with_tables_u8(
            &zrl_gray,
            &EncodeConfig::new(16, 16, ColorSpace::Grayscale)
                .with_force_baseline(false)
                .with_optimize_huffman(false),
            Some(&no_zrl_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_optimize_huffman(false),
            Some(&ac00_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    // Max-eobrun flush inside progressive AC first optimize_huffman (`encode.rs:3520`)
    let mut eob0_tbls = Tables::standard_8bit(75);
    eob0_tbls.ac_huff[0] = Some(HuffTableSpec {
        bits: [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x00, 0x01],
    });
    assert!(
        encode_with_tables_u8(
            &gen_gray_u8(64, 64),
            &EncodeConfig::new(64, 64, ColorSpace::Grayscale)
                .with_mode(EncodingMode::Progressive)
                .with_optimize_huffman(false),
            Some(&eob0_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );

    // Target remaining huffman/decode/lossless edges for >99.0% coverage:
    // (a) encode_dct_block_regs (`S411` non-batched path) missing DC/EOB/ZRL/AC
    let mut ac_no_eob = Tables::standard_8bit(75);
    let mut no_eob_vals2 = STD_AC_LUMA_VALS.to_vec();
    for v in &mut no_eob_vals2 {
        if *v == 0x00 {
            *v = 0xFE;
        }
    }
    ac_no_eob.ac_huff[0] = Some(HuffTableSpec {
        bits: STD_AC_LUMA_BITS,
        values: no_eob_vals2,
    });
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S420)
                .with_optimize_huffman(false),
            Some(&ac_no_eob),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(32, 16),
            &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S411)
                .with_optimize_huffman(false),
            Some(&ac_no_eob),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &vec![128u8; 32 * 16 * 3],
            &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S411)
                .with_optimize_huffman(false),
            Some(&ac01_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &gen_rgb_u8(32, 16),
            &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S411)
                .with_optimize_huffman(false),
            Some(&dc01_tbls),
            TablesMode::NONE,
        )
        .is_err()
    );
    let mut zrl_rgb_32 = vec![0u8; 32 * 16 * 3];
    for px in 0..(32 * 16) {
        let v = if ((px % 32) ^ (px / 32)) & 1 != 0 {
            255
        } else {
            0
        };
        zrl_rgb_32[px * 3..px * 3 + 3].fill(v);
    }
    let mut no_zrl_411 = no_zrl_tbls.clone();
    no_zrl_411.quant[0] = Some(QuantTable {
        values: {
            let mut q = [255u16; 64];
            q[0] = 8;
            q[55] = 1;
            q[62] = 1;
            q[63] = 1;
            q
        },
    });
    assert!(
        encode_with_tables_u8(
            &zrl_rgb_32,
            &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S411)
                .with_force_baseline(false)
                .with_optimize_huffman(false),
            Some(&no_zrl_411),
            TablesMode::NONE,
        )
        .is_err()
    );
    // (b) S411 64x16 truncated in MCU 0 (`decode.rs:2281-2287`), 12-bit Gray truncated before RST0, 12-bit YCCK S411
    let j411_wide = encode_u8(
        &gen_rgb_u8(64, 16),
        &EncodeConfig::new(64, 16, ColorSpace::YCbCr).with_subsampling(Subsampling::S411),
    )
    .unwrap();
    let sos411 = j411_wide
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    assert!(decode(&j411_wide[..sos411 + 16]).unwrap().warnings > 0);
    let sos_g12 = j12_g
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    assert!(decode(&j12_g[..sos_g12 + 12]).unwrap().warnings > 0);
    let j12_ycck_ns1 = encode_u16(
        &cmyk12,
        &EncodeConfig::new(20, 20, ColorSpace::Ycck)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_subsampling(Subsampling::S411),
    )
    .unwrap();
    assert_eq!(decode(&j12_ycck_ns1).unwrap().color_space, ColorSpace::Cmyk);

    // (c) Lossless 3-comp ri=0 row y>=1 EOF (`lossless.rs:1247-1254`), padded-row EOF (`lossless.rs:1381,1411-1414`), & memory limits
    assert!(decode(&j_ll_r8[..j_ll_r8.len() - 6]).unwrap().warnings > 0);
    let sos_ll_r8 = j_ll_r8
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_ll_r8 = sos_ll_r8
        + 2
        + usize::from(u16::from_be_bytes([
            j_ll_r8[sos_ll_r8 + 2],
            j_ll_r8[sos_ll_r8 + 3],
        ]));
    assert!(decode(&j_ll_r8[..send_ll_r8 + 3]).unwrap().warnings > 0);

    // Subsampled SOF3 ri=0 EOF on row 0 (`lossless.rs:1411-1414`) & limit checks (`decode.rs:3905`, `lossless.rs:1289`)
    let j_ll_sub_0 = encode_u8(
        &gen_rgb_u8(17, 17),
        &EncodeConfig::new(17, 17, ColorSpace::Rgb)
            .with_subsampling(Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]))
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    let sos_ll_s0 = j_ll_sub_0
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_ll_s0 = sos_ll_s0
        + 2
        + usize::from(u16::from_be_bytes([
            j_ll_sub_0[sos_ll_s0 + 2],
            j_ll_sub_0[sos_ll_s0 + 3],
        ]));
    assert!(decode(&j_ll_sub_0[..send_ll_s0 + 2]).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(
            &j_ll_sub_0,
            &DecodeOptions {
                max_memory_bytes: 1800,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));
    // 1x1 2x2 subsampled 8-bit SOF3: validate_frame_limits (<= 11B) passes at 12B, while initial_padded_bytes hits decode.rs:3905!
    let j_ll_1x1 = encode_u8(
        &[10, 20, 30],
        &EncodeConfig::new(1, 1, ColorSpace::Rgb)
            .with_subsampling(Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]))
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    assert!(matches!(
        decode_with_options(
            &j_ll_1x1,
            &DecodeOptions {
                max_memory_bytes: 12,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));
    // Lossless 4c y>=1 truncation (`lossless.rs:1247-1254` in `ns > 1` fast path)
    let j_ll_16_4c = encode_u8(
        &gen_cmyk_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Cmyk).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    let sos_ll16 = j_ll_16_4c
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_ll16 = sos_ll16
        + 2
        + usize::from(u16::from_be_bytes([
            j_ll_16_4c[sos_ll16 + 2],
            j_ll_16_4c[sos_ll16 + 3],
        ]));
    for cut in (send_ll16 + 1..j_ll_16_4c.len().saturating_sub(2)).step_by(4) {
        assert!(decode(&j_ll_16_4c[..cut]).unwrap().warnings > 0);
    }
    // 2-scan SOF3 (scan 1 ns=1 -> initial_padded=0; scan 2 ns=3 padded 1x1 2x2) hits `lossless.rs:1289-1291`.
    let sos_11 = j_ll_1x1
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let mut ll_1x1_2scan = j_ll_1x1[..sos_11].to_vec();
    ll_1x1_2scan.extend_from_slice(&[
        0xFF, MARKER_DHT, 0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    ll_1x1_2scan.extend_from_slice(&[0xFF, MARKER_SOS, 0x00, 0x08, 1]);
    ll_1x1_2scan.push(j_ll_1x1[sos_11 + 5]);
    ll_1x1_2scan.extend_from_slice(&[0x00, 1, 0, 0, 0x7F]);
    ll_1x1_2scan.extend_from_slice(&j_ll_1x1[sos_11..]);
    assert!(matches!(
        decode_with_options(
            &ll_1x1_2scan,
            &DecodeOptions {
                max_memory_bytes: 12,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));

    // Subsampled SOF3 ri=3 EOF at first restart inside row 0 (`lossless.rs:1381`) & ns=1 general restart (`lossless.rs:1368,1405`)
    let mut j_ll_sub_ri3 = j_ll_sub_0.clone();
    let dri_ll3: [u8; 6] = [0xFF, MARKER_DRI, 0x00, 0x04, 0x00, 0x03];
    j_ll_sub_ri3.splice(sos_ll_s0..sos_ll_s0, dri_ll3);
    let end_ri3 = (send_ll_s0 + dri_ll3.len() + 8).min(j_ll_sub_ri3.len());
    assert!(decode(&j_ll_sub_ri3[..end_ri3]).unwrap().warnings > 0);
    let mut ll_ns1 = j_ll_sub_0.clone();
    // Rewrite SOS to 1 component while DRI = 2 so general path hits `ns == 1` (`lossless.rs:1368, 1405`).
    let dri_ll: [u8; 6] = [0xFF, MARKER_DRI, 0x00, 0x04, 0x00, 0x02];
    ll_ns1.splice(sos_ll_s0..sos_ll_s0, dri_ll);
    let sos_n1 = sos_ll_s0 + dri_ll.len();
    ll_ns1[sos_n1 + 2..sos_n1 + 4].copy_from_slice(&8u16.to_be_bytes());
    ll_ns1[sos_n1 + 4] = 1;
    let ss_pos = sos_n1 + 7;
    ll_ns1.drain(ss_pos..ss_pos + 4);
    assert!(decode(&ll_ns1[..sos_n1 + 12]).is_ok());
    // DRI=100 (> mcus_x=17) on ns=1 forces row-0 `hit_eof()` inside general loop (`lossless.rs:1405`).
    let mut ll_ns1_row = ll_ns1.clone();
    ll_ns1_row[sos_ll_s0 + 5] = 100;
    assert!(decode(&ll_ns1_row[..sos_n1 + 12]).unwrap().warnings > 0);

    let sos_ll_sub = j_ll_sub_ri
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_ll_sub = sos_ll_sub
        + 2
        + usize::from(u16::from_be_bytes([
            j_ll_sub_ri[sos_ll_sub + 2],
            j_ll_sub_ri[sos_ll_sub + 3],
        ]));
    assert!(decode(&j_ll_sub_ri[..send_ll_sub + 2]).unwrap().warnings > 0);
    assert!(matches!(
        decode_with_options(
            &j_ll_4c,
            &DecodeOptions {
                max_memory_bytes: 120,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));

    // (d) Progressive DC ns==1 & ri>0 resync/EOF/strict (`decode.rs:4246,4267,4299-4325`)
    let j_prog_g_ri = encode_u8(
        &gen_gray_u8(24, 24),
        &EncodeConfig::new(24, 24, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Progressive)
            .with_restart_interval(1),
    )
    .unwrap();
    assert_eq!(decode(&j_prog_g_ri).unwrap().width, 24);
    let sos_pg = j_prog_g_ri
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_pg = sos_pg
        + 2
        + usize::from(u16::from_be_bytes([
            j_prog_g_ri[sos_pg + 2],
            j_prog_g_ri[sos_pg + 3],
        ]));
    assert!(decode(&j_prog_g_ri[..=send_pg]).unwrap().warnings > 0);
    if let Some(rst_pg) = j_prog_g_ri[send_pg..]
        .windows(2)
        .position(|w| w == [0xFF, MARKER_RST0])
        .map(|o| send_pg + o)
    {
        let mut pg_eoi = j_prog_g_ri.clone();
        pg_eoi[rst_pg + 1] = MARKER_EOI;
        assert!(decode(&pg_eoi).unwrap().restart_resyncs > 0);
        assert!(decode(&j_prog_g_ri[..rst_pg]).unwrap().warnings > 0);
        assert!(decode_with_options(&j_prog_g_ri[..rst_pg], &strict_opts).is_err());
    }
    assert_eq!(decode(&j_prog_ri).unwrap().width, 24);

    // (e) 12-bit YCCK buffered reconstruct (`decode.rs:3220-3223`), streaming 12-bit restart (`decode.rs:2539-2540`),
    //     non-EOI trailing marker after streaming raw/u8 (`decode.rs:723-732`), & DCT memory limit (`decode.rs:1254-1256`)
    assert_eq!(decode(&j12_g).unwrap().width, 20);
    let mut ycck12_ns1 = j12_ycck_ns1.clone();
    let sos_yk12 = ycck12_ns1
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    ycck12_ns1[sos_yk12 + 2..sos_yk12 + 4].copy_from_slice(&8u16.to_be_bytes());
    ycck12_ns1[sos_yk12 + 4] = 1;
    let yk12_drop = sos_yk12 + 7;
    ycck12_ns1.drain(yk12_drop..yk12_drop + 6);
    let yk12_dec = decode(&ycck12_ns1).unwrap();
    assert_eq!(yk12_dec.color_space, ColorSpace::Cmyk);
    assert_eq!(yk12_dec.precision, 12);

    let j_raw_com = {
        let mut v = encode_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr),
        )
        .unwrap();
        let eoi = v.len() - 2;
        v.splice(eoi..eoi, [0xFF, 0xFE, 0x00, 0x04, b'a', b'b']);
        v
    };
    assert_eq!(
        decode_raw_planar(&j_raw_com, None, &DecodeOptions::default())
            .unwrap()
            .width,
        16
    );

    let j_ri_420 = encode_u8(
        &gen_rgb_u8(32, 16),
        &EncodeConfig::new(32, 16, ColorSpace::YCbCr).with_restart_interval(1),
    )
    .unwrap();
    if let Some(rst_420) = j_ri_420.windows(2).position(|w| w == [0xFF, MARKER_RST0]) {
        assert!(
            decode_raw_planar(&j_ri_420[..rst_420], None, &DecodeOptions::default())
                .unwrap()
                .warnings
                > 0
        );
        // Also cover mid-row `align_and_expect_restart` UnexpectedEof in `decode_streaming_sequential_u8` (`decode.rs:2187-2193`)
        // and `decode_raw_planar` (`decode.rs:1711-1714`).
        let mut r_no_rst = j_ri_420.clone();
        r_no_rst[rst_420] = 0x00;
        r_no_rst[rst_420 + 1] = 0x00;
        assert!(
            decode_raw_planar(&r_no_rst[..rst_420 + 2], None, &DecodeOptions::default())
                .unwrap()
                .warnings
                > 0
        );
        assert!(decode(&j_ri_420[..rst_420]).unwrap().warnings > 0);
        assert!(decode(&r_no_rst[..rst_420 + 2]).unwrap().warnings > 0);
    }
    // General 8-bit streaming mid-row restart EOF (`decode.rs:2187-2193`) + streaming scalar `ri>0` (`encode.rs:1984-1988`)
    let j_ri_48_422 = encode_u8(
        &gen_rgb_u8(48, 16),
        &EncodeConfig::new(48, 16, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S422)
            .with_restart_interval(1),
    )
    .unwrap();
    if let Some(rst1) = j_ri_48_422
        .windows(2)
        .position(|w| w == [0xFF, MARKER_RST0 + 1])
    {
        let mut cut48 = j_ri_48_422[..rst1].to_vec();
        cut48.extend_from_slice(&[0x00, 0x00]);
        assert!(decode(&cut48).unwrap().warnings > 0);
        assert!(
            decode_raw_planar(&cut48, None, &DecodeOptions::default())
                .unwrap()
                .warnings
                > 0
        );
    }
    let j_mix_ri = encode_u8(
        &gen_rgb_u8(32, 16),
        &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::Custom([(2, 2), (1, 2), (1, 1), (1, 1)]))
            .with_optimize_huffman(false)
            .with_restart_interval(1),
    )
    .unwrap();
    assert_eq!(decode(&j_mix_ri).unwrap().width, 32);
    let j_q99_ri = encode_u8(
        &gen_rgb_u8(32, 16),
        &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
            .with_quality(99)
            .with_optimize_huffman(false)
            .with_restart_interval(1),
    )
    .unwrap();
    assert_eq!(decode(&j_q99_ri).unwrap().width, 32);
    // 12-bit YCbCr restart encode (`encode.rs:1984-1988`) & decode (`decode.rs:2527-2540`)
    let j12_ri = encode_u16(
        &gen_rgb_12bit(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_restart_interval(1),
    )
    .unwrap();
    assert_eq!(decode(&j12_ri).unwrap().width, 16);

    // AC OOB k>=64 warnings in `decode_raw_planar` (4:2:0, 4:4:4, 4:2:2) & 12-bit streaming (`decode.rs:501,561,628,702,2703`)
    let dht_oob_ac = {
        let mut s = vec![0xFF, MARKER_DHT, 0x00, 20, 0x10];
        s.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        s.push(0xF2); // run=15, size=2 on bit `0` -> hits k>=64 immediately
        let slen = (s.len() - 2) as u16;
        s[2..4].copy_from_slice(&slen.to_be_bytes());
        s
    };
    let mut dht_oob_dc = vec![0xFF, MARKER_DHT, 0x00, 20, 0x00];
    dht_oob_dc.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    dht_oob_dc.push(0x00);
    let dlen = (dht_oob_dc.len() - 2) as u16;
    dht_oob_dc[2..4].copy_from_slice(&dlen.to_be_bytes());
    let mut dht_oob_ac1 = dht_oob_ac.clone();
    dht_oob_ac1[4] = 0x11;
    let mut dht_oob_dc1 = dht_oob_dc.clone();
    dht_oob_dc1[4] = 0x01;
    for &sub in &[Subsampling::S420, Subsampling::S444, Subsampling::S422] {
        let base = encode_u8(
            &gen_rgb_u8(16, 16),
            &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                .with_subsampling(sub)
                .with_optimize_huffman(false)
                .with_force_baseline(false),
        )
        .unwrap();
        let sos_o = base
            .windows(2)
            .position(|w| w == [0xFF, MARKER_SOS])
            .unwrap();
        let send_o =
            sos_o + 2 + usize::from(u16::from_be_bytes([base[sos_o + 2], base[sos_o + 3]]));
        let mut s = base[..send_o].to_vec();
        s.splice(
            sos_o..sos_o,
            [
                dht_oob_dc.as_slice(),
                dht_oob_ac.as_slice(),
                dht_oob_dc1.as_slice(),
                dht_oob_ac1.as_slice(),
            ]
            .concat(),
        );
        s.extend_from_slice(&[0x00; 32]);
        assert!(
            decode_raw_planar(&s, None, &DecodeOptions::default())
                .unwrap()
                .warnings
                > 0
        );
    }
    let base12 = encode_u16(
        &gen_rgb_12bit(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_optimize_huffman(false)
            .with_force_baseline(false),
    )
    .unwrap();
    let sos_o12 = base12
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_o12 = sos_o12
        + 2
        + usize::from(u16::from_be_bytes([
            base12[sos_o12 + 2],
            base12[sos_o12 + 3],
        ]));
    let mut s12 = base12[..send_o12].to_vec();
    s12.splice(
        sos_o12..sos_o12,
        [
            dht_oob_dc.as_slice(),
            dht_oob_ac.as_slice(),
            dht_oob_dc1.as_slice(),
            dht_oob_ac1.as_slice(),
        ]
        .concat(),
    );
    s12.extend_from_slice(&[0x00; 32]);
    assert!(decode(&s12).unwrap().warnings > 0);

    // Sequential ns=1 buffered scan with ri=1 (`decode.rs:4246,4267,4299-4325`)
    let mut seq_ns1_ri = j_ri_420.clone();
    let sos_sr = seq_ns1_ri
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    seq_ns1_ri[sos_sr + 2..sos_sr + 4].copy_from_slice(&8u16.to_be_bytes());
    seq_ns1_ri[sos_sr + 4] = 1;
    let drop_sr = sos_sr + 7;
    seq_ns1_ri.drain(drop_sr..drop_sr + 4);
    assert!(decode(&seq_ns1_ri).unwrap().width == 32);
    assert!(decode(&seq_ns1_ri[..sos_sr + 11]).unwrap().warnings > 0);
    if let Some(rst_sr) = seq_ns1_ri[sos_sr..]
        .windows(2)
        .position(|w| w == [0xFF, MARKER_RST0])
        .map(|o| sos_sr + o)
    {
        let mut sr_eoi = seq_ns1_ri.clone();
        sr_eoi[rst_sr + 1] = MARKER_EOI;
        assert!(decode(&sr_eoi).unwrap().restart_resyncs > 0);
        assert!(decode(&seq_ns1_ri[..=rst_sr]).unwrap().warnings > 0);
        assert!(decode_with_options(&seq_ns1_ri[..=rst_sr], &strict_opts).is_err());
    }

    // 32x32 4:2:0 Ns=1: validate_frame_limits checks strip+out (3072+1024=4096); buffered needs coef+out (>=6144).
    let mut j_ns1_lim = encode_u8(
        &gen_rgb_u8(32, 32),
        &EncodeConfig::new(32, 32, ColorSpace::YCbCr),
    )
    .unwrap();
    let sos_l = j_ns1_lim
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    j_ns1_lim[sos_l + 2..sos_l + 4].copy_from_slice(&8u16.to_be_bytes());
    j_ns1_lim[sos_l + 4] = 1;
    let drop_l = sos_l + 7;
    j_ns1_lim.drain(drop_l..drop_l + 4);
    assert!(matches!(
        decode_with_options(
            &j_ns1_lim,
            &DecodeOptions {
                max_memory_bytes: 5000,
                ..DecodeOptions::default()
            }
        ),
        Err(JpegError::LimitExceeded(_))
    ));

    // (f) S420/S422/S440/S444 batched + q100 scalar encoder invalid Huff table (`huffman.rs:1580-1583`, `encode.rs:2691`)
    let mut ac_missing_01 = Tables::standard_8bit(75);
    ac_missing_01.ac_huff[0] = Some(HuffTableSpec {
        bits: [0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        values: vec![0x00, 0xF0], // EOB & ZRL present, non-zero AC codes missing -> triggers huffman.rs:1580-1583
    });
    let busy_32 = gen_rgb_u8(32, 16);
    for &sub in &[
        Subsampling::S420,
        Subsampling::S422,
        Subsampling::S440,
        Subsampling::S444,
    ] {
        let cfg = EncodeConfig::new(32, 16, ColorSpace::YCbCr)
            .with_subsampling(sub)
            .with_force_baseline(false)
            .with_optimize_huffman(false);
        assert!(
            encode_with_tables_u8(&busy_32, &cfg, Some(&ac_missing_01), TablesMode::NONE).is_err()
        );
        let (cw, ch) = match sub {
            Subsampling::S420 => (16usize, 8usize),
            Subsampling::S422 => (16, 16),
            Subsampling::S440 => (32, 8),
            Subsampling::S444 => (32, 16),
            _ => unreachable!(),
        };
        let yp = vec![128u8; 32 * 16];
        let mut y_vary = yp.clone();
        for (i, px) in y_vary.iter_mut().enumerate() {
            *px = ((i * 53) & 0xFF) as u8;
        }
        let cbp = vec![128u8; cw * ch];
        let crp = vec![128u8; cw * ch];
        assert!(
            encode_raw_planar_u8(
                &[&y_vary, &cbp, &crp],
                &cfg,
                Some(&ac_missing_01),
                TablesMode::NONE,
            )
            .is_err()
        );
    }
    let y_q100_p: Vec<u8> = (0..32 * 16).map(|i| ((i * 53) & 0xFF) as u8).collect();
    let cb_q100_p = vec![128u8; 16 * 8];
    assert!(
        encode_raw_planar_u8(
            &[&y_q100_p, &cb_q100_p, &cb_q100_p],
            &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_quality(100)
                .with_force_baseline(false)
                .with_optimize_huffman(false),
            Some(&ac_missing_01),
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u8(
            &busy_32,
            &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_quality(100)
                .with_force_baseline(false)
                .with_optimize_huffman(false),
            Some(&ac_missing_01),
            TablesMode::NONE,
        )
        .is_err()
    );

    // 8-bit SOF0 4:4:4 RGB & Unknown (`decode.rs:1938`)
    let j_rgb_444 = encode_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Rgb),
    )
    .unwrap();
    assert_eq!(decode(&j_rgb_444).unwrap().color_space, ColorSpace::Rgb);
    let j_unk_2c = encode_u8(
        &vec![100u8; 16 * 16 * 2],
        &EncodeConfig::new(16, 16, ColorSpace::Unknown(2)),
    )
    .unwrap();
    assert_eq!(
        decode(&j_unk_2c).unwrap().color_space,
        ColorSpace::Unknown(2)
    );

    // 12-bit SOF1 with 16-bit AC code `0x1E` (size=14) crossing EOF (`huffman.rs:988-996`):
    // 5-bit DC `00000` (cat=0) + 16-bit AC `0000_0000_0000_0000` => leaves 11 bits (<14) in 32-bit EOF buffer.
    let mut sof1_12_eof = encode_u16(
        &[2048u16; 8 * 8],
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_optimize_huffman(false)
            .with_force_baseline(false),
    )
    .unwrap();
    let sos_12e = sof1_12_eof
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_12e = sos_12e
        + 2
        + usize::from(u16::from_be_bytes([
            sof1_12_eof[sos_12e + 2],
            sof1_12_eof[sos_12e + 3],
        ]));
    sof1_12_eof.truncate(send_12e);
    let dht_dc5 = {
        let mut s = vec![0xFF, MARKER_DHT, 0x00, 20, 0x00];
        s.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        s.push(0x00); // 5-bit code 00000 -> DC cat 0
        let l = (s.len() - 2) as u16;
        s[2..4].copy_from_slice(&l.to_be_bytes());
        s
    };
    let dht_ac16 = {
        let mut s = vec![0xFF, MARKER_DHT, 0x00, 20, 0x10];
        s.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        s.push(0x1E); // 16-bit code 0x0000 -> run=1, size=14
        let l = (s.len() - 2) as u16;
        s[2..4].copy_from_slice(&l.to_be_bytes());
        s
    };
    sof1_12_eof.splice(sos_12e..sos_12e, [dht_dc5, dht_ac16].concat());
    sof1_12_eof.extend_from_slice(&[0x00, 0x00, 0x00, 0x55]);
    assert!(decode(&sof1_12_eof).unwrap().warnings > 0);
    let j_s411_ri = encode_u8(
        &gen_rgb_u8(32, 16),
        &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S411)
            .with_restart_interval(1),
    )
    .unwrap();
    assert_eq!(decode(&j_s411_ri).unwrap().width, 32);

    // (g) Lenient bad-Huffman DC (fast/slow/cached/cold) + AC slow/EOF extra bits (`huffman.rs:567-571,615,755-780,853-854,950-996,1049-1050`)
    //     1) cat==16 (-32768 diff) in SOF3 16-bit lossless `decode_diff` (`huffman.rs:615`).
    let px16_diff32k: Vec<u16> = (0..32 * 16)
        .map(|i| if i & 1 == 0 { 0 } else { 32768 })
        .collect();
    let j_ll_16_32k = encode_u16(
        &px16_diff32k,
        &EncodeConfig::new(32, 16, ColorSpace::Grayscale)
            .with_precision(16)
            .with_restart_interval(32)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();
    let d16_32k = decode(&j_ll_16_32k).unwrap();
    assert_eq!(d16_32k.samples.as_u16().unwrap(), px16_diff32k.as_slice());

    // SOF3 invalid cat=17 in `decode_diff` fast & slow (`huffman.rs:618, 628`)
    let make_dht = |tc_th: u8, bits: [u8; 16], vals: &[u8]| {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        let mut seg = Vec::with_capacity(usize::from(len) + 2);
        seg.extend_from_slice(&[0xFF, MARKER_DHT]);
        seg.extend_from_slice(&len.to_be_bytes());
        seg.push(tc_th);
        seg.extend_from_slice(&bits);
        seg.extend_from_slice(vals);
        seg
    };
    let sos_l16 = j_ll_16_32k
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_l16 = sos_l16
        + 2
        + usize::from(u16::from_be_bytes([
            j_ll_16_32k[sos_l16 + 2],
            j_ll_16_32k[sos_l16 + 3],
        ]));
    let mut bad_ll17 = j_ll_16_32k[..send_l16].to_vec();
    bad_ll17.splice(
        sos_l16..sos_l16,
        make_dht(
            0x00,
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[17],
        ),
    );
    let mut bad_ll17_fast = bad_ll17.clone();
    bad_ll17_fast.extend_from_slice(&[0x00; 12]);
    assert!(decode_with_options(&bad_ll17_fast, &strict_opts).is_err());
    bad_ll17.extend_from_slice(&[0x00; 2]);
    assert!(decode_with_options(&bad_ll17, &strict_opts).is_err());

    //     2) Corrupt DC sym>15 (`cat=16`) in SOF0 under lenient mode -> hits fast LUT, slow LUT, cold & cached bad DC!
    let j_bad_dc = encode_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_optimize_huffman(false)
            .with_force_baseline(false),
    )
    .unwrap();
    // Splice bad DC table right before SOS after modifying ECS bytes to all 0x00 (triggers fast+tail bad DC).
    let sos_bd = j_bad_dc
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_bd = sos_bd
        + 2
        + usize::from(u16::from_be_bytes([
            j_bad_dc[sos_bd + 2],
            j_bad_dc[sos_bd + 3],
        ]));
    let dht_bad_dc = make_dht(
        0x00,
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[16],
    );
    let mut bad_dc_stream = j_bad_dc[..send_bd].to_vec();
    bad_dc_stream.splice(sos_bd..sos_bd, dht_bad_dc);
    bad_dc_stream.extend_from_slice(&[0x00; 12]);
    bad_dc_stream.extend_from_slice(&[0xFF, MARKER_EOI]);
    assert!(decode(&bad_dc_stream).unwrap().warnings > 0);
    // Single remaining byte `[0x00]` forces `< 27` bits -> slow path `decode_diff_cached_max` (`huffman.rs:778-780`) + cold DC!
    let mut bad_dc_short = bad_dc_stream[..bad_dc_stream.len() - 13].to_vec();
    bad_dc_short.push(0x00);
    assert!(decode(&bad_dc_short).unwrap().warnings > 0);

    //     3) Lenient `decode_huff_slow` undefined code (maxcode exhausted) with `conceal=true` vs `strict=true` (`huffman.rs:567-571`).
    //        Code table only allows 16-bit `0x0000` (val=0); feed `0xFE` bytes (`1111_1110...`) so maxcode check fails!
    let mut bad_dc_nomatch = j_bad_dc[..send_bd].to_vec();
    let dht_nomatch = make_dht(0x00, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], &[0]);
    bad_dc_nomatch.splice(sos_bd..sos_bd, dht_nomatch);
    bad_dc_nomatch.extend_from_slice(&[0xFE; 6]);
    assert!(decode(&bad_dc_nomatch).unwrap().warnings > 0);
    assert!(decode_with_options(&bad_dc_nomatch, &strict_opts).is_err());

    //     3b) Progressive SOF2 DC `cat=16` in `decode_diff_cached_max` (`huffman.rs:755-758, 778-780`)
    let j_prog_bad = encode_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_optimize_huffman(false)
            .with_force_baseline(false),
    )
    .unwrap();
    let sos_pb = j_prog_bad
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_pb = sos_pb
        + 2
        + usize::from(u16::from_be_bytes([
            j_prog_bad[sos_pb + 2],
            j_prog_bad[sos_pb + 3],
        ]));
    let mut prog_bad_dc = j_prog_bad[..send_pb].to_vec();
    prog_bad_dc.splice(
        sos_pb..sos_pb,
        make_dht(
            0x00,
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[16],
        ),
    );
    let mut prog_bad_fast = prog_bad_dc.clone();
    prog_bad_fast.extend_from_slice(&[0x00; 12]);
    assert!(decode(&prog_bad_fast).unwrap().warnings > 0);
    let mut prog_bad_slow = prog_bad_dc;
    prog_bad_slow.extend_from_slice(&[0x00; 2]);
    assert!(decode(&prog_bad_slow).unwrap().warnings > 0);

    //     3c) Large image with AC non-zero at coeff 1 and zero at coeff 63 (`mask!=0 && trailing_zero`)
    //         hitting `eobrun >= 32767` in freq pass (`encode.rs:3844,3955`)
    let stripe_prog: Vec<u8> = (0..1536 * 1536)
        .map(|i| if ((i % 1536) & 4) == 0 { 120 } else { 136 })
        .collect();
    let j_flat_prog = encode_u8(
        &stripe_prog,
        &EncodeConfig::new(1536, 1536, ColorSpace::Grayscale).with_mode(EncodingMode::Progressive),
    )
    .unwrap();
    assert_eq!(decode(&j_flat_prog).unwrap().width, 1536);

    //     4) High-entropy 40x40 Q95 tail sweep (`huffman.rs:988-996`), and lenient bad AC (`size=0, sym=0x10`) (`huffman.rs:950-951`).
    let dense_40: Vec<u8> = (0..40 * 40 * 3)
        .map(|i| (((i * 73) ^ ((i >> 2) * 19 + (i % 41) * 17)) & 0xFF) as u8)
        .collect();
    let j_dense_16 = encode_u8(
        &dense_40,
        &EncodeConfig::new(40, 40, ColorSpace::YCbCr)
            .with_quality(95)
            .with_optimize_huffman(false)
            .with_force_baseline(false),
    )
    .unwrap();
    let sos_d16 = j_dense_16
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    let send_d16 = sos_d16
        + 2
        + usize::from(u16::from_be_bytes([
            j_dense_16[sos_d16 + 2],
            j_dense_16[sos_d16 + 3],
        ]));
    for end in
        j_dense_16.len().saturating_sub(140).max(send_d16 + 1)..j_dense_16.len().saturating_sub(2)
    {
        assert!(decode(&j_dense_16[..end]).unwrap().warnings > 0);
    }
    let mut bad_ac_len = j_bad_dc[..send_bd].to_vec();
    let dht_ac_bad = make_dht(
        0x10,
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[0x10],
    );
    bad_ac_len.splice(sos_bd..sos_bd, dht_ac_bad);
    bad_ac_len.extend_from_slice(&[0x00; 16]);
    assert!(decode(&bad_ac_len).unwrap().warnings > 0);

    // (h) Final region coverage: 1c `encode_row_slots_64` h_ac==0 (`huffman.rs:1580-1583`, `encode.rs:2295`),
    //     S411 `encode_raw_planar_u8` scalar err (`encode.rs:2691`), invalid Huff spec (`huffman.rs:1253`, `encode.rs:3050,3057`),
    //     missing DC/AC DHT strict across raw/12-bit/Ns=1/SOF2 (`decode.rs:446,448,2382,2383,4136,4137,4383`),
    //     AC refine EOF (`decode.rs:4501`), 4c lossless strict EOF (`lossless.rs:1231,1241`),
    //     and `align_and_expect_restart` trailing 0xFF fills (`huffman.rs:1186-1187`).
    let g_vary: Vec<u8> = (0..32 * 16).map(|i| ((i * 53) & 0xFF) as u8).collect();
    let cfg_g32 = EncodeConfig::new(32, 16, ColorSpace::Grayscale)
        .with_force_baseline(false)
        .with_optimize_huffman(false);
    assert!(
        encode_with_tables_u8(&g_vary, &cfg_g32, Some(&ac_missing_01), TablesMode::NONE).is_err()
    );
    assert!(
        encode_raw_planar_u8(&[&g_vary], &cfg_g32, Some(&ac_missing_01), TablesMode::NONE).is_err()
    );
    let cb_411_32 = vec![128u8; 8 * 16];
    assert!(
        encode_raw_planar_u8(
            &[&g_vary, &cb_411_32, &cb_411_32],
            &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S411)
                .with_force_baseline(false)
                .with_optimize_huffman(false),
            Some(&ac_missing_01),
            TablesMode::NONE,
        )
        .is_err()
    );

    // Invalid encode sample ranges & Huff spec (`huffman.rs:1253`, `encode.rs:656,678,731,3050,3057,3149`)
    assert!(
        encode_raw_planar_u8(
            &[&[20u8; 8 * 8]],
            &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
                .with_precision(4)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0,
                }),
            None,
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_raw_planar_u16(
            &[&[0u16; 0]],
            &EncodeConfig::new(0, 8, ColorSpace::Grayscale),
            None,
            TablesMode::NONE,
        )
        .is_err()
    );
    assert!(
        encode_raw_mcu_u8(
            &[20u8; 6],
            &EncodeConfig::new(2, 2, ColorSpace::YCbCr).with_precision(4),
            None,
            TablesMode::NONE,
        )
        .is_err()
    );
    let bad_spec = HuffTableSpec {
        bits: [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // >2 1-bit codes invalid
        values: vec![0, 1, 2],
    };
    let mut bad_dc_tbl = Tables::standard_8bit(75);
    bad_dc_tbl.dc_huff[0] = Some(bad_spec.clone());
    let mut bad_ac_tbl = Tables::standard_8bit(75);
    bad_ac_tbl.ac_huff[0] = Some(bad_spec);
    for bad_t in [&bad_dc_tbl, &bad_ac_tbl] {
        for mode in [EncodingMode::Baseline, EncodingMode::Progressive] {
            assert!(
                encode_with_tables_u8(
                    &gen_rgb_u8(16, 16),
                    &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
                        .with_mode(mode)
                        .with_optimize_huffman(false),
                    Some(bad_t),
                    TablesMode::NONE,
                )
                .is_err()
            );
        }
        assert!(
            encode_raw_planar_u8(
                &[&g_vary],
                &EncodeConfig::new(32, 16, ColorSpace::Grayscale).with_optimize_huffman(false),
                Some(bad_t),
                TablesMode::NONE,
            )
            .is_err()
        );
    }

    // Missing DC-only or AC-only DHT under strict mode across raw_planar, 12-bit, Ns=1, SOF2
    let strip_dht_kind = |data: &[u8], strip_ac: bool| -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len());
        let mut i = 0;
        while i < data.len() {
            if i + 3 < data.len() && data[i] == 0xFF && data[i + 1] == MARKER_DHT {
                let len = usize::from(u16::from_be_bytes([data[i + 2], data[i + 3]]));
                if i + 2 + len <= data.len() {
                    let is_ac = (data[i + 4] >> 4) != 0;
                    if is_ac == strip_ac {
                        i += 2 + len;
                        continue;
                    }
                }
            }
            if i + 1 < data.len() && data[i] == 0xFF && data[i + 1] == MARKER_SOS {
                out.extend_from_slice(&data[i..]);
                break;
            }
            out.push(data[i]);
            i += 1;
        }
        out
    };
    let j_no_dc = strip_dht_kind(&j_bad_dc, false);
    let j_no_ac = strip_dht_kind(&j_bad_dc, true);
    assert!(decode_raw_planar(&j_no_dc, None, &strict_opts).is_err());
    assert!(decode_raw_planar(&j_no_ac, None, &strict_opts).is_err());
    let j12_no_dc = strip_dht_kind(&base12, false);
    let j12_no_ac = strip_dht_kind(&base12, true);
    assert!(decode_with_options(&j12_no_dc, &strict_opts).is_err());
    assert!(decode_with_options(&j12_no_ac, &strict_opts).is_err());
    let ns1_no_dc = strip_dht_kind(&seq_ns1_ri, false);
    let ns1_no_ac = strip_dht_kind(&seq_ns1_ri, true);
    assert!(decode_with_options(&ns1_no_dc, &strict_opts).is_err());
    assert!(decode_with_options(&ns1_no_ac, &strict_opts).is_err());
    // Strip ALL DHTs from progressive stream -> keep full standard DC DHTs so scan 0 DC passes and scan 1 AC hits `decode.rs:4357`
    let j_prog_ac_only_dht = {
        let s = &j_prog_bad;
        let mut out = Vec::with_capacity(s.len());
        let mut i = 0;
        let mut in_ecs = false;
        while i < s.len() {
            if in_ecs {
                if s[i] == 0xFF && i + 1 < s.len() {
                    let m = s[i + 1];
                    if m == 0x00 || (MARKER_RST0..=0xD7).contains(&m) {
                        out.extend_from_slice(&s[i..i + 2]);
                        i += 2;
                        continue;
                    }
                    in_ecs = false;
                    continue;
                }
                out.push(s[i]);
                i += 1;
                continue;
            }
            if i + 1 < s.len() && s[i] == 0xFF {
                let m = s[i + 1];
                if m == MARKER_SOI || m == MARKER_EOI || m == 0xFF {
                    out.extend_from_slice(&s[i..i + 2]);
                    i += 2;
                    continue;
                }
                if i + 3 < s.len() {
                    let len = usize::from(u16::from_be_bytes([s[i + 2], s[i + 3]]));
                    if i + 2 + len <= s.len() {
                        if m == MARKER_DHT {
                            i += 2 + len;
                            continue;
                        }
                        out.extend_from_slice(&s[i..i + 2 + len]);
                        i += 2 + len;
                        if m == MARKER_SOS {
                            in_ecs = true;
                        }
                        continue;
                    }
                }
            }
            out.push(s[i]);
            i += 1;
        }
        let std_t = Tables::standard_8bit(75);
        let d0 = std_t.dc_huff[0].as_ref().unwrap();
        let d1 = std_t.dc_huff[1].as_ref().unwrap();
        let dht_dc0 = make_dht(0x00, d0.bits, &d0.values);
        let dht_dc1 = make_dht(0x01, d1.bits, &d1.values);
        let sof_out = out
            .windows(2)
            .position(|w| w == [0xFF, MARKER_SOF2])
            .unwrap();
        out.splice(sof_out..sof_out, [dht_dc0, dht_dc1].concat());
        out
    };
    assert!(decode_with_options(&j_prog_ac_only_dht, &strict_opts).is_err());

    // Lossless 8-bit 1x1 streaming `decode_with_tables` bad DHT (`decode.rs:2948`) & missing t1/t2 (`decode.rs:2959,2968`),
    // plus SOF3 invalid scan 1 & scan 2 SOS (`decode.rs:3745,3792`), plus SOF2 AC OOB slow/EOF (`decode.rs:4470`).
    let j_ll_8_rgb = encode_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Rgb).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    let ll_8_nodht = {
        let mut out = Vec::with_capacity(j_ll_8_rgb.len());
        let mut i = 0;
        while i < j_ll_8_rgb.len() {
            if i + 3 < j_ll_8_rgb.len() && j_ll_8_rgb[i] == 0xFF && j_ll_8_rgb[i + 1] == MARKER_DHT
            {
                let len = usize::from(u16::from_be_bytes([j_ll_8_rgb[i + 2], j_ll_8_rgb[i + 3]]));
                if i + 2 + len <= j_ll_8_rgb.len() {
                    i += 2 + len;
                    continue;
                }
            }
            out.push(j_ll_8_rgb[i]);
            i += 1;
        }
        out
    };
    assert!(decode_with_tables(&ll_8_nodht, &bad_dc_tbl, &DecodeOptions::default()).is_err());
    let mut ll_miss_t1 = j_ll_8_rgb.clone();
    if let Some(sp) = ll_miss_t1.windows(2).position(|w| w == [0xFF, MARKER_SOS]) {
        ll_miss_t1[sp + 8] = 0x30; // comp 1 references unpopulated DC table 3
        assert!(decode(&ll_miss_t1).is_err());
        let mut ll_miss_t2 = j_ll_8_rgb.clone();
        ll_miss_t2[sp + 10] = 0x30; // comp 2 references unpopulated DC table 3
        assert!(decode(&ll_miss_t2).is_err());
        let mut ll_bad_sos1 = j_ll_sub_0.clone();
        ll_bad_sos1[sos_ll_s0 + 4] = 9;
        assert!(decode(&ll_bad_sos1).is_err());
    }
    let mut ll_bad_sos2 = ll_1x1_2scan.clone();
    if let Some(sp2) = ll_bad_sos2
        .windows(2)
        .enumerate()
        .filter_map(|(idx, w)| {
            if w == [0xFF, MARKER_SOS] {
                Some(idx)
            } else {
                None
            }
        })
        .nth(1)
    {
        ll_bad_sos2[sp2 + 4] = 9;
        assert!(decode_with_options(&ll_bad_sos2, &DecodeOptions::default()).is_err());
    }
    let mut prog_ac_oob = j_prog_ac_only_dht.clone();
    if let Some(sp1) = prog_ac_oob
        .windows(2)
        .enumerate()
        .filter_map(|(idx, w)| {
            if w == [0xFF, MARKER_SOS] {
                Some(idx)
            } else {
                None
            }
        })
        .nth(1)
    {
        let ac_f5 = make_dht(
            0x10,
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[0xF5],
        );
        prog_ac_oob.splice(sp1..sp1, ac_f5);
        let se1 = sp1
            + 2
            + usize::from(u16::from_be_bytes([
                prog_ac_oob[sp1 + 2],
                prog_ac_oob[sp1 + 3],
            ]));
        prog_ac_oob.truncate(se1 + 1);
        prog_ac_oob.push(0x00);
        let _ = decode(&prog_ac_oob);
    }

    // Progressive AC refine strict EOF (`decode.rs:4501`), rebuild_huff_decoders errs (`decode.rs:442,2948,3230,3765,4017`),
    // `decode_raw_planar` trailing marker err (`decode.rs:724`), and `0xFF` padding before EOF (`huffman.rs:1186-1187`).
    if let Some(&sp_last) = sos_positions.last() {
        let send = sp_last
            + 2
            + usize::from(u16::from_be_bytes([
                j_prog_ri[sp_last + 2],
                j_prog_ri[sp_last + 3],
            ]));
        for off in (send + 1)..j_prog_ri.len().min(send + 120) {
            let _ = decode_with_options(&j_prog_ri[..off], &strict_opts);
        }
    }
    for &sp in &sos_positions {
        let send = sp + 2 + usize::from(u16::from_be_bytes([j_prog_ri[sp + 2], j_prog_ri[sp + 3]]));
        for off in (send + 1)..j_prog_ri.len().min(send + 20) {
            let _ = decode_with_options(&j_prog_ri[..off], &strict_opts);
        }
    }
    for cut in (send_ll16 + 1..j_ll_16_4c.len().saturating_sub(2)).step_by(4) {
        assert!(decode_with_options(&j_ll_16_4c[..cut], &strict_opts).is_err());
    }
    let j_no_dc_16 = strip_dht_kind(&j_dense_16, false);
    let ll_4c_no_dc = strip_dht_kind(&j_ll_16_4c, false);
    assert!(decode_with_tables(&j_no_dc_16, &bad_dc_tbl, &DecodeOptions::default()).is_err());
    assert!(decode_raw_planar(&j_no_dc_16, Some(&bad_dc_tbl), &DecodeOptions::default()).is_err());
    assert!(decode_with_tables(&ns1_no_dc, &bad_dc_tbl, &DecodeOptions::default()).is_err());
    assert!(decode_with_tables(&ll_4c_no_dc, &bad_dc_tbl, &DecodeOptions::default()).is_err());
    let mut j_raw_bad_trail = j_raw_com.clone();
    let eoi_rc = j_raw_bad_trail.len() - 2;
    j_raw_bad_trail.splice(eoi_rc..eoi_rc, [0xFF, MARKER_DHT, 0x00, 0x05, 0x00, 0x00]);
    assert!(decode_raw_planar(&j_raw_bad_trail, None, &DecodeOptions::default()).is_err());

    let mut bad_raw_sos = j_bad_dc.clone();
    bad_raw_sos[sos_bd + 4] = 9; // invalid Ns = 9
    assert!(decode_raw_planar(&bad_raw_sos, None, &DecodeOptions::default()).is_err());
    let mut bad_2nd_sos = j_prog_bad.clone();
    if let Some(sp2) = bad_2nd_sos[sos_pb + 2..]
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .map(|o| sos_pb + 2 + o)
    {
        bad_2nd_sos[sp2 + 4] = 9;
        assert!(decode(&bad_2nd_sos).is_err());
    }
    let mut bad_2nd_dht = j_prog_bad.clone();
    let eoi_p2 = bad_2nd_dht.len() - 2;
    bad_2nd_dht.splice(eoi_p2..eoi_p2, [0xFF, MARKER_DHT, 0x00, 0x05, 0x00, 0x00]);
    assert!(decode(&bad_2nd_dht).is_err());
    let mut bad_dht_advance = j_prog_bad.clone();
    let eoi_pa = bad_dht_advance.len() - 2;
    bad_dht_advance.splice(
        eoi_pa..eoi_pa,
        make_dht(
            0x00,
            [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[0, 1, 2],
        ),
    );
    assert!(decode(&bad_dht_advance).is_err());
    if let Some(rst_420) = j_ri_420.windows(2).position(|w| w == [0xFF, MARKER_RST0]) {
        let mut ff_trail = j_ri_420[..rst_420].to_vec();
        ff_trail.extend_from_slice(&[0x00; 10]);
        ff_trail.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
        assert!(decode(&ff_trail).unwrap().warnings > 0);
    }

    // Coverage completions: h==1 SOF3 row-0 EOF (1c/3c), 12-bit optimize_huffman 1..=7 predictors,
    // progressive small non-8x tail, encode_raw_mcu_u8 errors, raw-planar edge DC-only, empty DHT.
    for (nc, cs) in [(1usize, ColorSpace::Grayscale), (3, ColorSpace::Rgb)] {
        let pix = vec![100u8; 16 * nc];
        let mut j = encode_u8(
            &pix,
            &EncodeConfig::new(16, 1, cs).with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
        )
        .unwrap();
        let sp = j.windows(2).position(|w| w == [0xFF, MARKER_SOS]).unwrap();
        let slen = usize::from(u16::from_be_bytes([j[sp + 2], j[sp + 3]]));
        j.truncate(sp + 2 + slen + 1);
        assert!(decode(&j).unwrap().warnings > 0);
    }
    for psv in 1..=7u8 {
        for (nc, cs) in [(1usize, ColorSpace::Grayscale), (3, ColorSpace::Rgb)] {
            let pix: Vec<u16> = (0..8 * 8 * nc).map(|i| ((i * 37) & 0xFFF) as u16).collect();
            let enc = encode_u16(
                &pix,
                &EncodeConfig::new(8, 8, cs)
                    .with_precision(12)
                    .with_optimize_huffman(true)
                    .with_mode(EncodingMode::Lossless {
                        predictor: psv,
                        point_transform: 0,
                    }),
            )
            .unwrap();
            let dec = decode(&enc).unwrap();
            assert_eq!(dec.width, 8);
        }
    }
    let j_prog_17 = encode_u8(
        &gen_rgb_u8(17, 17),
        &EncodeConfig::new(17, 17, ColorSpace::YCbCr)
            .with_quality(100)
            .with_mode(EncodingMode::Progressive)
            .with_optimize_huffman(false),
    )
    .unwrap();
    assert_eq!(decode(&j_prog_17).unwrap().width, 17);
    assert!(
        encode_raw_mcu_u8(
            &[0u8; 6],
            &EncodeConfig::new(0, 0, ColorSpace::YCbCr),
            None,
            TablesMode::BOTH,
        )
        .is_err()
    );
    assert!(
        encode_raw_mcu_u8(
            &[255u8; 6],
            &EncodeConfig::new(2, 2, ColorSpace::YCbCr).with_precision(7),
            None,
            TablesMode::BOTH,
        )
        .is_err()
    );
    let y13 = vec![128u8; 13 * 13];
    let c13 = vec![128u8; 7 * 7];
    let raw_dc_edge = encode_raw_planar_u8(
        &[&y13, &c13, &c13],
        &EncodeConfig::new(13, 13, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    assert_eq!(
        decode_raw_planar(&raw_dc_edge, None, &DecodeOptions::default())
            .unwrap()
            .width,
        13
    );
    let mut empty_dht = j_ri_420.clone();
    let e_sos = empty_dht
        .windows(2)
        .position(|w| w == [0xFF, MARKER_SOS])
        .unwrap();
    empty_dht.splice(e_sos..e_sos, make_dht(0x03, [0; 16], &[]));
    let _ = decode(&empty_dht);

    let _ = j_bad_dc;
}

#[test]
fn round3_restart_pad_custom_quant_and_batch_edge_regressions() {
    // SAFE-S1T05-R3-002: mid-row restart intervals where mcus_x is not a multiple of 8
    // (`mcus_x_pad` must align to `(mcus_x + 7).next_multiple_of(8)` so restart splits
    // never overrun `strips[c]`) plus custom quantization tables > 1024.
    let restart_cases = [
        (112u32, 32u32, ColorSpace::YCbCr, Subsampling::S420, 8u16),
        (112, 48, ColorSpace::YCbCr, Subsampling::S420, 16),
        (56, 32, ColorSpace::YCbCr, Subsampling::S440, 8),
        (56, 16, ColorSpace::YCbCr, Subsampling::S444, 8),
        (56, 16, ColorSpace::Rgb, Subsampling::S444, 8),
        (112, 16, ColorSpace::YCbCr, Subsampling::S422, 8),
        (56, 16, ColorSpace::Grayscale, Subsampling::S444, 8),
    ];
    for &(w, h, cs, sub, ri) in &restart_cases {
        let src = if cs == ColorSpace::Grayscale {
            gen_gray_u8(w as usize, h as usize)
        } else {
            gen_rgb_u8(w as usize, h as usize)
        };
        for &opt in &[false, true] {
            for &mode in &[EncodingMode::Baseline, EncodingMode::Progressive] {
                let cfg = EncodeConfig::new(w, h, cs)
                    .with_subsampling(sub)
                    .with_mode(mode)
                    .with_restart_interval(ri)
                    .with_optimize_huffman(opt)
                    .with_quality(80);
                let jpg = encode_u8(&src, &cfg).unwrap();
                let dec = decode(&jpg).unwrap();
                assert_eq!((dec.width, dec.height), (w, h));
                let p = psnr_u8(&src, dec.samples.as_u8().unwrap());
                assert!(
                    p > 24.0,
                    "restart regression failed {w}x{h} {cs:?} {sub:?} ri={ri} opt={opt}: psnr={p:.2}"
                );
            }
        }
    }

    // Also test encode_raw_planar_u8 and encode_raw_mcu_u8 with mid-row ri=8 splits
    for &(w, h, sub) in &[
        (112u32, 32u32, Subsampling::S420),
        (56, 16, Subsampling::S444),
    ] {
        let wu = w as usize;
        let hu = h as usize;
        let rgb = gen_rgb_u8(wu, hu);
        let mut y_full = vec![0u8; wu * hu];
        let mut cb_full = vec![0u8; wu * hu];
        let mut cr_full = vec![0u8; wu * hu];
        rgb_to_ycbcr_planes_8(&rgb, &mut y_full, &mut cb_full, &mut cr_full).unwrap();
        let (cw, ch, hs, vs) = if sub == Subsampling::S420 {
            (wu / 2, hu / 2, 2u8, 2u8)
        } else {
            (wu, hu, 1u8, 1u8)
        };
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];
        for r in 0..ch {
            for c in 0..cw {
                let sx = c * usize::from(hs);
                let sy = r * usize::from(vs);
                cb[r * cw + c] = cb_full[sy * wu + sx];
                cr[r * cw + c] = cr_full[sy * wu + sx];
            }
        }
        let mcu = pack_planes_to_raw_mcu(&y_full, &cb, &cr, wu, hu, hs, vs).unwrap();
        for &opt in &[false, true] {
            let cfg = EncodeConfig::new(w, h, ColorSpace::YCbCr)
                .with_subsampling(sub)
                .with_restart_interval(8)
                .with_optimize_huffman(opt);
            let jpg_p =
                encode_raw_planar_u8(&[&y_full, &cb, &cr], &cfg, None, TablesMode::BOTH).unwrap();
            let dec_p = decode_raw_planar(&jpg_p, None, &DecodeOptions::default()).unwrap();
            assert_eq!(
                dec_p.planes[0],
                decode_raw_planar(
                    &encode_raw_mcu_u8(&mcu, &cfg, None, TablesMode::BOTH).unwrap(),
                    None,
                    &DecodeOptions::default()
                )
                .unwrap()
                .planes[0]
            );
            assert!(psnr_u8(&y_full, dec_p.planes[0].as_u8().unwrap()) > 25.0);
        }
    }

    // Custom quant > 1024 (fits_u32 / 16-bit DQT promotion to SOF1 with force_baseline=false)
    let mut big_qt0 = [2048u16; 64];
    let mut big_qt1 = [4096u16; 64];
    for i in 0..64 {
        big_qt0[i] = 1025 + (i as u16) * 23;
        big_qt1[i] = 2050 + (i as u16) * 41;
    }
    for &(w, h, cs, sub, ri) in &[
        (112u32, 32u32, ColorSpace::YCbCr, Subsampling::S420, 8u16),
        (56, 16, ColorSpace::YCbCr, Subsampling::S444, 8),
        (56, 16, ColorSpace::Grayscale, Subsampling::S444, 8),
    ] {
        let src = if cs == ColorSpace::Grayscale {
            gen_gray_u8(w as usize, h as usize)
        } else {
            gen_rgb_u8(w as usize, h as usize)
        };
        let mut cfg = EncodeConfig::new(w, h, cs)
            .with_subsampling(sub)
            .with_restart_interval(ri)
            .with_force_baseline(false);
        cfg.custom_quant_tables = Some([Some(big_qt0), Some(big_qt1), None, None]);
        let jpg = encode_u8(&src, &cfg).unwrap();
        let dec = decode(&jpg).unwrap();
        assert_eq!(dec.sof_kind, SofKind::ExtendedSequential);
        assert_eq!((dec.width, dec.height), (w, h));
    }

    // SAFE-S1T05-R3-003: `load_plane_batch_u8` when `n_cols == 0` (`px_base >= cw`), e.g.
    // 49x8 with `Custom([(3, 1), (1, 1), (1, 1), (1, 1)])` where cw = 17, mcus_x = 3,
    // and batch-of-8 block indices 3..8 start at px_base >= 24 >= cw.
    let sub_3_1 = Subsampling::Custom([(3, 1), (1, 1), (1, 1), (1, 1)]);
    for &(w, h) in &[(49u32, 8u32), (49, 16), (64, 8), (33, 8)] {
        let wu = w as usize;
        let hu = h as usize;
        let cmyk = gen_cmyk_u8(wu, hu);
        let cw_s = wu.div_ceil(3);
        let p0: Vec<u8> = (0..wu * hu).map(|k| fold_u8(k * 7 + 11)).collect();
        let p1: Vec<u8> = (0..cw_s * hu).map(|k| fold_u8(k * 13 + 31)).collect();
        let p2: Vec<u8> = (0..cw_s * hu).map(|k| fold_u8(k * 17 + 71)).collect();
        let p3: Vec<u8> = (0..cw_s * hu).map(|k| fold_u8(k * 19 + 111)).collect();
        let mcu_3c = pack_planes_to_raw_mcu(&p0, &p1, &p2, wu, hu, 3, 1).unwrap();

        for &opt in &[false, true] {
            for &mode in &[EncodingMode::Baseline, EncodingMode::Progressive] {
                let cfg4 = EncodeConfig::new(w, h, ColorSpace::Cmyk)
                    .with_subsampling(sub_3_1)
                    .with_mode(mode)
                    .with_optimize_huffman(opt)
                    .with_quality(90);
                let jpg4 =
                    encode_raw_planar_u8(&[&p0, &p1, &p2, &p3], &cfg4, None, TablesMode::BOTH)
                        .unwrap();
                let dec4 = decode_raw_planar(&jpg4, None, &DecodeOptions::default()).unwrap();
                assert!(psnr_u8(&p0, dec4.planes[0].as_u8().unwrap()) > 28.0);
                assert!(psnr_u8(&p1, dec4.planes[1].as_u8().unwrap()) > 28.0);

                let jpg_img4 = encode_u8(&cmyk, &cfg4).unwrap();
                let dec_img4 = decode(&jpg_img4).unwrap();
                assert_eq!((dec_img4.width, dec_img4.height), (w, h));

                let cfg3 = EncodeConfig::new(w, h, ColorSpace::YCbCr)
                    .with_subsampling(sub_3_1)
                    .with_mode(mode)
                    .with_optimize_huffman(opt)
                    .with_quality(90);
                let jpg_mcu = encode_raw_mcu_u8(&mcu_3c, &cfg3, None, TablesMode::BOTH).unwrap();
                let dec_mcu = decode_raw_planar(&jpg_mcu, None, &DecodeOptions::default()).unwrap();
                assert!(psnr_u8(&p0, dec_mcu.planes[0].as_u8().unwrap()) > 28.0);
                assert!(psnr_u8(&p1, dec_mcu.planes[1].as_u8().unwrap()) > 28.0);
            }
        }
    }

    // Non-8-multiple strip edge padding across S422, S440, S444, and subsampled odd SOF3 lossless.
    for &(w, h, sub) in &[
        (17u32, 9u32, Subsampling::S422),
        (17, 17, Subsampling::S440),
        (17, 3, Subsampling::S444),
    ] {
        let rgb = gen_rgb_u8(w as usize, h as usize);
        let cfg = EncodeConfig::new(w, h, ColorSpace::YCbCr)
            .with_subsampling(sub)
            .with_quality(85);
        let jpg = encode_u8(&rgb, &cfg).unwrap();
        let dec = decode(&jpg).unwrap();
        assert_eq!((dec.width, dec.height), (w, h));
        assert!(psnr_u8(&rgb, dec.samples.as_u8().unwrap()) > 28.0);
    }
    let cfg_lossless = EncodeConfig::new(5, 5, ColorSpace::Unknown(3))
        .with_subsampling(Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]))
        .with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        });
    let y_ll = vec![100u8; 25];
    let cb_ll = vec![120u8; 9];
    let cr_ll = vec![130u8; 9];
    let jpg_lossless = encode_raw_planar_u8(
        &[&y_ll, &cb_ll, &cr_ll],
        &cfg_lossless,
        None,
        TablesMode::BOTH,
    )
    .unwrap();
    let dec_lossless = decode_raw_planar(&jpg_lossless, None, &DecodeOptions::default()).unwrap();
    assert_eq!((dec_lossless.width, dec_lossless.height), (5, 5));
    assert_eq!(dec_lossless.planes[0].as_u8().unwrap(), &y_ll);

    // Aligned strip dimensions (`w == y_sw`, `cw == c_sw`, `valid_rows == strip_h`) for S422/S440/S444.
    for &(w, h, sub) in &[
        (128u32, 16u32, Subsampling::S422),
        (64, 16, Subsampling::S440),
        (64, 8, Subsampling::S444),
    ] {
        let rgb = gen_rgb_u8(w as usize, h as usize);
        let cfg = EncodeConfig::new(w, h, ColorSpace::YCbCr)
            .with_subsampling(sub)
            .with_quality(85);
        let jpg = encode_u8(&rgb, &cfg).unwrap();
        let dec = decode(&jpg).unwrap();
        assert_eq!((dec.width, dec.height), (w, h));
    }

    // Truncating directly at an expected RST0 marker with EOI (`0xFF 0xD9`) in permissive mode.
    for (cfg, px8, px16) in [
        (
            EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S420)
                .with_restart_interval(1),
            Some(gen_rgb_u8(32, 16)),
            None,
        ),
        (
            EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_subsampling(Subsampling::S422)
                .with_restart_interval(1),
            Some(gen_rgb_u8(32, 16)),
            None,
        ),
        (
            EncodeConfig::new(32, 16, ColorSpace::Rgb)
                .with_subsampling(Subsampling::S444)
                .with_restart_interval(1),
            Some(gen_rgb_u8(32, 16)),
            None,
        ),
        (
            EncodeConfig::new(32, 16, ColorSpace::Grayscale)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_restart_interval(1),
            None,
            Some(vec![2048u16; 32 * 16]),
        ),
        (
            EncodeConfig::new(32, 16, ColorSpace::YCbCr)
                .with_precision(12)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(Subsampling::S420)
                .with_restart_interval(1),
            None,
            Some(vec![2048u16; 32 * 16 * 3]),
        ),
    ] {
        let mut jpg = match (px8, px16) {
            (Some(b), _) => encode_u8(&b, &cfg).unwrap(),
            (_, Some(w)) => encode_u16(&w, &cfg).unwrap(),
            _ => unreachable!(),
        };
        let sos_pos = jpg.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        let rst_pos = sos_pos
            + 2
            + jpg[sos_pos + 2..]
                .windows(2)
                .position(|w| w == [0xFF, 0xD0])
                .unwrap();
        jpg[rst_pos + 1] = 0xD9;
        jpg.truncate(rst_pos + 2);
        let dec = decode_with_options(&jpg, &DecodeOptions::default()).unwrap();
        assert!(dec.warnings > 0);
    }

    // Aligned RGB 4:4:4 (`y_sw == w`, `valid_rows == strip_h`) + encoder validation error paths.
    let rgb64 = gen_rgb_u8(64, 8);
    let jpg_rgb64 = encode_u8(
        &rgb64,
        &EncodeConfig::new(64, 8, ColorSpace::Rgb).with_subsampling(Subsampling::S444),
    )
    .unwrap();
    assert_eq!(decode(&jpg_rgb64).unwrap().width, 64);

    let mut bad_qt_cfg = EncodeConfig::new(8, 8, ColorSpace::Grayscale);
    bad_qt_cfg.custom_quant_tables = Some([Some([0u16; 64]), None, None, None]);
    assert!(encode_tables_only(&bad_qt_cfg, TablesMode::BOTH).is_err());

    assert!(
        encode_with_tables_u8(
            &[],
            &EncodeConfig::new(0, 8, ColorSpace::Grayscale),
            None,
            TablesMode::BOTH
        )
        .is_err()
    );
    assert!(
        encode_with_tables_u16(
            &[],
            &EncodeConfig::new(0, 8, ColorSpace::Grayscale).with_precision(12),
            None,
            TablesMode::BOTH
        )
        .is_err()
    );
    assert!(
        encode_raw_mcu_u8(
            &[200u8; 6],
            &EncodeConfig::new(2, 2, ColorSpace::YCbCr)
                .with_precision(6)
                .with_subsampling(Subsampling::S420),
            None,
            TablesMode::BOTH
        )
        .is_err()
    );

    // Progressive encode with fixed tables + TablesMode::NONE (`optimize_huffman = false`).
    let prog_fixed = encode_with_tables_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_optimize_huffman(false),
        None,
        TablesMode::NONE,
    )
    .unwrap();
    assert!(!prog_fixed.is_empty());

    // SOF3 8x8 grayscale with ri=1 truncated at last-row RST7 vs mid-row RST0 in permissive mode.
    let mut sof3_rst = encode_u8(
        &gen_gray_u8(8, 8),
        &EncodeConfig::new(8, 8, ColorSpace::Grayscale)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            })
            .with_restart_interval(8),
    )
    .unwrap();
    let sof3_sos = sof3_rst.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let sof3_r0 = sof3_sos
        + 2
        + sof3_rst[sof3_sos + 2..]
            .windows(2)
            .position(|w| w == [0xFF, 0xD0])
            .unwrap();
    sof3_rst[sof3_r0 + 1] = 0xD9;
    sof3_rst.truncate(sof3_r0 + 2);
    assert!(
        decode_with_options(&sof3_rst, &DecodeOptions::default())
            .unwrap()
            .warnings
            > 0
    );

    // Fine-grained max_memory_bytes budget sweep across decoder limit guards.
    let s420 = encode_u8(
        &gen_rgb_u8(64, 32),
        &EncodeConfig::new(64, 32, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
    )
    .unwrap();
    let s444 = encode_u8(
        &gen_rgb_u8(64, 32),
        &EncodeConfig::new(64, 32, ColorSpace::YCbCr).with_subsampling(Subsampling::S444),
    )
    .unwrap();
    let gray = encode_u8(
        &gen_gray_u8(64, 32),
        &EncodeConfig::new(64, 32, ColorSpace::Grayscale),
    )
    .unwrap();
    let sof1_12 = encode_u16(
        &vec![2048u16; 64 * 32 * 3],
        &EncodeConfig::new(64, 32, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_subsampling(Subsampling::S420),
    )
    .unwrap();
    let prog = encode_u8(
        &gen_rgb_u8(64, 32),
        &EncodeConfig::new(64, 32, ColorSpace::YCbCr).with_mode(EncodingMode::Progressive),
    )
    .unwrap();
    let sof3 = encode_u8(
        &gen_rgb_u8(64, 32),
        &EncodeConfig::new(64, 32, ColorSpace::Rgb).with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        }),
    )
    .unwrap();
    for &limit in &[100usize, 1024, 3072, 6144, 10240, 16384, 32768] {
        let opts = DecodeOptions {
            max_memory_bytes: limit,
            ..DecodeOptions::default()
        };
        let _ = decode_with_options(&s420, &opts);
        let _ = decode_with_options(&s444, &opts);
        let _ = decode_with_options(&gray, &opts);
        let _ = decode_with_options(&sof1_12, &opts);
        let _ = decode_with_options(&prog, &opts);
        let _ = decode_with_options(&sof3, &opts);
        let _ = decode_raw_planar(&s420, None, &opts);
        let _ = jpeg_rs::decode_raw_mcu(&s420, None, &opts);
    }

    // Exercise box upsampling (`fancy_upsampling: false`) on 8-bit S420/S422/S440.
    let box_opts = DecodeOptions {
        fancy_upsampling: false,
        ..DecodeOptions::default()
    };
    assert_eq!(decode_with_options(&s420, &box_opts).unwrap().width, 64);

    // 5x5 Unknown(3) subsampled (2x2,1x1,1x1) SOF3 with injected DRI=7 (mid-last-row) truncated at EOF.
    let sub_22 = Subsampling::Custom([(2, 2), (1, 1), (1, 1), (1, 1)]);
    let cfg_ll22 = EncodeConfig::new(5, 5, ColorSpace::Unknown(3))
        .with_subsampling(sub_22)
        .with_mode(EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        });
    let y_22: Vec<u8> = (0..25).map(|i| (i * 11) as u8).collect();
    let c_22: Vec<u8> = (0..9).map(|i| (i * 23) as u8).collect();
    let mut full_ll22 =
        encode_raw_planar_u8(&[&y_22, &c_22, &c_22], &cfg_ll22, None, TablesMode::BOTH).unwrap();
    let sos_ll = full_ll22
        .windows(2)
        .position(|w| w == [0xFF, 0xDA])
        .unwrap();
    full_ll22.splice(sos_ll..sos_ll, [0xFF, 0xDD, 0x00, 0x04, 0x00, 0x07]);
    full_ll22.truncate(full_ll22.len() - 2);
    let dec_trunc = decode_raw_planar(&full_ll22, None, &DecodeOptions::default()).unwrap();
    assert!(dec_trunc.warnings > 0);

    // Mid-scan byte-by-byte truncation sweep in strict and permissive modes (covers BitReader/block EOF paths).
    let strict_opts = DecodeOptions {
        strict: true,
        ..DecodeOptions::default()
    };
    let s420_small = encode_u8(
        &gen_rgb_u8(32, 32),
        &EncodeConfig::new(32, 32, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
    )
    .unwrap();
    let gray_small = encode_u8(
        &gen_gray_u8(32, 32),
        &EncodeConfig::new(32, 32, ColorSpace::Grayscale),
    )
    .unwrap();
    for stream in [&s420_small, &gray_small] {
        let sos_off = stream.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        let data_start = sos_off
            + 2
            + usize::from(u16::from_be_bytes([
                stream[sos_off + 2],
                stream[sos_off + 3],
            ]));
        for extra in 1..20usize {
            let end = (data_start + extra).min(stream.len());
            let _ = decode_with_options(&stream[..end], &strict_opts);
            let _ = decode_with_options(&stream[..end], &DecodeOptions::default());
            let mut with_eoi = stream[..end].to_vec();
            with_eoi.extend_from_slice(&[0xFF, MARKER_EOI]);
            let _ = decode_with_options(&with_eoi, &strict_opts);
        }
    }

    // decode_header missing SOF, box upsampling on 12-bit SOF1 & 8-bit S440, and 16x1 SOF3 row-0 EOF.
    assert!(
        decode_header(
            &[0xFF, MARKER_SOI, 0xFF, MARKER_EOI],
            &DecodeOptions::default()
        )
        .is_err()
    );
    assert_eq!(decode_with_options(&sof1_12, &box_opts).unwrap().width, 64);
    let s440 = encode_u8(
        &gen_rgb_u8(64, 32),
        &EncodeConfig::new(64, 32, ColorSpace::YCbCr).with_subsampling(Subsampling::S440),
    )
    .unwrap();
    assert_eq!(decode_with_options(&s440, &box_opts).unwrap().width, 64);

    for (cs, px) in [
        (ColorSpace::Grayscale, vec![1234u16; 16]),
        (ColorSpace::Rgb, vec![1234u16; 16 * 3]),
        (ColorSpace::Cmyk, vec![1234u16; 16 * 4]),
    ] {
        let stream = encode_u16(
            &px,
            &EncodeConfig::new(16, 1, cs)
                .with_precision(12)
                .with_mode(EncodingMode::Lossless {
                    predictor: 1,
                    point_transform: 0,
                }),
        )
        .unwrap();
        let sos_off = stream.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        let data_start = sos_off
            + 2
            + usize::from(u16::from_be_bytes([
                stream[sos_off + 2],
                stream[sos_off + 3],
            ]));
        let dec = decode_with_options(
            &stream[..(data_start + 1).min(stream.len())],
            &DecodeOptions::default(),
        )
        .unwrap();
        assert!(dec.warnings > 0);
    }
}

#[test]
fn exhaustive_round3_cov_and_limits_sweep() {
    let strict_opts = DecodeOptions {
        strict: true,
        strict_restart: true,
        ..DecodeOptions::default()
    };

    // 1. Full byte-by-byte truncation sweep (raw, +EOI, +RST0) across small 8-bit/12-bit/prog/lossless streams.
    let s420 = encode_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
    )
    .unwrap();
    let gray = encode_u8(
        &gen_gray_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Grayscale),
    )
    .unwrap();
    let prog = encode_u8(
        &gen_rgb_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_mode(EncodingMode::Progressive)
            .with_optimize_huffman(true),
    )
    .unwrap();
    let rgb12: Vec<u16> = gen_rgb_u8(16, 16)
        .into_iter()
        .map(|v| u16::from(v) << 4 | (u16::from(v) & 0xF))
        .collect();
    let sof1_12 = encode_u16(
        &rgb12,
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_subsampling(Subsampling::S420),
    )
    .unwrap();
    let sof3_12 = encode_u16(
        &rgb12,
        &EncodeConfig::new(16, 16, ColorSpace::Rgb)
            .with_precision(12)
            .with_mode(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            }),
    )
    .unwrap();

    for stream in [&s420, &gray, &prog, &sof1_12, &sof3_12] {
        let sos_off = stream.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        let data_start = sos_off
            + 2
            + usize::from(u16::from_be_bytes([
                stream[sos_off + 2],
                stream[sos_off + 3],
            ]));
        for end in data_start..=stream.len() {
            let _ = decode_with_options(&stream[..end], &strict_opts);
            let _ = decode_with_options(&stream[..end], &DecodeOptions::default());
            let mut with_eoi = stream[..end].to_vec();
            with_eoi.extend_from_slice(&[0xFF, 0xD9]);
            let _ = decode_with_options(&with_eoi, &strict_opts);
            let mut with_rst = stream[..end].to_vec();
            with_rst.extend_from_slice(&[0xFF, 0xD0]);
            let _ = decode_with_options(&with_rst, &strict_opts);
        }
    }

    // 2. Non-RST marker (EOI / COM) at restart boundary across 8-bit, 12-bit, and raw planar.
    let s420_ri = encode_u8(
        &gen_rgb_u8(32, 16),
        &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
            .with_subsampling(Subsampling::S420)
            .with_restart_interval(1),
    )
    .unwrap();
    let sof1_ri = encode_u16(
        &gen_rgb_u8(32, 16)
            .into_iter()
            .map(|v| u16::from(v) << 4)
            .collect::<Vec<_>>(),
        &EncodeConfig::new(32, 16, ColorSpace::YCbCr)
            .with_precision(12)
            .with_mode(EncodingMode::ExtendedSequential)
            .with_subsampling(Subsampling::S420)
            .with_restart_interval(1),
    )
    .unwrap();
    for base in [&s420_ri, &sof1_ri] {
        if let Some(pos) = base.windows(2).position(|w| w == [0xFF, 0xD0]) {
            let mut flipped_eoi = base.clone();
            flipped_eoi[pos + 1] = 0xD9;
            assert!(decode_with_options(&flipped_eoi, &DecodeOptions::default()).is_ok());
            assert!(decode_with_options(&flipped_eoi, &strict_opts).is_err());
            let mut flipped_com = base.clone();
            flipped_com[pos + 1] = 0xFE;
            let _ = decode_with_options(&flipped_com, &DecodeOptions::default());
            if base.len() == s420_ri.len() {
                let _ = decode_raw_planar(&flipped_eoi, None, &DecodeOptions::default());
            }
        }
    }

    // 3. Tight max_memory_bytes / max_width / max_height / max_pixels sweeps across SOF0/SOF1/SOF2/SOF3/raw.
    let cmyk_stream = encode_u8(
        &gen_cmyk_u8(16, 16),
        &EncodeConfig::new(16, 16, ColorSpace::Cmyk),
    )
    .unwrap();
    for stream in [&s420, &gray, &prog, &sof1_12, &sof3_12, &cmyk_stream] {
        for mem in [1usize, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
            let opts = DecodeOptions {
                max_memory_bytes: mem,
                ..DecodeOptions::default()
            };
            let _ = decode_with_options(stream, &opts);
            let _ = decode_raw_planar(stream, None, &opts);
            let _ = decode_raw_mcu(stream, None, &opts);
        }
        assert!(
            decode_with_options(
                stream,
                &DecodeOptions {
                    max_width: 8,
                    ..DecodeOptions::default()
                }
            )
            .is_err()
        );
        assert!(
            decode_with_options(
                stream,
                &DecodeOptions {
                    max_height: 8,
                    ..DecodeOptions::default()
                }
            )
            .is_err()
        );
        assert!(
            decode_with_options(
                stream,
                &DecodeOptions {
                    max_pixels: 16,
                    ..DecodeOptions::default()
                }
            )
            .is_err()
        );
    }
    let _ = decode_raw_mcu(&sof1_12, None, &DecodeOptions::default());
    let _ = decode_raw_planar(&sof1_12, None, &DecodeOptions::default());
    assert!(decode(&s420).is_ok());

    // 4. Deep 16-bit Huffman DHT injection across SOF0, SOF2, and SOF3.
    let mut deep_dht = Vec::new();
    // DC0 (0x00) and DC1 (0x01): valid 8-bit categories 0..=11, with `00` -> cat 0 and 16-bit codes -> cat 10/11.
    for tc_th in [0x00u8, 0x01u8] {
        let bits: [u8; 16] = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2];
        let vals: Vec<u8> = (0u8..12u8).collect();
        let len = (2 + 1 + 16 + vals.len()) as u16;
        deep_dht.extend_from_slice(&[0xFF, 0xC4]);
        deep_dht.extend_from_slice(&len.to_be_bytes());
        deep_dht.push(tc_th);
        deep_dht.extend_from_slice(&bits);
        deep_dht.extend_from_slice(&vals);
    }
    // AC0 (0x10) and AC1 (0x11): 162 valid symbols, 148 of them at bit length 16 (first 16-bit code is cat=10).
    for tc_th in [0x10u8, 0x11u8] {
        let bits: [u8; 16] = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 148];
        let mut vals = vec![0x00u8, 0xF0u8];
        let mut rest = Vec::new();
        for r in 0u8..16u8 {
            for c in 1u8..=10u8 {
                let sym = (r << 4) | c;
                if sym == 0x0A {
                    continue;
                }
                rest.push(sym);
            }
        }
        vals.extend_from_slice(&rest[..12]);
        vals.push(0x0A);
        vals.extend_from_slice(&rest[12..]);
        let len = (2 + 1 + 16 + vals.len()) as u16;
        deep_dht.extend_from_slice(&[0xFF, 0xC4]);
        deep_dht.extend_from_slice(&len.to_be_bytes());
        deep_dht.push(tc_th);
        deep_dht.extend_from_slice(&bits);
        deep_dht.extend_from_slice(&vals);
    }
    for base_stream in [&gray, &prog, &sof3_12] {
        let sos_pos = base_stream
            .windows(2)
            .position(|w| w == [0xFF, 0xDA])
            .unwrap();
        let hdr_len = usize::from(u16::from_be_bytes([
            base_stream[sos_pos + 2],
            base_stream[sos_pos + 3],
        ]));
        for payload in [
            // `0x1F` starts with `00` (DC=0) then `011111` + `0xFF00` -> 16-bit code, followed by invalid `111...`.
            &[
                0x1F, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFE, 0x80, 0x7F, 0xFF, 0x00,
            ][..],
            // >=27 bits in fast loop (`DC 0` + `16-bit 0x0A` leaving <10 extra bits at EOF).
            &[0x1F, 0xFF, 0x00, 0xFE][..],
            // `0x7F 0xFE` hits 16-bit code in `decode_huff_slow` right at EOF/marker.
            &[0x7F, 0xFE, 0x80][..],
            // `0xFF 0x00` hits `1111...` invalid 16-bit code right away in `decode_huff_slow` / `decode_huff_long_regs`.
            &[0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0x7F, 0xFF, 0x00][..],
        ] {
            let mut deep_stream = Vec::new();
            deep_stream.extend_from_slice(&base_stream[..sos_pos]);
            deep_stream.extend_from_slice(&deep_dht);
            deep_stream.extend_from_slice(&base_stream[sos_pos..sos_pos + 2 + hdr_len]);
            let scan_off = deep_stream.len();
            deep_stream.extend_from_slice(payload);
            for end in scan_off..=deep_stream.len() {
                let _ = decode_with_options(&deep_stream[..end], &strict_opts);
                let _ = decode_with_options(&deep_stream[..end], &DecodeOptions::default());
                let mut with_eoi = deep_stream[..end].to_vec();
                with_eoi.extend_from_slice(&[0xFF, 0xD9]);
                let _ = decode_with_options(&with_eoi, &strict_opts);
                let _ = decode_with_options(&with_eoi, &DecodeOptions::default());
            }
            deep_stream.extend_from_slice(&[0xFF, 0xD9]);
            let _ = decode_with_options(&deep_stream, &DecodeOptions::default());
        }
    }

    // 5. Large skewed grayscale optimize_huffman encode (Baseline & Progressive) + narrow 8-bit SOF1/Custom.
    let mut skewed = vec![128u8; 256 * 16];
    let n = skewed.len();
    for i in 0..512usize {
        skewed[i * 7 % n] = ((i * 73) & 0xFF) as u8;
    }
    let _ = encode_u8(
        &skewed,
        &EncodeConfig::new(256, 16, ColorSpace::Grayscale)
            .with_quality(95)
            .with_optimize_huffman(true),
    )
    .unwrap();
    let _ = encode_u8(
        &skewed,
        &EncodeConfig::new(256, 16, ColorSpace::Grayscale)
            .with_quality(95)
            .with_mode(EncodingMode::Progressive)
            .with_optimize_huffman(true),
    )
    .unwrap();

    for w in 1..=9u32 {
        let s = encode_u8(
            &gen_rgb_u8(w as usize, 9),
            &EncodeConfig::new(w, 9, ColorSpace::YCbCr)
                .with_mode(EncodingMode::ExtendedSequential)
                .with_subsampling(Subsampling::Custom([(1, 1), (4, 1), (1, 2), (1, 1)])),
        )
        .unwrap();
        assert_eq!(decode(&s).unwrap().width, w);
    }
}
