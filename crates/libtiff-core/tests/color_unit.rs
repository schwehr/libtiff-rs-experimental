// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit and integration test suite for `tiff-color`, targeting full branch,
//! region, line, and function coverage across `cielab`, `ycbcr`, `palette`, and `rgba`.

#![allow(clippy::cast_possible_truncation, clippy::cast_lossless)]

use libtiff_core::color::cielab::{
    CIELAB_TABLE_RANGE, CieLabToRgb, D50_WHITE, D65_WHITE, ItuLabDecode, LabEncoding, TiffDisplay,
    white_point_xy_to_xyz,
};
use libtiff_core::color::palette::{ColorMap, PaletteKind, PaletteTable, PaletteWarning};
use libtiff_core::color::ycbcr::{
    YCbCrConfig, YCbCrPositioning, YCbCrSubsampling, YCbCrToRgb, YCbCrUpsampleMode,
};
use libtiff_core::common::{
    ByteOrder, FillOrder, Photometric, PlanarConfig, Result, SampleFormat, TiffError,
};
use libtiff_core::rgba::{
    AlphaPolicy, ExtraSample, Orientation, PixelSink, RasterSource, RgbaImageHeader,
    abgr_to_rgba_bytes, bitdepth_16_to_8, cmyk_to_rgb, pack_abgr, read_rgba_image_oriented,
    read_rgba_image_with_sink, read_rgba_strip, read_rgba_tile, read_rgba_tile_clipped,
    rgba_image_ok, transform_orientation, ua_to_aa, unpack_abgr,
};
use std::collections::HashMap;
use tiff_simd::SimdLevel;

struct MemRaster {
    header: RgbaImageHeader,
    strips: HashMap<u32, Result<Vec<u8>>>,
    tiles: HashMap<u32, Result<Vec<u8>>>,
}

impl MemRaster {
    fn new_striped(header: RgbaImageHeader, strips: Vec<Vec<u8>>) -> Self {
        let mut map = HashMap::new();
        for (i, s) in strips.into_iter().enumerate() {
            map.insert(i as u32, Ok(s));
        }
        Self {
            header,
            strips: map,
            tiles: HashMap::new(),
        }
    }

    fn new_tiled(header: RgbaImageHeader, tiles: Vec<Vec<u8>>) -> Self {
        let mut map = HashMap::new();
        for (i, t) in tiles.into_iter().enumerate() {
            map.insert(i as u32, Ok(t));
        }
        Self {
            header,
            strips: HashMap::new(),
            tiles: map,
        }
    }
}

impl RasterSource for MemRaster {
    fn header(&self) -> &RgbaImageHeader {
        &self.header
    }

    fn read_decoded_strip(&mut self, strip_idx: u32) -> Result<Vec<u8>> {
        self.strips
            .get(&strip_idx)
            .cloned()
            .unwrap_or_else(|| Err(TiffError::OutOfBounds(format!("missing strip {strip_idx}"))))
    }

    fn read_decoded_tile(&mut self, tile_idx: u32) -> Result<Vec<u8>> {
        self.tiles
            .get(&tile_idx)
            .cloned()
            .unwrap_or_else(|| Err(TiffError::OutOfBounds(format!("missing tile {tile_idx}"))))
    }
}

#[test]
fn test_cielab_init_and_encodings() {
    assert_eq!(
        LabEncoding::from_photometric(Photometric::CieLab),
        Ok(LabEncoding::CieLab)
    );
    assert_eq!(
        LabEncoding::from_photometric(Photometric::IccLab),
        Ok(LabEncoding::IccLab)
    );
    assert_eq!(
        LabEncoding::from_photometric(Photometric::ItuLab),
        Ok(LabEncoding::ItuLab)
    );
    assert!(LabEncoding::from_photometric(Photometric::Rgb).is_err());

    let disp = TiffDisplay::default();
    assert_eq!(disp, TiffDisplay::srgb());

    let itu_dec = ItuLabDecode::default();
    assert!((itu_dec.l_max - 100.0).abs() < 1e-6);

    let wp = white_point_xy_to_xyz(0.3127, 0.3290).unwrap();
    assert!((wp[0] - 95.0456).abs() < 0.05);
    assert!((wp[1] - 100.0).abs() < 1e-4);
    assert!(white_point_xy_to_xyz(0.3, 0.0).is_err());
    assert!(white_point_xy_to_xyz(-0.1, 0.3).is_err());
    assert!(white_point_xy_to_xyz(0.7, 0.5).is_err());
    assert!(white_point_xy_to_xyz(f32::NAN, 0.3).is_err());

    let d50 = CieLabToRgb::srgb_d50();
    let d65 = CieLabToRgb::srgb_d65();
    assert_eq!(d50.range(), CIELAB_TABLE_RANGE);
    assert_eq!(
        d50.ref_white().map(f32::to_bits),
        D50_WHITE.map(f32::to_bits)
    );
    assert_eq!(
        d65.ref_white().map(f32::to_bits),
        D65_WHITE.map(f32::to_bits)
    );
    assert_eq!(d65.display(), &disp);
    assert!((d50.steps()[0] - 0.066).abs() < 1e-5);
    assert_eq!(d50.yr2r()[0].to_bits(), 0);
    assert!((d50.yg2g()[CIELAB_TABLE_RANGE] - 255.0).abs() < 1e-5);
    assert!((d50.yb2b()[CIELAB_TABLE_RANGE] - 255.0).abs() < 1e-5);

    // Invalid init configs
    assert!(CieLabToRgb::init(&disp, [0.0, 100.0, 100.0]).is_err());
    assert!(CieLabToRgb::init(&disp, [f32::NAN, 100.0, 100.0]).is_err());
    let mut bad_disp = disp;
    bad_disp.d_gamma_r = 0.0;
    assert!(CieLabToRgb::init(&bad_disp, D65_WHITE).is_err());
    bad_disp = disp;
    bad_disp.d_y0g = 100.0;
    assert!(CieLabToRgb::init(&bad_disp, D65_WHITE).is_err());
    bad_disp = disp;
    bad_disp.d_ycb = f32::INFINITY;
    assert!(CieLabToRgb::init(&bad_disp, D65_WHITE).is_err());

    // Boundary XYZ values (NaN, -inf, +inf, zero-Vrw clamp)
    assert_eq!(d65.xyz_to_rgb(f32::NAN, 50.0, 50.0), [0, 0, 0]);
    assert_eq!(d65.xyz_to_rgb(1000.0, 1000.0, 1000.0), [255, 255, 255]);
    let mut zero_vrw = disp;
    zero_vrw.d_vrwr = 0;
    let zero_lab = CieLabToRgb::init(&zero_vrw, D65_WHITE).unwrap();
    assert_eq!(zero_lab.xyz_to_rgb(50.0, 50.0, 50.0)[0], 0);

    // Exercise low and high branches of L*, a*, b*
    let low_xyz = d65.cielab_to_xyz(10, -128, 127);
    let _ = d65.xyz_to_rgb8(low_xyz[0], low_xyz[1], low_xyz[2]);
    let high_xyz = d65.cielab_to_xyz(255, 127, -128);
    let _ = d65.xyz_to_rgb8(high_xyz[0], high_xyz[1], high_xyz[2]);

    // 8-bit and 16-bit CieLab, IccLab, ItuLab (with and without Decode)
    let rgb_cie_8 = d50.lab_u8_to_rgb8(LabEncoding::CieLab, 255, 0, 0, None);
    let rgb_icc_8 = d50.lab_u8_to_rgb8(LabEncoding::IccLab, 255, 128, 128, None);
    assert_eq!(rgb_cie_8, rgb_icc_8);

    let rgb_itu_8 = d50.lab_u8_to_rgb8(LabEncoding::ItuLab, 255, 128, 96, None);
    let rgb_itu_8_dec = d50.lab_u8_to_rgb8(LabEncoding::ItuLab, 255, 128, 98, Some(&itu_dec));
    assert!(rgb_itu_8[0] > 240);
    assert!(rgb_itu_8_dec[0] > 240);

    let rgb_cie_16 = d50.lab_u16_to_rgb8(LabEncoding::CieLab, 65535, 0, 0, None);
    let rgb_icc_16 = d50.lab_u16_to_rgb8(LabEncoding::IccLab, 65535, 32768, 32768, None);
    assert_eq!(rgb_cie_16, rgb_icc_16);
    let rgb_itu_16 = d50.lab_u16_to_rgb8(LabEncoding::ItuLab, 65535, 32768, 24576, None);
    let rgb_itu_16_dec =
        d50.lab_u16_to_rgb8(LabEncoding::ItuLab, 65535, 32768, 24576, Some(&itu_dec));
    assert!(rgb_itu_16[0] > 240);
    assert!(rgb_itu_16_dec[0] > 240);
}

#[test]
fn test_ycbcr_subsampling_positioning_and_simd() {
    for (h, v) in [
        (1, 1),
        (1, 2),
        (1, 4),
        (2, 1),
        (2, 2),
        (2, 4),
        (4, 1),
        (4, 2),
        (4, 4),
    ] {
        let sub = YCbCrSubsampling::from_factors(h, v).unwrap();
        assert_eq!(sub.factors(), (usize::from(h), usize::from(v)));
    }
    assert!(YCbCrSubsampling::from_factors(3, 2).is_err());
    assert_eq!(
        YCbCrPositioning::from_u16(1),
        Ok(YCbCrPositioning::Centered)
    );
    assert_eq!(YCbCrPositioning::from_u16(2), Ok(YCbCrPositioning::Cosited));
    assert!(YCbCrPositioning::from_u16(3).is_err());

    let cfg_def = YCbCrConfig::default();
    assert_eq!(cfg_def, YCbCrConfig::bt601_default());

    let conv = YCbCrToRgb::bt601_default();
    assert_eq!(conv.table().y_tab().len(), 256);
    assert_eq!(
        conv.pixel_to_abgr(235, 128, 128),
        pack_abgr(235, 235, 235, 255)
    );

    // Error paths on 1x1
    assert!(
        conv.convert_1x1_to_abgr(&[1, 2], &mut [], SimdLevel::Scalar)
            .is_err()
    );
    assert!(
        conv.convert_1x1_to_abgr(&[1, 2, 3], &mut [0; 2], SimdLevel::Scalar)
            .is_err()
    );
    assert!(
        conv.convert_1x1_to_rgba_bytes(&[1, 2], &mut [], SimdLevel::Scalar)
            .is_err()
    );

    // Exercise all 6 subsampling ratios x Nearest/Bilinear x Centered/Cosited x Scalar/Avx2/Sse41
    for &sub in &YCbCrSubsampling::ALL {
        let (sh, sv) = sub.factors();
        let w = 5usize;
        let h = 5usize;
        let mb_cols = w.div_ceil(sh);
        let mb_rows = h.div_ceil(sv);
        let mut src = Vec::new();
        for idx in 0..(mb_cols * mb_rows) {
            for k in 0..(sh * sv) {
                src.push(((idx * 17 + k * 9 + 30) & 0xFF) as u8);
            }
            src.push(110);
            src.push(150);
        }
        // For H1V1, src needs w*h*3 bytes; above loop already pushed mb_cols*mb_rows*3 = 5*5*3!
        let mut out_scalar = vec![0u32; w * h];
        let mut out_avx2 = vec![0u32; w * h];
        for &mode in &[YCbCrUpsampleMode::Nearest, YCbCrUpsampleMode::Bilinear] {
            for &pos in &[YCbCrPositioning::Centered, YCbCrPositioning::Cosited] {
                let mut cfg = YCbCrConfig::bt601_default();
                cfg.subsampling = sub;
                cfg.positioning = pos;
                cfg.upsample_mode = mode;
                conv.convert_contig_block(&src, w, h, &cfg, SimdLevel::Scalar, &mut out_scalar)
                    .unwrap();
                conv.convert_contig_block(&src, w, h, &cfg, SimdLevel::Avx2, &mut out_avx2)
                    .unwrap();
                assert_eq!(out_scalar, out_avx2);
            }
        }
    }

    // Separate planes + alpha (None, Unspecified, Associated, Unassociated) + Nearest/Bilinear
    let y_plane = vec![128u8; 25];
    let cb_plane = vec![100u8; 9]; // 5x5 with 2x2 -> 3x3
    let cr_plane = vec![160u8; 9];
    let alpha = vec![128u8; 25];
    let mut sep_out = vec![0u32; 25];
    for &mode in &[YCbCrUpsampleMode::Nearest, YCbCrUpsampleMode::Bilinear] {
        let mut cfg = YCbCrConfig::bt601_default();
        cfg.upsample_mode = mode;
        for a_opt in [
            None,
            Some((alpha.as_slice(), ExtraSample::Unspecified)),
            Some((alpha.as_slice(), ExtraSample::AssociatedAlpha)),
            Some((alpha.as_slice(), ExtraSample::UnassociatedAlpha)),
        ] {
            conv.convert_separate_planes(
                &y_plane,
                &cb_plane,
                &cr_plane,
                a_opt,
                5,
                5,
                &cfg,
                SimdLevel::Scalar,
                &mut sep_out,
            )
            .unwrap();
        }
    }

    // Zero-pixel and truncation/overflow error paths
    let cfg = YCbCrConfig::bt601_default();
    assert!(
        conv.convert_contig_block(&[], 0, 0, &cfg, SimdLevel::Scalar, &mut [])
            .is_ok()
    );
    assert!(
        conv.convert_contig_block(&[], 2, 2, &cfg, SimdLevel::Scalar, &mut [0; 3])
            .is_err()
    );
    assert!(
        conv.convert_contig_block(&[0; 2], 2, 2, &cfg, SimdLevel::Scalar, &mut [0; 4])
            .is_err()
    );
    let mut cfg1x1 = cfg;
    cfg1x1.subsampling = YCbCrSubsampling::H1V1;
    assert!(
        conv.convert_contig_block(&[0; 5], 2, 1, &cfg1x1, SimdLevel::Scalar, &mut [0; 2])
            .is_err()
    );

    assert!(
        conv.convert_separate_planes(&[], &[], &[], None, 0, 0, &cfg, SimdLevel::Scalar, &mut [])
            .is_ok()
    );
    assert!(
        conv.convert_separate_planes(
            &y_plane,
            &cb_plane,
            &cr_plane,
            None,
            5,
            5,
            &cfg,
            SimdLevel::Scalar,
            &mut [0; 10]
        )
        .is_err()
    );
    assert!(
        conv.convert_separate_planes(
            &[0; 2],
            &cb_plane,
            &cr_plane,
            None,
            5,
            5,
            &cfg,
            SimdLevel::Scalar,
            &mut sep_out
        )
        .is_err()
    );
    assert!(
        conv.convert_separate_planes(
            &y_plane,
            &cb_plane,
            &cr_plane,
            Some((&[0; 2], ExtraSample::AssociatedAlpha)),
            5,
            5,
            &cfg,
            SimdLevel::Scalar,
            &mut sep_out
        )
        .is_err()
    );
    assert!(
        conv.convert_separate_planes(
            &y_plane,
            &[0; 2],
            &cr_plane,
            None,
            5,
            5,
            &cfg,
            SimdLevel::Scalar,
            &mut sep_out
        )
        .is_err()
    );
}

#[test]
fn test_palette_variants_and_errors() {
    // 16-bit vs 8-bit scaled warning
    let r16 = vec![0x0000, 0xFFFF];
    let g16 = vec![0x1000, 0x8000];
    let b16 = vec![0x2000, 0x4000];
    let cm16 = ColorMap::from_channels(&r16, &g16, &b16, 1).unwrap();
    let pt16 = PaletteTable::from_colormap(&cm16, 1).unwrap();
    assert_eq!(pt16.kind(), PaletteKind::SixteenBit);
    assert_eq!(pt16.warning(), None);
    assert_eq!(pt16.entries().len(), 2);
    assert_eq!(pt16.lookup(99), pt16.lookup(1));

    let tag_8bit = [10u16, 200, 30, 100, 50, 250];
    let cm8 = ColorMap::from_tag_slice(&tag_8bit, 1).unwrap();
    let pt8 = PaletteTable::from_colormap(&cm8, 1).unwrap();
    assert_eq!(pt8.kind(), PaletteKind::EightBitScaled);
    assert_eq!(pt8.warning(), Some(PaletteWarning::AssumedEightBitColormap));
    assert_eq!(pt8.lookup(0), pack_abgr(10, 30, 50, 255));
    assert_eq!(pt8.lookup(1), pack_abgr(200, 100, 250, 255));

    // Error paths on ColorMap and PaletteTable
    assert!(ColorMap::from_channels(&[0], &[0, 0], &[0, 0], 1).is_err());
    assert!(ColorMap::from_channels(&[0, 0], &[0, 0], &[0, 0], 3).is_err());
    assert!(ColorMap::from_tag_slice(&[0; 5], 1).is_err());
    let bad_cm = ColorMap {
        red: vec![0; 1],
        green: vec![0; 2],
        blue: vec![0; 2],
    };
    assert!(PaletteTable::from_colormap(&bad_cm, 1).is_err());

    // Unpack row across 1, 2, 4, 8, 16-bit, Contig & Separate, alpha, Lsb2Msb, truncation
    let mut out = vec![0u32; 4];
    pt8.unpack_row(
        &[],
        0,
        1,
        None,
        PlanarConfig::Contig,
        FillOrder::Msb2Lsb,
        ByteOrder::Little,
        &mut out,
    )
    .unwrap();
    assert!(
        pt8.unpack_row(
            &[0],
            5,
            1,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out
        )
        .is_err()
    );

    // 1-bit Lsb2Msb
    pt8.unpack_row(
        &[0b0000_0010],
        4,
        1,
        None,
        PlanarConfig::Contig,
        FillOrder::Lsb2Msb,
        ByteOrder::Little,
        &mut out,
    )
    .unwrap();
    assert_eq!(out[1], pt8.lookup(1));
    assert!(
        pt8.unpack_row(
            &[],
            4,
            1,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out
        )
        .is_err()
    );

    // 4-bit palette + alpha interleaved
    let cm4 = ColorMap::from_channels(&[0; 16], &[0; 16], &[255 << 8; 16], 4).unwrap();
    let pt4 = PaletteTable::from_colormap(&cm4, 4).unwrap();
    pt4.unpack_row(
        &[0x1F, 0x28, 0x30],
        3,
        2,
        Some(ExtraSample::UnassociatedAlpha),
        PlanarConfig::Contig,
        FillOrder::Msb2Lsb,
        ByteOrder::Little,
        &mut out,
    )
    .unwrap();
    assert_eq!(unpack_abgr(out[0]), [0, 0, 255, 255]);
    assert_eq!(unpack_abgr(out[2]), [0, 0, 0, 0]);
    assert!(
        pt4.unpack_row(
            &[0x1F],
            3,
            2,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out
        )
        .is_err()
    );

    // 8-bit palette with & without alpha, Contig & Separate
    let cm8_full =
        ColorMap::from_channels(&[100 << 8; 256], &[200 << 8; 256], &[50 << 8; 256], 8).unwrap();
    let pt8_full = PaletteTable::from_colormap(&cm8_full, 8).unwrap();
    pt8_full
        .unpack_row(
            &[0, 128, 1, 255],
            2,
            2,
            Some(ExtraSample::UnassociatedAlpha),
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out,
        )
        .unwrap();
    assert_eq!(unpack_abgr(out[0]), [50, 100, 25, 128]);
    pt8_full
        .unpack_row(
            &[0, 1],
            2,
            1,
            None,
            PlanarConfig::Separate,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out,
        )
        .unwrap();
    assert_eq!(unpack_abgr(out[0]), [100, 200, 50, 255]);
    assert!(
        pt8_full
            .unpack_row(
                &[0],
                2,
                1,
                None,
                PlanarConfig::Contig,
                FillOrder::Msb2Lsb,
                ByteOrder::Little,
                &mut out
            )
            .is_err()
    );
    assert!(
        pt8_full
            .unpack_row(
                &[0],
                2,
                1,
                None,
                PlanarConfig::Separate,
                FillOrder::Msb2Lsb,
                ByteOrder::Little,
                &mut out
            )
            .is_err()
    );

    // 16-bit palette Contig (with alpha) & Separate
    let mut r16_full = vec![0u16; 65536];
    let g16_full = vec![0x8000u16; 65536];
    let b16_full = vec![0x4000u16; 65536];
    r16_full[5] = 0xC800;
    let cm16_full = ColorMap::from_channels(&r16_full, &g16_full, &b16_full, 16).unwrap();
    let pt16_full = PaletteTable::from_colormap(&cm16_full, 16).unwrap();
    let mut row16 = Vec::new();
    row16.extend_from_slice(&5u16.to_be_bytes());
    row16.extend_from_slice(&0x8000u16.to_be_bytes());
    pt16_full
        .unpack_row(
            &row16,
            1,
            2,
            Some(ExtraSample::AssociatedAlpha),
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Big,
            &mut out,
        )
        .unwrap();
    assert_eq!(unpack_abgr(out[0]), [200, 128, 64, 128]);
    pt16_full
        .unpack_row(
            &5u16.to_le_bytes(),
            1,
            1,
            None,
            PlanarConfig::Separate,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out,
        )
        .unwrap();
    assert_eq!(unpack_abgr(out[0]), [200, 128, 64, 255]);
    assert!(
        pt16_full
            .unpack_row(
                &[0],
                1,
                1,
                None,
                PlanarConfig::Contig,
                FillOrder::Msb2Lsb,
                ByteOrder::Little,
                &mut out
            )
            .is_err()
    );
    assert!(
        pt16_full
            .unpack_row(
                &[0],
                1,
                1,
                None,
                PlanarConfig::Separate,
                FillOrder::Msb2Lsb,
                ByteOrder::Little,
                &mut out
            )
            .is_err()
    );
    pt4.unpack_row(
        &[0x12],
        2,
        1,
        None,
        PlanarConfig::Separate,
        FillOrder::Msb2Lsb,
        ByteOrder::Little,
        &mut out,
    )
    .unwrap();
}

#[test]
fn test_orientations_and_pixel_helpers() {
    assert_eq!(ExtraSample::from_u16(0), Ok(ExtraSample::Unspecified));
    assert_eq!(ExtraSample::from_u16(1), Ok(ExtraSample::AssociatedAlpha));
    assert_eq!(ExtraSample::from_u16(2), Ok(ExtraSample::UnassociatedAlpha));
    assert!(ExtraSample::from_u16(3).is_err());

    for raw in 1..=8u16 {
        let o = Orientation::from_u16(raw).unwrap();
        assert_eq!(o as u16, raw);
    }
    assert!(Orientation::from_u16(0).is_err());
    assert!(Orientation::from_u16(9).is_err());

    // Verify all 8x8=64 orientation transitions preserve pixel bijection & dimensions
    let src: Vec<u32> = (1..=6).collect();
    for &src_o in &Orientation::ALL {
        for &dst_o in &Orientation::ALL {
            let (dw, dh, out) = transform_orientation(&src, 3, 2, src_o, dst_o).unwrap();
            let (back_w, back_h, back) = transform_orientation(&out, dw, dh, dst_o, src_o).unwrap();
            assert_eq!((back_w, back_h, back), (3, 2, src.clone()));
        }
    }
    // 0x0 and mismatch checks
    assert_eq!(
        transform_orientation(&[], 0, 0, Orientation::TopLeft, Orientation::RightTop).unwrap(),
        (0, 0, vec![])
    );
    assert!(transform_orientation(&[1], 2, 2, Orientation::TopLeft, Orientation::TopLeft).is_err());

    let p = pack_abgr(10, 20, 30, 40);
    assert_eq!(unpack_abgr(p), [10, 20, 30, 40]);
    assert_eq!(abgr_to_rgba_bytes(&[p]), vec![10, 20, 30, 40]);
    assert_eq!(ua_to_aa(200, 128), 100);
    assert_eq!(bitdepth_16_to_8(0xABCD), 0xAB);
    assert_eq!(bitdepth_16_to_8(4836), 19);
    assert_eq!(cmyk_to_rgb(10, 20, 30, 40), [206, 198, 189]);
}

#[test]
fn test_rgba_all_photometrics_bitdepths_strips_tiles_and_errors() {
    // 1. Header validation checks (rgba_image_ok)
    let mut bad = RgbaImageHeader::new_rgb(0, 2, 3);
    assert!(rgba_image_ok(&bad).is_err());
    bad = RgbaImageHeader::new_rgb(2, 2, 3);
    bad.is_tiled = true;
    assert!(rgba_image_ok(&bad).is_err());
    bad = RgbaImageHeader::new_rgb(2, 2, 3);
    bad.sample_format = SampleFormat::Void;
    assert!(rgba_image_ok(&bad).is_ok()); // S1-T20-CONF-R2-004: Void treated as Uint
    bad.sample_format = SampleFormat::ComplexInt;
    assert!(rgba_image_ok(&bad).is_err());
    bad = RgbaImageHeader::new_rgb(2, 2, 2);
    assert!(rgba_image_ok(&bad).is_err());
    bad.bits_per_sample = 4;
    bad.samples_per_pixel = 3;
    assert!(rgba_image_ok(&bad).is_err());
    bad.bits_per_sample = 32;
    bad.sample_format = SampleFormat::IeeeFp;
    bad.bits_per_sample = 16;
    assert!(rgba_image_ok(&bad).is_err());
    bad.bits_per_sample = 16;
    bad.sample_format = SampleFormat::IeeeFp;
    bad.photometric = Photometric::MinIsBlack;
    bad.samples_per_pixel = 1;
    assert!(rgba_image_ok(&bad).is_err());
    bad.bits_per_sample = 12;
    bad.sample_format = SampleFormat::Uint;
    assert!(rgba_image_ok(&bad).is_err());
    bad.photometric = Photometric::Palette;
    bad.bits_per_sample = 3;
    assert!(rgba_image_ok(&bad).is_err());
    bad.bits_per_sample = 8;
    assert!(rgba_image_ok(&bad).is_err()); // missing colormap
    bad.photometric = Photometric::Separated;
    bad.samples_per_pixel = 3;
    assert!(rgba_image_ok(&bad).is_err());
    bad.samples_per_pixel = 4;
    bad.bits_per_sample = 16;
    bad.sample_format = SampleFormat::IeeeFp;
    assert!(rgba_image_ok(&bad).is_err());
    bad.photometric = Photometric::YCbCr;
    bad.bits_per_sample = 16;
    bad.sample_format = SampleFormat::Uint;
    assert!(rgba_image_ok(&bad).is_err());
    bad.photometric = Photometric::CieLab;
    bad.bits_per_sample = 4;
    assert!(rgba_image_ok(&bad).is_err());
    bad.photometric = Photometric::LogL;
    bad.bits_per_sample = 16;
    assert!(rgba_image_ok(&bad).is_err());
    bad.photometric = Photometric::LogLuv;
    bad.bits_per_sample = 16;
    assert!(rgba_image_ok(&bad).is_err());
    bad.photometric = Photometric::Mask;
    bad.bits_per_sample = 1;
    assert!(rgba_image_ok(&bad).is_err());
    bad.photometric = Photometric::Cfa;
    assert!(rgba_image_ok(&bad).is_err());

    // 2. Grayscale 1/2/4/8/16/32/f32 (MinIsWhite, MinIsBlack), Contig & Separate, spp 1 & 2
    for &(photo, bps, fmt, ref data) in &[
        (
            Photometric::MinIsBlack,
            1u16,
            SampleFormat::Uint,
            vec![0b1010_0000u8, 0b0101_0000],
        ),
        (
            Photometric::MinIsWhite,
            2,
            SampleFormat::Uint,
            vec![0b1100_0000, 0b0110_0000],
        ),
        (
            Photometric::MinIsBlack,
            4,
            SampleFormat::Uint,
            vec![0xF0, 0x5A],
        ),
        (
            Photometric::MinIsBlack,
            8,
            SampleFormat::Int,
            vec![0x80, 0x7F, 0x00, 0xFF],
        ),
        (
            Photometric::MinIsWhite,
            16,
            SampleFormat::Uint,
            vec![0, 0, 0, 255, 0, 128, 255, 255],
        ),
        (
            Photometric::MinIsBlack,
            32,
            SampleFormat::Uint,
            [0u32, 0x4000_0000, 0x8000_0000, u32::MAX]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        (
            Photometric::MinIsWhite,
            32,
            SampleFormat::Int,
            [i32::MIN, 0, 0x4000_0000, i32::MAX]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        (
            Photometric::MinIsBlack,
            32,
            SampleFormat::IeeeFp,
            [0.0f32, 0.5, 1.0, f32::NAN]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
    ] {
        let mut h = RgbaImageHeader::new_rgb(2, 2, 1);
        h.photometric = photo;
        h.bits_per_sample = bps;
        h.sample_format = fmt;
        h.byte_order = ByteOrder::Little;
        h.rows_per_strip = 0; // test rows_per_strip == 0 fallback
        let mut src = MemRaster::new_striped(h, vec![data.clone()]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img.pixels.len(), 4);
        assert_eq!(img.to_rgba_bytes().len(), 16);
    }

    // Sub-byte Gray with spp=2 Contig is rejected; 8/16/32-bit Gray with spp=2 + Separate
    {
        let mut h4 = RgbaImageHeader::new_rgb(2, 1, 2);
        h4.photometric = Photometric::MinIsBlack;
        h4.bits_per_sample = 4;
        h4.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        assert!(rgba_image_ok(&h4).is_err());
    }
    for bps in [8u16, 16, 32] {
        let mut h = RgbaImageHeader::new_rgb(2, 1, 2);
        h.photometric = Photometric::MinIsBlack;
        h.bits_per_sample = bps;
        h.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        h.byte_order = ByteOrder::Big;
        let contig_data = match bps {
            8 => vec![200, 128, 100, 64],
            16 => [0xC800u16, 0x8000, 0x6400, 0x4000]
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect(),
            _ => [0xC800_0000u32, 0x8000_0000, 0x6400_0000, 0x4000_0000]
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect(),
        };
        let mut src = MemRaster::new_striped(h.clone(), vec![contig_data]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            unpack_abgr(img.pixels[0])[3],
            if bps == 8 { 128 } else { 255 }
        );

        h.planar_config = PlanarConfig::Separate;
        h.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let (p0, p1) = match bps {
            8 => (vec![200, 100], vec![128, 64]),
            16 => (
                [0xC800u16, 0x6400]
                    .iter()
                    .flat_map(|v| v.to_be_bytes())
                    .collect(),
                [0x8000u16, 0x4000]
                    .iter()
                    .flat_map(|v| v.to_be_bytes())
                    .collect(),
            ),
            _ => (
                [0xC800_0000u32, 0x6400_0000]
                    .iter()
                    .flat_map(|v| v.to_be_bytes())
                    .collect(),
                [0x8000_0000u32, 0x4000_0000]
                    .iter()
                    .flat_map(|v| v.to_be_bytes())
                    .collect(),
            ),
        };
        let mut src_sep = MemRaster::new_striped(h, vec![p0, p1]);
        let img_sep = read_rgba_image_oriented(&mut src_sep, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            unpack_abgr(img_sep.pixels[0])[0],
            if bps == 16 {
                bitdepth_16_to_8(0xC800)
            } else {
                200
            }
        );
        assert_eq!(unpack_abgr(img_sep.pixels[0])[3], 128);
    }

    // 3. RGB 8/16/32/f32 Contig & Separate + StrictSpec vs DefaultLibTiff alpha
    for &policy in &[AlphaPolicy::DefaultLibTiff, AlphaPolicy::StrictSpec] {
        let mut h = RgbaImageHeader::new_rgb(1, 1, 4);
        h.alpha_policy = policy;
        h.extra_samples = vec![ExtraSample::Unspecified];
        let mut src = MemRaster::new_striped(h, vec![vec![10, 20, 30, 128]]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        let expected_a = if policy == AlphaPolicy::DefaultLibTiff {
            128
        } else {
            255
        };
        assert_eq!(unpack_abgr(img.pixels[0]), [10, 20, 30, expected_a]);
    }

    {
        let mut hdr = RgbaImageHeader::new_rgb(2, 1, 4);
        hdr.bits_per_sample = 32;
        hdr.sample_format = SampleFormat::IeeeFp;
        hdr.byte_order = ByteOrder::Little;
        hdr.planar_config = PlanarConfig::Separate;
        hdr.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let red_p = [1.0f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let green_p = [0.5f32, 0.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let blue_p = [0.0f32, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let alpha_p = [0.5f32, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut src = MemRaster::new_striped(hdr, vec![red_p, green_p, blue_p, alpha_p]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img.pixels[0])[3], 128);
    }

    // 4. CMYK 8-bit Contig spp=5 (ignores alpha per tif_getimage.c) & Separate spp=4 / rejected spp=5
    {
        let mut h = RgbaImageHeader::new_rgb(1, 1, 5);
        h.photometric = Photometric::Separated;
        h.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let mut src = MemRaster::new_striped(h.clone(), vec![vec![10, 20, 30, 40, 200]]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img.pixels[0]), [206, 198, 189, 255]);

        h.planar_config = PlanarConfig::Separate;
        assert!(rgba_image_ok(&h).is_err());

        h.samples_per_pixel = 4;
        h.extra_samples.clear();
        let mut src_sep = MemRaster::new_striped(h, vec![vec![10], vec![20], vec![30], vec![40]]);
        let img_sep = read_rgba_image_oriented(&mut src_sep, Orientation::TopLeft, true).unwrap();
        assert_eq!(img_sep.pixels, img.pixels);
    }

    // 5. Palette (Contig spp=2 + Separate spp=2 rejected), CIELab, ICCLab, ITULab, LogL, LogLuv
    {
        let cm = ColorMap::from_channels(&[200, 100], &[150, 50], &[50, 250], 1).unwrap();
        let mut h = RgbaImageHeader::new_rgb(2, 1, 2);
        h.photometric = Photometric::Palette;
        h.bits_per_sample = 8;
        let cm8 = ColorMap::from_channels(&[200; 256], &[150; 256], &[50; 256], 8).unwrap();
        let _ = cm;
        h.color_map = Some(cm8);
        h.planar_config = PlanarConfig::Separate;
        h.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let mut src_sep = MemRaster::new_striped(h.clone(), vec![vec![0, 1], vec![128, 64]]);
        assert!(read_rgba_image_oriented(&mut src_sep, Orientation::TopLeft, true).is_err());

        h.planar_config = PlanarConfig::Contig;
        let mut src = MemRaster::new_striped(h, vec![vec![0, 128, 1, 64]]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            img.palette_warning,
            Some(PaletteWarning::AssumedEightBitColormap)
        );
        assert_eq!(unpack_abgr(img.pixels[0]), [200, 150, 50, 255]);
    }

    for &photo in &[
        Photometric::CieLab,
        Photometric::IccLab,
        Photometric::ItuLab,
    ] {
        for &bps in &[8u16, 16] {
            for &planar in &[PlanarConfig::Contig, PlanarConfig::Separate] {
                let mut h = RgbaImageHeader::new_rgb(2, 1, 3);
                h.photometric = photo;
                h.bits_per_sample = bps;
                h.planar_config = planar;
                h.white_point = Some([0.3127, 0.3290]);
                let strips = match (bps, planar) {
                    (8, PlanarConfig::Contig) => vec![vec![128, 128, 128, 255, 128, 128]],
                    (8, PlanarConfig::Separate) => {
                        vec![vec![128, 255], vec![128, 128], vec![128, 128]]
                    }
                    (16, PlanarConfig::Contig) => vec![
                        [32768u16, 32768, 32768, 65535, 32768, 32768]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    ],
                    _ => vec![
                        [32768u16, 65535]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                        [32768u16, 32768]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                        [32768u16, 32768]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    ],
                };
                let mut src = MemRaster::new_striped(h, strips);
                let res = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true);
                if planar == PlanarConfig::Separate {
                    assert!(res.is_err());
                } else {
                    assert_eq!(res.unwrap().pixels.len(), 2);
                }
            }
        }
    }

    // LogL & LogLuv (8-bit and 32-bit float, Contig & Separate)
    {
        let mut hl8 = RgbaImageHeader::new_rgb(2, 1, 1);
        hl8.photometric = Photometric::LogL;
        let mut src = MemRaster::new_striped(hl8, vec![vec![10, 200]]);
        assert_eq!(
            read_rgba_image_oriented(&mut src, Orientation::TopLeft, true)
                .unwrap()
                .pixels[0],
            pack_abgr(10, 10, 10, 255)
        );

        let mut hl32 = RgbaImageHeader::new_rgb(1, 1, 1);
        hl32.photometric = Photometric::LogL;
        hl32.bits_per_sample = 32;
        hl32.sample_format = SampleFormat::IeeeFp;
        let mut src32 = MemRaster::new_striped(hl32, vec![1.0f32.to_le_bytes().to_vec()]);
        assert_eq!(
            unpack_abgr(
                read_rgba_image_oriented(&mut src32, Orientation::TopLeft, true)
                    .unwrap()
                    .pixels[0]
            )[0],
            255
        );

        let mut huv8 = RgbaImageHeader::new_rgb(1, 1, 3);
        huv8.photometric = Photometric::LogLuv;
        huv8.planar_config = PlanarConfig::Separate;
        let mut src_uv8 = MemRaster::new_striped(huv8, vec![vec![11], vec![22], vec![33]]);
        assert_eq!(
            read_rgba_image_oriented(&mut src_uv8, Orientation::TopLeft, true)
                .unwrap()
                .pixels[0],
            pack_abgr(11, 22, 33, 255)
        );

        let mut huv32 = RgbaImageHeader::new_rgb(1, 1, 3);
        huv32.photometric = Photometric::LogLuv;
        huv32.bits_per_sample = 32;
        huv32.sample_format = SampleFormat::IeeeFp;
        let contig_xyz: Vec<u8> = [0.96425f32, 1.0, 0.82468]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut src_c = MemRaster::new_striped(huv32.clone(), vec![contig_xyz]);
        assert!(
            unpack_abgr(
                read_rgba_image_oriented(&mut src_c, Orientation::TopLeft, true)
                    .unwrap()
                    .pixels[0]
            )[0] > 240
        );

        huv32.planar_config = PlanarConfig::Separate;
        let mut src_s = MemRaster::new_striped(
            huv32,
            vec![
                0.96425f32.to_le_bytes().to_vec(),
                1.0f32.to_le_bytes().to_vec(),
                0.82468f32.to_le_bytes().to_vec(),
            ],
        );
        assert!(
            unpack_abgr(
                read_rgba_image_oriented(&mut src_s, Orientation::TopLeft, true)
                    .unwrap()
                    .pixels[0]
            )[0] > 240
        );
    }

    // 6. Tiled YCbCr + Separate Tiled RGB + read_rgba_strip + read_rgba_tile + stop_on_err
    {
        let mut hy = RgbaImageHeader::new_rgb(5, 3, 3);
        hy.photometric = Photometric::YCbCr;
        hy.is_tiled = true;
        hy.tile_width = 4;
        hy.tile_length = 4;
        hy.ycbcr.subsampling = YCbCrSubsampling::H2V2;
        // 2 tiles across x 1 tile down; each tile is 4x4 = 2x2 macroblocks * 6 bytes = 24 bytes
        let t0 = vec![128u8; 24];
        let t1 = vec![200u8; 24];
        let mut src = MemRaster::new_tiled(hy, vec![t0, t1]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!((img.width, img.height), (5, 3));

        let single_tile_clipped =
            read_rgba_tile_clipped(&mut src, 4, 0, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            (single_tile_clipped.width, single_tile_clipped.height),
            (1, 3)
        );
        let single_tile_padded =
            read_rgba_tile(&mut src, 4, 0, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            (single_tile_padded.width, single_tile_padded.height),
            (4, 4)
        );
    }

    // Separate tiled YCbCr & stop_on_err handling on strips and tiles
    {
        let mut h = RgbaImageHeader::new_rgb(3, 3, 3);
        h.photometric = Photometric::YCbCr;
        h.planar_config = PlanarConfig::Separate;
        h.is_tiled = true;
        h.tile_width = 2;
        h.tile_length = 2;
        h.ycbcr.subsampling = YCbCrSubsampling::H1V1;
        // 2x2=4 tiles per plane -> 12 tiles total; omit tile 11 to test stop_on_err
        let tiles: Vec<Vec<u8>> = (0..11).map(|_| vec![128u8; 4]).collect();
        let mut src = MemRaster::new_tiled(h, tiles);
        assert!(read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).is_err());
        let partial = read_rgba_image_oriented(&mut src, Orientation::TopLeft, false).unwrap();
        assert_eq!(partial.read_errors.len(), 1);
        assert!(read_rgba_tile(&mut src, 2, 2, Orientation::TopLeft, true).is_err());
        let partial_t = read_rgba_tile(&mut src, 2, 2, Orientation::TopLeft, false).unwrap();
        assert_eq!(partial_t.read_errors.len(), 1);
        assert!(read_rgba_tile(&mut src, 99, 0, Orientation::TopLeft, true).is_err());
        assert!(read_rgba_strip(&mut src, 0, Orientation::TopLeft, true).is_err());
    }

    {
        let mut h = RgbaImageHeader::new_rgb(2, 3, 3);
        h.rows_per_strip = 2;
        h.planar_config = PlanarConfig::Separate;
        // 2 strips per plane -> 6 strips total, provide only 5
        let strips: Vec<Vec<u8>> = (0..5).map(|_| vec![50u8; 4]).collect();
        let mut src = MemRaster::new_striped(h, strips);
        assert!(read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).is_err());
        let partial = read_rgba_image_oriented(&mut src, Orientation::TopLeft, false).unwrap();
        assert_eq!(partial.read_errors.len(), 1);
        let s0 = read_rgba_strip(&mut src, 0, Orientation::TopLeft, true).unwrap();
        assert_eq!((s0.width, s0.height), (2, 2));
        assert!(read_rgba_strip(&mut src, 2, Orientation::TopLeft, true).is_err());
        let s1 = read_rgba_strip(&mut src, 2, Orientation::TopLeft, false).unwrap();
        assert_eq!(s1.read_errors.len(), 1);
        assert!(read_rgba_strip(&mut src, 99, Orientation::TopLeft, true).is_err());
        assert!(read_rgba_tile(&mut src, 0, 0, Orientation::TopLeft, true).is_err());
    }

    // Custom PixelSink + truncated contig/separate strip checks
    let mut h_sink = RgbaImageHeader::new_rgb(2, 2, 3);
    h_sink.rows_per_strip = 1;
    {
        struct CountSink(usize);
        impl PixelSink for CountSink {
            fn put_block(
                &mut self,
                _x0: usize,
                _y0: usize,
                block_w: usize,
                block_h: usize,
                abgr_block: &[u32],
            ) -> Result<()> {
                assert_eq!(abgr_block.len(), block_w * block_h);
                self.0 += abgr_block.len();
                Ok(())
            }
        }
        let mut src_ok = MemRaster::new_striped(h_sink.clone(), vec![vec![1; 6], vec![2; 6]]);
        let mut csink = CountSink(0);
        let _ = read_rgba_image_with_sink(&mut src_ok, &mut csink, true).unwrap();
        assert_eq!(csink.0, 4);
    }

    let mut src_short = MemRaster::new_striped(h_sink.clone(), vec![vec![1; 2]]);
    assert!(read_rgba_image_oriented(&mut src_short, Orientation::TopLeft, true).is_err());

    h_sink.planar_config = PlanarConfig::Separate;
    let mut src_sep_short =
        MemRaster::new_striped(h_sink, vec![vec![1; 2], vec![1; 1], vec![1; 2]]);
    assert!(read_rgba_image_oriented(&mut src_sep_short, Orientation::TopLeft, true).is_err());

    // Additional coverage for edge paths across ycbcr, palette, orientation, and rgba
    assert_eq!(
        transform_orientation(&[], 0, 0, Orientation::RightTop, Orientation::TopLeft).unwrap(),
        (0, 0, vec![])
    );

    // YCbCr Separate H1V1 Bilinear (hits sh == 1 in interpolate_chroma_to_interleaved)
    let ycbcr_conv = YCbCrToRgb::bt601_default();
    let mut ycbcr_cfg = YCbCrConfig::bt601_default();
    ycbcr_cfg.subsampling = YCbCrSubsampling::H1V1;
    ycbcr_cfg.upsample_mode = YCbCrUpsampleMode::Bilinear;
    let mut y_sep_out = vec![0u32; 4];
    ycbcr_conv
        .convert_separate_planes(
            &[100, 110, 120, 130],
            &[128; 4],
            &[128; 4],
            None,
            2,
            2,
            &ycbcr_cfg,
            SimdLevel::Scalar,
            &mut y_sep_out,
        )
        .unwrap();

    // Palette 16-bit spp=1, 4-bit spp=2 with alpha_kind=None, 1-bit width=3 (break on x>=width)
    let mut out3 = vec![0u32; 3];
    let cm1_8 = ColorMap::from_channels(&[10, 200], &[20, 210], &[30, 220], 1).unwrap();
    let pt1_8 = PaletteTable::from_colormap(&cm1_8, 1).unwrap();
    pt1_8
        .unpack_row(
            &[0b1010_0000],
            3,
            1,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out3,
        )
        .unwrap();
    assert!(
        pt1_8
            .unpack_row(
                &[],
                3,
                1,
                None,
                PlanarConfig::Separate,
                FillOrder::Msb2Lsb,
                ByteOrder::Little,
                &mut out3
            )
            .is_err()
    );
    let cm4_a = ColorMap::from_channels(&[10 << 8; 16], &[20 << 8; 16], &[30 << 8; 16], 4).unwrap();
    let pt4_a = PaletteTable::from_colormap(&cm4_a, 4).unwrap();
    pt4_a
        .unpack_row(
            &[0x1F, 0x28],
            2,
            2,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out3,
        )
        .unwrap();
    let mut r16_p = vec![0u16; 65536];
    let g16_p = vec![0x8000u16; 65536];
    let b16_p = vec![0x4000u16; 65536];
    r16_p[2] = 0xAA00;
    let cm16_p = ColorMap::from_channels(&r16_p, &g16_p, &b16_p, 16).unwrap();
    let pt16_p = PaletteTable::from_colormap(&cm16_p, 16).unwrap();
    pt16_p
        .unpack_row(
            &2u16.to_le_bytes(),
            1,
            1,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out3,
        )
        .unwrap();

    // Separate YCbCr with alpha, Separate Gray (None & UnassociatedAlpha), Separate RGB (Associated & Unassociated),
    // Separate CMYK (no alpha), Separate LogL, Contig LogLuv 8-bit, Contig RGB/CMYK 16-bit Int & 32-bit, Contig read_rgba_strip
    {
        let mut h = RgbaImageHeader::new_rgb(2, 1, 4);
        h.photometric = Photometric::YCbCr;
        h.planar_config = PlanarConfig::Separate;
        h.ycbcr.subsampling = YCbCrSubsampling::H1V1;
        h.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let mut src = MemRaster::new_striped(
            h,
            vec![
                vec![128, 200],
                vec![128, 128],
                vec![128, 128],
                vec![100, 200],
            ],
        );
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img.pixels[0])[3], 100);
    }
    {
        let mut h = RgbaImageHeader::new_rgb(3, 1, 1);
        h.photometric = Photometric::MinIsBlack;
        h.bits_per_sample = 1;
        h.planar_config = PlanarConfig::Separate;
        let mut src = MemRaster::new_striped(h, vec![vec![0b1010_0000]]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img.pixels[2]), [255, 255, 255, 255]);

        let mut ha = RgbaImageHeader::new_rgb(1, 1, 2);
        ha.photometric = Photometric::MinIsBlack;
        ha.planar_config = PlanarConfig::Separate;
        ha.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let mut src_a = MemRaster::new_striped(ha, vec![vec![200], vec![128]]);
        let img_a = read_rgba_image_oriented(&mut src_a, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img_a.pixels[0]), [100, 100, 100, 128]);
    }
    {
        let mut h = RgbaImageHeader::new_rgb(1, 1, 4);
        h.planar_config = PlanarConfig::Separate;
        h.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let mut src = MemRaster::new_striped(h, vec![vec![10], vec![20], vec![30], vec![40]]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img.pixels[0]), [10, 20, 30, 40]);

        let mut hc = RgbaImageHeader::new_rgb(1, 1, 4);
        hc.photometric = Photometric::Separated;
        hc.planar_config = PlanarConfig::Separate;
        let mut src_c = MemRaster::new_striped(hc, vec![vec![0], vec![0], vec![0], vec![0]]);
        assert_eq!(
            unpack_abgr(
                read_rgba_image_oriented(&mut src_c, Orientation::TopLeft, true)
                    .unwrap()
                    .pixels[0]
            ),
            [255, 255, 255, 255]
        );
    }
    {
        let mut hl = RgbaImageHeader::new_rgb(1, 1, 1);
        hl.photometric = Photometric::LogL;
        hl.planar_config = PlanarConfig::Separate;
        let mut src_l = MemRaster::new_striped(hl, vec![vec![77]]);
        assert_eq!(
            unpack_abgr(
                read_rgba_image_oriented(&mut src_l, Orientation::TopLeft, true)
                    .unwrap()
                    .pixels[0]
            ),
            [77, 77, 77, 255]
        );

        let mut huv = RgbaImageHeader::new_rgb(1, 1, 3);
        huv.photometric = Photometric::LogLuv;
        let mut src_uv = MemRaster::new_striped(huv, vec![vec![11, 22, 33]]);
        assert_eq!(
            unpack_abgr(
                read_rgba_image_oriented(&mut src_uv, Orientation::TopLeft, true)
                    .unwrap()
                    .pixels[0]
            ),
            [11, 22, 33, 255]
        );
    }
    {
        let mut h16 = RgbaImageHeader::new_rgb(1, 1, 3);
        h16.bits_per_sample = 16;
        h16.sample_format = SampleFormat::Int;
        h16.byte_order = ByteOrder::Little;
        let bytes16: Vec<u8> = [0i16, i16::MAX, i16::MIN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut src16 = MemRaster::new_striped(h16, vec![bytes16]);
        let img16 = read_rgba_image_oriented(&mut src16, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img16.pixels[0]), [0, 127, 128, 255]);

        let mut h32 = RgbaImageHeader::new_rgb(1, 1, 4);
        h32.photometric = Photometric::Separated;
        h32.bits_per_sample = 32;
        h32.byte_order = ByteOrder::Little;
        let bytes32: Vec<u8> = [0u32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut src32 = MemRaster::new_striped(h32, vec![bytes32]);
        assert!(
            read_rgba_image_oriented(&mut src32, Orientation::TopLeft, true).is_err(),
            "non-8-bit Separated/CMYK must be rejected to match TIFFRGBAImageOK"
        );

        let mut h32_rgb = RgbaImageHeader::new_rgb(1, 1, 3);
        h32_rgb.bits_per_sample = 32;
        h32_rgb.byte_order = ByteOrder::Little;
        let bytes32_rgb: Vec<u8> = [0u32, u32::MAX, 0u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut src32_rgb = MemRaster::new_striped(h32_rgb, vec![bytes32_rgb]);
        let img32_rgb =
            read_rgba_image_oriented(&mut src32_rgb, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(img32_rgb.pixels[0]), [0, 255, 0, 255]);
    }
    {
        let mut h_strip = RgbaImageHeader::new_rgb(2, 2, 3);
        h_strip.rows_per_strip = 0;
        let mut src_s = MemRaster::new_striped(h_strip, vec![vec![9; 12]]);
        let s = read_rgba_strip(&mut src_s, 0, Orientation::TopLeft, true).unwrap();
        assert_eq!(s.pixels.len(), 4);
        assert!(read_rgba_strip(&mut src_s, 1, Orientation::TopLeft, true).is_err());

        let mut h_tile_err = RgbaImageHeader::new_rgb(2, 2, 3);
        h_tile_err.is_tiled = true;
        h_tile_err.tile_width = 2;
        h_tile_err.tile_length = 2;
        let mut src_t = MemRaster::new_tiled(h_tile_err, vec![]);
        assert!(read_rgba_image_oriented(&mut src_t, Orientation::TopLeft, true).is_err());
        let partial_t = read_rgba_image_oriented(&mut src_t, Orientation::TopLeft, false).unwrap();
        assert_eq!(partial_t.read_errors.len(), 1);
    }
}

#[test]
fn coverage_tail_edges_and_overflow_guards() {
    use libtiff_core::color::{ColorMap, PaletteTable, YCbCrConfig, YCbCrSubsampling, YCbCrToRgb};
    use libtiff_core::common::PlanarConfig;

    struct FailSink;
    impl PixelSink for FailSink {
        fn put_block(
            &mut self,
            _x0: usize,
            _y0: usize,
            _block_w: usize,
            _block_h: usize,
            _abgr_block: &[u32],
        ) -> Result<()> {
            Err(libtiff_core::common::TiffError::CodecError(String::from(
                "sink error",
            )))
        }
    }
    struct CountSink(usize);
    impl PixelSink for CountSink {
        fn put_block(
            &mut self,
            _x0: usize,
            _y0: usize,
            _block_w: usize,
            _block_h: usize,
            abgr_block: &[u32],
        ) -> Result<()> {
            self.0 += abgr_block.len();
            Ok(())
        }
    }

    // Palette edge/error paths
    let cmap4 = ColorMap {
        red: vec![0x1100; 16],
        green: vec![0x2200; 16],
        blue: vec![0x3300; 16],
    };
    assert!(ColorMap::from_tag_slice(&[0u16; 10], 3).is_err());
    assert!(PaletteTable::from_colormap(&cmap4, 3).is_err());

    let pal4 = PaletteTable::from_colormap(&cmap4, 4).unwrap();
    let mut out2 = [0u32; 2];
    // Sub-byte interleaved bps=4, spp=3 (covers s >= 2 channel skipping)
    pal4.unpack_row(
        &[0x12, 0x34, 0x56],
        2,
        3,
        Some(ExtraSample::AssociatedAlpha),
        PlanarConfig::Contig,
        FillOrder::Msb2Lsb,
        ByteOrder::Little,
        &mut out2,
    )
    .unwrap();
    // Overflow guards in PaletteTable::unpack_row
    assert!(
        pal4.unpack_row(
            &[],
            usize::MAX,
            1,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut []
        )
        .is_err()
    );
    assert!(
        pal4.unpack_row(
            &[],
            usize::MAX,
            2,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut []
        )
        .is_err()
    );

    let cmap8 = ColorMap {
        red: vec![0; 256],
        green: vec![0; 256],
        blue: vec![0; 256],
    };
    let pal8 = PaletteTable::from_colormap(&cmap8, 8).unwrap();
    assert!(
        pal8.unpack_row(
            &[],
            usize::MAX,
            2,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut []
        )
        .is_err()
    );

    let cmap16 = ColorMap {
        red: vec![0; 65536],
        green: vec![0; 65536],
        blue: vec![0; 65536],
    };
    let pal16 = PaletteTable::from_colormap(&cmap16, 16).unwrap();
    assert!(
        pal16
            .unpack_row(
                &[],
                usize::MAX,
                1,
                None,
                PlanarConfig::Contig,
                FillOrder::Msb2Lsb,
                ByteOrder::Little,
                &mut []
            )
            .is_err()
    );
    assert!(
        pal16
            .unpack_row(
                &[],
                usize::MAX,
                1,
                None,
                PlanarConfig::Separate,
                FillOrder::Msb2Lsb,
                ByteOrder::Little,
                &mut []
            )
            .is_err()
    );

    // YCbCr overflow guards + RGB/Palette/Separated validation & error paths
    let yconv = YCbCrToRgb::bt601_default();
    let ycfg = YCbCrConfig::default();
    assert!(
        yconv
            .convert_contig_block(&[], usize::MAX, 2, &ycfg, SimdLevel::Scalar, &mut [])
            .is_err()
    );
    assert!(
        yconv
            .convert_separate_planes(
                &[],
                &[],
                &[],
                None,
                usize::MAX,
                2,
                &ycfg,
                SimdLevel::Scalar,
                &mut []
            )
            .is_err()
    );

    // transform_orientation overflow
    assert!(
        transform_orientation(
            &[],
            usize::MAX,
            2,
            Orientation::TopLeft,
            Orientation::TopLeft
        )
        .is_err()
    );

    // rgba_image_ok negative combinations
    let mut bad_w0 = RgbaImageHeader::new_rgb(0, 2, 3);
    assert!(rgba_image_ok(&bad_w0).is_err());
    bad_w0.width = 2;
    bad_w0.height = 0;
    assert!(rgba_image_ok(&bad_w0).is_err());

    let mut bad_tile = RgbaImageHeader::new_rgb(4, 4, 3);
    bad_tile.is_tiled = true;
    bad_tile.tile_width = 0;
    bad_tile.tile_length = 2;
    assert!(rgba_image_ok(&bad_tile).is_err());
    bad_tile.tile_width = 2;
    bad_tile.tile_length = 0;
    assert!(rgba_image_ok(&bad_tile).is_err());
    bad_tile.width = 100_000;
    bad_tile.height = 100_000;
    bad_tile.tile_width = 1;
    bad_tile.tile_length = 1;
    assert!(rgba_image_ok(&bad_tile).is_err());

    let mut bad_pal = RgbaImageHeader::new_rgb(2, 2, 1);
    bad_pal.photometric = Photometric::Palette;
    bad_pal.bits_per_sample = 4;
    bad_pal.color_map = Some(ColorMap {
        red: vec![0; 4],
        green: vec![0; 4],
        blue: vec![0; 4],
    });
    assert!(rgba_image_ok(&bad_pal).is_err());

    let mut bad_rgb = RgbaImageHeader::new_rgb(2, 2, 3);
    bad_rgb.sample_format = SampleFormat::IeeeFp;
    bad_rgb.bits_per_sample = 16;
    assert!(rgba_image_ok(&bad_rgb).is_err());

    let mut bad_sep = RgbaImageHeader::new_rgb(2, 2, 4);
    bad_sep.photometric = Photometric::Separated;
    bad_sep.bits_per_sample = 4;
    assert!(rgba_image_ok(&bad_sep).is_err());
    bad_sep.bits_per_sample = 8;
    bad_sep.samples_per_pixel = 3;
    assert!(rgba_image_ok(&bad_sep).is_err());
    bad_sep.samples_per_pixel = 4;
    bad_sep.sample_format = SampleFormat::IeeeFp;
    bad_sep.bits_per_sample = 16;
    assert!(rgba_image_ok(&bad_sep).is_err());

    let mut bad_lab_wp = RgbaImageHeader::new_rgb(2, 2, 3);
    bad_lab_wp.photometric = Photometric::CieLab;
    bad_lab_wp.white_point = Some([0.3, 0.0]);
    assert!(rgba_image_ok(&bad_lab_wp).is_err());

    let mut bad_lab_disp = RgbaImageHeader::new_rgb(2, 2, 3);
    bad_lab_disp.photometric = Photometric::CieLab;
    let mut disp = TiffDisplay::srgb();
    disp.d_gamma_r = 0.0;
    bad_lab_disp.display = Some(disp);
    assert!(rgba_image_ok(&bad_lab_disp).is_err());

    // Failing strip/tile read on invalid headers + contig strip error + stop_on_err
    let h_zero = RgbaImageHeader::new_rgb(0, 2, 3);
    let mut src_zero = MemRaster::new_striped(h_zero.clone(), vec![]);
    let mut csink = CountSink(0);
    assert!(read_rgba_image_with_sink(&mut src_zero, &mut csink, true).is_err());
    assert!(read_rgba_strip(&mut src_zero, 0, Orientation::TopLeft, true).is_err());
    let mut src_zero_tile = MemRaster::new_tiled(h_zero, vec![]);
    assert!(read_rgba_tile(&mut src_zero_tile, 0, 0, Orientation::TopLeft, true).is_err());

    // Failing Contig strip read + failing PixelSink on strip & tile
    let h_contig_err = RgbaImageHeader::new_rgb(2, 2, 3);
    let mut src_empty_strip = MemRaster::new_striped(h_contig_err.clone(), vec![]);
    assert!(read_rgba_image_oriented(&mut src_empty_strip, Orientation::TopLeft, true).is_err());
    let mut src_ok_strip = MemRaster::new_striped(h_contig_err, vec![vec![7u8; 12]]);
    let mut fsink = FailSink;
    assert!(read_rgba_image_with_sink(&mut src_ok_strip, &mut fsink, true).is_err());

    let mut h_ok_tile = RgbaImageHeader::new_rgb(2, 2, 3);
    h_ok_tile.is_tiled = true;
    h_ok_tile.tile_width = 2;
    h_ok_tile.tile_length = 2;
    let mut src_ok_tile = MemRaster::new_tiled(h_ok_tile, vec![vec![7u8; 12]]);
    assert!(read_rgba_image_with_sink(&mut src_ok_tile, &mut fsink, true).is_err());

    // rows_per_strip > height
    let mut h_rps = RgbaImageHeader::new_rgb(2, 2, 3);
    h_rps.rows_per_strip = 99;
    let mut src_rps = MemRaster::new_striped(h_rps, vec![vec![1u8; 12]]);
    let rps_img = read_rgba_strip(&mut src_rps, 0, Orientation::TopLeft, true).unwrap();
    assert_eq!(rps_img.height, 2);

    // Contig & Separate block overflow guards (zero allocation via CountSink)
    let mut h_ovf_c = RgbaImageHeader::new_rgb(u32::MAX, u32::MAX, 10);
    h_ovf_c.bits_per_sample = 32;
    h_ovf_c.rows_per_strip = u32::MAX;
    let mut src_ovf_c = MemRaster::new_striped(h_ovf_c, vec![vec![]]);
    assert!(read_rgba_image_with_sink(&mut src_ovf_c, &mut csink, true).is_err());

    let mut h_ovf_s = RgbaImageHeader::new_rgb(u32::MAX, u32::MAX, 1);
    h_ovf_s.photometric = Photometric::MinIsBlack;
    h_ovf_s.bits_per_sample = 32;
    h_ovf_s.planar_config = PlanarConfig::Separate;
    h_ovf_s.rows_per_strip = u32::MAX;
    let mut src_ovf_s = MemRaster::new_striped(h_ovf_s, vec![vec![]]);
    assert!(read_rgba_image_with_sink(&mut src_ovf_s, &mut csink, true).is_err());

    // Truncated YCbCr Contig & Separate blocks via read_rgba_image_oriented
    let mut h_yc_short = RgbaImageHeader::new_rgb(2, 2, 3);
    h_yc_short.photometric = Photometric::YCbCr;
    h_yc_short.ycbcr.subsampling = YCbCrSubsampling::H2V2;
    let mut src_yc_short = MemRaster::new_striped(h_yc_short.clone(), vec![vec![0u8; 2]]);
    assert!(read_rgba_image_oriented(&mut src_yc_short, Orientation::TopLeft, true).is_err());

    h_yc_short.planar_config = PlanarConfig::Separate;
    let mut src_ys_short =
        MemRaster::new_striped(h_yc_short, vec![vec![0u8; 4], vec![], vec![0u8; 1]]);
    assert!(read_rgba_image_oriented(&mut src_ys_short, Orientation::TopLeft, true).is_err());

    // 4-bit gray with spp=3 Contig is rejected; 8-bit gray with spp=3 ignores alpha
    let mut h_g4_s3 = RgbaImageHeader::new_rgb(2, 1, 3);
    h_g4_s3.photometric = Photometric::MinIsBlack;
    h_g4_s3.bits_per_sample = 4;
    h_g4_s3.extra_samples = vec![ExtraSample::AssociatedAlpha, ExtraSample::Unspecified];
    assert!(rgba_image_ok(&h_g4_s3).is_err());

    h_g4_s3.bits_per_sample = 8;
    let mut src_g8_s3 = MemRaster::new_striped(h_g4_s3, vec![vec![255, 10, 20, 100, 30, 40]]);
    let g8_s3 = read_rgba_image_oriented(&mut src_g8_s3, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(g8_s3.pixels[0]), [255, 255, 255, 255]);
}
