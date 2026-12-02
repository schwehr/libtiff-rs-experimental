// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Targeted coverage tests for Slice C (`rgba.rs`, `color/ycbcr.rs`, `color/palette.rs`).

use std::collections::HashMap;

use libtiff_core::color::palette::{ColorMap, PaletteTable};
use libtiff_core::color::ycbcr::{
    YCbCrConfig, YCbCrPositioning, YCbCrSubsampling, YCbCrUpsampleMode,
};
use libtiff_core::common::{
    AllocTracker, ByteOrder, FillOrder, OpenOptions, Photometric, PlanarConfig, Result,
    SampleFormat, TiffError,
};
use libtiff_core::rgba::{
    AbgrBufferSink, AlphaPolicy, ExtraSample, Orientation, RasterSource, RawPutHook,
    RgbaImageHeader, RgbaImageReader, bitdepth_16_to_8, pack_abgr, read_rgba_image_oriented,
    read_rgba_image_with_sink, read_rgba_tile_padded, rgba_image_ok, unpack_abgr,
};
use tiff_simd::SimdLevel;

struct MemRaster {
    header: RgbaImageHeader,
    strips: HashMap<u32, Result<Vec<u8>>>,
    tiles: HashMap<u32, Result<Vec<u8>>>,
    tracker: Option<AllocTracker>,
}

impl MemRaster {
    fn new_striped(header: RgbaImageHeader, strips: Vec<Vec<u8>>) -> Self {
        let mut map = HashMap::new();
        for (i, s) in strips.into_iter().enumerate() {
            map.insert(u32::try_from(i).expect("strip index fits u32"), Ok(s));
        }
        Self {
            header,
            strips: map,
            tiles: HashMap::new(),
            tracker: None,
        }
    }

    fn new_tiled(header: RgbaImageHeader, tiles: Vec<Vec<u8>>) -> Self {
        let mut map = HashMap::new();
        for (i, t) in tiles.into_iter().enumerate() {
            map.insert(u32::try_from(i).expect("tile index fits u32"), Ok(t));
        }
        Self {
            header,
            strips: HashMap::new(),
            tiles: map,
            tracker: None,
        }
    }

    fn with_tracker(mut self, max_bytes: u64) -> Self {
        let opts = OpenOptions {
            max_single_mem_alloc: Some(max_bytes),
            ..OpenOptions::default()
        };
        self.tracker = Some(AllocTracker::new(&opts));
        self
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

    fn alloc_tracker(&self) -> Option<&AllocTracker> {
        self.tracker.as_ref()
    }
}

#[derive(Default)]
struct RecordingHook {
    contig_calls: usize,
    separate_calls: usize,
}

impl RawPutHook for RecordingHook {
    fn put_contig(
        &mut self,
        _header: &RgbaImageHeader,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        stride_w: usize,
        src: &[u8],
        dst_raster: &mut [u32],
        dst_stride: usize,
    ) -> Result<()> {
        self.contig_calls += 1;
        for row in 0..(h as usize) {
            for col in 0..(w as usize) {
                let s = (row * stride_w + col) * 3;
                let d = ((y0 as usize) + row) * dst_stride + (x0 as usize) + col;
                dst_raster[d] = pack_abgr(src[s], src[s + 1], src[s + 2], 255);
            }
        }
        Ok(())
    }

    fn put_separate(
        &mut self,
        _header: &RgbaImageHeader,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        stride_w: usize,
        planes: &[&[u8]],
        dst_raster: &mut [u32],
        dst_stride: usize,
    ) -> Result<()> {
        self.separate_calls += 1;
        for row in 0..(h as usize) {
            for col in 0..(w as usize) {
                let s = row * stride_w + col;
                let d = ((y0 as usize) + row) * dst_stride + (x0 as usize) + col;
                dst_raster[d] = pack_abgr(planes[0][s], planes[1][s], planes[2][s], 255);
            }
        }
        Ok(())
    }
}

#[test]
fn palette_8bit_spp2_no_alpha_kind_uses_base_color() {
    let mut cmap = ColorMap {
        red: vec![0; 256],
        green: vec![0; 256],
        blue: vec![0; 256],
    };
    cmap.red[1] = 0xFF00;
    cmap.green[1] = 0x8000;
    cmap.blue[1] = 0x2000;
    let table = PaletteTable::from_colormap(&cmap, 8).unwrap();
    let src = [1u8, 42u8, 0u8, 99u8];
    let mut out = [0u32; 2];
    table
        .unpack_row(
            &src,
            2,
            2,
            None,
            PlanarConfig::Contig,
            FillOrder::Msb2Lsb,
            ByteOrder::Little,
            &mut out,
        )
        .unwrap();
    assert_eq!(unpack_abgr(out[0]), [0xFF, 0x80, 0x20, 255]);
    assert_eq!(unpack_abgr(out[1]), [0, 0, 0, 255]);
}

#[test]
fn ycbcr_contig_1x1_and_flipped_subsampled_paths() {
    // 1x1 Contig YCbCr spp=4 with UnassociatedAlpha (premultiply), StrictSpec (alpha ignored),
    // and spp=3 with Orientation::BotRight (flip_x=true, flip_y=true).
    let mut h_unassoc = RgbaImageHeader::new_rgb(2, 1, 4);
    h_unassoc.photometric = Photometric::YCbCr;
    h_unassoc.extra_samples = vec![ExtraSample::UnassociatedAlpha];
    h_unassoc.ycbcr.subsampling = YCbCrSubsampling::H1V1;
    let data_4ch = vec![235, 128, 128, 128, 235, 128, 128, 0];
    let mut src_unassoc = MemRaster::new_striped(h_unassoc.clone(), vec![data_4ch.clone()]);
    let img_unassoc =
        read_rgba_image_oriented(&mut src_unassoc, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(img_unassoc.pixels[0])[3], 128);
    assert_eq!(unpack_abgr(img_unassoc.pixels[1]), [0, 0, 0, 0]);

    let mut h_strict = h_unassoc;
    h_strict.extra_samples = vec![ExtraSample::Unspecified];
    h_strict.alpha_policy = AlphaPolicy::StrictSpec;
    let mut src_strict = MemRaster::new_striped(h_strict, vec![data_4ch]);
    let img_strict = read_rgba_image_oriented(&mut src_strict, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(img_strict.pixels[0]), [235, 235, 235, 255]);

    // Contig 1x1 spp=3 with flip_x & flip_y (BotRight -> TopLeft).
    let mut h_1x1 = RgbaImageHeader::new_rgb(2, 2, 3);
    h_1x1.photometric = Photometric::YCbCr;
    h_1x1.ycbcr.subsampling = YCbCrSubsampling::H1V1;
    let data_1x1 = vec![
        16, 128, 128, 235, 128, 128, // row 0: dark, bright
        128, 128, 128, 60, 128, 128, // row 1: mid, dim
    ];
    let mut src_1x1 = MemRaster::new_striped(h_1x1, vec![data_1x1]);
    let img_1x1 = read_rgba_image_oriented(&mut src_1x1, Orientation::BotRight, true).unwrap();
    assert_eq!(unpack_abgr(img_1x1.pixels[2]), [235, 235, 235, 255]);
    assert_eq!(unpack_abgr(img_1x1.pixels[3]), [16, 16, 16, 255]);

    // Contig 2x2 subsampled Nearest & Bilinear (Cosited + Centered) with BotRight flip.
    let mb = vec![16u8, 235, 60, 128, 128, 128];
    for (upsample, pos) in [
        (YCbCrUpsampleMode::Nearest, YCbCrPositioning::Centered),
        (YCbCrUpsampleMode::Bilinear, YCbCrPositioning::Cosited),
    ] {
        let mut h_sub = RgbaImageHeader::new_rgb(2, 2, 3);
        h_sub.photometric = Photometric::YCbCr;
        h_sub.ycbcr = YCbCrConfig {
            subsampling: YCbCrSubsampling::H2V2,
            upsample_mode: upsample,
            positioning: pos,
            ..YCbCrConfig::default()
        };
        let mut src_sub = MemRaster::new_striped(h_sub, vec![mb.clone()]);
        let img_sub = read_rgba_image_oriented(&mut src_sub, Orientation::BotRight, true).unwrap();
        // TopLeft (0,0) in original moves to (1,1) under BotRight flip.
        assert_eq!(unpack_abgr(img_sub.pixels[3]), [16, 16, 16, 255]);
        assert_eq!(unpack_abgr(img_sub.pixels[2]), [235, 235, 235, 255]);
    }

    // Separate 2x2 subsampled Nearest & Bilinear with BotRight flip.
    let y_plane = vec![16u8, 235, 60, 128];
    let cb_plane = vec![128u8];
    let cr_plane = vec![128u8];
    for (upsample, pos) in [
        (YCbCrUpsampleMode::Nearest, YCbCrPositioning::Centered),
        (YCbCrUpsampleMode::Bilinear, YCbCrPositioning::Cosited),
    ] {
        let mut h_sep = RgbaImageHeader::new_rgb(2, 2, 3);
        h_sep.photometric = Photometric::YCbCr;
        h_sep.planar_config = PlanarConfig::Separate;
        h_sep.ycbcr = YCbCrConfig {
            subsampling: YCbCrSubsampling::H2V2,
            upsample_mode: upsample,
            positioning: pos,
            ..YCbCrConfig::default()
        };
        let mut src_sep = MemRaster::new_striped(
            h_sep,
            vec![y_plane.clone(), cb_plane.clone(), cr_plane.clone()],
        );
        let img_sep = read_rgba_image_oriented(&mut src_sep, Orientation::BotRight, true).unwrap();
        assert_eq!(unpack_abgr(img_sep.pixels[3]), [16, 16, 16, 255]);
        assert_eq!(unpack_abgr(img_sep.pixels[2]), [235, 235, 235, 255]);
    }
}

#[test]
fn abgr_buffer_sink_and_drive_sink_errors() {
    // AbgrBufferSink::try_new error branches
    assert!(AbgrBufferSink::try_new(usize::MAX, 2, None).is_err());
    let over_isize = (isize::MAX as usize / 4) + 1;
    assert!(AbgrBufferSink::try_new(over_isize, 1, None).is_err());
    let huge_reserve = isize::MAX as usize / 4;
    assert!(AbgrBufferSink::try_new(huge_reserve, 1, None).is_err());
    let small_opts = OpenOptions {
        max_single_mem_alloc: Some(4),
        ..OpenOptions::default()
    };
    let tracker = AllocTracker::new(&small_opts);
    assert!(AbgrBufferSink::try_new(4, 4, Some(&tracker)).is_err());

    // Valid AbgrBufferSink roundtrip via read_rgba_image_with_sink
    let header = RgbaImageHeader::new_rgb(2, 2, 3);
    let raw = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let mut src = MemRaster::new_striped(header, vec![raw]);
    let mut sink = AbgrBufferSink::try_new(2, 2, None).unwrap();
    let (warn, errs) = read_rgba_image_with_sink(&mut src, &mut sink, true).unwrap();
    assert!(warn.is_none());
    assert!(errs.is_empty());
    let px = sink.into_pixels();
    assert_eq!(unpack_abgr(px[0]), [10, 20, 30, 255]);
    assert_eq!(unpack_abgr(px[3]), [100, 110, 120, 255]);

    // Tiled drive_sink_blocks error tolerance (stop_on_err = false and true)
    let mut h_tile = RgbaImageHeader::new_rgb(4, 2, 3);
    h_tile.is_tiled = true;
    h_tile.tile_width = 2;
    h_tile.tile_length = 2;
    let mut src_tile_err = MemRaster::new_tiled(h_tile, vec![vec![1u8; 12]]); // tile 1 missing
    let mut sink_t = AbgrBufferSink::try_new(4, 2, None).unwrap();
    assert!(read_rgba_image_with_sink(&mut src_tile_err, &mut sink_t, true).is_err());
    let (_, errs_t) = read_rgba_image_with_sink(&mut src_tile_err, &mut sink_t, false).unwrap();
    assert_eq!(errs_t.len(), 1);

    // Striped drive_sink_blocks error tolerance (stop_on_err = false and true)
    let mut h_strip = RgbaImageHeader::new_rgb(2, 2, 3);
    h_strip.rows_per_strip = 1;
    let mut src_strip_err = MemRaster::new_striped(h_strip, vec![vec![2u8; 6]]); // strip 1 missing
    let mut sink_s = AbgrBufferSink::try_new(2, 2, None).unwrap();
    assert!(read_rgba_image_with_sink(&mut src_strip_err, &mut sink_s, true).is_err());
    let (_, errs_s) = read_rgba_image_with_sink(&mut src_strip_err, &mut sink_s, false).unwrap();
    assert_eq!(errs_s.len(), 1);
}

#[test]
fn rgba_image_reader_fast_clipped_and_hook_paths() {
    // RgbaImageReader::begin error on invalid header
    let bad_hdr = RgbaImageHeader::new_rgb(0, 2, 3);
    assert!(RgbaImageReader::begin(bad_hdr, 1, true).is_err());

    // Striped Contig fast path, undersized dst error, zero-pixel dst, stop_on_err=false
    let mut h_strip = RgbaImageHeader::new_rgb(2, 2, 3);
    h_strip.rows_per_strip = 1;
    let mut src = MemRaster::new_striped(
        h_strip.clone(),
        vec![
            vec![10, 20, 30, 40, 50, 60],
            vec![70, 80, 90, 100, 110, 120],
        ],
    );
    let mut reader = RgbaImageReader::begin_source(&src, true).unwrap();
    reader.req_orientation = Orientation::TopLeft;

    let mut small = [0u32; 2];
    assert!(matches!(
        reader.get(&mut src, &mut small, 2, 2),
        Err(TiffError::OutOfBounds(_))
    ));
    assert!(reader.get(&mut src, &mut [], 0, 2).is_ok());

    let mut full = [0u32; 4];
    reader.get(&mut src, &mut full, 2, 2).unwrap();
    assert_eq!(unpack_abgr(full[0]), [10, 20, 30, 255]);
    assert_eq!(unpack_abgr(full[3]), [100, 110, 120, 255]);

    // Negative offsets are rejected (`SPEC-S1T20-R2-002`); positive offsets clip cleanly.
    reader.row_offset = -1;
    reader.col_offset = 1;
    let mut win = [0u32; 4];
    assert!(reader.get(&mut src, &mut win, 2, 2).is_err());
    reader.row_offset = 0;
    reader.col_offset = 1;
    reader.get(&mut src, &mut win, 2, 2).unwrap();
    // dx=0 -> sx=1 (40,50,60), dx=1 -> sx=2 (skip pad=0)
    assert_eq!(unpack_abgr(win[0]), [40, 50, 60, 255]);
    assert_eq!(win[1], 0);
    assert_eq!(unpack_abgr(win[2]), [100, 110, 120, 255]);
    assert_eq!(win[3], 0);

    // Clipped path alloc_tracker budget failure & stop_on_err = true
    let mut src_budget =
        MemRaster::new_striped(h_strip.clone(), vec![vec![1u8; 6]]).with_tracker(4);
    assert!(reader.get(&mut src_budget, &mut win, 2, 2).is_err());

    let mut src_missing = MemRaster::new_striped(h_strip.clone(), vec![vec![1u8; 6]]);
    assert!(reader.get(&mut src_missing, &mut win, 2, 2).is_err());
    reader.row_offset = 0;
    reader.col_offset = 0;
    assert!(reader.get(&mut src_missing, &mut full, 2, 2).is_err());
    reader.stop_on_err = false;
    reader.get(&mut src_missing, &mut full, 2, 2).unwrap();
    assert_eq!(reader.read_errors.len(), 1);
    reader.end();

    let bad_hdr_oriented = RgbaImageHeader::new_rgb(0, 2, 3);
    let mut src_bad_oriented = MemRaster::new_striped(bad_hdr_oriented, vec![]);
    assert!(read_rgba_image_oriented(&mut src_bad_oriented, Orientation::TopLeft, true).is_err());

    // Hook paths: Striped Contig (with errors), Tiled Contig (with errors),
    // Striped Separate, Tiled Separate
    let mut hook = RecordingHook::default();
    let mut r_hook = RgbaImageReader::begin_source(&src_missing, true).unwrap();
    assert!(
        r_hook
            .get_with_hook(&mut src_missing, &mut full, 2, 2, &mut hook)
            .is_err()
    );
    r_hook.stop_on_err = false;
    r_hook
        .get_with_hook(&mut src_missing, &mut full, 2, 2, &mut hook)
        .unwrap();
    assert_eq!(r_hook.read_errors.len(), 1);

    // Tiled Contig hook (3x2 image, 2x2 tiles -> 2 tiles, second missing for error path)
    let mut h_tile = RgbaImageHeader::new_rgb(3, 2, 3);
    h_tile.is_tiled = true;
    h_tile.tile_width = 2;
    h_tile.tile_length = 2;
    let mut src_tile_ok =
        MemRaster::new_tiled(h_tile.clone(), vec![vec![11u8; 12], vec![22u8; 12]]);
    let mut r_tile = RgbaImageReader::begin_source(&src_tile_ok, true).unwrap();
    let mut tile_out = [0u32; 6];
    r_tile
        .get_with_hook(&mut src_tile_ok, &mut tile_out, 3, 2, &mut hook)
        .unwrap();
    assert_eq!(unpack_abgr(tile_out[0]), [11, 11, 11, 255]);
    assert_eq!(unpack_abgr(tile_out[2]), [22, 22, 22, 255]);

    let mut src_tile_err = MemRaster::new_tiled(h_tile, vec![vec![11u8; 12]]);
    assert!(
        r_tile
            .get_with_hook(&mut src_tile_err, &mut tile_out, 3, 2, &mut hook)
            .is_err()
    );
    r_tile.stop_on_err = false;
    r_tile
        .get_with_hook(&mut src_tile_err, &mut tile_out, 3, 2, &mut hook)
        .unwrap();
    assert_eq!(r_tile.read_errors.len(), 1);

    // Striped Separate hook
    let mut h_sep_strip = RgbaImageHeader::new_rgb(2, 2, 3);
    h_sep_strip.planar_config = PlanarConfig::Separate;
    h_sep_strip.rows_per_strip = 1;
    let mut src_sep_strip = MemRaster::new_striped(
        h_sep_strip,
        vec![
            vec![1, 2],
            vec![3, 4], // R strips 0, 1
            vec![5, 6],
            vec![7, 8], // G strips 0, 1
            vec![9, 10],
            vec![11, 12], // B strips 0, 1
        ],
    );
    let mut r_sep_strip = RgbaImageReader::begin_source(&src_sep_strip, true).unwrap();
    let mut sep_out = [0u32; 4];
    r_sep_strip
        .get_with_hook(&mut src_sep_strip, &mut sep_out, 2, 2, &mut hook)
        .unwrap();
    assert_eq!(unpack_abgr(sep_out[0]), [3, 7, 11, 255]);
    assert_eq!(unpack_abgr(sep_out[3]), [2, 6, 10, 255]);

    // Tiled Separate hook
    let mut h_sep_tile = RgbaImageHeader::new_rgb(2, 2, 3);
    h_sep_tile.is_tiled = true;
    h_sep_tile.tile_width = 2;
    h_sep_tile.tile_length = 2;
    h_sep_tile.planar_config = PlanarConfig::Separate;
    let mut src_sep_tile =
        MemRaster::new_tiled(h_sep_tile, vec![vec![10; 4], vec![20; 4], vec![30; 4]]);
    let mut r_sep_tile = RgbaImageReader::begin_source(&src_sep_tile, true).unwrap();
    r_sep_tile
        .get_with_hook(&mut src_sep_tile, &mut sep_out, 2, 2, &mut hook)
        .unwrap();
    assert_eq!(unpack_abgr(sep_out[0]), [10, 20, 30, 255]);
    assert!(hook.contig_calls >= 4);
    assert!(hook.separate_calls >= 3);
}

#[test]
fn rgba_tiled_flips_validation_and_separate_variants() {
    // Tiled drive_blocks_into_dst with BotRight flip (flip_x = true, flip_y = true)
    // and read_rgba_tile_padded with TopRight flip (flip_x = true on partial tile).
    let mut h_tile = RgbaImageHeader::new_rgb(3, 2, 3);
    h_tile.is_tiled = true;
    h_tile.tile_width = 2;
    h_tile.tile_length = 2;
    let t0 = vec![
        1, 0, 0, 2, 0, 0, // row 0
        3, 0, 0, 4, 0, 0, // row 1
    ];
    let t1 = vec![
        5, 0, 0, 0, 0, 0, // row 0 (col 2, pad)
        6, 0, 0, 0, 0, 0, // row 1 (col 2, pad)
    ];
    let mut src_tile = MemRaster::new_tiled(h_tile, vec![t0, t1]);
    let img_flip = read_rgba_image_oriented(&mut src_tile, Orientation::BotRight, true).unwrap();
    assert_eq!(unpack_abgr(img_flip.pixels[0])[0], 6);
    assert_eq!(unpack_abgr(img_flip.pixels[5])[0], 1);

    let padded_flip =
        read_rgba_tile_padded(&mut src_tile, 2, 0, Orientation::TopRight, true).unwrap();
    assert_eq!(padded_flip.width, 2);
    assert_eq!(padded_flip.height, 2);
    // actual_w=1, out_w=2, TopRight pads at dst_x0 = 0 matching C TIFFReadRGBATile
    assert_eq!(unpack_abgr(padded_flip.pixels[0])[0], 5);
    assert_eq!(padded_flip.pixels[1], 0);

    // RowConverter::prepare_with_ink_set validation error branches
    let mut h_sep_ovf = RgbaImageHeader::new_rgb(100_000, 100_000, 100);
    h_sep_ovf.is_tiled = true;
    h_sep_ovf.tile_width = 10;
    h_sep_ovf.tile_length = 10;
    h_sep_ovf.planar_config = PlanarConfig::Separate;
    assert!(rgba_image_ok(&h_sep_ovf).is_err());

    let mut h_pal_bad = RgbaImageHeader::new_rgb(2, 2, 2);
    h_pal_bad.photometric = Photometric::Palette;
    h_pal_bad.bits_per_sample = 4;
    assert!(rgba_image_ok(&h_pal_bad).is_err());

    let mut h_yc_bad = RgbaImageHeader::new_rgb(2, 2, 4);
    h_yc_bad.photometric = Photometric::YCbCr;
    h_yc_bad.ycbcr.subsampling = YCbCrSubsampling::H2V2;
    assert!(rgba_image_ok(&h_yc_bad).is_err());

    // Separate > 16 planes (spp = 17) + TopRight flip_x on Separate + short plane error
    let mut h_sep17 = RgbaImageHeader::new_rgb(2, 1, 17);
    h_sep17.planar_config = PlanarConfig::Separate;
    h_sep17.alpha_policy = AlphaPolicy::StrictSpec;
    let mut planes17 = vec![vec![10u8, 20u8], vec![30u8, 40u8], vec![50u8, 60u8]];
    planes17.resize(17, vec![0u8, 0u8]);
    let mut src_17 = MemRaster::new_striped(h_sep17.clone(), planes17);
    let img_17 = read_rgba_image_oriented(&mut src_17, Orientation::TopRight, true).unwrap();
    assert_eq!(unpack_abgr(img_17.pixels[0]), [20, 40, 60, 255]);
    assert_eq!(unpack_abgr(img_17.pixels[1]), [10, 30, 50, 255]);

    let mut src_short_plane = MemRaster::new_striped(h_sep17, vec![vec![10u8]; 17]);
    assert!(read_rgba_image_oriented(&mut src_short_plane, Orientation::TopLeft, true).is_err());
}

#[test]
fn rgba_separate_and_contig_photometric_variants() {
    // Separate Gray 8-bit spp=1 (MinIsBlack & MinIsWhite) + Separate Gray 16-bit MinIsWhite
    let mut h_g8 = RgbaImageHeader::new_rgb(2, 1, 1);
    h_g8.photometric = Photometric::MinIsBlack;
    h_g8.planar_config = PlanarConfig::Separate;
    let mut s_g8b = MemRaster::new_striped(h_g8.clone(), vec![vec![10, 200]]);
    let i_g8b = read_rgba_image_oriented(&mut s_g8b, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_g8b.pixels[0]), [10, 10, 10, 255]);

    h_g8.photometric = Photometric::MinIsWhite;
    let mut s_g8w = MemRaster::new_striped(h_g8.clone(), vec![vec![10, 255]]);
    let i_g8w = read_rgba_image_oriented(&mut s_g8w, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_g8w.pixels[0]), [245, 245, 245, 255]);

    h_g8.bits_per_sample = 16;
    h_g8.byte_order = ByteOrder::Little;
    let mut s_g16w = MemRaster::new_striped(h_g8, vec![vec![0x00, 0x10, 0xFF, 0xFF]]);
    let i_g16w = read_rgba_image_oriented(&mut s_g16w, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_g16w.pixels[0]), [239, 239, 239, 255]);

    // Contig Gray 4-bit odd width (3 pixels -> 2 bytes per row)
    let mut h_g4_odd = RgbaImageHeader::new_rgb(3, 1, 1);
    h_g4_odd.photometric = Photometric::MinIsBlack;
    h_g4_odd.bits_per_sample = 4;
    let mut s_g4_odd = MemRaster::new_striped(h_g4_odd, vec![vec![0x0F, 0x50]]);
    let i_g4_odd = read_rgba_image_oriented(&mut s_g4_odd, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_g4_odd.pixels[0]), [0, 0, 0, 255]);
    assert_eq!(unpack_abgr(i_g4_odd.pixels[1]), [255, 255, 255, 255]);
    assert_eq!(unpack_abgr(i_g4_odd.pixels[2]), [85, 85, 85, 255]);

    // Contig Gray 8-bit MinIsWhite spp=2 AssociatedAlpha & spp=3 (alpha ignored)
    let mut h_gw2 = RgbaImageHeader::new_rgb(1, 1, 2);
    h_gw2.photometric = Photometric::MinIsWhite;
    h_gw2.extra_samples = vec![ExtraSample::AssociatedAlpha];
    let mut s_gw2 = MemRaster::new_striped(h_gw2, vec![vec![15, 128]]);
    let i_gw2 = read_rgba_image_oriented(&mut s_gw2, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_gw2.pixels[0]), [240, 240, 240, 128]);

    let mut h_gw3 = RgbaImageHeader::new_rgb(1, 1, 3);
    h_gw3.photometric = Photometric::MinIsWhite;
    let mut s_gw3 = MemRaster::new_striped(h_gw3, vec![vec![15, 50, 60]]);
    let i_gw3 = read_rgba_image_oriented(&mut s_gw3, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_gw3.pixels[0]), [240, 240, 240, 255]);

    // Separate RGB 8-bit UnassociatedAlpha, Separate RGB 16-bit AssociatedAlpha & spp=3
    let mut h_rgb_sep8 = RgbaImageHeader::new_rgb(1, 1, 4);
    h_rgb_sep8.planar_config = PlanarConfig::Separate;
    h_rgb_sep8.extra_samples = vec![ExtraSample::UnassociatedAlpha];
    let mut s_rgb_sep8 =
        MemRaster::new_striped(h_rgb_sep8, vec![vec![200], vec![100], vec![50], vec![128]]);
    let i_rgb_sep8 = read_rgba_image_oriented(&mut s_rgb_sep8, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_rgb_sep8.pixels[0])[3], 128);

    let mut h_rgb_sep16 = RgbaImageHeader::new_rgb(1, 1, 4);
    h_rgb_sep16.planar_config = PlanarConfig::Separate;
    h_rgb_sep16.bits_per_sample = 16;
    h_rgb_sep16.byte_order = ByteOrder::Little;
    h_rgb_sep16.extra_samples = vec![ExtraSample::AssociatedAlpha];
    let mut s_rgb_sep16 = MemRaster::new_striped(
        h_rgb_sep16.clone(),
        vec![
            0x8000u16.to_le_bytes().to_vec(),
            0x4000u16.to_le_bytes().to_vec(),
            0xFFFFu16.to_le_bytes().to_vec(),
            0x8080u16.to_le_bytes().to_vec(),
        ],
    );
    let i_rgb_sep16 =
        read_rgba_image_oriented(&mut s_rgb_sep16, Orientation::TopLeft, true).unwrap();
    assert_eq!(
        unpack_abgr(i_rgb_sep16.pixels[0]),
        [
            bitdepth_16_to_8(0x8000),
            bitdepth_16_to_8(0x4000),
            bitdepth_16_to_8(0xFFFF),
            bitdepth_16_to_8(0x8080),
        ]
    );

    h_rgb_sep16.samples_per_pixel = 3;
    h_rgb_sep16.extra_samples.clear();
    let mut s_rgb_sep16_3 = MemRaster::new_striped(
        h_rgb_sep16,
        vec![
            0xFFFFu16.to_le_bytes().to_vec(),
            0x0000u16.to_le_bytes().to_vec(),
            0x8000u16.to_le_bytes().to_vec(),
        ],
    );
    let i_rgb_sep16_3 =
        read_rgba_image_oriented(&mut s_rgb_sep16_3, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_rgb_sep16_3.pixels[0])[3], 255);

    // Contig RGB 16-bit & 32-bit float with UnassociatedAlpha & AssociatedAlpha
    for extra in [ExtraSample::UnassociatedAlpha, ExtraSample::AssociatedAlpha] {
        let mut h_c16 = RgbaImageHeader::new_rgb(1, 1, 4);
        h_c16.bits_per_sample = 16;
        h_c16.byte_order = ByteOrder::Little;
        h_c16.extra_samples = vec![extra];
        let mut buf16 = Vec::new();
        for v in [0xFFFFu16, 0x8000, 0x0000, 0x8080] {
            buf16.extend_from_slice(&v.to_le_bytes());
        }
        let mut s_c16 = MemRaster::new_striped(h_c16, vec![buf16]);
        let i_c16 = read_rgba_image_oriented(&mut s_c16, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(i_c16.pixels[0])[3], bitdepth_16_to_8(0x8080));

        let mut h_c32 = RgbaImageHeader::new_rgb(1, 1, 4);
        h_c32.bits_per_sample = 32;
        h_c32.sample_format = SampleFormat::IeeeFp;
        h_c32.byte_order = ByteOrder::Little;
        h_c32.extra_samples = vec![extra];
        let mut buf32 = Vec::new();
        for f in [1.0f32, 0.5, 0.0, 0.5] {
            buf32.extend_from_slice(&f.to_le_bytes());
        }
        let mut s_c32 = MemRaster::new_striped(h_c32, vec![buf32]);
        let i_c32 = read_rgba_image_oriented(&mut s_c32, Orientation::TopLeft, true).unwrap();
        assert_eq!(unpack_abgr(i_c32.pixels[0])[3], 128);
    }

    // CMYK Contig 16-bit & CMYK Separate 16-bit
    let mut h_cmyk = RgbaImageHeader::new_rgb(1, 1, 4);
    h_cmyk.photometric = Photometric::Separated;
    h_cmyk.bits_per_sample = 16;
    h_cmyk.byte_order = ByteOrder::Little;
    let cmyk_samples = [0x1000u16, 0x2000, 0x3000, 0x4000];
    let mut cmyk_contig = Vec::new();
    for s in cmyk_samples {
        cmyk_contig.extend_from_slice(&s.to_le_bytes());
    }
    let mut s_cmyk_c = MemRaster::new_striped(h_cmyk.clone(), vec![cmyk_contig]);
    assert!(read_rgba_image_oriented(&mut s_cmyk_c, Orientation::TopLeft, true).is_err());

    h_cmyk.planar_config = PlanarConfig::Separate;
    let mut s_cmyk_s = MemRaster::new_striped(
        h_cmyk,
        cmyk_samples
            .iter()
            .map(|s| s.to_le_bytes().to_vec())
            .collect(),
    );
    assert!(read_rgba_image_oriented(&mut s_cmyk_s, Orientation::TopLeft, true).is_err());

    // LogLuv 16-bit Contig & Separate covering:
    // px0: l16=0 (cie_y <= 0), px1: l16=0x4000, v15=0 (v_coord <= 0), px2: l16=0x4000, u15=6480, v15=15347
    let mut h_luv16 = RgbaImageHeader::new_rgb(3, 1, 3);
    h_luv16.photometric = Photometric::LogLuv;
    h_luv16.bits_per_sample = 16;
    h_luv16.sample_format = SampleFormat::Int;
    h_luv16.byte_order = ByteOrder::Little;
    h_luv16.simd_level = SimdLevel::Scalar;
    let l_vals = [0i16, 0x4000, 0x4000];
    let u_vals = [6480u16, 6480, 6480];
    let v_vals = [15347u16, 0, 15347];
    let mut luv_contig = Vec::new();
    for i in 0..3 {
        luv_contig.extend_from_slice(&l_vals[i].to_le_bytes());
        luv_contig.extend_from_slice(&u_vals[i].to_le_bytes());
        luv_contig.extend_from_slice(&v_vals[i].to_le_bytes());
    }
    let mut s_luv_c = MemRaster::new_striped(h_luv16.clone(), vec![luv_contig]);
    let i_luv_c = read_rgba_image_oriented(&mut s_luv_c, Orientation::TopLeft, true).unwrap();
    assert_eq!(unpack_abgr(i_luv_c.pixels[0]), [0, 0, 0, 255]);
    assert_eq!(unpack_abgr(i_luv_c.pixels[1]), [0, 0, 0, 255]);
    assert!(unpack_abgr(i_luv_c.pixels[2])[0] > 200);

    h_luv16.planar_config = PlanarConfig::Separate;
    let mut p_l = Vec::new();
    let mut p_u = Vec::new();
    let mut p_v = Vec::new();
    for i in 0..3 {
        p_l.extend_from_slice(&l_vals[i].to_le_bytes());
        p_u.extend_from_slice(&u_vals[i].to_le_bytes());
        p_v.extend_from_slice(&v_vals[i].to_le_bytes());
    }
    let mut s_luv_s = MemRaster::new_striped(h_luv16, vec![p_l, p_u, p_v]);
    let i_luv_s = read_rgba_image_oriented(&mut s_luv_s, Orientation::TopLeft, true).unwrap();
    assert_eq!(i_luv_s.pixels, i_luv_c.pixels);
}
