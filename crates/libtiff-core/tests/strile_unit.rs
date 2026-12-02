// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit tests covering strip, strip-chopping, 2D/3D tile geometry,
//! overflow guards, allocation tracking, and deferred strile array lifecycles.

use libtiff_core::common::{
    AllocTracker, OpenOptions, Photometric, PlanarConfig, TiffError, compression,
};
use libtiff_core::strile::{
    INVALID_STRILE_SIZE, OpenModeInfo, ROWSPERSTRIP_UNSET, STRIP_SIZE_DEFAULT, StrileArrays,
    StrileLayout, StrileState, TILE_SIZE_DEFAULT, checked_u64_to_tmsize, clamp_u64_to_tmsize,
    clamp_u64_to_tmsize_32, parse_strip_chop_mode,
};
use libtiff_core::tag_sync::collapse_uniform_per_sample;
use libtiff_core::tags::{Rational, SRational, TagValue};

#[test]
fn mode_flags_and_tmsize_clamping() {
    assert!(parse_strip_chop_mode("r", true));
    assert!(!parse_strip_chop_mode("r", false));
    assert!(!parse_strip_chop_mode("rc", true));
    assert!(!parse_strip_chop_mode("rCc", true));
    assert!(parse_strip_chop_mode("rcC", false));

    let opts = OpenOptions::default();
    let info_rc = OpenModeInfo::parse("rc8D", &opts);
    assert!(!info_rc.is_write);
    assert!(info_rc.is_bigtiff);
    assert!(!info_rc.strip_chop);
    assert!(info_rc.defer_strile_load);

    let info_w = OpenModeInfo::parse(
        "wC",
        &OpenOptions {
            strip_chop: false,
            ..opts.clone()
        },
    );
    assert!(info_w.is_write);
    assert!(!info_w.is_bigtiff);
    assert!(info_w.strip_chop);
    assert!(!info_w.defer_strile_load);

    let info_plus = OpenModeInfo::parse("r+", &opts);
    assert!(info_plus.is_write);
    let info_append = OpenModeInfo::parse("a", &opts);
    assert!(info_append.is_write);

    assert_eq!(checked_u64_to_tmsize(1234), Ok(1234));
    assert_eq!(
        checked_u64_to_tmsize(u64::MAX),
        Err(TiffError::Overflow("tmsize_t"))
    );
    assert_eq!(clamp_u64_to_tmsize(42), 42);
    assert_eq!(clamp_u64_to_tmsize(u64::MAX), 0);
    assert_eq!(clamp_u64_to_tmsize(i64::MAX as u64 + 1), 0);
    assert_eq!(clamp_u64_to_tmsize_32(i32::MAX as u64), i32::MAX);
    assert_eq!(clamp_u64_to_tmsize_32(i32::MAX as u64 + 1), 0);
}

#[test]
fn setters_validation_and_builders() {
    let mut layout = StrileLayout::new_stripped(100, 50, 3, 8, 16)
        .with_planar_config(PlanarConfig::Separate)
        .with_photometric(Photometric::Rgb)
        .with_ycbcr_subsampling(2, 2)
        .with_compression(compression::LZW)
        .with_depth(4, 2)
        .with_upsampled(true)
        .with_open_mode("rD", &OpenOptions::default());

    assert_eq!(layout.image_depth, 4);
    assert_eq!(layout.tile_depth, 2);
    assert!(layout.is_upsampled);
    assert!(layout.arrays.is_deferred());
    assert!(layout.set_rows_per_strip(0) == Err(TiffError::InvalidTag(278)));
    assert!(layout.set_rows_per_strip(10).is_ok());
    assert_eq!(layout.rows_per_strip, 10);

    assert!(layout.set_ycbcr_subsampling(0, 2) == Err(TiffError::InvalidTag(530)));
    assert!(layout.set_ycbcr_subsampling(2, 3) == Err(TiffError::InvalidTag(530)));
    assert!(layout.set_ycbcr_subsampling(4, 2).is_ok());

    assert!(layout.set_tile_dimensions(0, 16).is_err());
    assert!(layout.set_tile_dimensions(16, 0).is_err());
    assert!(layout.set_tile_dimensions(15, 16).is_err());
    assert!(layout.set_tile_dimensions(16, 17).is_err());
    assert!(layout.set_tile_dimensions(32, 48).is_ok());
    assert!(layout.is_tiled);
}

#[test]
fn strip_sizes_and_edge_cases() {
    // Zero width/bps/spp
    let mut empty = StrileLayout::default();
    assert_eq!(empty.scanline_size64(), Ok(0));
    assert_eq!(empty.scanline_size(), Ok(0));
    assert_eq!(empty.raster_scanline_size64(), Ok(0));
    assert_eq!(empty.raster_scanline_size(), Ok(0));
    assert_eq!(empty.number_of_strips(), Ok(1)); // ROWSPERSTRIP_UNSET -> 1
    assert_eq!(empty.default_strip_size(0), Ok(8192));
    assert_eq!(empty.default_strip_size(12), Ok(12));
    assert_eq!(empty.default_strip_size(u32::MAX), Ok(8192));
    assert_eq!(STRIP_SIZE_DEFAULT, 8192);

    empty.samples_per_pixel = 0;
    empty.bits_per_sample = 8;
    empty.image_width = 10;
    assert_eq!(empty.scanline_size64(), Ok(0));
    assert_eq!(empty.raster_scanline_size64(), Ok(0));

    // Sub-byte packed scanlines (1, 4, 12 bit)
    let mono1 = StrileLayout::new_stripped(13, 10, 1, 1, 4);
    assert_eq!(mono1.scanline_size64(), Ok(2));
    assert_eq!(mono1.vstrip_size64(0), Ok(0));
    assert_eq!(mono1.vstrip_size64(4), Ok(8));
    assert_eq!(mono1.vstrip_size(4), Ok(8));
    assert_eq!(mono1.strip_size64(), Ok(8));
    assert_eq!(mono1.strip_size(), Ok(8));
    assert_eq!(mono1.number_of_strips(), Ok(3));
    assert_eq!(mono1.expected_strip_size64(0), Ok(8));
    assert_eq!(mono1.expected_strip_size64(2), Ok(4)); // 2 edge rows * 2B
    assert!(mono1.expected_strip_size64(3).is_err());

    let rgb12 = StrileLayout::new_stripped(5, 7, 3, 12, 100);
    // 5 * 3 * 12 = 180 bits -> ceil(180/8) = 23 bytes
    assert_eq!(rgb12.scanline_size64(), Ok(23));
    assert_eq!(rgb12.strip_size64(), Ok(23 * 7));

    // Sub-byte Separate vs Contig raster_scanline_size64
    let sub_contig = StrileLayout::new_stripped(13, 17, 3, 4, 5);
    assert_eq!(sub_contig.raster_scanline_size64(), Ok(20));
    let sub_sep = sub_contig.with_planar_config(PlanarConfig::Separate);
    assert_eq!(sub_sep.scanline_size64(), Ok(7));
    assert_eq!(sub_sep.raster_scanline_size64(), Ok(21));

    // PlanarConfig::Separate
    let mut sep =
        StrileLayout::new_stripped(10, 9, 3, 8, 4).with_planar_config(PlanarConfig::Separate);
    assert_eq!(sep.scanline_size64(), Ok(10));
    assert_eq!(sep.raster_scanline_size64(), Ok(30));
    assert_eq!(sep.strips_per_plane(), Ok(3));
    assert_eq!(sep.number_of_strips(), Ok(9));
    assert_eq!(sep.compute_strip(0, 0), Ok(0));
    assert_eq!(sep.compute_strip(8, 2), Ok(8));
    assert_eq!(sep.compute_strip_checked(8, 2), Ok(8));
    assert!(sep.compute_strip_checked(9, 0).is_err());
    assert!(sep.compute_strip(0, 3).is_err());
    assert_eq!(sep.expected_strip_size64(2), Ok(10)); // last row of plane 0
    assert_eq!(sep.expected_strip_size64(8), Ok(10)); // last row of plane 2

    // Invalid rows_per_strip = 0 paths across all strip methods
    sep.rows_per_strip = 0;
    assert_eq!(sep.strips_per_plane(), Err(TiffError::InvalidTag(278)));
    assert_eq!(sep.number_of_strips(), Err(TiffError::InvalidTag(278)));
    assert_eq!(sep.compute_strip(0, 0), Err(TiffError::InvalidTag(278)));
    assert_eq!(sep.strip_size64(), Err(TiffError::InvalidTag(278)));
    assert_eq!(sep.strip_size(), Err(TiffError::InvalidTag(278)));
    assert_eq!(
        sep.expected_strip_size64(0),
        Err(TiffError::InvalidTag(278))
    );
    assert_eq!(sep.raw_strip_size64(0), Err(TiffError::InvalidTag(278)));
    assert_eq!(sep.raw_strip_size(0), Err(TiffError::InvalidTag(278)));
    assert_eq!(sep.setup_strips(), Err(TiffError::InvalidTag(278)));
    assert_eq!(
        sep.force_strile_array_writing(None),
        Err(TiffError::InvalidTag(278))
    );

    // Overflow checks in strip geometry
    let mut ovf = StrileLayout::new_stripped(u32::MAX, u32::MAX, 3, 8, 1)
        .with_planar_config(PlanarConfig::Separate);
    assert_eq!(
        ovf.number_of_strips(),
        Err(TiffError::Overflow("number_of_strips"))
    );
    assert_eq!(
        ovf.compute_strip(0, 2),
        Err(TiffError::Overflow("compute_strip"))
    );
    ovf.rows_per_strip = 1;
    ovf.image_length = 2;
    ovf.rows_per_strip = ROWSPERSTRIP_UNSET;
    // Construct compute_strip add overflow: sample * per_plane + strip > u32::MAX
    let mut add_ovf =
        StrileLayout::new_stripped(1, u32::MAX, 2, 8, 1).with_planar_config(PlanarConfig::Separate);
    // per_plane = u32::MAX; sample=1 => plane_off = u32::MAX; strip=1 => add overflows
    assert_eq!(
        add_ovf.compute_strip(1, 1),
        Err(TiffError::Overflow("compute_strip"))
    );
    add_ovf.samples_per_pixel = 1;
    add_ovf.bits_per_sample = 64;
    add_ovf.image_width = u32::MAX;
    // scanline = u32::MAX * 8; * u32::MAX overflows u64
    assert_eq!(
        add_ovf.vstrip_size64(u32::MAX),
        Err(TiffError::Overflow("vstrip_size64"))
    );
    // Single scanline <= u64::MAX, check tmsize overflow when > i64::MAX
    let big_vstrip = StrileLayout::new_stripped(0x8000_0000, 0x8000_0000, 2, 8, 1);
    assert_eq!(
        big_vstrip.vstrip_size(0x8000_0000),
        Err(TiffError::Overflow("tmsize_t"))
    );
}

#[test]
fn ycbcr_special_cases_and_overflows() {
    // YCbCr invalid spp & invalid subsampling
    let mut y = StrileLayout::new_stripped(11, 10, 4, 8, 10)
        .with_photometric(Photometric::YCbCr)
        .with_ycbcr_subsampling(2, 2);
    // scanline_size64 falls back to raster when spp != 3
    assert_eq!(y.scanline_size64(), Ok(44));
    // vstrip_size64 rejects spp != 3
    assert_eq!(y.vstrip_size64(1), Err(TiffError::InvalidTag(277)));

    y.samples_per_pixel = 3;
    y.ycbcr_subsampling = [3, 2];
    assert_eq!(y.scanline_size64(), Err(TiffError::InvalidTag(530)));
    assert_eq!(y.scanline_size(), Err(TiffError::InvalidTag(530)));
    assert_eq!(y.default_strip_size(0), Err(TiffError::InvalidTag(530)));
    assert_eq!(y.vstrip_size64(1), Err(TiffError::InvalidTag(530)));
    assert_eq!(y.vstrip_size(1), Err(TiffError::InvalidTag(530)));
    y.arrays.load(vec![8], vec![100], 1).unwrap();
    assert_eq!(
        y.chop_single_uncompressed_strip(),
        Err(TiffError::InvalidTag(530))
    );

    y.ycbcr_subsampling = [2, 2];
    y.image_width = 0;
    assert_eq!(y.scanline_size64(), Ok(0));
    y.image_width = 11;
    y.bits_per_sample = 12;
    assert_eq!(y.vstrip_size64(1), Ok(54));
    assert_eq!(y.scanline_size64(), Ok(27));

    // YCbCr u64 overflow across blocks_y * bytes_per_block_row
    let mut y_ovf = StrileLayout::new_stripped(u32::MAX, u32::MAX, 3, 8, 1)
        .with_photometric(Photometric::YCbCr)
        .with_ycbcr_subsampling(1, 1);
    assert_eq!(
        y_ovf.vstrip_size64(u32::MAX),
        Err(TiffError::Overflow("vstrip_size64"))
    );
    y_ovf.bits_per_sample = 12;
    assert_eq!(
        y_ovf.vstrip_size64(u32::MAX),
        Err(TiffError::Overflow("vstrip_size64"))
    );
}

#[test]
fn strile_arrays_defer_alloc_lookup_and_raw_strip_size() {
    let mut arrays = StrileArrays::new();
    assert_eq!(arrays.state(), StrileState::Uninitialized);
    assert!(arrays.is_empty());
    assert!(!arrays.is_allocated());
    assert!(!arrays.is_deferred());
    assert_eq!(arrays.strips_per_plane(), 0);
    assert!(arrays.offsets().is_empty());
    assert!(arrays.byte_counts().is_empty());
    assert_eq!(arrays.strile_offset_with_err(0), (0, true));
    assert_eq!(arrays.strile_bytecount_with_err(0), (0, true));
    assert!(arrays.set_strile(0, 8, 100).is_err());

    // Defer -> force_allocate with AllocTracker (`max_single` per array, `max_cumulated` total)
    let opts = OpenOptions {
        max_single_mem_alloc: Some(32),
        max_cumulated_mem_alloc: Some(32),
        ..OpenOptions::default()
    };
    let tracker = AllocTracker::new(&opts);
    assert!(arrays.defer().is_ok());
    assert!(arrays.is_deferred());
    // 5 * 8 = 40 > 32 exceeds per-array max_single; 3 * 16 = 48 > 32 exceeds max_cumulated.
    assert!(matches!(
        arrays.force_allocate(5, 5, Some(&tracker)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        arrays.force_allocate(3, 3, Some(&tracker)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    // 2 * 8 = 16 <= 32 per array and 2 * 16 = 32 <= 32 cumulative.
    assert!(arrays.force_allocate(2, 2, Some(&tracker)).is_ok());
    assert!(arrays.is_allocated());
    assert_eq!(arrays.len(), 2);
    assert_eq!(arrays.strips_per_plane(), 2);
    // Cannot defer or force_allocate once already Allocated
    assert!(arrays.defer().is_err());
    assert!(arrays.force_allocate(2, 2, None).is_err());

    // Set and lookup
    assert!(arrays.set_strile(0, 128, 512).is_ok());
    assert!(arrays.set_strile(5, 128, 512).is_err());
    assert_eq!(arrays.strile_offset(0), Ok(128));
    assert_eq!(arrays.strile_bytecount(0), Ok(512));
    assert_eq!(arrays.strile_offset_with_err(0), (128, false));
    assert_eq!(arrays.strile_bytecount_with_err(0), (512, false));
    assert!(arrays.strile_offset(2).is_err());
    assert!(arrays.strile_bytecount(2).is_err());

    // load mismatch
    assert!(arrays.load(vec![1, 2], vec![1], 1).is_err());
    assert!(arrays.load(vec![8, 108], vec![100, 0], 2).is_ok());

    // StrileLayout raw_strip_size & deferred setup_strips
    let mut layout = StrileLayout::new_stripped(100, 2, 1, 8, 1);
    assert_eq!(layout.raw_strip_size64_clamped(0), INVALID_STRILE_SIZE);
    assert!(layout.defer_strile_array_writing().is_ok());
    assert!(layout.setup_strips().is_ok());
    assert!(layout.arrays.is_deferred());
    assert_eq!(layout.arrays.strips_per_plane(), 2);
    assert!(layout.force_strile_array_writing(None).is_ok());
    assert!(layout.set_strile(0, 8, 100).is_ok());
    assert_eq!(layout.strile_offset(0), Ok(8));
    assert_eq!(layout.strile_bytecount(0), Ok(100));
    assert!(layout.strile_offset(2).is_err());
    assert!(layout.strile_bytecount(2).is_err());
    assert_eq!(layout.raw_strip_size64(0), Ok(100));
    assert_eq!(layout.raw_strip_size(0), Ok(100));
    assert!(layout.raw_strip_size64(1).is_err()); // byte count == 0
    assert!(layout.raw_strip_size64(2).is_err()); // strip >= nstrips

    // Tiled defer/setup_strips
    let mut tiled = StrileLayout::new_tiled(32, 32, 16, 16, 1, 8);
    assert!(tiled.expected_strip_size64(0).is_err());
    assert!(tiled.defer_strile_array_writing().is_ok());
    assert!(tiled.setup_strips().is_ok());
    assert!(tiled.force_strile_array_writing(None).is_ok());
    assert_eq!(tiled.arrays.len(), 4);
    assert!(tiled.setup_strips().is_ok());
}

#[test]
fn strip_chop_edge_cases() {
    // Tight budget (16 B < 3 * 16 B) cleanly skips chop; sufficient budget (64 B) chops cleanly.
    let mut layout = StrileLayout::new_stripped(100, 200, 1, 8, 200);
    layout.arrays.load(vec![8], vec![20_000], 1).unwrap();
    let too_tight_opts = OpenOptions {
        max_single_mem_alloc: Some(16),
        ..OpenOptions::default()
    };
    let tight_tracker = AllocTracker::new(&too_tight_opts);
    assert_eq!(
        layout.chop_single_uncompressed_strip_with_tracker(None, Some(&tight_tracker)),
        Ok(false)
    );
    let fit_opts = OpenOptions {
        max_single_mem_alloc: Some(64),
        ..OpenOptions::default()
    };
    let tracker = AllocTracker::new(&fit_opts);
    assert_eq!(
        layout.chop_single_uncompressed_strip_with_tracker(None, Some(&tracker)),
        Ok(true)
    );
    assert_eq!(layout.rows_per_strip, 81);
    assert_eq!(layout.arrays.byte_counts(), &[8100, 8100, 3800]);

    // Truncated single strip still chops with estimated byte counts (matching C ChopUpSingleUncompressedStrip).
    let mut layout_clamp = StrileLayout::new_stripped(100, 200, 1, 8, 200);
    layout_clamp.arrays.load(vec![8], vec![20_000], 1).unwrap();
    assert_eq!(
        layout_clamp.chop_single_uncompressed_strip_with_tracker(Some(10_000), None),
        Ok(true)
    );
    assert_eq!(layout_clamp.rows_per_strip, 81);
    assert_eq!(layout_clamp.arrays.byte_counts(), &[8100, 8100, 3800]);

    // Offset overflow on chop
    let mut ovf_off = StrileLayout::new_stripped(100, 200, 1, 8, 200);
    ovf_off
        .arrays
        .load(vec![u64::MAX - 100], vec![20_000], 1)
        .unwrap();
    assert_eq!(
        ovf_off.chop_single_uncompressed_strip(),
        Err(TiffError::Overflow("strip_chop offset"))
    );

    // Large scanline > u32::MAX in default_strip_size & chop_single_uncompressed_strip
    let wide_4gb = StrileLayout::new_stripped(0x8000_0000, 10, 3, 8, 10);
    assert_eq!(wide_4gb.default_strip_size(0), Ok(1));
    let mut wide_chop = wide_4gb.clone();
    wide_chop
        .arrays
        .load(vec![8], vec![64_424_509_440], 1)
        .unwrap();
    assert_eq!(wide_chop.chop_single_uncompressed_strip(), Ok(true));
    assert_eq!(wide_chop.rows_per_strip, 1);
    assert_eq!(wide_chop.number_of_strips(), Ok(10));

    // Zero row_block_bytes (width = 0) -> false
    let mut w0 = StrileLayout::new_stripped(0, 200, 1, 8, 200);
    w0.arrays.load(vec![8], vec![0], 1).unwrap();
    assert_eq!(w0.chop_single_uncompressed_strip(), Ok(false));

    // Overflow on chop expected_total (huge width & huge length)
    let mut ovf_chop = StrileLayout::new_stripped(u32::MAX, u32::MAX, 1, 64, u32::MAX);
    ovf_chop.arrays.load(vec![8], vec![100], 1).unwrap();
    assert_eq!(
        ovf_chop.chop_single_uncompressed_strip(),
        Err(TiffError::Overflow("vstrip_size64"))
    );

    // Non-eligible (compressed, planar separate, disabled, already multi-strip)
    let mut comp =
        StrileLayout::new_stripped(100, 200, 1, 8, 200).with_compression(compression::PACKBITS);
    comp.arrays.load(vec![8], vec![20_000], 1).unwrap();
    assert_eq!(comp.chop_single_uncompressed_strip(), Ok(false));
}

#[test]
fn tiles_2d_3d_ycbcr_and_error_paths() {
    // Non-tiled defaults
    let not_tiled = StrileLayout::default();
    assert_eq!(not_tiled.tile_row_size64(), Ok(0));
    assert_eq!(not_tiled.vtile_slice_size64(1), Ok(0));
    assert_eq!(not_tiled.number_of_tiles(), Ok(0));
    assert!(not_tiled.tile_grid_dims().is_err());
    assert!(not_tiled.compute_tile(0, 0, 0, 0).is_err());

    // Zero image dims with valid tile dims -> compute_tile error
    let zero_img = StrileLayout::new_tiled(0, 0, 16, 16, 1, 8);
    assert!(zero_img.compute_tile(0, 0, 0, 0).is_err());

    // Zero tile_depth -> vtile_size64 error
    let zero_td = StrileLayout::new_tiled(32, 32, 16, 16, 1, 8).with_depth(4, 0);
    assert!(zero_td.vtile_size64(16).is_err());
    assert!(zero_td.vtile_size(16).is_err());
    assert!(zero_td.tile_size().is_err());
    assert!(zero_td.tile_grid_dims().is_err());

    // Tiled YCbCr: tile_row_size matches C TIFFTileRowSize64 (ignores subsampling),
    // while tile_size rejects invalid YCbCr subsampling / spp.
    let bad_yt = StrileLayout::new_tiled(32, 32, 16, 16, 4, 8).with_photometric(Photometric::YCbCr);
    assert_eq!(bad_yt.tile_row_size(), Ok(64));
    assert_eq!(bad_yt.tile_size(), Err(TiffError::InvalidTag(277)));
    let contig_tile = StrileLayout::new_tiled(32, 32, 16, 16, 3, 8);
    assert!(contig_tile.check_tile_checked(0, 0, 0, 99).is_ok());

    // 3D volumetric tiled layout (Contig and Separate)
    let t3d = StrileLayout::new_tiled(35, 20, 16, 16, 3, 8)
        .with_depth(5, 2)
        .with_planar_config(PlanarConfig::Separate);
    assert_eq!(t3d.tile_row_size64(), Ok(16));
    assert_eq!(t3d.tile_row_size(), Ok(16));
    assert_eq!(t3d.vtile_slice_size64(16), Ok(256));
    assert_eq!(t3d.tile_slice_size64(), Ok(256));
    assert_eq!(t3d.vtile_size64(16), Ok(512));
    assert_eq!(t3d.vtile_size(16), Ok(512));
    assert_eq!(t3d.tile_size64(), Ok(512));
    assert_eq!(t3d.tile_size(), Ok(512));
    assert_eq!(t3d.number_of_tiles(), Ok(54));
    assert_eq!(t3d.number_of_striles(), Ok(54));
    assert_eq!(t3d.number_of_strips(), Ok(3));
    assert_eq!(t3d.compute_tile(17, 16, 3, 2), Ok(46));
    assert!(t3d.check_tile(34, 19, 4, 2));
    assert!(!t3d.check_tile(35, 0, 0, 0));
    assert!(!t3d.check_tile(0, 20, 0, 0));
    assert!(!t3d.check_tile(0, 0, 5, 0));
    assert!(!t3d.check_tile(0, 0, 0, 3));
    assert!(t3d.check_tile_checked(34, 19, 4, 2).is_ok());
    assert!(t3d.check_tile_checked(35, 0, 0, 0).is_err());
    assert!(t3d.check_tile_checked(0, 20, 0, 0).is_err());
    assert!(t3d.check_tile_checked(0, 0, 5, 0).is_err());
    assert!(t3d.check_tile_checked(0, 0, 0, 3).is_err());
    assert!(t3d.compute_tile(0, 0, 0, 3).is_err());

    // YCbCr tiled
    let yt = StrileLayout::new_tiled(32, 32, 16, 16, 3, 8)
        .with_photometric(Photometric::YCbCr)
        .with_ycbcr_subsampling(2, 2)
        .with_depth(4, 2);
    assert_eq!(yt.tile_row_size64(), Ok(48));
    assert_eq!(yt.tile_slice_size64(), Ok(384));
    assert_eq!(yt.tile_size64(), Ok(768));

    // Default tile size rounding
    assert_eq!(
        StrileLayout::default_tile_size(0, 0),
        (TILE_SIZE_DEFAULT, TILE_SIZE_DEFAULT)
    );
    assert_eq!(StrileLayout::default_tile_size(1, 17), (16, 32));
    assert_eq!(
        StrileLayout::default_tile_size(0x7FFF_FFF1, 0x8000_0000),
        (0x8000_0000, 256)
    );

    // Tile count & size overflows
    let ovf_tiles = StrileLayout::new_tiled(u32::MAX, u32::MAX, 1, 1, 2, 8)
        .with_planar_config(PlanarConfig::Separate);
    assert_eq!(
        ovf_tiles.tiles_per_plane(),
        Err(TiffError::Overflow("tiles_per_plane"))
    );
    assert_eq!(
        ovf_tiles.number_of_tiles(),
        Err(TiffError::Overflow("tiles_per_plane"))
    );
    assert_eq!(
        ovf_tiles.number_of_striles(),
        Err(TiffError::Overflow("tiles_per_plane"))
    );
    assert_eq!(
        ovf_tiles.compute_tile(0, 0, 0, 1),
        Err(TiffError::Overflow("compute_tile"))
    );
    let ovf_sep_tiles = StrileLayout::new_tiled(0x8000_0000, 1, 1, 1, 2, 8)
        .with_planar_config(PlanarConfig::Separate);
    assert_eq!(
        ovf_sep_tiles.number_of_tiles(),
        Err(TiffError::Overflow("number_of_tiles"))
    );
    assert_eq!(
        ovf_sep_tiles.number_of_striles(),
        Err(TiffError::Overflow("number_of_tiles"))
    );
    assert_eq!(
        ovf_sep_tiles.compute_tile(0, 0, 0, 2),
        Err(TiffError::OutOfBounds(String::from(
            "sample 2 out of range, max 2"
        )))
    );
    let ovf_plane_mul = StrileLayout::new_tiled(0x8000_0000, 1, 1, 1, 3, 8)
        .with_planar_config(PlanarConfig::Separate);
    assert_eq!(
        ovf_plane_mul.compute_tile(0, 0, 0, 2),
        Err(TiffError::Overflow("compute_tile"))
    );
    let ovf_in_plane = StrileLayout::new_tiled(u32::MAX, 1, 1, 1, 1, 8);
    assert_eq!(
        ovf_in_plane.compute_tile(1, 1, 0, 0),
        Err(TiffError::Overflow("compute_tile"))
    );

    let ovf_vtile =
        StrileLayout::new_tiled(u32::MAX, u32::MAX, u32::MAX, u32::MAX, 1, 64).with_depth(2, 2);
    assert_eq!(
        ovf_vtile.vtile_slice_size64(u32::MAX),
        Err(TiffError::Overflow("vtile_slice_size64"))
    );
    assert_eq!(
        ovf_vtile.vtile_size64(u32::MAX),
        Err(TiffError::Overflow("vtile_slice_size64"))
    );
    let ovf_3d_tile =
        StrileLayout::new_tiled(0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000, 1, 8)
            .with_depth(16, 16);
    assert_eq!(
        ovf_3d_tile.tile_size64(),
        Err(TiffError::Overflow("vtile_size64"))
    );
}

#[test]
fn safe_s1t11_strip_chop_cumulated_and_tilerow_ycbcr() {
    // SAFE-S1T11-R1-001: 1-byte StripByteCounts with huge ImageLength must NOT chop or OOM.
    let small_opts = OpenOptions {
        max_single_mem_alloc: Some(32 * 1024 * 1024),
        max_cumulated_mem_alloc: Some(64 * 1024),
        strip_chop: true,
        ..OpenOptions::default()
    };
    let tracker = AllocTracker::new(&small_opts);
    for huge_len in [1_000_000u32, u32::MAX] {
        let mut bomb = StrileLayout::new_stripped(8192, huge_len, 1, 8, u32::MAX);
        bomb.arrays.load(vec![8], vec![1], 1).unwrap();
        assert_eq!(
            bomb.chop_single_uncompressed_strip_with_tracker(Some(114), Some(&tracker)),
            Ok(false)
        );
        assert_eq!(bomb.arrays.len(), 1);
    }

    // StrileArrays::allocate and grow_strips enforce max_cumulated_mem_alloc.
    let tight_cum = OpenOptions {
        max_single_mem_alloc: None,
        max_cumulated_mem_alloc: Some(1024),
        ..OpenOptions::default()
    };
    let tight_tracker = AllocTracker::new(&tight_cum);
    let mut arr = StrileArrays::new();
    assert!(matches!(
        arr.allocate(100, 100, Some(&tight_tracker)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    arr.allocate(16, 16, Some(&tight_tracker)).unwrap();
    assert!(matches!(
        arr.grow_strips(100, 100, Some(&tight_tracker)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // SPEC-S1T11-001: tile_row_size64 matches C TIFFTileRowSize64 for YCbCr [4, 2] and [2, 2].
    for (h, v) in [(2u16, 2u16), (4u16, 2u16), (4u16, 4u16)] {
        let yt = StrileLayout::new_tiled(32, 32, 16, 16, 3, 8)
            .with_photometric(Photometric::YCbCr)
            .with_ycbcr_subsampling(h, v);
        assert_eq!(yt.tile_row_size64(), Ok(48));
    }

    // set_tracker_checked re-attached to the same Arc fails cleanly when free budget < live_bytes.
    let same_t = std::sync::Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(64),
        max_cumulated_mem_alloc: Some(64),
        ..OpenOptions::default()
    }));
    let mut same_arr = StrileArrays::new();
    same_arr.set_tracker(std::sync::Arc::clone(&same_t));
    same_arr.load(vec![1; 4], vec![2; 4], 4).unwrap();
    same_arr.release_budget();
    let _hold = same_t.try_alloc(32).unwrap();
    assert!(
        same_arr
            .set_tracker_checked(std::sync::Arc::clone(&same_t))
            .is_err()
    );

    // Exercise collapse_uniform_per_sample across all TagValue numeric types in integration crate.
    let mut uniform_vals = [
        TagValue::Bytes(vec![5, 5]),
        TagValue::Undefined(vec![5, 5]),
        TagValue::SBytes(vec![-5, -5]),
        TagValue::Shorts(vec![5, 5]),
        TagValue::SShorts(vec![-5, -5]),
        TagValue::Longs(vec![5, 5]),
        TagValue::Ifds(vec![5, 5]),
        TagValue::SLongs(vec![-5, -5]),
        TagValue::Long8s(vec![5, 5]),
        TagValue::Ifd8s(vec![5, 5]),
        TagValue::SLong8s(vec![-5, -5]),
        TagValue::Floats(vec![1.5, 1.5]),
        TagValue::Doubles(vec![2.5, 2.5]),
        TagValue::Rationals(vec![Rational::new(3, 2), Rational::new(3, 2)]),
        TagValue::SRationals(vec![SRational::new(-3, 2), SRational::new(-3, 2)]),
        TagValue::Ascii(String::from("ok")),
    ];
    for v in &mut uniform_vals {
        assert!(collapse_uniform_per_sample(v));
    }
    let mut distinct_vals = [
        TagValue::Bytes(vec![1, 2]),
        TagValue::SBytes(vec![1, 2]),
        TagValue::Shorts(vec![1, 2]),
        TagValue::SShorts(vec![1, 2]),
        TagValue::Longs(vec![1, 2]),
        TagValue::SLongs(vec![1, 2]),
        TagValue::Long8s(vec![1, 2]),
        TagValue::SLong8s(vec![1, 2]),
        TagValue::Floats(vec![1.0, 2.0]),
        TagValue::Doubles(vec![1.0, 2.0]),
        TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(3, 2)]),
        TagValue::SRationals(vec![SRational::new(1, 2), SRational::new(3, 2)]),
    ];
    for v in &mut distinct_vals {
        assert!(!collapse_uniform_per_sample(v));
    }
}
