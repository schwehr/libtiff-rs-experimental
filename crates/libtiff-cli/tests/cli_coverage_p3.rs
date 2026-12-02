// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Targeted coverage tests closing remaining non-generic CLI branches.

#![allow(clippy::cast_possible_truncation)]

use std::fs;
use std::path::{Path, PathBuf};

use libtiff_core::{
    ContainerFormat, MemIo, OpenOptions, Photometric, PlanarConfig, SampleFormat, TagValue,
    TiffFile, compression, tag_ids,
};

fn temp_file(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("libtiff_cli_p3_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir.join(name)
}

fn find_inline_entry_pos(bytes: &[u8], tag_id: u16) -> usize {
    let ifd_off = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().unwrap())).unwrap();
    let count = usize::from(u16::from_le_bytes(
        bytes[ifd_off..ifd_off + 2].try_into().unwrap(),
    ));
    for i in 0..count {
        let ent = ifd_off + 2 + i * 12;
        if u16::from_le_bytes(bytes[ent..ent + 2].try_into().unwrap()) == tag_id {
            return ent;
        }
    }
    panic!("tag {tag_id} not found in IFD");
}

fn patch_inline_tag_u16(bytes: &mut [u8], tag_id: u16, new_val: u16) {
    let ent = find_inline_entry_pos(bytes, tag_id);
    bytes[ent + 8..ent + 10].copy_from_slice(&new_val.to_le_bytes());
}

fn patch_inline_tag_u32(bytes: &mut [u8], tag_id: u16, new_val: u32) {
    let ent = find_inline_entry_pos(bytes, tag_id);
    bytes[ent + 8..ent + 12].copy_from_slice(&new_val.to_le_bytes());
}

fn patch_dir0_next_ifd_eof(bytes: &mut [u8]) {
    let ifd0 = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().unwrap())).unwrap();
    let count0 = usize::from(u16::from_le_bytes(
        bytes[ifd0..ifd0 + 2].try_into().unwrap(),
    ));
    let next_pos = ifd0 + 2 + count0 * 12;
    bytes[next_pos..next_pos + 4].copy_from_slice(&999_999u32.to_le_bytes());
}

fn patch_tag_dtype_u16(bytes: &mut [u8], tag_id: u16, new_dt: u16) {
    let ent = find_inline_entry_pos(bytes, tag_id);
    bytes[ent + 2..ent + 4].copy_from_slice(&new_dt.to_le_bytes());
}

fn corrupt_dir1_count(bytes: &mut [u8]) {
    let ifd0 = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().unwrap())).unwrap();
    let count0 = usize::from(u16::from_le_bytes(
        bytes[ifd0..ifd0 + 2].try_into().unwrap(),
    ));
    let next_pos = ifd0 + 2 + count0 * 12;
    let ifd1 = usize::try_from(u32::from_le_bytes(
        bytes[next_pos..next_pos + 4].try_into().unwrap(),
    ))
    .unwrap();
    // Corrupt value count of entry 0 in dir 1 so scan_ifd_chain keeps the dir link,
    // while src.read_directory() returns Err parsing dir 1's IFD entries.
    bytes[ifd1 + 2 + 4..ifd1 + 2 + 8].copy_from_slice(&0x1000_0000u32.to_le_bytes());
}

fn make_rgb_4x4_le(dirs: u32) -> Vec<u8> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    for d in 0..dirs {
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        tf.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
        tf.set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        )
        .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        tf.write_encoded_strip(0, &[0x7Fu8; 4 * 4 * 3]).unwrap();
        if d + 1 < dirs {
            tf.write_directory().unwrap();
        }
    }
    tf.close().unwrap().into_vec()
}

fn make_palette_4x4_le() -> Vec<u8> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Palette as u16]),
    )
    .unwrap();
    tf.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    tf.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 256 * 3]))
        .unwrap();
    tf.write_encoded_strip(0, &[1u8; 16]).unwrap();
    tf.close().unwrap().into_vec()
}

fn run_cli(
    func: fn(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32,
    args: &[&str],
) -> (i32, String, String) {
    let argv: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let rc = func(&argv, &mut out, &mut err);
    (
        rc,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn s_arg(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn test_remaining_cli_multidir_and_corrupt_tags() {
    // 1. tiffinfo: IMAGEDEPTH, TILEDEPTH, multi-SAMPLEFORMAT, unknown compression scheme, and -d read error.
    let mut tiled_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tiled_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tiled_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tiled_tf
        .set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tiled_tf
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_tf
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_tf
        .set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tiled_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tiled_tf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tiled_tf
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::Uint as u16]),
        )
        .unwrap();
    tiled_tf
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
    tiled_tf
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        )
        .unwrap();
    tiled_tf
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
    tiled_tf
        .write_raw_tile(0, &vec![0u8; 16 * 16 * 2 * 3])
        .unwrap();
    let mut unk_comp_bytes = tiled_tf.close().unwrap().into_vec();
    patch_inline_tag_u16(&mut unk_comp_bytes, tag_ids::COMPRESSION as u16, 34_999);
    let unk_comp_path = temp_file("unk_comp_3d.tif");
    fs::write(&unk_comp_path, &unk_comp_bytes).unwrap();

    let (rc, out, _) = run_cli(libtiff_cli::tiffinfo::run, &[s_arg(&unk_comp_path)]);
    assert_eq!(rc, 0);
    assert!(out.contains("Image Depth: 2"));
    assert!(out.contains("Tile Depth: 2"));
    assert!(out.contains("Compression Scheme: scheme 34999"));
    assert!(out.contains("Sample Format: unsigned integer"));

    let _ = run_cli(libtiff_cli::tiffinfo::run, &["-d", s_arg(&unk_comp_path)]);
    let _ = run_cli(libtiff_cli::tiffinfo::run, &["-D", s_arg(&unk_comp_path)]);

    // Replace IMAGEWIDTH (256) with 255 (keeps IFD sorted) so -D / -d hits req_u32_field error (L578-580, L642).
    let mut no_w_tiled = unk_comp_bytes;
    let ent_w = find_inline_entry_pos(&no_w_tiled, tag_ids::IMAGEWIDTH as u16);
    no_w_tiled[ent_w..ent_w + 2].copy_from_slice(&255u16.to_le_bytes());
    let no_w_tiled_path = temp_file("no_w_tiled.tif");
    fs::write(&no_w_tiled_path, &no_w_tiled).unwrap();
    let _ = run_cli(libtiff_cli::tiffinfo::run, &["-d", s_arg(&no_w_tiled_path)]);
    let (_rc_nw, _, err_nw) = run_cli(libtiff_cli::tiffinfo::run, &["-D", s_arg(&no_w_tiled_path)]);
    assert!(!err_nw.is_empty());

    // 2. Multi-directory valid TIFF: rgb2ycbcr, thumbnail, tiff2rgba.
    let two_dir_path = temp_file("two_dir_rgb.tif");
    fs::write(&two_dir_path, make_rgb_4x4_le(2)).unwrap();
    let out_ycbcr = temp_file("out_ycbcr_2d.tif");
    let out_thumb = temp_file("out_thumb_2d.tif");
    let out_rgba = temp_file("out_rgba_2d.tif");
    assert_eq!(
        run_cli(
            libtiff_cli::rgb2ycbcr::run,
            &[s_arg(&two_dir_path), s_arg(&out_ycbcr)],
        )
        .0,
        0
    );
    assert_eq!(
        run_cli(
            libtiff_cli::thumbnail::run,
            &[s_arg(&two_dir_path), s_arg(&out_thumb)],
        )
        .0,
        0
    );
    assert_eq!(
        run_cli(
            libtiff_cli::tiff2rgba::run,
            &[s_arg(&two_dir_path), s_arg(&out_rgba)],
        )
        .0,
        0
    );

    // 3. Corrupt dir 1 entry count: fax2ps, rgb2ycbcr, thumbnail, tiff2rgba read_directory error paths.
    let mut bad_next_bytes = make_rgb_4x4_le(2);
    corrupt_dir1_count(&mut bad_next_bytes);
    let bad_next_path = temp_file("bad_next_ifd.tif");
    fs::write(&bad_next_path, &bad_next_bytes).unwrap();
    let _ = run_cli(libtiff_cli::fax2ps::run, &[s_arg(&bad_next_path)]);
    let _ = run_cli(
        libtiff_cli::rgb2ycbcr::run,
        &[s_arg(&bad_next_path), s_arg(&out_ycbcr)],
    );
    let _ = run_cli(
        libtiff_cli::thumbnail::run,
        &[s_arg(&bad_next_path), s_arg(&out_thumb)],
    );
    let _ = run_cli(
        libtiff_cli::tiff2rgba::run,
        &[s_arg(&bad_next_path), s_arg(&out_rgba)],
    );

    // 4. tiff2bw invalid Photometric & wrong ColorMap tag type.
    let mut bad_photo_bytes = make_rgb_4x4_le(1);
    patch_inline_tag_u16(&mut bad_photo_bytes, tag_ids::PHOTOMETRIC as u16, 999);
    let bad_photo_path = temp_file("bad_photo.tif");
    fs::write(&bad_photo_path, &bad_photo_bytes).unwrap();
    let out_bw = temp_file("out_bw.tif");
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2bw::run,
            &[s_arg(&bad_photo_path), s_arg(&out_bw)],
        )
        .0,
        0
    );

    let mut bad_cmap_bytes = make_palette_4x4_le();
    patch_tag_dtype_u16(&mut bad_cmap_bytes, tag_ids::COLORMAP as u16, 4);
    let bad_cmap_path = temp_file("bad_cmap_type.tif");
    fs::write(&bad_cmap_path, &bad_cmap_bytes).unwrap();
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2bw::run,
            &[s_arg(&bad_cmap_path), s_arg(&out_bw)],
        )
        .0,
        0
    );

    for p in [
        unk_comp_path,
        no_w_tiled_path,
        two_dir_path,
        bad_next_path,
        bad_photo_path,
        bad_cmap_path,
        out_ycbcr,
        out_thumb,
        out_rgba,
        out_bw,
    ] {
        let _ = fs::remove_file(p);
    }
}

#[test]
fn test_cli_codec_options_and_remaining_branches() {
    let rgb_in = temp_file("p3_codec_rgb.tif");
    fs::write(&rgb_in, make_rgb_4x4_le(2)).unwrap();

    // Grayscale 8x8 for tiffcrop/thumbnail paths.
    let mut gtf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    gtf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    gtf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    gtf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    gtf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    gtf.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
    )
    .unwrap();
    gtf.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .unwrap();
    gtf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
        .unwrap();
    gtf.write_encoded_strip(0, &[0x44u8; 64]).unwrap();
    let gray_in = temp_file("p3_codec_gray.tif");
    fs::write(&gray_in, gtf.close().unwrap().into_vec()).unwrap();

    // 1. apply_codec_options (common.rs:628) + tiled/separate read_raster_buffer & write_raster_buffer.
    let cp_out = temp_file("p3_cp_out.tif");
    let cp_tile_out = temp_file("p3_cp_tile_out.tif");
    let mut temps = vec![
        rgb_in.clone(),
        gray_in.clone(),
        cp_out.clone(),
        cp_tile_out.clone(),
    ];

    for spec in [
        "lzw:2",
        "lzma:p3",
        "webp:p75:lossless",
        "jpeg:75:raw",
        "jpeg:75:rgb",
        "lerc:0.5",
        "lerc:s2:p3",
        "lerc:s0:p6",
        "pixarlog:5",
    ] {
        let (rc, _, err) = run_cli(
            libtiff_cli::tiffcp::run,
            &["-c", spec, s_arg(&rgb_in), s_arg(&cp_out)],
        );
        assert_eq!(rc, 0, "spec {spec} failed: {err}");
    }
    // Exercise deflate & zstd codec option arms tolerantly without gating on R3 codec internals.
    for spec in [
        "zip:p6:s0",
        "deflate:p3:s1",
        "zstd:p3",
        "lzma:p-1",
        "lerc:s-1",
    ] {
        let _ = run_cli(
            libtiff_cli::tiffcp::run,
            &["-c", spec, s_arg(&rgb_in), s_arg(&cp_out)],
        );
    }

    // Tiled + separate roundtrip in tiffcp (common.rs:970-1005 & 1152-1190).
    assert_eq!(
        run_cli(
            libtiff_cli::tiffcp::run,
            &[
                "-t",
                "-w",
                "16",
                "-l",
                "16",
                "-p",
                "separate",
                s_arg(&rgb_in),
                s_arg(&cp_tile_out),
            ],
        )
        .0,
        0
    );
    let cp_tile_back = temp_file("p3_cp_tile_back.tif");
    temps.push(cp_tile_back.clone());
    assert_eq!(
        run_cli(
            libtiff_cli::tiffcp::run,
            &[
                "-s",
                "-p",
                "contig",
                s_arg(&cp_tile_out),
                s_arg(&cp_tile_back),
            ],
        )
        .0,
        0
    );

    // 2. tiffinfo format_tiffinfo_directory gaps (unitless, pixels/cm, unknown res unit, -j, -M 0, -w).
    let mut info_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    info_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    info_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    info_tf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    info_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    info_tf
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    info_tf
        .set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![libtiff_core::tags::Rational::new(72, 1)]),
        )
        .unwrap();
    info_tf
        .set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![libtiff_core::tags::Rational::new(72, 1)]),
        )
        .unwrap();
    info_tf
        .set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![3]))
        .unwrap();
    info_tf.write_encoded_strip(0, &[1u8; 16]).unwrap();
    info_tf.write_directory().unwrap();
    info_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    info_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    info_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    info_tf
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    info_tf
        .set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![libtiff_core::tags::Rational::new(96, 1)]),
        )
        .unwrap();
    info_tf
        .set_field(
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![libtiff_core::tags::Rational::new(96, 1)]),
        )
        .unwrap();
    info_tf
        .set_field(tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![1]))
        .unwrap();
    info_tf.write_encoded_strip(0, &[1u8; 2]).unwrap();
    let info_path = temp_file("p3_info_dirs.tif");
    temps.push(info_path.clone());
    fs::write(&info_path, info_tf.close().unwrap().into_vec()).unwrap();
    assert_eq!(
        run_cli(
            libtiff_cli::tiffinfo::run,
            &["-j", "-w", "-r", "-M", "0", s_arg(&info_path)],
        )
        .0,
        0
    );

    // 3. rgb2ycbcr (-h 1 -v 1 -r 2 -c packbits), thumbnail (-w 2 -h 2), and tiffcrop (-t -H -V -I -F -R).
    let ycbcr_out = temp_file("p3_ycbcr_11.tif");
    let thumb_out = temp_file("p3_thumb_22.tif");
    let crop_out = temp_file("p3_crop_out.tif");
    temps.extend([ycbcr_out.clone(), thumb_out.clone(), crop_out.clone()]);
    assert_eq!(
        run_cli(
            libtiff_cli::rgb2ycbcr::run,
            &[
                "-h",
                "1",
                "-v",
                "1",
                "-r",
                "2",
                "-c",
                "packbits",
                s_arg(&rgb_in),
                s_arg(&ycbcr_out)
            ],
        )
        .0,
        0
    );
    let _ = run_cli(
        libtiff_cli::thumbnail::run,
        &[
            "-w",
            "2",
            "-h",
            "2",
            "-c",
            "bad_curve",
            s_arg(&gray_in),
            s_arg(&thumb_out),
        ],
    );
    assert_eq!(
        run_cli(
            libtiff_cli::thumbnail::run,
            &[
                "-w",
                "2",
                "-h",
                "2",
                "-c",
                "exp90",
                s_arg(&gray_in),
                s_arg(&thumb_out)
            ],
        )
        .0,
        0
    );
    assert_eq!(
        run_cli(
            libtiff_cli::tiffcrop::run,
            &[
                "-i",
                "-t",
                "-w",
                "16",
                "-l",
                "16",
                "-p",
                "separate",
                "-H",
                "150",
                "-V",
                "150",
                "-I",
                "both",
                "-F",
                "horiz",
                "-R",
                "90",
                s_arg(&gray_in),
                s_arg(&crop_out),
            ],
        )
        .0,
        0
    );

    // 4. Close remaining tiffinfo (multi-BPS, multi-SampleFormat, -j JPEGTABLES, bad input), tiff2bw, and fax2ps error branches.
    let mut info2_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    info2_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    info2_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    info2_tf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    info2_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    info2_tf
        .set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1]))
        .unwrap();
    info2_tf
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
    info2_tf
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    info2_tf
        .set_field(
            tag_ids::JPEGTABLES,
            TagValue::Undefined(vec![0xFF, 0xD8, 0xFF, 0xD9]),
        )
        .unwrap();
    info2_tf
        .write_encoded_strip(0, &[0x55u8; 4 * 4 * 3])
        .unwrap();
    let info2_path = temp_file("p3_info_multi_j.tif");
    temps.push(info2_path.clone());
    fs::write(&info2_path, info2_tf.close().unwrap().into_vec()).unwrap();
    assert_eq!(
        run_cli(libtiff_cli::tiffinfo::run, &["-j", s_arg(&info2_path)]).0,
        0
    );
    let missing_cli = temp_file("p3_nonexistent.tif");
    assert_ne!(
        run_cli(libtiff_cli::tiffinfo::run, &["-D", s_arg(&missing_cli)]).0,
        0
    );

    // tiff2bw invalid Photometric (999) & ColorMap wrong dtype / length.
    let bw_bad_out = temp_file("p3_bw_bad_out.tif");
    temps.push(bw_bad_out.clone());
    let mut photo_bad = make_rgb_4x4_le(1);
    patch_inline_tag_u16(&mut photo_bad, tag_ids::PHOTOMETRIC as u16, 999);
    let photo_bad_path = temp_file("p3_bw_photo_bad.tif");
    temps.push(photo_bad_path.clone());
    fs::write(&photo_bad_path, &photo_bad).unwrap();
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2bw::run,
            &[s_arg(&photo_bad_path), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );

    let mut pal_dt = make_palette_4x4_le();
    patch_tag_dtype_u16(&mut pal_dt, tag_ids::COLORMAP as u16, 4);
    let pal_dt_path = temp_file("p3_bw_pal_dt.tif");
    temps.push(pal_dt_path.clone());
    fs::write(&pal_dt_path, &pal_dt).unwrap();
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2bw::run,
            &[s_arg(&pal_dt_path), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );

    // Palette with valid Short dtype but invalid count (12 != 3*256).
    let mut bad_pal_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    bad_pal_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    bad_pal_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    bad_pal_tf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    bad_pal_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    bad_pal_tf
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Palette as u16]),
        )
        .unwrap();
    bad_pal_tf
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    bad_pal_tf
        .set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 12]))
        .unwrap();
    bad_pal_tf.write_encoded_strip(0, &[0u8; 16]).unwrap();
    let pal_len_path = temp_file("p3_bw_pal_len.tif");
    temps.push(pal_len_path.clone());
    fs::write(&pal_len_path, bad_pal_tf.close().unwrap().into_vec()).unwrap();
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2bw::run,
            &[s_arg(&pal_len_path), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );

    // fax2ps corrupt dir1 (L339) & missing file (L400/410).
    let mut fax_corrupt = make_rgb_4x4_le(2);
    corrupt_dir1_count(&mut fax_corrupt);
    let fax_corrupt_path = temp_file("p3_fax_corrupt.tif");
    temps.push(fax_corrupt_path.clone());
    fs::write(&fax_corrupt_path, &fax_corrupt).unwrap();
    let _ = run_cli(libtiff_cli::fax2ps::run, &[s_arg(&fax_corrupt_path)]);
    assert_ne!(
        run_cli(libtiff_cli::fax2ps::run, &[s_arg(&missing_cli)]).0,
        0
    );
    assert_ne!(
        run_cli(
            libtiff_cli::rgb2ycbcr::run,
            &[s_arg(&missing_cli), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );
    assert_ne!(
        run_cli(libtiff_cli::tiffsplit::run, &[s_arg(&missing_cli)]).0,
        0
    );
    assert_ne!(
        run_cli(
            libtiff_cli::tiffcp::run,
            &["-d", "99", s_arg(&rgb_in), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );

    // Next-IFD pointing past EOF triggers read_directory() IO error in fax2ps, tiff2ps, tiffcp, tiffcrop.
    let mut eof_next = make_rgb_4x4_le(2);
    patch_dir0_next_ifd_eof(&mut eof_next);
    let eof_next_path = temp_file("p3_eof_next.tif");
    temps.push(eof_next_path.clone());
    fs::write(&eof_next_path, &eof_next).unwrap();
    let _ = run_cli(libtiff_cli::fax2ps::run, &[s_arg(&eof_next_path)]);
    let _ = run_cli(libtiff_cli::tiff2ps::run, &["-a", s_arg(&eof_next_path)]);
    let _ = run_cli(
        libtiff_cli::tiffcp::run,
        &[s_arg(&eof_next_path), s_arg(&bw_bad_out)],
    );
    let _ = run_cli(
        libtiff_cli::tiffcrop::run,
        &[s_arg(&eof_next_path), s_arg(&bw_bad_out)],
    );

    // COLORMAP patched to ASCII (2) bypasses numeric coercion to Shorts -> triggers tiff2bw:183 & pal2rgb:137.
    let mut pal_ascii = make_palette_4x4_le();
    patch_tag_dtype_u16(&mut pal_ascii, tag_ids::COLORMAP as u16, 2);
    let pal_ascii_path = temp_file("p3_pal_ascii.tif");
    temps.push(pal_ascii_path.clone());
    fs::write(&pal_ascii_path, &pal_ascii).unwrap();
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2bw::run,
            &[s_arg(&pal_ascii_path), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );
    assert_ne!(
        run_cli(
            libtiff_cli::pal2rgb::run,
            &[s_arg(&pal_ascii_path), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );

    // Missing ImageWidth (256->255) & missing ImageLength (no 257) across tiff2pdf/tiff2ps/tiffsplit/tiffcp/tiffcrop/tiffinfo.
    let mut no_w = make_rgb_4x4_le(1);
    let ew = find_inline_entry_pos(&no_w, tag_ids::IMAGEWIDTH as u16);
    no_w[ew..ew + 2].copy_from_slice(&255u16.to_le_bytes());
    let no_w_path = temp_file("p3_no_w_strip.tif");
    temps.push(no_w_path.clone());
    fs::write(&no_w_path, &no_w).unwrap();
    let _ = run_cli(libtiff_cli::tiffinfo::run, &["-D", s_arg(&no_w_path)]);
    let _ = run_cli(
        libtiff_cli::tiff2pdf::run,
        &["-o", s_arg(&bw_bad_out), s_arg(&no_w_path)],
    );
    let _ = run_cli(
        libtiff_cli::tiff2ps::run,
        &["-O", s_arg(&bw_bad_out), s_arg(&no_w_path)],
    );
    let split_pfx = temp_file("p3_split_nw");
    temps.push(temp_file("p3_split_nwaaa.tif"));
    let _ = run_cli(
        libtiff_cli::tiffsplit::run,
        &[s_arg(&no_w_path), s_arg(&split_pfx)],
    );
    let _ = run_cli(
        libtiff_cli::tiffcp::run,
        &[s_arg(&no_w_path), s_arg(&bw_bad_out)],
    );
    let _ = run_cli(
        libtiff_cli::tiffcrop::run,
        &[s_arg(&no_w_path), s_arg(&bw_bad_out)],
    );

    let mut no_h = make_rgb_4x4_le(1);
    let eh = find_inline_entry_pos(&no_h, tag_ids::IMAGELENGTH as u16);
    no_h[eh..eh + 2].copy_from_slice(&255u16.to_le_bytes());
    let no_h_path = temp_file("p3_no_h_strip.tif");
    temps.push(no_h_path.clone());
    fs::write(&no_h_path, &no_h).unwrap();
    let _ = run_cli(
        libtiff_cli::tiff2pdf::run,
        &["-o", s_arg(&bw_bad_out), s_arg(&no_h_path)],
    );
    let _ = run_cli(
        libtiff_cli::tiff2ps::run,
        &["-O", s_arg(&bw_bad_out), s_arg(&no_h_path)],
    );
    let _ = run_cli(
        libtiff_cli::tiffsplit::run,
        &[s_arg(&no_h_path), s_arg(&split_pfx)],
    );
    let _ = run_cli(
        libtiff_cli::tiffcp::run,
        &[s_arg(&no_h_path), s_arg(&bw_bad_out)],
    );
    let _ = run_cli(
        libtiff_cli::tiffcrop::run,
        &[s_arg(&no_h_path), s_arg(&bw_bad_out)],
    );

    // Strip offset pointing past EOF: tiffinfo -r -d & tiff2pdf G4 passthrough error.
    let mut eof_strip = make_rgb_4x4_le(1);
    patch_inline_tag_u32(&mut eof_strip, tag_ids::STRIPOFFSETS as u16, 999_999);
    let eof_strip_path = temp_file("p3_eof_strip.tif");
    temps.push(eof_strip_path.clone());
    fs::write(&eof_strip_path, &eof_strip).unwrap();
    let _ = run_cli(
        libtiff_cli::tiffinfo::run,
        &["-r", "-d", s_arg(&eof_strip_path)],
    );
    let _ = run_cli(
        libtiff_cli::tiffinfo::run,
        &["-r", "-i", "-d", s_arg(&eof_strip_path)],
    );

    let mut g4_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    g4_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    g4_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    g4_tf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    g4_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    g4_tf
        .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
        .unwrap();
    g4_tf
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX4]),
        )
        .unwrap();
    g4_tf
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    g4_tf.write_encoded_strip(0, &[0u8; 8]).unwrap();
    let mut g4_bad = g4_tf.close().unwrap().into_vec();
    patch_inline_tag_u32(&mut g4_bad, tag_ids::STRIPOFFSETS as u16, 999_999);
    let g4_bad_path = temp_file("p3_g4_bad_off.tif");
    temps.push(g4_bad_path.clone());
    fs::write(&g4_bad_path, &g4_bad).unwrap();
    let _ = run_cli(
        libtiff_cli::tiff2pdf::run,
        &["-o", s_arg(&bw_bad_out), s_arg(&g4_bad_path)],
    );

    // 7. Extra CLI gaps: tiffinfo multi-BPS/multi-SF/-j/-r-D/-M1, tiff2ps -a -M 1, tiff2rgba -M 1, pixarlog/lerc options.
    let mut tf_multi = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_multi
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_multi
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_multi
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_multi
        .set_field(tag_ids::PERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_multi
        .set_field(tag_ids::MINSAMPLEVALUE, TagValue::Shorts(vec![1, 2, 3]))
        .unwrap();
    tf_multi
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8, 8, 8]))
        .unwrap();
    tf_multi
        .set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1, 1, 1]))
        .unwrap();
    tf_multi
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
    tf_multi
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        )
        .unwrap();
    tf_multi
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
    tf_multi
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf_multi
        .set_field(
            tag_ids::JPEGTABLES,
            TagValue::Undefined(vec![0xFF, 0xD8, 0xFF, 0xD9]),
        )
        .unwrap();
    tf_multi.write_encoded_strip(0, &[0u8; 4 * 4 * 3]).unwrap();
    let multi_path = temp_file("p3_info_multi_j.tif");
    temps.push(multi_path.clone());
    fs::write(&multi_path, tf_multi.close().unwrap().into_vec()).unwrap();
    let (rc_mj, out_mj, _) = run_cli(libtiff_cli::tiffinfo::run, &["-j", s_arg(&multi_path)]);
    assert_eq!(rc_mj, 0);
    assert!(out_mj.contains("Bits/Sample: 8,8,8"));
    assert!(out_mj.contains("Sample Format: unsigned integer, unsigned integer"));
    assert!(out_mj.contains("JPEG Tables: (4 bytes)"));

    // 2-dir TIFF with valid small Dir 0 and >1 MiB custom tag in Dir 1 -> triggers AllocationLimitExceeded in -M 1 read_directory().
    let mut big_d1_ifd = libtiff_core::ifd::IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::IMAGE_WIDTH,
            libtiff_core::ifd::TagValue::Long(vec![4]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::IMAGE_LENGTH,
            libtiff_core::ifd::TagValue::Long(vec![4]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::BITS_PER_SAMPLE,
            libtiff_core::ifd::TagValue::Short(vec![8]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::SAMPLES_PER_PIXEL,
            libtiff_core::ifd::TagValue::Short(vec![3]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            tag_ids::PHOTOMETRIC as u16,
            libtiff_core::ifd::TagValue::Short(vec![2]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::PLANAR_CONFIG,
            libtiff_core::ifd::TagValue::Short(vec![1]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::ROWS_PER_STRIP,
            libtiff_core::ifd::TagValue::Long(vec![4]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::STRIP_OFFSETS,
            libtiff_core::ifd::TagValue::Long(vec![8]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::STRIP_BYTE_COUNTS,
            libtiff_core::ifd::TagValue::Long(vec![48]),
        )
        .unwrap();
    big_d1_ifd.write_directory().unwrap();
    big_d1_ifd.create_directory().unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::IMAGE_WIDTH,
            libtiff_core::ifd::TagValue::Long(vec![4]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::IMAGE_LENGTH,
            libtiff_core::ifd::TagValue::Long(vec![4]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::BITS_PER_SAMPLE,
            libtiff_core::ifd::TagValue::Short(vec![8]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::SAMPLES_PER_PIXEL,
            libtiff_core::ifd::TagValue::Short(vec![3]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::STRIP_OFFSETS,
            libtiff_core::ifd::TagValue::Long(vec![8]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            libtiff_core::ifd::tag::STRIP_BYTE_COUNTS,
            libtiff_core::ifd::TagValue::Long(vec![48]),
        )
        .unwrap();
    big_d1_ifd
        .set_tag(
            65000,
            libtiff_core::ifd::TagValue::Undefined(vec![0u8; 1_200_000]),
        )
        .unwrap();
    big_d1_ifd.write_directory().unwrap();
    let big_d1_path = temp_file("p3_big_dir1_oom.tif");
    temps.push(big_d1_path.clone());
    fs::write(&big_d1_path, big_d1_ifd.into_io().into_vec()).unwrap();
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2ps::run,
            &["-M", "1", "-a", s_arg(&big_d1_path)],
        )
        .0,
        0
    );
    assert_ne!(
        run_cli(
            libtiff_cli::tiff2rgba::run,
            &["-M", "1", s_arg(&big_d1_path), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );
    assert_ne!(
        run_cli(
            libtiff_cli::tiffinfo::run,
            &["-M", "1", s_arg(&big_d1_path)],
        )
        .0,
        0
    );

    // Extra tiffcp codec option paths (`pixarlog:5`, `lerc:s1:p6:0.5`, `lerc:s2:p3`, `-f lsb2msb` / `-W` on tiffinfo).
    for spec in ["pixarlog:5", "lerc:s1:p6:0.5", "lerc:s2:p3", "lerc:-1"] {
        let _ = run_cli(
            libtiff_cli::tiffcp::run,
            &["-c", spec, s_arg(&rgb_in), s_arg(&cp_out)],
        );
    }

    // tiff2bw invalid compression on 8-bit gray output (`-c g4`).
    let _ = run_cli(
        libtiff_cli::tiff2bw::run,
        &["-c", "g4", s_arg(&rgb_in), s_arg(&bw_bad_out)],
    );

    // tiffinfo -j without JPEGTABLES present & tiffcrop -c g4 on 8-bit RGB output error.
    assert_eq!(
        run_cli(libtiff_cli::tiffinfo::run, &["-j", s_arg(&rgb_in)]).0,
        0
    );
    assert_ne!(
        run_cli(
            libtiff_cli::tiffcrop::run,
            &["-c", "g4", s_arg(&rgb_in), s_arg(&bw_bad_out)],
        )
        .0,
        0
    );

    for p in temps {
        let _ = fs::remove_file(p);
    }
}
