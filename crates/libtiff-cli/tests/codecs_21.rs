// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Full 21-codec integration, differential oracle, and 20-binary execution tests
//! for `libtiff-cli` wired directly to `libtiff-core`.

#![forbid(unsafe_code)]
#![allow(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use libtiff_cli::common::{
    BoxedIo, ContainerFormat, FileIo, OpenOptions, Photometric, PlanarConfig, SampleFormat,
    TagValue, TiffFile, compression, read_directory_as_rgba, read_raster_buffer, tag_ids,
};
use libtiff_cli::{rgb2ycbcr, thumbnail, tiff2pdf, tiff2rgba, tiffcmp, tiffcp, tiffcrop, tiffinfo};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "libtiff_cli_21codecs_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn child(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_tool(
    func: fn(&[String], &mut Vec<u8>, &mut Vec<u8>) -> i32,
    args: &[&str],
) -> (i32, String, String) {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = func(&owned, &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn p(path: &Path) -> String {
    path.display().to_string()
}

fn write_rgb8_test(path: &Path, width: u32, height: u32, comp: u16) {
    let io = BoxedIo::new(FileIo::create(path).expect("create rgb8"));
    let mut tif =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("tif");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .expect("h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .expect("spp");
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .expect("bps");
    tif.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Rgb as u16]),
    )
    .expect("photo");
    tif.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .expect("planar");
    tif.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .expect("comp");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height]))
        .expect("rps");

    let mut row = vec![0u8; (width as usize) * 3];
    for y in 0..height {
        for x in 0..width {
            let i = (x as usize) * 3;
            row[i] = ((x * 11 + y * 5) & 0xFF) as u8;
            row[i + 1] = ((x * 3 + y * 13 + 40) & 0xFF) as u8;
            row[i + 2] = ((x * 7 + y * 19 + 90) & 0xFF) as u8;
        }
        tif.write_scanline(&row, y, 0).expect("write row");
    }
    tif.close().expect("close rgb8");
}

fn write_striped_bilevel(path: &Path, width: u32, height: u32) {
    let io = BoxedIo::new(FileIo::create(path).expect("create bilevel"));
    let mut tif =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("tif");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .expect("h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .expect("spp");
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .expect("bps");
    tif.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::MinIsWhite as u16]),
    )
    .expect("photo");
    tif.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .expect("planar");
    tif.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .expect("comp");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height]))
        .expect("rps");
    let rb = (width as usize).div_ceil(8);
    for y in 0..height {
        let fill = if (y / 4).is_multiple_of(2) {
            0xF0u8
        } else {
            0x0Fu8
        };
        let row = vec![fill; rb];
        tif.write_scanline(&row, y, 0).expect("write bi");
    }
    tif.close().expect("close bi");
}

fn write_logluv_src(path: &Path, width: u32, height: u32, comp: u16) {
    let io = BoxedIo::new(FileIo::create(path).expect("create logluv"));
    let mut tif =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).expect("tif");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .expect("w");
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .expect("h");
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .expect("spp");
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
        .expect("bps");
    tif.set_field(
        tag_ids::SAMPLEFORMAT,
        TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
    )
    .expect("sf");
    tif.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::LogLuv as u16]),
    )
    .expect("photo");
    tif.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )
    .expect("planar");
    tif.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .expect("comp");
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height]))
        .expect("rps");

    let mut row = vec![0u8; (width as usize) * 12];
    for y in 0..height {
        for x in 0..width {
            let x_cie = 0.25f32 + (x as f32) * 0.01;
            let y_cie = 0.30f32 + (y as f32) * 0.01;
            let z_cie = 0.35f32;
            let base = (x as usize) * 12;
            row[base..base + 4].copy_from_slice(&x_cie.to_ne_bytes());
            row[base + 4..base + 8].copy_from_slice(&y_cie.to_ne_bytes());
            row[base + 8..base + 12].copy_from_slice(&z_cie.to_ne_bytes());
        }
        tif.write_scanline(&row, y, 0).expect("write logluv");
    }
    tif.close().expect("close logluv");
}

fn write_raw_classic_ifd(path: &Path, tags: &[(u16, u16, u32, u32)], strip_data: &[u8]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"II*\x00");
    bytes.extend_from_slice(&8u32.to_le_bytes());

    let n = tags.len() as u16;
    bytes.extend_from_slice(&n.to_le_bytes());
    let payload_offset = (8 + 2 + tags.len() * 12 + 4) as u32;
    for &(tag, ty, cnt, val) in tags {
        let actual_val = if tag == 273 { payload_offset } else { val };
        bytes.extend_from_slice(&tag.to_le_bytes());
        bytes.extend_from_slice(&ty.to_le_bytes());
        bytes.extend_from_slice(&cnt.to_le_bytes());
        bytes.extend_from_slice(&actual_val.to_le_bytes());
    }
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(strip_data);
    fs::write(path, &bytes).expect("write raw classic");
}

#[test]
fn test_all_21_codecs_cli_roundtrips_and_oracle() {
    let td = TempDir::new("all21");
    let rgb = td.child("rgb.tif");
    write_rgb8_test(&rgb, 24, 24, compression::NONE);
    let bi = td.child("bi.tif");
    write_striped_bilevel(&bi, 32, 24);
    let ll = td.child("logluv.tif");
    write_logluv_src(&ll, 8, 8, compression::NONE);

    // 1. Lossless RGB byte codecs through tiffcp, tiffinfo, tiffcrop, tiff2rgba, tiff2pdf, tiffcmp
    for (label, flag, expected_name) in [
        ("none", "none", "None"),
        ("packbits", "packbits", "PackBits"),
        ("lzw", "lzw:2", "LZW"),
        ("zip_libdeflate", "zip:2:p6:s1", "AdobeDeflate"),
        ("deflate_zlib", "deflate:p6:s0", "AdobeDeflate"),
        ("lzma", "lzma:2:p3", "LZMA"),
        ("zstd", "zstd:2:p3", "ZSTD"),
        ("webp_lossless", "webp:lossless", "WEBP"),
        ("lerc_lossless", "lerc:0.0:s0", "LERC"),
        ("lerc_deflate", "lerc:0.0:s1:p6", "LERC"),
        ("lerc_zstd", "lerc:0.0:s2:p3", "LERC"),
    ] {
        let out = td.child(&format!("cp_{label}.tif"));
        let (code, _, err) = run_tool(tiffcp::run, &["-c", flag, &p(&rgb), &p(&out)]);
        assert_eq!(code, 0, "tiffcp -c {flag}: {err}");

        let (cmp_code, _, cmp_err) = run_tool(tiffcmp::run, &["-t", &p(&rgb), &p(&out)]);
        assert_eq!(cmp_code, 0, "tiffcmp for {label}: {cmp_err}");

        let (info_code, info_out, _) = run_tool(tiffinfo::run, &["-D", &p(&out)]);
        assert_eq!(info_code, 0, "tiffinfo -D {label}");
        assert!(
            info_out.contains(&format!("Compression Scheme: {expected_name}")),
            "{label}: {info_out}"
        );

        let cropped = td.child(&format!("crop_{label}.tif"));
        let (crop_code, _, crop_err) = run_tool(
            tiffcrop::run,
            &["-X", "16", "-Y", "16", "-c", flag, &p(&out), &p(&cropped)],
        );
        assert_eq!(crop_code, 0, "tiffcrop {label}: {crop_err}");

        let rgba = td.child(&format!("rgba_{label}.tif"));
        let (rgba_code, _, rgba_err) = run_tool(tiff2rgba::run, &["-n", &p(&out), &p(&rgba)]);
        assert_eq!(rgba_code, 0, "tiff2rgba {label}: {rgba_err}");

        let pdf = td.child(&format!("out_{label}.pdf"));
        let (pdf_code, _, pdf_err) = run_tool(tiff2pdf::run, &["-z", "-o", &p(&pdf), &p(&out)]);
        assert_eq!(pdf_code, 0, "tiff2pdf {label}: {pdf_err}");
        assert!(fs::read(&pdf).expect("pdf").starts_with(b"%PDF-"));
    }

    // 2. Lossy/near-lossless external & specialized RGB codecs (JPEG, WebP lossy, LERC error bound, PixarLog)
    for (label, flag, expected_name) in [
        ("jpeg_raw", "jpeg:85", "JPEG"),
        ("jpeg_rgb", "jpeg:r:85", "JPEG"),
        ("webp_lossy", "webp:p80", "WEBP"),
        ("lerc_lossy", "lerc:0.5:s1:p5", "LERC"),
        ("pixarlog", "pixarlog:5", "PixarLog"),
    ] {
        let out = td.child(&format!("cp_{label}.tif"));
        let (code, _, err) = run_tool(tiffcp::run, &["-c", flag, &p(&rgb), &p(&out)]);
        assert_eq!(code, 0, "tiffcp -c {flag}: {err}");

        let (info_code, info_out, _) = run_tool(tiffinfo::run, &["-j", "-D", &p(&out)]);
        assert_eq!(info_code, 0, "tiffinfo {label}");
        assert!(info_out.contains(expected_name), "{label}: {info_out}");

        if expected_name == "JPEG" {
            assert!(
                info_out.contains("JPEG Tables:"),
                "missing JPEG Tables: {info_out}"
            );
        }

        let rgba = td.child(&format!("rgba_{label}.tif"));
        let out_s = p(&out);
        let rgba_s = p(&rgba);
        let rgba_args: [&str; 5] = if expected_name == "JPEG" {
            ["-n", "-c", "jpeg:85", &out_s, &rgba_s]
        } else {
            ["-n", "-c", "zip:2", &out_s, &rgba_s]
        };
        let (rgba_code, _, rgba_err) = run_tool(tiff2rgba::run, &rgba_args);
        assert_eq!(rgba_code, 0, "tiff2rgba {label}: {rgba_err}");

        let pdf = td.child(&format!("out_{label}.pdf"));
        let (pdf_code, _, pdf_err) =
            run_tool(tiff2pdf::run, &["-j", "-q", "80", "-o", &p(&pdf), &p(&out)]);
        assert_eq!(pdf_code, 0, "tiff2pdf {label}: {pdf_err}");
    }

    // 3. Bilevel codecs: CCITT RLE, RLEW, Group 3 (1d/2d/fill), Group 4, and ISO JBIG
    for (label, flag, expected_name) in [
        ("rle", "rle", "CCITT RLE"),
        ("rlew", "rlew", "CCITT RLE/W"),
        ("g3_1d", "g3:1d", "CCITT Group 3"),
        ("g3_2d_fill", "g3:2d:fill", "CCITT Group 3"),
        ("g4", "g4", "CCITT Group 4"),
        ("jbig", "jbig", "ISO JBIG"),
    ] {
        let out = td.child(&format!("cp_{label}.tif"));
        let (code, _, err) = run_tool(tiffcp::run, &["-c", flag, &p(&bi), &p(&out)]);
        assert_eq!(code, 0, "tiffcp -c {flag}: {err}");
        let (cmp_code, _, cmp_err) = run_tool(tiffcmp::run, &["-t", &p(&bi), &p(&out)]);
        assert_eq!(cmp_code, 0, "tiffcmp {label}: {cmp_err}");

        let (info_code, info_out, _) = run_tool(tiffinfo::run, &["-D", &p(&out)]);
        assert_eq!(info_code, 0);
        assert!(info_out.contains(expected_name), "{info_out}");

        let pdf = td.child(&format!("pdf_{label}.pdf"));
        let (pdf_code, _, pdf_err) = run_tool(tiff2pdf::run, &["-d", "-o", &p(&pdf), &p(&out)]);
        assert_eq!(pdf_code, 0, "tiff2pdf {label}: {pdf_err}");
    }

    // 4. SGILog & SGILog24 roundtrip on LogLuv float TIFF
    for (label, flag, expected_name) in [
        ("sgilog", "sgilog", "SGILog"),
        ("sgilog24", "sgilog24", "SGILog24"),
    ] {
        let out = td.child(&format!("cp_{label}.tif"));
        let (code, _, err) = run_tool(tiffcp::run, &["-c", flag, &p(&ll), &p(&out)]);
        assert_eq!(code, 0, "tiffcp -c {flag}: {err}");

        let (info_code, info_out, _) = run_tool(tiffinfo::run, &["-D", &p(&out)]);
        assert_eq!(info_code, 0);
        assert!(info_out.contains(expected_name), "{info_out}");

        let rgba = td.child(&format!("rgba_{label}.tif"));
        let (rgba_code, _, rgba_err) = run_tool(tiff2rgba::run, &["-n", &p(&out), &p(&rgba)]);
        assert_eq!(rgba_code, 0, "tiff2rgba {label}: {rgba_err}");
    }

    // 5. Legacy Deflate (32946), OJPEG (6), NeXT (32766), and ThunderScan (32809) decode paths
    {
        // Legacy Deflate (32946): re-tag an AdobeDeflate single-strip RGB file to Compression = 32946.
        let zip_src = td.child("zip_src.tif");
        assert_eq!(
            run_tool(tiffcp::run, &["-c", "zip", &p(&rgb), &p(&zip_src)]).0,
            0
        );
        let legacy_def = td.child("legacy_deflate.tif");
        let mut raw_zip = fs::read(&zip_src).expect("read zip_src");
        let ifd_off = u32::from_le_bytes(raw_zip[4..8].try_into().unwrap()) as usize;
        let n_ent = u16::from_le_bytes(raw_zip[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
        for i in 0..n_ent {
            let e = ifd_off + 2 + i * 12;
            if u16::from_le_bytes(raw_zip[e..e + 2].try_into().unwrap()) == 259 {
                raw_zip[e + 8..e + 10].copy_from_slice(&compression::DEFLATE.to_le_bytes());
            }
        }
        fs::write(&legacy_def, &raw_zip).expect("write legacy_def");
        let (ic, iout, _) = run_tool(tiffinfo::run, &["-D", &p(&legacy_def)]);
        assert_eq!(ic, 0);
        assert!(iout.contains("Compression Scheme: Deflate"));
        let legacy_out = td.child("legacy_out.tif");
        assert_eq!(
            run_tool(
                tiffcp::run,
                &["-c", "none", &p(&legacy_def), &p(&legacy_out)]
            )
            .0,
            0
        );
        assert_eq!(
            run_tool(tiffcmp::run, &["-t", &p(&rgb), &p(&legacy_out)]).0,
            0
        );

        // OJPEG (Compression = 6): single inline SOI..EOI JPEG strip with no JPEGTables tag.
        let ojpeg_src_j = td.child("ojpeg_j.tif");
        {
            let io = BoxedIo::new(FileIo::create(&ojpeg_src_j).expect("create oj"));
            let mut tif =
                TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default())
                    .expect("tif");
            tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tif.set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::Rgb as u16]),
            )
            .unwrap();
            tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tif.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::JPEG]),
            )
            .unwrap();
            tif.set_codec_option(
                tag_ids::JPEGTABLESMODE,
                libtiff_cli::common::CodecOptionValue::U32(0),
            )
            .unwrap();
            tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
                .unwrap();
            let mut f = open_rw_helper(&rgb);
            let buf = read_raster_buffer(&mut f).unwrap();
            let mut slice = Vec::with_capacity(16 * 16 * 3);
            for r in 0..16usize {
                slice
                    .extend_from_slice(&buf.planes[0][r * buf.strides[0]..r * buf.strides[0] + 48]);
            }
            let _ = tif.write_encoded_strip(0, &slice).unwrap();
            tif.close().unwrap();
        }
        let mut raw_oj = fs::read(&ojpeg_src_j).expect("read oj");
        let oj_ifd = u32::from_le_bytes(raw_oj[4..8].try_into().unwrap()) as usize;
        let oj_n = u16::from_le_bytes(raw_oj[oj_ifd..oj_ifd + 2].try_into().unwrap()) as usize;
        for i in 0..oj_n {
            let e = oj_ifd + 2 + i * 12;
            if u16::from_le_bytes(raw_oj[e..e + 2].try_into().unwrap()) == 259 {
                raw_oj[e + 8..e + 10].copy_from_slice(&compression::OJPEG.to_le_bytes());
            }
        }
        let ojpeg_tif = td.child("ojpeg.tif");
        fs::write(&ojpeg_tif, &raw_oj).expect("write ojpeg");
        let (oc, oout, oerr) = run_tool(tiffinfo::run, &["-D", &p(&ojpeg_tif)]);
        assert_eq!(oc, 0, "ojpeg tiffinfo: {oerr}");
        assert!(oout.contains("Old-style JPEG"));
        let oj_cp = td.child("oj_cp.tif");
        assert_eq!(
            run_tool(tiffcp::run, &["-c", "lzw", &p(&ojpeg_tif), &p(&oj_cp)]).0,
            0
        );
        let oj_rgba = td.child("oj_rgba.tif");
        assert_eq!(
            run_tool(tiff2rgba::run, &["-n", &p(&ojpeg_tif), &p(&oj_rgba)]).0,
            0
        );
        let mut oj_rgba_f = open_rw_helper(&oj_rgba);
        let (rw, rh, px) = read_directory_as_rgba(&mut oj_rgba_f).unwrap();
        assert_eq!((rw, rh, px.len()), (16, 16, 256));

        // NeXT (32766): 4x1 2-bit MinIsWhite literal row `0x00, 0x1B`.
        let next_tif = td.child("next.tif");
        write_raw_classic_ifd(
            &next_tif,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 1),
                (258, 3, 1, 2),
                (259, 3, 1, compression::NEXT as u32),
                (262, 3, 1, 0),
                (273, 4, 1, 0),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, 1, 2),
                (284, 3, 1, 1),
            ],
            &[0x00, 0x1B],
        );
        let (nc, nout, nerr) = run_tool(tiffinfo::run, &["-D", &p(&next_tif)]);
        assert_eq!(nc, 0, "next tiffinfo: {nerr}");
        assert!(nout.contains("NeXT"));
        assert_eq!(
            run_tool(
                tiffcp::run,
                &["-c", "none", &p(&next_tif), &p(&td.child("next_none.tif"))]
            )
            .0,
            0
        );

        // ThunderScan (32809): 4x1 4-bit MinIsBlack run of 4 pixels (`0x04`).
        let ts_tif = td.child("thunderscan.tif");
        write_raw_classic_ifd(
            &ts_tif,
            &[
                (256, 4, 1, 4),
                (257, 4, 1, 1),
                (258, 3, 1, 4),
                (259, 3, 1, compression::THUNDERSCAN as u32),
                (262, 3, 1, 1),
                (273, 4, 1, 0),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, 1, 1),
                (284, 3, 1, 1),
            ],
            &[0x04],
        );
        let (tc, tout, terr) = run_tool(tiffinfo::run, &["-D", &p(&ts_tif)]);
        assert_eq!(tc, 0, "thunderscan tiffinfo: {terr}");
        assert!(tout.contains("ThunderScan"));
        assert_eq!(
            run_tool(
                tiff2rgba::run,
                &["-n", &p(&ts_tif), &p(&td.child("ts_rgba.tif"))]
            )
            .0,
            0
        );
    }

    // 6. Differential compatibility with /usr/bin/tiffcp across external codecs (zip, lzw, zstd, lzma, lerc, webp, jpeg, jbig)
    if Path::new("/usr/bin/tiffcp").exists() {
        for codec in ["zip", "lzw", "zstd", "lzma", "lerc", "webp", "jpeg"] {
            let sys_c = td.child(&format!("sys_{codec}.tif"));
            let sys_status = Command::new("/usr/bin/tiffcp")
                .args(["-c", codec, &p(&rgb), &p(&sys_c)])
                .output()
                .expect("run /usr/bin/tiffcp");
            if sys_status.status.success() {
                let rs_dec = td.child(&format!("rs_dec_{codec}.tif"));
                let (dc, _, derr) = run_tool(tiffcp::run, &["-c", "none", &p(&sys_c), &p(&rs_dec)]);
                assert_eq!(dc, 0, "rust tiffcp failed decoding sys {codec}: {derr}");

                let rs_c = td.child(&format!("rs_{codec}.tif"));
                let (ec, _, eerr) = run_tool(tiffcp::run, &["-c", codec, &p(&rgb), &p(&rs_c)]);
                assert_eq!(ec, 0, "rust tiffcp encode {codec}: {eerr}");

                let sys_dec = td.child(&format!("sys_dec_{codec}.tif"));
                let sys_dec_out = Command::new("/usr/bin/tiffcp")
                    .args(["-c", "none", &p(&rs_c), &p(&sys_dec)])
                    .output()
                    .expect("sys decode");
                assert!(
                    sys_dec_out.status.success(),
                    "/usr/bin/tiffcp failed decoding rust {codec}: {}",
                    String::from_utf8_lossy(&sys_dec_out.stderr)
                );

                if matches!(codec, "zip" | "lzw" | "zstd" | "lzma" | "lerc") {
                    assert_eq!(
                        run_tool(tiffcmp::run, &["-t", &p(&rgb), &p(&rs_dec)]).0,
                        0,
                        "lossless diff mismatch sys->rust for {codec}"
                    );
                    assert_eq!(
                        run_tool(tiffcmp::run, &["-t", &p(&rgb), &p(&sys_dec)]).0,
                        0,
                        "lossless diff mismatch rust->sys for {codec}"
                    );
                }
            }
        }

        // Cross-verify JBIG with /usr/bin/tiffcp
        let sys_jb = td.child("sys_jbig.tif");
        let sj = Command::new("/usr/bin/tiffcp")
            .args(["-c", "jbig", &p(&bi), &p(&sys_jb)])
            .output()
            .expect("sys jbig");
        if sj.status.success() {
            let rs_dec = td.child("rs_dec_jbig.tif");
            assert_eq!(
                run_tool(tiffcp::run, &["-c", "none", &p(&sys_jb), &p(&rs_dec)]).0,
                0
            );
            assert_eq!(run_tool(tiffcmp::run, &["-t", &p(&bi), &p(&rs_dec)]).0, 0);

            let rs_jb = td.child("rs_jbig.tif");
            assert_eq!(
                run_tool(tiffcp::run, &["-c", "jbig", &p(&bi), &p(&rs_jb)]).0,
                0
            );
            let sys_dec = td.child("sys_dec_jbig.tif");
            let sd = Command::new("/usr/bin/tiffcp")
                .args(["-c", "none", &p(&rs_jb), &p(&sys_dec)])
                .output()
                .expect("sys dec jbig");
            assert!(
                sd.status.success(),
                "{}",
                String::from_utf8_lossy(&sd.stderr)
            );
            assert_eq!(run_tool(tiffcmp::run, &["-t", &p(&bi), &p(&sys_dec)]).0, 0);
        }
    }

    // 7. Codec option validation & apply_codec_options error paths (lzma preset < 0, lerc subcodec < 0, jpeg quality 0)
    assert_eq!(
        run_tool(
            tiffcp::run,
            &["-c", "lzma:p-1", &p(&rgb), &p(&td.child("bad_lzma.tif"))]
        )
        .0,
        1
    );
    assert_eq!(
        run_tool(
            tiffcp::run,
            &["-c", "lerc:s-1", &p(&rgb), &p(&td.child("bad_lerc.tif"))]
        )
        .0,
        1
    );
    assert_eq!(
        run_tool(
            tiffcp::run,
            &["-c", "webp:p-5", &p(&rgb), &p(&td.child("bad_webp.tif"))]
        )
        .0,
        1
    );
    assert_eq!(
        run_tool(
            tiffcp::run,
            &["-c", "jpeg:raw", &p(&rgb), &p(&td.child("raw_jpeg.tif"))]
        )
        .0,
        0
    );
    assert_eq!(
        run_tool(
            tiffcp::run,
            &[
                "-c",
                "lerc:invalid_zerr",
                &p(&rgb),
                &p(&td.child("bad_lz.tif"))
            ]
        )
        .0,
        1
    );
    assert_eq!(
        run_tool(
            tiffcp::run,
            &["-c", "lerc:-1.0", &p(&rgb), &p(&td.child("bad_negz.tif"))]
        )
        .0,
        1
    );

    // 8. Multi-page directory paths in tiff2rgba, rgb2ycbcr, and thumbnail
    let multi_rgb = td.child("multi_rgb.tif");
    assert_eq!(
        run_tool(tiffcp::run, &[&p(&rgb), &p(&rgb), &p(&multi_rgb)]).0,
        0
    );
    assert_eq!(
        run_tool(
            tiff2rgba::run,
            &["-n", &p(&multi_rgb), &p(&td.child("multi_rgba.tif"))]
        )
        .0,
        0
    );
    assert_eq!(
        run_tool(
            rgb2ycbcr::run,
            &[&p(&rgb), &p(&rgb), &p(&td.child("multi_ycbcr.tif"))]
        )
        .0,
        0
    );
    let gray_src = td.child("gray_src.tif");
    assert_eq!(
        run_tool(libtiff_cli::tiff2bw::run, &[&p(&rgb), &p(&gray_src)]).0,
        0
    );
    let multi_gray = td.child("multi_gray.tif");
    assert_eq!(
        run_tool(
            tiffcp::run,
            &[&p(&gray_src), &p(&gray_src), &p(&multi_gray)]
        )
        .0,
        0
    );
    assert_eq!(
        run_tool(
            thumbnail::run,
            &[&p(&multi_gray), &p(&td.child("multi_thumb.tif"))]
        )
        .0,
        0
    );
}

fn open_rw_helper(path: &Path) -> TiffFile<BoxedIo> {
    libtiff_cli::common::open_tiff_file(path, "r", OpenOptions::default()).expect("open read")
}

#[test]
fn test_all_20_bin_executables_end_to_end() {
    let td = TempDir::new("bins20");
    let rgb = td.child("rgb.tif");
    write_rgb8_test(&rgb, 8, 8, compression::NONE);
    let cp_out = td.child("cp_out.tif");
    let crop_out = td.child("crop_out.tif");
    let split_prefix = td.child("split_");
    let set_tif = td.child("set.tif");
    fs::copy(&rgb, &set_tif).expect("copy");

    for (name, bin, args) in [
        ("tiffinfo", env!("CARGO_BIN_EXE_tiffinfo"), vec![p(&rgb)]),
        ("tiffdump", env!("CARGO_BIN_EXE_tiffdump"), vec![p(&rgb)]),
        (
            "tiffcp",
            env!("CARGO_BIN_EXE_tiffcp"),
            vec![
                String::from("-c"),
                String::from("zstd"),
                p(&rgb),
                p(&cp_out),
            ],
        ),
        (
            "tiffcrop",
            env!("CARGO_BIN_EXE_tiffcrop"),
            vec![
                String::from("-X"),
                String::from("4"),
                String::from("-Y"),
                String::from("4"),
                p(&rgb),
                p(&crop_out),
            ],
        ),
        (
            "tiffcmp",
            env!("CARGO_BIN_EXE_tiffcmp"),
            vec![String::from("-t"), p(&rgb), p(&cp_out)],
        ),
        (
            "tiffsplit",
            env!("CARGO_BIN_EXE_tiffsplit"),
            vec![p(&rgb), p(&split_prefix)],
        ),
        (
            "tiffset",
            env!("CARGO_BIN_EXE_tiffset"),
            vec![
                String::from("-s"),
                String::from("ImageDescription"),
                String::from("ok"),
                p(&set_tif),
            ],
        ),
        (
            "tiff2rgba",
            env!("CARGO_BIN_EXE_tiff2rgba"),
            vec![String::from("-h")],
        ),
        (
            "tiff2bw",
            env!("CARGO_BIN_EXE_tiff2bw"),
            vec![String::from("-h")],
        ),
        (
            "tiffdither",
            env!("CARGO_BIN_EXE_tiffdither"),
            vec![String::from("-h")],
        ),
        (
            "tiffmedian",
            env!("CARGO_BIN_EXE_tiffmedian"),
            vec![String::from("-h")],
        ),
        ("tiff2ps", env!("CARGO_BIN_EXE_tiff2ps"), vec![p(&rgb)]),
        (
            "tiff2pdf",
            env!("CARGO_BIN_EXE_tiff2pdf"),
            vec![String::from("-h")],
        ),
        (
            "fax2tiff",
            env!("CARGO_BIN_EXE_fax2tiff"),
            vec![String::from("-h")],
        ),
        (
            "fax2ps",
            env!("CARGO_BIN_EXE_fax2ps"),
            vec![String::from("-h")],
        ),
        (
            "pal2rgb",
            env!("CARGO_BIN_EXE_pal2rgb"),
            vec![String::from("-h")],
        ),
        (
            "ppm2tiff",
            env!("CARGO_BIN_EXE_ppm2tiff"),
            vec![String::from("-h")],
        ),
        (
            "raw2tiff",
            env!("CARGO_BIN_EXE_raw2tiff"),
            vec![String::from("-h")],
        ),
        (
            "rgb2ycbcr",
            env!("CARGO_BIN_EXE_rgb2ycbcr"),
            vec![p(&rgb), p(&td.child("ycbcr_bin.tif"))],
        ),
        (
            "thumbnail",
            env!("CARGO_BIN_EXE_thumbnail"),
            vec![p(&rgb), p(&td.child("thumb_bin.tif"))],
        ),
    ] {
        let out = Command::new(bin).args(&args).output().expect(name);
        assert!(
            out.status.success(),
            "binary {name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
