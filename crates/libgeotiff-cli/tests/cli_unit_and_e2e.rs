// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit, library, and subprocess CLI integration tests for `libgeotiff-cli`.

#![allow(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::too_many_arguments
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use libgeotiff_cli::applygeo;
use libgeotiff_cli::geotifcp::{self, LayoutOverride};
use libgeotiff_cli::host::tiff::{
    ContainerFormat, FaultTrigger, FaultyIo, FileIo, MemIo, OpenOptions, Photometric, PlanarConfig,
    Rational, SampleFormat, TagValue, TiffFile, TiffIo, compression, tag_ids,
};
use libgeotiff_cli::host::{
    TiffFileHost, extract_metadata, install_metadata, proj_context_from_dir, strip_geotiff_tags,
};
use libgeotiff_cli::listgeo::{self, ListGeoOptions};
use libgeotiff_cli::worldfile::WorldFile;
use libgeotiff_cli::{BoxedIo, CliError, run_cli_with_io};
use libgeotiff_core::dict::{
    EpsgDomain, EpsgNameResolver, GeoKeyEntry, GeoTiffMetadata, GeoTiffVersion, gtif_import,
    key_ids,
};
use libgeotiff_core::{
    CallbackHost, GeoTiffError, GeoTiffHost, MemoryTiffHost, TagType, image_to_pcs,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "libgeotiff_cli_test_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_rgb_sample_tiff(
    path: &Path,
    width: u32,
    height: u32,
    planar: PlanarConfig,
    tiled: Option<(u32, u32)>,
    comp: u16,
    bigtiff: bool,
    geo: Option<&GeoTiffMetadata>,
) {
    let format = if bigtiff {
        ContainerFormat::bigtiff_le()
    } else {
        ContainerFormat::classic_le()
    };
    let io = BoxedIo::new(FileIo::create(path).expect("create sample tiff"));
    let mut tif = TiffFile::create(io, format, OpenOptions::default()).expect("create TiffFile");
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .unwrap();
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .unwrap();
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tif.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    tif.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Rgb as u16]),
    )
    .unwrap();
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![planar as u16]))
        .unwrap();
    tif.set_field(
        tag_ids::IMAGEDESCRIPTION,
        TagValue::Ascii("Test GeoTIFF Fixture".to_owned()),
    )
    .unwrap();
    tif.set_field(
        tag_ids::XRESOLUTION,
        TagValue::Rationals(vec![Rational::new(72, 1)]),
    )
    .unwrap();
    tif.set_field(
        tag_ids::YRESOLUTION,
        TagValue::Rationals(vec![Rational::new(72, 1)]),
    )
    .unwrap();

    if let Some((tw, th)) = tiled {
        tif.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![tw]))
            .unwrap();
        tif.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![th]))
            .unwrap();
    } else {
        tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
    }

    if let Some(meta) = geo {
        install_metadata(&mut tif, meta).unwrap();
    }

    let pixel_rgb = |x: u32, y: u32| -> [u8; 3] {
        [
            ((x * 7 + y * 3) & 0xFF) as u8,
            ((x * 11 + y * 5 + 17) & 0xFF) as u8,
            ((x * 13 + y * 19 + 41) & 0xFF) as u8,
        ]
    };

    if let Some((tw, th)) = tiled {
        let tile_bytes = tif.tile_size().unwrap();
        let tile_row_bytes = tif.tile_row_size().unwrap();
        let mut buf = vec![0u8; tile_bytes];
        let planes = if planar == PlanarConfig::Separate {
            3
        } else {
            1
        };
        for plane in 0..planes {
            let mut y = 0;
            while y < height {
                let rows = (height - y).min(th);
                let mut x = 0;
                while x < width {
                    let cols = (width - x).min(tw);
                    buf.fill(0);
                    for r in 0..rows {
                        for c in 0..cols {
                            let rgb = pixel_rgb(x + c, y + r);
                            if planar == PlanarConfig::Separate {
                                buf[(r as usize) * tile_row_bytes + (c as usize)] =
                                    rgb[plane as usize];
                            } else {
                                let off = (r as usize) * tile_row_bytes + (c as usize) * 3;
                                buf[off..off + 3].copy_from_slice(&rgb);
                            }
                        }
                    }
                    let tile = tif.compute_tile(x, y, 0, plane).unwrap();
                    let _ = tif.write_encoded_tile(tile, &buf).unwrap();
                    x += tw;
                }
                y += th;
            }
        }
    } else if planar == PlanarConfig::Separate {
        let mut row_buf = vec![0u8; width as usize];
        for plane in 0..3u16 {
            for y in 0..height {
                for x in 0..width {
                    row_buf[x as usize] = pixel_rgb(x, y)[plane as usize];
                }
                tif.write_scanline(&row_buf, y, plane).unwrap();
            }
        }
    } else {
        let mut row_buf = vec![0u8; (width * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let off = (x * 3) as usize;
                row_buf[off..off + 3].copy_from_slice(&pixel_rgb(x, y));
            }
            tif.write_scanline(&row_buf, y, 0).unwrap();
        }
    }

    let _ = tif.write_directory().unwrap();
    let _ = tif.close().unwrap();
}

fn read_rgb_pixels(path: &Path) -> Vec<u8> {
    let io = FileIo::open(path).unwrap();
    let mut tif = TiffFile::open(io, "r").unwrap();
    let width = tif
        .get_field(tag_ids::IMAGEWIDTH)
        .unwrap()
        .first_u64()
        .unwrap() as usize;
    let height = tif
        .get_field(tag_ids::IMAGELENGTH)
        .unwrap()
        .first_u64()
        .unwrap() as usize;
    let spp = tif
        .get_field_defaulted(tag_ids::SAMPLESPERPIXEL)
        .unwrap()
        .first_u64()
        .unwrap() as usize;
    let planar = tif
        .get_field_defaulted(tag_ids::PLANARCONFIG)
        .unwrap()
        .first_u64()
        .unwrap();

    let mut out = vec![0u8; width * height * spp];
    if tif.is_tiled() {
        let tw = tif
            .get_field(tag_ids::TILEWIDTH)
            .unwrap()
            .first_u64()
            .unwrap() as usize;
        let th = tif
            .get_field(tag_ids::TILELENGTH)
            .unwrap()
            .first_u64()
            .unwrap() as usize;
        let tile_row_bytes = tif.tile_row_size().unwrap();
        let mut tile_buf = vec![0u8; tif.tile_size().unwrap()];
        if planar == 2 {
            for plane in 0..spp {
                for y in (0..height).step_by(th) {
                    let copy_rows = (height - y).min(th);
                    for x in (0..width).step_by(tw) {
                        let copy_cols = (width - x).min(tw);
                        let tile = tif
                            .compute_tile(x as u32, y as u32, 0, plane as u16)
                            .unwrap();
                        let _ = tif.read_encoded_tile(tile, &mut tile_buf).unwrap();
                        for r in 0..copy_rows {
                            for c in 0..copy_cols {
                                out[((y + r) * width + (x + c)) * spp + plane] =
                                    tile_buf[r * tile_row_bytes + c];
                            }
                        }
                    }
                }
            }
        } else {
            for y in (0..height).step_by(th) {
                let copy_rows = (height - y).min(th);
                for x in (0..width).step_by(tw) {
                    let copy_cols = (width - x).min(tw);
                    let tile = tif.compute_tile(x as u32, y as u32, 0, 0).unwrap();
                    let _ = tif.read_encoded_tile(tile, &mut tile_buf).unwrap();
                    for r in 0..copy_rows {
                        let src_off = r * tile_row_bytes;
                        let dst_off = ((y + r) * width + x) * spp;
                        out[dst_off..dst_off + copy_cols * spp]
                            .copy_from_slice(&tile_buf[src_off..src_off + copy_cols * spp]);
                    }
                }
            }
        }
    } else if planar == 2 {
        let mut row_buf = vec![0u8; tif.scanline_size().unwrap()];
        for plane in 0..spp {
            for y in 0..height {
                let _ = tif
                    .read_scanline(&mut row_buf, y as u32, plane as u16)
                    .unwrap();
                for x in 0..width {
                    out[(y * width + x) * spp + plane] = row_buf[x];
                }
            }
        }
    } else {
        let mut row_buf = vec![0u8; tif.scanline_size().unwrap()];
        for y in 0..height {
            let _ = tif.read_scanline(&mut row_buf, y as u32, 0).unwrap();
            let dst_off = y * width * spp;
            out[dst_off..dst_off + width * spp].copy_from_slice(&row_buf[..width * spp]);
        }
    }
    out
}

fn utm11n_metadata() -> GeoTiffMetadata {
    GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        pixel_scale: Some(vec![30.0, 30.0, 0.0]),
        tiepoints: Some(vec![0.0, 0.0, 0.0, 440_720.0, 3_751_320.0, 0.0]),
        transformation: None,
        keys: vec![
            GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1),
            GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 1),
            GeoKeyEntry::ascii(key_ids::GTCitationGeoKey, "UTM Zone 11N Fixture"),
            GeoKeyEntry::short(key_ids::ProjectedCSTypeGeoKey, 32611),
            GeoKeyEntry::short(key_ids::ProjLinearUnitsGeoKey, 9001),
        ],
    }
}

fn write_bilevel_tiff(path: &Path, width: u32, height: u32, comp: u16) {
    let io = FileIo::create(path).unwrap();
    let mut tif =
        TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .unwrap();
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .unwrap();
    tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    tif.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    tif.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::MinIsWhite as u16]),
    )
    .unwrap();
    tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![height]))
        .unwrap();

    let row_bytes = width.div_ceil(8) as usize;
    for r in 0..height {
        let mut row = vec![0u8; row_bytes];
        for (idx, b) in row.iter_mut().enumerate() {
            *b = if (r as usize + idx).is_multiple_of(2) {
                0xAA
            } else {
                0x55
            };
        }
        tif.write_scanline(&row, r, 0).unwrap();
    }
    let _ = tif.write_directory().unwrap();
    let _ = tif.close().unwrap();
}

struct FailingWriter;

impl std::io::Write for FailingWriter {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("write failed"))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn worldfile_parse_format_and_inject_round_trips() {
    let dir = TempDir::new("wf");
    let ortho = WorldFile::new(10.0, 0.0, 0.0, -10.0, 500_005.0, 4_000_005.0).unwrap();
    assert!(ortho.is_orthogonal_north_up());
    let tfw_text = ortho.format_tfw();
    let reparsed = WorldFile::parse_str(&tfw_text).unwrap();
    assert_eq!(reparsed, ortho);

    let mut host = MemoryTiffHost::new();
    ortho.apply_to_host(&mut host).unwrap();
    let extracted = WorldFile::from_host(&mut host).unwrap();
    assert!((extracted.dx - 10.0).abs() < 1e-9);
    assert!((extracted.dy + 10.0).abs() < 1e-9);
    assert!((extracted.rot_x).abs() < 1e-9);
    assert!((extracted.rot_y).abs() < 1e-9);
    assert!((extracted.x0 - 500_005.0).abs() < 1e-9);
    assert!((extracted.y0 - 4_000_005.0).abs() < 1e-9);

    // Rotated/sheared affine worldfile writes ModelTransformationTag (34264) and strips 33550/33922.
    let rotated = WorldFile::new(8.660_254, -5.0, -5.0, -8.660_254, 100.0, 200.0).unwrap();
    assert!(!rotated.is_orthogonal_north_up());
    rotated.apply_to_host(&mut host).unwrap();
    assert!(
        host.get_tag(libgeotiff_core::tags::TIFFTAG_GEOPIXELSCALE)
            .unwrap()
            .is_none()
    );
    assert!(
        host.get_tag(libgeotiff_core::tags::TIFFTAG_GEOTIEPOINTS)
            .unwrap()
            .is_none()
    );
    assert!(
        host.get_tag(libgeotiff_core::tags::TIFFTAG_GEOTRANSMATRIX)
            .unwrap()
            .is_some()
    );

    let rot_extracted = WorldFile::from_host(&mut host).unwrap();
    assert!((rot_extracted.dx - rotated.dx).abs() < 1e-9);
    assert!((rot_extracted.rot_x - rotated.rot_x).abs() < 1e-9);
    assert!((rot_extracted.rot_y - rotated.rot_y).abs() < 1e-9);
    assert!((rot_extracted.dy - rotated.dy).abs() < 1e-9);
    assert!((rot_extracted.x0 - 100.0).abs() < 1e-9);
    assert!((rot_extracted.y0 - 200.0).abs() < 1e-9);

    let (px, py) = image_to_pcs(&mut host, 0.5, 0.5).unwrap();
    assert!((px - 100.0).abs() < 1e-9);
    assert!((py - 200.0).abs() < 1e-9);

    // Error paths: wrong token count, non-numeric, non-finite, singular, zero negative formatting, file IO.
    assert!(matches!(
        WorldFile::parse_str("1 2 3"),
        Err(CliError::WorldFile(_))
    ));
    assert!(matches!(
        WorldFile::parse_str("1 0 0 -1 abc 0"),
        Err(CliError::WorldFile(_))
    ));
    assert!(matches!(
        WorldFile::parse_str("NaN 0 0 -1 0 0"),
        Err(CliError::WorldFile(_))
    ));
    assert!(matches!(
        WorldFile::parse_str("0 0 0 -1 0 0"),
        Err(CliError::WorldFile(_))
    ));
    assert!(matches!(
        WorldFile::new(1.0, 2.0, 2.0, 4.0, 0.0, 0.0),
        Err(CliError::WorldFile(_))
    ));
    let wf_path = dir.file("negzero.tfw");
    let wf_nz = WorldFile::new(1.0, -0.0, -0.0, -1.0, 0.0, 0.0).unwrap();
    wf_nz.write_file(&wf_path).unwrap();
    assert!(
        !fs::read_to_string(&wf_path)
            .unwrap()
            .contains("-0.0000000000")
    );
    assert_eq!(WorldFile::from_file(&wf_path).unwrap().x0, 0.0);
    assert!(WorldFile::from_file(&dir.file("missing.tfw")).is_err());

    let bad_nan = WorldFile {
        dx: f64::NAN,
        rot_x: 0.0,
        rot_y: 0.0,
        dy: -1.0,
        x0: 0.0,
        y0: 0.0,
    };
    assert!(bad_nan.validate().is_err());
    assert!(bad_nan.apply_to_host(&mut host).is_err());
    assert!(wf_nz.write_file(&dir.file("missing_dir/out.tfw")).is_err());
    let mut empty_host = MemoryTiffHost::new();
    assert!(WorldFile::from_host(&mut empty_host).is_err());
}

#[test]
fn host_adapter_and_cli_error_formatting() {
    let dir = TempDir::new("host");
    let tif_path = dir.file("types.tif");
    write_rgb_sample_tiff(
        &tif_path,
        16,
        16,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&utm11n_metadata()),
    );

    let io = BoxedIo::new(FileIo::open_rw(&tif_path).unwrap());
    let mut tif = TiffFile::open(io, "r+").unwrap();
    tif.merge_field_info(&[
        libgeotiff_cli::host::tiff::FieldInfo::anonymous(
            65010,
            libgeotiff_cli::host::tiff::TiffDataType::Byte,
            libgeotiff_cli::host::tiff::FieldDomain::Main,
        ),
        libgeotiff_cli::host::tiff::FieldInfo::anonymous(
            65015,
            libgeotiff_cli::host::tiff::TiffDataType::Undefined,
            libgeotiff_cli::host::tiff::FieldDomain::Main,
        ),
        libgeotiff_cli::host::tiff::FieldInfo::anonymous(
            65011,
            libgeotiff_cli::host::tiff::TiffDataType::Float,
            libgeotiff_cli::host::tiff::FieldDomain::Main,
        ),
        libgeotiff_cli::host::tiff::FieldInfo::anonymous(
            65012,
            libgeotiff_cli::host::tiff::TiffDataType::SByte,
            libgeotiff_cli::host::tiff::FieldDomain::Main,
        ),
        libgeotiff_cli::host::tiff::FieldInfo::anonymous(
            65013,
            libgeotiff_cli::host::tiff::TiffDataType::SShort,
            libgeotiff_cli::host::tiff::FieldDomain::Main,
        ),
        libgeotiff_cli::host::tiff::FieldInfo::anonymous(
            65014,
            libgeotiff_cli::host::tiff::TiffDataType::SLong,
            libgeotiff_cli::host::tiff::FieldDomain::Main,
        ),
    ]);
    {
        tif.set_field(65015, TagValue::Undefined(vec![7, 8]))
            .unwrap();
        let mut host = TiffFileHost(&mut tif);
        assert_eq!(
            host.get_tag(65015).unwrap(),
            Some(libgeotiff_core::TagData::Byte(vec![7, 8]))
        );
        assert_eq!(
            host.tag_type(libgeotiff_core::tags::TIFFTAG_GEOKEYDIRECTORY),
            libgeotiff_core::TagType::Short
        );
        assert!(host.get_tag(256).unwrap().is_some()); // Long
        assert!(host.get_tag(258).unwrap().is_some()); // Short
        assert!(host.get_tag(270).unwrap().is_some()); // Ascii
        assert!(host.get_tag(282).unwrap().is_some()); // Rational
        assert!(host.get_tag(65000).unwrap().is_none());

        // Exercise all TagData variants round-trip through TiffFileHost
        host.set_tag(65010, libgeotiff_core::TagData::Byte(vec![1, 2]))
            .unwrap();
        assert_eq!(
            host.get_tag(65010).unwrap(),
            Some(libgeotiff_core::TagData::Byte(vec![1, 2]))
        );
        host.set_tag(65011, libgeotiff_core::TagData::Float(vec![1.5]))
            .unwrap();
        assert_eq!(
            host.get_tag(65011).unwrap(),
            Some(libgeotiff_core::TagData::Float(vec![1.5]))
        );
        host.set_tag(65012, libgeotiff_core::TagData::SByte(vec![-3]))
            .unwrap();
        assert_eq!(
            host.get_tag(65012).unwrap(),
            Some(libgeotiff_core::TagData::SByte(vec![-3]))
        );
        host.set_tag(65013, libgeotiff_core::TagData::SShort(vec![-42]))
            .unwrap();
        assert_eq!(
            host.get_tag(65013).unwrap(),
            Some(libgeotiff_core::TagData::SShort(vec![-42]))
        );
        host.set_tag(65014, libgeotiff_core::TagData::SLong(vec![-1000]))
            .unwrap();
        assert_eq!(
            host.get_tag(65014).unwrap(),
            Some(libgeotiff_core::TagData::SLong(vec![-1000]))
        );
        host.set_tag(
            tag_ids::XRESOLUTION as u16,
            libgeotiff_core::TagData::Rational(vec![[96, 1]]),
        )
        .unwrap();
        assert!(host.get_tag(tag_ids::XRESOLUTION as u16).unwrap().is_some());
        host.set_tag(
            tag_ids::IMAGEWIDTH as u16,
            libgeotiff_core::TagData::Long(vec![16]),
        )
        .unwrap();

        // Trigger unsupported TagValue branch (MultiAscii InkNames) & TiffError mapping
        host.0
            .set_field(
                tag_ids::INKNAMES,
                TagValue::MultiAscii(vec!["Cyan".into(), "Magenta".into()]),
            )
            .unwrap();
        assert!(host.get_tag(tag_ids::INKNAMES as u16).is_err());
        assert!(
            host.set_tag(256, libgeotiff_core::TagData::Ascii(b"wrong\0".to_vec()))
                .is_err()
        );

        host.0
            .set_field(tag_ids::SOFTWARE, TagValue::Ascii("host-test".to_owned()))
            .unwrap();
        host.set_tag(
            tag_ids::IMAGEDESCRIPTION as u16,
            libgeotiff_core::TagData::Ascii(b"hello\0".to_vec()),
        )
        .unwrap();
        assert_eq!(
            host.get_tag(tag_ids::IMAGEDESCRIPTION as u16).unwrap(),
            Some(libgeotiff_core::TagData::Ascii(b"hello\0".to_vec()))
        );
        assert!(
            !host
                .remove_tag(libgeotiff_core::tags::TIFFTAG_INTERGRAPH_MATRIX)
                .unwrap()
        );
    }

    // Verify UTM 11N metadata before overwriting with matrix_meta
    let meta = extract_metadata(&mut tif).unwrap();
    assert_eq!(meta.version, GeoTiffVersion::GEOTIFF_1_0);

    // Exercise install_metadata with transformation matrix, Double GeoKeys, and Other placeholder.
    let matrix_meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_1,
        pixel_scale: None,
        tiepoints: None,
        transformation: Some(vec![
            10.0, 0.0, 0.0, 100.0, 0.0, -10.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]),
        keys: vec![
            GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1),
            GeoKeyEntry::short(key_ids::ProjCoordTransGeoKey, 1),
            GeoKeyEntry::double(key_ids::ProjNatOriginLatGeoKey, vec![45.0]),
            GeoKeyEntry {
                key: 65001,
                value: libgeotiff_core::dict::GeoKeyValue::Other {
                    tag_type: libgeotiff_core::dict::TagType::Unknown,
                    count: 1,
                },
            },
        ],
    };
    install_metadata(&mut tif, &matrix_meta).unwrap();
    let extracted_matrix = extract_metadata(&mut tif).unwrap();
    assert_eq!(extracted_matrix.version, GeoTiffVersion::GEOTIFF_1_1);
    assert!(extracted_matrix.transformation.is_some());
    assert!(
        extracted_matrix
            .keys
            .iter()
            .any(|k| k.key == key_ids::ProjNatOriginLatGeoKey)
    );

    // Corrupt proj.db inside temp dir exercises proj_context_from_dir error path
    let bad_proj = TempDir::new("bad_proj");
    fs::write(bad_proj.file("proj.db"), b"not an sqlite database").unwrap();
    assert!(proj_context_from_dir(Some(&bad_proj.path)).is_err());

    strip_geotiff_tags(&mut tif);
    assert!(extract_metadata(&mut tif).unwrap().keys.is_empty());

    // Re-install empty metadata (with keys empty) + OGC 1.1 metadata + error cases
    let empty_meta = GeoTiffMetadata::default();
    install_metadata(&mut tif, &empty_meta).unwrap();
    let bad_ver_meta = GeoTiffMetadata {
        version: GeoTiffVersion::new(2, 1, 0),
        ..GeoTiffMetadata::default()
    };
    assert!(install_metadata(&mut tif, &bad_ver_meta).is_err());
    assert!(
        install_metadata(
            &mut tif,
            &GeoTiffMetadata {
                keys: vec![GeoKeyEntry {
                    key: key_ids::GTModelTypeGeoKey,
                    value: libgeotiff_core::dict::GeoKeyValue::Short(vec![]),
                }],
                ..GeoTiffMetadata::default()
            }
        )
        .is_err()
    );
    assert!(
        install_metadata(
            &mut tif,
            &GeoTiffMetadata {
                keys: vec![GeoKeyEntry::double(key_ids::ProjNatOriginLatGeoKey, vec![])],
                ..GeoTiffMetadata::default()
            }
        )
        .is_err()
    );
    assert!(
        install_metadata(
            &mut tif,
            &GeoTiffMetadata {
                keys: vec![GeoKeyEntry::ascii(key_ids::GTCitationGeoKey, "bad\0ascii")],
                ..GeoTiffMetadata::default()
            }
        )
        .is_err()
    );
    let mut bad_dir_mem = TiffFile::create(
        BoxedIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    bad_dir_mem
        .set_field(
            tag_ids::GEOKEYDIRECTORY,
            TagValue::Shorts(vec![99, 1, 0, 0]),
        )
        .unwrap();
    assert!(extract_metadata(&mut bad_dir_mem).is_err());
    let _ = tif.close().unwrap();

    // Exercise install_metadata errors on read-only ("r") TiffFile (lines 154 and 168)
    let mut ro_src = TiffFile::create(
        BoxedIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    ro_src
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    ro_src
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    ro_src
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    ro_src
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
    ro_src
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
    ro_src
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        )
        .unwrap();
    ro_src
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    ro_src.write_scanline(&[0u8, 1], 0, 0).unwrap();
    ro_src.write_scanline(&[2u8, 3], 1, 0).unwrap();
    let ro_io = ro_src.close().unwrap();
    let mut ro_bytes = vec![0u8; ro_io.len().unwrap() as usize];
    ro_io.read_at(0, &mut ro_bytes).unwrap();

    // Write bad GeoKeyDirectory version 99 to a closed TIFF and verify inspect_tiff_file errs
    let mut bad_geokey_rw =
        TiffFile::open(BoxedIo::new(MemIo::from_vec(ro_bytes.clone())), "r+").unwrap();
    bad_geokey_rw
        .set_field(
            tag_ids::GEOKEYDIRECTORY,
            TagValue::Shorts(vec![99, 1, 0, 0]),
        )
        .unwrap();
    let bad_geokey_io = bad_geokey_rw.close().unwrap();
    let mut bad_geokey_bytes = vec![0u8; bad_geokey_io.len().unwrap() as usize];
    bad_geokey_io.read_at(0, &mut bad_geokey_bytes).unwrap();
    let mut bad_geokey_ro =
        TiffFile::open(BoxedIo::new(MemIo::from_vec(bad_geokey_bytes)), "r").unwrap();
    assert!(
        listgeo::inspect_tiff_file(&mut bad_geokey_ro, &ListGeoOptions::default(), None).is_err()
    );

    let mut ro_tif = TiffFile::open(BoxedIo::new(MemIo::from_vec(ro_bytes.clone())), "r").unwrap();
    let dbl_meta = GeoTiffMetadata {
        pixel_scale: Some(vec![1.0, 1.0, 0.0]),
        ..GeoTiffMetadata::default()
    };
    assert!(install_metadata(&mut ro_tif, &dbl_meta).is_err());

    let mut ro_tif_keys = TiffFile::open(BoxedIo::new(MemIo::from_vec(ro_bytes)), "r").unwrap();
    let key_only_meta = GeoTiffMetadata {
        keys: vec![GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 2)],
        ..GeoTiffMetadata::default()
    };
    assert!(install_metadata(&mut ro_tif_keys, &key_only_meta).is_err());

    // Raw TIFF with non-Double ModelPixelScaleTag (SHORT) opens cleanly matching C libtiff while skipping malformed tag 33550
    let mut short_scale_tif = Vec::new();
    short_scale_tif.extend_from_slice(b"II");
    short_scale_tif.extend_from_slice(&42u16.to_le_bytes());
    short_scale_tif.extend_from_slice(&8u32.to_le_bytes());
    let entries: [(u16, u16, u32, u32); 6] = [
        (256, 4, 1, 2),
        (257, 4, 1, 2),
        (258, 3, 1, 8),
        (273, 4, 1, 8 + 2 + 6 * 12 + 4),
        (279, 4, 1, 4),
        (33550, 3, 1, 42),
    ];
    short_scale_tif.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, cnt, val) in entries {
        short_scale_tif.extend_from_slice(&tag.to_le_bytes());
        short_scale_tif.extend_from_slice(&ty.to_le_bytes());
        short_scale_tif.extend_from_slice(&cnt.to_le_bytes());
        short_scale_tif.extend_from_slice(&val.to_le_bytes());
    }
    short_scale_tif.extend_from_slice(&0u32.to_le_bytes());
    short_scale_tif.extend_from_slice(&[1, 2, 3, 4]);
    let opened_short_scale =
        TiffFile::open(BoxedIo::new(MemIo::from_vec(short_scale_tif)), "r").unwrap();
    assert_eq!(
        opened_short_scale.get_field(33550).as_deref(),
        Some(&TagValue::Doubles(vec![42.0]))
    );
    assert!(TiffFile::open(BoxedIo::new(MemIo::from_vec(b"II*\x00".to_vec())), "r").is_err());

    // Exercise CliError Display & From conversions and ProjEpsgResolver branches.
    let e_io = CliError::from(std::io::Error::other("io-msg"));
    assert!(e_io.to_string().contains("io-msg"));
    let e_tiff = CliError::from(libgeotiff_cli::host::tiff::TiffError::ReadOnly);
    assert!(e_tiff.to_string().contains("TIFF"));
    let e_gtif = CliError::from(libgeotiff_core::GeoTiffError::MissingGeoreference);
    assert!(e_gtif.to_string().contains("GeoTIFF"));
    let e_imp = CliError::from(gtif_import("").unwrap_err());
    assert!(e_imp.to_string().contains("import"));
    let e_norm = CliError::from(libgeotiff_core::normalize::NormalizeError::NotFound(
        "x".into(),
    ));
    assert!(e_norm.to_string().contains("normalization"));
    let e_codec = CliError::Codec("bad".into());
    assert!(e_codec.to_string().contains("codec"));
    let e_usage = CliError::Usage("bad usage".into());
    assert_eq!(e_usage.to_string(), "bad usage");

    assert!(proj_context_from_dir(Some(&dir.file("nope"))).is_err());
    let ctx = proj_context_from_dir(Some(&dir.path)).unwrap();
    let resolver = libgeotiff_cli::host::ProjEpsgResolver(&ctx);
    assert!(resolver.resolve_epsg_name(EpsgDomain::Crs, 32611).is_some());
    assert!(
        resolver
            .resolve_epsg_name(EpsgDomain::Datum, 6326)
            .is_some()
    );
    assert!(
        resolver
            .resolve_epsg_name(EpsgDomain::PrimeMeridian, 8901)
            .is_some()
    );
    assert!(
        resolver
            .resolve_epsg_name(EpsgDomain::Ellipsoid, 7030)
            .is_some()
    );
    assert!(
        resolver
            .resolve_epsg_name(EpsgDomain::UnitOfMeasure, 9001)
            .is_some()
    );
    assert!(
        resolver
            .resolve_epsg_name(EpsgDomain::UnitOfMeasure, 9102)
            .is_some()
    );
    assert!(
        resolver
            .resolve_epsg_name(EpsgDomain::UnitOfMeasure, 65000)
            .is_none()
    );
    assert!(
        resolver
            .resolve_epsg_name(EpsgDomain::UnitOfMeasure, -1)
            .is_none()
    );
    assert_eq!(
        resolver.resolve_epsg_name(EpsgDomain::CoordinateOperation, 16011),
        Some("UTM zone 11N".to_string())
    );
    assert_eq!(
        resolver.resolve_epsg_name(EpsgDomain::CoordinateOperation, 99999),
        None
    );

    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_cli_with_io(["-h"], &mut out, &mut err, listgeo::run);
    assert_eq!(code, std::process::ExitCode::SUCCESS);
    assert!(String::from_utf8(out).unwrap().contains("Usage: listgeo"));

    let mut out2 = Vec::new();
    let mut err2 = Vec::new();
    let code2 = run_cli_with_io(["--bogus"], &mut out2, &mut err2, applygeo::run);
    assert_eq!(code2, std::process::ExitCode::FAILURE);
    assert!(String::from_utf8(err2).unwrap().contains("unknown option"));
}

#[test]
fn listgeo_all_flags_multi_ifd_st_test_and_errors() {
    let dir = TempDir::new("listgeo");
    let tif_path = dir.file("utm.tif");
    write_rgb_sample_tiff(
        &tif_path,
        24,
        16,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&utm11n_metadata()),
    );

    // Subprocess CLI flags: -d, -tfw, -proj4, -no_norm, -st_test, -t, -h
    let st_bin = Command::new(env!("CARGO_BIN_EXE_listgeo"))
        .args(["-st_test", "-proj4"])
        .output()
        .unwrap();
    assert!(st_bin.status.success(), "{st_bin:?}");
    let st_stdout = String::from_utf8(st_bin.stdout).unwrap();
    assert!(st_stdout.contains("SimpleTags self-test passed."));
    assert!(st_stdout.contains("PROJ.4 Definition: +proj=utm +zone=32"));

    let list_bin = Command::new(env!("CARGO_BIN_EXE_listgeo"))
        .args(["-d", "-tfw", "-proj4", tif_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(list_bin.status.success(), "{list_bin:?}");
    let out_str = String::from_utf8(list_bin.stdout).unwrap();
    assert!(out_str.contains("PCS = 32611"));
    assert!(out_str.contains("PROJ.4 Definition: +proj=utm +zone=11"));
    assert!(out_str.contains("Corner Coordinates:"));
    assert!(out_str.contains("-117.")); // decimal degrees with -d

    let expected_tfw = dir.file("utm.tfw");
    assert!(expected_tfw.exists());
    let parsed_tfw = WorldFile::from_file(&expected_tfw).unwrap();
    assert!((parsed_tfw.dx - 30.0).abs() < 1e-9);
    assert!((parsed_tfw.dy + 30.0).abs() < 1e-9);
    assert!((parsed_tfw.x0 - 440_735.0).abs() < 1e-9);
    assert!((parsed_tfw.y0 - 3_751_305.0).abs() < 1e-9);

    // -no_norm and DMS (default) and -t override
    let proj_dir_arg = if Path::new("/usr/share/proj").is_dir() {
        "/usr/share/proj".to_owned()
    } else {
        dir.path.to_str().unwrap().to_owned()
    };
    let mut buf = Vec::new();
    listgeo::run(
        &[
            "-no_norm".into(),
            "-t".into(),
            proj_dir_arg,
            tif_path.to_str().unwrap().into(),
        ],
        &mut buf,
    )
    .unwrap();
    let no_norm_str = String::from_utf8(buf).unwrap();
    assert!(no_norm_str.contains("Geotiff_Information:"));
    assert!(!no_norm_str.contains("Corner Coordinates:"));

    // Geographic model (Model = 2) with DMS corners
    let geo_path = dir.file("geographic.tif");
    let geo_meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_1,
        pixel_scale: Some(vec![0.01, 0.01, 0.0]),
        tiepoints: Some(vec![0.0, 0.0, 0.0, -120.5, 45.25, 0.0]),
        transformation: None,
        keys: vec![
            GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 2),
            GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 1),
            GeoKeyEntry::short(key_ids::GeographicTypeGeoKey, 4326),
        ],
    };
    write_rgb_sample_tiff(
        &geo_path,
        10,
        10,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&geo_meta),
    );
    let mut gbuf = Vec::new();
    listgeo::run(&[geo_path.to_str().unwrap().into()], &mut gbuf).unwrap();
    let gstr = String::from_utf8(gbuf).unwrap();
    assert!(gstr.contains("120d30'"));
    assert!(gstr.contains("45d15'"));

    // Multi-IFD file inspection (default all dirs and -dir 1)
    let multi_path = dir.file("multi.tif");
    {
        let io = BoxedIo::new(FileIo::create(&multi_path).unwrap());
        let mut tif =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        for dir_i in 0..2u32 {
            tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                .unwrap();
            if dir_i == 1 {
                install_metadata(&mut tif, &utm11n_metadata()).unwrap();
            }
            let row = vec![dir_i as u8; 8];
            for r in 0..8 {
                tif.write_scanline(&row, r, 0).unwrap();
            }
            let _ = tif.write_directory().unwrap();
        }
        let _ = tif.close().unwrap();
    }
    let mut mbuf = Vec::new();
    listgeo::run(&[multi_path.to_str().unwrap().into()], &mut mbuf).unwrap();
    let mstr = String::from_utf8(mbuf).unwrap();
    assert!(mstr.contains("Directory 0:"));
    assert!(mstr.contains("Directory 1:"));
    assert!(mstr.contains("No GeoKeys found."));
    assert!(mstr.contains("PCS = 32611"));

    let mut d1_buf = Vec::new();
    listgeo::run(
        &[
            "-dir".into(),
            "1".into(),
            "-tfw".into(),
            multi_path.to_str().unwrap().into(),
        ],
        &mut d1_buf,
    )
    .unwrap();
    assert!(dir.file("multi.tfw").exists());

    // Multi-IFD -tfw without -dir skips un-georeferenced IFD 0 and writes IFD 1's .tfw
    let multi_tfw_auto = dir.file("multi_auto.tif");
    fs::copy(&multi_path, &multi_tfw_auto).unwrap();
    listgeo::run(
        &["-tfw".into(), multi_tfw_auto.to_str().unwrap().into()],
        &mut Vec::new(),
    )
    .unwrap();
    assert!(dir.file("multi_auto.tfw").exists());

    // Un-georeferenced multi-IFD with -tfw must return MissingGeoreference
    let multi_nogeo = dir.file("multi_nogeo.tif");
    {
        let io = FileIo::create(&multi_nogeo).unwrap();
        let mut tif =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        for _ in 0..2 {
            tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
                .unwrap();
            tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
            for r in 0..4 {
                tif.write_scanline(&[0u8; 4], r, 0).unwrap();
            }
            let _ = tif.write_directory().unwrap();
        }
        let _ = tif.close().unwrap();
    }
    assert!(
        listgeo::run(
            &["-tfw".into(), multi_nogeo.to_str().unwrap().into()],
            &mut Vec::new(),
        )
        .is_err()
    );

    // 3-tiepoint MultiTiepointAffine & unprojected ModelType=3 corner formatting
    let gcp_tif = dir.file("gcp.tif");
    let gcp_meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        pixel_scale: None,
        tiepoints: Some(vec![
            0.0, 0.0, 0.0, 100.0, 200.0, 0.0, 8.0, 0.0, 0.0, 180.0, 200.0, 0.0, 0.0, 8.0, 0.0,
            100.0, 120.0, 0.0,
        ]),
        transformation: None,
        keys: vec![GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 3)],
    };
    write_rgb_sample_tiff(
        &gcp_tif,
        8,
        8,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&gcp_meta),
    );
    let mut gcp_out = Vec::new();
    listgeo::run(&[gcp_tif.to_str().unwrap().into()], &mut gcp_out).unwrap();
    assert!(
        !String::from_utf8(gcp_out)
            .unwrap()
            .contains("Corner Coordinates:")
    );

    let geocentric_tif = dir.file("geocentric.tif");
    let gc_meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        pixel_scale: Some(vec![10.0, 10.0, 0.0]),
        tiepoints: Some(vec![0.0, 0.0, 0.0, 1000.0, 2000.0, 0.0]),
        transformation: None,
        keys: vec![GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 3)],
    };
    write_rgb_sample_tiff(
        &geocentric_tif,
        8,
        8,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&gc_meta),
    );
    let mut gc_out = Vec::new();
    listgeo::run(
        &["-proj4".into(), geocentric_tif.to_str().unwrap().into()],
        &mut gc_out,
    )
    .unwrap();
    assert!(
        String::from_utf8(gc_out)
            .unwrap()
            .contains("Corner Coordinates:")
    );
    assert!(listgeo::run(&[], &mut Vec::new()).is_err());
    assert!(
        listgeo::run(
            &[
                "-st_test".into(),
                "-t".into(),
                dir.file("no_such").to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );

    // Extensionless worldfile path check
    assert_eq!(
        listgeo::worldfile_path_for(Path::new("/tmp/noext")),
        PathBuf::from("/tmp/noext.tfw")
    );

    // Error paths: missing input, bad flags, -dir OOB, -tfw on un-georeferenced TIFF
    assert!(listgeo::parse_args(&[]).is_err());
    assert!(listgeo::parse_args(&["-t".into()]).is_err());
    assert!(listgeo::parse_args(&["-dir".into()]).is_err());
    assert!(listgeo::parse_args(&["-dir".into(), "abc".into()]).is_err());
    assert!(listgeo::parse_args(&["--unknown".into()]).is_err());
    assert!(listgeo::parse_args(&["a.tif".into(), "b.tif".into()]).is_err());
    assert!(listgeo::parse_args(&["-st_test".into(), "a.tif".into()]).is_err());
    assert!(listgeo::parse_args(&["-st_test".into(), "-tfw".into()]).is_err());
    let mut ebuf = Vec::new();
    assert!(
        listgeo::run(
            &[
                "-dir".into(),
                "5".into(),
                multi_path.to_str().unwrap().into()
            ],
            &mut ebuf
        )
        .is_err()
    );
    assert!(
        listgeo::run(
            &[
                "-dir".into(),
                "0".into(),
                "-tfw".into(),
                multi_path.to_str().unwrap().into()
            ],
            &mut ebuf
        )
        .is_err()
    );

    let bad_bin = Command::new(env!("CARGO_BIN_EXE_listgeo"))
        .arg(dir.file("nonexistent.tif"))
        .output()
        .unwrap();
    assert!(!bad_bin.status.success());

    let corrupt_tif = dir.file("corrupt.tif");
    fs::write(&corrupt_tif, b"not a valid tiff file at all").unwrap();
    assert!(listgeo::run(&[corrupt_tif.to_str().unwrap().into()], &mut ebuf).is_err());
    assert!(listgeo::run(&["-h".into()], &mut FailingWriter).is_err());
    assert!(listgeo::run(&["-st_test".into(), "-h".into()], &mut FailingWriter).is_err());
    // Cover -st_test writing to FailingWriter without -h
    let mut st_fail_w = FailingWriter;
    assert!(listgeo::run(&["-st_test".into()], &mut st_fail_w).is_err());
    // Cover listgeo file run writing to FailingWriter
    assert!(listgeo::run(&[tif_path.to_str().unwrap().into()], &mut FailingWriter).is_err());

    // Cover -st_test with -no_norm and -st_test without -proj4
    let mut st2 = Vec::new();
    listgeo::run(&["-st_test".into(), "-no_norm".into()], &mut st2).unwrap();
    let _ = ListGeoOptions::default();
}

#[test]
fn applygeo_tfw_and_geo_inject_preserving_pixels() {
    let dir = TempDir::new("applygeo");
    let tif_path = dir.file("target.tif");
    write_rgb_sample_tiff(
        &tif_path,
        24,
        18,
        PlanarConfig::Contig,
        None,
        compression::LZW,
        false,
        None,
    );
    let before_pixels = read_rgb_pixels(&tif_path);

    // 1. Inject orthogonal .tfw via subprocess
    let tfw_path = dir.file("ortho.tfw");
    let ortho = WorldFile::new(15.0, 0.0, 0.0, -15.0, 300_007.5, 4_500_007.5).unwrap();
    ortho.write_file(&tfw_path).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_applygeo"))
        .args([tfw_path.to_str().unwrap(), tif_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(status.status.success(), "{status:?}");
    assert_eq!(read_rgb_pixels(&tif_path), before_pixels);

    let io = BoxedIo::new(FileIo::open(&tif_path).unwrap());
    let mut check = TiffFile::open(io, "r").unwrap();
    let extracted = WorldFile::from_host(&mut TiffFileHost(&mut check)).unwrap();
    assert!((extracted.x0 - 300_007.5).abs() < 1e-9);
    assert!((extracted.y0 - 4_500_007.5).abs() < 1e-9);
    assert!(matches!(
        check.get_field(tag_ids::IMAGEDESCRIPTION).as_deref(),
        Some(TagValue::Ascii(s)) if s == "Test GeoTIFF Fixture"
    ));
    drop(check);

    // 2. Inject rotated .tfw (overwriting orthogonal tags with ModelTransformationTag 34264)
    let rot_tfw_path = dir.file("rotated.tfw");
    let rot = WorldFile::new(12.0, -3.0, 4.0, -10.0, 1000.0, 2000.0).unwrap();
    rot.write_file(&rot_tfw_path).unwrap();
    applygeo::apply_file_to_tiff(&rot_tfw_path, &tif_path).unwrap();
    assert_eq!(read_rgb_pixels(&tif_path), before_pixels);
    let check2 = TiffFile::open(FileIo::open(&tif_path).unwrap(), "r").unwrap();
    assert!(check2.get_field(tag_ids::GEOPIXELSCALE).is_none());
    assert!(check2.get_field(tag_ids::GEOTRANSFORMATIONMATRIX).is_some());
    drop(check2);

    // 3. Inject .geo (listgeo Geotiff_Information:) file via applygeo
    let geo_path = dir.file("utm.geo");
    let mut gmeta_out = Vec::new();
    let src_with_geo = dir.file("src_geo.tif");
    write_rgb_sample_tiff(
        &src_with_geo,
        16,
        16,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&utm11n_metadata()),
    );
    listgeo::run(
        &["-no_norm".into(), src_with_geo.to_str().unwrap().into()],
        &mut gmeta_out,
    )
    .unwrap();
    fs::write(&geo_path, gmeta_out).unwrap();
    applygeo::apply_file_to_tiff(&geo_path, &tif_path).unwrap();
    assert_eq!(read_rgb_pixels(&tif_path), before_pixels);

    let mut check3 = TiffFile::open(BoxedIo::new(FileIo::open(&tif_path).unwrap()), "r").unwrap();
    let m3 = extract_metadata(&mut check3).unwrap();
    assert!(!m3.keys.is_empty());

    // Error & help cases
    let mut out = Vec::new();
    applygeo::run(&["-h".into()], &mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("Usage: applygeo"));
    assert!(applygeo::parse_args(&["only_one".into()]).is_err());
    assert!(applygeo::apply_file_to_tiff(&dir.file("nope.tfw"), &tif_path).is_err());

    let bad_tfw = dir.file("bad.tfw");
    fs::write(&bad_tfw, "1 2 3\n").unwrap();
    let fail_bin = Command::new(env!("CARGO_BIN_EXE_applygeo"))
        .args([bad_tfw.to_str().unwrap(), tif_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!fail_bin.status.success());

    assert!(applygeo::apply_file_to_tiff(&tfw_path, &dir.file("missing.tif")).is_err());
    let not_tif = dir.file("not_tif.tif");
    fs::write(&not_tif, b"invalid tiff bytes").unwrap();
    assert!(applygeo::apply_file_to_tiff(&tfw_path, &not_tif).is_err());
    let bad_geo = dir.file("bad.geo");
    fs::write(&bad_geo, "Geotiff_Information:\nInvalidVersion\n").unwrap();
    assert!(applygeo::apply_file_to_tiff(&bad_geo, &tif_path).is_err());
    assert!(applygeo::run(&["-h".into()], &mut FailingWriter).is_err());
}

#[test]
fn geotifcp_layouts_planar_codecs_bigtiff_and_geo_flags() {
    let dir = TempDir::new("geotifcp");
    let src_path = dir.file("src_contig_strip.tif");
    let meta = utm11n_metadata();
    write_rgb_sample_tiff(
        &src_path,
        45,
        37,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&meta),
    );
    let expected_pixels = read_rgb_pixels(&src_path);

    // 1. Plain copy without -g/-4/-e preserves existing GeoTIFF tags & GeoKeys
    let plain_copy = dir.file("plain.tif");
    geotifcp::run(
        &[
            src_path.to_str().unwrap().into(),
            plain_copy.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(read_rgb_pixels(&plain_copy), expected_pixels);
    let mut plain_tif =
        TiffFile::open(BoxedIo::new(FileIo::open(&plain_copy).unwrap()), "r").unwrap();
    let plain_meta = extract_metadata(&mut plain_tif).unwrap();
    assert_eq!(plain_meta, meta);
    drop(plain_tif);

    // Non-GeoTIFF input copied without -g/-4/-e stays free of GeoTIFF tags
    let non_geo_in = dir.file("non_geo_in.tif");
    write_rgb_sample_tiff(
        &non_geo_in,
        16,
        16,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        None,
    );
    let non_geo_out = dir.file("non_geo_out.tif");
    geotifcp::run(
        &[
            non_geo_in.to_str().unwrap().into(),
            non_geo_out.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let mut non_geo_tif =
        TiffFile::open(BoxedIo::new(FileIo::open(&non_geo_out).unwrap()), "r").unwrap();
    assert!(extract_metadata(&mut non_geo_tif).unwrap().keys.is_empty());
    assert!(non_geo_tif.get_field(tag_ids::GEOTIEPOINTS).is_none());
    drop(non_geo_tif);

    // 2. Subprocess: striped -> tiled (16x16), separate planar, LZW:2, BigTIFF (-8), -g meta, -e override
    let meta_txt = dir.file("meta.geo");
    let mut meta_out = Vec::new();
    listgeo::run(
        &["-no_norm".into(), src_path.to_str().unwrap().into()],
        &mut meta_out,
    )
    .unwrap();
    fs::write(&meta_txt, meta_out).unwrap();

    let override_tfw = dir.file("override.tfw");
    WorldFile::new(5.0, 0.0, 0.0, -5.0, 600_002.5, 4_000_002.5)
        .unwrap()
        .write_file(&override_tfw)
        .unwrap();

    let tiled_sep_big = dir.file("tiled_sep_big.tif");
    let out = Command::new(env!("CARGO_BIN_EXE_geotifcp"))
        .args([
            "-g",
            meta_txt.to_str().unwrap(),
            "-e",
            override_tfw.to_str().unwrap(),
            "-c",
            "lzw:2",
            "-p",
            "separate",
            "-t",
            "16",
            "16",
            "-8",
            src_path.to_str().unwrap(),
            tiled_sep_big.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(read_rgb_pixels(&tiled_sep_big), expected_pixels);

    let mut big_tif =
        TiffFile::open(BoxedIo::new(FileIo::open(&tiled_sep_big).unwrap()), "r").unwrap();
    assert!(big_tif.is_bigtiff());
    assert!(big_tif.is_tiled());
    assert_eq!(
        big_tif.get_field(tag_ids::COMPRESSION).unwrap().first_u64(),
        Some(u64::from(compression::LZW))
    );
    assert_eq!(
        big_tif
            .get_field(tag_ids::PLANARCONFIG)
            .unwrap()
            .first_u64(),
        Some(2)
    );
    let wf_back = WorldFile::from_host(&mut TiffFileHost(&mut big_tif)).unwrap();
    assert!((wf_back.x0 - 600_002.5).abs() < 1e-9);
    assert!((wf_back.dx - 5.0).abs() < 1e-9);
    drop(big_tif);

    // 3. Tiled separate -> stripped contig via -s -r 11 -p contig -c packbits -4 "+proj=utm +zone=10 +datum=WGS84" -B
    let stripped_back = dir.file("stripped_back.tif");
    geotifcp::run(
        &[
            "-4".into(),
            "+proj=utm +zone=10 +datum=WGS84".into(),
            "-c".into(),
            "packbits".into(),
            "-p".into(),
            "contig".into(),
            "-s".into(),
            "-r".into(),
            "11".into(),
            "-B".into(),
            tiled_sep_big.to_str().unwrap().into(),
            stripped_back.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(read_rgb_pixels(&stripped_back), expected_pixels);
    let mut back_tif =
        TiffFile::open(BoxedIo::new(FileIo::open(&stripped_back).unwrap()), "r").unwrap();
    assert!(!back_tif.is_tiled());
    assert!(!back_tif.is_bigtiff());
    assert!(back_tif.is_big_endian());
    let back_meta = extract_metadata(&mut back_tif).unwrap();
    assert!(!back_meta.keys.is_empty());
    drop(back_tif);

    // 4. Bilevel CCITT G3 / G4 / RLE / RLEW re-encoding
    let bw_in = dir.file("bw.tif");
    write_bilevel_tiff(&bw_in, 40, 12, compression::NONE);
    for (name, c_arg) in [
        ("g3.tif", "g3:2d:fill"),
        ("g3_1d.tif", "g3:1d"),
        ("g4.tif", "g4"),
        ("rle.tif", "rle"),
        ("rlew.tif", "rlew"),
    ] {
        let out_p = dir.file(name);
        geotifcp::run(
            &[
                "-c".into(),
                c_arg.into(),
                bw_in.to_str().unwrap().into(),
                out_p.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
    }

    // 5. -w / -l / -t bare / -L / Preserve tiled / stripped Separate / -c none / multi-IFD preservation
    let tiled_wl = dir.file("tiled_wl.tif");
    geotifcp::run(
        &[
            "-w".into(),
            "32".into(),
            "-l".into(),
            "32".into(),
            "-L".into(),
            src_path.to_str().unwrap().into(),
            tiled_wl.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(read_rgb_pixels(&tiled_wl), expected_pixels);

    // Preserve tiled layout when copying tiled input without -t/-r/-s, and explicit -c none
    let tiled_preserved = dir.file("tiled_preserved.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "none".into(),
            tiled_wl.to_str().unwrap().into(),
            tiled_preserved.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(read_rgb_pixels(&tiled_preserved), expected_pixels);

    // Stripped Separate -> Stripped Separate fast path (planes == spp)
    let stripped_sep = dir.file("stripped_sep.tif");
    write_rgb_sample_tiff(
        &stripped_sep,
        45,
        37,
        PlanarConfig::Separate,
        None,
        compression::NONE,
        false,
        None,
    );
    let stripped_sep_copy = dir.file("stripped_sep_copy.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "packbits".into(),
            stripped_sep.to_str().unwrap().into(),
            stripped_sep_copy.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(read_rgb_pixels(&stripped_sep_copy), expected_pixels);

    // Multi-IFD geotifcp preserves all directories while applying -4 only to dir 0
    let multi_cp_in = dir.file("multi_cp_in.tif");
    {
        let io = FileIo::create(&multi_cp_in).unwrap();
        let mut tif =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        for dir_i in 0..2u8 {
            tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
                .unwrap();
            tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
                .unwrap();
            tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
                .unwrap();
            for r in 0..8 {
                tif.write_scanline(&[dir_i + 1; 8], r, 0).unwrap();
            }
            let _ = tif.write_directory().unwrap();
        }
        let _ = tif.close().unwrap();
    }
    let multi_cp_out = dir.file("multi_cp_out.tif");
    geotifcp::run(
        &[
            "-4".into(),
            "+proj=longlat +datum=WGS84".into(),
            multi_cp_in.to_str().unwrap().into(),
            multi_cp_out.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let mut multi_verify =
        TiffFile::open(BoxedIo::new(FileIo::open(&multi_cp_out).unwrap()), "r").unwrap();
    assert_eq!(multi_verify.number_of_directories().unwrap(), 2);
    let _ = multi_verify.set_directory(0).unwrap();
    assert!(!extract_metadata(&mut multi_verify).unwrap().keys.is_empty());
    let _ = multi_verify.set_directory(1).unwrap();
    assert!(extract_metadata(&mut multi_verify).unwrap().keys.is_empty());
    drop(multi_verify);

    // Help & comprehensive parser / codec error coverage
    let mut help_buf = Vec::new();
    geotifcp::run(&["--help".into()], &mut help_buf).unwrap();
    assert!(
        String::from_utf8(help_buf)
            .unwrap()
            .contains("Usage: geotifcp")
    );

    for bad_spec in [
        "boguscodec",
        "lzw:9",
        "zip:9",
        "zip:pbad",
        "zip:sbad",
        "zstd:pbad",
        "lzma:pbad",
        "webp:lossy",
        "webp:pbad",
        "jpeg:0",
        "jpeg:101",
        "jpeg:bad",
        "lerc:-1.0",
        "lerc:NaN",
        "lerc:pbad",
        "lerc:sbad",
        "lerc:bad",
        "g3:99",
        "pixarlog:99",
        "packbits:extra",
    ] {
        assert!(
            matches!(
                geotifcp::parse_compression_spec(bad_spec),
                Err(CliError::Codec(_))
            ),
            "expected error for {bad_spec}"
        );
    }

    // Valid compression specs parser checks (all 21-codec writable schemes & sub-options)
    assert_eq!(
        geotifcp::parse_compression_spec("lzw:").unwrap().scheme,
        compression::LZW
    );
    let zip_spec = geotifcp::parse_compression_spec("zip:2:p6:s1").unwrap();
    assert_eq!(zip_spec.scheme, compression::ADOBE_DEFLATE);
    assert_eq!(zip_spec.predictor, Some(2));
    assert_eq!(zip_spec.level, Some(6));
    assert_eq!(zip_spec.subcodec, Some(1));
    assert_eq!(
        geotifcp::parse_compression_spec("deflate:p9:s0")
            .unwrap()
            .scheme,
        compression::ADOBE_DEFLATE
    );
    assert_eq!(
        geotifcp::parse_compression_spec("zstd:2:p3").unwrap().level,
        Some(3)
    );
    assert_eq!(
        geotifcp::parse_compression_spec("lzma:2:p3")
            .unwrap()
            .predictor,
        Some(2)
    );
    let webp_spec = geotifcp::parse_compression_spec("webp:lossless:p80").unwrap();
    assert_eq!(webp_spec.scheme, compression::WEBP);
    assert_eq!(webp_spec.webp_lossless, Some(1));
    assert_eq!(webp_spec.level, Some(80));
    let jpeg_rgb_spec = geotifcp::parse_compression_spec("jpeg:r:85").unwrap();
    assert_eq!(jpeg_rgb_spec.jpeg_color_mode, Some(1));
    assert_eq!(jpeg_rgb_spec.jpeg_quality, Some(85));
    assert_eq!(
        geotifcp::parse_compression_spec("jpeg:raw")
            .unwrap()
            .jpeg_color_mode,
        Some(0)
    );
    let lerc_spec = geotifcp::parse_compression_spec("lerc:0.5:s2:p3").unwrap();
    assert_eq!(lerc_spec.scheme, compression::LERC);
    assert_eq!(lerc_spec.lerc_max_z_error, Some(0.5));
    assert_eq!(lerc_spec.subcodec, Some(2));
    assert_eq!(lerc_spec.level, Some(3));
    assert_eq!(
        geotifcp::parse_compression_spec("jbig").unwrap().scheme,
        compression::JBIG
    );
    assert_eq!(
        geotifcp::parse_compression_spec("pixarlog:6")
            .unwrap()
            .level,
        Some(6)
    );
    assert_eq!(
        geotifcp::parse_compression_spec("sgilog").unwrap().scheme,
        compression::SGILOG
    );
    assert_eq!(
        geotifcp::parse_compression_spec("sgilog24").unwrap().scheme,
        compression::SGILOG24
    );

    for bad_args in [
        vec!["only_one".into()],
        vec!["-g".into()],
        vec!["-w".into(), "abc".into(), "a".into(), "b".into()],
        vec!["-p".into(), "bogus".into(), "a".into(), "b".into()],
        vec!["-t".into(), "0".into(), "16".into(), "a".into(), "b".into()],
        vec!["-w".into(), "0".into(), "a".into(), "b".into()],
        vec!["-l".into(), "0".into(), "a".into(), "b".into()],
        vec!["-r".into(), "0".into(), "a".into(), "b".into()],
        vec!["-t".into(), "-s".into(), "a".into(), "b".into()],
        vec!["-s".into(), "-t".into(), "a".into(), "b".into()],
        vec![
            "-r".into(),
            "8".into(),
            "-w".into(),
            "16".into(),
            "a".into(),
            "b".into(),
        ],
        vec![
            "-s".into(),
            "-l".into(),
            "16".into(),
            "a".into(),
            "b".into(),
        ],
        vec!["-t".into(), "-r".into(), "8".into(), "a".into(), "b".into()],
        vec!["--badflag".into(), "a".into(), "b".into()],
    ] {
        assert!(geotifcp::parse_args(&bad_args).is_err(), "{bad_args:?}");
    }

    let parsed_bare_t =
        geotifcp::parse_args(&["-t".into(), "in.tif".into(), "out.tif".into()]).unwrap();
    assert_eq!(
        parsed_bare_t.layout,
        LayoutOverride::Tiled {
            width: None,
            height: None,
        }
    );
    let parsed_t_after_w = geotifcp::parse_args(&[
        "-w".into(),
        "16".into(),
        "-t".into(),
        "32".into(),
        "32".into(),
        "in.tif".into(),
        "out.tif".into(),
    ])
    .unwrap();
    assert_eq!(
        parsed_t_after_w.layout,
        LayoutOverride::Tiled {
            width: Some(32),
            height: Some(32),
        }
    );
    let parsed_t_then_w = geotifcp::parse_args(&[
        "-t".into(),
        "-w".into(),
        "32".into(),
        "in.tif".into(),
        "out.tif".into(),
    ])
    .unwrap();
    assert_eq!(
        parsed_t_then_w.layout,
        LayoutOverride::Tiled {
            width: Some(32),
            height: None,
        }
    );
    let parsed_l_only = geotifcp::parse_args(&[
        "-l".into(),
        "32".into(),
        "-s".into(),
        "in.tif".into(),
        "out.tif".into(),
    ]);
    assert!(parsed_l_only.is_err());
    assert_eq!(
        geotifcp::parse_args(&["-l".into(), "32".into(), "in.tif".into(), "out.tif".into()])
            .unwrap()
            .layout,
        LayoutOverride::Tiled {
            width: None,
            height: Some(32),
        }
    );
    assert_eq!(
        geotifcp::parse_args(&["-s".into(), "-s".into(), "in.tif".into(), "out.tif".into(),])
            .unwrap()
            .layout,
        LayoutOverride::Stripped {
            rows_per_strip: None,
        }
    );

    // Sub-byte multi-sample PlanarConfig change must fail cleanly rather than corrupting bits,
    // while single-sample PlanarConfig=Separate stays valid.
    let bw_sep_ok = dir.file("bw_sep_ok.tif");
    geotifcp::run(
        &[
            "-p".into(),
            "separate".into(),
            bw_in.to_str().unwrap().into(),
            bw_sep_ok.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();

    let subbyte_2ch = dir.file("subbyte_2ch.tif");
    {
        let io = FileIo::create(&subbyte_2ch).unwrap();
        let mut tif =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
            .unwrap();
        tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .unwrap();
        tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        tif.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        let row = vec![0x12u8; 8];
        for r in 0..4 {
            tif.write_scanline(&row, r, 0).unwrap();
        }
        let _ = tif.write_directory().unwrap();
        let _ = tif.close().unwrap();
    }
    let bw_sep_fail = dir.file("bw_sep_fail.tif");
    assert!(
        geotifcp::run(
            &[
                "-p".into(),
                "separate".into(),
                subbyte_2ch.to_str().unwrap().into(),
                bw_sep_fail.to_str().unwrap().into(),
            ],
            &mut Vec::new()
        )
        .is_err()
    );

    // Float 32-bit multi-sample PixarLog / SGILog smoke if sample matches, plus SampleFormat tag
    let f32_path = dir.file("f32.tif");
    {
        let io = FileIo::create(&f32_path).unwrap();
        let mut tif =
            TiffFile::create(io, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        tif.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tif.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
            .unwrap();
        tif.set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
        )
        .unwrap();
        tif.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        let mut row = vec![0u8; 32];
        for i in 0..8usize {
            let v = (i as f32 + 1.5).to_le_bytes();
            row[i * 4..i * 4 + 4].copy_from_slice(&v);
        }
        for r in 0..8 {
            tif.write_scanline(&row, r, 0).unwrap();
        }
        let _ = tif.write_directory().unwrap();
        let _ = tif.close().unwrap();
    }
    let f32_copy = dir.file("f32_copy.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "lzw:3".into(),
            f32_path.to_str().unwrap().into(),
            f32_copy.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
}

#[test]
fn full_cli_pipeline_round_trip() {
    let dir = TempDir::new("pipeline");
    let raw_tif = dir.file("raw.tif");
    write_rgb_sample_tiff(
        &raw_tif,
        32,
        24,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        None,
    );

    // geotifcp attaches -4 + -e + -t 16 16 + -c lzw
    let tfw_in = dir.file("input.tfw");
    WorldFile::new(25.0, 0.0, 0.0, -25.0, 500_012.5, 5_000_012.5)
        .unwrap()
        .write_file(&tfw_in)
        .unwrap();

    let geo_tif = dir.file("georef.tif");
    let cp_out = Command::new(env!("CARGO_BIN_EXE_geotifcp"))
        .args([
            "-4",
            "+proj=utm +zone=33 +datum=WGS84",
            "-e",
            tfw_in.to_str().unwrap(),
            "-t",
            "16",
            "16",
            "-c",
            "lzw",
            raw_tif.to_str().unwrap(),
            geo_tif.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cp_out.status.success(), "{cp_out:?}");

    // listgeo emits .tfw and prints normalized PCS & PROJ.4
    let lg_out = Command::new(env!("CARGO_BIN_EXE_listgeo"))
        .args(["-tfw", "-proj4", geo_tif.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(lg_out.status.success(), "{lg_out:?}");
    let lg_str = String::from_utf8(lg_out.stdout).unwrap();
    assert!(lg_str.contains("CT_TransverseMercator"));
    assert!(lg_str.contains("+lon_0=15.000000000"));

    // applygeo updates georeferencing on a new plain copy from the emitted .tfw
    let shifted_tif = dir.file("shifted.tif");
    geotifcp::run(
        &[
            raw_tif.to_str().unwrap().into(),
            shifted_tif.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let ag_out = Command::new(env!("CARGO_BIN_EXE_applygeo"))
        .args([
            dir.file("georef.tfw").to_str().unwrap(),
            shifted_tif.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(ag_out.status.success(), "{ag_out:?}");
    assert_eq!(read_rgb_pixels(&shifted_tif), read_rgb_pixels(&raw_tif));
}

#[test]
fn geotifcp_error_branches_and_implicit_codec_layout_preservation() {
    let dir = TempDir::new("cp_extra");
    let src = dir.file("src.tif");
    write_rgb_sample_tiff(
        &src,
        32,
        24,
        PlanarConfig::Contig,
        None,
        compression::LZW,
        false,
        None,
    );

    // 1. Copy LZW+Predictor=2 and G3:2d without explicit -c (preserves Predictor & Group3Options)
    let lzw_p2 = dir.file("lzw_p2.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "lzw:2".into(),
            src.to_str().unwrap().into(),
            lzw_p2.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let lzw_p2_pres = dir.file("lzw_p2_pres.tif");
    geotifcp::run(
        &[
            lzw_p2.to_str().unwrap().into(),
            lzw_p2_pres.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(read_rgb_pixels(&lzw_p2_pres), read_rgb_pixels(&src));

    let bw = dir.file("bw.tif");
    write_bilevel_tiff(&bw, 32, 16, compression::NONE);
    let g3 = dir.file("g3.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "g3:2d:fill".into(),
            bw.to_str().unwrap().into(),
            g3.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let g3_pres = dir.file("g3_pres.tif");
    geotifcp::run(
        &[
            g3.to_str().unwrap().into(),
            g3_pres.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();

    // 2. Tiled without -w/-l (-t on tiled source -> preserves tile dims; -s on tiled without -r -> fallback default strip size)
    let tiled_16 = dir.file("tiled_16.tif");
    geotifcp::run(
        &[
            "-t".into(),
            "16".into(),
            "16".into(),
            src.to_str().unwrap().into(),
            tiled_16.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let tiled_bare_t = dir.file("tiled_bare_t.tif");
    geotifcp::run(
        &[
            "-t".into(),
            tiled_16.to_str().unwrap().into(),
            tiled_bare_t.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    let stripped_from_tiled = dir.file("stripped_from_tiled.tif");
    geotifcp::run(
        &[
            "-s".into(),
            tiled_16.to_str().unwrap().into(),
            stripped_from_tiled.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(read_rgb_pixels(&stripped_from_tiled), read_rgb_pixels(&src));

    // Stripped default without -t/-r on source lacking explicit RowsPerStrip & PixarLog quality
    let pixar = dir.file("pixar.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "pixarlog:5".into(),
            src.to_str().unwrap().into(),
            pixar.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();

    // 3. Error branches: missing option args, bad files, corrupt TIFF, invalid -4, failing output & help writer
    for flag in ["-g", "-4", "-e", "-c", "-p", "-w", "-l", "-r"] {
        assert!(geotifcp::parse_args(&[flag.into()]).is_err(), "{flag}");
    }
    assert!(geotifcp::run(&["-h".into()], &mut FailingWriter).is_err());
    assert!(
        geotifcp::run(
            &[
                "-g".into(),
                dir.file("missing.geo").to_str().unwrap().into(),
                src.to_str().unwrap().into(),
                dir.file("o1.tif").to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );
    let bad_geo = dir.file("bad.geo");
    fs::write(&bad_geo, "Geotiff_Information:\nbad\n").unwrap();
    assert!(
        geotifcp::run(
            &[
                "-g".into(),
                bad_geo.to_str().unwrap().into(),
                src.to_str().unwrap().into(),
                dir.file("o2.tif").to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );
    assert!(
        geotifcp::run(
            &[
                "-e".into(),
                dir.file("missing.tfw").to_str().unwrap().into(),
                src.to_str().unwrap().into(),
                dir.file("o3.tif").to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );
    assert!(
        geotifcp::run(
            &[
                dir.file("missing.tif").to_str().unwrap().into(),
                dir.file("o4.tif").to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );
    let bad_tif = dir.file("bad.tif");
    fs::write(&bad_tif, b"not tiff").unwrap();
    assert!(
        geotifcp::run(
            &[
                bad_tif.to_str().unwrap().into(),
                dir.file("o5.tif").to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );
    // Directory path as output triggers FileIo::create error
    assert!(
        geotifcp::run(
            &[
                src.to_str().unwrap().into(),
                dir.path.to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );
    assert!(
        geotifcp::run(
            &[
                "-4".into(),
                "+proj=unknown_bogus".into(),
                src.to_str().unwrap().into(),
                dir.file("o6.tif").to_str().unwrap().into()
            ],
            &mut Vec::new()
        )
        .is_err()
    );
    // Subprocess failing exit on geotifcp
    let bad_cp_bin = Command::new(env!("CARGO_BIN_EXE_geotifcp"))
        .args([
            "-c",
            "boguscodec",
            src.to_str().unwrap(),
            dir.file("o7.tif").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_cp_bin.status.success());

    // PixarLog -> None conversion exercises src_row_bytes != dst_row_bytes
    let pixar_back = dir.file("pixar_back.tif");
    geotifcp::run(
        &[
            "-c".into(),
            "none".into(),
            pixar.to_str().unwrap().into(),
            pixar_back.to_str().unwrap().into(),
        ],
        &mut Vec::new(),
    )
    .unwrap();
}

#[test]
fn fault_injection_and_edge_cases_cover_error_propagation() {
    let dir = TempDir::new("faults");

    // 1. BoxedIo truncate/mapped_slice smoke test
    let mut bio = BoxedIo::new(MemIo::new());
    bio.write_at(0, b"hello").unwrap();
    assert_eq!(bio.len().unwrap(), 5);
    assert!(bio.mapped_slice(0, 2).is_none());
    bio.truncate(2).unwrap();
    assert_eq!(bio.len().unwrap(), 2);
    bio.flush().unwrap();

    // 2. CallbackHost fault injection covering ALL WorldFile remove & set error arms separately
    let ortho = WorldFile::new(10.0, 0.0, 0.0, -10.0, 500.0, 4000.0).unwrap();
    let rot = WorldFile::new(10.0, 1.0, -1.0, -10.0, 500.0, 4000.0).unwrap();
    for wf in [&ortho, &rot] {
        for fail_rm in 0..3usize {
            let mut removes = 0usize;
            let mut cb = CallbackHost::new(
                |_| Ok(None),
                |_, _| Ok(()),
                |_| {
                    let cur = removes;
                    removes += 1;
                    if cur == fail_rm {
                        Err(GeoTiffError::HostError("fail rm".into()))
                    } else {
                        Ok(true)
                    }
                },
                |_| TagType::Double,
            );
            let _ = wf.apply_to_host(&mut cb);
        }
        for fail_set in 0..2usize {
            let mut sets = 0usize;
            let mut cb = CallbackHost::new(
                |_| Ok(None),
                |_, _| {
                    let cur = sets;
                    sets += 1;
                    if cur == fail_set {
                        Err(GeoTiffError::HostError("fail set".into()))
                    } else {
                        Ok(())
                    }
                },
                |_| Ok(true),
                |_| TagType::Double,
            );
            let _ = wf.apply_to_host(&mut cb);
        }
    }
    for fail_get in 0..3usize {
        let mut gets = 0usize;
        let mut cb_get = CallbackHost::new(
            |tag| {
                if tag == libgeotiff_core::tags::TIFFTAG_GEOTRANSMATRIX {
                    let cur = gets;
                    gets += 1;
                    if cur == fail_get {
                        return Err(GeoTiffError::HostError("fail get".into()));
                    }
                    Ok(Some(libgeotiff_core::TagData::Double(vec![
                        10.0, 0.0, 0.0, 100.0, 0.0, -10.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 1.0,
                    ])))
                } else {
                    Ok(None)
                }
            },
            |_, _| Ok(()),
            |_| Ok(false),
            |_| TagType::Double,
        );
        let _ = WorldFile::from_host(&mut cb_get);
    }

    // 3. Build a clean in-memory GeoTIFF + raw no-geokey TIFF + non-Double tag 33550 TIFF + deflate TIFF
    let valid_tif_path = dir.file("valid.tif");
    write_rgb_sample_tiff(
        &valid_tif_path,
        16,
        16,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&utm11n_metadata()),
    );
    let valid_bytes = fs::read(&valid_tif_path).unwrap();

    // listgeo with PixelScale+Tiepoint and ZERO GeoKeys (defn.defn_set == false path in format_corners)
    let nokey_tif_path = dir.file("nokey.tif");
    let nokey_meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_0,
        pixel_scale: Some(vec![10.0, 10.0, 0.0]),
        tiepoints: Some(vec![0.0, 0.0, 0.0, 100.0, 200.0, 0.0]),
        transformation: None,
        keys: vec![],
    };
    write_rgb_sample_tiff(
        &nokey_tif_path,
        8,
        8,
        PlanarConfig::Contig,
        None,
        compression::NONE,
        false,
        Some(&nokey_meta),
    );
    let mut nk_out = Vec::new();
    listgeo::run(&[nokey_tif_path.to_str().unwrap().into()], &mut nk_out).unwrap();
    assert!(
        String::from_utf8(nk_out)
            .unwrap()
            .contains("Corner Coordinates:")
    );

    // Sweep FaultyIo write/read/flush faults through applygeo::apply_text_to_io
    let tfw_text = ortho.format_tfw();
    let mut geo_buf = Vec::new();
    listgeo::run(
        &["-no_norm".into(), valid_tif_path.to_str().unwrap().into()],
        &mut geo_buf,
    )
    .unwrap();
    let geo_text = String::from_utf8(geo_buf).unwrap();
    for text in [tfw_text.as_str(), geo_text.as_str()] {
        for op in 0..8u64 {
            let io = BoxedIo::new(
                FaultyIo::new(MemIo::from_vec(valid_bytes.clone()))
                    .with_write_op_fault(FaultTrigger::AtOp(op)),
            );
            let _ = applygeo::apply_text_to_io(text, io);
        }
        let flush_io = BoxedIo::new(
            FaultyIo::new(MemIo::from_vec(valid_bytes.clone()))
                .with_flush_op_fault(FaultTrigger::AtOp(0)),
        );
        let _ = applygeo::apply_text_to_io(text, flush_io);
    }

    // Sweep FaultyIo read faults through listgeo::inspect_tiff_file & extract_metadata
    let bad_proj = TempDir::new("lg_bad_proj");
    fs::write(bad_proj.file("proj.db"), b"bad").unwrap();
    for rop in 1..30u64 {
        let io = BoxedIo::new(
            FaultyIo::new(MemIo::from_vec(valid_bytes.clone()))
                .with_read_op_fault(FaultTrigger::AtOp(rop)),
        );
        if let Ok(mut tif) = TiffFile::open(io, "r") {
            let opts = ListGeoOptions {
                print_proj4: true,
                write_tfw: true,
                ..ListGeoOptions::default()
            };
            let _ = listgeo::inspect_tiff_file(&mut tif, &opts, Some(&valid_tif_path));
        }
    }
    {
        let mut tif =
            TiffFile::open(BoxedIo::new(MemIo::from_vec(valid_bytes.clone())), "r").unwrap();
        let bad_ctx_opts = ListGeoOptions {
            epsg_dir: Some(bad_proj.path.clone()),
            ..ListGeoOptions::default()
        };
        assert!(listgeo::inspect_tiff_file(&mut tif, &bad_ctx_opts, None).is_err());

        // Singular ModelTransformationTag exercises WorldFile::from_host & format_corners failure
        let mut sing_mem = TiffFile::open(MemIo::from_vec(valid_bytes.clone()), "r+").unwrap();
        let _ = sing_mem.unset_field(tag_ids::GEOPIXELSCALE);
        let _ = sing_mem.unset_field(tag_ids::GEOTIEPOINTS);
        sing_mem
            .set_field(
                tag_ids::GEOTRANSFORMATIONMATRIX,
                TagValue::Doubles(vec![0.0; 16]),
            )
            .unwrap();
        let _ = sing_mem.rewrite_directory().unwrap();
        let sing_bytes = sing_mem.close().unwrap().into_vec();
        let mut sing_tif = TiffFile::open(BoxedIo::new(MemIo::from_vec(sing_bytes)), "r").unwrap();
        assert!(
            listgeo::inspect_tiff_file(
                &mut sing_tif,
                &ListGeoOptions {
                    write_tfw: true,
                    ..ListGeoOptions::default()
                },
                Some(&valid_tif_path),
            )
            .is_err()
        );
        let sing_ok = listgeo::inspect_tiff_file(
            &mut sing_tif,
            &ListGeoOptions::default(),
            Some(&valid_tif_path),
        )
        .unwrap();
        assert!(!sing_ok.contains("Corner Coordinates:"));

        // Unwritable .tfw output directory exercises wf.write_file? in listgeo
        assert!(
            listgeo::inspect_tiff_file(
                &mut tif,
                &ListGeoOptions {
                    write_tfw: true,
                    ..ListGeoOptions::default()
                },
                Some(&dir.file("no_such_subdir/file.tif")),
            )
            .is_err()
        );
    }

    // Version 2 GeoTIFF metadata exercises install_metadata? inside applygeo::apply_text_to_io
    let bad_ver_geo = geo_text.replace("Version: 1", "Version: 2");
    assert!(
        applygeo::apply_text_to_io(
            &bad_ver_geo,
            BoxedIo::new(MemIo::from_vec(valid_bytes.clone())),
        )
        .is_err()
    );

    // Helper building minimal raw classic LE TIFF IFD + 16-byte dummy payload
    let build_raw_ifd = |mut entries: Vec<(u16, u16, u32, u32)>| -> Vec<u8> {
        entries.sort_by_key(|e| e.0);
        let data_off = (8 + 2 + entries.len() * 12 + 4) as u32;
        let mut raw = Vec::new();
        raw.extend_from_slice(b"II");
        raw.extend_from_slice(&42u16.to_le_bytes());
        raw.extend_from_slice(&8u32.to_le_bytes());
        raw.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, cnt, val) in entries {
            let resolved_val = if tag == 273 || tag == 324 {
                data_off
            } else {
                val
            };
            raw.extend_from_slice(&tag.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&cnt.to_le_bytes());
            raw.extend_from_slice(&resolved_val.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 64]);
        raw
    };

    // Missing ImageLength exercises req_u32_field error on height
    let no_len_tif = build_raw_ifd(vec![(256, 4, 1, 4), (273, 4, 1, 0), (279, 4, 1, 16)]);
    assert!(
        geotifcp::execute_with_io(
            &geotifcp::GeotifcpOptions::default(),
            BoxedIo::new(MemIo::from_vec(no_len_tif)),
            BoxedIo::new(MemIo::new()),
        )
        .is_err()
    );

    // Tiled IFD missing TileLength, missing TileWidth, and overflowing TileSize
    let missing_tl = build_raw_ifd(vec![
        (256, 4, 1, 16),
        (257, 4, 1, 16),
        (258, 3, 1, 8),
        (322, 4, 1, 16),
        (324, 4, 1, 0),
        (325, 4, 1, 16),
    ]);
    assert!(
        geotifcp::execute_with_io(
            &geotifcp::GeotifcpOptions::default(),
            BoxedIo::new(MemIo::from_vec(missing_tl)),
            BoxedIo::new(MemIo::new()),
        )
        .is_err()
    );

    let missing_tw = build_raw_ifd(vec![
        (256, 4, 1, 16),
        (257, 4, 1, 16),
        (258, 3, 1, 8),
        (323, 4, 1, 16),
        (324, 4, 1, 0),
        (325, 4, 1, 16),
    ]);
    assert!(
        geotifcp::execute_with_io(
            &geotifcp::GeotifcpOptions::default(),
            BoxedIo::new(MemIo::from_vec(missing_tw)),
            BoxedIo::new(MemIo::new()),
        )
        .is_err()
    );

    let huge_tile = build_raw_ifd(vec![
        (256, 4, 1, 16),
        (257, 4, 1, 16),
        (258, 3, 1, 8),
        (277, 3, 1, 3),
        (322, 4, 1, u32::MAX),
        (323, 4, 1, u32::MAX),
        (324, 4, 1, 0),
        (325, 4, 1, 16),
    ]);
    assert!(
        geotifcp::execute_with_io(
            &geotifcp::GeotifcpOptions {
                layout: LayoutOverride::Stripped {
                    rows_per_strip: Some(4),
                },
                ..geotifcp::GeotifcpOptions::default()
            },
            BoxedIo::new(MemIo::from_vec(huge_tile)),
            BoxedIo::new(MemIo::new()),
        )
        .is_err()
    );

    // Valid 1-bit bi-level TIFF omitting BITSPERSAMPLE exercises read_bps_vec None fallback
    let mut bilevel = TiffFile::create(
        BoxedIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    bilevel
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    bilevel
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    bilevel
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    bilevel
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
    bilevel
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
    bilevel
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        )
        .unwrap();
    bilevel
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    bilevel.write_scanline(&[0xAA], 0, 0).unwrap();
    bilevel.write_scanline(&[0x55], 1, 0).unwrap();
    let bilevel_io = bilevel.close().unwrap();
    let mut bilevel_bytes = vec![0u8; bilevel_io.len().unwrap() as usize];
    bilevel_io.read_at(0, &mut bilevel_bytes).unwrap();
    geotifcp::execute_with_io(
        &geotifcp::GeotifcpOptions::default(),
        BoxedIo::new(MemIo::from_vec(bilevel_bytes)),
        BoxedIo::new(MemIo::new()),
    )
    .unwrap();

    // Sweep FaultyIo faults through geotifcp::execute_with_io (stripped, tiled, separate, -g/-4/-e)
    let meta_file = dir.file("fault.geo");
    fs::write(&meta_file, &geo_text).unwrap();
    let tfw_file = dir.file("fault.tfw");
    fs::write(&tfw_file, &tfw_text).unwrap();

    let tiled_path = dir.file("tiled_src.tif");
    write_rgb_sample_tiff(
        &tiled_path,
        16,
        16,
        PlanarConfig::Contig,
        Some((16, 16)),
        compression::NONE,
        false,
        None,
    );
    let tiled_bytes = fs::read(&tiled_path).unwrap();

    let base_opts = geotifcp::GeotifcpOptions {
        geo_file: Some(meta_file),
        proj4: Some("+proj=utm +zone=11 +datum=WGS84".into()),
        worldfile: Some(tfw_file),
        ..geotifcp::GeotifcpOptions::default()
    };
    let tiled_opts = geotifcp::GeotifcpOptions {
        planar_config: Some(PlanarConfig::Separate),
        layout: LayoutOverride::Tiled {
            width: Some(16),
            height: Some(16),
        },
        ..geotifcp::GeotifcpOptions::default()
    };
    let sep_strip_opts = geotifcp::GeotifcpOptions {
        planar_config: Some(PlanarConfig::Separate),
        layout: LayoutOverride::Stripped {
            rows_per_strip: Some(8),
        },
        ..geotifcp::GeotifcpOptions::default()
    };

    for src_slice in [&valid_bytes, &tiled_bytes] {
        for opts in [&base_opts, &tiled_opts, &sep_strip_opts] {
            for op in 0..32u64 {
                let s_io = BoxedIo::new(
                    FaultyIo::new(MemIo::from_vec(src_slice.clone()))
                        .with_read_op_fault(FaultTrigger::AtOp(op)),
                );
                let d_io = BoxedIo::new(MemIo::new());
                let _ = geotifcp::execute_with_io(opts, s_io, d_io);

                let s_io2 = BoxedIo::new(MemIo::from_vec(src_slice.clone()));
                let d_io2 = BoxedIo::new(
                    FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(op)),
                );
                let _ = geotifcp::execute_with_io(opts, s_io2, d_io2);
            }
            let s_io3 = BoxedIo::new(MemIo::from_vec(src_slice.clone()));
            let d_io3 = BoxedIo::new(
                FaultyIo::new(MemIo::new()).with_flush_op_fault(FaultTrigger::AtOp(0)),
            );
            let _ = geotifcp::execute_with_io(opts, s_io3, d_io3);
        }
    }

    // 0-directory Classic TIFF header -> total_dirs == 0 error
    assert!(
        geotifcp::execute_with_io(
            &geotifcp::GeotifcpOptions::default(),
            BoxedIo::new(MemIo::from_vec(vec![b'I', b'I', 42, 0, 0, 0, 0, 0])),
            BoxedIo::new(MemIo::new()),
        )
        .is_err()
    );

    // Raw Classic TIFF with non-Double tag 33550 (SHORT) exercises read_doubles_field type check if preserved
    let mut bad_scale_tif = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    bad_scale_tif.extend_from_slice(&4u16.to_le_bytes());
    for (tag, typ, cnt, val) in [
        (256u16, 4u16, 1u32, 4u32),
        (257, 4, 1, 4),
        (258, 3, 1, 8),
        (33550, 3, 2, 10),
    ] {
        bad_scale_tif.extend_from_slice(&tag.to_le_bytes());
        bad_scale_tif.extend_from_slice(&typ.to_le_bytes());
        bad_scale_tif.extend_from_slice(&cnt.to_le_bytes());
        bad_scale_tif.extend_from_slice(&val.to_le_bytes());
    }
    bad_scale_tif.extend_from_slice(&0u32.to_le_bytes());
    if let Ok(mut btif) = TiffFile::open(BoxedIo::new(MemIo::from_vec(bad_scale_tif)), "r") {
        let _ = extract_metadata(&mut btif);
    }

    // Raw Classic TIFF missing ImageWidth -> req_u32_field error; raw TIFF with unconfigured Compression=9999 -> Codec error
    let mut missing_w = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    missing_w.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD entry
    // tag 257 ImageLength = 4
    missing_w.extend_from_slice(&257u16.to_le_bytes());
    missing_w.extend_from_slice(&4u16.to_le_bytes());
    missing_w.extend_from_slice(&1u32.to_le_bytes());
    missing_w.extend_from_slice(&4u32.to_le_bytes());
    missing_w.extend_from_slice(&0u32.to_le_bytes());
    assert!(
        geotifcp::execute_with_io(
            &geotifcp::GeotifcpOptions::default(),
            BoxedIo::new(MemIo::from_vec(missing_w)),
            BoxedIo::new(MemIo::new()),
        )
        .is_err()
    );

    let mut unsupported_tif = {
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
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for r in 0..4 {
            tf.write_scanline(&[0u8; 4], r, 0).unwrap();
        }
        let _ = tf.write_directory().unwrap();
        tf.close().unwrap().into_vec()
    };
    let mut patched = false;
    let ifd_off = u32::from_le_bytes(unsupported_tif[4..8].try_into().unwrap()) as usize;
    let count =
        u16::from_le_bytes(unsupported_tif[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
    for i in 0..count {
        let e = ifd_off + 2 + i * 12;
        if u16::from_le_bytes(unsupported_tif[e..e + 2].try_into().unwrap()) == 259 {
            unsupported_tif[e + 8..e + 10].copy_from_slice(&9999u16.to_le_bytes());
            patched = true;
        }
    }
    assert!(patched);
    assert!(matches!(
        geotifcp::execute_with_io(
            &geotifcp::GeotifcpOptions::default(),
            BoxedIo::new(MemIo::from_vec(unsupported_tif)),
            BoxedIo::new(MemIo::new()),
        ),
        Err(CliError::Codec(_))
    ));

    let proj_dir = Path::new("/usr/share/proj");
    let ctx = proj_context_from_dir(proj_dir.is_dir().then_some(proj_dir))
        .unwrap_or_else(|_| proj_context_from_dir(None).unwrap());
    let resolver = libgeotiff_cli::host::ProjEpsgResolver(&ctx);
    let d6326 = resolver
        .resolve_epsg_name(EpsgDomain::Datum, 6326)
        .expect("EPSG:6326 datum name");
    assert!(d6326.contains("World Geodetic System 1984"));
    let d5103 = resolver
        .resolve_epsg_name(EpsgDomain::Datum, 5103)
        .expect("EPSG:5103 vertical datum name");
    assert!(d5103.contains("Vertical"));
    if proj_dir.join("proj.db").is_file() {
        let op16011 = resolver
            .resolve_epsg_name(EpsgDomain::CoordinateOperation, 16011)
            .expect("EPSG:16011 coordinate operation name");
        assert!(!op16011.is_empty());
    }
    assert_eq!(resolver.resolve_epsg_name(EpsgDomain::Datum, 32000), None);
}

mod wave3c_tests {
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use libgeotiff_cli::geotifcp::{
        CompressionSpec, GeotifcpOptions, execute, parse_args, parse_compression_spec,
        run as geotifcp_run,
    };
    use libgeotiff_cli::worldfile::WorldFile;
    use libgeotiff_cli::{applygeo, listgeo};
    use libtiff_core::compression;

    use super::read_rgb_pixels;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct Wave3cTempDir {
        path: PathBuf,
    }

    impl Wave3cTempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "libgeotiff_cli_w3c_{label}_{}_{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self { path: dir }
        }

        fn file(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for Wave3cTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    enum TiffTagData {
        Short(Vec<u16>),
        Long(Vec<u32>),
        Double(Vec<f64>),
        Ascii(Vec<u8>),
        RawOffsetsPlaceholder(usize),
    }

    struct TiffTagSpec {
        id: u16,
        ty: u16,
        data: TiffTagData,
    }

    impl TiffTagSpec {
        fn short(id: u16, vals: &[u16]) -> Self {
            Self {
                id,
                ty: 3,
                data: TiffTagData::Short(vals.to_vec()),
            }
        }

        fn long(id: u16, vals: &[u32]) -> Self {
            Self {
                id,
                ty: 4,
                data: TiffTagData::Long(vals.to_vec()),
            }
        }

        fn double(id: u16, vals: &[f64]) -> Self {
            Self {
                id,
                ty: 12,
                data: TiffTagData::Double(vals.to_vec()),
            }
        }

        fn ascii(id: u16, s: &str) -> Self {
            let mut bytes = s.as_bytes().to_vec();
            if !bytes.ends_with(&[0]) {
                bytes.push(0);
            }
            Self {
                id,
                ty: 2,
                data: TiffTagData::Ascii(bytes),
            }
        }

        fn payload_offset(id: u16, count: usize) -> Self {
            Self {
                id,
                ty: 4,
                data: TiffTagData::RawOffsetsPlaceholder(count),
            }
        }
    }

    fn type_size(ty: u16) -> usize {
        match ty {
            2 => 1,
            3 => 2,
            4 => 4,
            12 => 8,
            _ => unreachable!(),
        }
    }

    fn build_classic_tiff(mut tags: Vec<TiffTagSpec>, payload: &[u8]) -> Vec<u8> {
        tags.sort_by_key(|t| t.id);
        let mut out = Vec::new();
        out.extend_from_slice(b"II*\0");
        out.extend_from_slice(&8u32.to_le_bytes());

        let count = tags.len() as u16;
        out.extend_from_slice(&count.to_le_bytes());
        let ifd_entries_start = out.len();
        out.resize(ifd_entries_start + tags.len() * 12 + 4, 0);

        let payload_offset = out.len() as u32;
        out.extend_from_slice(payload);
        if out.len() % 2 != 0 {
            out.push(0);
        }

        let mut extra_data = Vec::new();
        let extra_base = out.len();

        for (i, tag) in tags.iter().enumerate() {
            let entry_off = ifd_entries_start + i * 12;
            let raw_bytes: Vec<u8> = match &tag.data {
                TiffTagData::Short(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                TiffTagData::Long(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                TiffTagData::Double(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                TiffTagData::Ascii(v) => v.clone(),
                TiffTagData::RawOffsetsPlaceholder(n) => {
                    let mut b = Vec::new();
                    for _ in 0..*n {
                        b.extend_from_slice(&payload_offset.to_le_bytes());
                    }
                    b
                }
            };
            let elem_count = (raw_bytes.len() / type_size(tag.ty)) as u32;
            out[entry_off..entry_off + 2].copy_from_slice(&tag.id.to_le_bytes());
            out[entry_off + 2..entry_off + 4].copy_from_slice(&tag.ty.to_le_bytes());
            out[entry_off + 4..entry_off + 8].copy_from_slice(&elem_count.to_le_bytes());
            if raw_bytes.len() <= 4 {
                out[entry_off + 8..entry_off + 8 + raw_bytes.len()].copy_from_slice(&raw_bytes);
            } else {
                if extra_data.len() % 2 != 0 {
                    extra_data.push(0);
                }
                let off = (extra_base + extra_data.len()) as u32;
                out[entry_off + 8..entry_off + 12].copy_from_slice(&off.to_le_bytes());
                extra_data.extend_from_slice(&raw_bytes);
            }
        }
        out.extend_from_slice(&extra_data);
        out
    }

    fn write_rgb_geotiff_with_options(
        path: &Path,
        width: u32,
        height: u32,
        raster_type: u16,
        transform_matrix: Option<[f64; 16]>,
    ) -> Vec<u8> {
        let mut pixels = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                pixels.push(((x * 17 + y * 5) % 256) as u8);
                pixels.push(((x * 3 + y * 29) % 256) as u8);
                pixels.push(((x + y * 13) % 256) as u8);
            }
        }
        // GeoKeyDirectory: header [1, 1, 0, 4] + ModelType(1024)=1, RasterType(1025)=raster_type,
        // PCSCitation(3073) ascii idx 0 len 13, ProjectedCRS(3072)=32611
        let geokeys = vec![
            1,
            1,
            0,
            4, //
            1024,
            0,
            1,
            1, // GTModelTypeGeoKey = Projected
            1025,
            0,
            1,
            raster_type, // GTRasterTypeGeoKey
            3072,
            0,
            1,
            32611, // ProjectedCRSGeoKey = UTM 11N
            3073,
            34737,
            12,
            0, // PCSCitationGeoKey -> "Wave3c UTM11|"
        ];
        let mut tags = vec![
            TiffTagSpec::long(256, &[width]),
            TiffTagSpec::long(257, &[height]),
            TiffTagSpec::short(258, &[8, 8, 8]),
            TiffTagSpec::short(259, &[1]),
            TiffTagSpec::short(262, &[2]),
            TiffTagSpec::payload_offset(273, 1),
            TiffTagSpec::short(277, &[3]),
            TiffTagSpec::long(278, &[height]),
            TiffTagSpec::long(279, &[pixels.len() as u32]),
            TiffTagSpec::short(284, &[1]),
            TiffTagSpec::short(34735, &geokeys),
            TiffTagSpec::ascii(34737, "Wave3c UTM11|"),
        ];
        if let Some(m) = transform_matrix {
            tags.push(TiffTagSpec::double(34264, &m));
        } else {
            tags.push(TiffTagSpec::double(33550, &[10.0, 10.0, 0.0]));
            tags.push(TiffTagSpec::double(
                33922,
                &[0.0, 0.0, 0.0, 500_000.0, 4_000_000.0, 0.0],
            ));
        }
        let bytes = build_classic_tiff(tags, &pixels);
        fs::write(path, &bytes).unwrap();
        pixels
    }

    fn write_plain_rgb_tiff(path: &Path, width: u32, height: u32) -> Vec<u8> {
        let mut pixels = Vec::with_capacity((width * height * 3) as usize);
        for i in 0..(width * height * 3) {
            pixels.push((i % 251) as u8);
        }
        let tags = vec![
            TiffTagSpec::long(256, &[width]),
            TiffTagSpec::long(257, &[height]),
            TiffTagSpec::short(258, &[8, 8, 8]),
            TiffTagSpec::short(259, &[1]),
            TiffTagSpec::short(262, &[2]),
            TiffTagSpec::payload_offset(273, 1),
            TiffTagSpec::short(277, &[3]),
            TiffTagSpec::long(278, &[height]),
            TiffTagSpec::long(279, &[pixels.len() as u32]),
            TiffTagSpec::short(284, &[1]),
        ];
        fs::write(path, build_classic_tiff(tags, &pixels)).unwrap();
        pixels
    }

    fn write_bilevel_tiff_raw(path: &Path, width: u32, height: u32) {
        let row_bytes = width.div_ceil(8);
        let mut pixels = vec![0u8; (row_bytes * height) as usize];
        for (i, b) in pixels.iter_mut().enumerate() {
            *b = if i % 2 == 0 { 0xAA } else { 0x55 };
        }
        let tags = vec![
            TiffTagSpec::long(256, &[width]),
            TiffTagSpec::long(257, &[height]),
            TiffTagSpec::short(258, &[1]),
            TiffTagSpec::short(259, &[1]),
            TiffTagSpec::short(262, &[0]),
            TiffTagSpec::payload_offset(273, 1),
            TiffTagSpec::short(277, &[1]),
            TiffTagSpec::long(278, &[height]),
            TiffTagSpec::long(279, &[pixels.len() as u32]),
        ];
        fs::write(path, build_classic_tiff(tags, &pixels)).unwrap();
    }

    const TAG_COMPRESSION: u16 = 259;
    const TAG_PHOTOMETRIC: u16 = 262;
    const TAG_PLANARCONFIG: u16 = 284;
    const TAG_PREDICTOR: u16 = 317;

    fn read_ifd0_u16(path: &Path, tag_id: u16) -> Option<u16> {
        let bytes = fs::read(path).unwrap();
        assert!(bytes.len() >= 16);
        let le = match &bytes[..4] {
            b"II*\0" => true,
            b"MM\0*" => false,
            _ => panic!("expected classic TIFF header in {}", path.display()),
        };
        let r16 = |off: usize| -> u16 {
            let b = [bytes[off], bytes[off + 1]];
            if le {
                u16::from_le_bytes(b)
            } else {
                u16::from_be_bytes(b)
            }
        };
        let r32 = |off: usize| -> u32 {
            let b = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            if le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }
        };
        let ifd_off = r32(4) as usize;
        let count = r16(ifd_off) as usize;
        for i in 0..count {
            let e = ifd_off + 2 + i * 12;
            if r16(e) == tag_id {
                let ty = r16(e + 2);
                let cnt = r32(e + 4);
                if ty == 3 && cnt == 1 {
                    return Some(r16(e + 8));
                }
            }
        }
        None
    }

    fn patch_ifd0_u16_tag(path: &Path, tag_id: u16, new_val: u16) {
        let mut bytes = fs::read(path).unwrap();
        assert_eq!(&bytes[..4], b"II*\0");
        let ifd_off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(bytes[ifd_off..ifd_off + 2].try_into().unwrap()) as usize;
        for i in 0..count {
            let e = ifd_off + 2 + i * 12;
            let tid = u16::from_le_bytes(bytes[e..e + 2].try_into().unwrap());
            if tid == tag_id {
                bytes[e + 8..e + 10].copy_from_slice(&new_val.to_le_bytes());
                fs::write(path, bytes).unwrap();
                return;
            }
        }
        panic!("tag {tag_id} not found in {}", path.display());
    }

    fn run_listgeo(path: &Path) -> String {
        let mut out = Vec::new();
        listgeo::run(&[path.to_str().unwrap().into()], &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn geotifcp_preserves_geotiff_without_g_and_non_geotiff_copy() {
        let dir = Wave3cTempDir::new("preserve_gtif");
        let src = dir.file("src_geo.tif");
        let dst = dir.file("dst_geo.tif");
        let src_pixels = write_rgb_geotiff_with_options(&src, 6, 6, 1, None);

        geotifcp_run(
            &[src.to_str().unwrap().into(), dst.to_str().unwrap().into()],
            &mut Vec::new(),
        )
        .unwrap();

        assert_eq!(read_rgb_pixels(&dst), src_pixels);
        let dst_lg = run_listgeo(&dst);
        assert!(dst_lg.contains("500000"), "missing tie X:\n{dst_lg}");
        assert!(dst_lg.contains("4000000"), "missing tie Y:\n{dst_lg}");
        assert!(
            dst_lg.contains("ModelPixelScaleTag"),
            "missing scale tag:\n{dst_lg}"
        );
        assert!(
            dst_lg.contains("10                10                0"),
            "missing scale:\n{dst_lg}"
        );
        assert!(dst_lg.contains("32611"), "missing ProjectedCRS:\n{dst_lg}");
        assert!(
            dst_lg.contains("Wave3c UTM11"),
            "missing PCSCitation:\n{dst_lg}"
        );

        // -e and -4 apply ON TOP of preserved metadata rather than discarding existing GeoKeys.
        let tfw = dir.file("override.tfw");
        fs::write(&tfw, "20.0\n0.0\n0.0\n-20.0\n600010.0\n4100000.0\n").unwrap();
        let dst_e = dir.file("dst_override_e.tif");
        geotifcp_run(
            &[
                "-e".into(),
                tfw.to_str().unwrap().into(),
                src.to_str().unwrap().into(),
                dst_e.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        let lg_e = run_listgeo(&dst_e);
        assert!(
            lg_e.contains("20                20                0"),
            "expected overridden scale:\n{lg_e}"
        );
        assert!(
            lg_e.contains("32611"),
            "expected preserved ProjectedCRS:\n{lg_e}"
        );

        let dst_p4 = dir.file("dst_override_p4.tif");
        geotifcp_run(
            &[
                "-4".into(),
                "+proj=utm +zone=12 +datum=WGS84".into(),
                src.to_str().unwrap().into(),
                dst_p4.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        let lg_p4 = run_listgeo(&dst_p4);
        assert!(
            lg_p4.contains("-111"),
            "expected proj4 UTM12N (-111 lon):\n{lg_p4}"
        );
        assert!(
            lg_p4.contains("Wave3c UTM11"),
            "expected preserved PCSCitation:\n{lg_p4}"
        );
        assert!(
            lg_p4.contains("10                10                0"),
            "expected preserved scale:\n{lg_p4}"
        );

        // Plain non-GeoTIFF must not gain GeoTIFF tags.
        let plain_src = dir.file("plain_src.tif");
        let plain_dst = dir.file("plain_dst.tif");
        let plain_px = write_plain_rgb_tiff(&plain_src, 4, 4);
        geotifcp_run(
            &[
                plain_src.to_str().unwrap().into(),
                plain_dst.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(read_rgb_pixels(&plain_dst), plain_px);
        let plain_lg = run_listgeo(&plain_dst);
        assert!(
            !plain_lg.contains("ProjectedCRSGeoKey"),
            "unexpected geokeys:\n{plain_lg}"
        );
        assert!(
            !plain_lg.contains("ModelTiepointTag"),
            "unexpected tiepoint:\n{plain_lg}"
        );
    }

    #[test]
    fn geotifcp_all_compression_codecs_and_spec_errors() {
        let dir = Wave3cTempDir::new("all_codecs");
        let src_rgb = dir.file("rgb.tif");
        let rgb_px = write_rgb_geotiff_with_options(&src_rgb, 16, 16, 1, None);

        let lossless_rgb_specs = [
            (
                "zip_opts.tif",
                "zip:2:p6:s1",
                compression::ADOBE_DEFLATE,
                Some(2),
            ),
            (
                "deflate_opts.tif",
                "deflate:p6:s0",
                compression::ADOBE_DEFLATE,
                None,
            ),
            (
                "deflate_p1.tif",
                "deflate:1:p6:s0",
                compression::ADOBE_DEFLATE,
                Some(1),
            ),
            ("zstd_opts.tif", "zstd:2:p3", compression::ZSTD, Some(2)),
            ("lzma_opts.tif", "lzma:2:p3", compression::LZMA, Some(2)),
            (
                "pixarlog_opts.tif",
                "pixarlog:6",
                compression::PIXARLOG,
                None,
            ),
            ("webp_ll.tif", "webp:lossless", compression::WEBP, None),
            ("lerc_none.tif", "lerc:0.0:s0", compression::LERC, None),
            (
                "lerc_deflate.tif",
                "lerc:0.0:s1:p6",
                compression::LERC,
                None,
            ),
            ("lerc_zstd.tif", "lerc:0.0:s2:p3", compression::LERC, None),
        ];
        for (name, spec, expected_scheme, expected_pred) in lossless_rgb_specs {
            let out = dir.file(name);
            geotifcp_run(
                &[
                    "-c".into(),
                    spec.into(),
                    src_rgb.to_str().unwrap().into(),
                    out.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .unwrap_or_else(|e| panic!("codec {spec} failed: {e}"));
            assert_eq!(read_ifd0_u16(&out, TAG_COMPRESSION), Some(expected_scheme));
            assert_eq!(read_ifd0_u16(&out, TAG_PREDICTOR), expected_pred);
            assert_eq!(read_rgb_pixels(&out), rgb_px, "pixel mismatch on {spec}");
            assert!(
                run_listgeo(&out).contains("32611"),
                "lost geokeys on {spec}"
            );
        }

        // Lossy / near-lossless codecs + JPEG color modes.
        for (name, spec, expected_scheme) in [
            ("webp_lossy.tif", "webp:p80", compression::WEBP),
            ("lerc_zerr.tif", "lerc:0.5", compression::LERC),
            ("jpeg_raw.tif", "jpeg:85", compression::JPEG),
            ("jpeg_rgb.tif", "jpeg:r:85", compression::JPEG),
        ] {
            let out = dir.file(name);
            geotifcp_run(
                &[
                    "-c".into(),
                    spec.into(),
                    src_rgb.to_str().unwrap().into(),
                    out.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .unwrap_or_else(|e| panic!("lossy codec {spec} failed: {e}"));
            assert_eq!(read_ifd0_u16(&out, TAG_COMPRESSION), Some(expected_scheme));
            let decoded = read_rgb_pixels(&out);
            assert_eq!(decoded.len(), rgb_px.len());
        }

        // Bilevel codecs: jbig, rle, rlew, g3, g4.
        let src_bin = dir.file("bin.tif");
        write_bilevel_tiff_raw(&src_bin, 32, 16);
        for (name, spec, expected_scheme) in [
            ("jbig.tif", "jbig", compression::JBIG),
            ("rle.tif", "rle", compression::CCITT_RLE),
            ("rlew.tif", "rlew", compression::CCITT_RLEW),
            ("g3.tif", "g3:1d", compression::CCITT_FAX3),
            ("g4.tif", "g4", compression::CCITT_FAX4),
        ] {
            let out = dir.file(name);
            geotifcp_run(
                &[
                    "-c".into(),
                    spec.into(),
                    src_bin.to_str().unwrap().into(),
                    out.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .unwrap_or_else(|e| panic!("bilevel codec {spec} failed: {e}"));
            assert_eq!(read_ifd0_u16(&out, TAG_COMPRESSION), Some(expected_scheme));
        }

        // Parse check for sgilog/sgilog24 and error paths in parse_compression_spec.
        assert_eq!(
            parse_compression_spec("sgilog").unwrap(),
            CompressionSpec::simple(compression::SGILOG)
        );
        assert_eq!(
            parse_compression_spec("sgilog24").unwrap(),
            CompressionSpec::simple(compression::SGILOG24)
        );
        for bad in [
            "zip:sbad",
            "zip:pbad",
            "zip:2:9",
            "zip:bogus",
            "deflate:bad",
            "zstd:pbad",
            "zstd:9",
            "lzma:pbad",
            "lzma:bad",
            "webp:2",
            "webp:pbad",
            "webp:bogus",
            "lerc:sbad",
            "lerc:pbad",
            "lerc:bad",
            "jpeg:0",
            "jpeg:rx",
            "jpeg:85:extra",
            "none:2",
            "g4:2",
            "jbig:2",
            "sgilog:2",
        ] {
            assert!(
                parse_compression_spec(bad).is_err(),
                "expected err for {bad}"
            );
        }

        // Invalid codec options rejected during encoding execution.
        for bad_runtime in ["zip:s9", "lzma:p99", "lerc:s9"] {
            let bad_out = dir.file("bad_runtime.tif");
            assert!(
                geotifcp_run(
                    &[
                        "-c".into(),
                        bad_runtime.into(),
                        src_rgb.to_str().unwrap().into(),
                        bad_out.to_str().unwrap().into(),
                    ],
                    &mut Vec::new(),
                )
                .is_err(),
                "expected runtime err for {bad_runtime}"
            );
        }

        // Passing invalid predictor / negative preset/subcodec via execute also fails cleanly.
        let bad_webp_out = dir.file("bad_webp.tif");
        let mut opts = parse_args(&[
            src_rgb.to_str().unwrap().into(),
            bad_webp_out.to_str().unwrap().into(),
        ])
        .unwrap();
        let mut bad_spec = CompressionSpec::simple(compression::WEBP);
        bad_spec.predictor = Some(2);
        opts.compression = Some(bad_spec);
        assert!(execute(&opts).is_err());

        let mut bad_lzma = CompressionSpec::simple(compression::LZMA);
        bad_lzma.level = Some(-1);
        opts.compression = Some(bad_lzma);
        assert!(execute(&opts).is_err());

        let mut bad_lerc = CompressionSpec::simple(compression::LERC);
        bad_lerc.subcodec = Some(-1);
        opts.compression = Some(bad_lerc);
        assert!(execute(&opts).is_err());

        // Unsupported compression on rgb triggers clean error (not panic).
        let bad_g4_out = dir.file("bad_g4_on_rgb.tif");
        assert!(
            geotifcp_run(
                &[
                    "-c".into(),
                    "g4".into(),
                    src_rgb.to_str().unwrap().into(),
                    bad_g4_out.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .is_err()
        );
    }

    #[test]
    fn geotifcp_preserves_predictor_on_implicit_reencode_and_drops_on_webp() {
        let dir = Wave3cTempDir::new("pred_preserve");
        let src_rgb = dir.file("src.tif");
        let rgb_px = write_rgb_geotiff_with_options(&src_rgb, 16, 16, 1, None);

        for (tag_name, enc_spec, expected_scheme, patch_legacy_deflate, force_pred2) in [
            ("ado", "zip:2", compression::ADOBE_DEFLATE, false, false),
            ("leg", "zip:2", compression::DEFLATE, true, false),
            ("zstd", "zstd:2", compression::ZSTD, false, false),
            ("lzma", "lzma:2", compression::LZMA, false, false),
            ("lzw", "lzw:2", compression::LZW, false, false),
            ("pix", "pixarlog:6", compression::PIXARLOG, false, true),
        ] {
            let compressed = dir.file(&format!("{tag_name}_in.tif"));
            if force_pred2 {
                let mut opts = parse_args(&[
                    "-c".into(),
                    enc_spec.into(),
                    src_rgb.to_str().unwrap().into(),
                    compressed.to_str().unwrap().into(),
                ])
                .unwrap();
                opts.compression.as_mut().unwrap().predictor = Some(2);
                execute(&opts).unwrap();
            } else {
                geotifcp_run(
                    &[
                        "-c".into(),
                        enc_spec.into(),
                        src_rgb.to_str().unwrap().into(),
                        compressed.to_str().unwrap().into(),
                    ],
                    &mut Vec::new(),
                )
                .unwrap();
            }
            if patch_legacy_deflate {
                patch_ifd0_u16_tag(&compressed, TAG_COMPRESSION, compression::DEFLATE);
            }
            assert_eq!(
                read_ifd0_u16(&compressed, TAG_COMPRESSION),
                Some(expected_scheme)
            );
            assert_eq!(read_ifd0_u16(&compressed, TAG_PREDICTOR), Some(2));

            let copied = dir.file(&format!("{tag_name}_copy.tif"));
            geotifcp_run(
                &[
                    compressed.to_str().unwrap().into(),
                    copied.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .unwrap();
            assert_eq!(
                read_ifd0_u16(&copied, TAG_COMPRESSION),
                Some(expected_scheme)
            );
            assert_eq!(
                read_ifd0_u16(&copied, TAG_PREDICTOR),
                Some(2),
                "predictor dropped for {enc_spec}"
            );
            assert_eq!(read_rgb_pixels(&copied), rgb_px);
        }

        // Re-encoding zip:2 -> webp:lossless must not copy stale PREDICTOR=2 tag onto WEBP.
        let zip2 = dir.file("ado_in.tif");
        let webp_out = dir.file("from_zip2_to_webp.tif");
        geotifcp_run(
            &[
                "-c".into(),
                "webp:lossless".into(),
                zip2.to_str().unwrap().into(),
                webp_out.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(
            read_ifd0_u16(&webp_out, TAG_COMPRESSION),
            Some(compression::WEBP)
        );
        assert_eq!(read_rgb_pixels(&webp_out), rgb_px);
    }

    #[test]
    fn geotifcp_short_flag_bundling_and_attached_values() {
        let bundled = parse_args(&[
            "-8L".into(),
            "-clzw:2".into(),
            "-t".into(),
            "16".into(),
            "16".into(),
            "--".into(),
            "-in.tif".into(),
            "-out.tif".into(),
        ])
        .unwrap();
        let separate: GeotifcpOptions = parse_args(&[
            "-8".into(),
            "-L".into(),
            "-c".into(),
            "lzw:2".into(),
            "-t".into(),
            "16".into(),
            "16".into(),
            "--".into(),
            "-in.tif".into(),
            "-out.tif".into(),
        ])
        .unwrap();
        assert_eq!(bundled, separate);

        let bundled_tile = parse_args(&[
            "-8t".into(),
            "32".into(),
            "32".into(),
            "in.tif".into(),
            "out.tif".into(),
        ])
        .unwrap();
        let separate_tile = parse_args(&[
            "-8".into(),
            "-t".into(),
            "32".into(),
            "32".into(),
            "in.tif".into(),
            "out.tif".into(),
        ])
        .unwrap();
        assert_eq!(bundled_tile, separate_tile);

        let help = parse_args(&["-8h".into()]).unwrap();
        assert!(help.show_help);

        for bad in [
            vec!["-8x".into()],
            vec!["-x".into()],
            vec!["-t".into(), "16".into()],
            vec!["-c".into()],
            vec!["a.tif".into(), "b.tif".into(), "c.tif".into()],
        ] {
            assert!(parse_args(&bad).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn pixel_is_point_listgeo_tfw_applygeo_and_geotifcp_e() {
        let dir = Wave3cTempDir::new("pixel_is_point");

        // 1. Ortho PixelIsPoint (GTRasterTypeGeoKey = 2), 10x10, scale 10x10, tie (500000, 4000000).
        let pt_ortho = dir.file("pt_ortho.tif");
        write_rgb_geotiff_with_options(&pt_ortho, 10, 10, 2, None);

        let mut lg_out = Vec::new();
        listgeo::run(&[pt_ortho.to_str().unwrap().into()], &mut lg_out).unwrap();
        let lg_str = String::from_utf8(lg_out).unwrap();
        // PixelIsPoint UL corner is (-0.5, -0.5) => (499995.0, 4000005.0), LR (9.5, 9.5) => (500095.0, 3999905.0).
        assert!(
            lg_str.contains("499995"),
            "expected -0.5px UL X in:\n{lg_str}"
        );
        assert!(
            lg_str.contains("4000005"),
            "expected -0.5px UL Y in:\n{lg_str}"
        );
        assert!(
            lg_str.contains("500095"),
            "expected 9.5px LR X in:\n{lg_str}"
        );
        assert!(
            lg_str.contains("3999905"),
            "expected 9.5px LR Y in:\n{lg_str}"
        );
        assert!(lg_str.contains("500045"), "expected center X in:\n{lg_str}");
        assert!(
            lg_str.contains("3999955"),
            "expected center Y in:\n{lg_str}"
        );

        // Compare PixelIsArea for contrast.
        let area_ortho = dir.file("area_ortho.tif");
        write_rgb_geotiff_with_options(&area_ortho, 10, 10, 1, None);
        let mut area_out = Vec::new();
        listgeo::run(&[area_ortho.to_str().unwrap().into()], &mut area_out).unwrap();
        let area_str = String::from_utf8(area_out).unwrap();
        assert!(area_str.contains("500000"), "area UL X in:\n{area_str}");
        assert!(area_str.contains("500100"), "area LR X in:\n{area_str}");

        // listgeo -tfw on PixelIsPoint writes center (500000, 4000000) with +0.0 offset.
        listgeo::run(
            &["-tfw".into(), pt_ortho.to_str().unwrap().into()],
            &mut Vec::new(),
        )
        .unwrap();
        let pt_tfw_path = dir.file("pt_ortho.tfw");
        let wf = WorldFile::from_file(&pt_tfw_path).unwrap();
        assert!((wf.x0 - 500_000.0).abs() < 1e-9);
        assert!((wf.y0 - 4_000_000.0).abs() < 1e-9);

        // applygeo with PixelIsPoint preserves tiepoint (500000, 4000000) and keeps PixelIsPoint.
        applygeo::run(
            &[
                pt_tfw_path.to_str().unwrap().into(),
                pt_ortho.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        let lg_after_apply = run_listgeo(&pt_ortho);
        assert!(
            lg_after_apply.contains("500000"),
            "missing tie X after applygeo:\n{lg_after_apply}"
        );
        assert!(
            lg_after_apply.contains("4000000"),
            "missing tie Y after applygeo:\n{lg_after_apply}"
        );
        assert!(
            lg_after_apply.contains("499995"),
            "missing -0.5px UL X after applygeo:\n{lg_after_apply}"
        );

        // 2. Rotated PixelIsPoint via ModelTransformationTag:
        // x_pcs = 10*col + 2*row + 500000, y_pcs = 3*col - 10*row + 4000000.
        let rot_matrix = [
            10.0,
            2.0,
            0.0,
            500_000.0, //
            3.0,
            -10.0,
            0.0,
            4_000_000.0, //
            0.0,
            0.0,
            0.0,
            0.0, //
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        let pt_rot = dir.file("pt_rot.tif");
        write_rgb_geotiff_with_options(&pt_rot, 8, 8, 2, Some(rot_matrix));
        listgeo::run(
            &["-tfw".into(), pt_rot.to_str().unwrap().into()],
            &mut Vec::new(),
        )
        .unwrap();
        let rot_tfw = WorldFile::from_file(&dir.file("pt_rot.tfw")).unwrap();
        assert!((rot_tfw.dx - 10.0).abs() < 1e-9);
        assert!((rot_tfw.rot_x - 2.0).abs() < 1e-9);
        assert!((rot_tfw.rot_y - 3.0).abs() < 1e-9);
        assert!((rot_tfw.dy + 10.0).abs() < 1e-9);
        assert!((rot_tfw.x0 - 500_000.0).abs() < 1e-9);
        assert!((rot_tfw.y0 - 4_000_000.0).abs() < 1e-9);

        let pt_rot_copy = dir.file("pt_rot_e.tif");
        geotifcp_run(
            &[
                "-e".into(),
                dir.file("pt_rot.tfw").to_str().unwrap().into(),
                pt_rot.to_str().unwrap().into(),
                pt_rot_copy.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        let lg_rot = run_listgeo(&pt_rot_copy);
        assert!(
            lg_rot.contains("500000"),
            "missing rotated translation X:\n{lg_rot}"
        );
        assert!(
            lg_rot.contains("4000000"),
            "missing rotated translation Y:\n{lg_rot}"
        );
    }

    #[test]
    fn worldfile_overflow_and_16mib_bounded_reads() {
        let dir = Wave3cTempDir::new("wf_bounds");

        // Determinant overflow must fail validate() even though no entry is NaN/Inf.
        let det_ovf = WorldFile {
            dx: 1.5e308,
            rot_y: 0.0,
            rot_x: 0.0,
            dy: -1.5e308,
            x0: 0.0,
            y0: 0.0,
        };
        assert!(det_ovf.validate().is_err());

        let nan_wf = WorldFile {
            dx: f64::NAN,
            rot_y: 0.0,
            rot_x: 0.0,
            dy: -1.0,
            x0: 0.0,
            y0: 0.0,
        };
        assert!(nan_wf.validate().is_err());

        // Tiepoint / rotated matrix translation overflow with finite determinant must reject
        // inside apply_to_host BEFORE mutating any TIFF tags.
        let tif = dir.file("small_geo.tif");
        write_rgb_geotiff_with_options(&tif, 4, 4, 1, None);
        let baseline_lg = run_listgeo(&tif);

        let tie_ovf_tfw = dir.file("tie_ovf.tfw");
        fs::write(&tie_ovf_tfw, "1.6e308\n0.0\n0.0\n-1.0\n-1.6e308\n0.0\n").unwrap();
        assert!(
            applygeo::run(
                &[
                    tie_ovf_tfw.to_str().unwrap().into(),
                    tif.to_str().unwrap().into()
                ],
                &mut Vec::new(),
            )
            .is_err()
        );
        assert_eq!(run_listgeo(&tif), baseline_lg);

        let rot_ovf_tfw = dir.file("rot_ovf.tfw");
        fs::write(&rot_ovf_tfw, "1.6e308\n0.0\n1.6e308\n1.0\n0.0\n0.0\n").unwrap();
        assert!(
            applygeo::run(
                &[
                    rot_ovf_tfw.to_str().unwrap().into(),
                    tif.to_str().unwrap().into()
                ],
                &mut Vec::new(),
            )
            .is_err()
        );
        assert_eq!(run_listgeo(&tif), baseline_lg);

        // >16 MiB sparse file rejected before allocation across all public callers.
        let huge_tfw = dir.file("huge.tfw");
        let f = File::create(&huge_tfw).unwrap();
        f.set_len(16 * 1024 * 1024 + 1).unwrap();
        drop(f);

        assert!(WorldFile::from_file(&huge_tfw).is_err());

        let plain_tif = dir.file("small.tif");
        let dst = dir.file("dst.tif");
        write_plain_rgb_tiff(&plain_tif, 4, 4);
        assert!(
            applygeo::run(
                &[
                    huge_tfw.to_str().unwrap().into(),
                    plain_tif.to_str().unwrap().into()
                ],
                &mut Vec::new()
            )
            .is_err()
        );
        assert!(
            geotifcp_run(
                &[
                    "-g".into(),
                    huge_tfw.to_str().unwrap().into(),
                    plain_tif.to_str().unwrap().into(),
                    dst.to_str().unwrap().into(),
                ],
                &mut Vec::new()
            )
            .is_err()
        );
    }

    #[test]
    fn geotifcp_path_aliasing_does_not_clobber() {
        let dir = Wave3cTempDir::new("alias");
        let src = dir.file("same.tif");
        write_rgb_geotiff_with_options(&src, 4, 4, 1, None);
        let original = fs::read(&src).unwrap();

        assert!(
            geotifcp_run(
                &[src.to_str().unwrap().into(), src.to_str().unwrap().into()],
                &mut Vec::new(),
            )
            .is_err()
        );
        assert_eq!(fs::read(&src).unwrap(), original);

        let dot_alias = dir.path.join(".").join("same.tif");
        assert!(
            geotifcp_run(
                &[
                    src.to_str().unwrap().into(),
                    dot_alias.to_str().unwrap().into()
                ],
                &mut Vec::new(),
            )
            .is_err()
        );
        assert_eq!(fs::read(&src).unwrap(), original);

        #[cfg(unix)]
        {
            let hard = dir.file("hardlink.tif");
            fs::hard_link(&src, &hard).unwrap();
            assert!(
                geotifcp_run(
                    &[src.to_str().unwrap().into(), hard.to_str().unwrap().into()],
                    &mut Vec::new(),
                )
                .is_err()
            );
            assert_eq!(fs::read(&src).unwrap(), original);
        }
    }

    #[test]
    fn geotifcp_oom_and_overflow_bombs_rejected_and_planar_roundtrips() {
        let dir = Wave3cTempDir::new("bombs");

        // 1. 1_000_000_000 x 1 bomb TIFF.
        let bomb_strip = dir.file("bomb_strip.tif");
        let strip_bytes = build_classic_tiff(
            vec![
                TiffTagSpec::long(256, &[1_000_000_000]),
                TiffTagSpec::long(257, &[1]),
                TiffTagSpec::short(258, &[8]),
                TiffTagSpec::short(259, &[1]),
                TiffTagSpec::short(262, &[1]),
                TiffTagSpec::payload_offset(273, 1),
                TiffTagSpec::short(277, &[1]),
                TiffTagSpec::long(278, &[1]),
                TiffTagSpec::long(279, &[4]),
            ],
            &[0, 1, 2, 3],
        );
        fs::write(&bomb_strip, strip_bytes).unwrap();
        let bomb_out = dir.file("bomb_out.tif");
        assert!(
            geotifcp_run(
                &[
                    "-c".into(),
                    "none".into(),
                    bomb_strip.to_str().unwrap().into(),
                    bomb_out.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .is_err()
        );

        // 2. 100_000 x 100_000 tiled bomb TIFF.
        let bomb_tile = dir.file("bomb_tile.tif");
        let tile_bytes = build_classic_tiff(
            vec![
                TiffTagSpec::long(256, &[100_000]),
                TiffTagSpec::long(257, &[100_000]),
                TiffTagSpec::short(258, &[8, 8, 8]),
                TiffTagSpec::short(259, &[1]),
                TiffTagSpec::short(262, &[2]),
                TiffTagSpec::short(277, &[3]),
                TiffTagSpec::short(284, &[1]),
                TiffTagSpec::long(322, &[100_000]),
                TiffTagSpec::long(323, &[100_000]),
                TiffTagSpec::payload_offset(324, 1),
                TiffTagSpec::long(325, &[4]),
            ],
            &[0, 1, 2, 3],
        );
        fs::write(&bomb_tile, tile_bytes).unwrap();
        assert!(
            geotifcp_run(
                &[
                    "-c".into(),
                    "none".into(),
                    bomb_tile.to_str().unwrap().into(),
                    bomb_out.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .is_err()
        );

        // 3. Valid 4x4 input with CLI-requested huge tile -t -w 100000 -l 100000.
        let valid_src = dir.file("valid_4x4.tif");
        let src_px = write_rgb_geotiff_with_options(&valid_src, 4, 4, 1, None);
        assert!(
            geotifcp_run(
                &[
                    "-t".into(),
                    "-w".into(),
                    "100000".into(),
                    "-l".into(),
                    "100000".into(),
                    valid_src.to_str().unwrap().into(),
                    bomb_out.to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .is_err()
        );

        // 4. Separate <-> Contig planar conversions across strip and tile paths.
        let sep_tiled = dir.file("sep_tiled.tif");
        geotifcp_run(
            &[
                "-p".into(),
                "separate".into(),
                "-t".into(),
                "-w".into(),
                "16".into(),
                "-l".into(),
                "16".into(),
                valid_src.to_str().unwrap().into(),
                sep_tiled.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(read_ifd0_u16(&sep_tiled, TAG_PLANARCONFIG), Some(2));

        let sep_strip = dir.file("sep_strip.tif");
        geotifcp_run(
            &[
                "-s".into(),
                "-r".into(),
                "2".into(),
                "-p".into(),
                "separate".into(),
                sep_tiled.to_str().unwrap().into(),
                sep_strip.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(read_ifd0_u16(&sep_strip, TAG_PLANARCONFIG), Some(2));

        let contig_back = dir.file("contig_back.tif");
        geotifcp_run(
            &[
                "-p".into(),
                "contig".into(),
                sep_strip.to_str().unwrap().into(),
                contig_back.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(read_ifd0_u16(&contig_back, TAG_PLANARCONFIG), Some(1));
        assert_eq!(read_rgb_pixels(&contig_back), src_px);
    }

    fn build_ycbcr_2x2_payload(w: u32, h: u32) -> Vec<u8> {
        let blocks = ((w / 2) * (h / 2)) as usize;
        let mut p = Vec::with_capacity(blocks * 6);
        for i in 0..blocks {
            let y = (80 + (i % 100)) as u8;
            p.extend_from_slice(&[
                y,
                y.wrapping_add(1),
                y.wrapping_add(2),
                y.wrapping_add(3),
                120,
                136,
            ]);
        }
        p
    }

    #[test]
    fn geotifcp_ycbcr_subsampled_safe_copy_and_malformed_bounds() {
        let dir = Wave3cTempDir::new("ycbcr");
        let payload = build_ycbcr_2x2_payload(16, 16);

        // 1. Valid 16x16 tiled subsampled YCbCr (2x2).
        let ycbcr_tiled = dir.file("ycbcr_tiled.tif");
        fs::write(
            &ycbcr_tiled,
            build_classic_tiff(
                vec![
                    TiffTagSpec::long(256, &[16]),
                    TiffTagSpec::long(257, &[16]),
                    TiffTagSpec::short(258, &[8, 8, 8]),
                    TiffTagSpec::short(259, &[1]),
                    TiffTagSpec::short(262, &[6]),
                    TiffTagSpec::short(277, &[3]),
                    TiffTagSpec::short(284, &[1]),
                    TiffTagSpec::long(322, &[16]),
                    TiffTagSpec::long(323, &[16]),
                    TiffTagSpec::payload_offset(324, 1),
                    TiffTagSpec::long(325, &[payload.len() as u32]),
                    TiffTagSpec::short(530, &[2, 2]),
                ],
                &payload,
            ),
        )
        .unwrap();

        let ycbcr_tiled_out = dir.file("ycbcr_tiled_out.tif");
        geotifcp_run(
            &[
                ycbcr_tiled.to_str().unwrap().into(),
                ycbcr_tiled_out.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(read_ifd0_u16(&ycbcr_tiled_out, TAG_PHOTOMETRIC), Some(6));

        // Same tile layout on subsampled YCbCr succeeds cleanly via raw tile fast-path;
        // reformatting layout or planar config must fail cleanly without panic.
        let ycbcr_same_tile = dir.file("ycbcr_same_tile.tif");
        geotifcp_run(
            &[
                "-t".into(),
                "-w".into(),
                "16".into(),
                "-l".into(),
                "16".into(),
                ycbcr_tiled.to_str().unwrap().into(),
                ycbcr_same_tile.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        for extra in [
            vec!["-s".into()],
            vec!["-p".into(), "separate".into()],
            vec![
                "-t".into(),
                "-w".into(),
                "32".into(),
                "-l".into(),
                "32".into(),
            ],
        ] {
            let mut args = extra;
            args.push(ycbcr_tiled.to_str().unwrap().into());
            args.push(dir.file("reformat_err.tif").to_str().unwrap().into());
            assert!(geotifcp_run(&args, &mut Vec::new()).is_err());
        }

        // 2. Valid 16x16 stripped subsampled YCbCr (2x2).
        let ycbcr_strip = dir.file("ycbcr_strip.tif");
        fs::write(
            &ycbcr_strip,
            build_classic_tiff(
                vec![
                    TiffTagSpec::long(256, &[16]),
                    TiffTagSpec::long(257, &[16]),
                    TiffTagSpec::short(258, &[8, 8, 8]),
                    TiffTagSpec::short(259, &[1]),
                    TiffTagSpec::short(262, &[6]),
                    TiffTagSpec::payload_offset(273, 1),
                    TiffTagSpec::short(277, &[3]),
                    TiffTagSpec::long(278, &[16]),
                    TiffTagSpec::long(279, &[payload.len() as u32]),
                    TiffTagSpec::short(284, &[1]),
                    TiffTagSpec::short(530, &[2, 2]),
                ],
                &payload,
            ),
        )
        .unwrap();

        let ycbcr_strip_out = dir.file("ycbcr_strip_out.tif");
        geotifcp_run(
            &[
                ycbcr_strip.to_str().unwrap().into(),
                ycbcr_strip_out.to_str().unwrap().into(),
            ],
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(read_ifd0_u16(&ycbcr_strip_out, TAG_PHOTOMETRIC), Some(6));

        // 3. Malformed / OOB tiled YCbCr (truncated tile payload & undersized TileByteCounts).
        let ycbcr_bad = dir.file("ycbcr_malformed.tif");
        fs::write(
            &ycbcr_bad,
            build_classic_tiff(
                vec![
                    TiffTagSpec::long(256, &[16]),
                    TiffTagSpec::long(257, &[16]),
                    TiffTagSpec::short(258, &[8, 8, 8]),
                    TiffTagSpec::short(259, &[1]),
                    TiffTagSpec::short(262, &[6]),
                    TiffTagSpec::short(277, &[3]),
                    TiffTagSpec::short(284, &[1]),
                    TiffTagSpec::long(322, &[16]),
                    TiffTagSpec::long(323, &[16]),
                    TiffTagSpec::payload_offset(324, 1),
                    TiffTagSpec::long(325, &[10]),
                    TiffTagSpec::short(530, &[2, 2]),
                ],
                &payload[..10],
            ),
        )
        .unwrap();
        assert!(
            geotifcp_run(
                &[
                    ycbcr_bad.to_str().unwrap().into(),
                    dir.file("ycbcr_bad_out.tif").to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .is_err()
        );

        // 4. Malformed / truncated stripped subsampled YCbCr.
        let ycbcr_strip_bad = dir.file("ycbcr_strip_bad.tif");
        fs::write(
            &ycbcr_strip_bad,
            build_classic_tiff(
                vec![
                    TiffTagSpec::long(256, &[16]),
                    TiffTagSpec::long(257, &[16]),
                    TiffTagSpec::short(258, &[8, 8, 8]),
                    TiffTagSpec::short(259, &[1]),
                    TiffTagSpec::short(262, &[6]),
                    TiffTagSpec::payload_offset(273, 1),
                    TiffTagSpec::short(277, &[3]),
                    TiffTagSpec::long(278, &[16]),
                    TiffTagSpec::long(279, &[10]),
                    TiffTagSpec::short(284, &[1]),
                    TiffTagSpec::short(530, &[2, 2]),
                ],
                &payload[..10],
            ),
        )
        .unwrap();
        assert!(
            geotifcp_run(
                &[
                    ycbcr_strip_bad.to_str().unwrap().into(),
                    dir.file("ycbcr_strip_bad_out.tif").to_str().unwrap().into(),
                ],
                &mut Vec::new(),
            )
            .is_err()
        );
    }
}
