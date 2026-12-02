// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

use std::path::Path;

use libtiff_core::TiffFile;
use libtiff_core::color::{CieLabToRgb, LabEncoding, TiffDisplay, YCbCrToRgb};
use libtiff_core::common::{
    ByteOrder, FillOrder, OpenOptions, Photometric, PlanarConfig, SampleFormat, compression,
};
use libtiff_core::ifd::{ContainerFormat, IfdReadOptions};
use libtiff_core::io::MemIo;
use libtiff_core::rgba::{
    AlphaPolicy, ExtraSample, Orientation, RgbaImageHeader, cmyk_to_rgb, pack_abgr, rgba_image_ok,
    transform_orientation, ua_to_aa, unpack_abgr,
};
use libtiff_core::tags::{TagValue, tag_ids};

const MAX_PIXELS: u64 = 16_384;
const MAX_MEM: u64 = 256 * 1024;

fn capped_open_options() -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(MAX_MEM),
        max_cumulated_mem_alloc: Some(MAX_MEM * 4),
        max_compression_ratio: Some(32.0),
        strip_chop: true,
    }
}

fn byte_at(data: &[u8], idx: usize) -> u8 {
    data.get(idx).copied().unwrap_or(0)
}

fn fuzz_header_probes(data: &[u8]) {
    if data.len() < 16 {
        return;
    }
    let mut hdr = RgbaImageHeader::new_rgb(
        u32::from(byte_at(data, 0) & 0x3F).max(1),
        u32::from(byte_at(data, 1) & 0x3F).max(1),
        u16::from((byte_at(data, 2) & 7).max(1)),
    );
    hdr.bits_per_sample = match byte_at(data, 3) % 6 {
        0 => 1,
        1 => 2,
        2 => 4,
        3 => 8,
        4 => 16,
        _ => 32,
    };
    hdr.photometric = match byte_at(data, 4) % 9 {
        0 => Photometric::MinIsWhite,
        1 => Photometric::MinIsBlack,
        2 => Photometric::Rgb,
        3 => Photometric::Palette,
        4 => Photometric::Mask,
        5 => Photometric::Separated,
        6 => Photometric::YCbCr,
        7 => Photometric::CieLab,
        _ => Photometric::LogLuv,
    };
    hdr.planar_config = if byte_at(data, 5) & 1 == 0 {
        PlanarConfig::Contig
    } else {
        PlanarConfig::Separate
    };
    hdr.sample_format = match byte_at(data, 6) % 3 {
        0 => SampleFormat::Uint,
        1 => SampleFormat::Int,
        _ => SampleFormat::IeeeFp,
    };
    hdr.fill_order = if byte_at(data, 7) & 1 == 0 {
        FillOrder::Msb2Lsb
    } else {
        FillOrder::Lsb2Msb
    };
    hdr.byte_order = if byte_at(data, 8) & 1 == 0 {
        ByteOrder::Little
    } else {
        ByteOrder::Big
    };
    hdr.orientation = Orientation::ALL[usize::from(byte_at(data, 9) & 7)];
    hdr.alpha_policy = if byte_at(data, 10) & 1 == 0 {
        AlphaPolicy::DefaultLibTiff
    } else {
        AlphaPolicy::StrictSpec
    };
    hdr.extra_samples = vec![ExtraSample::AssociatedAlpha];
    let _ = rgba_image_ok(&hdr);

    let px_count =
        (usize::from(byte_at(data, 11) & 7) + 1) * (usize::from(byte_at(data, 12) & 7) + 1);
    let width = usize::from(byte_at(data, 11) & 7) + 1;
    let height = px_count / width;
    let abgr: Vec<u32> = (0..px_count)
        .map(|i| {
            let sample = byte_at(data, i % data.len());
            let _ = ua_to_aa(sample, byte_at(data, 13));
            let [red, green, blue] = cmyk_to_rgb(
                sample,
                byte_at(data, 14),
                byte_at(data, 15),
                byte_at(data, 0),
            );
            pack_abgr(red, green, blue, 255)
        })
        .collect();
    if let Ok((_, _, turned)) = transform_orientation(
        &abgr,
        width,
        height,
        hdr.orientation,
        Orientation::ALL[usize::from(byte_at(data, 14) & 7)],
    ) {
        let _ = turned.first().copied().map(unpack_abgr);
    }

    let ycbcr = YCbCrToRgb::bt601_default();
    let _ = ycbcr.pixel_to_rgb(byte_at(data, 0), byte_at(data, 1), byte_at(data, 2));
    if let Ok(lab) = CieLabToRgb::init(&TiffDisplay::srgb(), [96.425, 100.0, 82.468]) {
        let [cie_x, cie_y, cie_z] = lab.cielab_to_xyz(
            u32::from(byte_at(data, 0)),
            i32::from(byte_at(data, 1).cast_signed()),
            i32::from(byte_at(data, 2).cast_signed()),
        );
        let _ = lab.xyz_to_rgb8(cie_x, cie_y, cie_z);
        let _ = lab.lab_u8_to_rgb8(
            LabEncoding::CieLab,
            byte_at(data, 0),
            byte_at(data, 1),
            byte_at(data, 2),
            None,
        );
    }
}

/// Fuzz entrypoint exercising `TiffFile` RGBA assembly, orientations, and colorimetry.
pub fn fuzz_one(data: &[u8]) {
    if data.len() > 2 * 1024 * 1024 {
        return;
    }
    fuzz_header_probes(data);

    let read_opts = IfdReadOptions {
        max_ifd_chain_len: Some(8),
        max_subifd_depth: 4,
        ..IfdReadOptions::default()
    };
    let io = MemIo::read_only(data.to_vec());
    let Ok(mut file) = TiffFile::open_with_options(io, "r", capped_open_options(), read_opts)
    else {
        return;
    };

    for dir_idx in 0..2 {
        let _ = file.rgba_image_ok();
        let hdr = file.rgba_header().clone();
        let pixels = u64::from(hdr.width).saturating_mul(u64::from(hdr.height));
        if hdr.width > 0 && hdr.height > 0 && pixels <= MAX_PIXELS {
            let req = Orientation::ALL[dir_idx % Orientation::ALL.len()];
            let _ = file.read_rgba_image_oriented(req, true);
            let _ = file.read_rgba_image_oriented(Orientation::TopLeft, false);
            if hdr.is_tiled {
                let _ = file.read_rgba_tile(0, 0, req, false);
            } else {
                let _ = file.read_rgba_strip(0, req, false);
            }
        }
        if !matches!(file.read_directory(), Ok(true)) {
            break;
        }
    }
}

fn make_rgba_seed(
    photo: Photometric,
    bps: u16,
    spp: u16,
    planar: PlanarConfig,
    orientation: Orientation,
    tiled: bool,
) -> Vec<u8> {
    let mut file = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create rgba seed");
    let _ = file.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]));
    let _ = file.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]));
    let _ = file.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]));
    let _ = file.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]));
    let _ = file.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]));
    let _ = file.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![planar as u16]));
    let _ = file.set_field(
        tag_ids::ORIENTATION,
        TagValue::Shorts(vec![orientation as u16]),
    );
    let _ = file.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    );

    if photo == Photometric::Palette {
        let n = 1usize << bps;
        let mut cmap = Vec::with_capacity(n * 3);
        for c in 0..3u16 {
            for i in 0..n {
                let v =
                    u16::try_from((i * 65535 / n.max(1)) ^ (usize::from(c) * 0x1111)).unwrap_or(0);
                cmap.push(v);
            }
        }
        let _ = file.set_field(tag_ids::COLORMAP, TagValue::Shorts(cmap));
    }
    if photo == Photometric::YCbCr {
        let _ = file.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]));
    }
    if spp == 4 && photo == Photometric::Rgb {
        let _ = file.set_field(
            tag_ids::EXTRASAMPLES,
            TagValue::Shorts(vec![ExtraSample::UnassociatedAlpha as u16]),
        );
    }

    let row_bytes = if planar == PlanarConfig::Separate {
        (16 * usize::from(bps)).div_ceil(8)
    } else if photo == Photometric::YCbCr {
        (16 / 2) * (2 * 2 + 2)
    } else {
        (16 * usize::from(spp) * usize::from(bps)).div_ceil(8)
    };
    let strip_rows = if photo == Photometric::YCbCr { 8 } else { 16 };
    let payload: Vec<u8> = (0..strip_rows * row_bytes)
        .map(|i| u8::try_from((i * 29 + 3) & 0xFF).unwrap_or(0))
        .collect();

    if tiled {
        let _ = file.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]));
        let _ = file.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]));
        let n_tiles = file.number_of_tiles().unwrap_or(1);
        for t in 0..n_tiles {
            let _ = file.write_encoded_tile(t, &payload);
        }
    } else {
        let _ = file.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]));
        let n_strips = file.number_of_strips().unwrap_or(1);
        for s in 0..n_strips {
            let _ = file.write_encoded_strip(s, &payload);
        }
    }
    let _ = file.write_directory();
    file.close().expect("close rgba seed").into_vec()
}

fn build_seeds() -> Vec<Vec<u8>> {
    vec![
        Vec::new(),
        make_rgba_seed(
            Photometric::Rgb,
            8,
            3,
            PlanarConfig::Contig,
            Orientation::TopLeft,
            false,
        ),
        make_rgba_seed(
            Photometric::Rgb,
            8,
            4,
            PlanarConfig::Separate,
            Orientation::RightTop,
            true,
        ),
        make_rgba_seed(
            Photometric::MinIsBlack,
            1,
            1,
            PlanarConfig::Contig,
            Orientation::BotLeft,
            false,
        ),
        make_rgba_seed(
            Photometric::MinIsWhite,
            4,
            1,
            PlanarConfig::Contig,
            Orientation::LeftBot,
            false,
        ),
        make_rgba_seed(
            Photometric::Palette,
            8,
            1,
            PlanarConfig::Contig,
            Orientation::BotRight,
            false,
        ),
        make_rgba_seed(
            Photometric::Separated,
            8,
            4,
            PlanarConfig::Contig,
            Orientation::TopRight,
            false,
        ),
        make_rgba_seed(
            Photometric::YCbCr,
            8,
            3,
            PlanarConfig::Contig,
            Orientation::TopLeft,
            false,
        ),
        make_rgba_seed(
            Photometric::CieLab,
            8,
            3,
            PlanarConfig::Contig,
            Orientation::LeftTop,
            false,
        ),
        make_rgba_seed(
            Photometric::Rgb,
            16,
            3,
            PlanarConfig::Contig,
            Orientation::RightBot,
            false,
        ),
    ]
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
        return vec![u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0); 24];
    }
    let mut out = base.to_vec();
    match rng.next_usize(4) {
        0 => {
            for _ in 0..4 {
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
            out[idx] = u8::try_from(rng.next_u64() & 0xFF).unwrap_or(0);
        }
        _ => {
            let split = rng.next_usize(out.len() + 1);
            out.truncate(split);
            if !other.is_empty() {
                let start = rng.next_usize(other.len());
                let take = other.len().saturating_sub(start).min(64);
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
    let mut rng = XorShift64(0x5247_4241_F005_0002);
    for _ in 0..280 {
        let a = &seeds[rng.next_usize(seeds.len())];
        let b = &seeds[rng.next_usize(seeds.len())];
        let mutated = mutate(a, b, &mut rng);
        fuzz_one(&mutated);
    }
}
