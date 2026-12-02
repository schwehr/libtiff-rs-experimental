// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Targeted Slice A coverage tests for `predictor`, `raster_io`, `samples`,
//! `strile`, `common`, and `io`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::unnecessary_literal_bound
)]

use std::fs::OpenOptions as FsOpenOptions;
use std::io::Write as _;

use libtiff_core::predictor::decode_strip_host_inplace;
use libtiff_core::samples::decode_row_to_f64;
use libtiff_core::{
    AllocTracker, ByteOrder, Codec, CodecParams, ContainerFormat, FaultTrigger, FaultyIo,
    FillOrder, MemIo, OpenOptions, Photometric, PixarLogDataFmt, PlanarConfig, PredictorKind,
    PredictorSpec, PrintFlags, RasterCodec, RasterSource, Rational, Result, SampleFormat,
    SampleValue, SimdLevel, StrileLayout, TagValue, TiffError, TiffFile, TiffIo, compression,
    decode_fp_predictor, decode_fp_predictor_with_level, decode_horizontal_subbyte,
    decode_horizontal_u16_with_level, decode_horizontal_u32_with_level, decode_horizontal_u64,
    decode_row_file_order, decode_stream_to_host_row, decode_strip_file_order, encode_fp_predictor,
    encode_fp_predictor_with_level, encode_horizontal_subbyte, encode_horizontal_u16_with_level,
    encode_horizontal_u32_with_level, encode_horizontal_u64, encode_row_file_order,
    encode_row_host_to_stream, encode_strip_file_order, encode_strip_host_to_stream, f32_to_f16,
    f64_to_fp24, row_byte_len, sample_to_u8_normalized, sample_to_u16_normalized, tag_ids,
};

const ALL_LEVELS: [SimdLevel; 4] = [
    SimdLevel::Scalar,
    SimdLevel::Sse41,
    SimdLevel::Avx2,
    SimdLevel::Neon,
];

#[test]
fn predictor_u32_u64_with_level_and_all_strides_remainders() {
    for level in ALL_LEVELS {
        for stride in [1usize, 2, 3, 4, 5, 7] {
            for count in [
                0usize,
                1,
                stride,
                stride + 1,
                stride * 3 + 1,
                stride * 4 + 2,
                31,
            ] {
                let orig32: Vec<u32> = (0..count)
                    .map(|i| (i as u32).wrapping_mul(0x0103_0507).wrapping_add(11))
                    .collect();
                let mut buf32 = orig32.clone();
                encode_horizontal_u32_with_level(&mut buf32, stride, level);
                decode_horizontal_u32_with_level(&mut buf32, stride, level);
                assert_eq!(buf32, orig32);

                let orig16: Vec<u16> = (0..count)
                    .map(|i| (i as u16).wrapping_mul(257).wrapping_add(3))
                    .collect();
                let mut buf16 = orig16.clone();
                encode_horizontal_u16_with_level(&mut buf16, stride, level);
                decode_horizontal_u16_with_level(&mut buf16, stride, level);
                assert_eq!(buf16, orig16);
            }
        }
        let mut empty32: [u32; 0] = [];
        encode_horizontal_u32_with_level(&mut empty32, 0, level);
        decode_horizontal_u32_with_level(&mut empty32, 0, level);
    }

    for stride in [1usize, 2, 3, 4, 5, 6] {
        for count in [
            0usize,
            1,
            stride,
            stride + 1,
            stride * 2 + 2,
            stride * 3 + 3,
            29,
        ] {
            let orig64: Vec<u64> = (0..count)
                .map(|i| {
                    (i as u64)
                        .wrapping_mul(0x0102_0304_0506_0709)
                        .wrapping_add(17)
                })
                .collect();
            let mut buf64 = orig64.clone();
            encode_horizontal_u64(&mut buf64, stride);
            decode_horizontal_u64(&mut buf64, stride);
            assert_eq!(buf64, orig64);
        }
    }
}

#[test]
fn predictor_bytes_and_inplace_all_widths_strides_orders() {
    for order in [ByteOrder::Little, ByteOrder::Big] {
        for level in [SimdLevel::Scalar, SimdLevel::Avx2] {
            // Empty rows (count == 0) for 16, 32, 64 bits.
            for bps in [16u16, 32, 64] {
                let spec0 = PredictorSpec::new(
                    PredictorKind::Horizontal,
                    bps,
                    1,
                    PlanarConfig::Contig,
                    SampleFormat::Uint,
                    order,
                );
                encode_row_host_to_stream(&[], &mut [], spec0, level).unwrap();
                decode_stream_to_host_row(&mut [], &mut [], spec0, level).unwrap();
                encode_row_file_order(&[], &mut [], spec0, level).unwrap();
                decode_row_file_order(&mut [], &mut [], spec0, level).unwrap();
                decode_strip_host_inplace(&mut [], 0, 1, spec0, level).unwrap();
                decode_strip_host_inplace(&mut [], usize::from(bps / 8), 0, spec0, level).unwrap();
            }

            // 16-bit large stride (> 64) && wide row (> 1024) scalar carry fallback (out-of-place & inplace).
            let spp_large = 65usize;
            let count_large = 1105usize;
            let row_bytes_large = count_large * 2;
            let spec16_large = PredictorSpec::new(
                PredictorKind::Horizontal,
                16,
                spp_large,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                order,
            );
            // Wait: spec16_large has width = count_large / spp_large = 17 pixels -> row_bytes_large bytes.
            let host16: Vec<u8> = (0..row_bytes_large)
                .map(|i| ((i * 31 + 7) & 0xFF) as u8)
                .collect();
            let mut stream16 = vec![0u8; row_bytes_large];
            let mut rt16 = vec![0u8; row_bytes_large];
            encode_row_host_to_stream(&host16, &mut stream16, spec16_large, level).unwrap();
            let mut inplace16 = stream16.clone();
            decode_stream_to_host_row(&mut stream16, &mut rt16, spec16_large, level).unwrap();
            assert_eq!(rt16, host16);
            decode_strip_host_inplace(&mut inplace16, row_bytes_large, 1, spec16_large, level)
                .unwrap();
            assert_eq!(inplace16, host16);

            // 16-bit wide row with bounded stride (<= 64) for inplace carry path.
            let spec16_bounded = PredictorSpec::new(
                PredictorKind::Horizontal,
                16,
                3,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                order,
            );
            let rb16_wide = 1100 * 2;
            let host16_w: Vec<u8> = (0..rb16_wide)
                .map(|i| ((i * 19 + 3) & 0xFF) as u8)
                .collect();
            let mut stream16_w = vec![0u8; rb16_wide];
            encode_row_host_to_stream(&host16_w, &mut stream16_w, spec16_bounded, level).unwrap();
            decode_strip_host_inplace(&mut stream16_w, rb16_wide, 1, spec16_bounded, level)
                .unwrap();
            assert_eq!(stream16_w, host16_w);

            // 32-bit and 64-bit across strides 1, 2, 3, 4, 5 and count <= stride + remainders 0..stride.
            for bps in [32u16, 64] {
                let sample_bytes = usize::from(bps / 8);
                for stride in [1usize, 2, 3, 4, 5] {
                    for count in [
                        1usize,
                        stride,
                        stride + 1,
                        stride * 3 + 1,
                        stride * 4 + 2,
                        stride * 4 + 3,
                    ] {
                        let rb = count * sample_bytes;
                        let spec = PredictorSpec::new(
                            PredictorKind::Horizontal,
                            bps,
                            stride,
                            PlanarConfig::Contig,
                            SampleFormat::Uint,
                            order,
                        );
                        let host: Vec<u8> = (0..rb).map(|i| ((i * 43 + 13) & 0xFF) as u8).collect();
                        let mut stream = vec![0u8; rb];
                        let mut rt = vec![0u8; rb];
                        encode_row_host_to_stream(&host, &mut stream, spec, level).unwrap();
                        let mut inplace = stream.clone();
                        decode_stream_to_host_row(&mut stream, &mut rt, spec, level).unwrap();
                        assert_eq!(rt, host);
                        decode_strip_host_inplace(&mut inplace, rb, 1, spec, level).unwrap();
                        assert_eq!(inplace, host);

                        // Also test file-order encode/decode.
                        let mut f_stream = vec![0u8; rb];
                        let mut f_rt = vec![0u8; rb];
                        encode_row_file_order(&host, &mut f_stream, spec, level).unwrap();
                        decode_row_file_order(&mut f_stream, &mut f_rt, spec, level).unwrap();
                        assert_eq!(f_rt, host);
                    }
                }
            }
        }

        // PredictorKind::None inplace (Complex and standard, swabbed and unswabbed).
        for (sf, bps) in [
            (SampleFormat::ComplexIeeeFp, 64u16),
            (SampleFormat::ComplexInt, 32u16),
            (SampleFormat::Uint, 16u16),
            (SampleFormat::Uint, 8u16),
        ] {
            let spec =
                PredictorSpec::new(PredictorKind::None, bps, 1, PlanarConfig::Contig, sf, order);
            let rb = 24usize;
            let orig: Vec<u8> = (0..rb).map(|i| (i * 7 + 1) as u8).collect();
            let mut stream = vec![0u8; rb];
            encode_strip_host_to_stream(&orig, &mut stream, rb, 1, spec, SimdLevel::Scalar)
                .unwrap();
            decode_strip_host_inplace(&mut stream, rb, 1, spec, SimdLevel::Scalar).unwrap();
            assert_eq!(stream, orig);
        }

        // Subbyte Predictor = 2 heap fallback (> 4096 samples) and inplace strip decode.
        for bps in [1u16, 2, 4] {
            let samples = 4200usize;
            let bytes = row_byte_len(samples, bps).unwrap();
            let orig: Vec<u8> = (0..bytes).map(|i| ((i * 29 + 5) & 0xFF) as u8).collect();
            let mut buf = orig.clone();
            encode_horizontal_subbyte(&mut buf, bps, samples, 3).unwrap();
            decode_horizontal_subbyte(&mut buf, bps, samples, 3).unwrap();
            assert_eq!(buf, orig);

            // Short row error.
            let err = encode_horizontal_subbyte(&mut [0u8; 1], bps, 16, 1).unwrap_err();
            assert!(matches!(err, TiffError::OutOfBounds(_)));

            let sub_spec = PredictorSpec::new(
                PredictorKind::Horizontal,
                bps,
                2,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                order,
            )
            .with_subbyte_horizontal(true);
            let rb = 16usize;
            let sub_orig = vec![0x3Cu8; rb * 2];
            let mut sub_stream = vec![0u8; rb * 2];
            encode_strip_host_to_stream(
                &sub_orig,
                &mut sub_stream,
                rb,
                2,
                sub_spec,
                SimdLevel::Scalar,
            )
            .unwrap();
            decode_strip_host_inplace(&mut sub_stream, rb, 2, sub_spec, SimdLevel::Scalar).unwrap();
            assert_eq!(sub_stream, sub_orig);
        }
    }

    // FloatingPoint cannot decode in-place.
    let fp_spec = PredictorSpec::new(
        PredictorKind::FloatingPoint,
        32,
        1,
        PlanarConfig::Contig,
        SampleFormat::IeeeFp,
        ByteOrder::Little,
    );
    let err =
        decode_strip_host_inplace(&mut [0u8; 8], 8, 1, fp_spec, SimdLevel::Scalar).unwrap_err();
    assert!(matches!(err, TiffError::InvalidParameter(_)));

    // Direct FP predictor across all sample byte widths (2, 3, 4, 8), both endians, and all levels.
    for level in ALL_LEVELS {
        for host_le in [true, false] {
            for bps_bytes in [2usize, 3, 4, 8] {
                for spp in [1usize, 3] {
                    let row_bytes = 9 * spp * bps_bytes;
                    let src: Vec<u8> = (0..row_bytes)
                        .map(|i| ((i * 59 + 11) & 0xFF) as u8)
                        .collect();
                    let mut enc = vec![0u8; row_bytes];
                    let mut dec = vec![0u8; row_bytes];
                    encode_fp_predictor_with_level(&src, &mut enc, bps_bytes, spp, host_le, level)
                        .unwrap();
                    decode_fp_predictor_with_level(
                        &mut enc, &mut dec, bps_bytes, spp, host_le, level,
                    )
                    .unwrap();
                    assert_eq!(dec, src);
                }
            }
        }
    }
    let fp16 = f32_to_f16(1.5).to_le_bytes();
    let mut fp16_enc = [0u8; 2];
    let mut fp16_dec = [0u8; 2];
    encode_fp_predictor(&fp16, &mut fp16_enc, 2, 1, true).unwrap();
    decode_fp_predictor(&mut fp16_enc, &mut fp16_dec, 2, 1, true).unwrap();
    assert_eq!(fp16_dec, fp16);
    let fp24 = f64_to_fp24(2.25).to_le_bytes();
    let mut fp24_enc = [0u8; 3];
    let mut fp24_dec = [0u8; 3];
    encode_fp_predictor(&fp24[..3], &mut fp24_enc, 3, 1, true).unwrap();
    decode_fp_predictor(&mut fp24_enc, &mut fp24_dec, 3, 1, true).unwrap();
    assert_eq!(fp24_dec, fp24[..3]);

    // encode_strip_file_order / decode_strip_file_order for u16/u32/u64.
    for order in [ByteOrder::Little, ByteOrder::Big] {
        let spec32 = PredictorSpec::new(
            PredictorKind::Horizontal,
            32,
            2,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            order,
        );
        let rb = 40;
        let orig = vec![0x12u8; rb * 2];
        let mut enc = vec![0u8; rb * 2];
        let mut dec = vec![0u8; rb * 2];
        encode_strip_file_order(&orig, &mut enc, rb, 2, spec32, SimdLevel::Scalar).unwrap();
        decode_strip_file_order(&mut enc, &mut dec, rb, 2, spec32, SimdLevel::Scalar).unwrap();
        assert_eq!(dec, orig);
    }

    // Predictor error propagation branches: overflow, row-unchecked failure, inplace checks.
    assert!(matches!(
        encode_horizontal_subbyte(&mut [], 1, usize::MAX, 1),
        Err(TiffError::OutOfBounds(_))
    ));
    let spec16_err = PredictorSpec::new(
        PredictorKind::Horizontal,
        16,
        1,
        PlanarConfig::Contig,
        SampleFormat::Uint,
        ByteOrder::Little,
    );
    assert!(matches!(
        encode_strip_host_to_stream(
            &[],
            &mut [],
            usize::MAX - 1,
            2,
            spec16_err,
            SimdLevel::Scalar
        ),
        Err(TiffError::Overflow(_))
    ));
    assert!(matches!(
        decode_strip_host_inplace(
            &mut [0u8; 2],
            2,
            1,
            PredictorSpec::new(
                PredictorKind::FloatingPoint,
                8,
                1,
                PlanarConfig::Contig,
                SampleFormat::IeeeFp,
                ByteOrder::Little,
            ),
            SimdLevel::Scalar
        ),
        Err(TiffError::InvalidParameter(_))
    ));
    assert!(matches!(
        decode_strip_host_inplace(&mut [0u8; 4], 4, 2, spec16_err, SimdLevel::Scalar),
        Err(TiffError::InvalidParameter(_))
    ));
}

#[test]
fn common_and_samples_and_strile_edge_branches() {
    // AllocTracker::check_decompression_ratio float decomposition branches.
    let tracker_with = |ratio: f64| {
        AllocTracker::new(&OpenOptions {
            max_compression_ratio: Some(ratio),
            ..OpenOptions::default()
        })
    };
    let subnormal = tracker_with(f64::from_bits(1));
    assert!(matches!(
        subnormal.check_decompression_ratio(1, 1),
        Err(TiffError::CompressionBomb { .. })
    ));

    let huge = tracker_with(1e30);
    huge.check_decompression_ratio(1, u64::MAX).unwrap();

    let tiny = tracker_with(1e-40);
    assert!(matches!(
        tiny.check_decompression_ratio(1, 1),
        Err(TiffError::CompressionBomb { .. })
    ));

    // exp >= 0 and (prod >> (64 - shift)) != 0
    let big_prod = tracker_with(1e18);
    big_prod.check_decompression_ratio(1000, 2000).unwrap();

    // exp == 0 and (prod >> 64) == 0
    let exact_52 = tracker_with((1u64 << 52) as f64);
    exact_52.check_decompression_ratio(1, 1u64 << 52).unwrap();
    assert!(matches!(
        exact_52.check_decompression_ratio(1, (1u64 << 52) + 1),
        Err(TiffError::CompressionBomb { .. })
    ));

    // TiffIo::append_aligned with empty buf on odd stream offset (ok + write error).
    let mut mem = MemIo::from_vec(vec![0xAA]);
    let off = mem.append_aligned(&[]).unwrap();
    assert_eq!(off, 2);
    assert_eq!(mem.as_slice(), &[0xAA, 0x00]);
    let mut ro_odd = MemIo::read_only(vec![0xAA]);
    assert!(matches!(
        ro_odd.append_aligned(&[]),
        Err(TiffError::ReadOnly)
    ));

    // samples.rs: decode_row_to_f64 OutOfBounds, sample_to_u8/u16_normalized edge bps.
    let err = decode_row_to_f64(
        &[0u8; 2],
        4,
        SampleFormat::Uint,
        ByteOrder::Little,
        FillOrder::Msb2Lsb,
        8,
        SimdLevel::Scalar,
    )
    .unwrap_err();
    assert!(matches!(err, TiffError::OutOfBounds(_)));

    assert_eq!(
        sample_to_u8_normalized(SampleValue::Uint(3), 2).unwrap(),
        255
    );
    assert_eq!(
        sample_to_u8_normalized(SampleValue::Uint(15), 4).unwrap(),
        255
    );
    assert_eq!(
        sample_to_u8_normalized(SampleValue::Uint(0x1200_0000), 32).unwrap(),
        0x12
    );
    assert_eq!(
        sample_to_u8_normalized(SampleValue::Uint(0x800), 12).unwrap(),
        0x80
    );
    assert_eq!(
        sample_to_u8_normalized(SampleValue::Uint(31), 5).unwrap(),
        255
    );
    assert_eq!(
        sample_to_u8_normalized(SampleValue::Int(0), 5).unwrap(),
        132
    );

    assert_eq!(
        sample_to_u16_normalized(SampleValue::Uint(3), 2).unwrap(),
        65535
    );
    assert_eq!(
        sample_to_u16_normalized(SampleValue::Uint(15), 4).unwrap(),
        65535
    );
    assert_eq!(
        sample_to_u16_normalized(SampleValue::Uint(0x0012_3400), 24).unwrap(),
        0x1234
    );
    assert_eq!(
        sample_to_u16_normalized(SampleValue::Uint(31), 5).unwrap(),
        65535
    );
    assert_eq!(
        sample_to_u16_normalized(SampleValue::Float(0.5), 16).unwrap(),
        32768
    );

    // strile.rs: chop_single_uncompressed_strip_with_tracker allows truncated single-strip chop (matching C)
    // and only bails out when > 1_000_000 strips exceed available file bytes.
    let mut layout = StrileLayout {
        image_width: 100,
        image_length: 1000,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        compression: compression::NONE,
        planar_config: PlanarConfig::Contig,
        strip_chop: true,
        ..StrileLayout::default()
    };
    layout.arrays.load(vec![8], vec![100_000], 1).unwrap();
    let chopped = layout
        .chop_single_uncompressed_strip_with_tracker(Some(10_000), None)
        .unwrap();
    assert!(chopped);

    let mut huge_layout = StrileLayout {
        image_width: 100,
        image_length: 1_000_000_000,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        compression: compression::NONE,
        planar_config: PlanarConfig::Contig,
        strip_chop: true,
        ..StrileLayout::default()
    };
    huge_layout
        .arrays
        .load(vec![8], vec![100_000_000_000], 1)
        .unwrap();
    let huge_chopped = huge_layout
        .chop_single_uncompressed_strip_with_tracker(Some(10_000), None)
        .unwrap();
    assert!(!huge_chopped);
}

#[test]
fn io_file_and_faulty_edge_branches() {
    use libtiff_core::{FaultyIo, FileIo};
    let dir = std::env::temp_dir();
    let empty_path = dir.join(format!("libtiff_cov_a_empty_{}.bin", std::process::id()));
    let nonempty_path = dir.join(format!("libtiff_cov_a_nonempty_{}.bin", std::process::id()));
    let wo_path = dir.join(format!("libtiff_cov_a_wo_{}.bin", std::process::id()));

    {
        std::fs::write(&empty_path, []).unwrap();
        let fio = FileIo::open(&empty_path).unwrap();
        // Empty read_at + exceed FILE_IO_CACHE_READ_THRESHOLD (8) on 0-byte file -> load_cache returns None.
        for _ in 0..10 {
            fio.read_at(0, &mut []).unwrap();
        }
        assert!(fio.mapped_slice(0, 0).is_none());
    }

    {
        std::fs::write(&nonempty_path, b"0123456789abcdef").unwrap();
        let fio = FileIo::open(&nonempty_path).unwrap();
        let mut b = [0u8; 4];
        for _ in 0..10 {
            fio.read_at(0, &mut b).unwrap();
        }
        assert_eq!(&b, b"0123");
        // Overflow in checked_range while cached_bytes() is Some.
        let err = fio.read_at(u64::MAX, &mut b).unwrap_err();
        assert!(matches!(err, TiffError::Overflow(_)));
    }

    {
        let mut f = FsOpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&wo_path)
            .unwrap();
        f.write_all(b"abcd").unwrap();
        let fio = FileIo::from_file(f, false);
        let mut b = [0u8; 4];
        // Reading from write-only fd triggers non-UnexpectedEof OS error.
        let err = fio.read_at(0, &mut b).unwrap_err();
        assert!(matches!(err, TiffError::Io(_)), "got {err:?}");
    }

    let _ = std::fs::remove_file(&empty_path);
    let _ = std::fs::remove_file(&nonempty_path);
    let _ = std::fs::remove_file(&wo_path);

    // FaultyIo::with_read_byte_fault without eof_offset.
    let fio = FaultyIo::new(MemIo::from_vec(b"abcdef".to_vec())).with_read_byte_fault(3);
    let mut buf = [0u8; 6];
    let err = fio.read_at(0, &mut buf).unwrap_err();
    assert!(matches!(err, TiffError::Io(_)));

    // view_or_read capacity overflow path (io::L89-92).
    let huge_io = libtiff_core::CustomIo::from_callbacks(|_, _| Ok(()), || Ok(u64::MAX));
    let mut scratch = Vec::new();
    assert!(matches!(
        libtiff_core::view_or_read(&huge_io, 0, isize::MAX as usize + 1, &mut scratch),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
}

struct CustomUserRowCodec {
    inner: libtiff_core::DeflateCodec,
}

impl Codec for CustomUserRowCodec {
    fn name(&self) -> &str {
        "custom-user-row"
    }
    fn scheme(&self) -> u16 {
        compression::ADOBE_DEFLATE
    }
    fn supports_predictor(&self) -> bool {
        true
    }
    fn setup_decode(&mut self, p: &CodecParams) -> Result<()> {
        self.inner.setup_decode(p)
    }
    fn pre_decode(&mut self, p: &CodecParams, plane: u16) -> Result<()> {
        self.inner.pre_decode(p, plane)
    }
    fn decode_strip_or_tile(
        &mut self,
        p: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        self.inner.decode_strip_or_tile(p, input, output)
    }
    fn setup_encode(&mut self, p: &CodecParams) -> Result<()> {
        self.inner.setup_encode(p)
    }
    fn pre_encode(&mut self, p: &CodecParams, plane: u16) -> Result<()> {
        self.inner.pre_encode(p, plane)
    }
    fn encode_strip_or_tile(
        &mut self,
        p: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        self.inner.encode_strip_or_tile(p, input, output)
    }
    fn post_encode(&mut self, p: &CodecParams, output: &mut Vec<u8>) -> Result<()> {
        self.inner.post_encode(p, output)
    }
    fn cleanup(&mut self) {
        self.inner.cleanup();
    }
}

impl RasterCodec for CustomUserRowCodec {
    fn effective_user_row_bytes(&self, layout: &StrileLayout) -> Option<Result<u64>> {
        let w = if layout.is_tiled {
            layout.tile_width
        } else {
            layout.image_width
        };
        Some(Ok(u64::from(w)
            * u64::from(layout.samples_per_pixel)
            * u64::from(layout.bits_per_sample / 8)))
    }
}

struct BasicEchoCodec;

impl Codec for BasicEchoCodec {
    fn name(&self) -> &str {
        "basic-echo"
    }
    fn scheme(&self) -> u16 {
        59_999
    }
    fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
        Ok(())
    }
    fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
        Ok(())
    }
    fn decode_strip_or_tile(
        &mut self,
        _p: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        let n = input.len().min(output.len());
        output[..n].copy_from_slice(&input[..n]);
        Ok(n)
    }
    fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
        Ok(())
    }
    fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
        Ok(())
    }
    fn encode_strip_or_tile(
        &mut self,
        _p: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        output.extend_from_slice(input);
        Ok(())
    }
    fn post_encode(&mut self, _p: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }
    fn cleanup(&mut self) {}
}

#[test]
fn raster_io_fields_codecs_scanline_ycbcr_and_error_paths() {
    // 1. get_field / has_field on strile tags before & after write, unset_field layout/compression, print_directory.
    let mut tf = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(tf.get_field(tag_ids::STRIPOFFSETS).is_none());
    assert!(!tf.has_field(tag_ids::STRIPOFFSETS));

    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
    )
    .unwrap();
    assert!(tf.unset_field(tag_ids::ROWSPERSTRIP));
    assert!(tf.unset_field(tag_ids::COMPRESSION));
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();

    // Test register_codec, register_raster_codec, unregister_codec.
    tf.register_codec(59_999, "basic-echo", || Box::new(BasicEchoCodec));
    assert!(tf.is_codec_configured(59_999));
    tf.unregister_codec(59_999).unwrap();
    assert!(!tf.is_codec_configured(59_999));

    // WHITEPOINT with too-short array is rejected by set_field.
    assert!(matches!(
        tf.set_field(
            tag_ids::WHITEPOINT,
            TagValue::Rationals(vec![Rational::new(1, 3)])
        ),
        Err(TiffError::InvalidParameter(_))
    ));

    tf.write_encoded_strip(0, &[1, 2, 3, 4, 5, 6, 7, 8])
        .unwrap();
    tf.write_encoded_strip(1, &[9, 10, 11, 12, 13, 14, 15, 16])
        .unwrap();

    assert!(tf.get_field(tag_ids::STRIPBYTECOUNTS).is_some());
    assert!(tf.get_field(tag_ids::TILEOFFSETS).is_none());
    assert!(tf.has_field(tag_ids::STRIPBYTECOUNTS));
    assert!(!tf.has_field(tag_ids::TILEBYTECOUNTS));

    let mut printed = String::new();
    tf.print_directory(&mut printed, PrintFlags::ALL).unwrap();
    assert!(printed.contains("Strips:"));

    // RasterSource::read_decoded_strip.
    let strip0 = RasterSource::read_decoded_strip(&mut tf, 0).unwrap();
    assert_eq!(strip0, vec![1, 2, 3, 4, 5, 6, 7, 8]);

    // Partial strip read: zero-copy (mapped_slice) and non-zero-copy (rm / Lsb2Msb).
    let mut small = [0u8; 3];
    assert_eq!(tf.read_encoded_strip(0, &mut small).unwrap(), 3);
    assert_eq!(small, [1, 2, 3]);

    let io_bytes = tf.close().unwrap().into_inner().into_vec();
    let mut tf_rm = TiffFile::open(
        FaultyIo::new(MemIo::read_only(io_bytes.clone())).with_mapped_slice_enabled(true),
        "rm",
    )
    .unwrap();
    let mut small_rm = [0u8; 3];
    assert_eq!(tf_rm.read_encoded_strip(0, &mut small_rm).unwrap(), 3);
    assert_eq!(small_rm, [1, 2, 3]);

    // Strile range exceeding stream length -> read_raw_strip IO range error.
    {
        let mut ifd_file = libtiff_core::IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        ifd_file.create_directory().unwrap();
        ifd_file
            .set_tag(
                tag_ids::IMAGEWIDTH as u16,
                libtiff_core::IfdTagValue::Long(vec![4]),
            )
            .unwrap();
        ifd_file
            .set_tag(
                tag_ids::IMAGELENGTH as u16,
                libtiff_core::IfdTagValue::Long(vec![4]),
            )
            .unwrap();
        ifd_file
            .set_tag(
                tag_ids::BITSPERSAMPLE as u16,
                libtiff_core::IfdTagValue::Short(vec![8]),
            )
            .unwrap();
        ifd_file
            .set_tag(
                tag_ids::SAMPLESPERPIXEL as u16,
                libtiff_core::IfdTagValue::Short(vec![1]),
            )
            .unwrap();
        ifd_file
            .set_tag(
                tag_ids::ROWSPERSTRIP as u16,
                libtiff_core::IfdTagValue::Long(vec![2]),
            )
            .unwrap();
        ifd_file
            .set_tag(
                tag_ids::STRIPOFFSETS as u16,
                libtiff_core::IfdTagValue::Long(vec![5000, 5008]),
            )
            .unwrap();
        ifd_file
            .set_tag(
                tag_ids::STRIPBYTECOUNTS as u16,
                libtiff_core::IfdTagValue::Long(vec![8, 8]),
            )
            .unwrap();
        ifd_file.checkpoint_directory().unwrap();
        ifd_file.flush().unwrap();
        let trunc_bytes = ifd_file.into_io().into_vec();
        let mut trunc = TiffFile::open(
            FaultyIo::new(MemIo::read_only(trunc_bytes)).with_mapped_slice_enabled(true),
            "r",
        )
        .unwrap();
        let mut raw_buf = [0u8; 8];
        let err = trunc.read_raw_strip(0, &mut raw_buf).unwrap_err();
        assert!(matches!(err, TiffError::Io(_)), "got {err:?}");
    }

    // Open in r+ and change IMAGELENGTH before write_encoded_strip -> strile array length mismatch.
    let mut tf_rw = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(io_bytes)).with_mapped_slice_enabled(true),
        "r+",
    )
    .unwrap();
    tf_rw
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    let err = tf_rw.write_encoded_strip(0, &[0u8; 8]).unwrap_err();
    assert!(matches!(err, TiffError::InvalidDimensions(_)));
}

#[test]
fn raster_io_write_scanline_errors_and_autogrow_and_ycbcr() {
    // write_scanline before IMAGEWIDTH set.
    let mut tf = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        tf.write_scanline(&[0u8; 4], 0, 0),
        Err(TiffError::InvalidDimensions(_))
    ));

    // write_scanline on tiled directory.
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    assert!(matches!(
        tf.write_scanline(&[0u8; 16], 0, 0),
        Err(TiffError::InvalidParameter(_))
    ));

    // write_scanline with unsupported compression.
    let mut tf_badc = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_badc
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_badc
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![55555]))
        .unwrap();
    assert!(matches!(
        tf_badc.write_scanline(&[0u8; 4], 0, 0),
        Err(TiffError::UnsupportedCodec(55555))
    ));

    // Auto-grow image_length AFTER writing_started (arrays already allocated).
    let mut tf_grow = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_grow
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_grow
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_grow
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_grow
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    tf_grow.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
    tf_grow.write_scanline(&[5, 6, 7, 8], 2, 0).unwrap();
    assert_eq!(
        tf_grow.get_field(tag_ids::IMAGELENGTH).unwrap().first_u64(),
        Some(3)
    );

    // Subsampled YCbCr write_scanline + flush_data and write_encoded_strip partial block-row.
    let mut tf_y = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_y.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_y.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_y.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_y.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_y.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    tf_y.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    tf_y.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    let row_bytes = tf_y.scanline_size().unwrap();
    let row = vec![0x80u8; row_bytes];
    tf_y.write_scanline(&row, 0, 0).unwrap();
    tf_y.flush_data().unwrap();

    let mut tf_y2 = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_y2
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_y2
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_y2
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_y2
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_y2
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
    tf_y2
        .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    tf_y2
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    let block_bytes = tf_y2.vstrip_size(2).unwrap();
    // Invalid non-multiple block-row length.
    assert!(matches!(
        tf_y2.write_encoded_strip(0, &vec![0u8; block_bytes - 1]),
        Err(TiffError::InvalidDimensions(_))
    ));
    // Valid partial block-row length.
    assert_eq!(
        tf_y2
            .write_encoded_strip(0, &vec![0x42u8; block_bytes])
            .unwrap(),
        block_bytes
    );
}

#[test]
fn raster_io_3d_tile_slice_fallback_and_fp_predictor_edges() {
    // 1. 3D tile (tile_depth = 2) with Deflate & custom RasterCodec providing effective_user_row_bytes,
    //    plus raw tile containing only 1 slice so decode_with_slice_fallback recovers slice_len.
    let mut tf = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
    )
    .unwrap();
    tf.register_raster_codec(compression::ADOBE_DEFLATE, "custom-user-row", || {
        Box::new(CustomUserRowCodec {
            inner: libtiff_core::DeflateCodec::adobe_deflate(),
        })
    });
    // Compress a single slice (16*16 = 256 bytes) with DeflateCodec.
    let slice_data = vec![0x5Au8; 256];
    let mut compressed = Vec::new();
    let mut enc = libtiff_core::DeflateCodec::adobe_deflate();
    let params = CodecParams {
        compression: compression::ADOBE_DEFLATE,
        image_width: 16,
        image_length: 16,
        rows_per_strip: 16,
        tile_width: 16,
        tile_length: 16,
        is_tiled: true,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        planar_config: PlanarConfig::Contig,
        fill_order: FillOrder::Msb2Lsb,
        byte_order: ByteOrder::Little,
        photometric: Photometric::MinIsBlack,
        sample_format: SampleFormat::Uint,
        predictor: PredictorKind::None,
        row_bytes: 16,
        open_options: OpenOptions::default(),
        alloc_tracker: None,
    };
    enc.setup_encode(&params).unwrap();
    enc.pre_encode(&params, 0).unwrap();
    enc.encode_strip_or_tile(&params, &slice_data, &mut compressed)
        .unwrap();
    enc.post_encode(&params, &mut compressed).unwrap();

    tf.write_raw_tile(0, &compressed).unwrap();
    let mut out = vec![0u8; 512];
    let n = tf.read_encoded_tile(0, &mut out).unwrap();
    assert_eq!(n, 256);
    assert_eq!(&out[..256], &slice_data);

    // 2. FloatingPoint predictor with truncated compressed payload -> validate_decoded_len Err branch.
    let mut tf_fp = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_fp
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_fp
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_fp
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
        .unwrap();
    tf_fp
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_fp
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
        )
        .unwrap();
    tf_fp
        .set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::FloatingPoint as u16]),
        )
        .unwrap();
    tf_fp
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf_fp
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();

    let short_payload = vec![0u8; 8];
    let mut short_comp = Vec::new();
    let mut enc2 = libtiff_core::DeflateCodec::adobe_deflate();
    let p2 = CodecParams {
        compression: compression::ADOBE_DEFLATE,
        image_width: 4,
        image_length: 2,
        rows_per_strip: 2,
        tile_width: 0,
        tile_length: 0,
        is_tiled: false,
        bits_per_sample: 32,
        samples_per_pixel: 1,
        planar_config: PlanarConfig::Contig,
        fill_order: FillOrder::Msb2Lsb,
        byte_order: ByteOrder::Little,
        photometric: Photometric::MinIsBlack,
        sample_format: SampleFormat::IeeeFp,
        predictor: PredictorKind::FloatingPoint,
        row_bytes: 16,
        open_options: OpenOptions::default(),
        alloc_tracker: None,
    };
    enc2.setup_encode(&p2).unwrap();
    enc2.encode_strip_or_tile(&p2, &short_payload, &mut short_comp)
        .unwrap();
    tf_fp.write_raw_strip(0, &short_comp).unwrap();
    let mut fp_out = vec![0u8; 32];
    let err = tf_fp.read_encoded_strip(0, &mut fp_out).unwrap_err();
    assert!(matches!(err, TiffError::CodecError(_)));

    // Also test read_from_user_buffer with FloatingPoint predictor (valid) and with JPEG YCbCr RGBA options.
    let valid_fp = vec![0u8; 32];
    let mut valid_comp = Vec::new();
    enc2.encode_strip_or_tile(&p2, &valid_fp, &mut valid_comp)
        .unwrap();
    let mut fp_user_out = vec![0u8; 32];
    assert_eq!(
        tf_fp
            .read_from_user_buffer(0, &valid_comp, &mut fp_user_out)
            .unwrap(),
        32
    );

    // JPEG + YCbCr + Contig prepare_rgba_codec_options path.
    let mut tf_jpg = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_jpg
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_jpg
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_jpg
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_jpg
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_jpg
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
    tf_jpg
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::JPEG]),
        )
        .unwrap();
    // Write dummy strip so read_rgba_image_oriented invokes prepare_rgba_codec_options before failing decode.
    tf_jpg
        .write_raw_strip(0, &[0xFF, 0xD8, 0xFF, 0xD9])
        .unwrap();
    let err = tf_jpg.read_rgba_image(true).unwrap_err();
    assert!(matches!(
        err,
        TiffError::CodecError(_) | TiffError::InvalidParameter(_)
    ));

    // 3. Partial strile read with FillOrder::Lsb2Msb (hits reverse_bits_with_level in partial path)
    //    and FaultyIo read failure during partial read.
    let mut tf_lsb = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_lsb
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_lsb
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf_lsb
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_lsb
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_lsb
        .set_field(
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
        )
        .unwrap();
    tf_lsb
        .write_encoded_strip(0, &[1, 2, 3, 4, 5, 6, 7, 8])
        .unwrap();
    let lsb_bytes = tf_lsb.close().unwrap().into_inner().into_vec();
    let mut tf_lsb_r = TiffFile::open(
        FaultyIo::new(MemIo::read_only(lsb_bytes.clone())).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    let mut partial = [0u8; 3];
    assert_eq!(tf_lsb_r.read_encoded_strip(0, &mut partial).unwrap(), 3);
    assert_eq!(partial, [1, 2, 3]);

    // FaultyIo read failure in partial non-mmap strile read: count open ops, then fail next op.
    let probe = FaultyIo::new(MemIo::read_only(lsb_bytes.clone()));
    let tf_probe = TiffFile::open(probe, "rm").unwrap();
    let open_ops = tf_probe.io().stats().read_calls;
    let faulty =
        FaultyIo::new(MemIo::read_only(lsb_bytes)).with_read_op_fault(FaultTrigger::AtOp(open_ops));
    let mut tf_fault = TiffFile::open(faulty, "rm").unwrap();
    let mut p_err = [0u8; 3];
    assert!(matches!(
        tf_fault.read_encoded_strip(0, &mut p_err),
        Err(TiffError::Io(_))
    ));

    // 4. read_from_user_buffer with OJPEG (hits prepare_ojpeg_from_file in decode_prepared_raw_slice).
    let mut tf_oj = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_oj
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_oj
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_oj
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_oj
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_oj
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
        .unwrap();
    tf_oj
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::OJPEG]),
        )
        .unwrap();
    let mut oj_out = vec![0u8; 192];
    let _ = tf_oj
        .read_from_user_buffer(0, &[0xFF, 0xD8, 0xFF, 0xD9], &mut oj_out)
        .unwrap_err();

    // 5. decode_with_slice_fallback Err->Ok(slice_len) path + compute_pred_rows (3D tile + Horizontal predictor).
    struct SliceOnlyCodec;
    impl Codec for SliceOnlyCodec {
        fn name(&self) -> &str {
            "slice-only"
        }
        fn scheme(&self) -> u16 {
            59_998
        }
        fn supports_predictor(&self) -> bool {
            true
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize> {
            if output.len() != 256 {
                return Err(TiffError::CodecError(String::from(
                    "need exact single-slice buffer",
                )));
            }
            output.copy_from_slice(&input[..256]);
            Ok(256)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut Vec<u8>,
        ) -> Result<()> {
            output.extend_from_slice(input);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for SliceOnlyCodec {}

    let mut tf_3d = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_3d.register_raster_codec(59_998, "slice-only", || Box::new(SliceOnlyCodec));
    tf_3d
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_3d
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_3d
        .set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_3d
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_3d
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_3d
        .set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_3d
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_3d
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_3d
        .set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        )
        .unwrap();
    tf_3d
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_998]))
        .unwrap();
    let one_slice = vec![1u8; 256];
    tf_3d.write_raw_tile(0, &one_slice).unwrap();
    let mut tile_out = vec![0u8; 512];
    assert_eq!(tf_3d.read_encoded_tile(0, &mut tile_out).unwrap(), 256);

    // 6. compute_pred_rows non-multiple error via subsampled YCbCr + Horizontal predictor,
    //    and f64_to_f32_array None via malformed WhitePoint on disk.
    let mut tf_yp = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_yp
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_yp
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_yp
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_yp
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_yp
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
    tf_yp
        .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![4, 2]))
        .unwrap();
    tf_yp
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf_yp
        .set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        )
        .unwrap();
    let block_bytes = tf_yp.vstrip_size(2).unwrap();
    assert!(matches!(
        tf_yp.write_encoded_strip(0, &vec![0u8; block_bytes]),
        Err(TiffError::InvalidParameter(_))
    ));

    let mut ifd_wp = libtiff_core::IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    ifd_wp.create_directory().unwrap();
    ifd_wp
        .set_tag(
            tag_ids::IMAGEWIDTH as u16,
            libtiff_core::IfdTagValue::Long(vec![1]),
        )
        .unwrap();
    ifd_wp
        .set_tag(
            tag_ids::IMAGELENGTH as u16,
            libtiff_core::IfdTagValue::Long(vec![1]),
        )
        .unwrap();
    ifd_wp
        .set_tag(
            tag_ids::WHITEPOINT as u16,
            libtiff_core::IfdTagValue::Rational(vec![(1, 3)]),
        )
        .unwrap();
    ifd_wp
        .set_tag(
            tag_ids::YCBCRCOEFFICIENTS as u16,
            libtiff_core::IfdTagValue::Rational(vec![(1, 3), (1, 3)]),
        )
        .unwrap();
    ifd_wp
        .set_tag(
            tag_ids::REFERENCEBLACKWHITE as u16,
            libtiff_core::IfdTagValue::Rational(vec![(0, 1), (255, 1)]),
        )
        .unwrap();
    ifd_wp
        .set_tag(
            tag_ids::STRIPOFFSETS as u16,
            libtiff_core::IfdTagValue::Long(vec![8]),
        )
        .unwrap();
    ifd_wp
        .set_tag(
            tag_ids::STRIPBYTECOUNTS as u16,
            libtiff_core::IfdTagValue::Long(vec![1]),
        )
        .unwrap();
    ifd_wp.checkpoint_directory().unwrap();
    ifd_wp.flush().unwrap();
    let tf_wp = TiffFile::open(
        FaultyIo::new(MemIo::read_only(ifd_wp.into_io().into_vec()))
            .with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert!(tf_wp.rgba_header().white_point.is_none());
}

#[test]
fn raster_io_budget_flush_and_error_paths() {
    // 1. RasterSource::read_decoded_tile + read_decoded_tile_into error paths.
    let mut tf_t = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    let tile_in = vec![0x77u8; 256];
    tf_t.write_encoded_tile(0, &tile_in).unwrap();
    let got_tile = RasterSource::read_decoded_tile(&mut tf_t, 0).unwrap();
    assert_eq!(got_tile, tile_in);
    assert!(matches!(
        RasterSource::read_decoded_tile(&mut tf_t, 99),
        Err(TiffError::OutOfBounds(_))
    ));

    // 2. Partial read decode errors (zero-copy and rm) + non-FP validate_decoded_len error.
    let mut tf_bad_def = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_bad_def
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_bad_def
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_bad_def
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_bad_def
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_bad_def
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf_bad_def
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();
    let mut enc = libtiff_core::DeflateCodec::adobe_deflate();
    let p = CodecParams {
        compression: compression::ADOBE_DEFLATE,
        image_width: 4,
        image_length: 2,
        rows_per_strip: 2,
        tile_width: 0,
        tile_length: 0,
        is_tiled: false,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        planar_config: PlanarConfig::Contig,
        fill_order: FillOrder::Msb2Lsb,
        byte_order: ByteOrder::Little,
        photometric: Photometric::MinIsBlack,
        sample_format: SampleFormat::Uint,
        predictor: PredictorKind::None,
        row_bytes: 4,
        open_options: OpenOptions::default(),
        alloc_tracker: None,
    };
    enc.setup_encode(&p).unwrap();
    let mut short_z = Vec::new();
    enc.encode_strip_or_tile(&p, &[1, 2, 3, 4], &mut short_z)
        .unwrap();
    tf_bad_def.write_raw_strip(0, &short_z).unwrap();
    let bad_bytes = tf_bad_def.close().unwrap().into_inner().into_vec();

    let mut tf_b1 = TiffFile::open(
        FaultyIo::new(MemIo::read_only(bad_bytes.clone())).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert!(matches!(
        tf_b1.read_encoded_strip(0, &mut [0u8; 3]),
        Err(TiffError::CodecError(_))
    ));
    let mut tf_b2 = TiffFile::open(
        FaultyIo::new(MemIo::read_only(bad_bytes)).with_mapped_slice_enabled(true),
        "rm",
    )
    .unwrap();
    assert!(matches!(
        tf_b2.read_encoded_strip(0, &mut [0u8; 3]),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        tf_b2.read_from_user_buffer(0, &short_z, &mut [0u8; 3]),
        Err(TiffError::CodecError(_))
    ));

    // 3. OJPEG prepare_ojpeg_from_file error in both decode_strile_from_disk & decode_prepared_raw_slice.
    let mut tf_oj_err = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_oj_err
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_oj_err
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf_oj_err
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_oj_err
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_oj_err
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
        .unwrap();
    tf_oj_err
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::OJPEG]),
        )
        .unwrap();
    tf_oj_err
        .set_field(tag_ids::JPEGIFOFFSET, TagValue::Longs(vec![50_000]))
        .unwrap();
    tf_oj_err
        .set_field(tag_ids::JPEGIFBYTECOUNT, TagValue::Longs(vec![16]))
        .unwrap();
    tf_oj_err
        .write_raw_strip(0, &[0xFF, 0xD8, 0xFF, 0xD9])
        .unwrap();
    assert!(matches!(
        tf_oj_err.read_from_user_buffer(0, &[0xFF, 0xD8], &mut [0u8; 192]),
        Err(TiffError::Io(_))
    ));
    assert!(matches!(
        tf_oj_err.read_encoded_strip(0, &mut [0u8; 192]),
        Err(TiffError::Io(_))
    ));

    // 4. Dirty scanline buffer + FaultyIo write fault -> checkpoint_if_dirty / flush_data errors.
    let mut tf_f = TiffFile::create(
        FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::FromOp(1)),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf_f.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
    assert!(tf_f.read_sub_ifd(0).is_err());
    assert!(tf_f.read_exif_directory().is_err());
    assert!(tf_f.read_gps_directory().is_err());
    assert!(tf_f.read_interoperability_directory().is_err());
    assert!(tf_f.read_encoded_strip(0, &mut [0u8; 8]).is_err());
    assert!(tf_f.read_raw_strip(0, &mut [0u8; 8]).is_err());
    assert!(tf_f.write_raw_strip(0, &[1, 2]).is_err());
    assert!(RasterSource::read_decoded_strip(&mut tf_f, 0).is_err());

    // 5. AllocTracker budget exhaustion paths across write/read/scanline/user-buffer.
    let tight = OpenOptions {
        max_single_mem_alloc: Some(16),
        ..OpenOptions::default()
    };
    let mut tf_tight = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        tight,
    )
    .unwrap();
    tf_tight
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
        .unwrap();
    tf_tight
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![32]))
        .unwrap();
    tf_tight
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_tight
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_tight
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(matches!(
        tf_tight.defer_strile_array_writing(),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_tight.write_scanline(&[0u8; 32], 0, 0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_tight.read_from_user_buffer(0, &[0u8; 8], &mut [0u8; 8]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        RasterSource::read_decoded_strip(&mut tf_tight, 0),
        Err(TiffError::OutOfBounds(_) | TiffError::AllocationLimitExceeded { .. })
    ));

    let mut tf_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
        .unwrap();
    tf_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    tf_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_w.set_field(
        tag_ids::SAMPLEFORMAT,
        TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
    )
    .unwrap();
    tf_w.set_field(
        tag_ids::PREDICTOR,
        TagValue::Shorts(vec![PredictorKind::FloatingPoint as u16]),
    )
    .unwrap();
    tf_w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf_w.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
    )
    .unwrap();
    tf_w.write_encoded_strip(0, &[0u8; 2048]).unwrap();
    let fp_bytes = tf_w.close().unwrap().into_inner().into_vec();

    let mut tf_r_tiny = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(fp_bytes)).with_mapped_slice_enabled(true),
        "rm",
        OpenOptions {
            max_single_mem_alloc: Some(1024),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        tf_r_tiny.read_encoded_strip(0, &mut [0u8; 16]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_r_tiny.read_scanline(&mut [0u8; 512], 0, 0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        RasterSource::read_decoded_strip(&mut tf_r_tiny, 0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_r_tiny.read_from_user_buffer(0, &[0u8; 8], &mut [0u8; 2048]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // CompressionBomb on read_scanline & FaultyIo len failure on read_decoded_strip.
    let mut tf_bomb_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_bomb_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
        .unwrap();
    tf_bomb_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_bomb_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_bomb_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_bomb_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf_bomb_w
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();
    tf_bomb_w.write_encoded_strip(0, &[0u8; 256]).unwrap();
    let bomb_bytes = tf_bomb_w.close().unwrap().into_inner().into_vec();

    let mut tf_bomb = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(bomb_bytes.clone())).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            max_compression_ratio: Some(1.5),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        tf_bomb.read_scanline(&mut [0u8; 64], 0, 0),
        Err(TiffError::CompressionBomb { .. })
    ));

    let probe_b = FaultyIo::new(MemIo::from_vec(bomb_bytes.clone()));
    let tf_pb = TiffFile::open(probe_b, "r+").unwrap();
    let len_ops = tf_pb.io().stats().len_calls;
    let faulty_len =
        FaultyIo::new(MemIo::from_vec(bomb_bytes)).with_len_op_fault(FaultTrigger::AtOp(len_ops));
    let mut tf_fl = TiffFile::open(faulty_len, "r+").unwrap();
    assert!(matches!(
        RasterSource::read_decoded_strip(&mut tf_fl, 0),
        Err(TiffError::Io(_))
    ));

    // write_scanline separate-plane out-of-range sample error.
    let mut tf_sep = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_sep
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_sep
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_sep
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_sep
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_sep
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
    assert!(matches!(
        tf_sep.write_scanline(&[0u8; 4], 0, 5),
        Err(TiffError::OutOfBounds(_))
    ));

    // 6. OddRowBytesCodec: non-fax post_decode_tags + swab_tiff_samples odd byte length error.
    struct OddRowBytesCodec;
    impl Codec for OddRowBytesCodec {
        fn name(&self) -> &str {
            "odd-rb"
        }
        fn scheme(&self) -> u16 {
            59_997
        }
        fn supports_predictor(&self) -> bool {
            true
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize> {
            let n = input.len().min(output.len());
            output[..n].copy_from_slice(&input[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut Vec<u8>,
        ) -> Result<()> {
            output.extend_from_slice(input);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for OddRowBytesCodec {
        fn effective_user_row_bytes(&self, _layout: &StrileLayout) -> Option<Result<u64>> {
            Some(Ok(37))
        }
        fn take_post_decode_tags(&mut self) -> Vec<(u32, TagValue)> {
            vec![(
                tag_ids::IMAGEDESCRIPTION,
                TagValue::Ascii(String::from("post-tag")),
            )]
        }
    }
    let mut tf_odd = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_be(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_odd.register_raster_codec(59_997, "odd-rb", || Box::new(OddRowBytesCodec));
    tf_odd
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_odd
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf_odd
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    tf_odd
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_odd
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    tf_odd
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_997]))
        .unwrap();
    assert_eq!(tf_odd.strip_size().unwrap(), 37);
    // 16-bit BigEndian swaps floor(37/2)=18 shorts cleanly without rejecting odd byte len.
    assert_eq!(tf_odd.write_encoded_strip(0, &[0u8; 37]), Ok(37));
    tf_odd.write_raw_strip(0, &[0u8; 37]).unwrap();
    assert_eq!(tf_odd.read_encoded_strip(0, &mut [0u8; 37]), Ok(37));
    assert_eq!(
        tf_odd.get_field(tag_ids::IMAGEDESCRIPTION).as_deref(),
        Some(&TagValue::Ascii(String::from("post-tag")))
    );

    // 7. YCbCr [4,4] compute_pred_rows error (18 % 4 != 0) on encode & decode via pass-through codec 59_996.
    struct PassPredCodec;
    impl Codec for PassPredCodec {
        fn name(&self) -> &str {
            "pass-pred"
        }
        fn scheme(&self) -> u16 {
            59_996
        }
        fn supports_predictor(&self) -> bool {
            true
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize> {
            let n = input.len().min(output.len());
            output[..n].copy_from_slice(&input[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut Vec<u8>,
        ) -> Result<()> {
            output.extend_from_slice(input);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for PassPredCodec {}

    let mut tf_y = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_y.register_raster_codec(59_996, "pass-pred", || Box::new(PassPredCodec));
    tf_y.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_y.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_y.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_y.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_y.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    tf_y.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![4, 4]))
        .unwrap();
    tf_y.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf_y.set_field(
        tag_ids::PREDICTOR,
        TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
    )
    .unwrap();
    tf_y.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_996]))
        .unwrap();
    let ssz = tf_y.strip_size().unwrap();
    let payload = vec![0u8; ssz];
    assert!(tf_y.write_encoded_strip(0, &payload).is_err());
    tf_y.write_raw_strip(0, &payload).unwrap();
    let mut out = vec![0u8; ssz];
    assert!(tf_y.read_encoded_strip(0, &mut out).is_err());

    // FloatingPoint predictor with 8-bit sample depth fails decode_stream_to_host_strip & encode_strip_host_to_stream.
    let mut tf_fp8 = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_fp8.register_raster_codec(59_996, "pass-pred", || Box::new(PassPredCodec));
    tf_fp8
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_fp8
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf_fp8
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_fp8
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_fp8
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    tf_fp8
        .set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::FloatingPoint as u16]),
        )
        .unwrap();
    tf_fp8
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_996]))
        .unwrap();
    assert!(tf_fp8.write_encoded_strip(0, &[0u8; 4]).is_err());
    tf_fp8.write_raw_strip(0, &[0u8; 4]).unwrap();
    assert!(tf_fp8.read_encoded_strip(0, &mut [0u8; 4]).is_err());
}

#[test]
fn raster_io_overflow_budget_and_edge_branches() {
    // 1. BigTIFF Long8 offset + bytecount overflow across read_raw_strip / read_encoded_strip /
    //    read_decoded_strip / read_scanline.
    let mut big = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    big.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    big.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    big.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    big.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    big.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    big.write_encoded_strip(0, &[1u8, 2, 3, 4]).unwrap();
    let mut big_bytes = big.close().unwrap().into_inner().into_vec();

    // Patch BigTIFF IFD entry for STRIPOFFSETS (0x0111, LONG8=16, count=1) to u64::MAX - 2
    // and STRIPBYTECOUNTS (0x0117, LONG8=16, count=1) to 8.
    let off_hdr = [0x11, 0x01, 0x10, 0x00, 1, 0, 0, 0, 0, 0, 0, 0];
    let bc_hdr = [0x17, 0x01, 0x10, 0x00, 1, 0, 0, 0, 0, 0, 0, 0];
    let off_pos = big_bytes
        .windows(off_hdr.len())
        .position(|w| w == off_hdr)
        .expect("BigTIFF StripOffsets entry");
    big_bytes[off_pos + 12..off_pos + 20].copy_from_slice(&(u64::MAX - 2).to_le_bytes());
    let bc_pos = big_bytes
        .windows(bc_hdr.len())
        .position(|w| w == bc_hdr)
        .expect("BigTIFF StripByteCounts entry");
    big_bytes[bc_pos + 12..bc_pos + 20].copy_from_slice(&8u64.to_le_bytes());

    let mut tf_ov = TiffFile::open(
        FaultyIo::new(MemIo::read_only(big_bytes)).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert!(tf_ov.read_raw_strip(0, &mut [0u8; 4]).is_err());
    assert!(tf_ov.read_encoded_strip(0, &mut [0u8; 4]).is_err());
    assert!(RasterSource::read_decoded_strip(&mut tf_ov, 0).is_err());
    assert!(tf_ov.read_scanline(&mut [0u8; 4], 0, 0).is_err());

    // 2. Unsupported compression codec error on active_codec_handles_fill_order in read_encoded_strip
    //    and read_from_user_buffer.
    let mut uc = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    uc.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    uc.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    uc.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    uc.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    uc.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    uc.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::LZW]),
    )
    .unwrap();
    uc.write_encoded_strip(0, &[1u8, 2, 3, 4]).unwrap();
    let mut uc_bytes = uc.close().unwrap().into_inner().into_vec();
    let comp_hdr = [0x03, 0x01, 0x03, 0x00, 1, 0, 0, 0, 5, 0, 0, 0];
    let comp_pos = uc_bytes
        .windows(comp_hdr.len())
        .position(|w| w == comp_hdr)
        .expect("Compression=5 entry");
    uc_bytes[comp_pos + 8..comp_pos + 10].copy_from_slice(&55_555u16.to_le_bytes());

    let mut tf_uc = TiffFile::open(
        FaultyIo::new(MemIo::read_only(uc_bytes)).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert!(tf_uc.read_encoded_strip(0, &mut [0u8; 4]).is_err());
    assert!(
        tf_uc
            .read_from_user_buffer(0, &[0u8; 4], &mut [0u8; 4])
            .is_err()
    );

    // 3. YCbCr [2,2] write_scanline + flush_data + Lsb2Msb read_from_user_buffer budget limit.
    let mut tf_ycbcr = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_ycbcr
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_ycbcr
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_ycbcr
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_ycbcr
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_ycbcr
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
    tf_ycbcr
        .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    tf_ycbcr
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    let y_rb = tf_ycbcr.scanline_size().unwrap();
    tf_ycbcr.write_scanline(&vec![0x80u8; y_rb], 0, 0).unwrap();
    tf_ycbcr.flush_data().unwrap();
    // Lsb2Msb read_from_user_buffer: expected=512 fits max_single=600, raw in_buf=1024 hits L2362.
    let mut lsb_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    lsb_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![512]))
        .unwrap();
    lsb_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    lsb_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    lsb_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    lsb_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    lsb_w
        .set_field(
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
        )
        .unwrap();
    lsb_w.write_encoded_strip(0, &[0u8; 512]).unwrap();
    let lsb_bytes = lsb_w.close().unwrap().into_inner().into_vec();
    let mut tf_lsb_lim = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(lsb_bytes)).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            max_single_mem_alloc: Some(800),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(
        tf_lsb_lim
            .read_from_user_buffer(0, &[0u8; 1024], &mut [0u8; 512])
            .is_err()
    );

    // 4. Planar Separate strile count u32 overflow checks in write_directory, write_check,
    //    validate_strile_range, read_tile, write_tile.
    let mut tf_sep_ov = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_sep_ov
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf_sep_ov
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![u32::MAX]))
        .unwrap();
    tf_sep_ov
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_sep_ov
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
        .unwrap();
    tf_sep_ov
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    tf_sep_ov
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
    assert!(tf_sep_ov.write_encoded_strip(0, &[0u8; 1]).is_err());
    assert!(tf_sep_ov.read_encoded_strip(0, &mut [0u8; 1]).is_err());
    assert!(tf_sep_ov.defer_strile_array_writing().is_err());

    let mut tf_tile_ov = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_tile_ov
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![u32::MAX]))
        .unwrap();
    tf_tile_ov
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![u32::MAX]))
        .unwrap();
    tf_tile_ov
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_tile_ov
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_tile_ov
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_tile_ov
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
        .unwrap();
    tf_tile_ov
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
    assert!(tf_tile_ov.write_tile(&[0u8; 256], 0, 0, 0, 0).is_err());
    assert!(tf_tile_ov.read_tile(&mut [0u8; 256], 0, 0, 0, 0).is_err());

    // 5. write_scanline auto-grow overflow, committed_strips budget, strip_buf grow budget,
    //    and encode_strile_into_scratch pred_scratch budget.
    let mut tf_ag = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(128),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    tf_ag
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_ag
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_ag
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_ag
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(tf_ag.write_scanline(&[0u8; 4], u32::MAX, 0).is_err());
    // Before arrays are allocated, row=200 exceeds max_single_mem_alloc=128 on committed_strips (201 > 128).
    assert!(tf_ag.write_scanline(&[0u8; 4], 200, 0).is_err());
    // After row=0 allocates arrays, row=200 exceeds max_single_mem_alloc=128 on staged_layout.arrays.grow_strips.
    tf_ag.write_scanline(&[0u8; 4], 0, 0).unwrap();
    assert!(tf_ag.write_scanline(&[0u8; 4], 200, 0).is_err());

    let mut tf_ag2 = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(300),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    tf_ag2
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_ag2
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_ag2
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_ag2
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![200]))
        .unwrap();
    tf_ag2.write_scanline(&[0u8; 4], 0, 0).unwrap();
    // Initial auto-grow strip_buf is 64*4=256 <= 300; growing to row 100 needs 101*4=404 > 300.
    assert!(tf_ag2.write_scanline(&[0u8; 4], 100, 0).is_err());

    let mut tf_pred_bud = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(128),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    tf_pred_bud
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
        .unwrap();
    tf_pred_bud
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_pred_bud
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_pred_bud
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_pred_bud
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    tf_pred_bud
        .set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        )
        .unwrap();
    assert!(tf_pred_bud.write_encoded_strip(0, &[0u8; 256]).is_err());

    // 6. BigEndian ComplexIeeeFp 64-bit roundtrip (exercises needs_sample_swab complex branch).
    let mut tf_cfp = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_be(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_cfp
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_cfp
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf_cfp
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![64]))
        .unwrap();
    tf_cfp
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_cfp
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::ComplexIeeeFp as u16]),
        )
        .unwrap();
    tf_cfp
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    let payload: Vec<u8> = (0u8..16).collect();
    tf_cfp.write_encoded_strip(0, &payload).unwrap();
    let mut got = [0u8; 16];
    tf_cfp.read_encoded_strip(0, &mut got).unwrap();
    assert_eq!(got.as_slice(), payload.as_slice());

    // 7. Partial read under tight max_single_mem_alloc to exercise prefix temp_out & read_raw_buf bounds,
    //    plus large-strip directory open under tiny max_single_mem_alloc (read_directory committed_strips limit).
    let mut tf_many = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_many
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_many
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![32]))
        .unwrap();
    tf_many
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_many
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_many
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    for s in 0..32u32 {
        tf_many.write_encoded_strip(s, &[s as u8; 4]).unwrap();
    }
    let many_bytes = tf_many.close().unwrap().into_inner().into_vec();
    assert!(
        TiffFile::open_with_options(
            FaultyIo::new(MemIo::read_only(many_bytes)).with_mapped_slice_enabled(true),
            "r",
            OpenOptions {
                max_single_mem_alloc: Some(16),
                ..OpenOptions::default()
            },
            libtiff_core::IfdReadOptions::default(),
        )
        .is_err()
    );

    // 8. Additional coverage for common.rs:498, predictor validation in rlib, ComplexInt 24-bit BE,
    //    FloatingPoint total memory limits (L2282, L2300, L2323), 12-bit decode_strip_host_inplace error (L2519),
    //    and BadUrb / MaxUrb custom codecs (L1373, L1723, L2129).
    let mut odd_io = MemIo::new();
    odd_io.write_at(0, &[0xAA]).unwrap();
    assert_eq!(odd_io.append_aligned(&[]).unwrap(), 2);
    assert_eq!(odd_io.len().unwrap(), 2);

    // PredictorSpec::validate, check_row_buffers, and subbyte error branches exercised on rlib.
    assert!(
        PredictorSpec::new(
            PredictorKind::None,
            8,
            0,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            ByteOrder::Little,
        )
        .validate()
        .is_err()
    );
    assert!(
        PredictorSpec::new(
            PredictorKind::None,
            65,
            1,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            ByteOrder::Little,
        )
        .validate()
        .is_err()
    );
    assert!(
        PredictorSpec::new(
            PredictorKind::None,
            129,
            1,
            PlanarConfig::Contig,
            SampleFormat::ComplexInt,
            ByteOrder::Little,
        )
        .validate()
        .is_err()
    );
    assert!(
        PredictorSpec::new(
            PredictorKind::FloatingPoint,
            32,
            1,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            ByteOrder::Little,
        )
        .validate()
        .is_err()
    );
    assert!(
        PredictorSpec::new(
            PredictorKind::FloatingPoint,
            8,
            1,
            PlanarConfig::Contig,
            SampleFormat::IeeeFp,
            ByteOrder::Little,
        )
        .validate()
        .is_err()
    );
    assert!(
        PredictorSpec::new(
            PredictorKind::Horizontal,
            12,
            1,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            ByteOrder::Little,
        )
        .validate()
        .is_err()
    );
    let mut bad_sub = [0u8; 2];
    assert!(encode_horizontal_subbyte(&mut bad_sub, 8, 4, 1).is_err());
    assert!(decode_horizontal_subbyte(&mut bad_sub, 4, 4, 0).is_err());
    assert!(encode_horizontal_subbyte(&mut bad_sub, 4, 8, 1).is_err());
    assert!(
        encode_row_host_to_stream(
            &[0u8; 3],
            &mut [0u8; 3],
            PredictorSpec::new(
                PredictorKind::Horizontal,
                16,
                1,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Little,
            ),
            SimdLevel::Scalar,
        )
        .is_err()
    );

    // BigEndian ComplexInt 24-bit exercises false branch of complex component width check in needs_sample_swab.
    let mut tf_c24 = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_be(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_c24
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_c24
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf_c24
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![24]))
        .unwrap();
    tf_c24
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_c24
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
    tf_c24
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    tf_c24.write_encoded_strip(0, &[0x11u8; 6]).unwrap();
    let mut out24 = [0u8; 6];
    tf_c24.read_encoded_strip(0, &mut out24).unwrap();
    assert_eq!(out24, [0x11u8; 6]);

    // 12-bit Horizontal predictor triggers decode_strip_host_inplace error inside decode_prepared_raw_slice_disjoint (L2519).
    struct SimplePredPassCodec {
        scheme_id: u16,
    }
    impl SimplePredPassCodec {
        fn new(scheme_id: u16) -> Self {
            Self { scheme_id }
        }
    }
    impl Codec for SimplePredPassCodec {
        fn name(&self) -> &str {
            "simple-pred"
        }
        fn scheme(&self) -> u16 {
            self.scheme_id
        }
        fn supports_predictor(&self) -> bool {
            true
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize> {
            let n = input.len().min(output.len());
            output[..n].copy_from_slice(&input[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut Vec<u8>,
        ) -> Result<()> {
            output.extend_from_slice(input);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for SimplePredPassCodec {
        fn effective_user_row_bytes(&self, _layout: &StrileLayout) -> Option<Result<u64>> {
            match self.scheme_id {
                59_995 => Some(Err(TiffError::InvalidParameter(String::from("bad urb")))),
                59_994 => Some(Ok(u64::MAX)),
                _ => None,
            }
        }
    }

    let mut tf_p12 = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_p12.register_raster_codec(59_993, "simple-pred", || {
        Box::new(SimplePredPassCodec::new(59_993))
    });
    tf_p12
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_p12
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf_p12
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![12]))
        .unwrap();
    tf_p12
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_p12
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    tf_p12
        .set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        )
        .unwrap();
    tf_p12
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_993]))
        .unwrap();
    tf_p12.write_raw_strip(0, &[0u8; 6]).unwrap();
    assert!(tf_p12.read_encoded_strip(0, &mut [0u8; 6]).is_err());

    // BadUrbCodec (effective_user_row_bytes Err) & MaxUrbCodec (L2129 in 3D tile) + tile_row_size on empty tile layout.
    let empty_layout = StrileLayout::default();
    assert_eq!(empty_layout.tile_row_size().unwrap(), 0);

    let mut tf_bad_urb = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_bad_urb.register_raster_codec(59_995, "bad-urb", || {
        Box::new(SimplePredPassCodec::new(59_995))
    });
    tf_bad_urb
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_bad_urb
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_bad_urb
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_bad_urb
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_bad_urb
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
    tf_bad_urb
        .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    tf_bad_urb
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf_bad_urb
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_995]))
        .unwrap();
    assert!(tf_bad_urb.write_encoded_strip(0, &[0u8; 24]).is_err());
    assert!(tf_bad_urb.write_scanline(&[0u8; 12], 0, 0).is_err());

    let mut tf_max_urb = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_max_urb.register_raster_codec(59_994, "max-urb", || {
        Box::new(SimplePredPassCodec::new(59_994))
    });
    tf_max_urb
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_max_urb
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_994]))
        .unwrap();
    assert!(
        tf_max_urb
            .read_from_user_buffer(0, &[0u8; 4], &mut [0u8; 4])
            .is_err()
    );
}

#[test]
fn raster_io_memio_complete_branches() {
    // 1. Partial read on MemIo in "rm" mode with Lsb2Msb + cumulative budget limits
    //    (covers decode_strile_from_disk L2222, L2287, L2305, L2325..2345 on MemIo rlib).
    let mut lsb_rm_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    lsb_rm_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    lsb_rm_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    lsb_rm_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    lsb_rm_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    lsb_rm_w
        .set_field(
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
        )
        .unwrap();
    lsb_rm_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    let payload: Vec<u8> = (0..16u8).map(u8::reverse_bits).collect();
    lsb_rm_w.write_raw_strip(0, &payload).unwrap();
    let lsb_rm_bytes = lsb_rm_w.close().unwrap().into_inner().into_vec();

    let mut lsb_rm_r = TiffFile::open(
        FaultyIo::new(MemIo::read_only(lsb_rm_bytes)).with_mapped_slice_enabled(true),
        "rm",
    )
    .unwrap();
    let mut part = [0u8; 4];
    assert_eq!(lsb_rm_r.read_encoded_strip(0, &mut part).unwrap(), 4);
    assert_eq!(part, [0, 1, 2, 3]);
    assert!(lsb_rm_r.flush_data().is_ok()); // read-only flush_data early Ok (L1366)
    assert!(!lsb_rm_r.unset_field(tag_ids::IMAGEDESCRIPTION)); // read-only unset_field false (L708)

    let mut fp_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    fp_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
        .unwrap();
    fp_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    fp_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    fp_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    fp_w.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![3]))
        .unwrap();
    fp_w.set_field(
        tag_ids::PREDICTOR,
        TagValue::Shorts(vec![PredictorKind::FloatingPoint as u16]),
    )
    .unwrap();
    fp_w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    fp_w.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
    )
    .unwrap();
    fp_w.write_encoded_strip(0, &[0u8; 2048]).unwrap();
    let fp_raw = fp_w.close().unwrap().into_inner().into_vec();
    let mut fp_r = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(fp_raw)).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            max_cumulated_mem_alloc: Some(1500),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(fp_r.read_encoded_strip(0, &mut [0u8; 2048]).is_err());
    assert!(
        fp_r.read_from_user_buffer(0, &[0u8; 32], &mut [0u8; 2048])
            .is_err()
    );

    let mut raw_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    raw_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
        .unwrap();
    raw_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    raw_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    raw_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    raw_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    raw_w.write_raw_strip(0, &[0u8; 1200]).unwrap();
    let raw_1200 = raw_w.close().unwrap().into_inner().into_vec();
    let mut raw_r_1100 = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(raw_1200.clone())).with_mapped_slice_enabled(true),
        "rm",
        OpenOptions {
            max_cumulated_mem_alloc: Some(1100),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    // Zero-alloc uncompressed direct read succeeds within `max_cumulated = 1100`, while
    // prefix read allocates `temp_out` (1024) + `raw_buf` (1200) -> AllocationLimitExceeded.
    assert_eq!(
        raw_r_1100.read_encoded_strip(0, &mut [0u8; 1024]).unwrap(),
        1024
    );
    assert!(raw_r_1100.read_encoded_strip(0, &mut [0u8; 16]).is_err());
    let mut raw_r_900 = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(raw_1200)).with_mapped_slice_enabled(true),
        "rm",
        OpenOptions {
            max_cumulated_mem_alloc: Some(980),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(raw_r_900.read_encoded_strip(0, &mut [0u8; 16]).is_err());

    // 2. get_field & unset_field all branches on MemIo (stripped & tiled, before & after writing).
    let mut gf = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(gf.get_field(tag_ids::STRIPOFFSETS).is_none());
    assert!(gf.get_field(tag_ids::PERSAMPLE).is_some());
    gf.set_field(
        tag_ids::IMAGEDESCRIPTION,
        TagValue::Ascii(String::from("temp")),
    )
    .unwrap();
    assert!(gf.unset_field(tag_ids::IMAGEDESCRIPTION));
    assert!(!gf.unset_field(tag_ids::IMAGEDESCRIPTION));
    gf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    gf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    gf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    gf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    gf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    gf.write_encoded_strip(0, &[1u8; 4]).unwrap();
    assert!(gf.get_field(tag_ids::STRIPOFFSETS).is_some());
    assert!(gf.get_field(tag_ids::STRIPBYTECOUNTS).is_some());
    assert!(gf.get_field(tag_ids::TILEOFFSETS).is_none());
    assert!(!gf.unset_field(tag_ids::IMAGEWIDTH)); // writing_started -> false
    // Dirty write_scanline followed by read_decoded_strip triggers flush_data() inside read_decoded_strile_budgeted (L2988)
    gf.write_scanline(&[2u8; 4], 1, 0).unwrap();
    assert_eq!(
        RasterSource::read_decoded_strip(&mut gf, 1).unwrap(),
        vec![2u8; 4]
    );
    assert!(RasterSource::read_decoded_strip(&mut gf, 99).is_err());

    // Backwards write_scanline into already committed strip (L1577) & write_encoded_strip length checks (L1716, L1744)
    assert!(gf.write_scanline(&[0u8; 4], 0, 0).is_err());
    assert!(gf.write_encoded_strip(0, &[]).is_err());
    assert!(gf.write_encoded_strip(0, &[0u8; 3]).is_err());

    let mut gf_t = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    gf_t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    gf_t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    gf_t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    gf_t.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    gf_t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    gf_t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    assert!(gf_t.write_scanline(&[0u8; 16], 0, 0).is_err()); // tiled write_scanline error (L1500)
    gf_t.write_encoded_tile(0, &[0u8; 256]).unwrap();
    assert!(gf_t.get_field(tag_ids::TILEOFFSETS).is_some());
    assert!(gf_t.get_field(tag_ids::TILEBYTECOUNTS).is_some());
    assert!(gf_t.get_field(tag_ids::STRIPOFFSETS).is_none());

    // 3. write_scanline width==0, unsupported codec, flush_data encode error, write_check strile mismatch.
    let mut ws_zero = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(ws_zero.write_scanline(&[0u8; 4], 0, 0).is_err()); // ImageWidth == 0 (L1495)
    ws_zero
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    ws_zero
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    ws_zero
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    ws_zero
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    ws_zero
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    ws_zero
        .set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        )
        .unwrap();
    // Buffered scanline fails flush_data() because COMPRESSION=NONE rejects Predictor=Horizontal (L1392, L2577).
    ws_zero.write_scanline(&[0u8; 4], 0, 0).unwrap();
    assert!(ws_zero.flush_data().is_err());

    // write_check strile length mismatch (L1288): open 1-strip file in "r+" and change IMAGELENGTH to 2.
    let mut wc_init = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    wc_init
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    wc_init
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    wc_init
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    wc_init
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    wc_init
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    wc_init.write_encoded_strip(0, &[0u8; 4]).unwrap();
    let wc_bytes = wc_init.close().unwrap().into_inner().into_vec();
    let mut wc_mm = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(wc_bytes)).with_mapped_slice_enabled(true),
        "r+",
    )
    .unwrap();
    wc_mm
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    assert!(wc_mm.write_encoded_strip(0, &[0u8; 4]).is_err());

    // 4. Custom FailDecodeCodec covering setup_decode/pre_decode/FloatingPoint decode errors (L2435, L2438, L2455..2457)
    //    + ComplexInt odd bps (L2534) + read_scanline truncated strip error (L1476) + read_decoded_strip range error (L2997).
    struct FailDecodeCodec(u8);
    impl Codec for FailDecodeCodec {
        fn name(&self) -> &str {
            "fail-dec"
        }
        fn scheme(&self) -> u16 {
            59_992
        }
        fn supports_predictor(&self) -> bool {
            true
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            if self.0 == 0 {
                Err(TiffError::CodecError(String::from("setup fail")))
            } else {
                Ok(())
            }
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            if self.0 == 1 {
                Err(TiffError::CodecError(String::from("pre fail")))
            } else {
                Ok(())
            }
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _input: &[u8],
            _output: &mut [u8],
        ) -> Result<usize> {
            Err(TiffError::CodecError(String::from("decode fail")))
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _input: &[u8],
            _output: &mut Vec<u8>,
        ) -> Result<()> {
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for FailDecodeCodec {}

    for mode in [0u8, 1, 2] {
        let mut fd = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fd.register_raster_codec(59_992, "fail-dec", move || Box::new(FailDecodeCodec(mode)));
        fd.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        fd.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        fd.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        fd.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        fd.set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
        )
        .unwrap();
        fd.set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::FloatingPoint as u16]),
        )
        .unwrap();
        fd.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        fd.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_992]))
            .unwrap();
        fd.write_raw_strip(0, &[0u8; 8]).unwrap();
        assert!(fd.read_encoded_strip(0, &mut [0u8; 8]).is_err());
    }

    // Odd-bit ComplexInt triggers L2534 on read_encoded_strip.
    let mut odd_c = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    odd_c
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    odd_c
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    odd_c
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![9]))
        .unwrap();
    odd_c
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    odd_c
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
    odd_c
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    odd_c.write_raw_strip(0, &[0u8; 9]).unwrap();
    assert!(odd_c.read_encoded_strip(0, &mut [0u8; 9]).is_err());

    // Truncated strip triggers L1476 in read_scanline and L2997 in read_decoded_strip.
    let mut trunc_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    trunc_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    trunc_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    trunc_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    trunc_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    trunc_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    trunc_w
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();
    trunc_w.write_raw_strip(0, &[0u8; 2]).unwrap();
    let mut trunc_bytes = trunc_w.close().unwrap().into_inner().into_vec();
    let mut trunc_r = TiffFile::open(
        FaultyIo::new(MemIo::read_only(trunc_bytes.clone())).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert!(trunc_r.read_scanline(&mut [0u8; 4], 0, 0).is_err());
    // Truncate stream length by 4 bytes so strile EOF range fails L2997 on read_decoded_strip.
    trunc_bytes.truncate(trunc_bytes.len() - 4);
    let mut eof_r = TiffFile::open(
        FaultyIo::new(MemIo::read_only(trunc_bytes)).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert!(RasterSource::read_decoded_strip(&mut eof_r, 0).is_err());

    // 5. JPEG + YCbCr + JPEGCOLORMODE_RGB on MemIo exercises sync_rgba_header is_jpeg_rgb (L2900..2909).
    let mut jpeg_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    jpeg_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    jpeg_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    jpeg_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    jpeg_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    jpeg_w
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
    jpeg_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
        .unwrap();
    jpeg_w
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::JPEG]),
        )
        .unwrap();
    jpeg_w.write_encoded_strip(0, &[128u8; 8 * 8 * 3]).unwrap();
    let jpeg_bytes = jpeg_w.close().unwrap().into_inner().into_vec();
    let mut jpeg_r = TiffFile::open(
        FaultyIo::new(MemIo::read_only(jpeg_bytes)).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    jpeg_r
        .set_field(tag_ids::JPEGCOLORMODE, TagValue::Longs(vec![1]))
        .unwrap();
    let _ = jpeg_r.get_field(tag_ids::JPEGTABLES);
    let rgba = jpeg_r.read_rgba_image(true).unwrap();
    assert_eq!(rgba.width, 8);
    assert_eq!(rgba.height, 8);

    // 6. Complete MemIo coverage for decode_strile_from_disk, write_scanline, write_check,
    //    read_scanline, set_field, write_encoded_strip, read_from_user_buffer, and read_decoded_strip.
    // 6a. Full read in "rm" mode with Lsb2Msb + empty buffer + out-of-range strip + EOF + single alloc + ratio.
    assert!(lsb_rm_r.read_encoded_strip(0, &mut []).is_err());
    assert!(lsb_rm_r.read_encoded_strip(9, &mut [0u8; 16]).is_err());
    let mut full_rm = [0u8; 16];
    assert_eq!(lsb_rm_r.read_encoded_strip(0, &mut full_rm).unwrap(), 16);
    assert_eq!(full_rm[..4], [0, 1, 2, 3]);
    assert!(lsb_rm_r.write_scanline(&[0u8; 16], 0, 0).is_err()); // read-only write_scanline
    assert!(lsb_rm_r.write_encoded_strip(0, &[0u8; 16]).is_err()); // read-only write_check
    assert!(lsb_rm_r.read_scanline(&mut [0u8; 4], 0, 0).is_err()); // short buf
    assert!(lsb_rm_r.read_scanline(&mut [0u8; 16], 99, 0).is_err()); // row out of bounds
    assert!(
        lsb_rm_r
            .read_from_user_buffer(0, &[0u8; 16], &mut [])
            .is_err()
    ); // empty user out_buf
    let mut user_part = [0u8; 4];
    assert_eq!(
        lsb_rm_r
            .read_from_user_buffer(
                0,
                &(0..16u8).map(u8::reverse_bits).collect::<Vec<_>>(),
                &mut user_part
            )
            .unwrap(),
        4
    );
    assert_eq!(user_part, [0, 1, 2, 3]);

    // 6b. write_scanline all error & auto-flush branches on MemIo.
    let mut ws_mem = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(128),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    ws_mem
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    ws_mem
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    ws_mem
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    ws_mem
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    ws_mem
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    assert!(ws_mem.write_scanline(&[0u8; 2], 0, 0).is_err()); // short write buf
    ws_mem.write_scanline(&[1u8; 4], 0, 0).unwrap();
    // Grow non-zero ImageLength > 0 (row=1 >= image_length=1) and trigger auto-flush when strip fills (2 rows).
    ws_mem.write_scanline(&[2u8; 4], 1, 0).unwrap();
    // Grow onto strip 1, then read_scanline on dirty write buffer + tiled error.
    ws_mem.write_scanline(&[3u8; 4], 2, 0).unwrap();
    let mut rs_back = [0u8; 4];
    assert_eq!(ws_mem.read_scanline(&mut rs_back, 0, 0).unwrap(), 4);
    assert_eq!(rs_back, [1u8; 4]);

    let mut ws_big = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(128),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    ws_big
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
        .unwrap();
    ws_big
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    ws_big
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    ws_big
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    ws_big
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(ws_big.write_scanline(&[0u8; 256], 0, 0).is_err()); // strip_buf exceeds 128

    // 6c. set_field errors & codec rollback + write_encoded_strip YCbCr partial mismatch + ComplexInt encode error + CompressionBomb read_decoded_strip.
    let mut sf_mem = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(
        sf_mem
            .set_field(tag_ids::STRIPOFFSETS, TagValue::Longs(vec![8]))
            .is_err()
    );
    assert!(
        sf_mem
            .set_field(tag_ids::JPEGCOLORMODE, TagValue::Ascii(String::from("bad")))
            .is_err()
    );
    sf_mem
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    sf_mem
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    sf_mem
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sf_mem
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    sf_mem
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::JPEG]),
        )
        .unwrap();
    sf_mem
        .set_field(tag_ids::JPEGQUALITY, TagValue::Longs(vec![75]))
        .unwrap();
    // Invalid JPEGQUALITY=500 triggers codec.set_option error and rollback to 75 (L624-629).
    assert!(
        sf_mem
            .set_field(tag_ids::JPEGQUALITY, TagValue::Longs(vec![500]))
            .is_err()
    );
    assert!(
        sf_mem
            .set_field(tag_ids::JPEGTABLES, TagValue::Bytes(vec![1, 2]))
            .is_err()
    );

    let mut yb_part = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    yb_part
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    yb_part
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    yb_part
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    yb_part
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    yb_part
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
    yb_part
        .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    yb_part
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    assert!(yb_part.write_encoded_strip(0, &[0u8; 5]).is_err());

    let mut odd_enc = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    odd_enc
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    odd_enc
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    odd_enc
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![9]))
        .unwrap();
    odd_enc
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    odd_enc
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
    odd_enc
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(odd_enc.write_encoded_strip(0, &[0u8; 9]).is_err());

    // CompressionBomb on read_decoded_strip (L3003) + read_scanline on tiled error + write_encoded_strip ImageWidth=0.
    let mut bomb_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    bomb_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
        .unwrap();
    bomb_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    bomb_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    bomb_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    bomb_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    bomb_w
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();
    bomb_w.write_encoded_strip(0, &[0u8; 1024]).unwrap();
    let bomb_b = bomb_w.close().unwrap().into_inner().into_vec();
    let mut bomb_r = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(bomb_b.clone())).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            max_compression_ratio: Some(1.5),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(RasterSource::read_decoded_strip(&mut bomb_r, 0).is_err());
    assert!(bomb_r.read_encoded_strip(0, &mut [0u8; 1024]).is_err());
    let mut single_r = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(bomb_b)).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            max_single_mem_alloc: Some(800),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(single_r.read_encoded_strip(0, &mut [0u8; 1024]).is_err());

    assert!(gf_t.read_scanline(&mut [0u8; 16], 0, 0).is_err());
    let mut empty_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(empty_w.write_encoded_strip(0, &[0u8; 1]).is_err());
}

#[test]
fn raster_io_rgba_and_remaining_memio_branches() {
    use libtiff_core::Orientation;

    // 1. sync_rgba_header all optional tag branches + rgba_header / rgba_image_ok / read_rgba_* on MemIo.
    let mut cm_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    cm_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    cm_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    cm_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    cm_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
        .unwrap();
    cm_w.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Palette as u16]),
    )
    .unwrap();
    cm_w.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![1]))
        .unwrap();
    cm_w.set_field(tag_ids::EXTRASAMPLES, TagValue::Bytes(vec![1]))
        .unwrap();
    cm_w.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1]))
        .unwrap();
    cm_w.set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 256 * 3]))
        .unwrap();
    cm_w.set_field(
        tag_ids::YCBCRCOEFFICIENTS,
        TagValue::Rationals(vec![
            Rational::new(299, 1000),
            Rational::new(587, 1000),
            Rational::new(114, 1000),
        ]),
    )
    .unwrap();
    cm_w.set_field(tag_ids::YCBCRPOSITIONING, TagValue::Shorts(vec![1]))
        .unwrap();
    cm_w.set_field(
        tag_ids::REFERENCEBLACKWHITE,
        TagValue::Rationals(vec![
            Rational::new(0, 1),
            Rational::new(255, 1),
            Rational::new(128, 1),
            Rational::new(255, 1),
            Rational::new(128, 1),
            Rational::new(255, 1),
        ]),
    )
    .unwrap();
    cm_w.set_field(
        tag_ids::WHITEPOINT,
        TagValue::Rationals(vec![Rational::new(3127, 10000), Rational::new(3290, 10000)]),
    )
    .unwrap();
    cm_w.set_field(
        tag_ids::DECODE,
        TagValue::SRationals(vec![
            libtiff_core::SRational::new(0, 1),
            libtiff_core::SRational::new(100, 1),
            libtiff_core::SRational::new(-128, 1),
            libtiff_core::SRational::new(127, 1),
            libtiff_core::SRational::new(-128, 1),
            libtiff_core::SRational::new(127, 1),
        ]),
    )
    .unwrap();
    // Leave ROWSPERSTRIP unset to exercise ROWSPERSTRIP_UNSET branch, then write single strip.
    cm_w.write_encoded_strip(0, &[0u8; 32]).unwrap();
    let cm_bytes = cm_w.close().unwrap().into_inner().into_vec();
    let mut cm_r = TiffFile::open(
        FaultyIo::new(MemIo::read_only(cm_bytes)).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert_eq!(cm_r.rgba_header().width, 4);
    cm_r.rgba_image_ok().unwrap();
    assert_eq!(
        cm_r.read_rgba_strip(0, Orientation::TopLeft, true)
            .unwrap()
            .width,
        4
    );

    // Tiled RGBA read_rgba_tile + unsupported read_rgba_* errors (24-bit Gray fails rgba_image_ok).
    let mut tiled_ok = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tiled_ok
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_ok
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_ok
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_ok
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_ok
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tiled_ok
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tiled_ok
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
    tiled_ok.write_encoded_tile(0, &[0u8; 256]).unwrap();
    let tiled_b = tiled_ok.close().unwrap().into_inner().into_vec();
    let mut tiled_r = TiffFile::open(
        FaultyIo::new(MemIo::read_only(tiled_b)).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert_eq!(
        tiled_r
            .read_rgba_tile(0, 0, Orientation::TopLeft, true)
            .unwrap()
            .width,
        16
    );
    assert!(
        tiled_r
            .read_rgba_strip(0, Orientation::TopLeft, true)
            .is_err()
    );

    let mut bad_rgba = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    bad_rgba
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    bad_rgba
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    bad_rgba
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![24]))
        .unwrap();
    bad_rgba
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    bad_rgba
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
    assert!(bad_rgba.rgba_image_ok().is_err());
    assert!(bad_rgba.read_rgba_image(true).is_err());
    assert!(
        bad_rgba
            .read_rgba_tile(0, 0, Orientation::TopLeft, true)
            .is_err()
    );

    // 2. All flush_data()? / checkpoint_if_dirty()? error propagations on MemIo via dirty ws_dirty.
    let make_dirty_fail = || {
        let mut f = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        )
        .unwrap();
        f.write_scanline(&[0u8; 4], 0, 0).unwrap();
        f
    };
    let mut df1 = make_dirty_fail();
    assert!(df1.write_scanline(&[0u8; 4], 2, 0).is_err()); // L1583 flush_data on strip switch
    let mut df2 = make_dirty_fail();
    assert!(df2.write_scanline(&[0u8; 4], 1, 0).is_err()); // L1633 flush_data on full strip
    let mut df3 = make_dirty_fail();
    assert!(df3.read_directory().is_err());
    assert!(df3.set_directory(0).is_err());
    assert!(df3.set_sub_directory(8).is_err());
    assert!(df3.read_sub_ifd(0).is_err());
    assert!(df3.read_exif_directory().is_err());
    assert!(df3.read_gps_directory().is_err());
    assert!(df3.read_interoperability_directory().is_err());
    assert!(df3.checkpoint_directory().is_err());
    assert!(df3.rewrite_directory().is_err());
    assert!(df3.write_directory().is_err());
    assert!(df3.read_buffer_setup(None).is_err());
    assert!(df3.write_buffer_setup(None).is_err());
    assert!(df3.read_encoded_strip(0, &mut [0u8; 8]).is_err());
    assert!(df3.read_raw_strip(0, &mut [0u8; 8]).is_err());
    assert!(df3.write_raw_strip(0, &[0u8; 8]).is_err());
    assert!(RasterSource::read_decoded_strip(&mut df3, 0).is_err());
    assert!(df3.read_scanline(&mut [0u8; 4], 0, 0).is_err());

    // 3. has_field, unlink_directory*, open_with_options short input, set_field rollback without prior value,
    //    NoEncodeCodec (L2557), 0-bytecount strile_loc (L2240), oversized STRIPBYTECOUNTS EOF (L2247, L2997),
    //    and max_single_mem_alloc < bc_u64 (L2251) + read_from_user_buffer CompressionBomb (L1877).
    let mut hf = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(!hf.has_field(tag_ids::STRIPOFFSETS));
    assert!(hf.unlink_directory(99).is_err());
    assert!(hf.unlink_directory_one_based(99).is_err());
    assert!(
        hf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![0]))
            .is_err()
    );
    hf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    hf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    hf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    hf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    hf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    hf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::JPEG]),
    )
    .unwrap();
    // Invalid JPEGQUALITY=500 with prev_tag_val=None hits L626-627 rollback.
    assert!(
        hf.set_field(tag_ids::JPEGQUALITY, TagValue::Longs(vec![500]))
            .is_err()
    );
    hf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    // Only write strip 1 so strip 0 has bytecount 0 -> strile_loc error (L2240).
    hf.write_encoded_strip(1, &[1u8; 4]).unwrap();
    assert!(hf.has_field(tag_ids::STRIPOFFSETS));
    assert!(!hf.has_field(tag_ids::TILEOFFSETS));
    assert!(hf.read_encoded_strip(0, &mut [0u8; 4]).is_err());

    assert!(
        TiffFile::open(
            FaultyIo::new(MemIo::read_only(vec![0u8; 4])).with_mapped_slice_enabled(true),
            "r"
        )
        .is_err()
    );

    // NoEncodeCodec triggers L2557.
    struct NoEncodeCodec;
    impl Codec for NoEncodeCodec {
        fn name(&self) -> &str {
            "no-enc"
        }
        fn scheme(&self) -> u16 {
            59_991
        }
        fn is_encode_supported(&self) -> bool {
            false
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut [u8],
        ) -> Result<usize> {
            Ok(0)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut Vec<u8>,
        ) -> Result<()> {
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for NoEncodeCodec {}
    let mut nec = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    nec.register_raster_codec(59_991, "no-enc", || Box::new(NoEncodeCodec));
    nec.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    nec.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    nec.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    nec.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    nec.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    nec.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![59_991]))
        .unwrap();
    assert!(nec.write_encoded_strip(0, &[0u8; 4]).is_err());

    // Oversized STRIPBYTECOUNTS EOF check (L2247, L2997) + bc > max_single (L2251) + read_from_user_buffer CompressionBomb (L1877).
    let mut eof_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    eof_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
        .unwrap();
    eof_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    eof_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    eof_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    eof_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    eof_w
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    eof_w.write_raw_strip(0, &[0u8; 1200]).unwrap();
    let eof_b = eof_w.close().unwrap().into_inner().into_vec();

    // bc=1200 > max_single=1100 triggers L2251 check_single(bc_u64)
    let mut bc_lim = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(eof_b.clone())).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            max_single_mem_alloc: Some(1100),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(bc_lim.read_encoded_strip(0, &mut [0u8; 1024]).is_err());
    assert!(bc_lim.read_raw_strip(0, &mut [0u8; 1200]).is_err());

    let mut ratio_lim = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(eof_b.clone())).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            max_compression_ratio: Some(2.0),
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(
        ratio_lim
            .read_from_user_buffer(0, &[0u8; 4], &mut [0u8; 1024])
            .is_err()
    );

    // Patch STRIPBYTECOUNTS (0x0117, LONG=4, count=1, val=1200) -> 999_999 to trigger EOF checks L2247 & L2997.
    let mut patched_eof = eof_b;
    let bc_pat = [0x17, 0x01, 0x04, 0x00, 1, 0, 0, 0, 0xB0, 0x04, 0x00, 0x00];
    let pos = patched_eof
        .windows(bc_pat.len())
        .position(|w| w == bc_pat)
        .expect("StripByteCounts=1200 entry");
    patched_eof[pos + 8..pos + 12].copy_from_slice(&999_999u32.to_le_bytes());
    let mut eof_chk = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(patched_eof)).with_mapped_slice_enabled(true),
        "r",
        OpenOptions {
            strip_chop: false,
            ..OpenOptions::default()
        },
        libtiff_core::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(eof_chk.read_encoded_strip(0, &mut [0u8; 1024]).is_err());
    assert!(RasterSource::read_decoded_strip(&mut eof_chk, 0).is_err());
}

#[test]
fn raster_io_faulty_io_complete_coverage() {
    use libtiff_core::{FieldDomain, codecs::sgilog::SgiLogDataFmt};

    // 1. TiffFile::create & open_with_options I/O fault paths (L204, L208, L244, L264).
    assert!(
        TiffFile::create(
            FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(0)),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .is_err()
    );
    assert!(
        TiffFile::open(
            FaultyIo::new(MemIo::read_only(vec![0u8; 16])).with_len_op_fault(FaultTrigger::AtOp(0)),
            "r",
        )
        .is_err()
    );

    // 2. Build a multi-feature file via FaultyIo<MemIo>: SubIFD, Exif, Gps, Interop + tiled + stripped.
    let mut builder = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    builder
        .create_custom_directory_in(FieldDomain::Exif)
        .unwrap();
    builder
        .set_field(33434, TagValue::Rationals(vec![Rational::new(1, 100)]))
        .unwrap();
    let exif_off = builder.write_custom_directory().unwrap();
    builder
        .create_custom_directory_in(FieldDomain::Gps)
        .unwrap();
    builder
        .set_field(1, TagValue::Ascii(String::from("N")))
        .unwrap();
    let gps_off = builder.write_custom_directory().unwrap();
    builder
        .create_custom_directory_in(FieldDomain::Interop)
        .unwrap();
    builder
        .set_field(1, TagValue::Ascii(String::from("R98")))
        .unwrap();
    let interop_off = builder.write_custom_directory().unwrap();
    builder
        .create_custom_directory_in(FieldDomain::Main)
        .unwrap();
    builder
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    builder
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    builder
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    builder
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    builder
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    let sub_off = builder.write_custom_directory().unwrap();

    builder
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    builder
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    builder
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    builder
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    builder
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    builder
        .set_field(
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
        )
        .unwrap();
    builder
        .set_field(tag_ids::SUBIFD, TagValue::Longs(vec![sub_off as u32]))
        .unwrap();
    builder
        .set_field(tag_ids::EXIFIFD, TagValue::Longs(vec![exif_off as u32]))
        .unwrap();
    builder
        .set_field(tag_ids::GPSIFD, TagValue::Longs(vec![gps_off as u32]))
        .unwrap();
    builder
        .set_field(
            tag_ids::INTEROPERABILITYIFD,
            TagValue::Longs(vec![interop_off as u32]),
        )
        .unwrap();
    let lsb_strip: Vec<u8> = (0..16u8).map(u8::reverse_bits).collect();
    builder.write_raw_strip(0, &lsb_strip).unwrap();
    builder.write_raw_strip(1, &lsb_strip).unwrap();
    builder.write_directory().unwrap();
    let multi_bytes = builder.close().unwrap().into_inner().into_vec();

    // read_sub_ifd, read_exif_directory, read_gps_directory, read_interoperability_directory clean & faulty.
    let mut nav =
        TiffFile::open(FaultyIo::new(MemIo::read_only(multi_bytes.clone())), "r").unwrap();
    assert!(nav.read_sub_ifd(0).unwrap());
    assert!(nav.set_directory(0).unwrap());
    assert!(nav.read_exif_directory().unwrap());
    assert!(nav.set_directory(0).unwrap());
    assert!(nav.read_gps_directory().unwrap());
    assert!(nav.set_directory(0).unwrap());
    assert!(nav.read_interoperability_directory().unwrap());
    assert!(nav.set_directory(0).unwrap());
    assert!(!nav.read_sub_ifd(99).unwrap());

    // Open with read fault right after header -> load_ifd failure (L264).
    assert!(
        TiffFile::open(
            FaultyIo::new(MemIo::read_only(multi_bytes.clone()))
                .with_read_op_fault(FaultTrigger::AtOp(1)),
            "r",
        )
        .is_err()
    );

    // 3. Exercise decode_strile_from_disk full & partial reads (mapped + unmapped), plus read_at & len faults.
    let mut fio_mapped = TiffFile::open(
        FaultyIo::new(MemIo::read_only(multi_bytes.clone())).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    let mut full = [0u8; 16];
    assert_eq!(fio_mapped.read_encoded_strip(0, &mut full).unwrap(), 16);
    assert_eq!(full[..4], [0, 1, 2, 3]);
    let mut part = [0u8; 4];
    assert_eq!(fio_mapped.read_encoded_strip(0, &mut part).unwrap(), 4);
    assert_eq!(part, [0, 1, 2, 3]);
    assert_eq!(fio_mapped.read_scanline(&mut full, 0, 0).unwrap(), 16);

    let mut fio_rm =
        TiffFile::open(FaultyIo::new(MemIo::read_only(multi_bytes.clone())), "rm").unwrap();
    assert_eq!(fio_rm.read_encoded_strip(0, &mut full).unwrap(), 16);
    assert_eq!(fio_rm.read_encoded_strip(1, &mut part).unwrap(), 4);
    assert_eq!(fio_rm.read_raw_strip(0, &mut part).unwrap(), 4);
    assert_eq!(
        RasterSource::read_decoded_strip(&mut fio_rm, 0)
            .unwrap()
            .len(),
        16
    );
    assert!(fio_rm.read_encoded_strip(0, &mut []).is_err());
    assert!(fio_rm.read_encoded_strip(9, &mut full).is_err());

    // FaultyIo read_at & len errors inside decode_strile_from_disk, read_scanline, read_raw_strile_bytes, read_decoded_strip.
    let probe = TiffFile::open(FaultyIo::new(MemIo::read_only(multi_bytes.clone())), "rm").unwrap();
    let r_base = probe.io().stats().read_calls;
    let probe_rw =
        TiffFile::open(FaultyIo::new(MemIo::from_vec(multi_bytes.clone())), "r+").unwrap();
    let l_base = probe_rw.io().stats().len_calls;

    // len fault on read_encoded_strip, read_raw_strip, read_scanline, read_decoded_strip ("r+" avoids cached_io_len).
    let mut fl_dec = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(multi_bytes.clone()))
            .with_len_op_fault(FaultTrigger::AtOp(l_base)),
        "r+",
    )
    .unwrap();
    assert!(fl_dec.read_encoded_strip(0, &mut full).is_err());
    let mut fl_raw = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(multi_bytes.clone()))
            .with_len_op_fault(FaultTrigger::AtOp(l_base)),
        "r+",
    )
    .unwrap();
    assert!(fl_raw.read_raw_strip(0, &mut full).is_err());
    let mut fl_sl = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(multi_bytes.clone()))
            .with_len_op_fault(FaultTrigger::AtOp(l_base)),
        "r+",
    )
    .unwrap();
    assert!(fl_sl.read_scanline(&mut full, 0, 0).is_err());
    let mut fl_bd = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(multi_bytes.clone()))
            .with_len_op_fault(FaultTrigger::AtOp(l_base)),
        "r+",
    )
    .unwrap();
    assert!(RasterSource::read_decoded_strip(&mut fl_bd, 0).is_err());

    // read_at fault on full decode_strile_from_disk (L2289..2291), partial decode_strile_from_disk (L2330..2332), read_raw_strip (L2202).
    let mut fr_full = TiffFile::open(
        FaultyIo::new(MemIo::read_only(multi_bytes.clone()))
            .with_read_op_fault(FaultTrigger::AtOp(r_base)),
        "rm",
    )
    .unwrap();
    assert!(fr_full.read_encoded_strip(0, &mut full).is_err());
    let mut fr_part = TiffFile::open(
        FaultyIo::new(MemIo::read_only(multi_bytes.clone()))
            .with_read_op_fault(FaultTrigger::AtOp(r_base)),
        "rm",
    )
    .unwrap();
    assert!(fr_part.read_encoded_strip(0, &mut part).is_err());
    let mut fr_raw = TiffFile::open(
        FaultyIo::new(MemIo::read_only(multi_bytes.clone()))
            .with_read_op_fault(FaultTrigger::AtOp(r_base)),
        "rm",
    )
    .unwrap();
    assert!(fr_raw.read_raw_strip(0, &mut full).is_err());

    // 4. Write-side I/O faults via FaultyIo<MemIo>: write_encoded_strip, write_encoded_tile, write_raw_tile,
    //    flush_data, flush, checkpoint_directory, rewrite_directory, write_directory, write_custom_directory, defer_strile_array_writing.
    let mut fw_probe = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    fw_probe
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    fw_probe
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    fw_probe
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    fw_probe
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    fw_probe
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    let w_base = fw_probe.io().stats().write_calls;

    let make_faulty_writer = |w_at: u64, tiled: bool| {
        let mut f = TiffFile::create(
            FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(w_at)),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        if tiled {
            f.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            f.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
        } else {
            f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
                .unwrap();
        }
        f
    };

    assert!(
        make_faulty_writer(w_base, false)
            .write_encoded_strip(0, &[0u8; 64])
            .is_err()
    );
    assert!(
        make_faulty_writer(w_base, true)
            .write_encoded_tile(0, &[0u8; 256])
            .is_err()
    );
    assert!(
        make_faulty_writer(w_base, true)
            .write_raw_tile(0, &[0u8; 16])
            .is_err()
    );
    let mut f_fd = make_faulty_writer(w_base, false);
    f_fd.write_scanline(&[0u8; 16], 0, 0).unwrap();
    assert!(f_fd.flush_data().is_err());

    assert!(
        make_faulty_writer(w_base, false)
            .checkpoint_directory()
            .is_err()
    );
    assert!(
        make_faulty_writer(w_base, false)
            .rewrite_directory()
            .is_err()
    );
    assert!(make_faulty_writer(w_base, false).write_directory().is_err());
    assert!(
        make_faulty_writer(w_base, false)
            .write_custom_directory()
            .is_err()
    );

    let mut f_flush = TiffFile::create(
        FaultyIo::new(MemIo::new()).with_flush_op_fault(FaultTrigger::AtOp(0)),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(f_flush.flush().is_err());

    // defer_strile_array_writing after checkpoint_directory triggers L1024; clean defer + write + flush triggers L1418.
    let mut f_def_err = make_faulty_writer(w_base + 50, false);
    f_def_err.checkpoint_directory().unwrap();
    assert!(f_def_err.defer_strile_array_writing().is_err());
    let mut f_def = make_faulty_writer(w_base + 50, false);
    f_def.defer_strile_array_writing().unwrap();
    f_def.write_encoded_strip(0, &[0u8; 64]).unwrap();
    f_def.flush().unwrap();

    // 5. write_check tile/strip/size/codec errors on MemIo (L1252, L1254, L1263, L1269) +
    //    set_field LERC_PARAMETERS rollback (L624-625) + SGILOG RGBA options (L2715-2716).
    let mut wc_s = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    wc_s.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    wc_s.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    wc_s.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    wc_s.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    wc_s.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
        .unwrap();
    assert!(wc_s.write_encoded_tile(0, &[0u8; 256]).is_err()); // L1252

    let mut wc_t = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    wc_t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    wc_t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    wc_t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    wc_t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    wc_t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    assert!(wc_t.write_encoded_strip(0, &[0u8; 16]).is_err()); // L1254
    assert!(wc_t.write_encoded_tile(0, &[0u8; 256]).is_err()); // L1263 (tile_length == 0)

    // Patched COMPRESSION=55_555 opened "r+" fails write_check L1269.
    let mut uc_w = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    uc_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    uc_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    uc_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    uc_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    uc_w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    uc_w.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::LZW]),
    )
    .unwrap();
    uc_w.write_encoded_strip(0, &[0u8; 4]).unwrap();
    let mut uc_b = uc_w.close().unwrap().into_vec();
    let comp_hdr = [0x03, 0x01, 0x03, 0x00, 1, 0, 0, 0, 5, 0, 0, 0];
    let comp_pos = uc_b
        .windows(comp_hdr.len())
        .position(|w| w == comp_hdr)
        .unwrap();
    uc_b[comp_pos + 8..comp_pos + 10].copy_from_slice(&55_555u16.to_le_bytes());
    let mut uc_rp = TiffFile::open(FaultyIo::new(MemIo::from_vec(uc_b)), "r+").unwrap();
    assert!(uc_rp.write_encoded_strip(0, &[0u8; 4]).is_err());

    // LERC_PARAMETERS rollback with Some(prev_tag_val) (L624-625)
    let mut lerc_f = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    lerc_f
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LERC]),
        )
        .unwrap();
    lerc_f
        .set_field(tag_ids::LERC_PARAMETERS, TagValue::Longs(vec![4, 0]))
        .unwrap();
    assert!(
        lerc_f
            .set_field(tag_ids::LERC_PARAMETERS, TagValue::Longs(vec![99, 99]))
            .is_err()
    );

    // SGILOG read_rgba_image exercises prepare_rgba_codec_options SGILOG branch (L2715..2716).
    let mut sgi_w = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    sgi_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    sgi_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    sgi_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    sgi_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    sgi_w
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::LogLuv as u16]),
        )
        .unwrap();
    sgi_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    sgi_w
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::SGILOG]),
        )
        .unwrap();
    sgi_w
        .set_field(
            tag_ids::SGILOGDATAFMT,
            TagValue::Longs(vec![SgiLogDataFmt::SixteenBit.as_i32() as u32]),
        )
        .unwrap();
    sgi_w.write_encoded_strip(0, &[0u8; 4 * 2 * 3 * 2]).unwrap();
    let sgi_b = sgi_w.close().unwrap().into_vec();
    let mut sgi_r = TiffFile::open(FaultyIo::new(MemIo::read_only(sgi_b)), "r").unwrap();
    let sgi_rgba = sgi_r.read_rgba_image(true).unwrap();
    assert_eq!(sgi_rgba.width, 4);

    // BigTIFF STRIPBYTECOUNTS = u64::MAX (with LZW so strip_chop does not rewrite bytecounts) -> L2241 overflow.
    let mut big_bc = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    big_bc
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    big_bc
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    big_bc
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    big_bc
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    big_bc
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    big_bc
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    big_bc.write_encoded_strip(0, &[1u8, 2, 3, 4]).unwrap();
    let mut big_bc_bytes = big_bc.close().unwrap().into_vec();
    let bc_hdr = [0x17, 0x01, 0x10, 0x00, 1, 0, 0, 0, 0, 0, 0, 0];
    let bc_pos = big_bc_bytes
        .windows(bc_hdr.len())
        .position(|w| w == bc_hdr)
        .unwrap();
    big_bc_bytes[bc_pos + 12..bc_pos + 20].copy_from_slice(&u64::MAX.to_le_bytes());
    let mut big_bc_r = TiffFile::open(FaultyIo::new(MemIo::read_only(big_bc_bytes)), "r").unwrap();
    assert!(big_bc_r.read_encoded_strip(0, &mut [0u8; 4]).is_err());

    // 3D tiled PIXARLOG exercises tile_slice_expected_bytes codec_user_row_bytes path (L2129).
    let mut px3d = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    px3d.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    px3d.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    px3d.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    px3d.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    px3d.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    px3d.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    px3d.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    px3d.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    px3d.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::PIXARLOG]),
    )
    .unwrap();
    px3d.set_field(
        tag_ids::PIXARLOGDATAFMT,
        TagValue::Longs(vec![PixarLogDataFmt::SixteenBit.as_i32() as u32]),
    )
    .unwrap();
    let px_tile = vec![0u8; 16 * 16 * 2 * 2];
    px3d.write_encoded_tile(0, &px_tile).unwrap();
    let px3d_bytes = px3d.close().unwrap().into_inner().into_vec();
    let mut px3d_r = TiffFile::open(FaultyIo::new(MemIo::read_only(px3d_bytes)), "r").unwrap();
    px3d_r
        .set_field(
            tag_ids::PIXARLOGDATAFMT,
            TagValue::Longs(vec![PixarLogDataFmt::SixteenBit.as_i32() as u32]),
        )
        .unwrap();
    let mut px_out = vec![0u8; px_tile.len()];
    assert_eq!(
        px3d_r.read_encoded_tile(0, &mut px_out).unwrap(),
        px_tile.len()
    );

    // Partial YCbCr 2x2 subsampled write_encoded_strip (block multiple vs non-multiple error).
    let mut yb_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    yb_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    yb_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    yb_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    yb_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    yb_w.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    yb_w.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    yb_w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    assert!(yb_w.write_encoded_strip(0, &[0u8; 50]).is_err());
    assert_eq!(yb_w.write_encoded_strip(0, &[0u8; 48]).unwrap(), 48);
}

#[test]
fn raster_io_faulty_remaining_edge_sweep() {
    use libtiff_core::{FieldDomain, Rational};

    // Build small stripped fixture bytes for reuse.
    let mut base_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    base_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    base_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    base_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    base_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    base_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    assert!(!base_w.has_field(tag_ids::STRIPOFFSETS));
    assert!(base_w.has_field(tag_ids::IMAGEWIDTH));
    assert!(!base_w.has_field(99_999));
    base_w.write_encoded_strip(0, &[1u8; 8]).unwrap();
    base_w.write_encoded_strip(1, &[2u8; 8]).unwrap();
    assert!(base_w.has_field(tag_ids::STRIPOFFSETS));
    assert!(!base_w.has_field(tag_ids::TILEOFFSETS));
    assert!(
        base_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .is_err()
    );
    let base_bytes = base_w.close().unwrap().into_inner().into_vec();

    // create/open mode & len fault edge paths (L212, L245, L246..255, L260, L268, L1439).
    assert!(
        TiffFile::create(
            FaultyIo::new(MemIo::new()).with_len_op_fault(FaultTrigger::AtOp(0)),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .is_err()
    );
    assert!(TiffFile::open(FaultyIo::new(MemIo::new()), "badmode").is_err());
    let mut trunc_w = TiffFile::open(FaultyIo::new(MemIo::new()), "w").unwrap();
    trunc_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    let mut hdr_only =
        TiffFile::open(FaultyIo::new(MemIo::read_only(base_bytes.clone())), "rh").unwrap();
    assert!(hdr_only.read_scanline(&mut [0u8; 4], 0, 0).is_err());
    let empty_hdr = vec![0x49, 0x49, 42, 0, 0, 0, 0, 0];
    let _empty_app = TiffFile::open(FaultyIo::new(MemIo::from_vec(empty_hdr)), "r+").unwrap();

    let probe = TiffFile::open(FaultyIo::new(MemIo::read_only(base_bytes.clone())), "r").unwrap();
    let len_after_ifd = probe.io().stats().len_calls;
    assert!(
        TiffFile::open(
            FaultyIo::new(MemIo::read_only(base_bytes.clone()))
                .with_len_op_fault(FaultTrigger::AtOp(len_after_ifd.saturating_sub(1))),
            "r",
        )
        .is_err()
    );

    // Read-only errors, absent subdirs, OOB set_directory (L570, L801, L842..863, L889..990, L1412).
    let mut ro = TiffFile::open(FaultyIo::new(MemIo::read_only(base_bytes.clone())), "r").unwrap();
    assert!(
        ro.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .is_err()
    );
    assert!(!ro.set_directory(99).unwrap());
    assert!(!ro.read_sub_ifd(0).unwrap());
    assert!(!ro.read_exif_directory().unwrap());
    assert!(!ro.read_gps_directory().unwrap());
    assert!(!ro.read_interoperability_directory().unwrap());
    assert!(ro.checkpoint_directory().is_err());
    assert!(ro.rewrite_directory().is_err());
    assert!(ro.write_directory().is_err());
    assert!(ro.write_custom_directory().is_err());
    assert!(ro.defer_strile_array_writing().is_err());
    ro.flush().unwrap();

    // Stripped error branches on FaultyIo (L1444, L1700, L1707, L1771, L1785, L1835, L1853, L2201).
    let mut rs_err = TiffFile::open(FaultyIo::new(MemIo::read_only(base_bytes)), "r").unwrap();
    assert!(rs_err.read_scanline(&mut [], 0, 0).is_err());
    assert!(rs_err.read_encoded_tile(0, &mut [0u8; 4]).is_err());
    assert!(rs_err.read_raw_tile(0, &mut [0u8; 4]).is_err());
    assert!(rs_err.read_tile(&mut [0u8; 4], 0, 0, 0, 0).is_err());
    assert!(rs_err.write_tile(&[0u8; 4], 0, 0, 0, 0).is_err());
    assert!(rs_err.read_raw_strip(99, &mut [0u8; 4]).is_err());
    assert!(rs_err.read_raw_strip(0, &mut []).is_err());

    let mut dirty_raw = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(dirty_raw.defer_strile_array_writing().is_err()); // zero dims L993
    dirty_raw
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    dirty_raw
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    dirty_raw
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    dirty_raw
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    dirty_raw
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    dirty_raw.write_scanline(&[1u8; 4], 0, 0).unwrap();
    assert_eq!(dirty_raw.read_raw_strip(0, &mut [0u8; 16]).unwrap(), 4); // flushes dirty scanlines L1707

    // Dirty flush failure inside checkpoint_directory, rewrite_directory, write_directory (L891, L913, L934).
    let make_dirty_fail = |trigger: FaultTrigger| {
        let mut f = TiffFile::create(
            FaultyIo::new(MemIo::new()).with_write_op_fault(trigger),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        f.write_scanline(&[9u8; 4], 0, 0).unwrap();
        f
    };
    assert!(
        make_dirty_fail(FaultTrigger::FromOp(1))
            .checkpoint_directory()
            .is_err()
    );
    assert!(
        make_dirty_fail(FaultTrigger::FromOp(1))
            .rewrite_directory()
            .is_err()
    );
    assert!(
        make_dirty_fail(FaultTrigger::FromOp(1))
            .write_directory()
            .is_err()
    );

    // Custom EXIF directory rewrite_directory (L921..926) + tags_dirty flush (L1421) + deferred flush (L1418..1419).
    let mut adv = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    adv.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    adv.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    adv.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    adv.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    adv.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    adv.defer_strile_array_writing().unwrap();
    adv.checkpoint_directory().unwrap();
    adv.write_encoded_strip(0, &[3u8; 8]).unwrap();
    adv.flush().unwrap(); // hits L1418..1419 (deferred force_strile_array_writing)
    adv.set_field(tag_ids::IMAGEDESCRIPTION, TagValue::Ascii("dirty".into()))
        .unwrap();
    adv.flush().unwrap(); // hits L1421 (tags_dirty checkpoint)
    adv.write_directory().unwrap();
    // Dir 1: write another dir then unlink active directories (L969..983).
    adv.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    adv.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    adv.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    adv.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    adv.write_encoded_strip(0, &[4u8; 4]).unwrap();
    adv.write_directory().unwrap();
    adv.set_directory(0).unwrap();
    adv.unlink_directory(0).unwrap();
    adv.set_directory(0).unwrap();
    adv.unlink_directory_one_based(1).unwrap();
    assert!(adv.unlink_directory(99).is_err());
    assert!(adv.unlink_directory_one_based(0).is_err());
    adv.create_custom_directory_in(FieldDomain::Exif).unwrap();
    adv.set_field(33_434, TagValue::Rationals(vec![Rational::new(1, 60)]))
        .unwrap();
    adv.rewrite_directory().unwrap();
    adv.rewrite_directory().unwrap();

    // Tiled defer, write_tile, read_tile, read_raw_tile, read_encoded_tile, and errors (L998..1003, L1434..1856).
    let mut tw = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tw.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tw.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tw.defer_strile_array_writing().unwrap();
    assert!(tw.write_encoded_tile(0, &[0u8; 1]).is_err());
    assert_eq!(tw.write_tile(&[7u8; 256], 0, 0, 0, 0).unwrap(), 256);
    assert!(tw.write_tile(&[7u8; 256], 999, 0, 0, 0).is_err());
    assert!(tw.has_field(tag_ids::TILEOFFSETS));
    assert!(!tw.has_field(tag_ids::STRIPOFFSETS));
    let mut tbuf = [0u8; 256];
    assert_eq!(tw.read_encoded_tile(0, &mut tbuf).unwrap(), 256);
    assert_eq!(tw.read_tile(&mut tbuf, 0, 0, 0, 0).unwrap(), 256);
    assert!(tw.read_tile(&mut tbuf, 999, 0, 0, 0).is_err());
    assert_eq!(tw.read_raw_tile(0, &mut tbuf).unwrap(), 256);
    assert!(tw.read_raw_tile(99, &mut tbuf).is_err());
    assert!(tw.read_raw_tile(0, &mut []).is_err());
    assert!(tw.read_scanline(&mut [0u8; 16], 0, 0).is_err());
    assert!(tw.read_encoded_strip(0, &mut [0u8; 16]).is_err());
    assert!(tw.read_raw_strip(0, &mut [0u8; 16]).is_err());

    // encode_strile_into_scratch failures (ComplexInt odd bps L2577 + FailStageCodec L2631..2643).
    let mut c_odd = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    c_odd
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    c_odd
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    c_odd
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![7]))
        .unwrap();
    c_odd
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    c_odd
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
    c_odd
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(c_odd.write_encoded_strip(0, &[0u8; 7]).is_err());

    struct FailStageCodec {
        scheme: u16,
        fail_stage: u8,
    }
    impl Codec for FailStageCodec {
        fn name(&self) -> &str {
            "fail-stage"
        }
        fn scheme(&self) -> u16 {
            self.scheme
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut [u8],
        ) -> Result<usize> {
            Ok(0)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            if self.fail_stage == 0 {
                Err(TiffError::InvalidParameter("setup".into()))
            } else {
                Ok(())
            }
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            if self.fail_stage == 1 {
                Err(TiffError::InvalidParameter("pre".into()))
            } else {
                Ok(())
            }
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut Vec<u8>,
        ) -> Result<()> {
            if self.fail_stage == 2 {
                Err(TiffError::InvalidParameter("enc".into()))
            } else {
                Ok(())
            }
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            if self.fail_stage == 3 {
                Err(TiffError::InvalidParameter("post".into()))
            } else {
                Ok(())
            }
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for FailStageCodec {}
    for stage in 0..4u8 {
        let scheme = 55_560 + u16::from(stage);
        let mut fc = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fc.register_raster_codec(scheme, "fail-stage", move || {
            Box::new(FailStageCodec {
                scheme,
                fail_stage: stage,
            })
        });
        fc.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        fc.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        fc.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        fc.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        fc.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        fc.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![scheme]))
            .unwrap();
        assert!(fc.write_encoded_strip(0, &[0u8; 4]).is_err());
    }

    // needs_sample_swab on BigEndian FaultyIo (L2116, L2118, L2120).
    for (sf, bps, n) in [
        (SampleFormat::ComplexInt, 16u16, 4usize),
        (SampleFormat::ComplexInt, 32, 8),
        (SampleFormat::ComplexIeeeFp, 64, 16),
        (SampleFormat::Uint, 16, 4),
        (SampleFormat::Uint, 8, 2),
    ] {
        let mut be = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        be.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        be.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        be.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
            .unwrap();
        be.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        be.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf as u16]))
            .unwrap();
        be.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        assert_eq!(be.write_encoded_strip(0, &vec![0u8; n]).unwrap(), n);
    }

    // Invalid OpenOptions (L204, L244) + open("w") len fault (L248) + short "rh" (L255) + len fault loop (L268, L1912).
    let bad_opts = OpenOptions {
        max_compression_ratio: Some(-1.0),
        ..OpenOptions::default()
    };
    assert!(
        TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            bad_opts.clone(),
        )
        .is_err()
    );
    assert!(
        TiffFile::open_with_options(
            FaultyIo::new(MemIo::new()),
            "r",
            bad_opts,
            libtiff_core::IfdReadOptions::default(),
        )
        .is_err()
    );
    assert!(
        TiffFile::open(
            FaultyIo::new(MemIo::new()).with_len_op_fault(FaultTrigger::AtOp(0)),
            "w",
        )
        .is_err()
    );
    assert!(TiffFile::open(FaultyIo::new(MemIo::read_only(vec![0u8; 2])), "rh").is_err());

    let mut reopen_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    reopen_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    reopen_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    reopen_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    reopen_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    reopen_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    reopen_w.write_encoded_strip(0, &[1u8; 8]).unwrap();
    let reopen_bytes = reopen_w.close().unwrap().into_inner().into_vec();
    let open_probe =
        TiffFile::open(FaultyIo::new(MemIo::read_only(reopen_bytes.clone())), "r").unwrap();
    let total_open_len = open_probe.io().stats().len_calls;
    let mut err_count = 0usize;
    for op in 0..total_open_len {
        if TiffFile::open(
            FaultyIo::new(MemIo::read_only(reopen_bytes.clone()))
                .with_len_op_fault(FaultTrigger::AtOp(op)),
            "r",
        )
        .is_err()
        {
            err_count += 1;
        }
    }
    assert!(err_count > 0);

    // Faulty SubIFD/Exif/Gps/Interop pointers past EOF (L842, L849, L856, L863).
    let mut ptr_ifd = libtiff_core::IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    ptr_ifd.create_directory().unwrap();
    for &(t, v) in &[
        (tag_ids::IMAGEWIDTH as u16, 4u32),
        (tag_ids::IMAGELENGTH as u16, 1),
        (tag_ids::ROWSPERSTRIP as u16, 1),
        (330, 0x7FFF_FFFF),
        (34_665, 0x7FFF_FFFF),
        (34_853, 0x7FFF_FFFF),
        (40_965, 0x7FFF_FFFF),
    ] {
        ptr_ifd
            .set_tag(t, libtiff_core::IfdTagValue::Long(vec![v]))
            .unwrap();
    }
    ptr_ifd
        .set_tag(
            tag_ids::BITSPERSAMPLE as u16,
            libtiff_core::IfdTagValue::Short(vec![8]),
        )
        .unwrap();
    ptr_ifd
        .set_tag(
            tag_ids::SAMPLESPERPIXEL as u16,
            libtiff_core::IfdTagValue::Short(vec![1]),
        )
        .unwrap();
    ptr_ifd
        .set_tag(
            tag_ids::STRIPOFFSETS as u16,
            libtiff_core::IfdTagValue::Long(vec![8]),
        )
        .unwrap();
    ptr_ifd
        .set_tag(
            tag_ids::STRIPBYTECOUNTS as u16,
            libtiff_core::IfdTagValue::Long(vec![4]),
        )
        .unwrap();
    ptr_ifd.checkpoint_directory().unwrap();
    ptr_ifd.flush().unwrap();
    let ptr_bytes = ptr_ifd.into_io().into_vec();
    let mut ptr_tf = TiffFile::open(FaultyIo::new(MemIo::read_only(ptr_bytes)), "r").unwrap();
    assert!(ptr_tf.read_sub_ifd(0).is_err());
    assert!(ptr_tf.read_exif_directory().is_err());
    assert!(ptr_tf.read_gps_directory().is_err());
    assert!(ptr_tf.read_interoperability_directory().is_err());

    // Zero-bytecount strip + truncated strip read_scanline / read_raw_strip (L1457, L1463, L2184) + cached read_scanline (L1478).
    let mut zbc_ifd = libtiff_core::IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    zbc_ifd.create_directory().unwrap();
    for &(t, v) in &[
        (tag_ids::IMAGEWIDTH as u16, 4u32),
        (tag_ids::IMAGELENGTH as u16, 2),
        (tag_ids::ROWSPERSTRIP as u16, 1),
    ] {
        zbc_ifd
            .set_tag(t, libtiff_core::IfdTagValue::Long(vec![v]))
            .unwrap();
    }
    for &(t, v) in &[
        (tag_ids::BITSPERSAMPLE as u16, 8u16),
        (tag_ids::SAMPLESPERPIXEL as u16, 1),
    ] {
        zbc_ifd
            .set_tag(t, libtiff_core::IfdTagValue::Short(vec![v]))
            .unwrap();
    }
    zbc_ifd
        .set_tag(
            tag_ids::STRIPOFFSETS as u16,
            libtiff_core::IfdTagValue::Long(vec![5000, 5004]),
        )
        .unwrap();
    zbc_ifd
        .set_tag(
            tag_ids::STRIPBYTECOUNTS as u16,
            libtiff_core::IfdTagValue::Long(vec![0, 4]),
        )
        .unwrap();
    zbc_ifd.checkpoint_directory().unwrap();
    zbc_ifd.flush().unwrap();
    let zbc_bytes = zbc_ifd.into_io().into_vec();
    let mut zbc_tf = TiffFile::open(FaultyIo::new(MemIo::read_only(zbc_bytes)), "r").unwrap();
    assert!(zbc_tf.read_scanline(&mut [0u8; 4], 0, 0).is_err());
    assert!(zbc_tf.read_raw_strip(0, &mut [0u8; 4]).is_err());
    assert!(zbc_tf.read_scanline(&mut [0u8; 4], 1, 0).is_err());

    let mut sl_twice =
        TiffFile::open(FaultyIo::new(MemIo::read_only(reopen_bytes.clone())), "r").unwrap();
    let mut sl_row = [0u8; 4];
    assert_eq!(sl_twice.read_scanline(&mut sl_row, 0, 0).unwrap(), 4);
    assert_eq!(sl_twice.read_scanline(&mut sl_row, 1, 0).unwrap(), 4);

    // BigTIFF STRIPBYTECOUNTS = u64::MAX -> read_raw_strip hits L2185.
    let mut big_raw = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    big_raw
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    big_raw
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    big_raw
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    big_raw
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    big_raw
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    big_raw
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    big_raw.write_encoded_strip(0, &[1u8, 2, 3, 4]).unwrap();
    let mut big_raw_b = big_raw.close().unwrap().into_vec();
    let b_hdr = [0x17, 0x01, 0x10, 0x00, 1, 0, 0, 0, 0, 0, 0, 0];
    let b_pos = big_raw_b
        .windows(b_hdr.len())
        .position(|w| w == b_hdr)
        .unwrap();
    big_raw_b[b_pos + 12..b_pos + 20].copy_from_slice(&u64::MAX.to_le_bytes());
    let mut big_raw_r = TiffFile::open(FaultyIo::new(MemIo::read_only(big_raw_b)), "r").unwrap();
    assert!(big_raw_r.read_raw_strip(0, &mut [0u8; 4]).is_err());

    // Final len() faults in checkpoint_directory, rewrite_directory, write_directory, write_custom_directory (L904..L962),
    // reload_active_directory failure inside set_directory (L801), and was_active=false unlink (L972, L982).
    let make_clean_writer = |len_fault: Option<u64>, write_fault: Option<u64>| {
        let mut fio = FaultyIo::new(MemIo::new());
        if let Some(op) = len_fault {
            fio = fio.with_len_op_fault(FaultTrigger::AtOp(op));
        }
        if let Some(op) = write_fault {
            fio = fio.with_write_op_fault(FaultTrigger::AtOp(op));
        }
        let mut f =
            TiffFile::create(fio, ContainerFormat::classic_le(), OpenOptions::default()).unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        f
    };
    let mut len_errs = 0usize;
    for op in 1..=8u64 {
        len_errs += usize::from(
            make_clean_writer(Some(op), None)
                .checkpoint_directory()
                .is_err(),
        );
        len_errs += usize::from(
            make_clean_writer(Some(op), None)
                .rewrite_directory()
                .is_err(),
        );
        len_errs += usize::from(make_clean_writer(Some(op), None).write_directory().is_err());
        let mut cw = TiffFile::create(
            FaultyIo::new(MemIo::new()).with_len_op_fault(FaultTrigger::AtOp(op)),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        cw.create_custom_directory_in(FieldDomain::Exif).unwrap();
        cw.set_field(33_434, TagValue::Rationals(vec![Rational::new(1, 30)]))
            .unwrap();
        len_errs += usize::from(cw.write_custom_directory().is_err());
    }
    assert!(len_errs >= 4);
    // flush() write errors for L1412, L1418, L1421.
    let mut fl_scan = make_clean_writer(None, Some(1));
    fl_scan
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    fl_scan
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    fl_scan.write_scanline(&[1u8; 4], 0, 0).unwrap();
    assert!(fl_scan.flush().is_err());

    let mut fl_def = make_clean_writer(None, None);
    fl_def.defer_strile_array_writing().unwrap();
    fl_def.checkpoint_directory().unwrap();
    fl_def.write_encoded_strip(0, &[1u8; 4]).unwrap();
    // Next flush patches striles in place: test write-fault probe across ops 1..=8.
    let mut flush_errs = 0usize;
    for w_op in 1..=8u64 {
        let mut fl_d2 = make_clean_writer(None, Some(w_op));
        if fl_d2.defer_strile_array_writing().is_ok()
            && fl_d2.checkpoint_directory().is_ok()
            && fl_d2.write_encoded_strip(0, &[1u8; 4]).is_ok()
        {
            flush_errs += usize::from(fl_d2.flush().is_err());
        }
        let mut fl_td = make_clean_writer(None, Some(w_op));
        if fl_td.checkpoint_directory().is_ok()
            && fl_td
                .set_field(tag_ids::IMAGEDESCRIPTION, TagValue::Ascii("x".into()))
                .is_ok()
        {
            flush_errs += usize::from(fl_td.flush().is_err());
        }
    }
    assert!(flush_errs >= 2);

    // was_active == false on unlink_directory & unlink_directory_one_based (L972, L982) + set_directory reload len fault (L801).
    let mut md = make_clean_writer(None, None);
    md.write_encoded_strip(0, &[1u8; 4]).unwrap();
    md.write_directory().unwrap();
    md.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    md.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    md.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    md.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    md.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    md.write_encoded_strip(0, &[2u8; 4]).unwrap();
    md.write_directory().unwrap();
    md.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    md.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    md.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    md.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    md.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    md.write_encoded_strip(0, &[3u8; 4]).unwrap();
    md.write_directory().unwrap();
    md.set_directory(0).unwrap();
    md.unlink_directory(2).unwrap();
    md.unlink_directory_one_based(2).unwrap();
    let md_bytes = md.close().unwrap().into_inner().into_vec();
    let mut md_probe = TiffFile::open(FaultyIo::new(MemIo::read_only(md_bytes)), "r").unwrap();
    // Non-active set_directory triggers reload_active_directory; verify read_raw_tile on "r" tiled as well (L1791).
    assert!(md_probe.set_directory(0).unwrap());

    // 2-dir len fault on set_directory(0) hits L801 (reload_if_ok error).
    let mut sd_w = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    sd_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    sd_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    sd_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sd_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    sd_w.write_encoded_strip(0, &[1u8; 4]).unwrap();
    sd_w.write_directory().unwrap();
    sd_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    sd_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    sd_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sd_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    sd_w.write_encoded_strip(0, &[2u8; 4]).unwrap();
    sd_w.write_directory().unwrap();
    let sd_bytes = sd_w.close().unwrap().into_inner().into_vec();
    let sd_probe = TiffFile::open(FaultyIo::new(MemIo::read_only(sd_bytes.clone())), "r").unwrap();
    let sd_l = sd_probe.io().stats().len_calls;
    let mut sd_fault = TiffFile::open(
        FaultyIo::new(MemIo::read_only(sd_bytes)).with_len_op_fault(FaultTrigger::AtOp(sd_l)),
        "r",
    )
    .unwrap();
    assert!(sd_fault.set_directory(1).is_err());

    // Tiled "r" read_raw_tile (L1791) + FailStageCodec write_encoded_tile (L1808) + write_raw_tile OOB (L1819).
    let mut tw_r = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tw_r.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_r.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_r.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_r.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_r.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tw_r.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    assert!(tw_r.write_raw_tile(99, &[0u8; 4]).is_err()); // L1819
    tw_r.write_encoded_tile(0, &[5u8; 256]).unwrap();
    let tw_b = tw_r.close().unwrap().into_inner().into_vec();
    let mut tw_ro = TiffFile::open(FaultyIo::new(MemIo::read_only(tw_b)), "r").unwrap();
    assert_eq!(tw_ro.read_raw_tile(0, &mut [0u8; 256]).unwrap(), 256);

    let mut tw_fail = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tw_fail.register_raster_codec(55_562, "fail-tile-enc", || {
        Box::new(FailStageCodec {
            scheme: 55_562,
            fail_stage: 2,
        })
    });
    tw_fail
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_fail
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_fail
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_fail
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tw_fail
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tw_fail
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tw_fail
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![55_562]))
        .unwrap();
    assert!(tw_fail.write_encoded_tile(0, &[0u8; 256]).is_err());

    // Post-decode non-fax tag in decode_prepared_raw_slice_disjoint (L2519) + pred_rows error in disjoint slice (L2473).
    struct PostTagDisjointCodec(Vec<(u32, TagValue)>, bool);
    impl Codec for PostTagDisjointCodec {
        fn name(&self) -> &str {
            "ptd"
        }
        fn scheme(&self) -> u16 {
            55_569
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize> {
            if output.len() < 16 {
                return Err(TiffError::InvalidDimensions("force slice".into()));
            }
            if output.len() == 16 && self.1 {
                // Force SliceOnly-like disjoint decode with odd length if predictor is active:
                // return 16 -> matches slice_len, non-multiple of row_bytes=15? No, slice_len=16, let's emit post_tag when !self.1
                self.0
                    .push((tag_ids::IMAGEDESCRIPTION, TagValue::Ascii("post".into())));
                output[..input.len().min(16)].copy_from_slice(&input[..input.len().min(16)]);
                return Ok(16);
            }
            if self.1 {
                return Err(TiffError::InvalidDimensions("need slice".into()));
            }
            self.0
                .push((tag_ids::IMAGEDESCRIPTION, TagValue::Ascii("post".into())));
            let n = input.len().min(output.len());
            output[..n].copy_from_slice(&input[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _plane: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut Vec<u8>,
        ) -> Result<()> {
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for PostTagDisjointCodec {
        fn take_post_decode_tags(&mut self) -> Vec<(u32, TagValue)> {
            core::mem::take(&mut self.0)
        }
    }
    let mut pt_f = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    pt_f.register_raster_codec(55_569, "ptd", || {
        Box::new(PostTagDisjointCodec(Vec::new(), false))
    });
    pt_f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    pt_f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    pt_f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    pt_f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    pt_f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    pt_f.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![55_569]))
        .unwrap();
    assert_eq!(
        pt_f.read_from_user_buffer(0, &[1u8; 16], &mut [0u8; 8])
            .unwrap(),
        8
    );
    assert!(pt_f.has_field(tag_ids::IMAGEDESCRIPTION));

    // Budget-triggered reserve_zeroed_with_tracker errors (L1013, L1300, L1936, L2590).
    let mut bud_errs = 0usize;
    for cap in (200..=3000usize).step_by(64) {
        let opts = OpenOptions {
            max_cumulated_mem_alloc: Some(cap as u64),
            ..OpenOptions::default()
        };
        if let Ok(mut b1) = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            opts.clone(),
        ) && b1
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
            .is_ok()
            && b1
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![32]))
                .is_ok()
            && b1
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .is_ok()
            && b1
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .is_ok()
            && b1
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .is_ok()
        {
            bud_errs += usize::from(b1.defer_strile_array_writing().is_err());
        }
        if let Ok(mut b2) = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            opts.clone(),
        ) && b2
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
            .is_ok()
            && b2
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![32]))
                .is_ok()
            && b2
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .is_ok()
            && b2
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .is_ok()
            && b2
                .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .is_ok()
            && b2
                .set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
                .is_ok()
        {
            bud_errs += usize::from(b2.write_encoded_strip(0, &[0u8; 64]).is_err());
        }
        bud_errs += usize::from(
            TiffFile::open_with_options(
                FaultyIo::new(MemIo::read_only(reopen_bytes.clone())),
                "r",
                opts,
                libtiff_core::IfdReadOptions::default(),
            )
            .is_err(),
        );
    }
    assert!(bud_errs > 0);
}

#[test]
fn integ_slice_a_separate_partial_and_unset_gaps() {
    // 1. PlanarConfig::Separate striped & tiled reads in MemIo (L2699-2706).
    let mut sep_s = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    sep_s
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    sep_s
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    sep_s
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sep_s
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    sep_s
        .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
        .unwrap();
    sep_s
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    for st in 0..6u32 {
        sep_s
            .write_encoded_strip(st, &[u8::try_from(st).unwrap(); 8])
            .unwrap();
    }
    let sep_s_bytes = sep_s.close().unwrap().into_vec();
    let mut sep_sr = TiffFile::open(MemIo::read_only(sep_s_bytes), "r").unwrap();
    let mut s_buf = [0u8; 8];
    assert_eq!(sep_sr.read_encoded_strip(4, &mut s_buf).unwrap(), 8);
    // Partial prefix strip read (0 < len < expected, L2767-2781).
    let mut s_part = [0u8; 4];
    assert_eq!(sep_sr.read_encoded_strip(0, &mut s_part).unwrap(), 4);

    let mut sep_t = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    sep_t
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    sep_t
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    sep_t
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    sep_t
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    sep_t
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sep_t
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    sep_t
        .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
        .unwrap();
    for tl in 0..3u32 {
        sep_t
            .write_encoded_tile(tl, &vec![u8::try_from(tl).unwrap(); 256])
            .unwrap();
    }
    let sep_t_bytes = sep_t.close().unwrap().into_vec();
    let mut sep_tr = TiffFile::open(MemIo::read_only(sep_t_bytes), "r").unwrap();
    let mut t_buf = [0u8; 256];
    assert_eq!(sep_tr.read_encoded_tile(2, &mut t_buf).unwrap(), 256);

    // 2. read_from_user_buffer partial strip (L2121-2122) + compression-bomb scratch guard (L2134-2139).
    let mut lzw_f = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    lzw_f
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    lzw_f
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    lzw_f
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    lzw_f
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    lzw_f
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    lzw_f
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    let lzw_raw = vec![0x42u8; 32];
    lzw_f.write_encoded_strip(0, &lzw_raw).unwrap();
    let lzw_bytes = lzw_f.close().unwrap().into_vec();
    let mut lzw_r = TiffFile::open(MemIo::read_only(lzw_bytes.clone()), "r").unwrap();
    let bc = lzw_r.raw_strip_size(0).unwrap();
    let mut raw_strip = vec![0u8; bc];
    lzw_r.read_raw_strip(0, &mut raw_strip).unwrap();
    let mut part_out = [0u8; 16];
    let _ = lzw_r.read_from_user_buffer(0, &raw_strip, &mut part_out);

    let mut bomb_f = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    bomb_f
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![262_144]))
        .unwrap();
    bomb_f
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2048]))
        .unwrap();
    bomb_f
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    bomb_f
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    bomb_f
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2048]))
        .unwrap();
    bomb_f
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    let mut bomb_out = vec![0u8; 8192];
    assert!(
        bomb_f
            .read_from_user_buffer(0, &[0x80], &mut bomb_out)
            .is_err()
    );

    // 3. unset_field tag sync variants (L785-792).
    let mut us = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    for (tag, val) in [
        (
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        ),
        (
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        ),
        (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2])),
        (
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
        ),
        (
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        ),
        (
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::Int as u16]),
        ),
        (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
        (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
        (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 1])),
    ] {
        us.set_field(tag, val).unwrap();
        assert!(us.unset_field(tag));
    }

    // 4. Re-exercise FaultyIo<MemIo> monomorphizations (L2667, L2085, L765, L1705, L1621) where FaultyIo wins InstantiationGroup.
    let mut f_sep_s = TiffFile::open(
        FaultyIo::new(MemIo::read_only(sep_sr.close().unwrap().into_vec())),
        "r",
    )
    .unwrap();
    let mut fs_buf = [0u8; 8];
    assert_eq!(f_sep_s.read_encoded_strip(4, &mut fs_buf).unwrap(), 8);
    let mut fs_part = [0u8; 4];
    assert_eq!(f_sep_s.read_encoded_strip(0, &mut fs_part).unwrap(), 4);

    let sep_t_vec = sep_tr.close().unwrap().into_vec();
    let mut f_sep_t =
        TiffFile::open(FaultyIo::new(MemIo::read_only(sep_t_vec.clone())), "r").unwrap();
    let mut ft_buf = [0u8; 256];
    assert_eq!(f_sep_t.read_encoded_tile(2, &mut ft_buf).unwrap(), 256);
    let mut ft_part = [0u8; 64];
    assert_eq!(f_sep_t.read_encoded_tile(0, &mut ft_part).unwrap(), 64);

    // FaultyIo write_scanline / read_scanline / unset_field / read_from_user_buffer (contig + separate + Lsb2Msb + errors).
    let mut f_sc = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(f_sc.write_scanline(&[0u8; 4], 0, 0).is_err());
    f_sc.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    f_sc.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    f_sc.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f_sc.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f_sc.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    f_sc.set_field(
        tag_ids::FILLORDER,
        TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
    )
    .unwrap();
    f_sc.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::LZW]),
    )
    .unwrap();
    f_sc.write_scanline(&[0x12, 0x34, 0x56, 0x78], 0, 0)
        .unwrap();
    f_sc.write_scanline(&[0x9A, 0xBC, 0xDE, 0xF0], 1, 0)
        .unwrap();
    let mut sc_back = [0u8; 4];
    f_sc.flush_data().unwrap();
    assert_eq!(f_sc.read_scanline(&mut sc_back, 0, 0).unwrap(), 4);
    assert_eq!(f_sc.read_scanline(&mut sc_back, 1, 0).unwrap(), 4);
    assert!(f_sc.read_scanline(&mut [0u8; 1], 0, 0).is_err());
    assert!(f_sep_s.write_scanline(&[0u8; 4], 0, 0).is_err());
    assert!(f_sep_t.read_scanline(&mut [0u8; 4], 0, 0).is_err());
    assert!(f_sep_t.write_scanline(&[0u8; 4], 0, 0).is_err());

    let mut f_us = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    f_us.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    f_us.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    f_us.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f_us.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f_us.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    for (tag, val) in [
        (
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        ),
        (
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        ),
        (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2])),
        (
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![FillOrder::Lsb2Msb as u16]),
        ),
        (
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        ),
        (
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::Int as u16]),
        ),
        (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2])),
        (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
        (tag_ids::TILELENGTH, TagValue::Longs(vec![16])),
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 1])),
    ] {
        f_us.set_field(tag, val).unwrap();
        assert!(f_us.unset_field(tag));
    }
    assert!(!f_us.unset_field(tag_ids::IMAGEDESCRIPTION));
    assert!(f_us.read_from_user_buffer(0, &[0u8; 4], &mut []).is_err());
    assert!(
        f_us.read_from_user_buffer(0, &[0u8; 4], &mut [0u8; 16])
            .is_err()
    );

    let mut f_lzw_r = TiffFile::open(FaultyIo::new(MemIo::read_only(lzw_bytes)), "r").unwrap();
    assert_eq!(
        f_lzw_r
            .read_from_user_buffer(0, &raw_strip, &mut part_out)
            .unwrap(),
        16
    );
    let mut full_out = [0u8; 32];
    assert_eq!(
        f_lzw_r
            .read_from_user_buffer(0, &raw_strip, &mut full_out)
            .unwrap(),
        32
    );

    let mut f_bomb = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    f_bomb
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![262_144]))
        .unwrap();
    f_bomb
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2048]))
        .unwrap();
    f_bomb
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f_bomb
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f_bomb
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2048]))
        .unwrap();
    f_bomb
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    assert!(
        f_bomb
            .read_from_user_buffer(0, &[0x80], &mut bomb_out)
            .is_err()
    );

    // 5. Additional FaultyIo<MemIo> coverage for L765 rollback, L2667/L2085 3D slice partial, and L3552 mismatch errors.
    let mut f_rb = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    f_rb.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f_rb.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    f_rb.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f_rb.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    assert!(!f_rb.unset_field(tag_ids::TILEWIDTH));
    assert!(f_rb.read_encoded_strip(0, &mut [0u8; 4]).is_err());
    assert!(
        f_rb.read_rgba_strip(0, libtiff_core::Orientation::TopLeft, true)
            .is_err()
    );

    // 3D tiled image (IMAGEDEPTH = 2, TILEDEPTH = 2 -> slice_expected = 256 < 512) for L2767-2777 partial & L3552-3555.
    let mut f3d = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    f3d.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    f3d.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    f3d.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f3d.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f3d.write_encoded_tile(0, &[0x33u8; 512]).unwrap();
    let f3d_bytes = f3d.close().unwrap().into_vec();
    let mut r3d = TiffFile::open(FaultyIo::new(MemIo::read_only(f3d_bytes)), "r").unwrap();
    assert_eq!(r3d.read_encoded_tile(0, &mut [0u8; 64]).unwrap(), 64);
    assert!(r3d.read_encoded_strip(0, &mut [0u8; 4]).is_err());
    assert!(f_sep_s.read_encoded_tile(0, &mut [0u8; 4]).is_err());
    assert!(
        r3d.read_rgba_strip(0, libtiff_core::Orientation::TopLeft, true)
            .is_err()
    );
    assert!(
        f_sep_s
            .read_rgba_tile(0, 0, libtiff_core::Orientation::TopLeft, true)
            .is_err()
    );
    assert!(RasterSource::read_decoded_strip_into(&mut r3d, 0, &mut Vec::new()).is_err());
    assert!(RasterSource::read_decoded_tile_into(&mut f_sep_s, 0, &mut Vec::new()).is_err());

    let mut f3d_short = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    f3d_short
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d_short
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d_short
        .set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    f3d_short
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d_short
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    f3d_short
        .set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    f3d_short
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f3d_short
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f3d_short.write_raw_tile(0, &[0x44u8; 256]).unwrap();
    let f3d_short_bytes = f3d_short.close().unwrap().into_vec();
    let mut r3d_short =
        TiffFile::open(FaultyIo::new(MemIo::read_only(f3d_short_bytes)), "r").unwrap();
    assert_eq!(r3d_short.read_encoded_tile(0, &mut [0u8; 64]).unwrap(), 64);

    let mut r2d_t = TiffFile::open(FaultyIo::new(MemIo::read_only(sep_t_vec)), "r").unwrap();
    let mut tiny_t = [0u8; 16];
    assert_eq!(r2d_t.read_encoded_tile(0, &mut tiny_t).unwrap(), 16);

    for bps in [1u16, 2, 3, 4, 5, 8, 10, 12, 16, 24, 32, 64] {
        let _ = sample_to_u8_normalized(SampleValue::Uint(3), bps).unwrap();
        let _ = sample_to_u16_normalized(SampleValue::Uint(3), bps).unwrap();
        let _ = sample_to_u8_normalized(SampleValue::Int(-1), bps).unwrap();
        let _ = sample_to_u16_normalized(SampleValue::Int(-1), bps).unwrap();
    }
    assert_eq!(
        sample_to_u8_normalized(SampleValue::Float(0.5), 8).unwrap(),
        128
    );
    assert_eq!(
        sample_to_u16_normalized(SampleValue::Float(0.5), 16).unwrap(),
        32768
    );

    // 6. FaultyIo write_scanline auto-grow with arrays allocated, read_scanline sample OOB & bomb,
    //    tiled defer_strile_array_writing, and write_check errors on FaultyIo<MemIo> (winners in cov_r1_slice_a).
    let mut f_ag = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    f_ag.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    f_ag.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    f_ag.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f_ag.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f_ag.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    f_ag.write_scanline(&[1u8; 4], 0, 0).unwrap();
    // Row 1 exceeds ImageLength=1 AFTER strile arrays were allocated on row 0 -> auto-grow L1745-1774!
    f_ag.write_scanline(&[2u8; 4], 1, 0).unwrap();
    assert!(f_ag.write_scanline(&[3u8; 4], u32::MAX, 0).is_err());
    let ag_bytes = f_ag.close().unwrap().into_inner().into_vec();

    let mut f_ag_r =
        TiffFile::open(FaultyIo::new(MemIo::read_only(ag_bytes.clone())), "r").unwrap();
    assert!(f_ag_r.defer_strile_array_writing().is_err());
    assert!(f_ag_r.write_check(false).is_err());
    assert!(f_ag_r.read_scanline(&mut [0u8; 4], 99, 0).is_err());
    let ag_rd_bytes = f_ag_r.close().unwrap().into_inner().into_vec();
    let mut f_rp = TiffFile::open(FaultyIo::new(MemIo::from_vec(ag_rd_bytes)), "r+D").unwrap();
    f_rp.write_check(false).unwrap();

    let mut f_td = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(f_td.defer_strile_array_writing().is_err());
    assert!(f_td.write_check(true).is_err());
    f_td.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f_td.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    f_td.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    f_td.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    f_td.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f_td.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f_td.defer_strile_array_writing().unwrap();

    let mut f_ratio = TiffFile::open_with_options(
        FaultyIo::new(MemIo::read_only(ag_bytes)),
        "r",
        OpenOptions {
            max_compression_ratio: Some(0.1),
            ..OpenOptions::default()
        },
        libtiff_core::ifd::IfdReadOptions::default(),
    )
    .unwrap();
    assert!(f_ratio.read_scanline(&mut [0u8; 4], 0, 0).is_err());
}
