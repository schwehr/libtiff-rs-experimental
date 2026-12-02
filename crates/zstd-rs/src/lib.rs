// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust RFC 8878 Zstandard compressor and decompressor.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

macro_rules! dispatch_v3 {
    ($level:expr, $ctx:expr, |$c:pat_param| $body:expr) => {
        tiff_simd::dispatch_fast_ctx_with_level($level, $ctx, |$c| $body, |$c| $body)
    };
}
pub(crate) use dispatch_v3;

pub mod compress;
pub mod decompress;
pub mod dict;
pub mod error;
pub mod frame;
pub mod fse;
pub mod huffman;
pub mod sequences;
pub mod xxhash64;

pub use compress::{
    CompressOptions, Encoder, ZstdCCtx, compress, compress_into, compress_with_dict,
    compress_with_options,
};
pub use decompress::{
    DEFAULT_MAX_OUTPUT_SIZE, Decoder, DecompressOptions, decompress, decompress_into,
    decompress_with_dict, decompress_with_dict_and_limit, decompress_with_limit,
    decompress_with_options,
};
pub use dict::{Dictionary, dict_id_from_bytes};
pub use error::Error;
pub use frame::{
    BLOCK_SIZE_MAX, BlockHeader, BlockType, DEFAULT_COMPRESSION_LEVEL, DEFAULT_MAX_WINDOW_SIZE,
    DICT_MAGIC, FRAME_HEADER_SIZE_MAX, FrameHeader, FrameKind, MAX_COMPRESSION_LEVEL,
    MIN_COMPRESSION_LEVEL, SKIPPABLE_MAGIC_MASK, SKIPPABLE_MAGIC_START, WINDOW_SIZE_MIN,
    ZSTD_MAGIC, compress_bound, dict_id_from_frame, find_frame_compressed_size, frame_content_size,
    parse_frame_header, write_skippable_frame,
};
pub use xxhash64::{XxHash64, xxhash64};

#[cfg(test)]
mod scalar_fallback_tests {
    use tiff_simd::SimdLevel;

    use crate::fse::{
        BitReaderRev, FseTable, decode_ncount_into_prezeroed_at, decompress_2state_at,
        normalize_counts_into,
    };
    use crate::huffman::{HuffmanCTable, HuffmanTable};
    use crate::sequences::{INITIAL_REPCODES, Sequence, encode_sequences_with_scratch};

    #[test]
    fn round2_internal_bounds_guards_safe_s1t02_r2_001() {
        let mut norm_out = [0i16; 16];
        assert!(!normalize_counts_into(&[2, 2], 16, &mut norm_out));

        let mut scratch = crate::sequences::SeqCompressScratch::new();
        let mut rep = INITIAL_REPCODES;
        let mut out = Vec::new();
        let seqs = [Sequence {
            lit_length: 0,
            match_length: 3,
            offset: u32::MAX - 2,
        }];
        assert!(encode_sequences_with_scratch(&seqs, &mut rep, &mut scratch, &mut out).is_err());
    }

    #[test]
    fn scalar_fallback_paths_exercise_fse_huffman_and_sequences() {
        // 1. Build a skewed >8-symbol alphabet -> FSE-compressed Huffman_Tree_Description
        let mut lits_big = Vec::with_capacity(4000);
        let mut counts = [0u32; 256];
        for i in 0..4000usize {
            let b = match i % 29 {
                0..=11 => b'a',
                12..=19 => b'b',
                20..=23 => b'c',
                24 => b'd',
                25 => b'e',
                26 => b'f',
                27 => b'g',
                _ => b'h' + ((i / 29) % 12) as u8,
            };
            lits_big.push(b);
            counts[usize::from(b)] += 1;
        }
        let hct = HuffmanCTable::from_counts(&counts).unwrap();
        let mut desc_fse = Vec::new();
        assert!(hct.write_description(&mut desc_fse));
        assert!(desc_fse[0] < 128);

        let mut huf_tbl = HuffmanTable::empty();
        let mut fse_tmp = FseTable::empty();
        let mut weights_tmp = Vec::new();
        let desc_used = huf_tbl
            .decode_description_into_at(
                SimdLevel::Scalar,
                &desc_fse,
                &mut fse_tmp,
                &mut weights_tmp,
            )
            .unwrap();
        assert_eq!(desc_used, desc_fse.len());

        // Exercise decode_ncount_into_prezeroed_at and decompress_2state_at directly under Scalar.
        let fsz = usize::from(desc_fse[0]);
        let fslice = &desc_fse[1..=fsz];
        let mut nbuf = [0i16; 64];
        let (used, norm_len, tlog) =
            decode_ncount_into_prezeroed_at(SimdLevel::Scalar, fslice, 12, 6, &mut nbuf).unwrap();
        let fse_tbl = FseTable::from_normalized(&nbuf[..norm_len], tlog).unwrap();
        let mut w2 = Vec::new();
        decompress_2state_at(SimdLevel::Scalar, &fslice[used..], &fse_tbl, 255, &mut w2).unwrap();

        // Exercise 1-stream, 4-stream short (seg_3 < 4), and 4x2 (seg_3 >= 10) under Scalar.
        let mut c1 = Vec::new();
        hct.compress_1_stream(&lits_big[..150], &mut c1);
        let mut o1 = vec![0u8; 150];
        let mut br1 = BitReaderRev::new(&c1).unwrap();
        huf_tbl
            .decode_1_stream_at(SimdLevel::Scalar, &mut br1, &mut o1)
            .unwrap();
        assert_eq!(o1, &lits_big[..150]);

        for len in [48usize, 4000usize] {
            let mut c4 = Vec::new();
            hct.compress_4_stream(&lits_big[..len], &mut c4).unwrap();
            let mut o4 = vec![0u8; len];
            huf_tbl
                .decompress_4_stream_impl_at(SimdLevel::Scalar, &c4, len, &mut o4)
                .unwrap();
            assert_eq!(o4, &lits_big[..len]);
        }

        // Exercise 4x1 without dual table (table_log > 8) under Scalar via raw weights.
        let mut wide_counts = [0u32; 256];
        for (i, slot) in wide_counts.iter_mut().take(12).enumerate() {
            *slot = 1u32 << i;
        }
        let hct_wide = HuffmanCTable::from_counts(&wide_counts).unwrap();
        let mut desc_wide = Vec::new();
        assert!(hct_wide.write_description(&mut desc_wide));
        let mut wide_tbl = HuffmanTable::empty();
        wide_tbl
            .decode_description_into_at(
                SimdLevel::Scalar,
                &desc_wide,
                &mut fse_tmp,
                &mut weights_tmp,
            )
            .unwrap();
        let mut wide_src = Vec::with_capacity(600);
        for i in 0..600usize {
            wide_src.push((i % 12) as u8);
        }
        let mut c4_wide = Vec::new();
        hct_wide.compress_4_stream(&wide_src, &mut c4_wide).unwrap();
        let mut o4_wide = vec![0u8; 600];
        wide_tbl
            .decompress_4_stream_impl_at(SimdLevel::Scalar, &c4_wide, 600, &mut o4_wide)
            .unwrap();
        assert_eq!(o4_wide, wide_src);
    }
}
