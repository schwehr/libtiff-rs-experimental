// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LERC (`Compression = 34887`) codec adapter backed by `lerc-rs`.
//!
//! Supports `TIFFTAG_LERC_PARAMETERS`, pseudo-tags (`LERC_VERSION`, `LERC_ADD_COMPRESSION`,
//! `LERC_MAXZERROR`), all 8 sample types (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `f32`, `f64`),
//! multi-band, `Contig`/`Separate` planar layouts, secondary `Deflate`/`Zstd` compression, and
//! validity masks.

use std::sync::Arc;

use crate::codec_bridge::{CodecOptionValue, OutputBudgetGuard, RasterCodec, TrackedSlot};
use crate::codecs::{Codec, CodecParams};
use crate::common::{
    AllocTracker, OwnedAllocReservation, PlanarConfig, PredictorKind, Result, SampleFormat,
    TiffError, compression,
};
use crate::tags::{TagValue, tag_ids};
use lerc_rs::{
    AddCompression, BlobInfo, CodecVersion, DataType, Lerc2Header, LercParameters, LercSample,
    compress_tiff_lerc, decode as lerc_decode_raw, decompress_additional, parse_blob_info,
};

use super::deflate::{DEFLATE_ZLIB_ENGINE_SLOTS, DeflateCodec};
use super::{lift_codec, req_f64, req_i32, req_u32, strile_geometry, strip_actual_rows};

const ENC_BLOB_WS_IDX: usize = 0;
const ENC_PHASE1_A_IDX: usize = 1;
const ENC_PHASE1_B_IDX: usize = 2;
const ENC_WS_BASE_IDX: usize = 3;
const ENC_OUT_IDX: usize = 12;
const ENC_OUT_HEADROOM_IDX: usize = 13;
const ENC_GUARD_COUNT: usize = 14;

trait LercTiffSample: LercSample + Default {
    const BYTE_WIDTH: usize;
    const ZERO: Self;
    const MAX_ALPHA: Self;
    fn read_ne(bytes: &[u8]) -> Self;
    fn write_ne(self, out: &mut [u8]);
    fn slice_from_scratch<'a>(
        scratch: &'a mut LercSampleScratch,
        len: usize,
        tracker: &Arc<AllocTracker>,
    ) -> Result<&'a mut [Self]>;
    fn read_slice_ne(src: &[u8], dst: &mut [Self]) {
        for (slot, chunk) in dst.iter_mut().zip(src.chunks_exact(Self::BYTE_WIDTH)) {
            *slot = Self::read_ne(chunk);
        }
    }
    fn write_slice_ne(src: &[Self], dst: &mut [u8]) {
        for (&val, chunk) in src.iter().zip(dst.chunks_exact_mut(Self::BYTE_WIDTH)) {
            val.write_ne(chunk);
        }
    }
}

#[derive(Debug, Default)]
struct LercSampleScratch {
    i8s: Vec<i8>,
    i8s_res: TrackedSlot,
    u8s: Vec<u8>,
    u8s_res: TrackedSlot,
    i16s: Vec<i16>,
    i16s_res: TrackedSlot,
    u16s: Vec<u16>,
    u16s_res: TrackedSlot,
    i32s: Vec<i32>,
    i32s_res: TrackedSlot,
    u32s: Vec<u32>,
    u32s_res: TrackedSlot,
    f32s: Vec<f32>,
    f32s_res: TrackedSlot,
    f64s: Vec<f64>,
    f64s_res: TrackedSlot,
    masks: Vec<u8>,
    masks_res: TrackedSlot,
}

impl LercSampleScratch {
    fn clear(&mut self) {
        self.i8s.clear();
        self.i8s.shrink_to_fit();
        self.i8s_res.release();
        self.u8s.clear();
        self.u8s.shrink_to_fit();
        self.u8s_res.release();
        self.i16s.clear();
        self.i16s.shrink_to_fit();
        self.i16s_res.release();
        self.u16s.clear();
        self.u16s.shrink_to_fit();
        self.u16s_res.release();
        self.i32s.clear();
        self.i32s.shrink_to_fit();
        self.i32s_res.release();
        self.u32s.clear();
        self.u32s.shrink_to_fit();
        self.u32s_res.release();
        self.f32s.clear();
        self.f32s.shrink_to_fit();
        self.f32s_res.release();
        self.f64s.clear();
        self.f64s.shrink_to_fit();
        self.f64s_res.release();
        self.masks.clear();
        self.masks.shrink_to_fit();
        self.masks_res.release();
    }
}

macro_rules! impl_lerc_tiff_sample {
    ($ty:ty, $width:expr, $zero:expr, $max_alpha:expr, $field:ident, $res_field:ident) => {
        impl LercTiffSample for $ty {
            const BYTE_WIDTH: usize = $width;
            const ZERO: Self = $zero;
            const MAX_ALPHA: Self = $max_alpha;
            #[inline]
            fn read_ne(bytes: &[u8]) -> Self {
                let mut arr = [0u8; $width];
                arr.copy_from_slice(&bytes[..$width]);
                Self::from_ne_bytes(arr)
            }
            #[inline]
            fn write_ne(self, out: &mut [u8]) {
                out[..$width].copy_from_slice(&self.to_ne_bytes());
            }
            fn slice_from_scratch<'a>(
                scratch: &'a mut LercSampleScratch,
                len: usize,
                tracker: &Arc<AllocTracker>,
            ) -> Result<&'a mut [Self]> {
                scratch
                    .$res_field
                    .reserve_vec_for_len(tracker, &mut scratch.$field, len)?;
                if scratch.$field.len() < len {
                    scratch.$field.resize(len, $zero);
                }
                Ok(&mut scratch.$field[..len])
            }
        }
    };
}

impl_lerc_tiff_sample!(i8, 1, 0, i8::MAX, i8s, i8s_res);
impl_lerc_tiff_sample!(u8, 1, 0, u8::MAX, u8s, u8s_res);
impl_lerc_tiff_sample!(i16, 2, 0, i16::MAX, i16s, i16s_res);
impl_lerc_tiff_sample!(u16, 2, 0, u16::MAX, u16s, u16s_res);
impl_lerc_tiff_sample!(i32, 4, 0, i32::MAX, i32s, i32s_res);
impl_lerc_tiff_sample!(u32, 4, 0, u32::MAX, u32s, u32s_res);
impl_lerc_tiff_sample!(f32, 4, 0.0, 1.0, f32s, f32s_res);
impl_lerc_tiff_sample!(f64, 8, 0.0, 1.0, f64s, f64s_res);

struct LercEncodeCtx<'a> {
    width: usize,
    rows: usize,
    n_depth: usize,
    n_bands: usize,
    total_samples: usize,
    lerc_params: LercParameters,
    n_masks: usize,
    valid_bytes: Option<&'a [u8]>,
    input: &'a [u8],
    params: &'a CodecParams,
    tracker: &'a Arc<AllocTracker>,
}

#[derive(Clone, Copy)]
enum DecodeLayout {
    Direct,
    DeinterleaveBands,
    UnassociatedAlpha { deinterleave: bool },
}

struct LercDecodeCtx<'a> {
    raw_lerc: &'a [u8],
    info: &'a BlobInfo,
    lerc2_mbs: usize,
    lerc2_max_ver: u32,
    lerc_chans: usize,
    out_spp: usize,
    layout: DecodeLayout,
    pixel_count: usize,
    total_samples: usize,
    mask_opt: Option<&'a mut [u8]>,
    output: &'a mut [u8],
    tracker: &'a Arc<AllocTracker>,
}

/// Pure-Rust `LERC` (`Compression = 34887`) TIFF raster codec.
#[derive(Debug)]
pub struct LercCodec {
    params: LercParameters,
    encode_masks: Option<(usize, Vec<u8>)>,
    last_decoded_mask: Option<(usize, Vec<u8>)>,
    last_mask_res: TrackedSlot,
    pending_params_sync: bool,
    scratch: LercSampleScratch,
}

impl Clone for LercCodec {
    fn clone(&self) -> Self {
        Self {
            params: self.params,
            encode_masks: self.encode_masks.clone(),
            last_decoded_mask: None,
            last_mask_res: TrackedSlot::new(),
            pending_params_sync: self.pending_params_sync,
            scratch: LercSampleScratch::default(),
        }
    }
}

impl Default for LercCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl LercCodec {
    /// Creates a `LERC` codec with `libtiff` defaults
    /// (`LERC_VERSION = 4` [`CodecVersion::Lerc2V4`], `LERC_ADD_COMPRESSION = 0`, `MAXZERROR = 0.0`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            params: LercParameters::default(),
            encode_masks: None,
            last_decoded_mask: None,
            last_mask_res: TrackedSlot::new(),
            pending_params_sync: false,
            scratch: LercSampleScratch::default(),
        }
    }

    /// Configures a per-strip/tile validity mask (`n_masks` of `1` or `n_bands`) for encoding.
    pub fn set_validity_mask(&mut self, n_masks: usize, mask: Vec<u8>) -> Result<()> {
        if n_masks == 0 {
            self.encode_masks = None;
            return Ok(());
        }
        self.encode_masks = Some((n_masks, mask));
        Ok(())
    }

    /// Clears any configured encoding validity mask.
    pub fn clear_validity_mask(&mut self) {
        self.encode_masks = None;
    }

    /// Returns `(n_masks, valid_bytes)` extracted by the most recent decode if the LERC blob
    /// carried a validity mask (`n_masks > 0`).
    #[must_use]
    pub fn last_decoded_mask(&self) -> Option<(usize, &[u8])> {
        self.last_decoded_mask
            .as_ref()
            .map(|(n, buf)| (*n, buf.as_slice()))
    }

    /// Returns active [`LercParameters`].
    #[must_use]
    pub const fn lerc_parameters(&self) -> LercParameters {
        self.params
    }

    fn expected_data_type(params: &CodecParams) -> Result<(DataType, usize)> {
        match (params.sample_format, params.bits_per_sample) {
            (SampleFormat::Int, 8) => Ok((DataType::Char, 1)),
            (SampleFormat::Uint, 8) => Ok((DataType::Byte, 1)),
            (SampleFormat::Int, 16) => Ok((DataType::Short, 2)),
            (SampleFormat::Uint, 16) => Ok((DataType::UShort, 2)),
            (SampleFormat::Int, 32) => Ok((DataType::Int, 4)),
            (SampleFormat::Uint, 32) => Ok((DataType::UInt, 4)),
            (SampleFormat::IeeeFp, 32) => Ok((DataType::Float, 4)),
            (SampleFormat::IeeeFp, 64) => Ok((DataType::Double, 8)),
            (fmt, bps) => Err(TiffError::CodecError(format!(
                "LERC does not support SampleFormat={fmt:?}, BitsPerSample={bps}"
            ))),
        }
    }

    fn detect_add_compression(input: &[u8], fallback: AddCompression) -> AddCompression {
        if input.starts_with(b"Lerc2 ") || input.starts_with(b"CntZImage ") {
            return AddCompression::None;
        }
        if input.len() >= 4 && input[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
            return AddCompression::Zstd;
        }
        if input.len() >= 2 {
            let cmf = input[0];
            let flg = input[1];
            let check = (u16::from(cmf) << 8) | u16::from(flg);
            if (cmf & 0x0F) == 8 && (cmf >> 4) <= 7 && check.is_multiple_of(31) {
                return AddCompression::Deflate;
            }
        }
        fallback
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn ratio_max_uncompressed(input_len: usize, max_ratio: Option<f64>) -> usize {
        let Some(r) = max_ratio else {
            return usize::MAX;
        };
        debug_assert!(r.is_finite() && r > 0.0);
        let prod = (input_len as f64) * r;
        if !prod.is_finite() || prod >= (usize::MAX as f64) {
            usize::MAX
        } else {
            prod.floor().max(0.0) as usize
        }
    }

    fn zstd_encode_workspace_slots(level: i32, input_len: usize) -> [usize; 3] {
        let lvl = if level == 0 {
            3
        } else {
            level.clamp(-131_072, 22)
        };
        let min_win_log = if input_len <= 1024 {
            10u32
        } else {
            (usize::BITS - (input_len - 1).leading_zeros()).clamp(10, 27)
        };
        let clamp_hash = |base: u32| -> u32 {
            if input_len < (1usize << base) {
                (usize::BITS - (input_len.max(64) - 1).leading_zeros()).clamp(8, base)
            } else {
                base
            }
        };
        let block_bytes = input_len.min(128 * 1024);
        let block_work = block_bytes.saturating_mul(7).max(65_536);
        match lvl {
            ..=2 => {
                let base_hash = if lvl <= 0 {
                    13
                } else if lvl == 1 {
                    14
                } else {
                    16
                };
                let h = clamp_hash(base_hash);
                [(1usize << h) * 4, 0, block_work]
            }
            3 | 4 => {
                let h = clamp_hash(17);
                let mut s = if lvl == 3 { 15u32 } else { 16u32 }.min(h);
                if s == 15 && h == 16 {
                    s = 16;
                }
                [(1usize << h) * 4, (1usize << s) * 4, block_work]
            }
            5..=12 => {
                let mut row_log = match lvl {
                    8 | 9 => 16u32,
                    10 => 14,
                    _ => 15,
                };
                if input_len < 65_536 {
                    row_log = row_log.min(10);
                }
                let row_stride = match lvl {
                    6 => 64usize,
                    10..=12 => 161,
                    _ => 128,
                };
                [
                    (1usize << row_log).saturating_mul(row_stride),
                    0,
                    block_work,
                ]
            }
            13..=15 => {
                let base_win = 9 + lvl.cast_unsigned();
                let base_hash = 5 + lvl.cast_unsigned();
                let win_log = base_win.min(min_win_log.max(11));
                let window_size = (1usize << win_log).max(1024);
                let bt_max_bits = if lvl >= 15 { 22 } else { 20 };
                let bt_cap = window_size
                    .min(1usize << bt_max_bits)
                    .next_power_of_two()
                    .max(1024);
                let h = clamp_hash(base_hash);
                [
                    (1usize << h) * 4,
                    (1usize << 15) * 4,
                    bt_cap.saturating_mul(8).saturating_add(block_work),
                ]
            }
            _ => {
                let base_win = 24 + u32::from(lvl >= 18) + u32::from(lvl >= 21);
                let base_hash = if lvl >= 19 { 22 } else { 21 };
                let bt_max_bits = if lvl >= 19 { 22 } else { 20 };
                let win_log = base_win.min(min_win_log.max(11));
                let window_size = (1usize << win_log).max(1024);
                let bt_cap = window_size
                    .min(1usize << bt_max_bits)
                    .next_power_of_two()
                    .max(1024);
                let h = clamp_hash(base_hash);
                let bt_bytes = bt_cap.saturating_mul(8);
                let opt_bytes = block_bytes.saturating_mul(56).saturating_add(65_536);
                [
                    (1usize << h) * 4,
                    (1usize << 15) * 4,
                    bt_bytes.saturating_add(opt_bytes),
                ]
            }
        }
    }

    fn reserve_guard_slots(
        tracker: &Arc<AllocTracker>,
        sizes: &[usize],
        guards: &mut [Option<OwnedAllocReservation>],
    ) -> Result<()> {
        for (slot, &bytes) in guards.iter_mut().zip(sizes) {
            if bytes > 0 {
                let mut g = OwnedAllocReservation::zero(Arc::clone(tracker));
                g.resize(u64::try_from(bytes).unwrap_or(u64::MAX))?;
                *slot = Some(g);
            }
        }
        Ok(())
    }

    fn reserve_encode_work(
        tracker: &Arc<AllocTracker>,
        width: usize,
        rows: usize,
        total_samples: usize,
        byte_width: usize,
        lerc_params: LercParameters,
        out_free_cap: usize,
    ) -> Result<[Option<OwnedAllocReservation>; ENC_GUARD_COUNT]> {
        let mut guards = [const { None }; ENC_GUARD_COUNT];
        if !tracker.is_capped() {
            return Ok(guards);
        }
        let pixel_count = width.saturating_mul(rows);
        let raw_bytes = total_samples.saturating_mul(byte_width);
        let is_l1 = lerc_params.version == CodecVersion::Lerc1;
        let est_blob = raw_bytes
            .saturating_add(pixel_count / 8)
            .saturating_add(512);
        let blob_ws = raw_bytes
            .saturating_mul(2)
            .saturating_add(512)
            .max(est_blob);
        let est_8bit = if byte_width == 1 && lerc_params.max_z_error <= 0.5 {
            raw_bytes.saturating_add(64)
        } else {
            0
        };
        let l1_mask = if is_l1 { pixel_count } else { 0 };
        let mut sizes = [0usize; ENC_GUARD_COUNT];
        sizes[ENC_BLOB_WS_IDX] = blob_ws;

        let (est_encoded, sec_ws_sum) = match lerc_params.add_compression {
            AddCompression::None => {
                sizes[ENC_PHASE1_A_IDX] = est_8bit;
                sizes[ENC_PHASE1_B_IDX] = l1_mask;
                (est_blob, est_8bit.saturating_add(l1_mask))
            }
            AddCompression::Deflate => {
                let mut sum = 0usize;
                for (i, &slot_bytes) in DEFLATE_ZLIB_ENGINE_SLOTS.iter().enumerate() {
                    let b = if i == 0 && est_blob > 131_072 {
                        slot_bytes.saturating_mul(2)
                    } else {
                        slot_bytes
                    };
                    sizes[ENC_WS_BASE_IDX + i] = b;
                    sum = sum.saturating_add(b);
                }
                sizes[ENC_PHASE1_A_IDX] = est_8bit.saturating_sub(sum);
                sizes[ENC_PHASE1_B_IDX] = l1_mask.saturating_sub(sum.saturating_sub(est_8bit));
                (DeflateCodec::zlib_stream_bound(est_blob), sum)
            }
            AddCompression::Zstd => {
                let level = lerc_params.compression_level.unwrap_or(3);
                let [ws_a, ws_b, ws_c] = Self::zstd_encode_workspace_slots(level, est_blob);
                let staging = est_blob
                    .min(128 * 1024)
                    .saturating_mul(3)
                    .saturating_add(98_304);
                sizes[ENC_WS_BASE_IDX] = ws_a;
                sizes[ENC_WS_BASE_IDX + 1] = ws_b;
                sizes[ENC_WS_BASE_IDX + 2] = ws_c;
                sizes[ENC_WS_BASE_IDX + 3] = staging;
                let sum = ws_a
                    .saturating_add(ws_b)
                    .saturating_add(ws_c)
                    .saturating_add(staging);
                sizes[ENC_PHASE1_A_IDX] = est_8bit.saturating_sub(sum);
                sizes[ENC_PHASE1_B_IDX] = l1_mask.saturating_sub(sum.saturating_sub(est_8bit));
                (zstd_rs::compress_bound(est_blob), sum)
            }
        };
        sizes[ENC_OUT_IDX] = est_encoded;
        sizes[ENC_OUT_HEADROOM_IDX] = est_encoded
            .saturating_sub(out_free_cap)
            .saturating_sub(blob_ws.saturating_add(sec_ws_sum));
        Self::reserve_guard_slots(tracker, &sizes, &mut guards)?;
        Ok(guards)
    }

    fn reserve_decode_work(
        tracker: &Arc<AllocTracker>,
        info: &BlobInfo,
        mbs: usize,
        lerc2_max_ver: u32,
        pixel_count: usize,
        total_samples: usize,
        byte_width: usize,
    ) -> Result<[Option<OwnedAllocReservation>; 12]> {
        let mut guards = [const { None }; 12];
        if !tracker.is_capped() {
            return Ok(guards);
        }
        let max_blk_px = if info.version > 0 {
            mbs.min(info.n_rows).saturating_mul(mbs.min(info.n_cols))
        } else {
            0
        };
        let use_heap_tile = info.version > 0 && max_blk_px > 64;
        let v5_depth_heap = use_heap_tile && lerc2_max_ver >= 5 && info.n_depth > 1;
        let is_l1 = info.version == 0;
        let is_bp_float =
            lerc2_max_ver >= 6 && matches!(info.data_type, DataType::Float | DataType::Double);
        let bp_cols = if info.n_depth == 1 {
            info.n_cols
        } else {
            info.n_depth
        };
        let sizes = [
            if matches!(info.data_type, DataType::Char) {
                total_samples
            } else {
                0
            },
            if use_heap_tile {
                max_blk_px.saturating_mul(4)
            } else {
                0
            },
            if use_heap_tile {
                max_blk_px.saturating_mul(byte_width)
            } else {
                0
            },
            if v5_depth_heap {
                max_blk_px.saturating_mul(4)
            } else {
                0
            },
            if v5_depth_heap {
                max_blk_px.saturating_mul(byte_width)
            } else {
                0
            },
            if info.version > 0 { 16_384 } else { 0 },
            if is_l1 {
                pixel_count.saturating_mul(4)
            } else {
                0
            },
            if is_l1 { pixel_count } else { 0 },
            if is_l1 { 16_384 } else { 0 },
            if is_bp_float {
                pixel_count
                    .saturating_mul(info.n_depth)
                    .saturating_mul(byte_width)
            } else {
                0
            },
            if is_bp_float {
                bp_cols.saturating_mul(byte_width)
            } else {
                0
            },
            if info.n_masks > 0 {
                pixel_count.div_ceil(8).saturating_mul(info.n_masks)
            } else {
                0
            },
        ];
        Self::reserve_guard_slots(tracker, &sizes, &mut guards)?;
        Ok(guards)
    }

    fn encode_samples<T: LercTiffSample>(
        ctx: &LercEncodeCtx<'_>,
        scratch: &mut LercSampleScratch,
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let mut out_guard = OutputBudgetGuard::new(
            Arc::clone(ctx.tracker),
            ctx.params.alloc_tracker.is_some(),
            output,
        )?;
        let samples = T::slice_from_scratch(scratch, ctx.total_samples, ctx.tracker)?;
        if ctx.n_bands > 1 && ctx.n_depth == 1 {
            // Interleave -> band-major layout for per-band masks (n_masks == n_bands).
            let pixels = ctx.width * ctx.rows;
            for px in 0..pixels {
                for band in 0..ctx.n_bands {
                    let off = (px * ctx.n_bands + band) * T::BYTE_WIDTH;
                    samples[band * pixels + px] = T::read_ne(&ctx.input[off..]);
                }
            }
        } else {
            T::read_slice_ne(ctx.input, samples);
        }

        let out_free_cap = output.capacity().saturating_sub(output.len());
        let mut enc_guards = Self::reserve_encode_work(
            ctx.tracker,
            ctx.width,
            ctx.rows,
            ctx.total_samples,
            T::BYTE_WIDTH,
            ctx.lerc_params,
            out_free_cap,
        )?;

        let encoded = lift_codec(
            compress_tiff_lerc(
                samples,
                ctx.n_depth,
                ctx.width,
                ctx.rows,
                ctx.n_bands,
                ctx.n_masks,
                ctx.valid_bytes,
                ctx.lerc_params,
            ),
            "lerc-rs encode",
        )?;
        for slot in &mut enc_guards[..ENC_OUT_IDX] {
            *slot = None;
        }
        if let Some(ref mut g_enc) = enc_guards[ENC_OUT_IDX] {
            let actual_enc =
                u64::try_from(encoded.capacity().max(encoded.len())).unwrap_or(u64::MAX);
            g_enc.resize(actual_enc)?;
        }
        enc_guards[ENC_OUT_HEADROOM_IDX] = None;
        out_guard.reserve_exact(output, encoded.len())?;
        output.extend_from_slice(&encoded);
        drop(encoded);
        enc_guards[ENC_OUT_IDX] = None;
        Ok(())
    }

    fn decode_samples<T: LercTiffSample>(
        ctx: LercDecodeCtx<'_>,
        scratch: &mut LercSampleScratch,
    ) -> Result<()> {
        let mut mask_opt = ctx.mask_opt;
        let samples = T::slice_from_scratch(scratch, ctx.total_samples, ctx.tracker)?;
        let dec_guards = Self::reserve_decode_work(
            ctx.tracker,
            ctx.info,
            ctx.lerc2_mbs,
            ctx.lerc2_max_ver,
            ctx.pixel_count,
            ctx.total_samples,
            T::BYTE_WIDTH,
        )?;
        lift_codec(
            lerc_decode_raw(
                ctx.raw_lerc,
                ctx.info.n_depth,
                ctx.info.n_cols,
                ctx.info.n_rows,
                ctx.info.n_bands,
                ctx.info.n_masks,
                mask_opt.as_deref_mut(),
                samples,
            ),
            "lerc-rs decode",
        )?;
        drop(dec_guards);

        match ctx.layout {
            DecodeLayout::Direct => {
                T::write_slice_ne(
                    samples,
                    &mut ctx.output[..ctx.total_samples * T::BYTE_WIDTH],
                );
            }
            DecodeLayout::DeinterleaveBands => {
                for px in 0..ctx.pixel_count {
                    for band in 0..ctx.lerc_chans {
                        let s = samples[band * ctx.pixel_count + px];
                        let off = (px * ctx.out_spp + band) * T::BYTE_WIDTH;
                        s.write_ne(&mut ctx.output[off..off + T::BYTE_WIDTH]);
                    }
                }
            }
            DecodeLayout::UnassociatedAlpha { deinterleave } => {
                let mask = mask_opt
                    .as_deref()
                    .expect("UnassociatedAlpha layout requires n_masks == 1");
                for px in 0..ctx.pixel_count {
                    let valid = mask[px] != 0;
                    let base = px * ctx.out_spp;
                    if valid {
                        for c in 0..ctx.lerc_chans {
                            let s = if deinterleave {
                                samples[c * ctx.pixel_count + px]
                            } else {
                                samples[px * ctx.lerc_chans + c]
                            };
                            let off = (base + c) * T::BYTE_WIDTH;
                            s.write_ne(&mut ctx.output[off..off + T::BYTE_WIDTH]);
                        }
                        let a_off = (base + ctx.lerc_chans) * T::BYTE_WIDTH;
                        T::MAX_ALPHA.write_ne(&mut ctx.output[a_off..a_off + T::BYTE_WIDTH]);
                    } else {
                        for c in 0..ctx.out_spp {
                            let off = (base + c) * T::BYTE_WIDTH;
                            T::ZERO.write_ne(&mut ctx.output[off..off + T::BYTE_WIDTH]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decompress_deflate_exact(input: &[u8], max_blob: usize) -> Result<Vec<u8>> {
        let init_cap = if max_blob == 0 {
            0
        } else {
            input
                .len()
                .saturating_mul(2)
                .clamp(4096, 16 * 1024 * 1024)
                .min(max_blob)
        };
        let mut out = Vec::new();
        super::try_reserve_codec(&mut out, init_cap, true, "lerc-rs Deflate output")?;
        out.resize(init_cap, 0);
        let mut dec = deflate_rs::ZlibDecoder::new();
        let mut in_off = 0usize;
        let mut written = 0usize;
        let mut probe = [0u8; 1];
        loop {
            if written == out.len() && written < max_blob {
                let next_len = out.len().saturating_add(out.len().max(4096)).min(max_blob);
                let extra = next_len - out.len();
                super::try_reserve_codec(&mut out, extra, true, "lerc-rs Deflate grow")?;
                out.resize(next_len, 0);
            }
            let probing = written == out.len();
            let dst = if probing {
                &mut probe[..]
            } else {
                &mut out[written..]
            };
            let prog = dec.decompress(&input[in_off..], dst).map_err(|_| {
                TiffError::CodecError(
                    "lerc-rs secondary decompress: deflate-rs zlib decompression failed".into(),
                )
            })?;
            in_off += prog.consumed;
            if probing {
                if prog.produced > 0 {
                    return Err(TiffError::CodecError(
                        "lerc-rs secondary decompress: output exceeds decompression limit".into(),
                    ));
                }
            } else {
                written += prog.produced;
            }
            match prog.status {
                deflate_rs::StreamStatus::StreamEnd => {
                    out.truncate(written);
                    return Ok(out);
                }
                deflate_rs::StreamStatus::Ok => {}
                deflate_rs::StreamStatus::NeedDict(_) | deflate_rs::StreamStatus::BufError => {
                    return Err(TiffError::CodecError(
                        "lerc-rs secondary decompress: deflate-rs zlib decompression failed".into(),
                    ));
                }
            }
        }
    }
}

impl Codec for LercCodec {
    fn name(&self) -> &'static str {
        "LERC"
    }

    fn scheme(&self) -> u16 {
        compression::LERC
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        if params.predictor != PredictorKind::None {
            return Err(TiffError::InvalidParameter(format!(
                "LERC does not support Predictor={:?}",
                params.predictor
            )));
        }
        let _ = Self::expected_data_type(params)?;
        let _ = strile_geometry(params)?;
        Ok(())
    }

    fn pre_decode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        self.last_decoded_mask = None;
        self.last_mask_res.release();
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        let (expected_dt, elem_bytes) = Self::expected_data_type(params)?;
        let tracker = params.resolve_with_decompression_budget(input.len(), output.len())?;

        // Drop previous mask before resolving new allocations so prior strips don't block the next.
        self.last_decoded_mask = None;
        self.last_mask_res.release();

        let (width_u32, max_rows) = strile_geometry(params)?;
        let spp_per_plane = if params.planar_config == PlanarConfig::Separate {
            1usize
        } else {
            usize::from(params.samples_per_pixel.max(1))
        };
        #[cfg(target_pointer_width = "64")]
        let row_bytes = (width_u32 as usize) * spp_per_plane * elem_bytes;
        #[cfg(not(target_pointer_width = "64"))]
        let row_bytes = super::checked_product3(
            width_u32 as usize,
            spp_per_plane,
            elem_bytes,
            "LERC row bytes",
        )?;
        let rows_u32 = strip_actual_rows(params.is_tiled, max_rows, output.len(), row_bytes)?;

        let ratio_cap =
            Self::ratio_max_uncompressed(input.len(), params.open_options.max_compression_ratio);
        let add = Self::detect_add_compression(input, self.params.add_compression);
        let mut raw_owned;
        let mut raw_owned_guard = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let mut g_add_dec_ws = [const { None }; 3];
        let raw_lerc: &[u8] = if add == AddCompression::None {
            let mem_cap = [
                params.open_options.max_single_mem_alloc,
                params.open_options.max_cumulated_mem_alloc,
                tracker.remaining_cumulated(),
            ]
            .into_iter()
            .flatten()
            .min()
            .map(|v| usize::try_from(v).unwrap_or(usize::MAX));
            if let Some(cap) = mem_cap
                && input.len() > cap
            {
                return Err(TiffError::AllocationLimitExceeded {
                    requested: input.len() as u64,
                    limit: cap as u64,
                });
            }
            input
        } else {
            let structural_cap = output
                .len()
                .saturating_mul(2)
                .saturating_add(4096)
                .min(64 * 1024 * 1024);
            if tracker.is_capped() {
                let ws_sizes = if add == AddCompression::Deflate {
                    [74_240usize, 37_376, 0]
                } else {
                    [131_168usize, 131_108, 45_056]
                };
                Self::reserve_guard_slots(&tracker, &ws_sizes, &mut g_add_dec_ws)?;
            }
            let rem_after_ws = [
                params.open_options.max_single_mem_alloc,
                params.open_options.max_cumulated_mem_alloc,
                tracker.remaining_cumulated(),
            ]
            .into_iter()
            .flatten()
            .min()
            .map(|v| usize::try_from(v).unwrap_or(usize::MAX));
            let limit_cap = structural_cap.min(ratio_cap);
            let max_blob = rem_after_ws.map_or(limit_cap, |c| limit_cap.min(c));
            if add == AddCompression::Zstd
                && let Some(limit) = rem_after_ws
                && limit <= limit_cap
                && let Ok(Some(fcs)) = zstd_rs::frame_content_size(input)
                && fcs > limit as u64
            {
                return Err(TiffError::AllocationLimitExceeded {
                    requested: fcs,
                    limit: limit as u64,
                });
            }
            raw_owned = if add == AddCompression::Deflate && tracker.is_capped() {
                Self::decompress_deflate_exact(input, max_blob)?
            } else {
                lift_codec(
                    decompress_additional(input, add, max_blob),
                    "lerc-rs secondary decompress",
                )?
            };
            raw_owned.shrink_to_fit();
            if add == AddCompression::Deflate {
                // deflate-rs drops InflateEngine on return, whereas zstd-rs retains TLS FrameState.
                for slot in &mut g_add_dec_ws {
                    *slot = None;
                }
            }
            params.check_decompression_budget(input.len(), raw_owned.len())?;
            raw_owned_guard.resize(raw_owned.capacity() as u64)?;
            &raw_owned
        };

        let mut g_l1_inspect = OwnedAllocReservation::zero(Arc::clone(&tracker));
        if raw_lerc.starts_with(b"CntZImage ") {
            let hdr = lift_codec(
                lerc_rs::Lerc1Header::parse(raw_lerc),
                "lerc-rs LERC1 header",
            )?;
            if hdr.width != width_u32 as usize || hdr.height != rows_u32 as usize {
                return Err(TiffError::CodecError(format!(
                    "LERC dimensions {}x{} do not match TIFF strile {width_u32}x{rows_u32}",
                    hdr.width, hdr.height
                )));
            }
            if tracker.is_capped() {
                let inspect_ws = hdr
                    .width
                    .saturating_mul(hdr.height)
                    .div_ceil(8)
                    .saturating_add(16_384);
                g_l1_inspect.resize(u64::try_from(inspect_ws).unwrap_or(u64::MAX))?;
            }
        }
        let info = lift_codec(parse_blob_info(raw_lerc), "lerc-rs header")?;
        g_l1_inspect.release_all();
        let (lerc2_mbs, lerc2_max_ver) = if info.version > 0 {
            let mut mbs = 8usize;
            let mut max_ver = info.version;
            let mut off = 0usize;
            while let Some(hdr) = raw_lerc
                .get(off..)
                .filter(|r| r.starts_with(b"Lerc2 "))
                .and_then(|r| Lerc2Header::parse(r, off > 0).ok())
            {
                mbs = mbs.max(hdr.micro_block_size);
                max_ver = max_ver.max(hdr.version.as_u32());
                off = off.saturating_add(hdr.blob_size.max(1));
            }
            (mbs, max_ver)
        } else {
            (0, 0)
        };
        if info.n_cols != width_u32 as usize || info.n_rows != rows_u32 as usize {
            return Err(TiffError::CodecError(format!(
                "LERC dimensions {}x{} do not match TIFF strile {width_u32}x{rows_u32}",
                info.n_cols, info.n_rows
            )));
        }
        if info.data_type != expected_dt {
            return Err(TiffError::CodecError(format!(
                "LERC sample type {:?} does not match TIFF {:?}",
                info.data_type, expected_dt
            )));
        }

        let layout = match (info.n_depth, info.n_bands) {
            (d, 1) if d == spp_per_plane => DecodeLayout::Direct,
            (1, b) if b == spp_per_plane && spp_per_plane > 1 => DecodeLayout::DeinterleaveBands,
            (d, 1) if spp_per_plane >= 2 && d == spp_per_plane - 1 && info.n_masks == 1 => {
                DecodeLayout::UnassociatedAlpha {
                    deinterleave: false,
                }
            }
            (1, b) if spp_per_plane >= 2 && b == spp_per_plane - 1 && info.n_masks == 1 => {
                DecodeLayout::UnassociatedAlpha { deinterleave: true }
            }
            (d, b) => {
                return Err(TiffError::CodecError(format!(
                    "LERC depth={d}, bands={b} incompatible with {spp_per_plane} samples per strile"
                )));
            }
        };

        let pixel_count = info.n_cols * info.n_rows;
        let lerc_chans = info.n_depth * info.n_bands;
        let total_samples = pixel_count * lerc_chans;
        let out_bytes = pixel_count * spp_per_plane * elem_bytes;
        debug_assert!(out_bytes <= output.len());

        let mut mask_res = TrackedSlot::new();
        let mut mask_buf = if info.n_masks > 0 {
            #[cfg(target_pointer_width = "64")]
            let m_len = pixel_count * info.n_masks;
            #[cfg(not(target_pointer_width = "64"))]
            let m_len =
                super::checked_product3(pixel_count, info.n_masks, 1, "LERC mask buffer size")?;
            let mut buf = core::mem::take(&mut self.scratch.masks);
            mask_res = core::mem::take(&mut self.scratch.masks_res);
            mask_res.reserve_vec_for_len(&tracker, &mut buf, m_len)?;
            buf.resize(m_len, 0);
            buf
        } else {
            Vec::new()
        };
        let mask_opt = (!mask_buf.is_empty()).then_some(mask_buf.as_mut_slice());

        let ctx = LercDecodeCtx {
            raw_lerc,
            info: &info,
            lerc2_mbs,
            lerc2_max_ver,
            lerc_chans,
            out_spp: spp_per_plane,
            layout,
            pixel_count,
            total_samples,
            mask_opt,
            output,
            tracker: &tracker,
        };
        let dec_res = match expected_dt {
            DataType::Char => Self::decode_samples::<i8>(ctx, &mut self.scratch),
            DataType::Byte => Self::decode_samples::<u8>(ctx, &mut self.scratch),
            DataType::Short => Self::decode_samples::<i16>(ctx, &mut self.scratch),
            DataType::UShort => Self::decode_samples::<u16>(ctx, &mut self.scratch),
            DataType::Int => Self::decode_samples::<i32>(ctx, &mut self.scratch),
            DataType::UInt => Self::decode_samples::<u32>(ctx, &mut self.scratch),
            DataType::Float => Self::decode_samples::<f32>(ctx, &mut self.scratch),
            DataType::Double => Self::decode_samples::<f64>(ctx, &mut self.scratch),
        };
        drop(raw_owned_guard);
        if let Err(err) = dec_res {
            if !mask_buf.is_empty() {
                self.scratch.masks = mask_buf;
                self.scratch.masks_res = mask_res;
            }
            return Err(err);
        }
        if info.n_masks > 0 {
            self.last_decoded_mask = Some((info.n_masks, mask_buf));
            self.last_mask_res = mask_res;
        } else {
            self.last_decoded_mask = None;
            self.last_mask_res.release();
        }
        Ok(out_bytes)
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        if params.predictor != PredictorKind::None {
            return Err(TiffError::InvalidParameter(format!(
                "LERC does not support Predictor={:?}",
                params.predictor
            )));
        }
        let _ = Self::expected_data_type(params)?;
        let _ = strile_geometry(params)?;
        self.pending_params_sync = true;
        Ok(())
    }

    fn pre_encode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        Ok(())
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let (dt, elem_bytes) = Self::expected_data_type(params)?;
        let (width_u32, max_rows) = strile_geometry(params)?;
        let spp_per_plane = if params.planar_config == PlanarConfig::Separate {
            1usize
        } else {
            usize::from(params.samples_per_pixel.max(1))
        };
        #[cfg(target_pointer_width = "64")]
        let row_bytes = (width_u32 as usize) * spp_per_plane * elem_bytes;
        #[cfg(not(target_pointer_width = "64"))]
        let row_bytes = super::checked_product3(
            width_u32 as usize,
            spp_per_plane,
            elem_bytes,
            "LERC row bytes",
        )?;
        let rows_u32 = strip_actual_rows(params.is_tiled, max_rows, input.len(), row_bytes)?;
        let width = width_u32 as usize;
        let rows = rows_u32 as usize;
        let pixel_count = width * rows;
        let total_samples = pixel_count * spp_per_plane;

        let (n_depth, n_bands, n_masks, valid_bytes) = if let Some((nm, ref mask)) =
            self.encode_masks
        {
            let expected_mask = super::checked_product3(pixel_count, nm, 1, "LERC mask count")?;
            if mask.len() != expected_mask || (nm != 1 && nm != spp_per_plane) {
                return Err(TiffError::InvalidParameter(format!(
                    "LERC validity mask expects n_masks in {{1, {spp_per_plane}}} and {expected_mask} bytes"
                )));
            }
            if nm == 1 {
                (spp_per_plane, 1usize, nm, Some(mask.as_slice()))
            } else {
                (1usize, spp_per_plane, nm, Some(mask.as_slice()))
            }
        } else {
            (spp_per_plane, 1usize, 0usize, None)
        };

        let tracker = params.resolved_tracker()?;
        let ctx = LercEncodeCtx {
            width,
            rows,
            n_depth,
            n_bands,
            total_samples,
            lerc_params: self.params,
            n_masks,
            valid_bytes,
            input,
            params,
            tracker: &tracker,
        };
        match dt {
            DataType::Char => Self::encode_samples::<i8>(&ctx, &mut self.scratch, output),
            DataType::Byte => Self::encode_samples::<u8>(&ctx, &mut self.scratch, output),
            DataType::Short => Self::encode_samples::<i16>(&ctx, &mut self.scratch, output),
            DataType::UShort => Self::encode_samples::<u16>(&ctx, &mut self.scratch, output),
            DataType::Int => Self::encode_samples::<i32>(&ctx, &mut self.scratch, output),
            DataType::UInt => Self::encode_samples::<u32>(&ctx, &mut self.scratch, output),
            DataType::Float => Self::encode_samples::<f32>(&ctx, &mut self.scratch, output),
            DataType::Double => Self::encode_samples::<f64>(&ctx, &mut self.scratch, output),
        }
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.last_decoded_mask = None;
        self.last_mask_res.release();
        self.scratch.clear();
    }
}

impl RasterCodec for LercCodec {
    fn handles_predictor_and_swab_internally(&self) -> bool {
        true
    }

    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            tag_ids::LERC_VERSION => {
                let raw = req_i32(value, "TIFFTAG_LERC_VERSION")?;
                self.params.version =
                    lift_codec(CodecVersion::from_c_version(raw), "TIFFTAG_LERC_VERSION")?;
                self.pending_params_sync = true;
                Ok(true)
            }
            tag_ids::LERC_ADD_COMPRESSION => {
                let raw = req_u32(value, "TIFFTAG_LERC_ADD_COMPRESSION")?;
                self.params.add_compression = lift_codec(
                    AddCompression::from_u32(raw),
                    "TIFFTAG_LERC_ADD_COMPRESSION",
                )?;
                self.pending_params_sync = true;
                Ok(true)
            }
            tag_ids::LERC_MAXZERROR => {
                let err = req_f64(value, "TIFFTAG_LERC_MAXZERROR")?;
                if !err.is_finite() || err < 0.0 {
                    return Err(TiffError::InvalidParameter(format!(
                        "invalid TIFFTAG_LERC_MAXZERROR {err}"
                    )));
                }
                self.params.max_z_error = err;
                Ok(true)
            }
            tag_ids::LERC_PARAMETERS => {
                match value {
                    CodecOptionValue::Bytes(bytes) if bytes.len() >= 8 => {
                        let v = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        let a = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
                        let parsed = lift_codec(
                            LercParameters::from_tag_values(&[v, a]),
                            "TIFFTAG_LERC_PARAMETERS",
                        )?;
                        self.params.version = parsed.version;
                        self.params.add_compression = parsed.add_compression;
                    }
                    CodecOptionValue::U64(packed) => {
                        let v = (*packed & 0xFFFF_FFFF) as u32;
                        let a = (*packed >> 32) as u32;
                        let parsed = lift_codec(
                            LercParameters::from_tag_values(&[v, a]),
                            "TIFFTAG_LERC_PARAMETERS",
                        )?;
                        self.params.version = parsed.version;
                        self.params.add_compression = parsed.add_compression;
                    }
                    _ => {
                        let v = req_i32(value, "TIFFTAG_LERC_PARAMETERS")?;
                        self.params.version =
                            lift_codec(CodecVersion::from_c_version(v), "TIFFTAG_LERC_PARAMETERS")?;
                    }
                }
                self.pending_params_sync = false;
                Ok(true)
            }
            tag_ids::ZIPQUALITY | tag_ids::ZSTD_LEVEL => {
                self.params.compression_level = Some(req_i32(value, "LERC compression level")?);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::LERC_VERSION => Some(CodecOptionValue::I32(
                self.params.version.as_u32().cast_signed(),
            )),
            tag_ids::LERC_ADD_COMPRESSION => {
                Some(CodecOptionValue::U32(self.params.add_compression as u32))
            }
            tag_ids::LERC_MAXZERROR => Some(CodecOptionValue::F64(self.params.max_z_error)),
            tag_ids::LERC_PARAMETERS => {
                let vals = self.params.to_tag_values();
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&vals[0].to_le_bytes());
                out.extend_from_slice(&vals[1].to_le_bytes());
                Some(CodecOptionValue::Bytes(out))
            }
            _ => None,
        }
    }

    fn take_post_encode_tags(&mut self) -> Vec<(u32, TagValue)> {
        if self.pending_params_sync {
            self.pending_params_sync = false;
            let vals = self.params.to_tag_values();
            return vec![(tag_ids::LERC_PARAMETERS, TagValue::Longs(vals.to_vec()))];
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lerc_handles_swab_internally_and_rejects_predictor() {
        let mut lerc = LercCodec::new();
        assert!(lerc.handles_predictor_and_swab_internally());

        let mut pred_params = CodecParams::for_strip(compression::LERC, 4, 1, 16, 1).unwrap();
        pred_params.predictor = PredictorKind::Horizontal;
        assert!(lerc.setup_decode(&pred_params).is_err());
        assert!(lerc.setup_encode(&pred_params).is_err());

        // Big-endian roundtrip through Codec (simulating RasterCodec internal swabbing bypass).
        let mut be_params = CodecParams::for_strip(compression::LERC, 4, 1, 32, 1).unwrap();
        be_params.sample_format = SampleFormat::IeeeFp;
        be_params.byte_order = crate::common::ByteOrder::Big;
        let floats = [1.0f32, 2.5, -42.5, 100.25];
        let mut input = Vec::new();
        for f in floats {
            input.extend_from_slice(&f.to_ne_bytes());
        }
        let mut enc = Vec::new();
        lerc.setup_encode(&be_params).unwrap();
        lerc.encode_strip_or_tile(&be_params, &input, &mut enc)
            .unwrap();
        lerc.setup_decode(&be_params).unwrap();
        let mut dec = vec![0u8; input.len()];
        assert_eq!(
            lerc.decode_strip_or_tile(&be_params, &enc, &mut dec)
                .unwrap(),
            input.len()
        );
        assert_eq!(dec, input);
    }

    #[test]
    fn lerc_tracks_cumulated_mask_and_sample_scratch_and_releases_on_cleanup() {
        let mut params = CodecParams::for_strip(compression::LERC, 8, 8, 8, 1).unwrap();
        let mut lerc = LercCodec::new();
        let mask = vec![1u8; 64];
        lerc.set_validity_mask(1, mask).unwrap();
        lerc.set_option(
            tag_ids::LERC_ADD_COMPRESSION,
            &CodecOptionValue::U32(AddCompression::Deflate as u32),
        )
        .unwrap();
        let raw: Vec<u8> = (0..64u8).collect();
        let mut enc = Vec::new();
        lerc.setup_encode(&params).unwrap();
        lerc.encode_strip_or_tile(&params, &raw, &mut enc).unwrap();
        lerc.cleanup();

        // Tight budget rejects when caller already holds part of cumulative tracker.
        params.open_options.max_cumulated_mem_alloc = Some(128 * 1024);
        let tracker = params.resolved_tracker().unwrap();
        params.alloc_tracker = Some(Arc::clone(&tracker));
        let mut caller_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        caller_res.resize(32 * 1024).unwrap();
        let mut dec = vec![0u8; raw.len()];
        lerc.setup_decode(&params).unwrap();
        crate::codecs::test_asserts::assert_alloc_limit(
            lerc.decode_strip_or_tile(&params, &enc, &mut dec),
        );

        // Releasing caller reservation lets secondary blob + mask + scratch fit, and cleanup zeroes usage.
        drop(caller_res);
        assert_eq!(
            lerc.decode_strip_or_tile(&params, &enc, &mut dec).unwrap(),
            raw.len()
        );
        assert!(tracker.used_bytes() > 0);
        lerc.cleanup();
        assert_eq!(tracker.used_bytes(), 0);
    }

    #[test]
    fn lerc_clone_budget_guard_err_and_row_bytes_overflow() {
        let mut lerc = LercCodec::new();
        lerc.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(0.5))
            .unwrap();
        lerc.set_validity_mask(1, vec![1u8; 4]).unwrap();
        let mut cloned = lerc.clone();
        assert_eq!(
            cloned.lerc_parameters().max_z_error.to_bits(),
            0.5_f64.to_bits()
        );

        let params = CodecParams::for_strip(compression::LERC, 2, 2, 8, 1).unwrap();
        let mut enc = Vec::new();
        cloned.setup_encode(&params).unwrap();
        cloned
            .encode_strip_or_tile(&params, &[10, 20, 30, 40], &mut enc)
            .unwrap();
        cloned.setup_decode(&params).unwrap();
        let mut dec = [0u8; 4];
        assert_eq!(
            cloned
                .decode_strip_or_tile(&params, &enc, &mut dec)
                .unwrap(),
            4
        );
        assert_eq!(dec, [10, 20, 30, 40]);

        // OutputBudgetGuard::new rejects pre-allocated output exceeding max_single_mem_alloc (line 318).
        let mut tight = params.clone();
        tight.open_options.max_single_mem_alloc = Some(8);
        let mut oversized_out = Vec::with_capacity(64);
        crate::codecs::test_asserts::assert_alloc_limit(lerc.encode_strip_or_tile(
            &tight,
            &[1, 2, 3, 4],
            &mut oversized_out,
        ));

        // Empty decode/encode buffers fail cleanly at row validation without allocating.
        let mut empty = [];
        crate::codecs::test_asserts::assert_err(
            lerc.decode_strip_or_tile(&params, &[], &mut empty),
            crate::codecs::test_asserts::ExpectedErr::InvalidDims,
        );
        crate::codecs::test_asserts::assert_err(
            lerc.encode_strip_or_tile(&params, &[], &mut Vec::new()),
            crate::codecs::test_asserts::ExpectedErr::InvalidDims,
        );
    }

    #[test]
    fn lerc_budget_failures_for_encode_scratch_output_and_decode_mask() {
        use crate::codecs::test_asserts::{assert_alloc_limit, assert_invalid_param};

        // 1. encode_strip_or_tile `params.resolved_tracker()?` invalid ratio (`L674`).
        let mut codec = LercCodec::new();
        let mut invalid = CodecParams::for_strip(compression::LERC, 4, 1, 8, 1).unwrap();
        invalid.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(codec.encode_strip_or_tile(&invalid, &[1, 2, 3, 4], &mut Vec::new()));

        // 2. encode_samples scratch budget failure (`L319`: total_samples = 32 > cap 16).
        let mut p_enc = CodecParams::for_strip(compression::LERC, 8, 4, 8, 1).unwrap();
        p_enc.open_options.max_single_mem_alloc = Some(16);
        assert_alloc_limit(codec.encode_strip_or_tile(&p_enc, &[0u8; 32], &mut Vec::new()));

        // 3. encode_samples out_guard.reserve_exact failure (`L345`: scratch=32 fits, encoded LERC blob > 32).
        p_enc.open_options.max_single_mem_alloc = Some(32);
        let noisy32: Vec<u8> = (0u8..32)
            .map(|i| i.wrapping_mul(29).wrapping_add(7))
            .collect();
        assert_alloc_limit(codec.encode_strip_or_tile(&p_enc, &noisy32, &mut Vec::new()));

        // 4. decode mask_res.reserve_vec_for_len failure (`L565`):
        //    max_cumulated = 150 passes resolve_with_decompression_budget(128), while held 50 bytes
        //    leaves 100 < 128 for mask_res.
        let p_mask = CodecParams::for_strip(compression::LERC, 16, 8, 8, 1).unwrap();
        let mut enc_codec = LercCodec::new();
        let mut mask = vec![1u8; 128];
        mask[0] = 0;
        enc_codec.set_validity_mask(1, mask).unwrap();
        let mut enc_blob = Vec::new();
        enc_codec.setup_encode(&p_mask).unwrap();
        enc_codec
            .encode_strip_or_tile(&p_mask, &[7u8; 128], &mut enc_blob)
            .unwrap();
        assert!(enc_blob.len() < 100);

        let mut p_mask_tight = p_mask;
        p_mask_tight.open_options.max_cumulated_mem_alloc = Some(150);
        let m_tracker = p_mask_tight.resolved_tracker().unwrap();
        let mut hold = OwnedAllocReservation::zero(Arc::clone(&m_tracker));
        hold.resize(50).unwrap();
        p_mask_tight.alloc_tracker = Some(m_tracker);
        let mut dec_codec = LercCodec::new();
        dec_codec.setup_decode(&p_mask_tight).unwrap();
        assert_alloc_limit(dec_codec.decode_strip_or_tile(
            &p_mask_tight,
            &enc_blob,
            &mut [0u8; 128],
        ));
        drop(hold);
    }
}
