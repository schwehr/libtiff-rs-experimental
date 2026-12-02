// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Scanline, strip, and tile read/write state machine, buffering, predictor/endianness/FillOrder
//! pipelines, and multi-directory [`TiffFile`] container API.

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, OnceLock};

use crate::codecs::ccitt::{
    CcittDecoder, CcittOptions, CcittScheme, FaxFillFunc, FaxMode, Group3Options, Group4Options,
};
use crate::codecs::{Codec, CodecInfo, CodecParams};
use crate::color::{
    ColorMap, ItuLabDecode, PaletteWarning, YCbCrConfig, YCbCrPositioning, YCbCrSubsampling,
};
use crate::common::{
    AllocReservation, AllocTracker, ByteOrder, FillOrder, OpenOptions, OwnedAllocReservation,
    Photometric, PlanarConfig, PredictorKind, Result, SampleFormat, TiffDataType, TiffError,
    TiffIo, compression,
};
use crate::ifd::{ContainerFormat, IfdFile, IfdNode, IfdReadOptions, StrileKind};
use crate::predictor::decode_strip_host_inplace;
use crate::rgba::{
    AlphaPolicy, ExtraSample, Orientation, RasterSource, RgbaImage, RgbaImageHeader,
    rgba_image_ok_with_ink_set,
};
use crate::samples::{c_post_decode_swab_elem_bytes, swab_elem_bytes_unchecked};
use crate::strile::{
    ROWSPERSTRIP_UNSET, StrileArrays, StrileLayout, StrileState, checked_u64_to_tmsize,
};
use crate::tags::values::{
    HOT_SLOT_IMAGELENGTH, HOT_SLOT_IMAGEWIDTH, HOT_SLOT_ORIENTATION, HOT_SLOT_RESOLUTIONUNIT,
    HOT_SLOT_ROWSPERSTRIP, HOT_SLOT_XRESOLUTION, HOT_SLOT_YRESOLUTION, PreparedTagCommit,
    repeat_tag_value_to_spp,
};
use crate::tags::{
    FieldArg, FieldDomain, FieldInfo, FieldRegistry, PerSampleMode, PrintFlags, Rational, TagStore,
    TagValue, tag_ids,
};
use crate::{
    PredictorSpec, decode_stream_to_host_strip, encode_strip_host_to_stream,
    reverse_bits_with_level,
};
use tiff_simd::SimdLevel;

use crate::codec_bridge::{CodecOptionValue, RasterCodec, RasterCodecRegistry};
use crate::tag_sync::{
    RasterOpenMode, codec_option_to_tag_value, ensure_deferred_striles_loaded,
    ensure_ifd_strile_arrays, is_per_sample_tag, is_strile_tag, load_ifd_file_into_state_opts,
    read_strile_entry_or_deferred, sync_state_to_ifd_file, tag_value_to_codec_option,
    validate_and_stage_layout_tag,
};

static BASE_CODEC_REGISTRY: OnceLock<Arc<RasterCodecRegistry>> = OnceLock::new();

fn shared_field_registry() -> Arc<FieldRegistry> {
    FieldRegistry::shared_full()
}

fn shared_codec_registry() -> Arc<RasterCodecRegistry> {
    BASE_CODEC_REGISTRY
        .get_or_init(|| Arc::new(RasterCodecRegistry::with_builtins()))
        .clone()
}

fn validate_open_options(opts: &OpenOptions) -> Result<()> {
    if let Some(ratio) = opts.max_compression_ratio
        && (!ratio.is_finite() || ratio <= 0.0)
    {
        return Err(TiffError::InvalidParameter(format!(
            "max_compression_ratio must be finite and > 0.0, got {ratio}"
        )));
    }
    Ok(())
}

#[cold]
fn vec_alloc_limit_error(needed: usize, elem_bytes: usize) -> TiffError {
    let requested = u64::try_from(needed)
        .ok()
        .and_then(|n| n.checked_mul(elem_bytes as u64))
        .unwrap_or(u64::MAX);
    TiffError::AllocationLimitExceeded {
        requested,
        limit: 0,
    }
}

fn checked_elem_bytes(count: usize, elem_bytes: usize) -> Result<u64> {
    u64::try_from(count)
        .ok()
        .and_then(|n| n.checked_mul(elem_bytes as u64))
        .ok_or(TiffError::Overflow("buffer reservation overflow"))
}

fn try_reserve_vec<T>(buf: &mut Vec<T>, needed: usize) -> Result<()> {
    if buf.capacity() < needed {
        let extra = needed - buf.len();
        if buf.try_reserve_exact(extra).is_err() {
            return Err(vec_alloc_limit_error(needed, size_of::<T>()));
        }
    }
    Ok(())
}

fn reserve_zeroed_with_tracker<'a, T: Default + Clone>(
    tracker: &'a AllocTracker,
    buf: &mut Vec<T>,
    len: usize,
) -> Result<AllocReservation<'a>> {
    let bytes = checked_elem_bytes(buf.capacity().max(len), size_of::<T>())?;
    let guard = tracker.try_alloc(bytes)?;
    try_reserve_vec(buf, len)?;
    buf.resize(len, T::default());
    Ok(guard)
}

fn rollback_vec_owned<T>(
    buf: &mut Vec<T>,
    res: &mut OwnedAllocReservation,
    prev_len: usize,
    prev_cap: usize,
) {
    buf.truncate(prev_len);
    if prev_cap == 0 {
        release_vec_owned(buf, res);
    } else if buf.capacity() != prev_cap {
        buf.shrink_to(prev_cap);
        if sync_vec_capacity_owned(buf, res).is_err() {
            release_vec_owned(buf, res);
        }
    }
}

fn prepare_capacity_owned(
    cur_cap: usize,
    needed_len: usize,
    elem_bytes: usize,
    res: &mut OwnedAllocReservation,
) -> Result<bool> {
    if cur_cap >= needed_len {
        let cur_cap_bytes = checked_elem_bytes(cur_cap, elem_bytes)?;
        if res.bytes() < cur_cap_bytes {
            res.resize(cur_cap_bytes)?;
        }
        return Ok(true);
    }
    let target_bytes = checked_elem_bytes(needed_len, elem_bytes)?;
    res.resize(target_bytes)?;
    Ok(false)
}

fn reserve_capacity_owned<T>(
    buf: &mut Vec<T>,
    res: &mut OwnedAllocReservation,
    needed_len: usize,
) -> Result<()> {
    let elem_bytes = size_of::<T>();
    if prepare_capacity_owned(buf.capacity(), needed_len, elem_bytes, res)? {
        return Ok(());
    }
    if let Err(err) = try_reserve_vec(buf, needed_len) {
        let prev_cap_bytes = (buf.capacity() as u64).saturating_mul(elem_bytes as u64);
        drop(res.resize(prev_cap_bytes));
        return Err(err);
    }
    sync_vec_capacity_owned(buf, res)
}

fn reserve_len_owned<T: Default + Clone>(
    buf: &mut Vec<T>,
    res: &mut OwnedAllocReservation,
    len: usize,
) -> Result<()> {
    reserve_capacity_owned(buf, res, len)?;
    buf.resize(len, T::default());
    Ok(())
}

fn release_vec_owned<T>(buf: &mut Vec<T>, res: &mut OwnedAllocReservation) {
    *buf = Vec::new();
    res.release_all();
}

fn sync_vec_capacity_owned<T>(buf: &mut Vec<T>, res: &mut OwnedAllocReservation) -> Result<()> {
    let sync_res = match checked_elem_bytes(buf.capacity(), size_of::<T>()) {
        Ok(cap_bytes) => res.resize(cap_bytes),
        Err(err) => Err(err),
    };
    if let Err(err) = sync_res {
        *buf = Vec::new();
        res.release_all();
        return Err(err);
    }
    Ok(())
}

fn reserve_cached_strile_tag(
    tracker: &Arc<AllocTracker>,
    req_bytes: u64,
) -> Option<OwnedAllocReservation> {
    let mut res = OwnedAllocReservation::zero(Arc::clone(tracker));
    res.resize(req_bytes).ok()?;
    Some(res)
}

fn set_field_ref_checked(
    tags: &mut TagStore,
    registry: &FieldRegistry,
    tag: u32,
    value: TagValue,
    tracker: &AllocTracker,
) -> Result<()> {
    if !tags.set_field_with_ref(registry, tag, value, Some(tracker))? {
        return Err(TiffError::InvalidTag(
            u16::try_from(tag).unwrap_or(u16::MAX),
        ));
    }
    Ok(())
}

fn prepare_field_ref_checked(
    tags: &TagStore,
    registry: &FieldRegistry,
    tag: u32,
    value: TagValue,
    tracker: &AllocTracker,
) -> Result<PreparedTagCommit> {
    tags.prepare_field_for_commit(registry, tag, value, Some(tracker))?
        .ok_or(TiffError::InvalidTag(
            u16::try_from(tag).unwrap_or(u16::MAX),
        ))
}

#[cfg(test)]
fn strile_tag_value_bytes(val: &TagValue) -> u64 {
    match val {
        TagValue::Long8s(v) => (v.len() as u64).saturating_mul(8),
        TagValue::Longs(v) => (v.len() as u64).saturating_mul(4),
        _ => 0,
    }
}

fn strile_tag_entry_u64(val: &TagValue, idx: usize) -> Option<u64> {
    match val {
        TagValue::Long8s(v) => v.get(idx).copied(),
        TagValue::Longs(v) => v.get(idx).copied().map(u64::from),
        _ => None,
    }
}

const fn clone_layout_scalars(src: &StrileLayout) -> StrileLayout {
    StrileLayout {
        image_width: src.image_width,
        image_length: src.image_length,
        image_depth: src.image_depth,
        tile_width: src.tile_width,
        tile_length: src.tile_length,
        tile_depth: src.tile_depth,
        is_tiled: src.is_tiled,
        rows_per_strip: src.rows_per_strip,
        samples_per_pixel: src.samples_per_pixel,
        bits_per_sample: src.bits_per_sample,
        planar_config: src.planar_config,
        photometric: src.photometric,
        ycbcr_subsampling: src.ycbcr_subsampling,
        compression: src.compression,
        is_upsampled: src.is_upsampled,
        strip_chop: src.strip_chop,
        arrays: StrileArrays::new(),
    }
}

fn apply_layout_scalars(dst: &mut StrileLayout, src: &StrileLayout) {
    dst.image_width = src.image_width;
    dst.image_length = src.image_length;
    dst.image_depth = src.image_depth;
    dst.tile_width = src.tile_width;
    dst.tile_length = src.tile_length;
    dst.tile_depth = src.tile_depth;
    dst.is_tiled = src.is_tiled;
    dst.rows_per_strip = src.rows_per_strip;
    dst.samples_per_pixel = src.samples_per_pixel;
    dst.bits_per_sample = src.bits_per_sample;
    dst.planar_config = src.planar_config;
    dst.photometric = src.photometric;
    dst.ycbcr_subsampling = src.ycbcr_subsampling;
    dst.compression = src.compression;
    dst.is_upsampled = src.is_upsampled;
    dst.strip_chop = src.strip_chop;
}

#[allow(clippy::struct_excessive_bools)]
struct AutoGrowSnapshot {
    auto_grow: bool,
    image_length: u32,
    tags_dirty: bool,
    strile_arrays_initialized: bool,
    committed_len: usize,
    committed_cap: usize,
    arrays_allocated: bool,
    arrays_len: usize,
    per_plane: u32,
    img_len_tag: Option<TagValue>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripBufState {
    Empty,
    ReadStrip(u32),
    ReadStripDirect(u32),
    WriteStrip { strip: u32, dirty: bool },
}

#[derive(Clone, Copy)]
struct DirectScanlineCtx {
    row_bytes: usize,
    image_width: u32,
    image_length: u32,
    rows_per_strip: u32,
    strips_per_plane: u32,
    bits_per_sample: u16,
    samples_per_pixel: u16,
    is_separate: bool,
    tracker_uncapped: bool,
    last_strip: u32,
    last_sample: u16,
    last_strip_off: u64,
    last_strip_start_row: u32,
    last_strip_end_row: u32,
}

#[derive(Clone, Copy, Default)]
enum DirectScanlineState {
    #[default]
    Unchecked,
    Unsupported,
    Active(DirectScanlineCtx),
}

#[inline]
const fn is_runtime_pseudo_tag(tag: u32) -> bool {
    tag >= 65536 || tag == tag_ids::JBIGOPTIONS || tag == tag_ids::PERSAMPLE
}

const PERSAMPLE_EXPANDED_TAGS: [u32; 6] = [
    tag_ids::BITSPERSAMPLE,
    tag_ids::MINSAMPLEVALUE,
    tag_ids::MAXSAMPLEVALUE,
    tag_ids::SAMPLEFORMAT,
    tag_ids::SMINSAMPLEVALUE,
    tag_ids::SMAXSAMPLEVALUE,
];

#[derive(Clone, Copy, Default)]
struct ScanlineCache {
    valid: bool,
    strip: u32,
    sample: u16,
    start_row: u32,
    end_row: u32,
    row_bytes: usize,
    direct_strip_off: u64,
}

impl ScanlineCache {
    const fn invalidate(&mut self) {
        self.valid = false;
    }
}

#[derive(Clone)]
struct CachedSliceCtx {
    params: CodecParams,
    user_row_bytes: usize,
    needs_swab: bool,
    pred_spec: PredictorSpec,
}

struct CachedStrileTag {
    value: TagValue,
    _res: OwnedAllocReservation,
}

#[allow(clippy::struct_excessive_bools)]
struct DirectoryRasterState {
    tags: TagStore,
    layout: StrileLayout,
    fill_order: FillOrder,
    sample_format: SampleFormat,
    predictor: PredictorKind,
    rgba_header: RgbaImageHeader,
    active_codec: Option<Box<dyn RasterCodec>>,
    pending_codec_options: Vec<(u32, CodecOptionValue)>,
    pending_codec_opts_res: OwnedAllocReservation,
    codec_decode_ready: bool,
    codec_encode_ready: bool,
    ojpeg_prepared: bool,
    uses_builtin_dump_codec: bool,
    raw_buf: Vec<u8>,
    raw_buf_res: OwnedAllocReservation,
    strip_buf: Vec<u8>,
    strip_buf_res: OwnedAllocReservation,
    pred_scratch: Vec<u8>,
    pred_scratch_res: OwnedAllocReservation,
    enc_scratch: Vec<u8>,
    enc_scratch_res: OwnedAllocReservation,
    cached_strile_offsets: OnceLock<CachedStrileTag>,
    cached_strile_counts: OnceLock<CachedStrileTag>,
    cached_slice_ctx: Option<CachedSliceCtx>,
    scanline_cache: ScanlineCache,
    direct_scanline: DirectScanlineState,
    inferred_ycbcr_subsampling: Option<[u16; 2]>,
    custom_buf_size: Option<usize>,
    cur_strip: Option<u32>,
    buf_state: StripBufState,
    cur_row: u32,
    cur_tile: u32,
    write_buf_populated_rows: u32,
    committed_strips: Vec<bool>,
    committed_strips_res: OwnedAllocReservation,
    tags_dirty: bool,
    strile_dirty: bool,
    strile_arrays_initialized: bool,
    deferred_strile_mode: bool,
    writing_started: bool,
    strip_chop_applied: bool,
    auto_grow_image_length: bool,
    ojpeg_jif_only: bool,
    tags_payload_res: OwnedAllocReservation,
}

impl DirectoryRasterState {
    fn blank(domain: FieldDomain, tracker: &Arc<AllocTracker>, strip_chop: bool) -> Self {
        let mut layout = StrileLayout {
            strip_chop,
            ..StrileLayout::default()
        };
        layout.arrays.set_tracker(Arc::clone(tracker));
        Self {
            tags: TagStore::new(domain),
            layout,
            fill_order: FillOrder::Msb2Lsb,
            sample_format: SampleFormat::Uint,
            predictor: PredictorKind::None,
            rgba_header: RgbaImageHeader::new_rgb(0, 0, 1),
            active_codec: None,
            pending_codec_options: Vec::new(),
            pending_codec_opts_res: OwnedAllocReservation::zero(Arc::clone(tracker)),
            codec_decode_ready: false,
            codec_encode_ready: false,
            ojpeg_prepared: false,
            uses_builtin_dump_codec: false,
            raw_buf: Vec::new(),
            raw_buf_res: OwnedAllocReservation::zero(Arc::clone(tracker)),
            strip_buf: Vec::new(),
            strip_buf_res: OwnedAllocReservation::zero(Arc::clone(tracker)),
            pred_scratch: Vec::new(),
            pred_scratch_res: OwnedAllocReservation::zero(Arc::clone(tracker)),
            enc_scratch: Vec::new(),
            enc_scratch_res: OwnedAllocReservation::zero(Arc::clone(tracker)),
            cached_strile_offsets: OnceLock::new(),
            cached_strile_counts: OnceLock::new(),
            cached_slice_ctx: None,
            scanline_cache: ScanlineCache::default(),
            direct_scanline: DirectScanlineState::Unchecked,
            inferred_ycbcr_subsampling: None,
            custom_buf_size: None,
            cur_strip: None,
            buf_state: StripBufState::Empty,
            cur_row: u32::MAX,
            cur_tile: u32::MAX,
            write_buf_populated_rows: 0,
            committed_strips: Vec::new(),
            committed_strips_res: OwnedAllocReservation::zero(Arc::clone(tracker)),
            tags_dirty: false,
            strile_dirty: false,
            strile_arrays_initialized: false,
            deferred_strile_mode: false,
            writing_started: false,
            strip_chop_applied: false,
            auto_grow_image_length: false,
            ojpeg_jif_only: false,
            tags_payload_res: OwnedAllocReservation::zero(Arc::clone(tracker)),
        }
    }

    #[inline]
    fn clear_read_buf_state(&mut self) {
        if matches!(
            self.buf_state,
            StripBufState::ReadStrip(_) | StripBufState::ReadStripDirect(_)
        ) {
            self.buf_state = StripBufState::Empty;
        }
    }

    #[inline]
    fn invalidate_scanline_caches(&mut self) {
        self.scanline_cache.invalidate();
    }

    #[inline]
    fn invalidate_slice_caches(&mut self) {
        self.scanline_cache.invalidate();
        self.direct_scanline = DirectScanlineState::Unchecked;
        self.cached_slice_ctx = None;
    }

    #[inline]
    fn invalidate_caches_after_layout_change(&mut self) {
        if !matches!(self.buf_state, StripBufState::Empty) {
            self.clear_read_buf_state();
        }
        if self.codec_decode_ready || self.codec_encode_ready {
            self.codec_decode_ready = false;
            self.codec_encode_ready = false;
        }
        if self.scanline_cache.valid
            || !matches!(self.direct_scanline, DirectScanlineState::Unchecked)
            || self.cached_slice_ctx.is_some()
        {
            self.invalidate_slice_caches();
        }
    }

    #[inline]
    fn can_use_hot_scalar(&self, is_write: bool, registry: &FieldRegistry) -> bool {
        is_write && !self.writing_started && !registry.has_overrides()
    }

    #[inline]
    fn hot_resolution_slot(&self, tag: u32) -> Option<usize> {
        match tag {
            tag_ids::XRESOLUTION => Some(HOT_SLOT_XRESOLUTION),
            tag_ids::YRESOLUTION if self.uses_builtin_dump_codec || self.active_codec.is_none() => {
                Some(HOT_SLOT_YRESOLUTION)
            }
            _ => None,
        }
    }

    #[inline]
    fn try_hot_u32(
        &mut self,
        is_write: bool,
        registry: &FieldRegistry,
        tag: u32,
        val: u32,
    ) -> bool {
        if !self.can_use_hot_scalar(is_write, registry) || val == 0 {
            return false;
        }
        match tag {
            tag_ids::IMAGEWIDTH if self.tags.try_update_hot_u32(HOT_SLOT_IMAGEWIDTH, val) => {
                self.layout.image_width = val;
                self.rgba_header.width = val;
            }
            tag_ids::IMAGELENGTH if self.tags.try_update_hot_u32(HOT_SLOT_IMAGELENGTH, val) => {
                self.layout.image_length = val;
                self.rgba_header.height = val;
                if self.layout.rows_per_strip == ROWSPERSTRIP_UNSET {
                    self.rgba_header.rows_per_strip = val;
                }
                self.auto_grow_image_length = false;
            }
            tag_ids::ROWSPERSTRIP if self.tags.try_update_hot_u32(HOT_SLOT_ROWSPERSTRIP, val) => {
                self.layout.rows_per_strip = val;
                self.rgba_header.rows_per_strip = if val == ROWSPERSTRIP_UNSET {
                    self.layout.image_length
                } else {
                    val
                };
            }
            _ => return false,
        }
        self.tags_dirty = true;
        self.invalidate_caches_after_layout_change();
        true
    }

    #[inline]
    fn try_hot_rational(
        &mut self,
        is_write: bool,
        registry: &FieldRegistry,
        tag: u32,
        val: Rational,
    ) -> bool {
        if !self.can_use_hot_scalar(is_write, registry) {
            return false;
        }
        let Some(slot) = self.hot_resolution_slot(tag) else {
            return false;
        };
        if !self.tags.try_update_hot_rational(slot, val) {
            return false;
        }
        self.tags_dirty = true;
        true
    }

    #[inline]
    fn try_hot_f64(
        &mut self,
        is_write: bool,
        registry: &FieldRegistry,
        tag: u32,
        val: f64,
    ) -> bool {
        if !self.can_use_hot_scalar(is_write, registry) {
            return false;
        }
        let Some(slot) = self.hot_resolution_slot(tag) else {
            return false;
        };
        if !matches!(self.tags.try_update_hot_f64_rational(slot, val), Ok(true)) {
            return false;
        }
        self.tags_dirty = true;
        true
    }

    #[inline]
    fn try_hot_u16(
        &mut self,
        is_write: bool,
        registry: &FieldRegistry,
        tag: u32,
        val: u16,
    ) -> bool {
        if !self.can_use_hot_scalar(is_write, registry) {
            return false;
        }
        match tag {
            tag_ids::ORIENTATION => {
                let Ok(orient) = Orientation::from_u16(val) else {
                    return false;
                };
                if !self.tags.try_update_hot_u16(HOT_SLOT_ORIENTATION, val) {
                    return false;
                }
                self.rgba_header.orientation = orient;
            }
            tag_ids::RESOLUTIONUNIT
                if (1..=3).contains(&val)
                    && (self.uses_builtin_dump_codec || self.active_codec.is_none()) =>
            {
                if !self.tags.try_update_hot_u16(HOT_SLOT_RESOLUTIONUNIT, val) {
                    return false;
                }
            }
            _ => return false,
        }
        self.tags_dirty = true;
        true
    }

    fn release_scratch_buffers(&mut self) {
        self.invalidate_slice_caches();
        self.buf_state = StripBufState::Empty;
        release_vec_owned(&mut self.raw_buf, &mut self.raw_buf_res);
        release_vec_owned(&mut self.strip_buf, &mut self.strip_buf_res);
        release_vec_owned(&mut self.pred_scratch, &mut self.pred_scratch_res);
        release_vec_owned(&mut self.enc_scratch, &mut self.enc_scratch_res);
        self.cached_strile_offsets = OnceLock::new();
        self.cached_strile_counts = OnceLock::new();
    }

    fn release_all_budgets(&mut self) {
        self.release_scratch_buffers();
        release_vec_owned(&mut self.committed_strips, &mut self.committed_strips_res);
        self.layout.arrays.release_budget();
        self.tags_payload_res.release_all();
        self.pending_codec_opts_res.release_all();
    }

    fn pending_codec_options_bytes(opts: &[(u32, CodecOptionValue)]) -> u64 {
        opts.iter().fold(0u64, |acc, (_, opt)| {
            let add = match opt {
                CodecOptionValue::Bytes(b) => u64::try_from(b.len()).unwrap_or(u64::MAX),
                _ => 0,
            };
            acc.saturating_add(add)
        })
    }

    fn sync_pending_codec_opts_res(&mut self) -> Result<()> {
        let next_bytes = Self::pending_codec_options_bytes(&self.pending_codec_options);
        if next_bytes != self.pending_codec_opts_res.bytes() {
            self.pending_codec_opts_res.resize_aggregate(next_bytes)?;
        }
        Ok(())
    }

    fn ink_set(&self) -> u16 {
        self.tags
            .get_field_defaulted(tag_ids::INKSET)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1)
    }

    fn sync_strile_cache(&mut self) {
        self.cached_strile_offsets = OnceLock::new();
        self.cached_strile_counts = OnceLock::new();
    }

    fn update_strile_cache_entry(&mut self, strile: u32, offset: u64, byte_count: u64) {
        let idx = strile as usize;
        update_strile_cache_slot(&mut self.cached_strile_offsets, idx, offset);
        update_strile_cache_slot(&mut self.cached_strile_counts, idx, byte_count);
    }

    fn validate_strile_range(&self, strile: u32, is_tiled: bool) -> Result<()> {
        let total = if is_tiled {
            self.layout.number_of_tiles()?
        } else {
            self.layout.number_of_strips()?
        };
        if strile >= total {
            let kind = if is_tiled { "tile" } else { "strip" };
            return Err(TiffError::OutOfBounds(format!(
                "{kind} {strile} out of range (total {total})"
            )));
        }
        Ok(())
    }

    fn expected_rows_in_strip(&self, strip: u32) -> u32 {
        let per_plane = self.layout.strips_per_plane().unwrap_or(1).max(1);
        let strip_in_plane = strip % per_plane;
        let start_row = strip_in_plane.saturating_mul(self.layout.rows_per_strip);
        let remaining = self.layout.image_length.saturating_sub(start_row);
        remaining.min(self.layout.rows_per_strip)
    }

    fn plane_for_strile(&self, strile: u32, is_tiled: bool) -> u16 {
        if self.layout.planar_config == PlanarConfig::Contig {
            return 0;
        }
        let per_plane = if is_tiled {
            self.layout.tiles_per_plane()
        } else {
            self.layout.strips_per_plane()
        }
        .unwrap_or(1)
        .max(1);
        u16::try_from(strile / per_plane).unwrap_or(u16::MAX)
    }

    fn strile_rows_and_plane(&self, strile: u32, is_tiled: bool) -> (u32, u16) {
        let rows = if is_tiled {
            let effective_depth = self.layout.tile_depth.min(self.layout.image_depth.max(1));
            self.layout.tile_length.saturating_mul(effective_depth)
        } else {
            self.expected_rows_in_strip(strile)
        };
        (rows, self.plane_for_strile(strile, is_tiled))
    }

    fn codec_user_row_bytes_for_width(&self, width: u32) -> Result<Option<u64>> {
        if let Some(codec) = &self.active_codec
            && let Some(res) = codec.effective_user_row_bytes_for_width(&self.layout, width)
        {
            return res.map(Some);
        }
        Ok(None)
    }

    fn codec_user_row_bytes(&self) -> Result<Option<u64>> {
        let width = if self.layout.is_tiled {
            self.layout.tile_width
        } else {
            self.layout.image_width
        };
        self.codec_user_row_bytes_for_width(width)
    }

    fn disk_row_bytes_64(&self) -> Result<u64> {
        if self.layout.is_tiled {
            self.layout.tile_row_size64()
        } else {
            self.layout.scanline_size64()
        }
    }

    fn effective_user_row_bytes(&self) -> Result<usize> {
        let bytes = if let Some(urb) = self.codec_user_row_bytes()? {
            urb
        } else {
            self.disk_row_bytes_64()?
        };
        checked_u64_to_tmsize(bytes)
    }

    fn scaled_user_row_bytes(
        &self,
        width: u32,
        nrows: u32,
        include_depth: bool,
        ctx: &'static str,
    ) -> Result<Option<u64>> {
        let Some(urb) = self.codec_user_row_bytes_for_width(width)? else {
            return Ok(None);
        };
        let rows_bytes = checked_mul_u64(urb, u64::from(nrows), ctx)?;
        if include_depth {
            if self.layout.tile_depth == 0 {
                return Err(TiffError::InvalidDimensions(String::from(
                    "tile_depth must be >= 1",
                )));
            }
            Ok(Some(checked_mul_u64(
                rows_bytes,
                u64::from(self.layout.effective_tile_depth()),
                ctx,
            )?))
        } else {
            Ok(Some(rows_bytes))
        }
    }

    fn scanline_size64(&self) -> Result<u64> {
        if let Some(urb) = self.codec_user_row_bytes_for_width(self.layout.image_width)? {
            return Ok(urb);
        }
        self.layout.scanline_size64()
    }

    fn raster_scanline_size64(&self) -> Result<u64> {
        if let Some(urb) = self.codec_user_row_bytes_for_width(self.layout.image_width)? {
            return match self.layout.planar_config {
                PlanarConfig::Contig => Ok(urb),
                PlanarConfig::Separate => checked_mul_u64(
                    urb,
                    u64::from(self.layout.samples_per_pixel),
                    "raster_scanline_size64",
                ),
            };
        }
        self.layout.raster_scanline_size64()
    }

    fn strip_size64(&self) -> Result<u64> {
        let rps = self.layout.rows_per_strip.min(self.layout.image_length);
        if let Some(sz) =
            self.scaled_user_row_bytes(self.layout.image_width, rps, false, "strip_size64")?
        {
            return Ok(sz);
        }
        self.layout.strip_size64()
    }

    fn vstrip_size64(&self, nrows: u32) -> Result<u64> {
        if let Some(sz) =
            self.scaled_user_row_bytes(self.layout.image_width, nrows, false, "vstrip_size64")?
        {
            return Ok(sz);
        }
        self.layout.vstrip_size64(nrows)
    }

    fn vstrip_size(&self, nrows: u32) -> Result<usize> {
        checked_u64_to_tmsize(self.vstrip_size64(nrows)?)
    }

    fn tile_row_size64(&self) -> Result<u64> {
        if let Some(urb) = self.codec_user_row_bytes_for_width(self.layout.tile_width)? {
            return Ok(urb);
        }
        self.layout.tile_row_size64()
    }

    fn tile_size64(&self) -> Result<u64> {
        if let Some(sz) = self.scaled_user_row_bytes(
            self.layout.tile_width,
            self.layout.tile_length,
            true,
            "tile_size64",
        )? {
            return Ok(sz);
        }
        self.layout.tile_size64()
    }

    fn vtile_size64(&self, nrows: u32) -> Result<u64> {
        if let Some(sz) =
            self.scaled_user_row_bytes(self.layout.tile_width, nrows, true, "vtile_size64")?
        {
            return Ok(sz);
        }
        self.layout.vtile_size64(nrows)
    }

    fn default_strile_buffer_size(&self) -> Result<usize> {
        if self.layout.is_tiled {
            checked_u64_to_tmsize(self.tile_size64()?)
        } else {
            checked_u64_to_tmsize(self.strip_size64()?)
        }
    }

    fn expected_strile_uncompressed_bytes(&self, strile: u32, is_tiled: bool) -> Result<usize> {
        self.validate_strile_range(strile, is_tiled)?;
        if is_tiled {
            if let Some(urb) = self.codec_user_row_bytes()? {
                let slice_bytes =
                    checked_mul_u64(urb, u64::from(self.layout.tile_length), "tile_size64")?;
                let total = checked_mul_u64(
                    slice_bytes,
                    u64::from(self.layout.effective_tile_depth()),
                    "tile_size64",
                )?;
                return checked_u64_to_tmsize(total);
            }
            return self.layout.capped_tile_size();
        }
        let rows = self.expected_rows_in_strip(strile);
        self.vstrip_size(rows)
    }

    fn tile_slice_expected_bytes(&self, is_tiled: bool) -> Option<usize> {
        let effective_depth = self.layout.tile_depth.min(self.layout.image_depth.max(1));
        if !is_tiled || effective_depth <= 1 {
            return None;
        }
        let bytes =
            if let Ok(Some(urb)) = self.codec_user_row_bytes_for_width(self.layout.tile_width) {
                urb.checked_mul(u64::from(self.layout.tile_length))?
            } else {
                self.layout.tile_slice_size64().ok()?
            };
        checked_u64_to_tmsize(bytes).ok()
    }

    fn needs_sample_swab(&self, byte_order: ByteOrder) -> bool {
        if byte_order == ByteOrder::native() {
            return false;
        }
        c_post_decode_swab_elem_bytes(self.layout.bits_per_sample, self.sample_format) > 1
    }

    fn build_codec_params(
        &self,
        byte_order: ByteOrder,
        open_opts: &OpenOptions,
        tracker: Arc<AllocTracker>,
        disk_row_bytes: usize,
    ) -> CodecParams {
        CodecParams {
            compression: self.layout.compression,
            image_width: self.layout.image_width,
            image_length: self.layout.image_length,
            rows_per_strip: self.layout.rows_per_strip,
            tile_width: self.layout.tile_width,
            tile_length: self.layout.tile_length,
            is_tiled: self.layout.is_tiled,
            bits_per_sample: self.layout.bits_per_sample,
            samples_per_pixel: self.layout.samples_per_pixel,
            planar_config: self.layout.planar_config,
            fill_order: self.fill_order,
            byte_order,
            photometric: self.layout.photometric,
            sample_format: self.sample_format,
            predictor: self.predictor,
            row_bytes: disk_row_bytes,
            open_options: open_opts.clone(),
            alloc_tracker: Some(tracker),
        }
    }

    fn ensure_slice_codec_ctx(
        &mut self,
        byte_order: ByteOrder,
        open_opts: &OpenOptions,
        tracker: &Arc<AllocTracker>,
    ) -> CachedSliceCtx {
        if let Some(ctx) = &self.cached_slice_ctx {
            return ctx.clone();
        }
        let disk_rb = checked_u64_to_tmsize(self.disk_row_bytes_64().unwrap_or(0)).unwrap_or(0);
        let user_row_bytes = match self.codec_user_row_bytes() {
            Ok(Some(urb)) => checked_u64_to_tmsize(urb).unwrap_or(disk_rb),
            _ => disk_rb,
        };
        let params = self.build_codec_params(byte_order, open_opts, Arc::clone(tracker), disk_rb);
        let needs_swab = self.needs_sample_swab(byte_order);
        let pred_spec = PredictorSpec::new(
            self.predictor,
            self.layout.bits_per_sample,
            usize::from(self.layout.samples_per_pixel),
            self.layout.planar_config,
            self.sample_format,
            byte_order,
        );
        let ctx = CachedSliceCtx {
            params,
            user_row_bytes,
            needs_swab,
            pred_spec,
        };
        self.cached_slice_ctx = Some(ctx.clone());
        ctx
    }

    fn sync_ycbcr_upsampled(&mut self) {
        let is_rgb_color_mode = matches!(
            self.layout.compression,
            compression::JPEG | compression::OJPEG
        ) && self.layout.photometric == Photometric::YCbCr
            && self.layout.planar_config == PlanarConfig::Contig
            && self
                .active_codec
                .as_ref()
                .and_then(|c| c.get_option(tag_ids::JPEGCOLORMODE))
                .and_then(|v| v.as_i32())
                == Some(crate::codecs::jpeg::JPEGCOLORMODE_RGB);
        self.layout.is_upsampled = is_rgb_color_mode;
    }

    #[inline]
    fn update_rgba_header_for_tag(&mut self, tag: u32, simd_level: SimdLevel) {
        match tag {
            tag_ids::IMAGEWIDTH => {
                self.rgba_header.width = self.layout.image_width;
            }
            tag_ids::IMAGELENGTH => {
                self.rgba_header.height = self.layout.image_length;
                if self.layout.rows_per_strip == ROWSPERSTRIP_UNSET {
                    self.rgba_header.rows_per_strip = self.layout.image_length;
                }
            }
            tag_ids::ROWSPERSTRIP => {
                self.rgba_header.rows_per_strip =
                    if self.layout.rows_per_strip == ROWSPERSTRIP_UNSET {
                        self.layout.image_length
                    } else {
                        self.layout.rows_per_strip
                    };
            }
            tag_ids::TILEWIDTH => {
                self.rgba_header.tile_width = self.layout.tile_width;
                self.rgba_header.is_tiled = self.layout.is_tiled;
            }
            tag_ids::TILELENGTH => {
                self.rgba_header.tile_length = self.layout.tile_length;
                self.rgba_header.is_tiled = self.layout.is_tiled;
            }
            tag_ids::IMAGEDEPTH | tag_ids::TILEDEPTH => {
                self.rgba_header.image_depth = self.layout.image_depth.max(1);
                self.rgba_header.tile_depth = self.layout.effective_tile_depth();
            }
            tag_ids::SAMPLESPERPIXEL => {
                self.rgba_header.samples_per_pixel = self.layout.samples_per_pixel;
            }
            tag_ids::PLANARCONFIG => {
                self.rgba_header.planar_config = self.layout.planar_config;
            }
            tag_ids::ORIENTATION => {
                self.rgba_header.orientation = self
                    .tags
                    .get_field(tag_ids::ORIENTATION)
                    .and_then(TagValue::first_u64)
                    .and_then(|v| u16::try_from(v).ok())
                    .and_then(|v| Orientation::from_u16(v).ok())
                    .unwrap_or(Orientation::TopLeft);
            }
            tag_ids::BITSPERSAMPLE | tag_ids::SAMPLEFORMAT
                if !self.tags.has_field(tag_ids::COLORMAP) =>
            {
                let (bps, fmt) = resolve_rgba_sample_type(self);
                self.rgba_header.bits_per_sample = bps;
                self.rgba_header.sample_format = fmt;
            }
            tag_ids::FILLORDER | tag_ids::PREDICTOR | tag_ids::INKSET => {}
            _ => sync_rgba_header_state(self, simd_level),
        }
    }

    fn refresh_active_codec(
        &mut self,
        codec_registry: &RasterCodecRegistry,
        tracker: &Arc<AllocTracker>,
        fax_fill_func: Option<FaxFillFunc>,
        custom_none_overrides: usize,
    ) -> Result<()> {
        self.clear_read_buf_state();
        self.invalidate_slice_caches();
        self.active_codec = None;
        self.uses_builtin_dump_codec = false;
        self.codec_decode_ready = false;
        self.codec_encode_ready = false;
        self.ojpeg_prepared = false;
        let scheme = self.layout.compression;
        let mut codec = codec_registry.create_codec(scheme)?;
        if scheme != compression::NONE {
            if let Some(fill) = fax_fill_func {
                drop(codec.set_option(
                    tag_ids::FAXFILLFUNC,
                    &CodecOptionValue::FaxFillFunc(Some(fill)),
                ));
            }
            for (tag, val) in self.tags.iter() {
                let tag_u32 = u32::from(tag);
                if tag_u32 == tag_ids::JPEGTABLES {
                    if scheme == compression::JPEG
                        && let TagValue::Bytes(b) | TagValue::Undefined(b) = val
                        && let Err(err @ TiffError::AllocationLimitExceeded { .. }) =
                            codec.set_bytes_option_tracked(tag_ids::JPEGTABLES, b, false, tracker)
                    {
                        return Err(err);
                    }
                    continue;
                }
                if matches!(val, TagValue::Bytes(_) | TagValue::Undefined(_))
                    && !is_codec_observed_tag(tag_u32)
                {
                    continue;
                }
                if let Some(opt) = tag_value_to_codec_option(tag_u32, val) {
                    drop(codec.set_option(tag_u32, &opt));
                }
            }
            for (tag, opt) in &self.pending_codec_options {
                if *tag == tag_ids::JPEGTABLES {
                    if scheme == compression::JPEG
                        && let CodecOptionValue::Bytes(b) = opt
                        && let Err(err @ TiffError::AllocationLimitExceeded { .. }) =
                            codec.set_bytes_option_tracked(*tag, b, false, tracker)
                    {
                        return Err(err);
                    }
                } else {
                    drop(codec.set_option(*tag, opt));
                }
            }
        }
        self.active_codec = Some(codec);
        self.uses_builtin_dump_codec = scheme == compression::NONE && custom_none_overrides == 0;
        Ok(())
    }

    fn get_non_strile_field(&self, tracker: &AllocTracker, tag: u32) -> Option<Cow<'_, TagValue>> {
        if tag == tag_ids::PERSAMPLE {
            return Some(Cow::Owned(TagValue::Shorts(vec![
                self.tags.persample_mode() as u16,
            ])));
        }
        if matches!(tag, tag_ids::LERC_PARAMETERS | tag_ids::JPEGTABLES)
            && let Some(codec) = &self.active_codec
            && let Some(opt) = codec.get_option(tag)
            && let Some(tv) = codec_option_to_tag_value(tag, &opt)
        {
            return Some(Cow::Owned(tv));
        }
        if let Some(val) = self.tags.get_field(tag) {
            return Some(Cow::Borrowed(val));
        }
        if tag == tag_ids::YCBCRSUBSAMPLING
            && self.layout.compression == compression::OJPEG
            && let Some(sub) = self.inferred_ycbcr_subsampling
        {
            tracker.check_single(4).ok()?;
            return Some(Cow::Owned(TagValue::Shorts(vec![sub[0], sub[1]])));
        }
        if let Some(codec) = &self.active_codec
            && let Some(opt) = codec.get_option(tag)
            && let Some(tv) = codec_option_to_tag_value(tag, &opt)
        {
            return Some(Cow::Owned(tv));
        }
        None
    }

    fn check_writing_started_mutable(
        &self,
        registry: &FieldRegistry,
        tag: u32,
        dt: Option<TiffDataType>,
    ) -> Result<bool> {
        let domain = self.tags.domain();
        let field_info = if tag == tag_ids::PERSAMPLE {
            None
        } else {
            registry.find_field_in_preferred(domain, tag, dt.unwrap_or(TiffDataType::NoType))
        };
        if self.writing_started
            && let Some(info) = field_info
            && !info.ok_to_change
        {
            return Err(TiffError::InvalidParameter(format!(
                "cannot modify tag {} (`{}`) after writing started",
                tag,
                info.name()
            )));
        }
        Ok(field_info.is_none())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_set_field_update(
        &mut self,
        tag: u32,
        is_layout_tag: bool,
        codec_opt_applied: bool,
        codec_registry: &RasterCodecRegistry,
        tracker: &Arc<AllocTracker>,
        fax_fill_func: Option<FaxFillFunc>,
        custom_none_overrides: usize,
        simd_level: SimdLevel,
    ) {
        self.tags_dirty = true;
        if tag == tag_ids::IMAGELENGTH {
            self.auto_grow_image_length = false;
        }
        let codec_affected = codec_opt_applied || is_codec_observed_tag(tag);
        if is_layout_tag || codec_affected {
            self.clear_read_buf_state();
            self.codec_decode_ready = false;
            self.codec_encode_ready = false;
            self.invalidate_slice_caches();
        }
        if is_layout_tag
            && matches!(
                tag,
                tag_ids::YCBCRSUBSAMPLING
                    | tag_ids::PHOTOMETRIC
                    | tag_ids::PLANARCONFIG
                    | tag_ids::COMPRESSION
            )
        {
            if tag == tag_ids::YCBCRSUBSAMPLING {
                self.inferred_ycbcr_subsampling = None;
            }
            self.sync_ycbcr_upsampled();
        }
        if tag == tag_ids::COMPRESSION {
            self.ojpeg_jif_only = false;
            self.pending_codec_options.clear();
            self.pending_codec_opts_res.release_all();
            drop(self.refresh_active_codec(
                codec_registry,
                tracker,
                fax_fill_func,
                custom_none_overrides,
            ));
            self.sync_ycbcr_upsampled();
        } else if codec_affected {
            self.pending_codec_options.retain(|(t, _)| *t != tag);
            drop(self.sync_pending_codec_opts_res());
        }
        if is_layout_tag || is_rgba_metadata_tag(tag) {
            self.update_rgba_header_for_tag(tag, simd_level);
        }
    }

    fn persample_payload_bytes_sum(&self, inline_limit: u64) -> u64 {
        PERSAMPLE_EXPANDED_TAGS.iter().fold(0u64, |acc, &t| {
            let bytes = self.tags.get_field(t).map_or(0, |v| {
                crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit)
            });
            acc.saturating_add(bytes)
        })
    }

    fn pre_reserve_persample_expand(
        &mut self,
        tracker: &AllocTracker,
        inline_limit: u64,
        prev_res: u64,
        value: &TagValue,
    ) -> Result<Option<u64>> {
        let Some(mode_raw) = value.first_u64().and_then(|v| u16::try_from(v).ok()) else {
            return Ok(None);
        };
        if PerSampleMode::from_u16(mode_raw).ok() != Some(PerSampleMode::Multi)
            || self.tags.persample_mode() != PerSampleMode::Merged
        {
            return Ok(None);
        }
        let Some(spp) = self
            .tags
            .get_field(tag_ids::SAMPLESPERPIXEL)
            .and_then(TagValue::first_u64)
            .and_then(|v| u16::try_from(v).ok())
            .filter(|&s| s > 1)
        else {
            return Ok(None);
        };
        let mut old_sum = 0u64;
        let mut new_sum = 0u64;
        for &t in &PERSAMPLE_EXPANDED_TAGS {
            let Some(v) = self.tags.get_field(t) else {
                continue;
            };
            let old_k = crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit);
            let new_k = if v.element_count() == 1 && !matches!(v, TagValue::Ascii(_)) {
                let raw = u64::from(v.data_type().byte_width()).saturating_mul(u64::from(spp));
                if raw > inline_limit { raw } else { 0 }
            } else {
                old_k
            };
            if new_k > 0 {
                tracker.check_single(new_k)?;
            }
            old_sum = old_sum.saturating_add(old_k);
            new_sum = new_sum.saturating_add(new_k);
        }
        let next_res = prev_res.saturating_sub(old_sum).saturating_add(new_sum);
        self.tags_payload_res.resize_aggregate(next_res)?;
        Ok(Some(old_sum))
    }

    fn set_persample_field(
        &mut self,
        is_write: bool,
        registry: &FieldRegistry,
        tracker: &AllocTracker,
        inline_limit: u64,
        value: TagValue,
    ) -> Result<()> {
        let prev_res = self.tags_payload_res.bytes();
        let pre_old_sum =
            self.pre_reserve_persample_expand(tracker, inline_limit, prev_res, &value)?;
        if let Err(err) = self
            .tags
            .set_field_with_ref(registry, tag_ids::PERSAMPLE, value, None)
        {
            drop(self.tags_payload_res.resize_aggregate(prev_res));
            return Err(err);
        }
        if let Some(old_sum) = pre_old_sum {
            let actual_sum = self.persample_payload_bytes_sum(inline_limit);
            let final_res = prev_res.saturating_sub(old_sum).saturating_add(actual_sum);
            drop(self.tags_payload_res.resize_aggregate(final_res));
        }
        if is_write {
            self.tags_dirty = true;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_prepared_tag_update(
        &mut self,
        registry: &mut Arc<FieldRegistry>,
        tracker: &Arc<AllocTracker>,
        inline_limit: u64,
        tag: u32,
        old_bytes: u64,
        is_jpeg_comp: bool,
        codec_opt: Option<&CodecOptionValue>,
        prepared: PreparedTagCommit,
    ) -> Result<bool> {
        let actual_new =
            crate::tag_sync::tag_store_val_payload_bytes(prepared.value(), inline_limit);
        if actual_new > 0 {
            tracker.check_single(actual_new)?;
        }
        let prev_res = self.tags_payload_res.bytes();
        let next_res = prev_res
            .saturating_sub(old_bytes)
            .saturating_add(actual_new);
        if next_res != prev_res {
            self.tags_payload_res.resize_aggregate(next_res)?;
        }
        let mut codec_opt_applied = false;
        if is_jpeg_comp
            && let Some(codec) = self.active_codec.as_mut()
            && let TagValue::Bytes(b) | TagValue::Undefined(b) = prepared.value()
        {
            if let Err(err) = codec.set_bytes_option_tracked(tag_ids::JPEGTABLES, b, false, tracker)
            {
                if next_res != prev_res {
                    drop(self.tags_payload_res.resize_aggregate(prev_res));
                }
                return Err(err);
            }
            codec_opt_applied = true;
        } else if let Some(opt) = codec_opt
            && let Some(codec) = self.active_codec.as_mut()
        {
            if let Err(err) = codec.set_option(tag, opt) {
                if next_res != prev_res {
                    drop(self.tags_payload_res.resize_aggregate(prev_res));
                }
                return Err(err);
            }
            codec_opt_applied = true;
        }
        let merge_reg = if prepared.merge_codec().is_some() {
            Some(Arc::make_mut(registry))
        } else {
            None
        };
        self.tags.commit_prepared_field(merge_reg, prepared);
        Ok(codec_opt_applied)
    }

    #[allow(clippy::too_many_arguments)]
    fn set_codec_option_inner(
        &mut self,
        is_write: bool,
        codec_registry: &RasterCodecRegistry,
        tracker: &Arc<AllocTracker>,
        fax_fill_func: Option<FaxFillFunc>,
        custom_none_overrides: usize,
        simd_level: SimdLevel,
        tag: u32,
        opt: CodecOptionValue,
    ) -> Result<()> {
        if tag == tag_ids::PERSAMPLE {
            return Err(TiffError::InvalidTag(u16::MAX));
        }
        let is_runtime_pseudo = is_runtime_pseudo_tag(tag);
        if !is_write && !is_runtime_pseudo {
            return Err(TiffError::ReadOnly);
        }
        let is_fmt_tag = is_format_pseudo_tag(tag) || is_layout_or_format_tag(tag);
        if self.writing_started && is_fmt_tag {
            return Err(TiffError::InvalidParameter(format!(
                "cannot modify data-format option {tag} after writing started"
            )));
        }
        if self.active_codec.is_none()
            && let Err(err @ TiffError::AllocationLimitExceeded { .. }) = self.refresh_active_codec(
                codec_registry,
                tracker,
                fax_fill_func,
                custom_none_overrides,
            )
        {
            return Err(err);
        }
        let Some(codec) = self.active_codec.as_mut() else {
            return Err(TiffError::UnsupportedCodec(self.layout.compression));
        };
        let existing_pos = self
            .pending_codec_options
            .iter()
            .position(|(t, _)| *t == tag);
        let new_bytes = match &opt {
            CodecOptionValue::Bytes(b) => u64::try_from(b.len()).unwrap_or(u64::MAX),
            _ => 0,
        };
        let old_bytes = existing_pos.map_or(0, |pos| match &self.pending_codec_options[pos].1 {
            CodecOptionValue::Bytes(b) => u64::try_from(b.len()).unwrap_or(u64::MAX),
            _ => 0,
        });
        if new_bytes > 0 {
            tracker.check_single(new_bytes)?;
        }
        let prev_res = self.pending_codec_opts_res.bytes();
        let next_res = prev_res.saturating_sub(old_bytes).saturating_add(new_bytes);
        if next_res != prev_res {
            self.pending_codec_opts_res.resize_aggregate(next_res)?;
        }
        let apply_res = if tag == tag_ids::JPEGTABLES
            && let CodecOptionValue::Bytes(b) = &opt
        {
            codec.set_bytes_option_tracked(tag, b, false, tracker)
        } else {
            codec.set_option(tag, &opt)
        };
        match apply_res {
            Ok(true) => {}
            Ok(false) => {
                if next_res != prev_res {
                    drop(self.pending_codec_opts_res.resize_aggregate(prev_res));
                }
                return Err(TiffError::InvalidTag(
                    u16::try_from(tag).unwrap_or(u16::MAX),
                ));
            }
            Err(err) => {
                if next_res != prev_res {
                    drop(self.pending_codec_opts_res.resize_aggregate(prev_res));
                }
                return Err(err);
            }
        }
        if let Some(pos) = existing_pos {
            self.pending_codec_options[pos].1 = opt;
        } else {
            self.pending_codec_options.push((tag, opt));
        }
        self.codec_decode_ready = false;
        self.codec_encode_ready = false;
        self.invalidate_slice_caches();
        self.clear_read_buf_state();
        if tag == tag_ids::JPEGCOLORMODE {
            self.sync_ycbcr_upsampled();
        }
        sync_rgba_header_state(self, simd_level);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn set_field_scalar_inner(
        &mut self,
        is_write: bool,
        registry: &mut Arc<FieldRegistry>,
        codec_registry: &RasterCodecRegistry,
        tracker: &Arc<AllocTracker>,
        fax_fill_func: Option<FaxFillFunc>,
        custom_none_overrides: usize,
        simd_level: SimdLevel,
        inline_limit: u64,
        tag: u32,
        scalar: ScalarArg,
    ) -> Result<()> {
        let is_runtime_pseudo = is_runtime_pseudo_tag(tag);
        if !is_write && !is_runtime_pseudo {
            return Err(TiffError::ReadOnly);
        }
        if is_strile_tag(tag) {
            return Err(TiffError::InvalidParameter(format!(
                "strile tag {tag} is managed by raster I/O state"
            )));
        }
        if tag == tag_ids::PERSAMPLE {
            return self.set_persample_field(
                is_write,
                registry,
                tracker,
                inline_limit,
                scalar.into_tag_value(),
            );
        }
        if is_runtime_pseudo {
            let tv = scalar.into_tag_value();
            let Some(opt) = tag_value_to_codec_option(tag, &tv) else {
                return Err(TiffError::InvalidParameter(format!(
                    "unsupported codec pseudo-tag {tag} value"
                )));
            };
            return self.set_codec_option_inner(
                is_write,
                codec_registry,
                tracker,
                fax_fill_func,
                custom_none_overrides,
                simd_level,
                tag,
                opt,
            );
        }

        if self.writing_started {
            let _unknown = self.check_writing_started_mutable(registry, tag, None)?;
        }

        let is_layout_tag = is_layout_or_format_tag(tag);
        let staged = if is_layout_tag {
            validate_scalar_layout_tag(tag, scalar)?
        } else {
            None
        };

        let comp_after = match staged {
            Some(StagedLayoutUpdate::Compression(c)) => c,
            _ => self.layout.compression,
        };
        let codec_opt = (tag != tag_ids::COMPRESSION
            && comp_after != compression::NONE
            && self.active_codec.is_some()
            && !matches!(
                tag,
                tag_ids::ORIENTATION | tag_ids::XRESOLUTION | tag_ids::SUBFILETYPE
            ))
        .then(|| scalar.to_codec_option(tag))
        .flatten();
        let old_bytes = self.tags.get_field(tag).map_or(0, |v| {
            crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit)
        });
        let is_persample_multi = self.tags.persample_mode() == PerSampleMode::Multi
            && PERSAMPLE_EXPANDED_TAGS.contains(&tag)
            && self.layout.samples_per_pixel > 1;
        let codec_opt_applied = if is_persample_multi
            || codec_opt.is_some()
            || (tracker.is_capped() && old_bytes < 8)
        {
            let prepared = if let Some(p) = self.tags.prepare_field_for_commit(
                registry,
                tag,
                scalar.into_tag_value(),
                Some(tracker),
            )? {
                p
            } else {
                self.tags.prepare_field_for_commit_mut(
                    Arc::make_mut(registry),
                    tag,
                    scalar.into_tag_value(),
                    Some(tracker),
                )?
            };
            self.commit_prepared_tag_update(
                registry,
                tracker,
                inline_limit,
                tag,
                old_bytes,
                false,
                codec_opt.as_ref(),
                prepared,
            )?
        } else {
            let handled = match scalar {
                ScalarArg::U16(v) => {
                    self.tags
                        .set_field_u16_with_ref(registry, tag, v, Some(tracker))?
                }
                ScalarArg::U32(v) => {
                    self.tags
                        .set_field_u32_with_ref(registry, tag, v, Some(tracker))?
                }
                ScalarArg::U64(v) => {
                    self.tags
                        .set_field_u64_with_ref(registry, tag, v, Some(tracker))?
                }
                ScalarArg::F64(v) => {
                    self.tags
                        .set_field_f64_with_ref(registry, tag, v, Some(tracker))?
                }
                ScalarArg::Rational(v) => {
                    self.tags
                        .set_field_rational_with_ref(registry, tag, v, Some(tracker))?
                }
            };
            if !handled {
                self.tags.set_field_budgeted(
                    Arc::make_mut(registry),
                    tag,
                    scalar.into_tag_value(),
                    Some(tracker),
                )?;
            }
            let new_bytes = self.tags.get_field(tag).map_or(0, |v| {
                crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit)
            });
            if new_bytes != old_bytes {
                let next_res = self
                    .tags_payload_res
                    .bytes()
                    .saturating_sub(old_bytes)
                    .saturating_add(new_bytes);
                drop(self.tags_payload_res.resize_aggregate(next_res));
            }
            false
        };

        if let Some(update) = staged {
            update.apply(self);
        }
        self.finish_set_field_update(
            tag,
            is_layout_tag,
            codec_opt_applied,
            codec_registry,
            tracker,
            fax_fill_func,
            custom_none_overrides,
            simd_level,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn set_field_inner(
        &mut self,
        is_write: bool,
        registry: &mut Arc<FieldRegistry>,
        codec_registry: &RasterCodecRegistry,
        tracker: &Arc<AllocTracker>,
        fax_fill_func: Option<FaxFillFunc>,
        custom_none_overrides: usize,
        simd_level: SimdLevel,
        inline_limit: u64,
        tag: u32,
        value: TagValue,
    ) -> Result<()> {
        let is_runtime_pseudo = is_runtime_pseudo_tag(tag);
        if !is_write && !is_runtime_pseudo {
            return Err(TiffError::ReadOnly);
        }
        if is_strile_tag(tag) {
            return Err(TiffError::InvalidParameter(format!(
                "strile tag {tag} is managed by raster I/O state"
            )));
        }
        if tag == tag_ids::PERSAMPLE {
            return self.set_persample_field(is_write, registry, tracker, inline_limit, value);
        }
        if is_runtime_pseudo {
            let Some(opt) = tag_value_to_codec_option(tag, &value) else {
                return Err(TiffError::InvalidParameter(format!(
                    "unsupported codec pseudo-tag {tag} value"
                )));
            };
            return self.set_codec_option_inner(
                is_write,
                codec_registry,
                tracker,
                fax_fill_func,
                custom_none_overrides,
                simd_level,
                tag,
                opt,
            );
        }

        let domain = self.tags.domain();
        let field_missing =
            self.check_writing_started_mutable(registry, tag, Some(value.data_type()))?;

        let is_layout_tag = is_layout_or_format_tag(tag);
        let staged = if is_layout_tag {
            let mut staged_layout = clone_layout_scalars(&self.layout);
            let mut staged_fo = self.fill_order;
            let mut staged_sf = self.sample_format;
            let mut staged_pred = self.predictor;
            validate_and_stage_layout_tag(
                tag,
                &value,
                &mut staged_layout,
                &mut staged_fo,
                &mut staged_sf,
                &mut staged_pred,
            )?;
            Some((staged_layout, staged_fo, staged_sf, staged_pred))
        } else {
            None
        };

        let old_bytes = self.tags.get_field(tag).map_or(0, |v| {
            crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit)
        });
        let comp_after = staged
            .as_ref()
            .map_or(self.layout.compression, |(l, _, _, _)| l.compression);
        let needs_mut_reg = (domain == FieldDomain::Main
            && tag == tag_ids::COMPRESSION
            && !registry.has_all_fields(crate::tags::catalog::codec_fields(comp_after)))
            || field_missing;
        let prepared = if needs_mut_reg {
            self.tags.prepare_field_for_commit_mut(
                Arc::make_mut(registry),
                tag,
                value,
                Some(tracker),
            )?
        } else {
            prepare_field_ref_checked(&self.tags, registry, tag, value, tracker)?
        };

        let is_jpeg_comp = tag == tag_ids::JPEGTABLES && comp_after == compression::JPEG;
        let codec_opt = (tag != tag_ids::JPEGTABLES
            && tag != tag_ids::COMPRESSION
            && comp_after != compression::NONE
            && self.active_codec.is_some()
            && (!matches!(
                prepared.value(),
                TagValue::Bytes(_) | TagValue::Undefined(_)
            ) || is_codec_observed_tag(tag)))
        .then(|| tag_value_to_codec_option(tag, prepared.value()))
        .flatten();

        let codec_opt_applied = self.commit_prepared_tag_update(
            registry,
            tracker,
            inline_limit,
            tag,
            old_bytes,
            is_jpeg_comp,
            codec_opt.as_ref(),
            prepared,
        )?;

        if let Some((staged_layout, staged_fo, staged_sf, staged_pred)) = staged {
            apply_layout_scalars(&mut self.layout, &staged_layout);
            self.fill_order = staged_fo;
            self.sample_format = staged_sf;
            self.predictor = staged_pred;
        }
        self.finish_set_field_update(
            tag,
            is_layout_tag,
            codec_opt_applied,
            codec_registry,
            tracker,
            fax_fill_func,
            custom_none_overrides,
            simd_level,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn unset_field_inner(
        &mut self,
        is_write: bool,
        registry: &mut Arc<FieldRegistry>,
        codec_registry: &RasterCodecRegistry,
        tracker: &Arc<AllocTracker>,
        fax_fill_func: Option<FaxFillFunc>,
        custom_none_overrides: usize,
        simd_level: SimdLevel,
        inline_limit: u64,
        tag: u32,
    ) -> bool {
        if !is_write {
            return false;
        }
        if self.writing_started
            && !registry
                .find_field_in(self.tags.domain(), tag, None)
                .is_some_and(|info| info.ok_to_change)
        {
            return false;
        }
        let is_layout = is_layout_or_format_tag(tag);
        let prev_info = self.tags.get_field(tag).map(|v| {
            let removed_bytes = crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit);
            let had_codec_opt = !matches!(v, TagValue::Bytes(_) | TagValue::Undefined(_))
                && tag_value_to_codec_option(tag, v).is_some();
            (removed_bytes, had_codec_opt)
        });
        let prev_val = if is_layout {
            self.tags.get_field(tag).cloned()
        } else {
            None
        };
        if self.tags.unset_field(registry, tag) {
            let mut next_layout = clone_layout_scalars(&self.layout);
            let mut next_fo = self.fill_order;
            let mut next_sf = self.sample_format;
            let mut next_pred = self.predictor;
            if crate::tag_sync::sync_layout_from_store(
                &self.tags,
                &mut next_layout,
                &mut next_fo,
                &mut next_sf,
                &mut next_pred,
            )
            .is_err()
            {
                if let Some(prev) = prev_val {
                    self.tags.set_writing_started(false);
                    drop(self.tags.set_field_budgeted(
                        Arc::make_mut(registry),
                        tag,
                        prev,
                        Some(tracker),
                    ));
                    self.tags.set_writing_started(self.writing_started);
                }
                return false;
            }
            let (removed_bytes, had_codec_opt) = prev_info.unwrap_or((0, false));
            if removed_bytes > 0 {
                let next_res = self.tags_payload_res.bytes().saturating_sub(removed_bytes);
                if next_res != self.tags_payload_res.bytes() {
                    drop(self.tags_payload_res.resize_aggregate(next_res));
                }
            }
            apply_layout_scalars(&mut self.layout, &next_layout);
            self.fill_order = next_fo;
            self.sample_format = next_sf;
            self.predictor = next_pred;
            self.tags_dirty = true;
            let codec_affected = had_codec_opt || is_codec_observed_tag(tag);
            if is_layout || codec_affected {
                self.clear_read_buf_state();
                self.codec_decode_ready = false;
                self.codec_encode_ready = false;
                self.invalidate_slice_caches();
            }
            if is_layout {
                if tag == tag_ids::YCBCRSUBSAMPLING {
                    self.inferred_ycbcr_subsampling = None;
                }
                self.sync_ycbcr_upsampled();
            }
            if tag == tag_ids::COMPRESSION {
                self.ojpeg_jif_only = false;
                self.pending_codec_options.clear();
                self.pending_codec_opts_res.release_all();
                drop(self.refresh_active_codec(
                    codec_registry,
                    tracker,
                    fax_fill_func,
                    custom_none_overrides,
                ));
                self.sync_ycbcr_upsampled();
            } else if codec_affected {
                self.pending_codec_options.retain(|(t, _)| *t != tag);
                drop(self.sync_pending_codec_opts_res());
                drop(self.refresh_active_codec(
                    codec_registry,
                    tracker,
                    fax_fill_func,
                    custom_none_overrides,
                ));
            }
            if is_layout || is_rgba_metadata_tag(tag) {
                self.update_rgba_header_for_tag(tag, simd_level);
            }
            true
        } else {
            false
        }
    }

    fn apply_strip_buf_setup(&mut self, target: usize, clear_cur_strip: bool) -> Result<()> {
        if target > 0 {
            reserve_len_owned(&mut self.strip_buf, &mut self.strip_buf_res, target)?;
            self.custom_buf_size = Some(target);
        } else {
            release_vec_owned(&mut self.strip_buf, &mut self.strip_buf_res);
            self.custom_buf_size = None;
        }
        self.buf_state = StripBufState::Empty;
        self.invalidate_scanline_caches();
        if clear_cur_strip {
            self.cur_strip = None;
        }
        Ok(())
    }

    fn rollback_strile_arrays_len(
        &mut self,
        tracker: &Arc<AllocTracker>,
        prev_len: usize,
        prev_per_plane: u32,
    ) {
        let sliced = match (
            self.layout.arrays.try_offsets(),
            self.layout.arrays.try_byte_counts(),
        ) {
            (Ok(offs), Ok(bcs)) => Some((offs[..prev_len].to_vec(), bcs[..prev_len].to_vec())),
            _ => None,
        };
        self.layout.arrays.release_budget();
        let loaded = if let Some((offs, bcs)) = sliced {
            self.layout.arrays.load(offs, bcs, prev_per_plane).is_ok()
        } else {
            false
        };
        if !loaded {
            self.layout.arrays = StrileArrays::new();
            self.layout.arrays.set_tracker(Arc::clone(tracker));
        }
    }

    fn rollback_auto_grow_core(
        &mut self,
        registry: &mut Arc<FieldRegistry>,
        tracker: &Arc<AllocTracker>,
        simd_level: SimdLevel,
        snap: AutoGrowSnapshot,
    ) -> bool {
        self.auto_grow_image_length = snap.auto_grow;
        self.layout.image_length = snap.image_length;
        self.tags_dirty = snap.tags_dirty;
        self.strile_arrays_initialized = snap.strile_arrays_initialized;
        self.tags.set_writing_started(false);
        if let Some(prev) = snap.img_len_tag {
            drop(self.tags.set_field_budgeted(
                Arc::make_mut(registry),
                tag_ids::IMAGELENGTH,
                prev,
                Some(tracker),
            ));
        } else {
            let _removed: bool = self.tags.unset_field(registry, tag_ids::IMAGELENGTH);
        }
        self.tags.set_writing_started(self.writing_started);
        rollback_vec_owned(
            &mut self.committed_strips,
            &mut self.committed_strips_res,
            snap.committed_len,
            snap.committed_cap,
        );
        let mut needs_ifd_sync = false;
        if snap.arrays_allocated {
            self.rollback_strile_arrays_len(tracker, snap.arrays_len, snap.per_plane);
            needs_ifd_sync = snap.strile_arrays_initialized;
        } else {
            self.layout.arrays.release_budget();
            self.layout.arrays = StrileArrays::new();
            self.layout.arrays.set_tracker(Arc::clone(tracker));
        }
        self.invalidate_slice_caches();
        self.update_rgba_header_for_tag(tag_ids::IMAGELENGTH, simd_level);
        self.sync_strile_cache();
        needs_ifd_sync
    }

    fn init_direct_scanline_ctx(
        &mut self,
        mode: &RasterOpenMode,
        open_opts: &OpenOptions,
        byte_order: ByteOrder,
        has_active_ifd: bool,
    ) -> DirectScanlineState {
        let valid_complex = !matches!(
            self.sample_format,
            SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp
        ) || self.layout.bits_per_sample.is_multiple_of(2);
        if self.layout.is_tiled
            || !has_active_ifd
            || mode.disable_mmap
            || self.layout.compression != compression::NONE
            || !self.uses_builtin_dump_codec
            || self.predictor != PredictorKind::None
            || self.fill_order != mode.host_fill_order
            || self.layout.is_subsampled_ycbcr()
            || !valid_complex
            || !self.layout.arrays.is_allocated()
            || self.layout.arrays.is_deferred()
            || self.layout.image_length == 0
            || self.layout.rows_per_strip == 0
            || self.needs_sample_swab(byte_order)
        {
            self.direct_scanline = DirectScanlineState::Unsupported;
            return DirectScanlineState::Unsupported;
        }
        let Ok(row_bytes) = self.effective_user_row_bytes() else {
            self.direct_scanline = DirectScanlineState::Unsupported;
            return DirectScanlineState::Unsupported;
        };
        let Ok(strips_per_plane) = self.layout.strips_per_plane() else {
            self.direct_scanline = DirectScanlineState::Unsupported;
            return DirectScanlineState::Unsupported;
        };
        if row_bytes == 0 || strips_per_plane == 0 {
            self.direct_scanline = DirectScanlineState::Unsupported;
            return DirectScanlineState::Unsupported;
        }
        let ctx = DirectScanlineCtx {
            row_bytes,
            image_width: self.layout.image_width,
            image_length: self.layout.image_length,
            rows_per_strip: self.layout.rows_per_strip,
            strips_per_plane,
            bits_per_sample: self.layout.bits_per_sample,
            samples_per_pixel: self.layout.samples_per_pixel,
            is_separate: self.layout.planar_config == PlanarConfig::Separate,
            tracker_uncapped: open_opts.max_single_mem_alloc.is_none()
                && open_opts.max_cumulated_mem_alloc.is_none(),
            last_strip: u32::MAX,
            last_sample: u16::MAX,
            last_strip_off: 0,
            last_strip_start_row: 0,
            last_strip_end_row: 0,
        };
        let state = DirectScanlineState::Active(ctx);
        self.direct_scanline = state;
        state
    }

    fn finish_read_scanline_from_buf(
        &mut self,
        buf: &mut [u8],
        strip: u32,
        row: u32,
        sample: u16,
        user_row_bytes: usize,
    ) -> Result<usize> {
        self.cur_strip = Some(strip);
        let per_plane = self.layout.strips_per_plane().unwrap_or(1).max(1);
        let rps = self.layout.rows_per_strip.max(1);
        let start_row = (strip % per_plane).saturating_mul(rps);
        let max_end_row = start_row.saturating_add(rps).min(self.layout.image_length);
        let cached_rows =
            u32::try_from(self.strip_buf.len() / user_row_bytes.max(1)).unwrap_or(u32::MAX);
        let end_row = start_row.saturating_add(cached_rows).min(max_end_row);
        let row_in_strip = (row - start_row) as usize;
        let start = row_in_strip
            .checked_mul(user_row_bytes)
            .ok_or(TiffError::Overflow("scanline strip_buf offset"))?;
        let end = start
            .checked_add(user_row_bytes)
            .ok_or(TiffError::Overflow("scanline strip_buf end"))?;
        if end > self.strip_buf.len() {
            return Err(TiffError::OutOfBounds(format!(
                "scanline slice [{start}..{end}) exceeds strip buffer length {}",
                self.strip_buf.len()
            )));
        }
        buf[..user_row_bytes].copy_from_slice(&self.strip_buf[start..end]);
        self.scanline_cache = ScanlineCache {
            valid: true,
            strip,
            sample,
            start_row,
            end_row,
            row_bytes: user_row_bytes,
            direct_strip_off: 0,
        };
        self.cur_row = row + 1;
        Ok(user_row_bytes)
    }

    fn check_write_codec(
        &self,
        codec_registry: &RasterCodecRegistry,
        require_encode: bool,
    ) -> Result<()> {
        if !codec_registry.is_codec_configured(self.layout.compression) {
            return Err(TiffError::UnsupportedCodec(self.layout.compression));
        }
        if require_encode
            && !self
                .active_codec
                .as_deref()
                .is_some_and(Codec::is_encode_supported)
        {
            return Err(TiffError::UnsupportedCodec(self.layout.compression));
        }
        Ok(())
    }

    fn validate_write_scanline_ready(
        &self,
        codec_registry: &RasterCodecRegistry,
        buf_len: usize,
    ) -> Result<usize> {
        if self.layout.image_width == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "ImageWidth must be non-zero before writing",
            )));
        }
        if self.layout.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot write strips or scanlines to a tiled directory",
            )));
        }
        self.check_write_codec(
            codec_registry,
            self.layout.compression == compression::OJPEG,
        )?;
        let user_row_bytes = self.effective_user_row_bytes()?;
        if buf_len < user_row_bytes {
            return Err(TiffError::InvalidDimensions(format!(
                "scanline write buffer too small: need {user_row_bytes}, got {buf_len}"
            )));
        }
        Ok(user_row_bytes)
    }

    fn stage_auto_grow_before_ifd(
        &mut self,
        tracker: &Arc<AllocTracker>,
        registry: &FieldRegistry,
        row: u32,
    ) -> Result<(u32, u32, AutoGrowSnapshot)> {
        let new_len = row
            .checked_add(1)
            .ok_or(TiffError::Overflow("scanline row + 1 overflow"))?;
        let snap = AutoGrowSnapshot {
            auto_grow: self.auto_grow_image_length,
            image_length: self.layout.image_length,
            tags_dirty: self.tags_dirty,
            strile_arrays_initialized: self.strile_arrays_initialized,
            committed_len: self.committed_strips.len(),
            committed_cap: self.committed_strips.capacity(),
            arrays_allocated: self.layout.arrays.is_allocated(),
            arrays_len: self.layout.arrays.len(),
            per_plane: self.layout.arrays.strips_per_plane(),
            img_len_tag: self.tags.get_field(tag_ids::IMAGELENGTH).cloned(),
        };

        let mut staged_layout = clone_layout_scalars(&self.layout);
        staged_layout.image_length = new_len;
        let (count, per_plane) = staged_layout.count_striles_with_plane()?;
        reserve_capacity_owned(
            &mut self.committed_strips,
            &mut self.committed_strips_res,
            count as usize,
        )?;
        if snap.arrays_allocated
            && let Err(err) = self
                .layout
                .arrays
                .grow_strips(count, per_plane, Some(tracker))
        {
            rollback_vec_owned(
                &mut self.committed_strips,
                &mut self.committed_strips_res,
                snap.committed_len,
                snap.committed_cap,
            );
            return Err(err);
        }
        self.tags.set_writing_started(false);
        let set_res = set_field_ref_checked(
            &mut self.tags,
            registry,
            tag_ids::IMAGELENGTH,
            TagValue::Longs(vec![new_len]),
            tracker,
        );
        self.tags.set_writing_started(self.writing_started);
        if let Err(err) = set_res {
            rollback_vec_owned(
                &mut self.committed_strips,
                &mut self.committed_strips_res,
                snap.committed_len,
                snap.committed_cap,
            );
            if snap.arrays_allocated {
                self.rollback_strile_arrays_len(tracker, snap.arrays_len, snap.per_plane);
            }
            return Err(err);
        }
        Ok((new_len, count, snap))
    }

    fn commit_auto_grow_metadata(
        &mut self,
        will_auto_grow: bool,
        new_len: u32,
        count: u32,
        arrays_allocated: bool,
        simd_level: SimdLevel,
    ) {
        self.auto_grow_image_length = will_auto_grow;
        self.layout.image_length = new_len;
        self.committed_strips.resize(count as usize, false);
        self.tags_dirty = true;
        self.invalidate_slice_caches();
        self.update_rgba_header_for_tag(tag_ids::IMAGELENGTH, simd_level);
        if arrays_allocated {
            self.sync_strile_cache();
        }
    }

    fn prepare_write_strip_buf(&mut self, strip: u32, user_row_bytes: usize) -> Result<()> {
        let expected = if self.auto_grow_image_length {
            let init_rows = self.layout.rows_per_strip.clamp(1, 64) as usize;
            init_rows
                .checked_mul(user_row_bytes)
                .ok_or(TiffError::Overflow("auto_grow strip buffer size"))?
        } else {
            self.expected_strile_uncompressed_bytes(strip, false)?
        };
        self.buf_state = StripBufState::Empty;
        self.invalidate_scanline_caches();
        self.strip_buf.clear();
        reserve_len_owned(&mut self.strip_buf, &mut self.strip_buf_res, expected)?;
        self.buf_state = StripBufState::WriteStrip {
            strip,
            dirty: false,
        };
        self.cur_strip = Some(strip);
        self.write_buf_populated_rows = 0;
        Ok(())
    }

    fn write_row_into_strip_buf(
        &mut self,
        buf: &[u8],
        row: u32,
        strip: u32,
        user_row_bytes: usize,
    ) -> Result<bool> {
        let row_in_strip = row % self.layout.rows_per_strip;
        let offset = (row_in_strip as usize)
            .checked_mul(user_row_bytes)
            .ok_or(TiffError::Overflow("scanline offset"))?;
        let end = offset
            .checked_add(user_row_bytes)
            .ok_or(TiffError::Overflow("scanline end"))?;
        if self.strip_buf.len() < end {
            reserve_len_owned(&mut self.strip_buf, &mut self.strip_buf_res, end)?;
        }
        self.strip_buf[offset..end].copy_from_slice(&buf[..user_row_bytes]);
        self.write_buf_populated_rows = self.write_buf_populated_rows.max(row_in_strip + 1);
        self.buf_state = StripBufState::WriteStrip { strip, dirty: true };
        self.cur_strip = Some(strip);
        self.cur_row = row + 1;
        let expected_rows = if self.auto_grow_image_length {
            self.layout.rows_per_strip
        } else {
            self.expected_rows_in_strip(strip)
        };
        Ok(self.write_buf_populated_rows >= expected_rows)
    }

    fn compute_write_encoded_strip_rows(
        &self,
        strip: u32,
        use_len: usize,
        expected_full: usize,
    ) -> Result<u32> {
        if self.layout.is_subsampled_ycbcr() && self.codec_user_row_bytes()?.is_none() {
            let expected_rows = self.expected_rows_in_strip(strip);
            if use_len == expected_full {
                Ok(expected_rows)
            } else {
                let v = u32::from(self.layout.ycbcr_subsampling[1]).max(1);
                let block_row_bytes = checked_u64_to_tmsize(self.layout.vstrip_size64(v)?)?;
                if block_row_bytes == 0 || !use_len.is_multiple_of(block_row_bytes) {
                    return Err(TiffError::InvalidDimensions(format!(
                        "YCbCr strip input length {use_len} is not a multiple of block-row bytes {block_row_bytes}"
                    )));
                }
                let blocks = u32::try_from(use_len / block_row_bytes).unwrap_or(u32::MAX);
                Ok(blocks.saturating_mul(v).min(expected_rows))
            }
        } else {
            let row_bytes = self
                .effective_user_row_bytes()
                .expect("row_bytes already checked by expected_strile_uncompressed_bytes");
            if row_bytes == 0 || !use_len.is_multiple_of(row_bytes) {
                return Err(TiffError::InvalidDimensions(format!(
                    "strip input length {use_len} is not a multiple of row_bytes {row_bytes}"
                )));
            }
            Ok(u32::try_from(use_len / row_bytes).unwrap_or(u32::MAX))
        }
    }

    fn prepare_rgba_codec_options(
        &mut self,
        codec_registry: &RasterCodecRegistry,
        tracker: &Arc<AllocTracker>,
        fax_fill_func: Option<FaxFillFunc>,
        custom_none_overrides: usize,
        simd_level: SimdLevel,
    ) -> Result<()> {
        if self.layout.photometric == Photometric::YCbCr {
            let _sub = YCbCrSubsampling::from_factors(
                self.layout.ycbcr_subsampling[0],
                self.layout.ycbcr_subsampling[1],
            )?;
        }
        if matches!(
            self.layout.compression,
            compression::JPEG | compression::OJPEG
        ) && self.layout.photometric == Photometric::YCbCr
            && self.layout.planar_config == PlanarConfig::Contig
        {
            drop(self.set_codec_option_inner(
                false,
                codec_registry,
                tracker,
                fax_fill_func,
                custom_none_overrides,
                simd_level,
                tag_ids::JPEGCOLORMODE,
                CodecOptionValue::I32(crate::codecs::jpeg::JPEGCOLORMODE_RGB),
            ));
        }
        if matches!(
            self.layout.compression,
            compression::SGILOG | compression::SGILOG24
        ) {
            drop(self.set_codec_option_inner(
                false,
                codec_registry,
                tracker,
                fax_fill_func,
                custom_none_overrides,
                simd_level,
                tag_ids::SGILOGDATAFMT,
                CodecOptionValue::I32(crate::codecs::sgilog::SgiLogDataFmt::EightBit.as_i32()),
            ));
        }
        Ok(())
    }

    fn rgba_image_ok(&self) -> Result<()> {
        if self.layout.photometric == Photometric::YCbCr {
            YCbCrSubsampling::from_factors(
                self.layout.ycbcr_subsampling[0],
                self.layout.ycbcr_subsampling[1],
            )?;
        }
        rgba_image_ok_with_ink_set(&self.rgba_header, self.ink_set())
    }
}

fn build_and_cache_strile_tag<'a>(
    slot: &'a OnceLock<CachedStrileTag>,
    tracker: &Arc<AllocTracker>,
    is_bigtiff: bool,
    vals: Cow<'_, [u64]>,
) -> Option<Cow<'a, TagValue>> {
    if vals.is_empty() {
        return None;
    }
    let use_64 = is_bigtiff || vals.iter().any(|&v| v > u64::from(u32::MAX));
    let elem_bytes = if use_64 { 8u64 } else { 4u64 };
    let req_bytes = u64::try_from(vals.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(elem_bytes);
    let res = reserve_cached_strile_tag(tracker, req_bytes)?;
    let value = if use_64 {
        let v64 = match vals {
            Cow::Owned(v) => v,
            Cow::Borrowed(s) => {
                let mut v = Vec::new();
                try_reserve_vec(&mut v, s.len()).ok()?;
                v.extend_from_slice(s);
                v
            }
        };
        TagValue::Long8s(v64)
    } else {
        let mut v32 = Vec::new();
        try_reserve_vec(&mut v32, vals.len()).ok()?;
        for &v in vals.as_ref() {
            // `!use_64` already verified every element fits in `u32`.
            #[allow(clippy::cast_possible_truncation)]
            v32.push(v as u32);
        }
        TagValue::Longs(v32)
    };
    let built = CachedStrileTag { value, _res: res };
    Some(Cow::Borrowed(&slot.get_or_init(|| built).value))
}

fn update_strile_cache_slot(slot: &mut OnceLock<CachedStrileTag>, idx: usize, val: u64) {
    let updated = match slot.get_mut() {
        Some(cached) => match &mut cached.value {
            TagValue::Long8s(v) => match v.get_mut(idx) {
                Some(s) => {
                    *s = val;
                    true
                }
                None => false,
            },
            TagValue::Longs(v) => match (u32::try_from(val), v.get_mut(idx)) {
                (Ok(v32), Some(s)) => {
                    *s = v32;
                    true
                }
                _ => false,
            },
            _ => false,
        },
        None => true,
    };
    if !updated {
        *slot = OnceLock::new();
    }
}

fn validate_strile_io_bounds(
    tracker: &AllocTracker,
    strile: u32,
    offset: u64,
    bc_u64: u64,
    io_len: u64,
    budget_bytes: usize,
) -> Result<()> {
    let end_off = offset
        .checked_add(bc_u64)
        .ok_or(TiffError::Overflow("strile EOF check"))?;
    if end_off > io_len {
        return Err(TiffError::Io(format!(
            "strile {strile} range [{offset}, {end_off}) exceeds stream length {io_len}"
        )));
    }
    tracker.check_single(bc_u64)?;
    tracker.check_single(budget_bytes as u64)?;
    tracker.check_decompression_ratio(bc_u64, budget_bytes as u64)
}

#[allow(clippy::too_many_arguments)]
fn decode_raw_slice_into_disjoint(
    state: &mut DirectoryRasterState,
    registry: &mut Arc<FieldRegistry>,
    simd_level: SimdLevel,
    host_fill_order: FillOrder,
    ctx: &CachedSliceCtx,
    plane: u16,
    rows: u32,
    in_buf: &[u8],
    out_buf: &mut [u8],
    slice_expected: Option<usize>,
) -> Result<usize> {
    let handles_fo_internally = state
        .active_codec
        .as_ref()
        .ok_or(TiffError::UnsupportedCodec(state.layout.compression))?
        .handles_fill_order_internally();
    prepare_fp_scratch_disjoint(state, out_buf.len())?;
    let params = &ctx.params;
    let row_bytes = ctx.user_row_bytes;
    let needs_swab = ctx.needs_swab;
    let pred_spec = ctx.pred_spec;

    if state.fill_order != host_fill_order && !handles_fo_internally {
        reserve_len_owned(&mut state.raw_buf, &mut state.raw_buf_res, in_buf.len())?;
        let mut raw = core::mem::take(&mut state.raw_buf);
        raw[..in_buf.len()].copy_from_slice(in_buf);
        reverse_bits_with_level(&mut raw[..in_buf.len()], simd_level);
        let res = decode_prepared_raw_slice_disjoint(
            state,
            registry,
            simd_level,
            params,
            row_bytes,
            needs_swab,
            pred_spec,
            plane,
            rows,
            slice_expected,
            &raw[..in_buf.len()],
            out_buf,
        );
        state.raw_buf = raw;
        return res;
    }
    decode_prepared_raw_slice_disjoint(
        state,
        registry,
        simd_level,
        params,
        row_bytes,
        needs_swab,
        pred_spec,
        plane,
        rows,
        slice_expected,
        in_buf,
        out_buf,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_from_user_buffer_inner(
    state: &mut DirectoryRasterState,
    tracker_arc: &Arc<AllocTracker>,
    registry: &mut Arc<FieldRegistry>,
    byte_order: ByteOrder,
    open_opts: &OpenOptions,
    simd_level: SimdLevel,
    host_fill_order: FillOrder,
    strile: u32,
    in_buf: &[u8],
    out_buf: &mut [u8],
) -> Result<usize> {
    let tracker: &AllocTracker = tracker_arc.as_ref();
    let is_tiled = state.layout.is_tiled;
    let expected = state.expected_strile_uncompressed_bytes(strile, is_tiled)?;
    if out_buf.is_empty() {
        return Err(TiffError::InvalidDimensions(String::from(
            "user decode output buffer must be non-empty",
        )));
    }
    let slice_expected = state.tile_slice_expected_bytes(is_tiled);
    tracker.check_decompression_ratio(in_buf.len() as u64, expected as u64)?;
    let (rows, plane) = state.strile_rows_and_plane(strile, is_tiled);
    let ctx = state.ensure_slice_codec_ctx(byte_order, open_opts, tracker_arc);
    if out_buf.len() >= expected {
        tracker.check_single(expected as u64)?;
        let actual = decode_raw_slice_into_disjoint(
            state,
            registry,
            simd_level,
            host_fill_order,
            &ctx,
            plane,
            rows,
            in_buf,
            &mut out_buf[..expected],
            slice_expected,
        )?;
        Ok(actual.min(out_buf.len()))
    } else {
        let temp_len = expected;
        tracker.check_single(temp_len as u64)?;
        if state.layout.compression == compression::NONE && in_buf.len() < temp_len {
            return Err(TiffError::OutOfBounds(format!(
                "uncompressed user buffer length {} < expected {temp_len}",
                in_buf.len()
            )));
        }
        let max_unbounded_scratch = 256usize << 20;
        if temp_len > max_unbounded_scratch
            && (temp_len as u64) > (in_buf.len().max(1) as u64).saturating_mul(1024)
        {
            return Err(TiffError::AllocationLimitExceeded {
                requested: temp_len as u64,
                limit: max_unbounded_scratch as u64,
            });
        }
        let mut scratch = Vec::new();
        let exp_guard = reserve_zeroed_with_tracker(tracker, &mut scratch, temp_len)?;
        let actual = decode_raw_slice_into_disjoint(
            state,
            registry,
            simd_level,
            host_fill_order,
            &ctx,
            plane,
            rows,
            in_buf,
            &mut scratch,
            slice_expected,
        )?;
        drop(exp_guard);
        let n = out_buf.len().min(actual);
        out_buf[..n].copy_from_slice(&scratch[..n]);
        Ok(n)
    }
}

/// Complete multi-directory TIFF / `BigTIFF` raster file handle over any [`TiffIo`] stream.
pub struct TiffFile<I: TiffIo> {
    ifd_file: IfdFile<I>,
    mode: RasterOpenMode,
    open_opts: OpenOptions,
    registry: Arc<FieldRegistry>,
    codec_registry: Arc<RasterCodecRegistry>,
    simd_level: SimdLevel,
    fax_fill_func: Option<FaxFillFunc>,
    logical_write_offset: u64,
    cached_io_len: Option<u64>,
    ifd_current_suppressed: bool,
    custom_none_overrides: usize,
    state: DirectoryRasterState,
}

impl<I: TiffIo> TiffFile<I> {
    /// Internal container constructor preserving explicit open mode.
    fn create_with_options_and_mode(
        mut io: I,
        format: ContainerFormat,
        mode: RasterOpenMode,
        open_opts: OpenOptions,
    ) -> Result<Self> {
        if mode.disable_mmap {
            io.set_mmap_enabled(false);
        }
        let ifd_file = IfdFile::create(io, format, &open_opts)?;
        let mut registry = shared_field_registry();
        if crate::tags::global_tag_extender().is_some() {
            Arc::make_mut(&mut registry).apply_global_extender();
        }
        let codec_registry = shared_codec_registry();
        let initial_len = ifd_file.io().len()?;
        let tracker_arc = ifd_file.tracker_arc();
        let state = DirectoryRasterState::blank(FieldDomain::Main, &tracker_arc, mode.strip_chop);
        let mut file = Self {
            ifd_file,
            mode,
            open_opts,
            registry,
            codec_registry,
            simd_level: SimdLevel::detect(),
            fax_fill_func: None,
            logical_write_offset: initial_len,
            cached_io_len: None,
            ifd_current_suppressed: false,
            custom_none_overrides: 0,
            state,
        };
        file.refresh_active_codec()?;
        file.sync_rgba_header();
        Ok(file)
    }

    /// Creates a brand-new writable TIFF or `BigTIFF` container over `io` using `format` and `opts`.
    pub fn create(io: I, format: ContainerFormat, opts: OpenOptions) -> Result<Self> {
        validate_open_options(&opts)?;
        let mode = RasterOpenMode::for_create(format.is_bigtiff(), format.byte_order, &opts);
        Self::create_with_options_and_mode(io, format, mode, opts)
    }

    /// Opens or creates a TIFF / `BigTIFF` file over `io` with a C-compatible `mode` string
    /// (`"r"`, `"r+"`, `"w"`, `"w8l"`, `"rc"`, `"rD"`, `"rm"`, `"a"`, etc.).
    pub fn open(io: I, mode: &str) -> Result<Self> {
        Self::open_with_options(io, mode, OpenOptions::default(), IfdReadOptions::default())
    }

    /// Opens or creates a TIFF / `BigTIFF` file over `io` with explicit [`OpenOptions`] and [`IfdReadOptions`].
    pub fn open_with_options(
        mut io: I,
        mode: &str,
        open_opts: OpenOptions,
        mut read_opts: IfdReadOptions,
    ) -> Result<Self> {
        validate_open_options(&open_opts)?;
        let mut parsed = RasterOpenMode::parse(mode, &open_opts)?;
        read_opts.defer_strile_load |= parsed.defer_strile_load;
        parsed.defer_strile_load = read_opts.defer_strile_load;
        if parsed.truncate_create || (parsed.append && io.len()? == 0) {
            let format = parsed.resolve_create_format();
            return Self::create_with_options_and_mode(io, format, parsed, open_opts);
        }
        if parsed.disable_mmap {
            io.set_mmap_enabled(false);
        }

        let mut ifd_file = if parsed.no_header_read || parsed.append {
            IfdFile::open_header_only(io, parsed.is_write, &open_opts, &read_opts)?
        } else {
            IfdFile::open(io, parsed.is_write, &open_opts, &read_opts)?
        };
        if parsed.append
            || (!parsed.no_header_read && parsed.is_write && ifd_file.current_ifd().is_none())
        {
            ifd_file.create_directory()?;
        }

        let mut registry = shared_field_registry();
        if crate::tags::global_tag_extender().is_some() {
            Arc::make_mut(&mut registry).apply_global_extender();
        }
        let codec_registry = shared_codec_registry();
        let io_len = ifd_file.io().len()?;
        let tracker_arc = ifd_file.tracker_arc();
        let state = DirectoryRasterState::blank(FieldDomain::Main, &tracker_arc, parsed.strip_chop);
        let cached_io_len = (!parsed.is_write).then_some(io_len);
        let mut file = Self {
            ifd_file,
            mode: parsed,
            open_opts,
            registry,
            codec_registry,
            simd_level: SimdLevel::detect(),
            fax_fill_func: None,
            logical_write_offset: io_len,
            cached_io_len,
            ifd_current_suppressed: false,
            custom_none_overrides: 0,
            state,
        };
        if file.mode.append {
            file.refresh_active_codec()?;
            file.sync_rgba_header();
        } else if !file.mode.no_header_read && file.ifd_file.current_ifd().is_some() {
            file.reload_active_directory(FieldDomain::Main)?;
        }
        Ok(file)
    }

    /// Returns a reference to the active [`FieldRegistry`].
    #[must_use]
    pub fn field_registry(&self) -> &FieldRegistry {
        &self.registry
    }

    /// Returns a mutable reference to the active [`FieldRegistry`].
    pub fn field_registry_mut(&mut self) -> &mut FieldRegistry {
        Arc::make_mut(&mut self.registry)
    }

    /// Merges custom field descriptors into this file's [`FieldRegistry`].
    pub fn merge_field_info(&mut self, fields: &[FieldInfo]) -> usize {
        if fields.is_empty() || self.registry.has_all_fields(fields) {
            return 0;
        }
        Arc::make_mut(&mut self.registry).merge_field_info(fields)
    }

    /// Registers a standard `s1-t15-t16-codecs` [`Codec`] plugin factory in LIFO order.
    pub fn register_codec<F>(&mut self, scheme: u16, name: impl Into<String>, factory: F)
    where
        F: Fn() -> Box<dyn Codec> + Send + Sync + 'static,
    {
        if self.state.writing_started && self.state.layout.compression == scheme {
            drop(self.flush_data());
        }
        if scheme == compression::NONE {
            self.custom_none_overrides = self.custom_none_overrides.saturating_add(1);
        }
        Arc::make_mut(&mut self.codec_registry).register_codec(scheme, name, factory);
        self.refresh_if_active_scheme(scheme);
    }

    /// Registers a rich [`RasterCodec`] plugin factory (`S1-T19` hook) in LIFO order.
    pub fn register_raster_codec<F>(&mut self, scheme: u16, name: impl Into<String>, factory: F)
    where
        F: Fn() -> Box<dyn RasterCodec> + Send + Sync + 'static,
    {
        if self.state.writing_started && self.state.layout.compression == scheme {
            drop(self.flush_data());
        }
        if scheme == compression::NONE {
            self.custom_none_overrides = self.custom_none_overrides.saturating_add(1);
        }
        Arc::make_mut(&mut self.codec_registry).register_raster_codec(scheme, name, factory);
        self.refresh_if_active_scheme(scheme);
    }

    /// Removes the most recent user/plugin override for `scheme`, restoring prior built-ins if any.
    pub fn unregister_codec(&mut self, scheme: u16) -> Result<()> {
        if self.state.writing_started && self.state.layout.compression == scheme {
            return Err(TiffError::InvalidParameter(format!(
                "cannot unregister active codec {scheme} after writing started"
            )));
        }
        Arc::make_mut(&mut self.codec_registry).unregister_codec(scheme)?;
        if scheme == compression::NONE {
            self.custom_none_overrides = self.custom_none_overrides.saturating_sub(1);
        }
        self.refresh_if_active_scheme(scheme);
        Ok(())
    }

    fn refresh_if_active_scheme(&mut self, scheme: u16) {
        if self.state.layout.compression == scheme {
            self.state.clear_read_buf_state();
            self.state.invalidate_slice_caches();
            drop(self.refresh_active_codec());
        }
    }

    /// Returns metadata for codec `scheme`, if known.
    #[must_use]
    pub fn find_codec(&self, scheme: u16) -> Option<CodecInfo> {
        self.codec_registry.find_codec(scheme)
    }

    /// Returns `true` when `scheme` has a configured encoder/decoder implementation.
    #[must_use]
    pub fn is_codec_configured(&self, scheme: u16) -> bool {
        self.codec_registry.is_codec_configured(scheme)
    }

    /// Lists all configured codec schemes in this handle's registry.
    #[must_use]
    pub fn get_configured_codecs(&self) -> Vec<CodecInfo> {
        self.codec_registry.get_configured_codecs()
    }

    /// Returns a shared reference to the underlying [`TiffIo`] stream.
    #[must_use]
    pub const fn io(&self) -> &I {
        self.ifd_file.io()
    }

    /// Consumes this file handle and returns the underlying [`TiffIo`] stream without flushing.
    #[must_use]
    pub fn into_io(self) -> I {
        self.ifd_file.into_io()
    }

    /// Flushes any dirty buffers and closes this file handle cleanly, returning the [`TiffIo`].
    pub fn close(mut self) -> Result<I> {
        self.flush()?;
        Ok(self.ifd_file.into_io())
    }

    /// Returns the detected or created [`ContainerFormat`].
    #[must_use]
    pub const fn format(&self) -> ContainerFormat {
        self.ifd_file.format()
    }

    /// Returns the [`AllocTracker`] governing allocations and compression-bomb budgets.
    #[must_use]
    pub fn tracker(&self) -> &AllocTracker {
        self.ifd_file.tracker()
    }

    /// Returns an [`Arc`] clone of the file's shared [`AllocTracker`].
    #[must_use]
    pub fn tracker_arc(&self) -> Arc<AllocTracker> {
        self.ifd_file.tracker_arc()
    }

    /// Returns the parsed open mode configuration.
    #[must_use]
    pub const fn mode(&self) -> &RasterOpenMode {
        &self.mode
    }

    /// Returns `true` if the current directory uses tiled storage (`TIFFIsTiled`).
    #[must_use]
    pub const fn is_tiled(&self) -> bool {
        self.state.layout.is_tiled
    }

    /// Returns `true` if the underlying stream is `BigTIFF` (`TIFFIsBigTIFF`).
    #[must_use]
    pub const fn is_bigtiff(&self) -> bool {
        self.ifd_file.format().is_bigtiff()
    }

    /// Returns `true` if file byte order is big-endian (`TIFFIsBigEndian`).
    #[must_use]
    pub const fn is_big_endian(&self) -> bool {
        matches!(self.ifd_file.format().byte_order, ByteOrder::Big)
    }

    /// Returns `true` if file byte order differs from host CPU byte order (`TIFFIsByteSwapped`).
    #[must_use]
    pub fn is_byte_swapped(&self) -> bool {
        self.ifd_file.format().byte_order != ByteOrder::native()
    }

    /// Returns `true` when bit order is `FillOrder::Msb2Lsb` (`TIFFIsMSB2LSB`).
    #[must_use]
    pub const fn is_msb2lsb(&self) -> bool {
        matches!(self.state.fill_order, FillOrder::Msb2Lsb)
    }

    /// Returns the host bit-fill order configured by open-mode flags (`'L'` = `Lsb2Msb`,
    /// `'B'` / `'H'` or default = `Msb2Lsb`).
    #[must_use]
    pub const fn host_fill_order(&self) -> FillOrder {
        self.mode.host_fill_order
    }

    /// Returns `true` when host bit-fill order differs from the active directory's `FillOrder`
    /// (`TIFFTAG_FILLORDER`), requiring bit reversal for non-internal codecs.
    #[must_use]
    pub fn needs_fill_order_reverse(&self) -> bool {
        self.mode.host_fill_order != self.state.fill_order
    }

    /// Returns a shared reference to the active directory [`TagStore`].
    #[must_use]
    pub const fn tags(&self) -> &TagStore {
        &self.state.tags
    }

    /// Returns the active directory's [`PerSampleMode`] (`Merged` or `Multi`).
    #[must_use]
    pub const fn persample_mode(&self) -> PerSampleMode {
        self.state.tags.persample_mode()
    }

    /// Returns `true` when `YCbCr` upsampling is active (`TIFFIsUpSampled`).
    #[must_use]
    pub const fn is_upsampled(&self) -> bool {
        self.state.layout.is_upsampled
    }

    /// Returns the current scanline row index (`u32::MAX` before first I/O, matching `TIFFCurrentRow`).
    #[must_use]
    pub const fn current_row(&self) -> u32 {
        self.state.cur_row
    }

    /// Returns the current strip index (`u32::MAX` before first strip/scanline I/O, matching `TIFFCurrentStrip`).
    #[must_use]
    pub const fn current_strip(&self) -> u32 {
        match self.state.cur_strip {
            Some(s) if !self.state.layout.is_tiled => s,
            _ => u32::MAX,
        }
    }

    /// Returns the current tile index (`u32::MAX` before first tile I/O, matching `TIFFCurrentTile`).
    #[must_use]
    pub const fn current_tile(&self) -> u32 {
        self.state.cur_tile
    }

    /// Returns the tracked logical write offset cursor (`TIFFSetWriteOffset` companion).
    #[must_use]
    pub const fn write_offset(&self) -> u64 {
        self.logical_write_offset
    }

    /// Updates the tracked logical write offset cursor (`TIFFSetWriteOffset`).
    pub const fn set_write_offset(&mut self, offset: u64) {
        self.logical_write_offset = offset;
    }

    /// Returns `true` when this handle currently points at an active directory.
    #[must_use]
    pub fn has_active_ifd(&self) -> bool {
        !self.ifd_current_suppressed && self.ifd_file.current_ifd().is_some()
    }

    fn ensure_active_ifd(&self) -> Result<()> {
        if self.has_active_ifd() {
            Ok(())
        } else {
            Err(TiffError::InvalidParameter(String::from(
                "no active directory",
            )))
        }
    }

    /// Returns the 0-based index of the current main directory, or `None` for unsaved/custom IFDs.
    #[must_use]
    pub const fn current_directory(&self) -> Option<u32> {
        if self.ifd_current_suppressed {
            None
        } else {
            self.ifd_file.current_directory()
        }
    }

    /// Returns the byte offset of the active directory on disk, or `0` when unsaved.
    #[must_use]
    pub const fn current_dir_offset(&self) -> u64 {
        if self.ifd_current_suppressed {
            0
        } else {
            self.ifd_file.current_dir_offset()
        }
    }

    /// Returns `true` when the active directory has no successor (`next_ifd == 0`).
    #[must_use]
    pub const fn last_directory(&self) -> bool {
        if self.ifd_current_suppressed {
            true
        } else {
            self.ifd_file.last_directory()
        }
    }

    /// Counts directories in the main IFD chain while enforcing cycle detection.
    pub fn number_of_directories(&mut self) -> Result<u32> {
        self.ifd_file.number_of_directories()
    }

    /// Reads the entire IFD + `SubIFD` hierarchy from the backing stream.
    pub fn read_full_tree(&self) -> Result<Vec<IfdNode>> {
        self.ifd_file.read_full_tree()
    }

    // -----------------------------------------------------------------------
    // Tag & Codec Pseudo-Tag Accessors
    // -----------------------------------------------------------------------

    #[inline]
    const fn can_fast_default_tag(tag: u32, uses_builtin_dump_codec: bool) -> bool {
        if uses_builtin_dump_codec {
            !is_strile_tag(tag)
                && !matches!(
                    tag,
                    tag_ids::PERSAMPLE
                        | tag_ids::TRANSFERFUNCTION
                        | tag_ids::YCBCRSUBSAMPLING
                        | tag_ids::GROUP3OPTIONS
                        | tag_ids::GROUP4OPTIONS
                        | tag_ids::PREDICTOR
                        | tag_ids::JPEGTABLES
                        | tag_ids::JBIGOPTIONS
                        | tag_ids::LERC_PARAMETERS
                        | tag_ids::JPEGPROC
                        | tag_ids::JPEGIFOFFSET
                        | tag_ids::JPEGIFBYTECOUNT
                        | tag_ids::JPEGRESTARTINTERVAL
                )
                && tag < 65536
        } else {
            matches!(
                tag,
                tag_ids::IMAGEWIDTH
                    | tag_ids::IMAGELENGTH
                    | tag_ids::BITSPERSAMPLE
                    | tag_ids::COMPRESSION
                    | tag_ids::PHOTOMETRIC
                    | tag_ids::THRESHHOLDING
                    | tag_ids::FILLORDER
                    | tag_ids::ORIENTATION
                    | tag_ids::SAMPLESPERPIXEL
                    | tag_ids::ROWSPERSTRIP
                    | tag_ids::MINSAMPLEVALUE
                    | tag_ids::MAXSAMPLEVALUE
                    | tag_ids::PLANARCONFIG
                    | tag_ids::RESOLUTIONUNIT
                    | tag_ids::EXTRASAMPLES
                    | tag_ids::SAMPLEFORMAT
                    | tag_ids::YCBCRPOSITIONING
                    | tag_ids::IMAGEDEPTH
                    | tag_ids::TILEDEPTH
            )
        }
    }

    fn load_or_build_cached_strile_tag<'a>(
        &'a self,
        slot: &'a OnceLock<CachedStrileTag>,
        tag: u32,
    ) -> Option<Cow<'a, TagValue>> {
        if !matches!(
            (self.state.layout.is_tiled, tag),
            (false, tag_ids::STRIPOFFSETS | tag_ids::STRIPBYTECOUNTS)
                | (true, tag_ids::TILEOFFSETS | tag_ids::TILEBYTECOUNTS)
        ) {
            return None;
        }
        if let Some(cached) = slot.get() {
            return Some(Cow::Borrowed(&cached.value));
        }
        let is_offsets = matches!(tag, tag_ids::STRIPOFFSETS | tag_ids::TILEOFFSETS);
        let vals: Cow<'_, [u64]> = if self.state.layout.arrays.is_allocated() {
            let slice = if is_offsets {
                self.state.layout.arrays.try_offsets().ok()?
            } else {
                self.state.layout.arrays.try_byte_counts().ok()?
            };
            Cow::Borrowed(slice)
        } else if self.state.layout.arrays.is_deferred() {
            let tag_u16 = u16::try_from(tag).ok()?;
            if !self.ifd_file.has_disk_entry(tag_u16) {
                return None;
            }
            Cow::Owned(
                self.ifd_file
                    .read_full_strile_tag_from_disk(tag_u16)
                    .ok()??,
            )
        } else {
            return None;
        };
        build_and_cache_strile_tag(slot, &self.ifd_file.tracker_arc(), self.is_bigtiff(), vals)
    }

    /// Returns an explicitly set tag or codec pseudo-tag value (`TIFFGetField`).
    #[must_use]
    pub fn get_field(&self, tag: u32) -> Option<Cow<'_, TagValue>> {
        if self.state.ojpeg_jif_only
            && matches!(tag, tag_ids::STRIPOFFSETS | tag_ids::STRIPBYTECOUNTS)
        {
            return None;
        }
        if is_strile_tag(tag) {
            return match (self.state.layout.is_tiled, tag) {
                (false, tag_ids::STRIPOFFSETS) | (true, tag_ids::TILEOFFSETS) => {
                    self.load_or_build_cached_strile_tag(&self.state.cached_strile_offsets, tag)
                }
                (false, tag_ids::STRIPBYTECOUNTS) | (true, tag_ids::TILEBYTECOUNTS) => {
                    self.load_or_build_cached_strile_tag(&self.state.cached_strile_counts, tag)
                }
                _ => None,
            };
        }
        self.state
            .get_non_strile_field(self.ifd_file.tracker(), tag)
    }

    /// Returns the raw IFD or [`TagStore`] ASCII byte slice for `tag` without lossy UTF-8 replacement.
    #[must_use]
    pub fn get_raw_ascii_field(&self, tag: u16) -> Option<&[u8]> {
        let TagValue::Ascii(s) = self.state.tags.get_field(u32::from(tag))? else {
            return None;
        };
        if self.has_active_ifd()
            && let Some(crate::ifd::TagValue::Ascii(raw)) =
                self.ifd_file.current_ifd().and_then(|ifd| ifd.get(tag))
            && (!self.state.tags_dirty || crate::tags::parse_single_ascii(raw) == *s)
        {
            return Some(raw.as_slice());
        }
        Some(s.as_bytes())
    }

    /// Returns the stored tag value or its canonical TIFF default (`TIFFGetFieldDefaulted`).
    #[must_use]
    #[inline]
    pub fn get_field_defaulted(&self, tag: u32) -> Option<Cow<'_, TagValue>> {
        if Self::can_fast_default_tag(tag, self.state.uses_builtin_dump_codec) {
            return self.state.tags.get_field_defaulted(tag);
        }
        self.get_field_defaulted_budgeted(tag).ok().flatten()
    }

    /// Returns the stored tag value or its canonical TIFF default (`TIFFGetFieldDefaulted`),
    /// charging [`AllocTracker`] when constructing owned fallback defaults.
    #[inline]
    pub fn get_field_defaulted_budgeted(&self, tag: u32) -> Result<Option<Cow<'_, TagValue>>> {
        if Self::can_fast_default_tag(tag, self.state.uses_builtin_dump_codec) {
            return Ok(self.state.tags.get_field_defaulted(tag));
        }
        if let Some(explicit) = self.get_field(tag) {
            return Ok(Some(explicit));
        }
        if tag == tag_ids::YCBCRSUBSAMPLING
            && let Some(sub) = self.state.inferred_ycbcr_subsampling
        {
            self.ifd_file.tracker().check_single(4)?;
            return Ok(Some(Cow::Owned(TagValue::Shorts(vec![sub[0], sub[1]]))));
        }
        self.state
            .tags
            .get_field_defaulted_budgeted(tag, Some(self.ifd_file.tracker()))
    }

    /// Queries a typed [`CodecOptionValue`] directly from the active codec (falling back to
    /// remembered pending options or `JPEGTABLES` tag storage when raw copies are omitted).
    #[must_use]
    pub fn get_codec_option(&self, tag: u32) -> Option<CodecOptionValue> {
        if let Some(opt) = self
            .state
            .active_codec
            .as_ref()
            .and_then(|c| c.get_option(tag))
        {
            return Some(opt);
        }
        if let Some((_, opt)) = self
            .state
            .pending_codec_options
            .iter()
            .rev()
            .find(|(t, _)| *t == tag)
        {
            return Some(opt.clone());
        }
        if tag == tag_ids::JPEGTABLES
            && self.state.layout.compression == compression::JPEG
            && let Some(TagValue::Bytes(b) | TagValue::Undefined(b)) =
                self.state.tags.get_field(tag_ids::JPEGTABLES)
        {
            self.ifd_file.tracker().check_single(b.len() as u64).ok()?;
            return Some(CodecOptionValue::Bytes(b.clone()));
        }
        None
    }

    /// Returns `true` if `tag` is explicitly set (including active or deferred strile arrays).
    #[must_use]
    pub fn has_field(&self, tag: u32) -> bool {
        if self.state.ojpeg_jif_only
            && matches!(tag, tag_ids::STRIPOFFSETS | tag_ids::STRIPBYTECOUNTS)
        {
            return false;
        }
        if is_strile_tag(tag) {
            let matches_org = matches!(
                (self.state.layout.is_tiled, tag),
                (false, tag_ids::STRIPOFFSETS | tag_ids::STRIPBYTECOUNTS)
                    | (true, tag_ids::TILEOFFSETS | tag_ids::TILEBYTECOUNTS)
            );
            if !matches_org {
                return false;
            }
            if self.state.layout.arrays.is_allocated() {
                return true;
            }
            return self.state.layout.arrays.is_deferred()
                && u16::try_from(tag)
                    .ok()
                    .is_some_and(|t| self.ifd_file.has_disk_entry(t));
        }
        if self.state.tags.has_field(tag) {
            return true;
        }
        tag == tag_ids::YCBCRSUBSAMPLING
            && self.state.layout.compression == compression::OJPEG
            && self.state.inferred_ycbcr_subsampling.is_some()
    }

    /// Sets a `u16` scalar tag without heap vector allocation when updating scalar storage (`TIFFSetField`).
    #[inline]
    pub fn set_field_u16(&mut self, tag: u32, val: u16) -> Result<()> {
        if self
            .state
            .try_hot_u16(self.mode.is_write, &self.registry, tag, val)
        {
            return Ok(());
        }
        self.set_field_scalar(tag, ScalarArg::U16(val))
    }

    /// Sets a `u32` scalar tag without heap vector allocation when updating scalar storage (`TIFFSetField`).
    #[inline]
    pub fn set_field_u32(&mut self, tag: u32, val: u32) -> Result<()> {
        if self
            .state
            .try_hot_u32(self.mode.is_write, &self.registry, tag, val)
        {
            return Ok(());
        }
        self.set_field_scalar(tag, ScalarArg::U32(val))
    }

    /// Sets a `u64` scalar tag without heap vector allocation when updating scalar storage (`TIFFSetField`).
    #[inline]
    pub fn set_field_u64(&mut self, tag: u32, val: u64) -> Result<()> {
        self.set_field_scalar(tag, ScalarArg::U64(val))
    }

    /// Sets an `f64` scalar tag without heap vector allocation when updating scalar storage (`TIFFSetField`).
    #[inline]
    pub fn set_field_f64(&mut self, tag: u32, val: f64) -> Result<()> {
        if self
            .state
            .try_hot_f64(self.mode.is_write, &self.registry, tag, val)
        {
            return Ok(());
        }
        self.set_field_scalar(tag, ScalarArg::F64(val))
    }

    /// Sets a [`Rational`] scalar tag without heap vector allocation when updating scalar storage (`TIFFSetField`).
    #[inline]
    pub fn set_field_rational(&mut self, tag: u32, val: Rational) -> Result<()> {
        if self
            .state
            .try_hot_rational(self.mode.is_write, &self.registry, tag, val)
        {
            return Ok(());
        }
        self.set_field_scalar(tag, ScalarArg::Rational(val))
    }

    #[inline]
    fn set_field_scalar(&mut self, tag: u32, scalar: ScalarArg) -> Result<()> {
        let inline_limit = self.ifd_file.format().inline_limit() as u64;
        self.state.set_field_scalar_inner(
            self.mode.is_write,
            &mut self.registry,
            &self.codec_registry,
            &self.ifd_file.tracker_arc(),
            self.fax_fill_func,
            self.custom_none_overrides,
            self.simd_level,
            inline_limit,
            tag,
            scalar,
        )
    }

    /// Sets a tag or codec pseudo-tag on the current directory (`TIFFSetField`).
    ///
    /// Accepts [`TagValue`] or scalar values (`u16`, `u32`, `u64`, `f64`, [`Rational`], `&str`) via
    /// [`IntoFieldValue`](crate::tags::IntoFieldValue). Runtime decode pseudo-tags (`>= 65536`
    /// including `PERSAMPLE`, plus `JBIGOPTIONS`) are also accepted on read-only handles to match
    /// `TIFFSetField(JPEGCOLORMODE, ...)` and `TIFFSetField(PERSAMPLE, ...)` semantics.
    #[inline]
    pub fn set_field<'a>(
        &mut self,
        tag: u32,
        value: impl crate::tags::IntoFieldValue<'a>,
    ) -> Result<()> {
        self.set_field_arg(tag, value.into_field_arg())
    }

    #[inline]
    fn set_field_arg(&mut self, tag: u32, arg: FieldArg<'_>) -> Result<()> {
        match arg {
            FieldArg::U16(v) => self.set_field_u16(tag, v),
            FieldArg::U32(v) => self.set_field_u32(tag, v),
            FieldArg::U64(v) => self.set_field_u64(tag, v),
            FieldArg::F64(v) => self.set_field_f64(tag, v),
            FieldArg::Rational(v) => self.set_field_rational(tag, v),
            FieldArg::Str(s) => self.set_field_str(tag, s),
            FieldArg::Owned(tv) => self.set_field_owned(tag, tv),
        }
    }

    fn set_field_str(&mut self, tag: u32, s: &str) -> Result<()> {
        if tag == tag_ids::PERSAMPLE {
            return Err(TiffError::InvalidParameter(
                "PERSAMPLE expects integer".into(),
            ));
        }
        if is_runtime_pseudo_tag(tag) {
            return Err(TiffError::InvalidParameter(format!(
                "unsupported codec pseudo-tag {tag} value"
            )));
        }
        if is_strile_tag(tag) {
            return Err(TiffError::InvalidParameter(format!(
                "strile tag {tag} is managed by raster I/O state"
            )));
        }
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        let (tag_u16, meta) = self
            .state
            .tags
            .validate_ascii_str_set(&self.registry, tag, s)?;
        let inline_limit = self.ifd_file.format().inline_limit() as u64;
        let s_len_u64 = u64::try_from(s.len()).unwrap_or(u64::MAX);
        let new_bytes = if s_len_u64 > inline_limit {
            s_len_u64
        } else {
            0
        };
        let old_bytes = self.state.tags.get_field(tag).map_or(0, |v| {
            crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit)
        });
        let tracker = self.ifd_file.tracker_arc();
        if new_bytes > 0 {
            tracker.check_single(new_bytes)?;
        }
        let prev_res = self.state.tags_payload_res.bytes();
        let next_res = prev_res.saturating_sub(old_bytes).saturating_add(new_bytes);
        if next_res != prev_res {
            self.state.tags_payload_res.resize_aggregate(next_res)?;
        }
        if let Err(err) =
            self.state
                .tags
                .set_ascii_str_validated(&mut self.registry, tag, tag_u16, meta, s)
        {
            if next_res != prev_res {
                drop(self.state.tags_payload_res.resize_aggregate(prev_res));
            }
            return Err(err);
        }
        self.state.finish_set_field_update(
            tag,
            false,
            false,
            &self.codec_registry,
            &tracker,
            self.fax_fill_func,
            self.custom_none_overrides,
            self.simd_level,
        );
        Ok(())
    }

    fn set_field_owned(&mut self, tag: u32, tv: TagValue) -> Result<()> {
        if !is_runtime_pseudo_tag(tag) && !is_strile_tag(tag) {
            let hot_ok = match &tv {
                TagValue::Longs(v) if v.len() == 1 => {
                    self.state
                        .try_hot_u32(self.mode.is_write, &self.registry, tag, v[0])
                }
                TagValue::Rationals(v) if v.len() == 1 => {
                    self.state
                        .try_hot_rational(self.mode.is_write, &self.registry, tag, v[0])
                }
                TagValue::Shorts(v) if v.len() == 1 => {
                    self.state
                        .try_hot_u16(self.mode.is_write, &self.registry, tag, v[0])
                }
                _ => false,
            };
            if hot_ok {
                return Ok(());
            }
        }
        let inline_limit = self.ifd_file.format().inline_limit() as u64;
        self.state.set_field_inner(
            self.mode.is_write,
            &mut self.registry,
            &self.codec_registry,
            &self.ifd_file.tracker_arc(),
            self.fax_fill_func,
            self.custom_none_overrides,
            self.simd_level,
            inline_limit,
            tag,
            tv,
        )
    }

    /// Sets a typed [`CodecOptionValue`] on the active codec (and remembers it across codec setup).
    pub fn set_codec_option(&mut self, tag: u32, opt: CodecOptionValue) -> Result<()> {
        self.state.set_codec_option_inner(
            self.mode.is_write,
            &self.codec_registry,
            &self.ifd_file.tracker_arc(),
            self.fax_fill_func,
            self.custom_none_overrides,
            self.simd_level,
            tag,
            opt,
        )
    }

    /// Installs or clears a custom CCITT Fax run-filler callback (`TIFFTAG_FAXFILLFUNC`).
    pub fn set_fax_fill_func(&mut self, func: Option<FaxFillFunc>) -> Result<()> {
        self.fax_fill_func = func;
        self.state.clear_read_buf_state();
        self.state.codec_decode_ready = false;
        self.state.codec_encode_ready = false;
        self.state.invalidate_slice_caches();
        if let Some(codec) = self.state.active_codec.as_mut() {
            let _accepted: bool =
                codec.set_option(tag_ids::FAXFILLFUNC, &CodecOptionValue::FaxFillFunc(func))?;
        }
        Ok(())
    }

    /// Removes `tag` from the active writable directory (`TIFFUnsetField`).
    pub fn unset_field(&mut self, tag: u32) -> bool {
        let inline_limit = self.ifd_file.format().inline_limit() as u64;
        self.state.unset_field_inner(
            self.mode.is_write,
            &mut self.registry,
            &self.codec_registry,
            &self.ifd_file.tracker_arc(),
            self.fax_fill_func,
            self.custom_none_overrides,
            self.simd_level,
            inline_limit,
            tag,
        )
    }

    /// Formats the active directory using [`crate::tags::print_directory`], including synthesized strile tables.
    pub fn print_directory(&self, out: &mut impl fmt::Write, flags: PrintFlags) -> fmt::Result {
        self.print_directory_dyn(out, flags)
    }

    fn print_directory_dyn(&self, out: &mut dyn fmt::Write, flags: PrintFlags) -> fmt::Result {
        let deferred_pair = if flags.contains(PrintFlags::STRIPS)
            && !self.state.layout.arrays.is_allocated()
            && self.state.layout.arrays.is_deferred()
        {
            let (off_tag, cnt_tag) = if self.state.layout.is_tiled {
                (tag_ids::TILEOFFSETS, tag_ids::TILEBYTECOUNTS)
            } else {
                (tag_ids::STRIPOFFSETS, tag_ids::STRIPBYTECOUNTS)
            };
            match (self.get_field(off_tag), self.get_field(cnt_tag)) {
                (Some(offs), Some(cnts)) => Some((offs, cnts)),
                _ => None,
            }
        } else {
            None
        };
        print_directory_inner(
            out,
            &self.state.tags,
            &self.registry,
            &self.state.layout,
            self.current_dir_offset(),
            flags,
            deferred_pair
                .as_ref()
                .map(|(o, c)| (o.as_ref(), c.as_ref())),
        )
    }

    // -----------------------------------------------------------------------
    // Directory Navigation & COG Strile Management
    // -----------------------------------------------------------------------

    fn checkpoint_if_dirty(&mut self) -> Result<()> {
        if self.mode.is_write
            && self.has_active_ifd()
            && (self.state.tags_dirty
                || self.state.strile_dirty
                || matches!(
                    self.state.buf_state,
                    StripBufState::WriteStrip { dirty: true, .. }
                ))
        {
            let _off: u64 = self.checkpoint_directory()?;
        }
        Ok(())
    }

    fn reset_directory_state(&mut self, domain: FieldDomain) {
        self.state.release_all_budgets();
        self.state =
            DirectoryRasterState::blank(domain, &self.ifd_file.tracker_arc(), self.mode.strip_chop);
        drop(self.refresh_active_codec());
        self.sync_rgba_header();
    }

    fn rollback_failed_navigation(
        &mut self,
        prev_had_ifd: bool,
        prev_dir: Option<u32>,
        prev_off: u64,
        prev_domain: FieldDomain,
    ) {
        if !prev_had_ifd {
            self.ifd_file.clear_current();
            self.ifd_current_suppressed = true;
            self.reset_directory_state(FieldDomain::Main);
            return;
        }
        let already_at_prev = self.ifd_file.current_ifd().is_some()
            && self.ifd_file.current_directory() == prev_dir
            && self.ifd_file.current_dir_offset() == prev_off;
        let restored = already_at_prev
            || if let Some(idx) = prev_dir {
                matches!(self.ifd_file.set_directory(idx), Ok(true))
            } else if prev_off > 0 {
                self.ifd_file.set_sub_directory(prev_off).is_ok()
            } else {
                self.ifd_file.create_directory().is_ok()
            };
        if restored {
            self.ifd_current_suppressed = false;
        } else {
            self.ifd_file.clear_current();
            self.ifd_current_suppressed = true;
            self.reset_directory_state(prev_domain);
        }
    }

    fn navigate_directory_with<F>(
        &mut self,
        target_domain: FieldDomain,
        enforce_raster_tags: bool,
        step_fn: F,
    ) -> Result<bool>
    where
        F: FnOnce(&mut IfdFile<I>) -> Result<bool>,
    {
        self.checkpoint_if_dirty()?;
        self.navigate_after_checkpoint_with(target_domain, enforce_raster_tags, step_fn)
    }

    fn navigate_after_checkpoint_with<F>(
        &mut self,
        target_domain: FieldDomain,
        enforce_raster_tags: bool,
        step_fn: F,
    ) -> Result<bool>
    where
        F: FnOnce(&mut IfdFile<I>) -> Result<bool>,
    {
        let prev_had_ifd = self.has_active_ifd();
        let prev_dir = self.current_directory();
        let prev_off = self.current_dir_offset();
        let prev_domain = self.state.tags.domain();

        let advanced = match step_fn(&mut self.ifd_file) {
            Ok(v) => v,
            Err(err) => {
                self.rollback_failed_navigation(prev_had_ifd, prev_dir, prev_off, prev_domain);
                return Err(err);
            }
        };
        if !advanced {
            return Ok(false);
        }
        if let Err(err) = self.reload_active_directory_opts(target_domain, enforce_raster_tags) {
            self.rollback_failed_navigation(prev_had_ifd, prev_dir, prev_off, prev_domain);
            return Err(err);
        }
        Ok(true)
    }

    /// Advances to the next directory in the chain (`TIFFReadDirectory`).
    ///
    /// When no active directory is loaded (e.g. `'h'` mode or after unlinking the active
    /// directory), loads directory `0` if present.
    pub fn read_directory(&mut self) -> Result<bool> {
        // Checkpoint errors belong to the current dirty IFD and must propagate
        // instead of being downgraded to end-of-directory `Ok(false)`.
        self.checkpoint_if_dirty()?;
        let use_dir0 = !self.has_active_ifd();
        match self.navigate_after_checkpoint_with(FieldDomain::Main, true, |ifd| {
            if use_dir0 {
                ifd.set_directory(0)
            } else {
                ifd.next_directory()
            }
        }) {
            Ok(v) => Ok(v),
            Err(
                TiffError::CycleDetected(_)
                | TiffError::CorruptIfd(_)
                | TiffError::InvalidHeader(_)
                | TiffError::InvalidTag(_)
                | TiffError::InvalidDataType(_)
                | TiffError::InvalidDimensions(_)
                | TiffError::Overflow(_),
            ) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Switches the active directory to 0-based `dir_index` (`TIFFSetDirectory`).
    pub fn set_directory(&mut self, dir_index: u32) -> Result<bool> {
        self.navigate_directory_with(FieldDomain::Main, true, |ifd| ifd.set_directory(dir_index))
    }

    /// Loads an arbitrary sub-directory at byte `offset` (`TIFFSetSubDirectory`).
    pub fn set_sub_directory(&mut self, offset: u64) -> Result<()> {
        self.set_sub_directory_in_domain(offset, FieldDomain::Main)
    }

    /// Loads a sub-directory at byte `offset` using the specified [`FieldDomain`]
    /// (for custom/EXIF/GPS directories opened via explicit file offset).
    pub fn set_sub_directory_in_domain(&mut self, offset: u64, domain: FieldDomain) -> Result<()> {
        let _advanced =
            self.navigate_directory_with(domain, domain == FieldDomain::Main, |ifd| {
                ifd.set_sub_directory(offset)?;
                Ok(true)
            })?;
        Ok(())
    }

    /// Navigates into the `index`-th `SubIFD` listed in `SubIFDs (330)`.
    pub fn read_sub_ifd(&mut self, index: usize) -> Result<bool> {
        self.ensure_active_ifd()?;
        self.navigate_directory_with(FieldDomain::Main, false, |ifd| ifd.read_sub_ifd(index))
    }

    /// Navigates into `EXIFIFD (34665)` referenced by the current directory, if present.
    pub fn read_exif_directory(&mut self) -> Result<bool> {
        self.ensure_active_ifd()?;
        self.navigate_directory_with(FieldDomain::Exif, true, IfdFile::read_exif_directory)
    }

    /// Navigates into `GPSIFD (34853)` referenced by the current directory, if present.
    pub fn read_gps_directory(&mut self) -> Result<bool> {
        self.ensure_active_ifd()?;
        self.navigate_directory_with(FieldDomain::Gps, true, IfdFile::read_gps_directory)
    }

    /// Navigates into `INTEROPERABILITYIFD (40965)` referenced by the current directory.
    pub fn read_interoperability_directory(&mut self) -> Result<bool> {
        self.ensure_active_ifd()?;
        self.navigate_directory_with(
            FieldDomain::Interop,
            true,
            IfdFile::read_interoperability_directory,
        )
    }

    /// Creates a fresh blank main directory (`TIFFCreateDirectory`).
    pub fn create_directory(&mut self) -> Result<()> {
        self.ifd_file.create_directory()?;
        self.ifd_current_suppressed = false;
        self.reset_directory_state(FieldDomain::Main);
        Ok(())
    }

    /// Creates an unlinked custom or `SubIFD` directory (`TIFFCreateCustomDirectory`) in [`FieldDomain::Main`].
    pub fn create_custom_directory(&mut self) -> Result<()> {
        self.create_custom_directory_in(FieldDomain::Main)
    }

    /// Creates an unlinked custom directory scoped to `domain` (e.g., `FieldDomain::Exif`).
    pub fn create_custom_directory_in(&mut self, domain: FieldDomain) -> Result<()> {
        self.ifd_file.create_custom_directory()?;
        self.ifd_current_suppressed = false;
        self.reset_directory_state(domain);
        Ok(())
    }

    fn flush_pending_codec_tags(&mut self) -> Result<()> {
        if self.state.tags.domain() != FieldDomain::Main {
            return Ok(());
        }
        let mut post_tags = self
            .state
            .active_codec
            .as_mut()
            .map_or_else(Vec::new, |c| c.take_post_encode_tags());
        if post_tags.is_empty()
            && self.state.layout.compression == compression::LERC
            && self
                .state
                .tags
                .get_field(tag_ids::LERC_PARAMETERS)
                .is_none()
            && let Some(tv) = self
                .state
                .active_codec
                .as_ref()
                .and_then(|c| c.get_option(tag_ids::LERC_PARAMETERS))
                .and_then(|opt| codec_option_to_tag_value(tag_ids::LERC_PARAMETERS, &opt))
        {
            post_tags.push((tag_ids::LERC_PARAMETERS, tv));
        }
        if post_tags.is_empty() {
            return Ok(());
        }
        let inline_limit = self.ifd_file.format().inline_limit() as u64;
        apply_post_encode_tags(
            &mut self.state,
            &mut self.registry,
            self.ifd_file.tracker(),
            inline_limit,
            post_tags,
        )
    }

    /// Writes pending raster data and syncs the active directory while keeping it active (`TIFFCheckpointDirectory`).
    pub fn checkpoint_directory(&mut self) -> Result<u64> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        self.flush_data()?;
        self.flush_pending_codec_tags()?;
        self.ensure_deferred_striles_loaded_if_needed()?;
        let sync_non_strile = !self.state.deferred_strile_mode || self.state.tags_dirty;
        let sync_striles = !self.state.deferred_strile_mode
            && (!self.state.ojpeg_jif_only || self.state.strile_dirty);
        sync_state_to_ifd_file(
            &self.state.tags,
            &self.state.layout,
            sync_non_strile,
            sync_striles,
            &mut self.ifd_file,
        )?;
        let off = self.ifd_file.checkpoint_directory()?;
        self.state.tags_dirty = false;
        self.state.strile_dirty = false;
        self.logical_write_offset = self.ifd_file.io().len()?;
        Ok(off)
    }

    /// Unconditionally relocates and rewrites the active directory at EOF (`TIFFRewriteDirectory`).
    pub fn rewrite_directory(&mut self) -> Result<u64> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        self.flush_data()?;
        self.flush_pending_codec_tags()?;
        self.ensure_deferred_striles_loaded_if_needed()?;
        let sync_striles = !self.state.ojpeg_jif_only || self.state.strile_dirty;
        sync_state_to_ifd_file(
            &self.state.tags,
            &self.state.layout,
            true,
            sync_striles,
            &mut self.ifd_file,
        )?;
        let off = self.ifd_file.rewrite_directory()?;
        self.state.tags_dirty = false;
        self.state.strile_dirty = false;
        self.state.deferred_strile_mode = false;
        self.logical_write_offset = self.ifd_file.io().len()?;
        Ok(off)
    }

    /// Flushes and writes the active directory, advancing to a fresh unsaved directory (`TIFFWriteDirectory`).
    pub fn write_directory(&mut self) -> Result<u64> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        self.flush_data()?;
        self.flush_pending_codec_tags()?;
        self.ensure_deferred_striles_loaded_if_needed()?;
        let sync_striles = !self.state.ojpeg_jif_only || self.state.strile_dirty;
        sync_state_to_ifd_file(
            &self.state.tags,
            &self.state.layout,
            true,
            sync_striles,
            &mut self.ifd_file,
        )?;
        let off = self.ifd_file.write_directory()?;
        self.ifd_current_suppressed = false;
        self.reset_directory_state(FieldDomain::Main);
        self.logical_write_offset = self.ifd_file.io().len()?;
        Ok(off)
    }

    /// Writes an unlinked custom/`SubIFD`/EXIF directory and resets to a blank main directory.
    pub fn write_custom_directory(&mut self) -> Result<u64> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        sync_state_to_ifd_file(
            &self.state.tags,
            &self.state.layout,
            true,
            false,
            &mut self.ifd_file,
        )?;
        let off = self.ifd_file.write_custom_directory()?;
        self.ifd_current_suppressed = false;
        self.reset_directory_state(FieldDomain::Main);
        self.logical_write_offset = self.ifd_file.io().len()?;
        Ok(off)
    }

    /// Unlinks the 0-based main directory `dir_index` from the IFD chain.
    pub fn unlink_directory(&mut self, dir_index: u32) -> Result<()> {
        let was_active = self.current_directory() == Some(dir_index);
        self.ifd_file.unlink_directory(dir_index)?;
        if was_active || self.ifd_file.current_ifd().is_none() {
            self.ifd_current_suppressed = false;
            self.reset_directory_state(FieldDomain::Main);
        }
        Ok(())
    }

    /// Unlinks a 1-based directory number (`1` = first directory), matching C `TIFFUnlinkDirectory`.
    pub fn unlink_directory_one_based(&mut self, dirnum: u32) -> Result<()> {
        let was_active = dirnum > 0 && self.current_directory() == Some(dirnum - 1);
        self.ifd_file.unlink_directory_one_based(dirnum)?;
        if was_active || self.ifd_file.current_ifd().is_none() {
            self.ifd_current_suppressed = false;
            self.reset_directory_state(FieldDomain::Main);
        }
        Ok(())
    }

    /// Marks the active unsaved directory for metadata-first COG deferred strile writing
    /// (`TIFFDeferStrileArrayWriting`).
    pub fn defer_strile_array_writing(&mut self) -> Result<()> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        self.ensure_deferred_striles_loaded_if_needed()?;
        if self.state.layout.image_width == 0 || self.state.layout.image_length == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "ImageWidth and ImageLength must be set before defer_strile_array_writing",
            )));
        }
        let kind = if self.state.layout.is_tiled {
            StrileKind::Tiles
        } else {
            StrileKind::Strips
        };
        let count = if self.state.layout.is_tiled {
            self.state.layout.number_of_tiles()?
        } else {
            self.state.layout.number_of_strips()?
        };
        let mut staged_layout = clone_layout_scalars(&self.state.layout);
        staged_layout
            .arrays
            .set_tracker(self.ifd_file.tracker_arc());
        let count_usize = count as usize;
        staged_layout.setup_strips_checked(Some(self.ifd_file.tracker()))?;
        let prev_committed_len = self.state.committed_strips.len();
        let prev_committed_cap = self.state.committed_strips.capacity();
        reserve_capacity_owned(
            &mut self.state.committed_strips,
            &mut self.state.committed_strips_res,
            count_usize,
        )?;

        if let Err(err) = sync_state_to_ifd_file(
            &self.state.tags,
            &self.state.layout,
            true,
            false,
            &mut self.ifd_file,
        )
        .and_then(|()| self.ifd_file.defer_strile_array_writing(kind, count_usize))
        {
            rollback_vec_owned(
                &mut self.state.committed_strips,
                &mut self.state.committed_strips_res,
                prev_committed_len,
                prev_committed_cap,
            );
            return Err(err);
        }
        self.state.layout.arrays.release_budget();
        self.state.layout = staged_layout;
        self.state.committed_strips.resize(count_usize, false);
        self.state.strile_arrays_initialized = true;
        self.state.deferred_strile_mode = true;
        self.state.writing_started = true;
        self.state.tags.set_writing_started(true);
        self.state.tags_dirty = false;
        self.state.invalidate_slice_caches();
        self.sync_strile_cache();
        Ok(())
    }

    /// Flushes deferred `Strip*` or `Tile*` arrays in place into the written IFD
    /// (`TIFFForceStrileArrayWriting`).
    pub fn force_strile_array_writing(&mut self) -> Result<StrileKind> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        self.flush_data()?;
        self.ensure_deferred_striles_loaded_if_needed()?;
        let kind = self.ifd_file.force_strile_array_writing()?;
        self.state.strile_dirty = false;
        Ok(kind)
    }

    // -----------------------------------------------------------------------
    // Geometry & Strile Queries
    // -----------------------------------------------------------------------

    /// Returns bytes per stored scanline (`TIFFScanlineSize`).
    pub fn scanline_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.scanline_size64()?)
    }

    /// Returns `u64` bytes per stored scanline (`TIFFScanlineSize64`).
    pub fn scanline_size64(&self) -> Result<u64> {
        self.state.scanline_size64()
    }

    /// Returns unpacked raster scanline bytes across all samples (`TIFFRasterScanlineSize`).
    pub fn raster_scanline_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.raster_scanline_size64()?)
    }

    /// Returns `u64` unpacked raster scanline bytes across all samples (`TIFFRasterScanlineSize64`).
    pub fn raster_scanline_size64(&self) -> Result<u64> {
        self.state.raster_scanline_size64()
    }

    /// Returns nominal uncompressed strip byte size (`TIFFStripSize`).
    pub fn strip_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.strip_size64()?)
    }

    /// Returns `u64` nominal uncompressed strip byte size (`TIFFStripSize64`).
    pub fn strip_size64(&self) -> Result<u64> {
        self.state.strip_size64()
    }

    /// Returns uncompressed byte size of `nrows` scanlines (`TIFFVStripSize`).
    pub fn vstrip_size(&self, nrows: u32) -> Result<usize> {
        checked_u64_to_tmsize(self.vstrip_size64(nrows)?)
    }

    /// Returns `u64` uncompressed byte size of `nrows` scanlines (`TIFFVStripSize64`).
    pub fn vstrip_size64(&self, nrows: u32) -> Result<u64> {
        self.state.vstrip_size64(nrows)
    }

    /// Returns recorded compressed byte count for `strip` (`TIFFRawStripSize`).
    pub fn raw_strip_size(&self, strip: u32) -> Result<usize> {
        checked_u64_to_tmsize(self.raw_strip_size64(strip)?)
    }

    /// Returns `u64` recorded compressed byte count for `strip` (`TIFFRawStripSize64`).
    pub fn raw_strip_size64(&self, strip: u32) -> Result<u64> {
        if self.state.layout.arrays.is_deferred() {
            let total = self.state.layout.number_of_strips()?;
            if strip >= total {
                return Err(TiffError::OutOfBounds(format!(
                    "strip {strip} out of range (total {total})"
                )));
            }
            let (_, bc) = read_strile_entry_or_deferred(&self.ifd_file, &self.state.layout, strip)?;
            if bc == 0 {
                return Err(TiffError::OutOfBounds(format!(
                    "strip {strip} has zero/unset raw byte count"
                )));
            }
            return Ok(bc);
        }
        self.state.layout.raw_strip_size64(strip)
    }

    /// Returns bytes per tile row (`TIFFTileRowSize`).
    pub fn tile_row_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.tile_row_size64()?)
    }

    /// Returns `u64` bytes per tile row (`TIFFTileRowSize64`).
    pub fn tile_row_size64(&self) -> Result<u64> {
        self.state.tile_row_size64()
    }

    /// Returns full 3D tile byte size (`TIFFTileSize`).
    pub fn tile_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.tile_size64()?)
    }

    /// Returns `u64` full 3D tile byte size (`TIFFTileSize64`).
    pub fn tile_size64(&self) -> Result<u64> {
        self.state.tile_size64()
    }

    /// Returns uncompressed byte size of `nrows` tile rows across `tile_depth` (`TIFFVTileSize`).
    pub fn vtile_size(&self, nrows: u32) -> Result<usize> {
        checked_u64_to_tmsize(self.vtile_size64(nrows)?)
    }

    /// Returns `u64` uncompressed byte size of `nrows` tile rows across `tile_depth` (`TIFFVTileSize64`).
    pub fn vtile_size64(&self, nrows: u32) -> Result<u64> {
        self.state.vtile_size64(nrows)
    }

    /// Computes a ~8 KiB target `RowsPerStrip` (`TIFFDefaultStripSize`).
    pub fn default_strip_size(&self, request: u32) -> Result<u32> {
        self.state.layout.default_strip_size(request)
    }

    /// Rounds `(width, height)` up to multiples of 16 (`TIFFDefaultTileSize`).
    #[must_use]
    pub fn default_tile_size(&self, width: u32, height: u32) -> (u32, u32) {
        StrileLayout::default_tile_size(width, height)
    }

    /// Returns total strips across all planes (`TIFFNumberOfStrips`).
    pub fn number_of_strips(&self) -> Result<u32> {
        self.state.layout.number_of_strips()
    }

    /// Returns total tiles across all planes (`TIFFNumberOfTiles`).
    pub fn number_of_tiles(&self) -> Result<u32> {
        self.state.layout.number_of_tiles()
    }

    /// Returns the actual strip or tile count (`number_of_tiles` when `is_tiled`, else strip count).
    pub fn number_of_striles(&self) -> Result<u32> {
        self.state.layout.number_of_striles()
    }

    /// Computes linear strip index for `(row, sample)` (`TIFFComputeStrip`).
    pub fn compute_strip(&self, row: u32, sample: u16) -> Result<u32> {
        self.state.layout.compute_strip_checked(row, sample)
    }

    /// Computes linear tile index for `(x, y, z, sample)` (`TIFFComputeTile`).
    pub fn compute_tile(&self, x: u32, y: u32, z: u32, sample: u16) -> Result<u32> {
        self.state.layout.check_tile_checked(x, y, z, sample)?;
        self.state.layout.compute_tile(x, y, z, sample)
    }

    /// Checks whether `(x, y, z, sample)` lies within image bounds (`TIFFCheckTile`).
    #[must_use]
    pub const fn check_tile(&self, x: u32, y: u32, z: u32, sample: u16) -> bool {
        self.state.layout.check_tile(x, y, z, sample)
    }

    /// Returns the file offset of strile `index`.
    pub fn strile_offset(&self, index: u32) -> Result<u64> {
        if self.state.layout.arrays.is_deferred() {
            return read_strile_entry_or_deferred(&self.ifd_file, &self.state.layout, index)
                .map(|(off, _)| off);
        }
        self.state.layout.arrays.strile_offset(index)
    }

    /// Returns the recorded byte count of strile `index`.
    pub fn strile_byte_count(&self, index: u32) -> Result<u64> {
        if self.state.layout.arrays.is_deferred() {
            return read_strile_entry_or_deferred(&self.ifd_file, &self.state.layout, index)
                .map(|(_, bc)| bc);
        }
        self.state.layout.arrays.strile_bytecount(index)
    }

    /// C-parity offset lookup (`TIFFGetStrileOffsetWithErr`), returning `(0, true)` on error.
    #[must_use]
    pub fn strile_offset_with_err(&self, index: u32) -> (u64, bool) {
        if self.state.layout.arrays.is_deferred() {
            return match read_strile_entry_or_deferred(&self.ifd_file, &self.state.layout, index) {
                Ok((off, _)) => (off, false),
                Err(_) => (0, true),
            };
        }
        self.state.layout.arrays.strile_offset_with_err(index)
    }

    /// C-parity byte-count lookup (`TIFFGetStrileByteCountWithErr`), returning `(0, true)` on error.
    #[must_use]
    pub fn strile_byte_count_with_err(&self, index: u32) -> (u64, bool) {
        if self.state.layout.arrays.is_deferred() {
            return match read_strile_entry_or_deferred(&self.ifd_file, &self.state.layout, index) {
                Ok((_, bc)) => (bc, false),
                Err(_) => (0, true),
            };
        }
        self.state.layout.arrays.strile_bytecount_with_err(index)
    }

    // -----------------------------------------------------------------------
    // Buffering Setup & Flush State Machine
    // -----------------------------------------------------------------------

    fn validate_write_preconditions(&self, tiles: bool, require_encode: bool) -> Result<u32> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        if self.state.layout.image_width == 0 || self.state.layout.image_length == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "ImageWidth and ImageLength must be non-zero before writing",
            )));
        }
        if tiles != self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(if tiles {
                String::from("cannot write tiles to a stripped directory")
            } else {
                String::from("cannot write strips or scanlines to a tiled directory")
            }));
        }
        if tiles
            && (self.state.layout.tile_width == 0
                || self.state.layout.tile_length == 0
                || !self.state.layout.tile_width.is_multiple_of(16)
                || !self.state.layout.tile_length.is_multiple_of(16))
        {
            return Err(TiffError::InvalidDimensions(String::from(
                "TileWidth and TileLength must be positive multiples of 16",
            )));
        }
        self.state
            .check_write_codec(&self.codec_registry, require_encode)?;
        let expected_count = if tiles {
            self.state.layout.number_of_tiles()?
        } else {
            self.state.layout.number_of_strips()?
        };
        if expected_count == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "strile count must be non-zero",
            )));
        }
        Ok(expected_count)
    }

    /// Validates that the current writable directory is properly configured for strips (`tiles = false`)
    /// or tiles (`tiles = true`), allocating strile arrays and locking non-mutable tags (`TIFFWriteCheck`).
    pub fn write_check(&mut self, tiles: bool) -> Result<()> {
        let expected_count = self.validate_write_preconditions(tiles, false)?;
        self.ensure_deferred_striles_loaded_if_needed()?;

        let prev_arrays_allocated = self.state.layout.arrays.is_allocated();
        let prev_committed_len = self.state.committed_strips.len();
        let prev_committed_cap = self.state.committed_strips.capacity();
        if !prev_arrays_allocated {
            self.state
                .layout
                .setup_strips_checked(Some(self.ifd_file.tracker()))?;
        } else if self.state.layout.arrays.len() != expected_count as usize {
            return Err(TiffError::InvalidDimensions(format!(
                "strile array length {} does not match expected count {expected_count}",
                self.state.layout.arrays.len()
            )));
        }
        let total = self.state.layout.arrays.len();
        debug_assert!(total > 0);
        if self.state.committed_strips.len() != total
            && let Err(err) = reserve_len_owned(
                &mut self.state.committed_strips,
                &mut self.state.committed_strips_res,
                total,
            )
        {
            if !prev_arrays_allocated {
                self.state.layout.arrays.release_budget();
                self.state.layout.arrays = StrileArrays::new();
                self.state
                    .layout
                    .arrays
                    .set_tracker(self.ifd_file.tracker_arc());
            }
            return Err(err);
        }
        if !self.state.strile_arrays_initialized {
            if let Err(err) = ensure_ifd_strile_arrays(&mut self.ifd_file, tiles, total) {
                rollback_vec_owned(
                    &mut self.state.committed_strips,
                    &mut self.state.committed_strips_res,
                    prev_committed_len,
                    prev_committed_cap,
                );
                if !prev_arrays_allocated {
                    self.state.layout.arrays.release_budget();
                    self.state.layout.arrays = StrileArrays::new();
                    self.state
                        .layout
                        .arrays
                        .set_tracker(self.ifd_file.tracker_arc());
                }
                return Err(err);
            }
            self.state.strile_arrays_initialized = true;
            self.sync_strile_cache();
        }
        self.state.ojpeg_jif_only = false;
        self.state.writing_started = true;
        self.state.tags.set_writing_started(true);
        Ok(())
    }

    /// Configures the internal raster decode buffer size (`TIFFReadBufferSetup`).
    pub fn read_buffer_setup(&mut self, size: Option<usize>) -> Result<()> {
        if self.mode.is_write {
            self.flush_data()?;
        }
        let target = match size {
            Some(s) => s,
            None => self.state.default_strile_buffer_size()?,
        };
        self.state.apply_strip_buf_setup(target, true)
    }

    /// Configures the internal raster encode buffer size (`TIFFWriteBufferSetup`).
    pub fn write_buffer_setup(&mut self, size: Option<usize>) -> Result<()> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.flush_data()?;
        let target = match size {
            Some(s) => s,
            None => self.state.default_strile_buffer_size()?,
        };
        self.state.apply_strip_buf_setup(target, false)
    }

    /// Flushes any buffered scanlines to disk (`TIFFFlushData`) without closing the active strip
    /// if more rows belong to it.
    pub fn flush_data(&mut self) -> Result<()> {
        if !self.mode.is_write {
            return Ok(());
        }
        let StripBufState::WriteStrip { strip, dirty: true } = self.state.buf_state else {
            return Ok(());
        };
        let rows_pop = self.state.write_buf_populated_rows;
        let data_len = self.state.vstrip_size(rows_pop)?;
        if data_len > self.state.strip_buf.len() {
            return Err(TiffError::InvalidDimensions(format!(
                "flush_data length {data_len} exceeds strip buffer {}",
                self.state.strip_buf.len()
            )));
        }
        let expected_rows = self.state.expected_rows_in_strip(strip);
        let plane = self.state.plane_for_strile(strip, false);
        let ctx = self.ensure_slice_codec_ctx();
        let strip_buf = core::mem::take(&mut self.state.strip_buf);
        let inline_limit = self.ifd_file.format().inline_limit() as u64;
        let enc_res = encode_strile_into_scratch_disjoint(
            self.ifd_file.tracker(),
            &mut self.state,
            &mut self.registry,
            self.simd_level,
            self.mode.host_fill_order,
            inline_limit,
            &ctx,
            plane,
            rows_pop,
            &strip_buf[..data_len],
        );
        self.state.strip_buf = strip_buf;
        enc_res?;
        let encoded = core::mem::take(&mut self.state.enc_scratch);
        let commit_res = self.commit_encoded_strile(strip, &encoded);
        self.state.enc_scratch = encoded;
        commit_res?;
        self.state.buf_state = StripBufState::WriteStrip {
            strip,
            dirty: false,
        };
        if rows_pop >= expected_rows
            && let Some(slot) = self.state.committed_strips.get_mut(strip as usize)
        {
            *slot = true;
        }
        Ok(())
    }

    /// Flushes buffered raster data, updates dirty directory metadata, and flushes the [`TiffIo`] stream (`TIFFFlush`).
    pub fn flush(&mut self) -> Result<()> {
        if self.mode.is_write {
            self.flush_data()?;
            if self.state.deferred_strile_mode
                && !self.state.tags_dirty
                && self.state.strile_dirty
                && self.ifd_file.current_dir_offset() > 0
            {
                let _kind: StrileKind = self.ifd_file.force_strile_array_writing()?;
                self.state.strile_dirty = false;
            } else if self.state.tags_dirty || self.state.strile_dirty {
                let _off: u64 = self.checkpoint_directory()?;
            }
        }
        self.ifd_file.flush()
    }

    // -----------------------------------------------------------------------
    // Scanline, Strip, Tile & User-Buffer Raster I/O
    // -----------------------------------------------------------------------

    #[cold]
    fn init_direct_scanline_ctx(&mut self) -> DirectScanlineState {
        self.state.init_direct_scanline_ctx(
            &self.mode,
            &self.open_opts,
            self.ifd_file.format().byte_order,
            self.has_active_ifd(),
        )
    }

    #[inline]
    fn try_read_scanline_direct(
        &mut self,
        buf: &mut [u8],
        row: u32,
        sample: u16,
    ) -> Option<Result<usize>> {
        let mut ctx = match self.state.direct_scanline {
            DirectScanlineState::Active(ctx) => ctx,
            DirectScanlineState::Unsupported => return None,
            DirectScanlineState::Unchecked => match self.init_direct_scanline_ctx() {
                DirectScanlineState::Active(ctx) => ctx,
                DirectScanlineState::Unsupported | DirectScanlineState::Unchecked => return None,
            },
        };

        if self.state.layout.compression != compression::NONE
            || self.state.fill_order != self.mode.host_fill_order
            || self.state.layout.image_width != ctx.image_width
            || self.state.layout.image_length != ctx.image_length
            || self.state.layout.rows_per_strip != ctx.rows_per_strip
            || self.state.layout.bits_per_sample != ctx.bits_per_sample
            || self.state.layout.samples_per_pixel != ctx.samples_per_pixel
        {
            self.state.direct_scanline = DirectScanlineState::Unchecked;
            ctx = match self.init_direct_scanline_ctx() {
                DirectScanlineState::Active(c) => c,
                DirectScanlineState::Unsupported | DirectScanlineState::Unchecked => return None,
            };
        }

        let rb = ctx.row_bytes;
        if buf.len() < rb {
            return Some(Err(TiffError::InvalidDimensions(format!(
                "scanline buffer too small: need {rb}, got {}",
                buf.len()
            ))));
        }
        if row >= ctx.image_length
            || (ctx.is_separate && sample >= ctx.samples_per_pixel)
            || (!ctx.is_separate && sample != 0)
        {
            return None;
        }

        if matches!(self.state.buf_state, StripBufState::ReadStripDirect(s) if s == ctx.last_strip)
            && row >= ctx.last_strip_start_row
            && row < ctx.last_strip_end_row
            && (!ctx.is_separate || sample == ctx.last_sample)
        {
            let row_off =
                ctx.last_strip_off + u64::from(row - ctx.last_strip_start_row) * (rb as u64);
            if let Some(slice) = self.ifd_file.io().mapped_slice(row_off, rb) {
                buf[..rb].copy_from_slice(slice);
                self.state.cur_strip = Some(ctx.last_strip);
                self.state.cur_row = row + 1;
                return Some(Ok(rb));
            }
            self.state.buf_state = StripBufState::Empty;
            self.state.direct_scanline = DirectScanlineState::Unsupported;
            return None;
        }

        if self.mode.is_write
            && let Err(err) = self.flush_data()
        {
            return Some(Err(err));
        }

        let rps = ctx.rows_per_strip;
        let strip_in_plane = row / rps;
        let strip = if ctx.is_separate {
            u32::from(sample)
                .checked_mul(ctx.strips_per_plane)?
                .checked_add(strip_in_plane)?
        } else {
            strip_in_plane
        };
        let start_row = strip_in_plane * rps;
        let end_row = start_row.saturating_add(rps).min(ctx.image_length);
        let strip_rows = (end_row - start_row) as usize;
        let expected = strip_rows.checked_mul(rb)?;

        if self.state.layout.arrays.is_deferred() {
            self.state.direct_scanline = DirectScanlineState::Unchecked;
            return None;
        }
        let (Ok(offset), Ok(bc_u64)) = (
            self.state.layout.arrays.strile_offset(strip),
            self.state.layout.arrays.strile_bytecount(strip),
        ) else {
            return None;
        };
        let expected_u64 = expected as u64;
        if bc_u64 < expected_u64 {
            return None;
        }
        let io_len = match self.current_io_len() {
            Ok(v) => v,
            Err(err) => return Some(Err(err)),
        };
        let end_off = offset.checked_add(bc_u64)?;
        if end_off > io_len {
            return Some(Err(TiffError::Io(format!(
                "strile {strip} range [{offset}, {end_off}) exceeds stream length {io_len}"
            ))));
        }
        let tracker = self.ifd_file.tracker();
        if let Err(err) = tracker.check_decompression_ratio(bc_u64, expected_u64) {
            return Some(Err(err));
        }
        if !ctx.tracker_uncapped {
            if let Err(err) = tracker.check_single(bc_u64) {
                return Some(Err(err));
            }
            if let Err(err) = tracker.try_alloc(expected_u64) {
                return Some(Err(err));
            }
        }
        let Some(strip_slice) = self.ifd_file.io().mapped_slice(offset, expected) else {
            self.state.direct_scanline = DirectScanlineState::Unsupported;
            return None;
        };
        let start = ((row - start_row) as usize) * rb;
        buf[..rb].copy_from_slice(&strip_slice[start..start + rb]);
        ctx.last_strip = strip;
        ctx.last_sample = sample;
        ctx.last_strip_off = offset;
        ctx.last_strip_start_row = start_row;
        ctx.last_strip_end_row = end_row;
        self.state.direct_scanline = DirectScanlineState::Active(ctx);
        self.state.buf_state = StripBufState::ReadStripDirect(strip);
        self.state.scanline_cache = ScanlineCache {
            valid: true,
            strip,
            sample,
            start_row,
            end_row,
            row_bytes: rb,
            direct_strip_off: offset,
        };
        self.state.cur_strip = Some(strip);
        self.state.cur_row = row + 1;
        Some(Ok(rb))
    }

    /// Reads scanline `row` (and `sample` when `PlanarConfig::Separate`) into `buf` (`TIFFReadScanline`).
    pub fn read_scanline(&mut self, buf: &mut [u8], row: u32, sample: u16) -> Result<usize> {
        if self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot read scanlines from a tiled image",
            )));
        }
        let cache = self.state.scanline_cache;
        if cache.valid
            && cache.sample == sample
            && row >= cache.start_row
            && row < cache.end_row
            && matches!(
                self.state.buf_state,
                StripBufState::ReadStrip(s) | StripBufState::ReadStripDirect(s) if s == cache.strip
            )
        {
            let rb = cache.row_bytes;
            if buf.len() < rb {
                return Err(TiffError::InvalidDimensions(format!(
                    "scanline buffer too small: need {rb}, got {}",
                    buf.len()
                )));
            }
            let start = ((row - cache.start_row) as usize) * rb;
            let hit = if matches!(self.state.buf_state, StripBufState::ReadStripDirect(_)) {
                self.ifd_file
                    .io()
                    .mapped_slice(cache.direct_strip_off + start as u64, rb)
            } else {
                self.state.strip_buf.get(start..start + rb)
            };
            if let Some(src) = hit {
                buf[..rb].copy_from_slice(src);
                self.state.cur_strip = Some(cache.strip);
                self.state.cur_row = row + 1;
                return Ok(rb);
            }
        }

        if let Some(res) = self.try_read_scanline_direct(buf, row, sample) {
            return res;
        }

        if !self.has_active_ifd() {
            return Err(TiffError::InvalidParameter(String::from(
                "no active directory loaded",
            )));
        }
        let strip = self.state.layout.compute_strip_checked(row, sample)?;
        let user_row_bytes = if let Some(cached) = self.state.cached_slice_ctx.as_ref() {
            cached.user_row_bytes
        } else {
            self.state.effective_user_row_bytes()?
        };
        if buf.len() < user_row_bytes {
            return Err(TiffError::InvalidDimensions(format!(
                "scanline buffer too small: need {user_row_bytes}, got {}",
                buf.len()
            )));
        }

        if self.state.buf_state != StripBufState::ReadStrip(strip) {
            if self.mode.is_write {
                self.flush_data()?;
            }
            let expected = self
                .state
                .expected_strile_uncompressed_bytes(strip, false)?;
            let (offset, bc_u64) = self.strile_loc(strip)?;
            let io_len = self.current_io_len()?;
            let partial_slice = if self.state.layout.compression == compression::NONE
                && self.state.uses_builtin_dump_codec
                && self.state.predictor == PredictorKind::None
                && bc_u64 > 0
                && bc_u64 < expected as u64
                && bc_u64 >= user_row_bytes as u64
            {
                usize::try_from(bc_u64).ok()
            } else {
                None
            };
            let alloc_len = partial_slice.unwrap_or(expected);
            validate_strile_io_bounds(
                self.ifd_file.tracker(),
                strip,
                offset,
                bc_u64,
                io_len,
                alloc_len,
            )?;
            check_uncompressed_strile_len(&self.state, bc_u64, alloc_len)?;
            self.prepare_ojpeg_before_decode()?;
            let ctx = self.ensure_slice_codec_ctx();
            self.state.buf_state = StripBufState::Empty;
            self.state.invalidate_scanline_caches();
            let prev_buf_cap = self.state.strip_buf.capacity();
            reserve_len_owned(
                &mut self.state.strip_buf,
                &mut self.state.strip_buf_res,
                alloc_len,
            )?;
            let mut decoded = core::mem::take(&mut self.state.strip_buf);
            let res = decode_strile_from_disk_disjoint(
                self.ifd_file.io(),
                self.ifd_file.tracker(),
                &self.mode,
                &mut self.state,
                &mut self.registry,
                self.simd_level,
                &ctx,
                strip,
                false,
                offset,
                bc_u64,
                alloc_len,
                None,
                &mut decoded,
            );
            self.state.strip_buf = decoded;
            let actual = match res {
                Ok(n) => n,
                Err(err) => {
                    if self.state.strip_buf.capacity() > prev_buf_cap {
                        rollback_vec_owned(
                            &mut self.state.strip_buf,
                            &mut self.state.strip_buf_res,
                            0,
                            prev_buf_cap,
                        );
                    }
                    return Err(err);
                }
            };
            self.state.strip_buf.truncate(actual);
            self.state.buf_state = StripBufState::ReadStrip(strip);
        }
        self.state
            .finish_read_scanline_from_buf(buf, strip, row, sample, user_row_bytes)
    }

    fn rollback_auto_grow_state(&mut self, snap: AutoGrowSnapshot) {
        if self.state.rollback_auto_grow_core(
            &mut self.registry,
            &self.ifd_file.tracker_arc(),
            self.simd_level,
            snap,
        ) {
            drop(sync_state_to_ifd_file(
                &self.state.tags,
                &self.state.layout,
                false,
                true,
                &mut self.ifd_file,
            ));
        }
    }

    /// Buffers or writes scanline `row` (and `sample` when `PlanarConfig::Separate`) (`TIFFWriteScanline`).
    pub fn write_scanline(&mut self, buf: &[u8], row: u32, sample: u16) -> Result<()> {
        if !self.mode.is_write {
            return Err(TiffError::ReadOnly);
        }
        self.ensure_active_ifd()?;
        let user_row_bytes = self
            .state
            .validate_write_scanline_ready(&self.codec_registry, buf.len())?;
        let can_auto_grow = self.state.layout.planar_config == PlanarConfig::Contig
            && self.state.layout.rows_per_strip > 0
            && !self.state.deferred_strile_mode;
        if !(can_auto_grow && self.state.layout.image_length == 0) {
            let _expected_count: u32 = self.validate_write_preconditions(
                false,
                self.state.layout.compression == compression::OJPEG,
            )?;
        }
        self.ensure_deferred_striles_loaded_if_needed()?;

        if can_auto_grow {
            let prev_auto_grow = self.state.auto_grow_image_length;
            let will_auto_grow = prev_auto_grow
                || (!self.state.writing_started && self.state.layout.image_length == 0);
            if row >= self.state.layout.image_length
                && (will_auto_grow || self.state.layout.image_length > 0)
            {
                let (new_len, count, snap) = self.state.stage_auto_grow_before_ifd(
                    &self.ifd_file.tracker_arc(),
                    &self.registry,
                    row,
                )?;
                let arrays_allocated = snap.arrays_allocated;
                if arrays_allocated
                    && let Err(err) =
                        ensure_ifd_strile_arrays(&mut self.ifd_file, false, count as usize)
                {
                    self.rollback_auto_grow_state(snap);
                    return Err(err);
                }
                self.state.commit_auto_grow_metadata(
                    will_auto_grow,
                    new_len,
                    count,
                    arrays_allocated,
                    self.simd_level,
                );
                if let Err(err) = self.write_check(false) {
                    self.rollback_auto_grow_state(snap);
                    return Err(err);
                }
            } else {
                self.state.auto_grow_image_length = will_auto_grow;
                if let Err(err) = self.write_check(false) {
                    self.state.auto_grow_image_length = prev_auto_grow;
                    return Err(err);
                }
            }
        } else {
            self.write_check(false)?;
        }
        let strip = self.state.layout.compute_strip_checked(row, sample)?;
        let is_same_write_strip = matches!(
            self.state.buf_state,
            StripBufState::WriteStrip { strip: active, .. } if active == strip
        );
        if !is_same_write_strip
            && self
                .state
                .committed_strips
                .get(strip as usize)
                .copied()
                .unwrap_or(false)
        {
            return Err(TiffError::InvalidParameter(format!(
                "cannot seek backwards into already committed strip {strip} via write_scanline"
            )));
        }

        if !is_same_write_strip {
            self.flush_data()?;
            self.state.prepare_write_strip_buf(strip, user_row_bytes)?;
        }

        if self
            .state
            .write_row_into_strip_buf(buf, row, strip, user_row_bytes)?
        {
            self.flush_data()?;
        }
        Ok(())
    }

    fn preflight_write_strile(
        &mut self,
        tiles: bool,
        require_encode: bool,
        strile: u32,
    ) -> Result<()> {
        let _expected_count: u32 = self.validate_write_preconditions(tiles, require_encode)?;
        self.flush_data()?;
        self.state.validate_strile_range(strile, tiles)
    }

    fn finish_write_strile(&mut self, strile: u32, is_tiled: bool) {
        if is_tiled {
            self.state.cur_tile = strile;
        } else {
            self.state.cur_strip = Some(strile);
            self.state.buf_state = StripBufState::Empty;
            self.state.invalidate_scanline_caches();
        }
        self.state.committed_strips[strile as usize] = true;
    }

    /// Reads and decompresses strip `strip` into `buf` (`TIFFReadEncodedStrip`).
    pub fn read_encoded_strip(&mut self, strip: u32, buf: &mut [u8]) -> Result<usize> {
        self.ensure_active_ifd()?;
        if self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot read strips from a tiled directory",
            )));
        }
        if self.mode.is_write {
            self.flush_data()?;
        }
        self.state.cur_strip = Some(strip);
        self.decode_strile_from_disk(strip, false, buf)
    }

    /// Reads raw compressed bytes of strip `strip` directly into `buf` (`TIFFReadRawStrip`).
    pub fn read_raw_strip(&mut self, strip: u32, buf: &mut [u8]) -> Result<usize> {
        self.ensure_active_ifd()?;
        if self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot read raw strips from a tiled directory",
            )));
        }
        if self.mode.is_write {
            self.flush_data()?;
        }
        self.state.validate_strile_range(strip, false)?;
        self.state.cur_strip = Some(strip);
        self.read_raw_strile_bytes(strip, buf)
    }

    /// Encodes and writes strip `data` to `strip` (`TIFFWriteEncodedStrip`).
    pub fn write_encoded_strip(&mut self, strip: u32, data: &[u8]) -> Result<usize> {
        self.preflight_write_strile(false, true, strip)?;
        if data.is_empty() {
            return Err(TiffError::InvalidDimensions(String::from(
                "write_encoded_strip requires non-empty input",
            )));
        }
        let expected_full = self
            .state
            .expected_strile_uncompressed_bytes(strip, false)?;
        let use_len = data.len().min(expected_full);
        let rows = self
            .state
            .compute_write_encoded_strip_rows(strip, use_len, expected_full)?;
        self.write_check(false)?;
        let plane = self.state.plane_for_strile(strip, false);
        self.encode_strile_into_scratch(plane, rows, &data[..use_len])?;
        let encoded = core::mem::take(&mut self.state.enc_scratch);
        let commit_res = self.commit_encoded_strile(strip, &encoded);
        self.state.enc_scratch = encoded;
        commit_res?;
        self.finish_write_strile(strip, false);
        Ok(use_len)
    }

    /// Writes pre-compressed bytes verbatim to strip `strip` (`TIFFWriteRawStrip`).
    pub fn write_raw_strip(&mut self, strip: u32, data: &[u8]) -> Result<usize> {
        self.preflight_write_strile(false, false, strip)?;
        self.write_check(false)?;
        self.commit_encoded_strile(strip, data)?;
        self.finish_write_strile(strip, false);
        Ok(data.len())
    }

    /// Reads and decompresses tile `tile` into `buf` (`TIFFReadEncodedTile`).
    pub fn read_encoded_tile(&mut self, tile: u32, buf: &mut [u8]) -> Result<usize> {
        self.ensure_active_ifd()?;
        if !self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot read tiles from a stripped directory",
            )));
        }
        if self.mode.is_write {
            self.flush_data()?;
        }
        self.state.cur_tile = tile;
        self.decode_strile_from_disk(tile, true, buf)
    }

    /// Reads raw compressed bytes of tile `tile` directly into `buf` (`TIFFReadRawTile`).
    pub fn read_raw_tile(&mut self, tile: u32, buf: &mut [u8]) -> Result<usize> {
        self.ensure_active_ifd()?;
        if !self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot read raw tiles from a stripped directory",
            )));
        }
        if self.mode.is_write {
            self.flush_data()?;
        }
        self.state.validate_strile_range(tile, true)?;
        self.state.cur_tile = tile;
        self.read_raw_strile_bytes(tile, buf)
    }

    /// Encodes and writes tile `data` to `tile` (`TIFFWriteEncodedTile`).
    pub fn write_encoded_tile(&mut self, tile: u32, data: &[u8]) -> Result<usize> {
        self.preflight_write_strile(true, true, tile)?;
        let expected = self.state.expected_strile_uncompressed_bytes(tile, true)?;
        if data.len() < expected {
            return Err(TiffError::InvalidDimensions(format!(
                "tile write buffer too small: need {expected}, got {}",
                data.len()
            )));
        }
        self.write_check(true)?;
        let (rows, plane) = self.state.strile_rows_and_plane(tile, true);
        self.encode_strile_into_scratch(plane, rows, &data[..expected])?;
        let encoded = core::mem::take(&mut self.state.enc_scratch);
        let commit_res = self.commit_encoded_strile(tile, &encoded);
        self.state.enc_scratch = encoded;
        commit_res?;
        self.finish_write_strile(tile, true);
        Ok(expected)
    }

    /// Writes pre-compressed bytes verbatim to tile `tile` (`TIFFWriteRawTile`).
    pub fn write_raw_tile(&mut self, tile: u32, data: &[u8]) -> Result<usize> {
        self.preflight_write_strile(true, false, tile)?;
        self.write_check(true)?;
        self.commit_encoded_strile(tile, data)?;
        self.finish_write_strile(tile, true);
        Ok(data.len())
    }

    /// Reads the tile containing voxel `(x, y, z, sample)` into `buf` (`TIFFReadTile`).
    pub fn read_tile(
        &mut self,
        buf: &mut [u8],
        x: u32,
        y: u32,
        z: u32,
        sample: u16,
    ) -> Result<usize> {
        if !self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot call read_tile on a stripped image",
            )));
        }
        self.state.layout.check_tile_checked(x, y, z, sample)?;
        let tile = self.state.layout.compute_tile(x, y, z, sample)?;
        self.read_encoded_tile(tile, buf)
    }

    /// Encodes and writes the tile containing voxel `(x, y, z, sample)` (`TIFFWriteTile`).
    pub fn write_tile(
        &mut self,
        data: &[u8],
        x: u32,
        y: u32,
        z: u32,
        sample: u16,
    ) -> Result<usize> {
        let _expected_count: u32 = self.validate_write_preconditions(true, true)?;
        self.state.layout.check_tile_checked(x, y, z, sample)?;
        let tile = self.state.layout.compute_tile(x, y, z, sample)?;
        self.write_encoded_tile(tile, data)
    }

    /// Decodes a caller-supplied compressed strip or tile buffer without performing stream I/O
    /// (`TIFFReadFromUserBuffer`).
    pub fn read_from_user_buffer(
        &mut self,
        strile: u32,
        in_buf: &[u8],
        out_buf: &mut [u8],
    ) -> Result<usize> {
        if self.state.layout.compression == compression::OJPEG && !self.state.ojpeg_prepared {
            self.prepare_ojpeg_before_decode()?;
        }
        read_from_user_buffer_inner(
            &mut self.state,
            &self.ifd_file.tracker_arc(),
            &mut self.registry,
            self.ifd_file.format().byte_order,
            &self.open_opts,
            self.simd_level,
            self.mode.host_fill_order,
            strile,
            in_buf,
            out_buf,
        )
    }

    // -----------------------------------------------------------------------
    // Internal Helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn current_io_len(&self) -> Result<u64> {
        if let Some(len) = self.cached_io_len {
            return Ok(len);
        }
        self.ifd_file.io().len()
    }

    fn reload_active_directory(&mut self, domain: FieldDomain) -> Result<()> {
        self.reload_active_directory_opts(domain, true)
    }

    fn reload_active_directory_opts(
        &mut self,
        domain: FieldDomain,
        require_striles: bool,
    ) -> Result<()> {
        let io_len = self.current_io_len()?;
        // Release recomputable scratch/cache reservations before loading the next IFD so
        // cumulative memory caps do not double-count across directory switches.
        self.state.release_scratch_buffers();
        debug_assert!(self.ifd_file.current_ifd().is_some());
        let loaded = load_ifd_file_into_state_opts(
            &self.ifd_file,
            domain,
            &self.open_opts,
            &self.mode,
            io_len,
            Arc::make_mut(&mut self.registry),
            require_striles,
        )?;
        let tracker_arc = self.ifd_file.tracker_arc();
        let mut new_state = DirectoryRasterState::blank(domain, &tracker_arc, self.mode.strip_chop);
        new_state.tags = loaded.store;
        new_state.layout = loaded.layout;
        new_state
            .layout
            .arrays
            .set_tracker_checked(Arc::clone(&tracker_arc))?;
        new_state.fill_order = loaded.fill_order;
        new_state.sample_format = loaded.sample_format;
        new_state.predictor = loaded.predictor;
        new_state.strip_chop_applied = loaded.strip_chop_applied;
        new_state.ojpeg_jif_only = loaded.ojpeg_jif_only;
        new_state.tags_payload_res = loaded.tags_payload_res;
        new_state.strile_arrays_initialized = new_state.layout.arrays.is_allocated()
            && new_state.layout.arrays.state() != StrileState::Chopped
            && !new_state.ojpeg_jif_only;
        let total = new_state.layout.arrays.len();
        if total > 0 && self.mode.is_write {
            reserve_len_owned(
                &mut new_state.committed_strips,
                &mut new_state.committed_strips_res,
                total,
            )?;
        }
        if let Err(err @ TiffError::AllocationLimitExceeded { .. }) = new_state
            .refresh_active_codec(
                &self.codec_registry,
                &tracker_arc,
                self.fax_fill_func,
                self.custom_none_overrides,
            )
        {
            new_state.release_all_budgets();
            return Err(err);
        }
        self.state.release_all_budgets();
        self.state = new_state;
        self.ifd_current_suppressed = false;
        self.inspect_jpeg_ycbcr_subsampling();
        self.sync_ycbcr_upsampled();
        self.sync_rgba_header();
        Ok(())
    }

    fn sync_loaded_striles_to_ifd_checked(&mut self, force_rps: bool) -> Result<()> {
        if self.mode.is_write
            && !self.state.strile_arrays_initialized
            && !self.state.ojpeg_jif_only
            && self.state.layout.arrays.is_allocated()
        {
            sync_state_to_ifd_file(
                &self.state.tags,
                &self.state.layout,
                force_rps,
                true,
                &mut self.ifd_file,
            )?;
            if force_rps {
                self.state.tags_dirty = true;
            }
            self.state.strile_arrays_initialized = true;
            self.sync_strile_cache();
        }
        Ok(())
    }

    fn ensure_deferred_striles_loaded_if_needed(&mut self) -> Result<()> {
        if !self.state.layout.arrays.is_deferred() {
            return self.sync_loaded_striles_to_ifd_checked(self.state.strip_chop_applied);
        }
        let prev_rps = self.state.layout.rows_per_strip;
        let prev_rps_tag = self.state.tags.get_field(tag_ids::ROWSPERSTRIP).cloned();
        let prev_chop = self.state.strip_chop_applied;
        let prev_committed_len = self.state.committed_strips.len();
        let prev_committed_cap = self.state.committed_strips.capacity();
        self.sync_strile_cache();
        let res = (|| -> Result<()> {
            let strip_chop_applied = ensure_deferred_striles_loaded(
                &self.ifd_file,
                &self.mode,
                &mut self.state.tags,
                Arc::make_mut(&mut self.registry),
                &mut self.state.layout,
            )?;
            self.state.strip_chop_applied |= strip_chop_applied;
            let total = self.state.layout.arrays.len();
            if total > 0 && self.state.committed_strips.len() != total {
                reserve_len_owned(
                    &mut self.state.committed_strips,
                    &mut self.state.committed_strips_res,
                    total,
                )?;
            }
            self.sync_loaded_striles_to_ifd_checked(self.state.strip_chop_applied)
        })();
        if let Err(err) = res {
            rollback_vec_owned(
                &mut self.state.committed_strips,
                &mut self.state.committed_strips_res,
                prev_committed_len,
                prev_committed_cap,
            );
            self.state.layout.arrays.release_budget();
            self.state.layout.arrays = StrileArrays::new();
            self.state
                .layout
                .arrays
                .set_tracker(self.ifd_file.tracker_arc());
            drop(self.state.layout.arrays.defer());
            self.state.layout.rows_per_strip = prev_rps;
            self.state.strip_chop_applied = prev_chop;
            self.state.strile_arrays_initialized = false;
            self.state.tags.set_writing_started(false);
            if let Some(prev) = prev_rps_tag {
                drop(self.state.tags.set_field_budgeted(
                    Arc::make_mut(&mut self.registry),
                    tag_ids::ROWSPERSTRIP,
                    prev,
                    None,
                ));
            } else {
                let _removed: bool = self
                    .state
                    .tags
                    .unset_field(&self.registry, tag_ids::ROWSPERSTRIP);
            }
            self.state
                .tags
                .set_writing_started(self.state.writing_started);
            self.state
                .update_rgba_header_for_tag(tag_ids::ROWSPERSTRIP, self.simd_level);
            self.sync_strile_cache();
            return Err(err);
        }
        Ok(())
    }

    fn inspect_jpeg_ycbcr_subsampling(&mut self) {
        if self.state.layout.photometric != Photometric::YCbCr
            || self.state.layout.planar_config != PlanarConfig::Contig
            || !matches!(
                self.state.layout.compression,
                compression::JPEG | compression::OJPEG
            )
        {
            return;
        }
        let Some(codec) = self.state.active_codec.as_deref() else {
            return;
        };
        let mut detected = match self.state.tags.get_field(tag_ids::JPEGTABLES) {
            Some(TagValue::Bytes(b) | TagValue::Undefined(b)) => codec.inspect_sof_subsampling(b),
            _ => None,
        };
        if detected.is_none()
            && self.state.layout.compression == compression::OJPEG
            && let (Some(jif_off), Some(jif_bc)) = (
                self.state
                    .tags
                    .get_field(tag_ids::JPEGIFOFFSET)
                    .and_then(TagValue::first_u64),
                self.state
                    .tags
                    .get_field(tag_ids::JPEGIFBYTECOUNT)
                    .and_then(TagValue::first_u64),
            )
            && let Ok(io_len) = self.current_io_len()
        {
            detected = read_sof_subsampling(self.ifd_file.io(), codec, jif_off, jif_bc, io_len);
        }
        if detected.is_none()
            && let Ok((off, bc)) = self.strile_loc(0)
            && let Ok(io_len) = self.current_io_len()
        {
            detected = read_sof_subsampling(self.ifd_file.io(), codec, off, bc, io_len);
        }
        if apply_detected_ycbcr_subsampling(&mut self.state, detected) {
            self.sync_ycbcr_upsampled();
        }
    }

    #[inline]
    fn sync_ycbcr_upsampled(&mut self) {
        self.state.sync_ycbcr_upsampled();
    }

    #[inline]
    fn refresh_active_codec(&mut self) -> Result<()> {
        self.state.refresh_active_codec(
            &self.codec_registry,
            &self.ifd_file.tracker_arc(),
            self.fax_fill_func,
            self.custom_none_overrides,
        )
    }

    #[inline]
    fn ensure_slice_codec_ctx(&mut self) -> CachedSliceCtx {
        self.state.ensure_slice_codec_ctx(
            self.ifd_file.format().byte_order,
            &self.open_opts,
            &self.ifd_file.tracker_arc(),
        )
    }

    fn strile_loc(&self, strile: u32) -> Result<(u64, u64)> {
        if self.state.ojpeg_jif_only && strile == 0 {
            let jif_off = self
                .state
                .tags
                .get_field(tag_ids::JPEGIFOFFSET)
                .and_then(TagValue::first_u64)
                .unwrap_or(0);
            let mut jif_bc = self
                .state
                .tags
                .get_field(tag_ids::JPEGIFBYTECOUNT)
                .and_then(TagValue::first_u64)
                .unwrap_or(0);
            if jif_bc == 0 && jif_off > 0 {
                let io_len = self.current_io_len()?;
                if jif_off < io_len {
                    jif_bc = io_len.saturating_sub(jif_off);
                }
            }
            if jif_off == 0 || jif_bc == 0 {
                return Err(TiffError::OutOfBounds(format!(
                    "strile {strile} has zero bytecount"
                )));
            }
            return Ok((jif_off, jif_bc));
        }
        let (offset, bc_u64) = if self.state.layout.arrays.is_deferred() {
            read_strile_entry_or_deferred(&self.ifd_file, &self.state.layout, strile)?
        } else {
            let offset = self.state.layout.arrays.strile_offset(strile)?;
            let bc_u64 = self
                .state
                .layout
                .arrays
                .strile_bytecount(strile)
                .unwrap_or(0);
            (offset, bc_u64)
        };
        if bc_u64 == 0 {
            return Err(TiffError::OutOfBounds(format!(
                "strile {strile} has zero bytecount"
            )));
        }
        Ok((offset, bc_u64))
    }

    #[inline]
    fn sync_strile_cache(&mut self) {
        self.state.sync_strile_cache();
    }

    #[inline]
    fn update_strile_cache_entry(&mut self, strile: u32, offset: u64, byte_count: u64) {
        self.state
            .update_strile_cache_entry(strile, offset, byte_count);
    }

    fn read_raw_strile_bytes(&self, strile: u32, buf: &mut [u8]) -> Result<usize> {
        if self.state.ojpeg_jif_only {
            return Err(TiffError::OutOfBounds(format!(
                "strile {strile} has zero bytecount"
            )));
        }
        let (offset, bc_u64) = self.strile_loc(strile)?;
        let bc = checked_u64_to_tmsize(bc_u64)?;
        if buf.is_empty() {
            return Err(TiffError::InvalidDimensions(String::from(
                "raw strile buffer must be non-empty",
            )));
        }
        let io_len = self.current_io_len()?;
        let n = bc.min(buf.len());
        if offset > io_len || (n as u64) > io_len - offset {
            let end = offset.saturating_add(n as u64);
            return Err(TiffError::Io(format!(
                "raw strile {strile} range [{offset}, {end}) exceeds stream length {io_len}"
            )));
        }
        self.ifd_file.tracker().check_single(n as u64)?;
        self.ifd_file.io().read_at(offset, &mut buf[..n])?;
        Ok(n)
    }

    pub(crate) fn install_prepared_raster_codec(&mut self, codec: Box<dyn RasterCodec>) {
        self.state.active_codec = Some(codec);
        self.state.uses_builtin_dump_codec = false;
        self.state.codec_decode_ready = false;
        self.state.codec_encode_ready = false;
        self.state.ojpeg_prepared = true;
        self.state.buf_state = StripBufState::Empty;
        self.state.invalidate_slice_caches();
        self.sync_ycbcr_upsampled();
        self.sync_rgba_header();
    }

    fn prepare_ojpeg_before_decode(&mut self) -> Result<()> {
        if self.state.layout.compression == compression::OJPEG && !self.state.ojpeg_prepared {
            drop(crate::codecs::ojpeg::prepare_ojpeg_from_file(self)?);
            self.state.ojpeg_prepared = true;
            self.state.invalidate_slice_caches();
            self.inspect_jpeg_ycbcr_subsampling();
            self.sync_ycbcr_upsampled();
            self.sync_rgba_header();
        }
        Ok(())
    }

    fn decode_strile_from_disk(
        &mut self,
        strile: u32,
        is_tiled: bool,
        out_buf: &mut [u8],
    ) -> Result<usize> {
        if out_buf.is_empty() {
            return Err(TiffError::InvalidDimensions(String::from(
                "decode output buffer must be non-empty",
            )));
        }
        let expected = self
            .state
            .expected_strile_uncompressed_bytes(strile, is_tiled)?;
        let slice_expected = self.state.tile_slice_expected_bytes(is_tiled);
        let (offset, bc_u64) = self.strile_loc(strile)?;
        let io_len = self.current_io_len()?;
        let effective_expected = if out_buf.len() < expected
            && let Some(slice_len) = slice_expected
            && slice_len > 0
            && slice_len < expected
            && (self.state.layout.image_depth <= 1
                || (self.state.layout.compression == compression::NONE
                    && bc_u64 <= slice_len as u64))
        {
            slice_len
        } else {
            expected
        };
        validate_strile_io_bounds(
            self.ifd_file.tracker(),
            strile,
            offset,
            bc_u64,
            io_len,
            effective_expected,
        )?;

        self.prepare_ojpeg_before_decode()?;
        let ctx = self.ensure_slice_codec_ctx();
        decode_strile_from_disk_disjoint(
            self.ifd_file.io(),
            self.ifd_file.tracker(),
            &self.mode,
            &mut self.state,
            &mut self.registry,
            self.simd_level,
            &ctx,
            strile,
            is_tiled,
            offset,
            bc_u64,
            expected,
            slice_expected,
            out_buf,
        )
    }

    fn encode_strile_into_scratch(
        &mut self,
        plane: u16,
        rows: u32,
        host_input: &[u8],
    ) -> Result<()> {
        let ctx = self.ensure_slice_codec_ctx();
        let inline_limit = self.ifd_file.format().inline_limit() as u64;
        encode_strile_into_scratch_disjoint(
            self.ifd_file.tracker(),
            &mut self.state,
            &mut self.registry,
            self.simd_level,
            self.mode.host_fill_order,
            inline_limit,
            &ctx,
            plane,
            rows,
            host_input,
        )
    }

    fn commit_encoded_strile(&mut self, strile: u32, encoded: &[u8]) -> Result<()> {
        let prev_off = self.state.layout.arrays.strile_offset(strile)?;
        let prev_bc = self.state.layout.arrays.strile_bytecount(strile)?;
        let bc = u64::try_from(encoded.len())
            .map_err(|_| TiffError::Overflow("encoded strile byte count"))?;
        self.state
            .layout
            .arrays
            .set_strile(strile, prev_off, prev_bc)?;
        let write_off = self
            .ifd_file
            .write_strile_payload(strile as usize, encoded)?;
        self.state.layout.arrays.set_strile(strile, write_off, bc)?;
        self.update_strile_cache_entry(strile, write_off, bc);
        self.state.strile_dirty = true;
        self.state.invalidate_scanline_caches();
        self.logical_write_offset = write_off + bc;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Direct RGBA Raster Convenience API (`TIFFRGBAImage`)
    // -----------------------------------------------------------------------

    /// Returns the cached [`RgbaImageHeader`] synchronized with the active directory.
    #[must_use]
    pub const fn rgba_header(&self) -> &RgbaImageHeader {
        &self.state.rgba_header
    }

    /// Validates whether the active directory can be decoded as RGBA (`TIFFRGBAImageOK`).
    pub fn rgba_image_ok(&self) -> Result<()> {
        self.state.rgba_image_ok()
    }

    #[inline]
    fn prepare_rgba_codec_options(&mut self) -> Result<()> {
        self.state.prepare_rgba_codec_options(
            &self.codec_registry,
            &self.ifd_file.tracker_arc(),
            self.fax_fill_func,
            self.custom_none_overrides,
            self.simd_level,
        )
    }

    /// Reads and converts the active directory into packed `ABGR` `u32` pixels in canonical
    /// bottom-left origin matching `TIFFReadRGBAImage`.
    pub fn read_rgba_image(&mut self, stop_on_err: bool) -> Result<RgbaImage> {
        self.read_rgba_image_oriented(Orientation::BotLeft, stop_on_err)
    }

    /// Reads and converts the active directory into packed `ABGR` `u32` pixels oriented per
    /// `req_orientation` (`TIFFReadRGBAImageOriented`).
    pub fn read_rgba_image_oriented(
        &mut self,
        req_orientation: Orientation,
        stop_on_err: bool,
    ) -> Result<RgbaImage> {
        self.prepare_rgba_codec_options()?;
        self.precheck_rgba_image_uncompressed(stop_on_err)?;
        crate::rgba::read_rgba_image_oriented(self, req_orientation, stop_on_err)
    }

    /// Reads and converts the active directory into caller-supplied packed `ABGR` `u32` buffer `dst`
    /// in canonical bottom-left origin matching `TIFFReadRGBAImage` without allocating a new image buffer.
    pub fn read_rgba_image_into(
        &mut self,
        dst: &mut [u32],
        stop_on_err: bool,
    ) -> Result<(Option<PaletteWarning>, Vec<String>)> {
        self.read_rgba_image_oriented_into(dst, Orientation::BotLeft, stop_on_err)
    }

    /// Reads and converts the active directory into caller-supplied packed `ABGR` `u32` buffer `dst`
    /// oriented per `req_orientation` without allocating a new image buffer.
    pub fn read_rgba_image_oriented_into(
        &mut self,
        dst: &mut [u32],
        req_orientation: Orientation,
        stop_on_err: bool,
    ) -> Result<(Option<PaletteWarning>, Vec<String>)> {
        self.prepare_rgba_codec_options()?;
        crate::rgba::read_rgba_image_oriented_into(self, dst, req_orientation, stop_on_err)
    }

    fn rgba_used_planes(&self) -> u16 {
        if self.state.rgba_header.planar_config == PlanarConfig::Contig {
            return 1;
        }
        let base: u16 = match self.state.rgba_header.photometric {
            Photometric::MinIsWhite
            | Photometric::MinIsBlack
            | Photometric::Palette
            | Photometric::LogL => 1,
            Photometric::Separated => 4,
            _ => 3,
        };
        let has_alpha = self
            .state
            .rgba_header
            .extra_samples
            .first()
            .is_some_and(|e| {
                matches!(
                    e,
                    ExtraSample::AssociatedAlpha | ExtraSample::UnassociatedAlpha
                )
            });
        if has_alpha {
            (base + 1).min(self.state.rgba_header.samples_per_pixel)
        } else {
            base.min(self.state.rgba_header.samples_per_pixel)
        }
    }

    fn precheck_uncompressed_strile_len(&self, strile: u32, is_tiled: bool) -> Result<()> {
        let expected = self
            .state
            .expected_strile_uncompressed_bytes(strile, is_tiled)?;
        let slice_expected = self.state.tile_slice_expected_bytes(is_tiled);
        let (offset, bc_u64) = self.strile_loc(strile)?;
        let io_len = self.current_io_len()?;
        let min_expected = min_uncompressed_expected(expected, slice_expected, bc_u64);
        validate_strile_io_bounds(
            self.ifd_file.tracker(),
            strile,
            offset,
            bc_u64,
            io_len,
            min_expected,
        )?;
        check_uncompressed_strile_len(&self.state, bc_u64, min_expected)
    }

    fn precheck_rgba_image_uncompressed(&mut self, stop_on_err: bool) -> Result<()> {
        if !stop_on_err
            || self.state.layout.compression != compression::NONE
            || !self.state.uses_builtin_dump_codec
            || !self.has_active_ifd()
        {
            return Ok(());
        }
        self.state.rgba_image_ok()?;
        if self.mode.is_write {
            self.flush_data()?;
        }
        let planes = self.rgba_used_planes();
        if self.state.layout.is_tiled {
            let tw = self.state.layout.tile_width;
            let tl = self.state.layout.tile_length;
            let (tiles_across, tiles_down, _) = self.state.layout.tile_grid_dims()?;
            for plane in 0..planes {
                for ty in 0..tiles_down {
                    for tx in 0..tiles_across {
                        let strile = self.state.layout.compute_tile(tx * tw, ty * tl, 0, plane)?;
                        self.precheck_uncompressed_strile_len(strile, true)?;
                    }
                }
            }
        } else {
            let strips_per_plane = self.state.layout.strips_per_plane()?;
            let rps = self.state.layout.rows_per_strip;
            for plane in 0..planes {
                for s in 0..strips_per_plane {
                    let strile = self
                        .state
                        .layout
                        .compute_strip_checked(s.saturating_mul(rps), plane)?;
                    self.precheck_uncompressed_strile_len(strile, false)?;
                }
            }
        }
        Ok(())
    }

    fn precheck_rgba_uncompressed_strile(
        &mut self,
        is_tiled: bool,
        col: u32,
        row: u32,
        stop_on_err: bool,
    ) -> Result<()> {
        if !stop_on_err
            || self.state.layout.compression != compression::NONE
            || !self.state.uses_builtin_dump_codec
            || !self.has_active_ifd()
            || self.state.layout.is_tiled != is_tiled
        {
            return Ok(());
        }
        self.state.rgba_image_ok()?;
        if (is_tiled && col >= self.state.layout.image_width)
            || row >= self.state.layout.image_length
        {
            return Ok(());
        }
        if self.mode.is_write {
            self.flush_data()?;
        }
        let planes = self.rgba_used_planes();
        for plane in 0..planes {
            let strile = if is_tiled {
                self.state.layout.compute_tile(col, row, 0, plane)?
            } else {
                self.state.layout.compute_strip_checked(row, plane)?
            };
            self.precheck_uncompressed_strile_len(strile, is_tiled)?;
        }
        Ok(())
    }

    /// Reads and converts the strip containing `row` into packed `ABGR` `u32` pixels oriented per
    /// `req_orientation` (`TIFFReadRGBAStripExt`).
    pub fn read_rgba_strip(
        &mut self,
        row: u32,
        req_orientation: Orientation,
        stop_on_err: bool,
    ) -> Result<RgbaImage> {
        self.prepare_rgba_codec_options()?;
        self.precheck_rgba_uncompressed_strile(false, 0, row, stop_on_err)?;
        crate::rgba::read_rgba_strip(self, row, req_orientation, stop_on_err)
    }

    /// Reads and converts the tile containing `(col, row)` into packed `ABGR` `u32` pixels oriented
    /// per `req_orientation`, returning a full `tile_width x tile_length` padded tile matching `TIFFReadRGBATileExt`.
    pub fn read_rgba_tile(
        &mut self,
        col: u32,
        row: u32,
        req_orientation: Orientation,
        stop_on_err: bool,
    ) -> Result<RgbaImage> {
        self.prepare_rgba_codec_options()?;
        self.precheck_rgba_uncompressed_strile(true, col, row, stop_on_err)?;
        crate::rgba::read_rgba_tile(self, col, row, req_orientation, stop_on_err)
    }

    /// Reads and converts the tile containing `(col, row)` into packed `ABGR` `u32` pixels oriented
    /// per `req_orientation`, clipped to the valid `(actual_w x actual_h)` bounds.
    pub fn read_rgba_tile_clipped(
        &mut self,
        col: u32,
        row: u32,
        req_orientation: Orientation,
        stop_on_err: bool,
    ) -> Result<RgbaImage> {
        self.prepare_rgba_codec_options()?;
        self.precheck_rgba_uncompressed_strile(true, col, row, stop_on_err)?;
        crate::rgba::read_rgba_tile_clipped(self, col, row, req_orientation, stop_on_err)
    }

    fn sync_rgba_header(&mut self) {
        sync_rgba_header_state(&mut self.state, self.simd_level);
    }
}

impl<I: TiffIo> RasterSource for TiffFile<I> {
    fn header(&self) -> &RgbaImageHeader {
        &self.state.rgba_header
    }

    fn alloc_tracker(&self) -> Option<&AllocTracker> {
        Some(self.ifd_file.tracker())
    }

    fn alloc_tracker_arc(&self) -> Option<Arc<AllocTracker>> {
        Some(self.ifd_file.tracker_arc())
    }

    fn ink_set(&self) -> u16 {
        self.state.ink_set()
    }

    fn read_decoded_strip(&mut self, strip_idx: u32) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        let _n = self.read_decoded_strip_into(strip_idx, &mut buf)?;
        Ok(buf)
    }

    fn read_decoded_tile(&mut self, tile_idx: u32) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        let _n = self.read_decoded_tile_into(tile_idx, &mut buf)?;
        Ok(buf)
    }

    fn read_decoded_strip_into(&mut self, strip_idx: u32, buf: &mut Vec<u8>) -> Result<usize> {
        self.read_decoded_strile_budgeted(strip_idx, false, buf)
    }

    fn read_decoded_tile_into(&mut self, tile_idx: u32, buf: &mut Vec<u8>) -> Result<usize> {
        self.read_decoded_strile_budgeted(tile_idx, true, buf)
    }

    fn prepare_for_rgba(&mut self) -> Result<()> {
        self.prepare_rgba_codec_options()
    }
}

impl<I: TiffIo> TiffFile<I> {
    fn read_decoded_strile_budgeted(
        &mut self,
        strile_idx: u32,
        is_tiled: bool,
        buf: &mut Vec<u8>,
    ) -> Result<usize> {
        self.ensure_active_ifd()?;
        if is_tiled != self.state.layout.is_tiled {
            return Err(TiffError::InvalidParameter(if is_tiled {
                String::from("cannot read tiles from a stripped directory")
            } else {
                String::from("cannot read strips from a tiled directory")
            }));
        }
        if self.mode.is_write {
            self.flush_data()?;
        }
        let expected = self
            .state
            .expected_strile_uncompressed_bytes(strile_idx, is_tiled)?;
        let slice_expected = self.state.tile_slice_expected_bytes(is_tiled);
        let (offset, bc_u64) = self.strile_loc(strile_idx)?;
        let io_len = self.current_io_len()?;
        let min_expected = min_uncompressed_expected(expected, slice_expected, bc_u64);
        let is_builtin_none = self.state.layout.compression == compression::NONE
            && self.state.uses_builtin_dump_codec;
        let target_expected = if is_builtin_none {
            min_expected
        } else {
            expected
        };
        validate_strile_io_bounds(
            self.ifd_file.tracker(),
            strile_idx,
            offset,
            bc_u64,
            io_len,
            target_expected,
        )?;
        check_uncompressed_strile_len(&self.state, bc_u64, target_expected)?;
        self.prepare_ojpeg_before_decode()?;
        let ctx = self.ensure_slice_codec_ctx();
        let guard = reserve_zeroed_with_tracker(self.ifd_file.tracker(), buf, target_expected)?;
        let n = decode_strile_from_disk_disjoint(
            self.ifd_file.io(),
            self.ifd_file.tracker(),
            &self.mode,
            &mut self.state,
            &mut self.registry,
            self.simd_level,
            &ctx,
            strile_idx,
            is_tiled,
            offset,
            bc_u64,
            expected,
            slice_expected,
            buf,
        )?;
        drop(guard);
        buf.truncate(n);
        Ok(n)
    }
}

fn print_directory_inner(
    out: &mut dyn fmt::Write,
    tags: &TagStore,
    registry: &FieldRegistry,
    layout: &StrileLayout,
    dir_off: u64,
    flags: PrintFlags,
    deferred_striles: Option<(&TagValue, &TagValue)>,
) -> fmt::Result {
    use std::fmt::Write as _;
    struct DynWrite<'a>(&'a mut dyn fmt::Write);
    impl fmt::Write for DynWrite<'_> {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            self.0.write_str(s)
        }
    }
    let base_flags = PrintFlags::from_bits(flags.bits() & !PrintFlags::STRIPS.bits());
    let mut adapter = DynWrite(out);
    crate::tags::print_directory(
        &mut adapter,
        tags,
        registry,
        base_flags,
        (dir_off > 0).then_some(dir_off),
    )?;
    if flags.contains(PrintFlags::STRIPS) {
        let label = if layout.is_tiled { "Tiles" } else { "Strips" };
        if layout.arrays.is_allocated() {
            let n = layout.arrays.offsets().len();
            writeln!(adapter, "  {n} {label}:")?;
            for (idx, (&off, &cnt)) in layout
                .arrays
                .offsets()
                .iter()
                .zip(layout.arrays.byte_counts().iter())
                .enumerate()
            {
                writeln!(adapter, "    {idx:3}: [{off:8}, {cnt:8}]")?;
            }
        } else if let Some((offs, cnts)) = deferred_striles {
            let n = offs.element_count().min(cnts.element_count());
            writeln!(adapter, "  {n} {label}:")?;
            for idx in 0..n {
                let off = strile_tag_entry_u64(offs, idx).unwrap_or(0);
                let cnt = strile_tag_entry_u64(cnts, idx).unwrap_or(0);
                writeln!(adapter, "    {idx:3}: [{off:8}, {cnt:8}]")?;
            }
        }
    }
    Ok(())
}

fn read_sof_subsampling(
    io: &dyn TiffIo,
    codec: &dyn RasterCodec,
    off: u64,
    bc: u64,
    io_len: u64,
) -> Option<[u16; 2]> {
    if bc == 0 || off >= io_len {
        return None;
    }
    let mut hdr = [0u8; 8192];
    let n = usize::try_from(bc.min(io_len - off).min(hdr.len() as u64)).unwrap_or(0);
    if n > 0 && io.read_at(off, &mut hdr[..n]).is_ok() {
        codec.inspect_sof_subsampling(&hdr[..n])
    } else {
        None
    }
}

fn apply_detected_ycbcr_subsampling(
    state: &mut DirectoryRasterState,
    detected: Option<[u16; 2]>,
) -> bool {
    let Some([h, v]) = detected else {
        return false;
    };
    if YCbCrSubsampling::from_factors(h, v).is_err() {
        return false;
    }
    if !state.tags.has_field(tag_ids::YCBCRSUBSAMPLING) {
        state.inferred_ycbcr_subsampling = Some([h, v]);
    }
    if [h, v] != state.layout.ycbcr_subsampling {
        state.layout.ycbcr_subsampling = [h, v];
        state.invalidate_slice_caches();
        if let (Ok(h8), Ok(v8)) = (u8::try_from(h), u8::try_from(v))
            && let Some(c) = state.active_codec.as_mut()
        {
            drop(c.set_option(
                tag_ids::YCBCRSUBSAMPLING,
                &CodecOptionValue::Bytes(vec![h8, v8]),
            ));
        }
    }
    true
}

fn prepare_fp_scratch_disjoint(state: &mut DirectoryRasterState, expected: usize) -> Result<()> {
    if state.predictor == PredictorKind::FloatingPoint
        && state.active_codec.as_ref().is_some_and(|c| {
            !c.handles_predictor_and_swab_internally()
                && RasterCodec::supports_predictor(c.as_ref())
        })
    {
        reserve_len_owned(
            &mut state.pred_scratch,
            &mut state.pred_scratch_res,
            expected,
        )?;
    }
    Ok(())
}

fn check_uncompressed_strile_len(
    state: &DirectoryRasterState,
    bc_u64: u64,
    target_len: usize,
) -> Result<()> {
    if state.layout.compression == compression::NONE
        && state.uses_builtin_dump_codec
        && bc_u64 < target_len as u64
    {
        return Err(TiffError::CodecError(format!(
            "DumpModeDecode: truncated uncompressed data ({bc_u64} < {target_len})"
        )));
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn check_partial_compressed_strile_ratio(
    state: &DirectoryRasterState,
    bc_u64: u64,
    temp_len: usize,
) -> Result<()> {
    if state.layout.compression == compression::NONE {
        return Ok(());
    }
    let max_ratio: u64 = match state.layout.compression {
        2 | 3 | 32771 => 250,
        4 => u64::from(state.layout.image_width).max(256),
        5 => 1400,
        7 => 256,
        8 | 32946 => 1032,
        32773 => 64,
        32909 => 4128,
        34925 => 7000,
        50001 => 78146,
        _ => 0,
    };
    let temp_u64 = temp_len as u64;
    if (max_ratio > 0 && temp_u64 > bc_u64.saturating_mul(max_ratio).saturating_add(4096))
        || (max_ratio == 0
            && temp_len > 64 * 1024 * 1024
            && temp_u64 > bc_u64.saturating_mul(131_072))
    {
        return Err(TiffError::CompressionBomb {
            actual_ratio: temp_u64 as f64 / bc_u64 as f64,
            max_ratio: if max_ratio > 0 {
                max_ratio as f64
            } else {
                131_072.0
            },
        });
    }
    Ok(())
}

fn min_uncompressed_expected(expected: usize, slice_expected: Option<usize>, bc_u64: u64) -> usize {
    match slice_expected {
        Some(sl) if sl > 0 && sl < expected && bc_u64 == sl as u64 => sl,
        _ => expected,
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_strile_from_disk_disjoint(
    io: &dyn TiffIo,
    tracker: &AllocTracker,
    mode: &RasterOpenMode,
    state: &mut DirectoryRasterState,
    registry: &mut Arc<FieldRegistry>,
    simd_level: SimdLevel,
    ctx: &CachedSliceCtx,
    strile: u32,
    is_tiled: bool,
    offset: u64,
    bc_u64: u64,
    expected: usize,
    slice_expected: Option<usize>,
    out_buf: &mut [u8],
) -> Result<usize> {
    let bc = checked_u64_to_tmsize(bc_u64)?;
    let valid_complex_width = state.layout.bits_per_sample.is_multiple_of(2)
        || !matches!(
            state.sample_format,
            SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp
        );
    let is_builtin_none =
        ctx.params.compression == compression::NONE && state.uses_builtin_dump_codec;
    let target_len = if is_builtin_none {
        min_uncompressed_expected(expected, slice_expected, bc_u64)
    } else {
        expected
    };
    if is_builtin_none
        && state.predictor == PredictorKind::None
        && state.fill_order == mode.host_fill_order
        && !ctx.needs_swab
        && valid_complex_width
        && out_buf.len() >= target_len
    {
        check_uncompressed_strile_len(state, bc_u64, target_len)?;
        state.codec_decode_ready = true;
        let dst = &mut out_buf[..target_len];
        if !mode.disable_mmap
            && let Some(mapped) = io.mapped_slice(offset, target_len)
        {
            dst.copy_from_slice(mapped);
        } else {
            io.read_at(offset, dst)?;
        }
        return Ok(target_len);
    }

    let rows = if is_tiled {
        let effective_depth = state.layout.tile_depth.min(state.layout.image_depth.max(1));
        state.layout.tile_length.saturating_mul(effective_depth)
    } else {
        let per_plane = state.layout.strips_per_plane().unwrap_or(1).max(1);
        let strip_in_plane = strile % per_plane;
        let start_row = strip_in_plane.saturating_mul(state.layout.rows_per_strip);
        state
            .layout
            .image_length
            .saturating_sub(start_row)
            .min(state.layout.rows_per_strip)
    };
    let plane = if state.layout.planar_config == PlanarConfig::Contig {
        0
    } else {
        let per_plane = if is_tiled {
            state.layout.tiles_per_plane()
        } else {
            state.layout.strips_per_plane()
        }
        .unwrap_or(1)
        .max(1);
        u16::try_from(strile / per_plane).unwrap_or(u16::MAX)
    };
    let handles_fo_internally = state
        .active_codec
        .as_ref()
        .ok_or(TiffError::UnsupportedCodec(state.layout.compression))?
        .handles_fill_order_internally();
    let can_zero_copy =
        !mode.disable_mmap && (state.fill_order == mode.host_fill_order || handles_fo_internally);
    let params = &ctx.params;
    let row_bytes = ctx.user_row_bytes;
    let needs_swab = ctx.needs_swab;
    let pred_spec = ctx.pred_spec;

    if out_buf.len() >= target_len {
        check_uncompressed_strile_len(state, bc_u64, target_len)?;
        prepare_fp_scratch_disjoint(state, target_len)?;
        let target = &mut out_buf[..target_len];
        if can_zero_copy && let Some(mapped) = io.mapped_slice(offset, bc) {
            return decode_prepared_raw_slice_disjoint(
                state,
                registry,
                simd_level,
                params,
                row_bytes,
                needs_swab,
                pred_spec,
                plane,
                rows,
                slice_expected,
                mapped,
                target,
            );
        }

        reserve_len_owned(&mut state.raw_buf, &mut state.raw_buf_res, bc)?;
        let mut raw = core::mem::take(&mut state.raw_buf);
        if let Err(err) = io.read_at(offset, &mut raw[..bc]) {
            state.raw_buf = raw;
            return Err(err);
        }
        if state.fill_order != mode.host_fill_order && !handles_fo_internally {
            reverse_bits_with_level(&mut raw[..bc], simd_level);
        }
        let dec_res = decode_prepared_raw_slice_disjoint(
            state,
            registry,
            simd_level,
            params,
            row_bytes,
            needs_swab,
            pred_spec,
            plane,
            rows,
            slice_expected,
            &raw[..bc],
            target,
        );
        state.raw_buf = raw;
        return dec_res;
    }

    // Prefix/partial strip or tile read (`0 < out_buf.len() < expected`).
    let temp_len = match slice_expected {
        Some(sl)
            if sl > 0
                && sl < expected
                && (state.layout.image_depth <= 1
                    || (state.layout.compression == compression::NONE && bc_u64 <= sl as u64)) =>
        {
            sl
        }
        _ => expected,
    };
    check_uncompressed_strile_len(state, bc_u64, temp_len)?;
    check_partial_compressed_strile_ratio(state, bc_u64, temp_len)?;
    let mut temp_out = Vec::new();
    let temp_guard = reserve_zeroed_with_tracker(tracker, &mut temp_out, temp_len)?;
    prepare_fp_scratch_disjoint(state, temp_len)?;
    let actual = if can_zero_copy && let Some(mapped) = io.mapped_slice(offset, bc) {
        decode_prepared_raw_slice_disjoint(
            state,
            registry,
            simd_level,
            params,
            row_bytes,
            needs_swab,
            pred_spec,
            plane,
            rows,
            slice_expected,
            mapped,
            &mut temp_out,
        )?
    } else {
        reserve_len_owned(&mut state.raw_buf, &mut state.raw_buf_res, bc)?;
        let mut raw = core::mem::take(&mut state.raw_buf);
        if let Err(err) = io.read_at(offset, &mut raw[..bc]) {
            state.raw_buf = raw;
            return Err(err);
        }
        if state.fill_order != mode.host_fill_order && !handles_fo_internally {
            reverse_bits_with_level(&mut raw[..bc], simd_level);
        }
        let dec_res = decode_prepared_raw_slice_disjoint(
            state,
            registry,
            simd_level,
            params,
            row_bytes,
            needs_swab,
            pred_spec,
            plane,
            rows,
            slice_expected,
            &raw[..bc],
            &mut temp_out,
        );
        state.raw_buf = raw;
        dec_res?
    };
    let n = out_buf.len().min(actual);
    out_buf[..n].copy_from_slice(&temp_out[..n]);
    drop(temp_guard);
    Ok(n)
}

fn sync_rgba_header_state(state: &mut DirectoryRasterState, simd_level: SimdLevel) {
    let (bits_per_sample, sample_format) = resolve_rgba_sample_type(state);
    let orientation = state
        .tags
        .get_field(tag_ids::ORIENTATION)
        .and_then(TagValue::first_u64)
        .and_then(|v| u16::try_from(v).ok())
        .and_then(|v| Orientation::from_u16(v).ok())
        .unwrap_or(Orientation::TopLeft);

    let extra_samples = match state.tags.get_field(tag_ids::EXTRASAMPLES) {
        Some(TagValue::Shorts(v)) => v
            .iter()
            .map(|&raw| ExtraSample::from_u16(raw).unwrap_or(ExtraSample::Unspecified))
            .collect(),
        Some(TagValue::Bytes(v)) => v
            .iter()
            .map(|&raw| ExtraSample::from_u16(u16::from(raw)).unwrap_or(ExtraSample::Unspecified))
            .collect(),
        _ => Vec::new(),
    };

    let color_map = if state.layout.photometric == Photometric::Palette
        && matches!(bits_per_sample, 1 | 2 | 4 | 8)
    {
        match state.tags.get_field(tag_ids::COLORMAP) {
            Some(TagValue::Shorts(v)) => ColorMap::from_tag_slice(v, bits_per_sample).ok(),
            _ => None,
        }
    } else {
        None
    };

    let mut ycbcr = YCbCrConfig {
        subsampling: if state.layout.photometric == Photometric::YCbCr {
            match YCbCrSubsampling::from_factors(
                state.layout.ycbcr_subsampling[0],
                state.layout.ycbcr_subsampling[1],
            ) {
                Ok(sub) => sub,
                Err(_) => YCbCrSubsampling::H2V2,
            }
        } else {
            YCbCrSubsampling::H2V2
        },
        ..YCbCrConfig::bt601_default()
    };
    if let Some(luma) = state
        .tags
        .get_field(tag_ids::YCBCRCOEFFICIENTS)
        .and_then(TagValue::to_f64_lossy_vec)
        .and_then(|vals| f64_to_f32_array::<3>(&vals))
    {
        ycbcr.luma = luma;
    }
    if let Some(pos) = state
        .tags
        .get_field(tag_ids::YCBCRPOSITIONING)
        .and_then(TagValue::first_u64)
        .and_then(|v| u16::try_from(v).ok())
        .and_then(|v| YCbCrPositioning::from_u16(v).ok())
    {
        ycbcr.positioning = pos;
    }
    if let Some(ref_bw) = state
        .tags
        .get_field(tag_ids::REFERENCEBLACKWHITE)
        .and_then(TagValue::to_f64_lossy_vec)
        .and_then(|vals| f64_to_f32_array::<6>(&vals))
    {
        ycbcr.ref_bw = ref_bw;
    }

    let white_point = state
        .tags
        .get_field(tag_ids::WHITEPOINT)
        .and_then(TagValue::to_f64_lossy_vec)
        .and_then(|vals| f64_to_f32_array::<2>(&vals));

    let itu_decode = state
        .tags
        .get_field(tag_ids::DECODE)
        .and_then(TagValue::to_f64_lossy_vec)
        .and_then(|vals| f64_to_f32_array::<6>(&vals))
        .map(|[l_min, l_max, a_min, a_max, b_min, b_max]| ItuLabDecode {
            l_min,
            l_max,
            a_min,
            a_max,
            b_min,
            b_max,
        });

    let rows_per_strip = if state.layout.rows_per_strip == ROWSPERSTRIP_UNSET {
        state.layout.image_length
    } else {
        state.layout.rows_per_strip
    };

    let is_jpeg_rgb = matches!(
        state.layout.compression,
        compression::JPEG | compression::OJPEG
    ) && state.layout.photometric == Photometric::YCbCr
        && state
            .active_codec
            .as_ref()
            .and_then(|c| c.get_option(tag_ids::JPEGCOLORMODE))
            .and_then(|v| v.as_i32())
            == Some(crate::codecs::jpeg::JPEGCOLORMODE_RGB);
    let photometric = if is_jpeg_rgb {
        Photometric::Rgb
    } else {
        state.layout.photometric
    };

    state.rgba_header = RgbaImageHeader {
        width: state.layout.image_width,
        height: state.layout.image_length,
        bits_per_sample,
        samples_per_pixel: state.layout.samples_per_pixel,
        photometric,
        planar_config: state.layout.planar_config,
        sample_format,
        fill_order: FillOrder::Msb2Lsb,
        byte_order: ByteOrder::native(),
        orientation,
        extra_samples,
        alpha_policy: AlphaPolicy::DefaultLibTiff,
        is_tiled: state.layout.is_tiled,
        rows_per_strip,
        tile_width: state.layout.tile_width,
        tile_length: state.layout.tile_length,
        tile_depth: state.layout.effective_tile_depth(),
        image_depth: state.layout.image_depth.max(1),
        color_map,
        ycbcr,
        white_point,
        display: None,
        itu_decode,
        simd_level,
    };
}

#[allow(clippy::too_many_arguments)]
fn decode_prepared_raw_slice_disjoint(
    state: &mut DirectoryRasterState,
    registry: &mut Arc<FieldRegistry>,
    simd_level: SimdLevel,
    params: &CodecParams,
    row_bytes: usize,
    needs_swab: bool,
    pred_spec: PredictorSpec,
    plane: u16,
    rows: u32,
    slice_expected: Option<usize>,
    raw_input: &[u8],
    out_buf: &mut [u8],
) -> Result<usize> {
    let expected_len = out_buf.len();
    let need_setup = !state.codec_decode_ready;
    let codec = state
        .active_codec
        .as_mut()
        .expect("active_codec checked before decode_prepared_raw_slice");
    if need_setup {
        codec.setup_decode(params)?;
        state.codec_decode_ready = true;
    }
    codec.pre_decode(params, plane)?;
    let handles_pred = codec.handles_predictor_and_swab_internally();
    let supports_pred = RasterCodec::supports_predictor(codec.as_ref());
    let apply_pred = !handles_pred && supports_pred && state.predictor != PredictorKind::None;

    let (actual, post_tags) = if apply_pred && state.predictor == PredictorKind::FloatingPoint {
        let mut stream_buf = core::mem::take(&mut state.pred_scratch);
        debug_assert!(stream_buf.len() >= expected_len);
        let dec_res = decode_with_slice_fallback(
            codec.as_mut(),
            params,
            raw_input,
            &mut stream_buf[..expected_len],
            slice_expected,
        );
        let actual = match dec_res {
            Ok(n) => n,
            Err(e) => {
                state.pred_scratch = stream_buf;
                return Err(e);
            }
        };
        let tags = codec.take_post_decode_tags();
        let valid_len = match validate_decoded_len(actual, expected_len, slice_expected) {
            Ok(n) => n,
            Err(e) => {
                state.pred_scratch = stream_buf;
                return Err(e);
            }
        };
        let pred_rows = compute_pred_rows(
            valid_len,
            row_bytes,
            rows as usize,
            state.layout.is_subsampled_ycbcr() || slice_expected == Some(valid_len),
        )?;
        let pred_res = decode_stream_to_host_strip(
            &mut stream_buf[..valid_len],
            &mut out_buf[..valid_len],
            row_bytes,
            pred_rows,
            pred_spec,
            simd_level,
        );
        state.pred_scratch = stream_buf;
        pred_res?;
        (valid_len, tags)
    } else {
        let actual =
            decode_with_slice_fallback(codec.as_mut(), params, raw_input, out_buf, slice_expected)?;
        let tags = codec.take_post_decode_tags();
        let valid_len = validate_decoded_len(actual, expected_len, slice_expected)?;
        if apply_pred {
            let pred_rows = compute_pred_rows(
                valid_len,
                row_bytes,
                rows as usize,
                state.layout.is_subsampled_ycbcr() || slice_expected == Some(valid_len),
            )?;
            decode_strip_host_inplace(
                &mut out_buf[..valid_len],
                row_bytes,
                pred_rows,
                pred_spec,
                simd_level,
            )?;
        }
        (valid_len, tags)
    };

    for (t, tv) in post_tags {
        if !matches!(
            t,
            tag_ids::BADFAXLINES | tag_ids::CLEANFAXDATA | tag_ids::CONSECUTIVEBADFAXLINES
        ) {
            drop(state.tags.set_field(Arc::make_mut(registry), t, tv));
        }
    }

    if !handles_pred && !apply_pred && needs_swab {
        swab_tiff_samples(
            &mut out_buf[..actual],
            state.layout.bits_per_sample,
            state.sample_format,
            simd_level,
        );
    } else if matches!(
        state.sample_format,
        SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp
    ) && !state.layout.bits_per_sample.is_multiple_of(2)
    {
        return Err(TiffError::InvalidParameter(format!(
            "complex SampleFormat requires even BitsPerSample, got {}",
            state.layout.bits_per_sample
        )));
    }
    Ok(actual)
}

fn apply_post_encode_tags(
    state: &mut DirectoryRasterState,
    registry: &mut Arc<FieldRegistry>,
    tracker: &AllocTracker,
    inline_limit: u64,
    post_tags: Vec<(u32, TagValue)>,
) -> Result<()> {
    let spp = usize::from(state.layout.samples_per_pixel.max(1));
    let multi = state.tags.persample_mode() == PerSampleMode::Multi;
    state.tags.set_writing_started(false);
    let reg = Arc::make_mut(registry);
    let tag_res = (|| -> Result<()> {
        for (t, tv) in post_tags {
            let norm_tv = if multi && is_per_sample_tag(t) && spp > 1 && tv.element_count() == 1 {
                repeat_tag_value_to_spp(&tv, spp)
            } else {
                tv
            };
            let old_bytes = state.tags.get_field(t).map_or(0, |v| {
                crate::tag_sync::tag_store_val_payload_bytes(v, inline_limit)
            });
            let new_bytes = crate::tag_sync::tag_store_val_payload_bytes(&norm_tv, inline_limit);
            if new_bytes > 0 {
                tracker.check_single(new_bytes)?;
            }
            let prev_res = state.tags_payload_res.bytes();
            let next_res = prev_res.saturating_sub(old_bytes).saturating_add(new_bytes);
            if next_res != prev_res {
                state.tags_payload_res.resize_aggregate(next_res)?;
            }
            if let Err(err) = state
                .tags
                .set_field_budgeted(reg, t, norm_tv, Some(tracker))
            {
                if next_res != prev_res {
                    drop(state.tags_payload_res.resize_aggregate(prev_res));
                }
                return Err(err);
            }
            state.tags_dirty = true;
        }
        Ok(())
    })();
    state.tags.set_writing_started(state.writing_started);
    tag_res
}

#[allow(clippy::too_many_arguments)]
fn encode_strile_into_scratch_disjoint(
    tracker: &AllocTracker,
    state: &mut DirectoryRasterState,
    registry: &mut Arc<FieldRegistry>,
    simd_level: SimdLevel,
    host_fill_order: FillOrder,
    inline_limit: u64,
    ctx: &CachedSliceCtx,
    plane: u16,
    rows: u32,
    host_input: &[u8],
) -> Result<()> {
    let params = &ctx.params;
    let row_bytes = ctx.user_row_bytes;
    let needs_swab = ctx.needs_swab;
    let pred_spec = ctx.pred_spec;

    let (handles_pred_internally, supports_pred) = {
        let codec = state
            .active_codec
            .as_mut()
            .ok_or(TiffError::UnsupportedCodec(state.layout.compression))?;
        if !codec.is_encode_supported() {
            return Err(TiffError::UnsupportedCodec(state.layout.compression));
        }
        (
            codec.handles_predictor_and_swab_internally(),
            RasterCodec::supports_predictor(codec.as_ref()),
        )
    };

    if !handles_pred_internally && !supports_pred && state.predictor != PredictorKind::None {
        return Err(TiffError::InvalidParameter(format!(
            "Predictor {} unsupported by compression scheme {}",
            state.predictor as u16, state.layout.compression
        )));
    }
    if matches!(
        state.sample_format,
        SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp
    ) && !state.layout.bits_per_sample.is_multiple_of(2)
    {
        return Err(TiffError::InvalidParameter(format!(
            "complex SampleFormat requires even BitsPerSample, got {}",
            state.layout.bits_per_sample
        )));
    }

    let use_pred = !handles_pred_internally && state.predictor != PredictorKind::None;
    let use_swab = !handles_pred_internally && !use_pred && needs_swab;
    if use_pred || use_swab {
        reserve_len_owned(
            &mut state.pred_scratch,
            &mut state.pred_scratch_res,
            host_input.len(),
        )?;
        if use_pred {
            let pred_rows = compute_pred_rows(
                host_input.len(),
                row_bytes,
                rows as usize,
                state.layout.is_subsampled_ycbcr(),
            )?;
            encode_strip_host_to_stream(
                host_input,
                &mut state.pred_scratch[..host_input.len()],
                row_bytes,
                pred_rows,
                pred_spec,
                simd_level,
            )?;
        } else {
            state.pred_scratch.clear();
            state.pred_scratch.extend_from_slice(host_input);
            swab_tiff_samples(
                &mut state.pred_scratch[..host_input.len()],
                state.layout.bits_per_sample,
                state.sample_format,
                simd_level,
            );
        }
    }

    let need_setup = !state.codec_encode_ready;
    let codec = state
        .active_codec
        .as_mut()
        .expect("active_codec checked above");
    let to_encode: &[u8] = if use_pred || use_swab {
        &state.pred_scratch[..host_input.len()]
    } else {
        host_input
    };

    if need_setup {
        codec.setup_encode(params)?;
        state.codec_encode_ready = true;
    }
    codec.pre_encode(params, plane)?;
    let mut encoded = core::mem::take(&mut state.enc_scratch);
    encoded.clear();
    if params.compression == compression::NONE {
        reserve_capacity_owned(&mut encoded, &mut state.enc_scratch_res, to_encode.len())?;
    } else if tracker.is_capped() && to_encode.len() > encoded.capacity() {
        let mut pre_target = to_encode.len();
        if let Some(ms) = params.open_options.max_single_mem_alloc {
            pre_target = pre_target.min(usize::try_from(ms).unwrap_or(usize::MAX));
        }
        if let Some(rem) = tracker.remaining_cumulated() {
            let avail = state.enc_scratch_res.bytes().saturating_add(rem);
            pre_target = pre_target.min(usize::try_from(avail).unwrap_or(usize::MAX));
        }
        if pre_target > encoded.capacity() {
            reserve_capacity_owned(&mut encoded, &mut state.enc_scratch_res, pre_target)?;
        }
    }
    let encode_res = codec
        .encode_strip_or_tile(params, to_encode, &mut encoded)
        .and_then(|()| codec.post_encode(params, &mut encoded));
    if let Err(err) = encode_res {
        if matches!(err, TiffError::AllocationLimitExceeded { .. })
            || sync_vec_capacity_owned(&mut encoded, &mut state.enc_scratch_res).is_err()
        {
            release_vec_owned(&mut encoded, &mut state.enc_scratch_res);
        }
        state.enc_scratch = encoded;
        return Err(err);
    }
    if let Err(err) = sync_vec_capacity_owned(&mut encoded, &mut state.enc_scratch_res) {
        state.enc_scratch = encoded;
        return Err(err);
    }
    let post_tags = codec.take_post_encode_tags();
    let handles_fo_internally = codec.handles_fill_order_internally();
    if !post_tags.is_empty()
        && let Err(err) = apply_post_encode_tags(state, registry, tracker, inline_limit, post_tags)
    {
        state.enc_scratch = encoded;
        return Err(err);
    }
    if state.fill_order != host_fill_order && !handles_fo_internally {
        reverse_bits_with_level(&mut encoded, simd_level);
    }
    state.enc_scratch = encoded;
    Ok(())
}

fn resolve_rgba_sample_type(state: &DirectoryRasterState) -> (u16, SampleFormat) {
    let bps = state.layout.bits_per_sample;
    let fmt = state.sample_format;
    let get_opt = |tag: u32| state.active_codec.as_ref().and_then(|c| c.get_option(tag));
    match state.layout.compression {
        compression::SGILOG | compression::SGILOG24 => {
            match get_opt(tag_ids::SGILOGDATAFMT).and_then(|v| v.as_i32()) {
                Some(3) => (8, SampleFormat::Uint),
                Some(1) => (16, SampleFormat::Int),
                Some(2) => (32, SampleFormat::Uint),
                Some(_) => (32, SampleFormat::IeeeFp),
                None => match (bps, fmt) {
                    (16, SampleFormat::Int) => (16, SampleFormat::Int),
                    (8, _) => (8, SampleFormat::Uint),
                    (32, SampleFormat::Uint | SampleFormat::Int) => (32, SampleFormat::Uint),
                    _ => (32, SampleFormat::IeeeFp),
                },
            }
        }
        compression::PIXARLOG => match get_opt(tag_ids::PIXARLOGDATAFMT).and_then(|v| v.as_i32()) {
            Some(0 | 1) => (8, SampleFormat::Uint),
            Some(2..=4) => (16, SampleFormat::Uint),
            Some(5) => (32, SampleFormat::IeeeFp),
            _ => match bps {
                11 | 12 | 16 => (16, SampleFormat::Uint),
                32 => (32, SampleFormat::IeeeFp),
                _ => (8, SampleFormat::Uint),
            },
        },
        _ => (bps, fmt),
    }
}

const fn is_rgba_metadata_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::ORIENTATION
            | tag_ids::EXTRASAMPLES
            | tag_ids::COLORMAP
            | tag_ids::YCBCRCOEFFICIENTS
            | tag_ids::YCBCRPOSITIONING
            | tag_ids::REFERENCEBLACKWHITE
            | tag_ids::WHITEPOINT
            | tag_ids::DECODE
            | tag_ids::INKSET
    )
}

const fn is_codec_observed_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::GROUP3OPTIONS
            | tag_ids::GROUP4OPTIONS
            | tag_ids::JPEGTABLES
            | tag_ids::JPEGQUALITY
            | tag_ids::LERC_PARAMETERS
            | tag_ids::YRESOLUTION
            | tag_ids::RESOLUTIONUNIT
            | tag_ids::PREDICTOR
            | tag_ids::SAMPLEFORMAT
            | tag_ids::BITSPERSAMPLE
            | tag_ids::PHOTOMETRIC
            | tag_ids::YCBCRSUBSAMPLING
    )
}

const fn is_layout_or_format_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::IMAGEWIDTH
            | tag_ids::IMAGELENGTH
            | tag_ids::IMAGEDEPTH
            | tag_ids::TILEWIDTH
            | tag_ids::TILELENGTH
            | tag_ids::TILEDEPTH
            | tag_ids::ROWSPERSTRIP
            | tag_ids::SAMPLESPERPIXEL
            | tag_ids::BITSPERSAMPLE
            | tag_ids::COMPRESSION
            | tag_ids::PHOTOMETRIC
            | tag_ids::PLANARCONFIG
            | tag_ids::FILLORDER
            | tag_ids::SAMPLEFORMAT
            | tag_ids::PREDICTOR
            | tag_ids::YCBCRSUBSAMPLING
    )
}

const fn is_format_pseudo_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::PIXARLOGDATAFMT
            | tag_ids::SGILOGDATAFMT
            | tag_ids::JPEGCOLORMODE
            | tag_ids::FAXMODE
            | tag_ids::GROUP3OPTIONS
            | tag_ids::GROUP4OPTIONS
    )
}

#[derive(Clone, Copy)]
enum ScalarArg {
    U16(u16),
    U32(u32),
    U64(u64),
    F64(f64),
    Rational(Rational),
}

impl ScalarArg {
    #[inline]
    fn as_u32(self) -> Option<u32> {
        match self {
            Self::U16(v) => Some(u32::from(v)),
            Self::U32(v) => Some(v),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::F64(_) | Self::Rational(_) => None,
        }
    }

    #[inline]
    fn as_u16(self) -> Option<u16> {
        match self {
            Self::U16(v) => Some(v),
            Self::U32(v) => u16::try_from(v).ok(),
            Self::U64(v) => u16::try_from(v).ok(),
            Self::F64(_) | Self::Rational(_) => None,
        }
    }

    #[inline]
    fn as_u64(self) -> Option<u64> {
        match self {
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::F64(_) | Self::Rational(_) => None,
        }
    }

    #[inline]
    fn into_tag_value(self) -> TagValue {
        match self {
            Self::U16(v) => TagValue::Shorts(vec![v]),
            Self::U32(v) => TagValue::Longs(vec![v]),
            Self::U64(v) => TagValue::Long8s(vec![v]),
            Self::F64(v) => TagValue::Doubles(vec![v]),
            Self::Rational(v) => TagValue::Rationals(vec![v]),
        }
    }

    #[inline]
    fn to_codec_option(self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::GROUP3OPTIONS | tag_ids::GROUP4OPTIONS | tag_ids::RESOLUTIONUNIT => {
                self.as_u32().map(CodecOptionValue::U32)
            }
            tag_ids::YRESOLUTION => match self {
                Self::F64(v) => Some(CodecOptionValue::F64(v)),
                Self::Rational(r) => Some(CodecOptionValue::F64(r.to_f64_or_zero())),
                _ => None,
            },
            tag_ids::PREDICTOR => i32::try_from(self.as_u64()?)
                .ok()
                .map(CodecOptionValue::I32),
            _ => {
                let tv = self.into_tag_value();
                tag_value_to_codec_option(tag, &tv)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum StagedLayoutUpdate {
    ImageWidth(u32),
    ImageLength(u32),
    ImageDepth(u32),
    TileWidth(u32),
    TileLength(u32),
    TileDepth(u32),
    RowsPerStrip(u32),
    SamplesPerPixel(u16),
    BitsPerSample(u16),
    Compression(u16),
    Photometric(Photometric),
    PlanarConfig(PlanarConfig),
    FillOrder(FillOrder),
    SampleFormat(SampleFormat),
    Predictor(PredictorKind),
}

impl StagedLayoutUpdate {
    #[inline]
    fn apply(self, state: &mut DirectoryRasterState) {
        match self {
            Self::ImageWidth(w) => state.layout.image_width = w,
            Self::ImageLength(h) => state.layout.image_length = h,
            Self::ImageDepth(d) => state.layout.image_depth = d,
            Self::TileWidth(tw) => {
                state.layout.tile_width = tw;
                state.layout.is_tiled = true;
            }
            Self::TileLength(tl) => {
                state.layout.tile_length = tl;
                state.layout.is_tiled = true;
            }
            Self::TileDepth(td) => state.layout.tile_depth = td,
            Self::RowsPerStrip(rps) => state.layout.rows_per_strip = rps,
            Self::SamplesPerPixel(spp) => state.layout.samples_per_pixel = spp,
            Self::BitsPerSample(bps) => state.layout.bits_per_sample = bps,
            Self::Compression(scheme) => state.layout.compression = scheme,
            Self::Photometric(p) => state.layout.photometric = p,
            Self::PlanarConfig(pc) => state.layout.planar_config = pc,
            Self::FillOrder(fo) => state.fill_order = fo,
            Self::SampleFormat(sf) => state.sample_format = sf,
            Self::Predictor(pred) => state.predictor = pred,
        }
    }
}

fn check_pos_u32(scalar: ScalarArg, msg: &'static str) -> Result<u32> {
    match scalar.as_u32() {
        Some(v) if v > 0 => Ok(v),
        _ => Err(TiffError::InvalidDimensions(String::from(msg))),
    }
}

fn check_tile_dim(scalar: ScalarArg, msg: &'static str) -> Result<u32> {
    match scalar.as_u32() {
        Some(v) if v > 0 && v.is_multiple_of(16) => Ok(v),
        _ => Err(TiffError::InvalidDimensions(String::from(msg))),
    }
}

fn validate_scalar_layout_tag(tag: u32, scalar: ScalarArg) -> Result<Option<StagedLayoutUpdate>> {
    let update = match tag {
        tag_ids::IMAGEWIDTH => Some(StagedLayoutUpdate::ImageWidth(check_pos_u32(
            scalar,
            "ImageWidth must be positive u32",
        )?)),
        tag_ids::IMAGELENGTH => Some(StagedLayoutUpdate::ImageLength(check_pos_u32(
            scalar,
            "ImageLength must be positive u32",
        )?)),
        tag_ids::IMAGEDEPTH => Some(StagedLayoutUpdate::ImageDepth(check_pos_u32(
            scalar,
            "ImageDepth must be positive u32",
        )?)),
        tag_ids::TILEWIDTH => Some(StagedLayoutUpdate::TileWidth(check_tile_dim(
            scalar,
            "TileWidth must be a positive multiple of 16",
        )?)),
        tag_ids::TILELENGTH => Some(StagedLayoutUpdate::TileLength(check_tile_dim(
            scalar,
            "TileLength must be a positive multiple of 16",
        )?)),
        tag_ids::TILEDEPTH => Some(StagedLayoutUpdate::TileDepth(check_pos_u32(
            scalar,
            "TileDepth must be positive u32",
        )?)),
        tag_ids::ROWSPERSTRIP => match scalar.as_u32() {
            Some(rps) if rps > 0 => Some(StagedLayoutUpdate::RowsPerStrip(rps)),
            _ => return Err(TiffError::InvalidTag(278)),
        },
        tag_ids::SAMPLESPERPIXEL => match scalar.as_u16() {
            Some(spp) if spp > 0 => Some(StagedLayoutUpdate::SamplesPerPixel(spp)),
            _ => return Err(TiffError::InvalidTag(277)),
        },
        tag_ids::BITSPERSAMPLE => match scalar.as_u16() {
            Some(bps) if bps > 0 => Some(StagedLayoutUpdate::BitsPerSample(bps)),
            _ => return Err(TiffError::InvalidTag(258)),
        },
        tag_ids::COMPRESSION => {
            let scheme = scalar.as_u16().ok_or(TiffError::InvalidTag(259))?;
            Some(StagedLayoutUpdate::Compression(scheme))
        }
        tag_ids::PHOTOMETRIC => {
            let p = scalar.as_u16().ok_or(TiffError::InvalidTag(262))?;
            Some(StagedLayoutUpdate::Photometric(Photometric::from_u16(p)?))
        }
        tag_ids::PLANARCONFIG => {
            let raw = scalar.as_u16().ok_or(TiffError::InvalidTag(284))?;
            Some(StagedLayoutUpdate::PlanarConfig(PlanarConfig::from_u16(
                raw,
            )?))
        }
        tag_ids::FILLORDER => {
            let raw = scalar.as_u16().ok_or(TiffError::InvalidTag(266))?;
            Some(StagedLayoutUpdate::FillOrder(FillOrder::from_u16(raw)?))
        }
        tag_ids::SAMPLEFORMAT => {
            let raw = scalar.as_u16().ok_or(TiffError::InvalidTag(339))?;
            Some(StagedLayoutUpdate::SampleFormat(SampleFormat::from_u16(
                raw,
            )?))
        }
        tag_ids::PREDICTOR => {
            let raw = scalar.as_u16().ok_or(TiffError::InvalidTag(317))?;
            Some(StagedLayoutUpdate::Predictor(PredictorKind::from_u16(raw)?))
        }
        tag_ids::YCBCRSUBSAMPLING => return Err(TiffError::InvalidTag(530)),
        _ => None,
    };
    Ok(update)
}

fn swab_tiff_samples(buf: &mut [u8], bps: u16, sf: SampleFormat, _level: SimdLevel) {
    let elem = c_post_decode_swab_elem_bytes(bps, sf);
    if elem > 1 {
        swab_elem_bytes_unchecked(buf, elem);
    }
}

fn ccitt_bit(bytes: &[u8], bit_idx: usize, fill_order: FillOrder) -> bool {
    let b = bytes[bit_idx / 8];
    let shift = match fill_order {
        FillOrder::Msb2Lsb => 7 - (bit_idx % 8),
        FillOrder::Lsb2Msb => bit_idx % 8,
    };
    ((b >> shift) & 1) != 0
}

fn find_ccitt_rtc_cut_bit(
    raw_input: &[u8],
    fill_order: FillOrder,
    is_fax3: bool,
    is_2d: bool,
) -> Option<usize> {
    let total_bits = raw_input.len().checked_mul(8)?;
    let max_eols = if is_fax3 { 6usize } else { 2usize };
    let mut end_bit = total_bits;
    let mut stripped = 0usize;
    while stripped < max_eols {
        let Some(p) = (0..end_bit)
            .rev()
            .find(|&idx| ccitt_bit(raw_input, idx, fill_order))
        else {
            break;
        };
        if is_2d
            && p >= 12
            && ccitt_bit(raw_input, p - 1, fill_order)
            && ((p - 12)..(p - 1)).all(|idx| !ccitt_bit(raw_input, idx, fill_order))
        {
            end_bit = p - 12;
            stripped += 1;
        } else if p >= 11 && ((p - 11)..p).all(|idx| !ccitt_bit(raw_input, idx, fill_order)) {
            end_bit = p - 11;
            stripped += 1;
        } else {
            break;
        }
    }
    if stripped == 0 {
        return is_fax3.then_some(total_bits);
    }
    Some(end_bit)
}

fn decode_with_slice_fallback(
    codec: &mut dyn RasterCodec,
    params: &CodecParams,
    raw_input: &[u8],
    out_buf: &mut [u8],
    slice_expected: Option<usize>,
) -> Result<usize> {
    if let Some(slice_len) = slice_expected
        && slice_len > 0
        && slice_len < out_buf.len()
        && params.compression == compression::NONE
        && raw_input.len() == slice_len
    {
        return codec.decode_strip_or_tile(params, raw_input, &mut out_buf[..slice_len]);
    }
    match codec.decode_strip_or_tile(params, raw_input, out_buf) {
        Ok(n) => {
            if let Some(slice_len) = slice_expected
                && slice_len > 0
                && slice_len < out_buf.len()
            {
                if n < out_buf.len() && n == slice_len {
                    return Ok(slice_len);
                }
                let is_fax3 = params.compression == compression::CCITT_FAX3;
                let is_fax4 = params.compression == compression::CCITT_FAX4;
                if n == out_buf.len()
                    && (is_fax3 || is_fax4)
                    && params.bits_per_sample == 1
                    && params.row_bytes > 0
                    && out_buf[slice_len..]
                        .iter()
                        .all(|&b| b == out_buf[slice_len])
                    && let (Ok(total_rows), Ok(slice_rows)) = (
                        u32::try_from(out_buf.len() / params.row_bytes),
                        u32::try_from(slice_len / params.row_bytes),
                    )
                {
                    let g3_opts = codec
                        .get_option(tag_ids::GROUP3OPTIONS)
                        .and_then(|v| v.as_u32())
                        .map_or(Group3Options::NONE, Group3Options::from_bits);
                    let g4_opts = codec
                        .get_option(tag_ids::GROUP4OPTIONS)
                        .and_then(|v| v.as_u32())
                        .map_or(Group4Options::NONE, Group4Options::from_bits);
                    let is_2d = is_fax3 && g3_opts.contains(Group3Options::ENCODING_2D);
                    if let Some(cut_bit) =
                        find_ccitt_rtc_cut_bit(raw_input, params.fill_order, is_fax3, is_2d)
                    {
                        let total_bits = raw_input.len().saturating_mul(8);
                        let stripped_len = if cut_bit < total_bits {
                            cut_bit.div_ceil(8)
                        } else {
                            0
                        };
                        let tracker = params.resolved_tracker()?;
                        let _probe_guard = tracker.try_alloc(out_buf.len() as u64)?;
                        let _strip_guard = (stripped_len > 0)
                            .then(|| tracker.try_alloc(stripped_len as u64))
                            .transpose()?;

                        let mut probe = Vec::new();
                        try_reserve_vec(&mut probe, out_buf.len())?;
                        probe.resize(out_buf.len(), 0);

                        let mut stripped_owned = Vec::new();
                        let probe_input: Cow<'_, [u8]> = if stripped_len > 0 {
                            try_reserve_vec(&mut stripped_owned, stripped_len)?;
                            stripped_owned.extend_from_slice(&raw_input[..stripped_len]);
                            let rem = cut_bit % 8;
                            if rem != 0
                                && let Some(last) = stripped_owned.last_mut()
                            {
                                let mask = match params.fill_order {
                                    FillOrder::Msb2Lsb => !((1u8 << (8 - rem)) - 1),
                                    FillOrder::Lsb2Msb => (1u8 << rem) - 1,
                                };
                                *last &= mask;
                            }
                            Cow::Owned(stripped_owned)
                        } else {
                            Cow::Borrowed(raw_input)
                        };

                        let scheme = if is_fax3 {
                            CcittScheme::Fax3
                        } else {
                            CcittScheme::Fax4
                        };
                        let mut opts_full =
                            CcittOptions::new(scheme, params.effective_row_width(), total_rows);
                        opts_full.fill_order = params.fill_order;
                        opts_full.photometric = params.photometric;
                        opts_full.group3_options = g3_opts;
                        opts_full.group4_options = g4_opts;
                        if let Some(fm) =
                            codec.get_option(tag_ids::FAXMODE).and_then(|v| v.as_u32())
                        {
                            opts_full.fax_mode = FaxMode::from_bits(fm);
                        }
                        opts_full.fill_func =
                            codec.get_option(tag_ids::FAXFILLFUNC).and_then(|v| {
                                if let CodecOptionValue::FaxFillFunc(f) = v {
                                    f
                                } else {
                                    None
                                }
                            });
                        opts_full.max_single_mem_alloc = params.open_options.max_single_mem_alloc;
                        opts_full.max_cumulated_mem_alloc = tracker.remaining_cumulated();
                        opts_full.tolerant_recovery = false;
                        let mut opts_slice = opts_full;
                        opts_slice.rows = slice_rows;

                        let full_res =
                            CcittDecoder::new(opts_full).decode(&probe_input, &mut probe);
                        if full_res.is_err() {
                            let res = match &full_res {
                                Err(TiffError::AllocationLimitExceeded { .. }) => full_res,
                                _ => CcittDecoder::new(opts_slice)
                                    .decode(&probe_input, &mut probe[..slice_len]),
                            };
                            match res {
                                Ok(_) => return Ok(slice_len),
                                Err(e @ TiffError::AllocationLimitExceeded { .. }) => {
                                    return Err(e);
                                }
                                Err(_) => {}
                            }
                        }
                    }
                }
            }
            Ok(n)
        }
        Err(first_err) => {
            if matches!(first_err, TiffError::AllocationLimitExceeded { .. }) {
                return Err(first_err);
            }
            if let Some(slice_len) = slice_expected
                && slice_len > 0
                && slice_len < out_buf.len()
            {
                match codec.decode_strip_or_tile(params, raw_input, &mut out_buf[..slice_len]) {
                    Ok(n) if n >= slice_len => return Ok(slice_len),
                    Err(e @ TiffError::AllocationLimitExceeded { .. }) => return Err(e),
                    _ => {}
                }
            }
            Err(first_err)
        }
    }
}

fn validate_decoded_len(
    actual: usize,
    expected: usize,
    slice_expected: Option<usize>,
) -> Result<usize> {
    if actual >= expected {
        return Ok(expected);
    }
    if let Some(slice_len) = slice_expected
        && actual == slice_len
    {
        return Ok(slice_len);
    }
    Err(TiffError::CodecError(format!(
        "decoded strile payload shorter than expected: got {actual}, expected {expected}"
    )))
}

fn compute_pred_rows(
    buf_len: usize,
    row_bytes: usize,
    nominal_rows: usize,
    allow_derived: bool,
) -> Result<usize> {
    if !allow_derived {
        return Ok(nominal_rows);
    }
    if row_bytes == 0 || !buf_len.is_multiple_of(row_bytes) {
        return Err(TiffError::InvalidParameter(format!(
            "predictor buffer length {buf_len} is not a multiple of row_bytes {row_bytes}"
        )));
    }
    Ok(buf_len / row_bytes)
}

#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32_array<const N: usize>(vals: &[f64]) -> Option<[f32; N]> {
    if vals.len() < N {
        return None;
    }
    let mut out = [0.0f32; N];
    for (dst, &src) in out.iter_mut().zip(&vals[..N]) {
        *dst = src as f32;
    }
    Some(out)
}

fn checked_mul_u64(a: u64, b: u64, ctx: &'static str) -> Result<u64> {
    match a.checked_mul(b) {
        Some(v) => Ok(v),
        None => Err(TiffError::Overflow(ctx)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error_kind(err: &TiffError) -> &'static str {
        match err {
            TiffError::AllocationLimitExceeded { .. } => "AllocationLimitExceeded",
            TiffError::InvalidTag(_) => "InvalidTag",
            TiffError::InvalidParameter(_) => "InvalidParameter",
            TiffError::Overflow(_) => "Overflow",
            TiffError::OutOfBounds(_) => "OutOfBounds",
            TiffError::CodecError(_) => "CodecError",
            TiffError::UnsupportedCodec(_) => "UnsupportedCodec",
            TiffError::InvalidDimensions(_) => "InvalidDimensions",
            TiffError::Io(_) => "Io",
            TiffError::ReadOnly => "ReadOnly",
            _ => "Other",
        }
    }

    fn noop_fax_fill(_buf: &mut [u8], _runs: &[u32], _width: u32) {}

    fn is_direct_active(s: &DirectScanlineState) -> bool {
        matches!(s, DirectScanlineState::Active(_))
    }

    fn is_direct_unsupported(s: &DirectScanlineState) -> bool {
        matches!(s, DirectScanlineState::Unsupported)
    }

    fn is_read_strip_direct(s: StripBufState) -> bool {
        matches!(s, StripBufState::ReadStripDirect(_))
    }

    fn err_kind<T>(res: Result<T>) -> &'static str {
        let err = res.err().expect("expected Err, got Ok");
        error_kind(&err)
    }

    fn is_borrowed_long8s(val: Option<&Cow<'_, TagValue>>) -> bool {
        matches!(val, Some(Cow::Borrowed(TagValue::Long8s(_))))
    }

    enum MockDecodeMode {
        SliceFallback { fail_oversized: bool },
        FillZero,
        ErrThenSlice(std::result::Result<usize, TiffError>),
    }

    struct MockRasterCodec {
        name: &'static str,
        scheme: u16,
        decode_mode: MockDecodeMode,
        reject_nonzero_g3: bool,
        bogus_fax_fill_func: bool,
        encode_resize: usize,
    }

    impl MockRasterCodec {
        fn slice_fallback(fail_oversized: bool) -> Self {
            Self {
                name: "slice_fb",
                scheme: compression::LZW,
                decode_mode: MockDecodeMode::SliceFallback { fail_oversized },
                reject_nonzero_g3: false,
                bogus_fax_fill_func: false,
                encode_resize: 0,
            }
        }

        fn reject_g3() -> Self {
            Self {
                name: "reject_g3",
                scheme: compression::CCITT_FAX3,
                decode_mode: MockDecodeMode::FillZero,
                reject_nonzero_g3: true,
                bogus_fax_fill_func: false,
                encode_resize: 0,
            }
        }
    }

    impl crate::codecs::Codec for MockRasterCodec {
        fn name(&self) -> &'static str {
            self.name
        }
        fn scheme(&self) -> u16 {
            self.scheme
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            match &self.decode_mode {
                MockDecodeMode::SliceFallback { fail_oversized } => {
                    if *fail_oversized && o.len() > 4 {
                        return Err(TiffError::CodecError(String::from("need exact slice")));
                    }
                    o[..4].copy_from_slice(&[7; 4]);
                    Ok(4)
                }
                MockDecodeMode::FillZero => {
                    o.fill(0);
                    Ok(o.len())
                }
                MockDecodeMode::ErrThenSlice(slice_res) => {
                    if o.len() > 4 {
                        Err(TiffError::CodecError(String::from("need exact slice")))
                    } else {
                        slice_res.clone()
                    }
                }
            }
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            if self.encode_resize > 0 {
                o.resize(self.encode_resize, 0);
            }
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }

    impl RasterCodec for MockRasterCodec {
        fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
            if self.reject_nonzero_g3 && tag == tag_ids::GROUP3OPTIONS && value.as_u32() != Some(0)
            {
                return Err(TiffError::InvalidParameter(String::from(
                    "codec rejects non-zero Group3Options",
                )));
            }
            Ok(true)
        }

        fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
            if self.bogus_fax_fill_func && tag == tag_ids::FAXFILLFUNC {
                return Some(CodecOptionValue::U32(0));
            }
            None
        }
    }

    #[test]
    fn unit_decode_with_slice_fallback_and_cache_gaps() {
        use crate::codec_bridge::BasicCodecAdapter;
        use crate::codecs::DumpModeCodec;
        use crate::io::MemIo;

        let p_none = CodecParams::for_strip(compression::NONE, 4, 2, 8, 1).unwrap();
        let mut dump = BasicCodecAdapter::new(Box::new(DumpModeCodec::new()));
        dump.setup_decode(&p_none).unwrap();
        let mut out_none = [0u8; 8];
        assert_eq!(
            decode_with_slice_fallback(&mut dump, &p_none, &[1, 2, 3, 4], &mut out_none, Some(4))
                .unwrap(),
            4
        );

        let p_lzw = CodecParams::for_strip(compression::LZW, 4, 2, 8, 1).unwrap();
        let mut out_lzw = [0u8; 8];
        let mut ok_short = MockRasterCodec::slice_fallback(false);
        assert_eq!(
            decode_with_slice_fallback(&mut ok_short, &p_lzw, &[1, 2], &mut out_lzw, Some(4))
                .unwrap(),
            4
        );
        let mut err_fb = MockRasterCodec::slice_fallback(true);
        assert_eq!(
            decode_with_slice_fallback(&mut err_fb, &p_lzw, &[1, 2], &mut out_lzw, Some(4))
                .unwrap(),
            4
        );
        assert_eq!(ok_short.name(), "slice_fb");
        assert_eq!(ok_short.scheme(), compression::LZW);
        ok_short.setup_decode(&p_lzw).unwrap();
        ok_short.pre_decode(&p_lzw, 0).unwrap();
        ok_short.setup_encode(&p_lzw).unwrap();
        ok_short.pre_encode(&p_lzw, 0).unwrap();
        let mut enc_mock = Vec::new();
        ok_short
            .encode_strip_or_tile(&p_lzw, &[1, 2], &mut enc_mock)
            .unwrap();
        ok_short.post_encode(&p_lzw, &mut enc_mock).unwrap();
        ok_short.cleanup();

        // Classic LE MemIo strile cache update (u32 in-place + u32 overflow invalidation) & raw_strip_size64 error.
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        tf.write_encoded_strip(0, &[1u8; 8]).unwrap();
        assert!(tf.raw_strip_size64(99).is_err());
        let _ = tf.get_field(tag_ids::STRIPOFFSETS);
        let _ = tf.get_field(tag_ids::STRIPBYTECOUNTS);
        tf.update_strile_cache_entry(0, 128, 8);
        tf.update_strile_cache_entry(0, u64::from(u32::MAX) + 1, u64::from(u32::MAX) + 1);
    }

    #[test]
    fn reserve_helpers_and_internal_error_branches() {
        let tracker = AllocTracker::new(&OpenOptions::default());
        let tracker_arc = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let mut v: Vec<u8> = Vec::new();
        assert!(try_reserve_vec(&mut v, usize::MAX).is_err());
        assert!(reserve_zeroed_with_tracker(&tracker, &mut v, usize::MAX).is_err());
        let mut slot = vec![1u8, 2, 3];
        let mut slot_res = OwnedAllocReservation::zero(Arc::clone(&tracker_arc));
        assert!(reserve_len_owned(&mut slot, &mut slot_res, usize::MAX).is_err());
        assert_eq!(slot, vec![1u8, 2, 3]);
        assert!(f64_to_f32_array::<3>(&[1.0]).is_none());
        assert!(f64_to_f32_array::<2>(&[1.0]).is_none());

        // Exercise update_strile_cache_entry overflow and None fallback paths.
        let mut tf = TiffFile::create(
            crate::MemIo::new(),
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
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        tf.write_encoded_strip(0, &[1u8; 16]).unwrap();
        tf.update_strile_cache_entry(0, u64::from(u32::MAX) + 1, u64::from(u32::MAX) + 1);
        let _ = tf.get_field(tag_ids::STRIPOFFSETS);
        let _ = tf.get_field(tag_ids::STRIPBYTECOUNTS);
        tf.update_strile_cache_entry(0, u64::from(u32::MAX) + 1, u64::from(u32::MAX) + 1);
        tf.state.cached_strile_offsets = OnceLock::from(CachedStrileTag {
            value: TagValue::Long8s(vec![0]),
            _res: OwnedAllocReservation::zero(tf.ifd_file.tracker_arc()),
        });
        tf.state.cached_strile_counts = OnceLock::from(CachedStrileTag {
            value: TagValue::Long8s(vec![0]),
            _res: OwnedAllocReservation::zero(tf.ifd_file.tracker_arc()),
        });
        tf.update_strile_cache_entry(0, 123, 456);
        tf.state.cached_strile_offsets = OnceLock::new();
        tf.state.cached_strile_counts = OnceLock::new();
        tf.update_strile_cache_entry(0, 8, 16);

        // Exercise flush_data buffer overrun guard.
        tf.state.buf_state = StripBufState::WriteStrip {
            strip: 0,
            dirty: true,
        };
        tf.state.write_buf_populated_rows = 10;
        tf.state.strip_buf.clear();
        assert!(tf.flush_data().is_err());
        tf.state.buf_state = StripBufState::Empty;

        // Exercise corrupted YCbCr subsampling guard paths in RGBA helpers.
        tf.state.layout.photometric = Photometric::YCbCr;
        tf.state.layout.ycbcr_subsampling = [3, 3];
        tf.sync_rgba_header();
        assert!(tf.rgba_image_ok().is_err());
        assert!(tf.read_rgba_image(true).is_err());
        assert!(tf.read_rgba_strip(0, Orientation::TopLeft, true).is_err());
        assert!(tf.read_rgba_tile(0, 0, Orientation::TopLeft, true).is_err());

        // Exercise dirty-buffer flush on read_encoded_tile / read_raw_tile.
        let mut tiled = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tiled
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tiled
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tiled.write_encoded_tile(0, &[0u8; 256]).unwrap();
        tiled.state.buf_state = StripBufState::WriteStrip {
            strip: 0,
            dirty: true,
        };
        tiled.state.write_buf_populated_rows = 100;
        tiled.state.strip_buf.clear();
        assert!(tiled.read_encoded_tile(0, &mut [0u8; 256]).is_err());
        assert!(tiled.read_raw_tile(0, &mut [0u8; 256]).is_err());
        tiled.state.buf_state = StripBufState::Empty;

        // Exercise prepare_ojpeg_and_fp_scratch reservation failure via read_encoded_strip and
        // read_from_user_buffer when cumulative tracker memory leaves insufficient headroom.
        let mut fp_w = TiffFile::create(
            crate::MemIo::new(),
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
        let fp_raw = fp_w.close().unwrap().into_vec();
        let mut fp_r = TiffFile::open_with_options(
            crate::MemIo::read_only(fp_raw),
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(1500),
                ..OpenOptions::default()
            },
            crate::IfdReadOptions::default(),
        )
        .unwrap();
        assert!(fp_r.read_encoded_strip(0, &mut [0u8; 2048]).is_err());
        assert!(
            fp_r.read_from_user_buffer(0, &[0u8; 32], &mut [0u8; 2048])
                .is_err()
        );

        let mut raw_w = TiffFile::create(
            crate::MemIo::new(),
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
        let raw_1200 = raw_w.close().unwrap().into_vec();
        let mut raw_r_1100 = TiffFile::open_with_options(
            crate::MemIo::read_only(raw_1200.clone()),
            "rm",
            OpenOptions {
                max_cumulated_mem_alloc: Some(1100),
                ..OpenOptions::default()
            },
            crate::IfdReadOptions::default(),
        )
        .unwrap();
        // Direct read fast path (PERF-S1T12-W3-001) skips raw_buf allocation for NONE+MSB2LSB+no-swab:
        assert_eq!(
            raw_r_1100.read_encoded_strip(0, &mut [0u8; 1024]).unwrap(),
            1024
        );
        assert_eq!(raw_r_1100.state.raw_buf.capacity(), 0);
        // Partial/prefix strip read still allocates temp_out + raw_buf -> hits cumulative cap:
        assert!(raw_r_1100.read_encoded_strip(0, &mut [0u8; 16]).is_err());
        let mut raw_r_950 = TiffFile::open_with_options(
            crate::MemIo::read_only(raw_1200),
            "rm",
            OpenOptions {
                max_cumulated_mem_alloc: Some(950),
                ..OpenOptions::default()
            },
            crate::IfdReadOptions::default(),
        )
        .unwrap();
        assert!(raw_r_950.read_encoded_strip(0, &mut [0u8; 16]).is_err());
    }

    #[test]
    fn raster_io_ccitt_eofb_jpeg_subsampling_unset_partial_and_fallback() {
        // 1. find_ccitt_rtc_cut_bit across Msb2Lsb, Lsb2Msb, short <11, non-EOFB, single/double EOL, 2D Fax3.
        assert!(find_ccitt_rtc_cut_bit(&[0x01], FillOrder::Msb2Lsb, false, false).is_none());
        assert!(find_ccitt_rtc_cut_bit(&[0xFF, 0xFF], FillOrder::Msb2Lsb, false, false).is_none());
        assert!(find_ccitt_rtc_cut_bit(&[0x00, 0x10], FillOrder::Msb2Lsb, false, false).is_some());
        // Lsb2Msb byte 0 = 0x00 (bits 0..7=0), byte 1 = 0x08 (bits 8..10=0, bit 11=1, bit 12..15=0 -> p2=11, eofb_start=0)
        assert!(find_ccitt_rtc_cut_bit(&[0x00, 0x08], FillOrder::Lsb2Msb, false, false).is_some());
        // Non-byte-aligned eofb_start (rem != 0) for both Msb2Lsb and Lsb2Msb
        assert_eq!(
            find_ccitt_rtc_cut_bit(&[0xFF, 0xE0, 0x01], FillOrder::Msb2Lsb, false, false),
            Some(12)
        );
        // Lsb2Msb: byte 0 = 0x0F (bits 0..3 = 1, bits 4..7 = 0), byte 1 = 0x00, byte 2 = 0x01 (bit 16 = 1 -> eofb_start = 5)
        assert_eq!(
            find_ccitt_rtc_cut_bit(&[0x0F, 0x00, 0x01], FillOrder::Lsb2Msb, false, false),
            Some(5)
        );
        // Fax3 NORTC (0 trailing EOLs) returns total_bits, while Fax3 2D strips 6 * (EOL+1):
        assert_eq!(
            find_ccitt_rtc_cut_bit(&[0xFF, 0xFF], FillOrder::Msb2Lsb, true, false),
            Some(16)
        );
        assert!(find_ccitt_rtc_cut_bit(&[0x00, 0x18], FillOrder::Msb2Lsb, true, true).is_some());

        // 2. inspect_jpeg_ycbcr_subsampling mismatch updates layout from SOF [2, 1] vs default [2, 2].
        let mut jpg = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        jpg.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        jpg.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        jpg.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        jpg.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        jpg.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
        jpg.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::JPEG]),
        )
        .unwrap();
        jpg.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 1]))
            .unwrap();
        jpg.set_codec_option(
            tag_ids::YCBCRSUBSAMPLING,
            CodecOptionValue::Bytes(vec![2, 1]),
        )
        .unwrap();
        jpg.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        jpg.set_codec_option(
            tag_ids::JPEGCOLORMODE,
            CodecOptionValue::I32(crate::codecs::jpeg::JPEGCOLORMODE_RGB),
        )
        .unwrap();
        jpg.write_encoded_strip(0, &vec![128u8; 16 * 8 * 3])
            .unwrap();
        let raw_jpg = jpg.close().unwrap().into_vec();
        // Verify inspect_jpeg_ycbcr_subsampling updates mismatched layout [4, 4] from JPEG SOF:
        let mut rd_jpg = TiffFile::open(crate::MemIo::read_only(raw_jpg), "r").unwrap();
        rd_jpg.state.layout.ycbcr_subsampling = [4, 4];
        rd_jpg.inspect_jpeg_ycbcr_subsampling();
        assert_ne!(rd_jpg.state.layout.ycbcr_subsampling, [4, 4]);

        // Also exercise tile-vs-strip RasterSource mismatch & write swab-only path (16-bit BigEndian NONE).
        assert!(rd_jpg.read_decoded_tile_into(0, &mut Vec::new()).is_err());

        let mut be16 = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        be16.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        be16.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        be16.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        be16.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        be16.write_encoded_strip(0, &[1u8; 8]).unwrap();
        // unset_field restores value when layout fails after writing_started=false? Test before writing:
        let mut u = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        u.set_field(tag_ids::IMAGEDESCRIPTION, TagValue::Ascii("hi".into()))
            .unwrap();
        assert!(u.unset_field(tag_ids::IMAGEDESCRIPTION));
        assert!(be16.close().is_ok());

        // 3D tiled partial read + expected_strile_uncompressed_bytes with 2-slice tile & Legacy 1-slice payload.
        let mut d3 = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        d3.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
            .unwrap();
        d3.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
            .unwrap();
        d3.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        d3.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        d3.write_raw_tile(0, &[7u8; 256]).unwrap();
        let d3_bytes = d3.close().unwrap().into_vec();
        let mut rd3 = TiffFile::open(crate::MemIo::read_only(d3_bytes), "r").unwrap();
        let mut short_out = [0u8; 128];
        assert_eq!(rd3.read_encoded_tile(0, &mut short_out).unwrap(), 128);
        assert_eq!(short_out[0], 7);

        // Tracked encode budget failure L3141-3192.
        let mut oom_w = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(128),
                max_cumulated_mem_alloc: Some(128),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        oom_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
            .unwrap();
        oom_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        oom_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        oom_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        assert!(oom_w.write_encoded_strip(0, &[0u8; 256]).is_err());
    }

    #[test]
    fn r2_remediation_mmap_deferred_scanline_unset_budget_and_3d_fax4() {
        use crate::io::FaultyIo;

        // 1. 'm' disables mmap, 'rD' defers strile load until explicit/write materialization,
        //    and read_strile_entry_or_deferred serves strile queries while deferred.
        let mut w = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        w.write_encoded_strip(0, &[10, 11, 12, 13]).unwrap();
        w.write_encoded_strip(1, &[20, 21, 22, 23]).unwrap();
        let bytes = w.close().unwrap().into_vec();

        let mut rd = TiffFile::open(
            FaultyIo::new(crate::MemIo::read_only(bytes.clone())).with_mapped_slice_enabled(true),
            "rDm",
        )
        .unwrap();
        assert!(rd.mode().disable_mmap);
        assert!(rd.io().inner().mapped_slice(0, 4).is_none());
        assert!(rd.io().mapped_slice(0, 4).is_none());
        let mut scratch_io = FaultyIo::new(crate::MemIo::new()).with_mapped_slice_enabled(true);
        scratch_io.write_at(0, &[1, 2, 3, 4]).unwrap();
        scratch_io.truncate(2).unwrap();
        scratch_io.flush().unwrap();
        assert_eq!(scratch_io.mapped_slice(0, 2), Some(&[1, 2][..]));
        assert!(rd.state.layout.arrays.is_deferred());
        assert_eq!(rd.number_of_striles().unwrap(), 2);
        assert!(rd.strile_offset(1).unwrap() > 0);
        assert_eq!(rd.strile_byte_count(1).unwrap(), 4);
        assert_eq!(rd.raw_strip_size(0).unwrap(), 4);
        assert!(!rd.strile_offset_with_err(0).1);
        assert!(!rd.strile_byte_count_with_err(1).1);
        assert!(rd.strile_offset_with_err(9).1);
        assert!(rd.strile_byte_count_with_err(9).1);
        let mut strip_out = [0u8; 4];
        assert_eq!(rd.read_encoded_strip(1, &mut strip_out).unwrap(), 4);
        assert_eq!(strip_out, [20, 21, 22, 23]);
        assert!(rd.state.layout.arrays.is_deferred());

        // Write checkpoint materializes deferred striles cleanly.
        let mut rwd = TiffFile::open(crate::MemIo::from_vec(bytes.clone()), "r+D").unwrap();
        assert!(rwd.state.layout.arrays.is_deferred());
        rwd.write_check(false).unwrap();
        assert!(!rwd.state.layout.arrays.is_deferred());
        rwd.checkpoint_directory().unwrap();

        let rd_mat = TiffFile::open(
            FaultyIo::new(crate::MemIo::read_only(bytes.clone())).with_mapped_slice_enabled(true),
            "r",
        )
        .unwrap();
        assert!(!rd_mat.state.layout.arrays.is_deferred());
        assert!(rd_mat.strile_offset(0).unwrap() > 0);
        assert_eq!(rd_mat.strile_byte_count(0).unwrap(), 4);
        assert!(!rd_mat.strile_offset_with_err(0).1);
        assert!(!rd_mat.strile_byte_count_with_err(0).1);
        assert!(rd_mat.strile_offset(9).is_err());
        assert!(rd_mat.strile_byte_count(9).is_err());
        assert!(rd_mat.strile_offset_with_err(9).1);
        assert!(rd_mat.strile_byte_count_with_err(9).1);

        // 2. write_scanline OOM resets buf_state = Empty before clearing strip_buf, and
        //    deferred_strile_mode blocks auto_grow_image_length.
        let mut s2_w = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        s2_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
            .unwrap();
        s2_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![5]))
            .unwrap();
        s2_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        s2_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        s2_w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        s2_w.write_encoded_strip(0, &[0x11u8; 1024]).unwrap();
        s2_w.write_encoded_strip(1, &[0x22u8; 256]).unwrap();
        let s2_bytes = s2_w.close().unwrap().into_vec();
        let mut rw = TiffFile::open_with_options(
            crate::MemIo::from_vec(s2_bytes),
            "r+",
            OpenOptions {
                max_single_mem_alloc: Some(768),
                ..OpenOptions::default()
            },
            crate::IfdReadOptions::default(),
        )
        .unwrap();
        let mut row_256 = [0u8; 256];
        assert_eq!(rw.read_scanline(&mut row_256, 4, 0).unwrap(), 256);
        assert!(rw.write_scanline(&row_256, 0, 0).is_err());
        assert_eq!(rw.read_scanline(&mut row_256, 4, 0).unwrap(), 256);
        assert_eq!(row_256[0], 0x22);

        let mut def_w = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        def_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        def_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        def_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        def_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        def_w
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        def_w.defer_strile_array_writing().unwrap();
        def_w.checkpoint_directory().unwrap();
        assert!(def_w.write_scanline(&[1, 2, 3, 4], 2, 0).is_err());

        // 3. Budget checks on enc_scratch + read_scanline cumulative reservation + unset_field rollback.
        let mut enc_cap = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(1024),
                max_cumulated_mem_alloc: Some(1024),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        enc_cap
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![100_000]))
            .unwrap();
        enc_cap
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        enc_cap
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        enc_cap
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        enc_cap
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        assert!(enc_cap.write_encoded_strip(0, &vec![0u8; 100_000]).is_err());

        // unset_field rollback when TileLength removed while TileWidth present.
        let mut tiled = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tiled
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        assert!(!tiled.unset_field(tag_ids::TILELENGTH));
        assert!(tiled.get_field(tag_ids::TILELENGTH).is_some());
        assert!(
            <TiffFile<crate::MemIo> as RasterSource>::read_decoded_strip(&mut tiled, 0).is_err()
        );

        // 4. swab_tiff_samples matches c_post_decode_swab_elem_bytes, and read_raw_strile_bytes clamps prefix.
        let mut c32 = [0x01u8, 0x02, 0x03, 0x04];
        swab_tiff_samples(&mut c32, 32, SampleFormat::ComplexIeeeFp, SimdLevel::Scalar);
        assert_eq!(c32, [0x04, 0x03, 0x02, 0x01]);
        let mut c48 = [1u8, 2, 3, 4, 5, 6];
        swab_tiff_samples(&mut c48, 48, SampleFormat::ComplexIeeeFp, SimdLevel::Scalar);
        assert_eq!(c48, [1, 2, 3, 4, 5, 6]);

        let mut short_raw = TiffFile::open(crate::MemIo::read_only(bytes), "r").unwrap();
        let mut prefix_raw = [0u8; 2];
        assert_eq!(short_raw.read_raw_strip(0, &mut prefix_raw).unwrap(), 2);
        assert_eq!(prefix_raw, [10, 11]);
        assert!(
            short_raw
                .get_field_defaulted_budgeted(tag_ids::COMPRESSION)
                .unwrap()
                .is_some()
        );

        // 5. SGILog 16BIT rgba_image_ok & InkSet=2 check.
        let mut sgi = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        sgi.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        sgi.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        sgi.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        sgi.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        sgi.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![2]))
            .unwrap();
        sgi.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::LogLuv as u16]),
        )
        .unwrap();
        sgi.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::SGILOG]),
        )
        .unwrap();
        sgi.set_field(tag_ids::SGILOGDATAFMT, TagValue::SLongs(vec![1]))
            .unwrap();
        assert!(sgi.rgba_image_ok().is_ok());

        let mut ink2 = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ink2.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        ink2.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        ink2.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ink2.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        ink2.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Separated as u16]),
        )
        .unwrap();
        ink2.set_field(tag_ids::INKSET, TagValue::Shorts(vec![2]))
            .unwrap();
        assert!(ink2.rgba_image_ok().is_err());

        // 6. CCITT_FAX4 1-Z-slice tile encoded into TileDepth=2 returns Ok(32), while real
        //    2-Z-slice all-white tile returns Ok(64).
        let mut fax1 = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fax1.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax1.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax1.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![4]))
            .unwrap();
        fax1.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax1.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax1.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![1]))
            .unwrap();
        fax1.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        fax1.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        fax1.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX4]),
        )
        .unwrap();
        fax1.write_encoded_tile(0, &[0u8; 32]).unwrap();
        let fax1_raw = fax1.read_raw_tile(0, &mut [0u8; 64]).unwrap();
        let mut raw_1slice = vec![0u8; 64];
        let raw_len = fax1.read_raw_tile(0, &mut raw_1slice).unwrap();
        assert_eq!(fax1_raw, raw_len);
        raw_1slice.truncate(raw_len);

        let mut fax2 = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fax2.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax2.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax2.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![4]))
            .unwrap();
        fax2.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax2.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        fax2.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
            .unwrap();
        fax2.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        fax2.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        fax2.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX4]),
        )
        .unwrap();
        fax2.write_raw_tile(0, &raw_1slice).unwrap();
        fax2.write_encoded_tile(1, &[0u8; 64]).unwrap();
        let mut tile0_out = vec![0xFFu8; 64];
        assert_eq!(fax2.read_encoded_tile(0, &mut tile0_out).unwrap(), 32);
        let mut tile1_out = vec![0xFFu8; 64];
        assert_eq!(fax2.read_encoded_tile(1, &mut tile1_out).unwrap(), 64);

        // 7. read_directory returns Ok(false) on invalid IFD1 (RowsPerStrip=0), while set_directory returns Err.
        let mut d0 = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        d0.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        d0.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        d0.write_encoded_strip(0, &[0u8; 8]).unwrap();
        d0.write_directory().unwrap();
        d0.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        d0.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        d0.write_encoded_strip(0, &[0u8; 8]).unwrap();
        // Force invalid tag 278 = 0 in IFD1 via raw IfdFile on reopen, or corrupt bytes.
        let mut raw_two = d0.close().unwrap().into_vec();
        // Point IFD1's next_ifd to self to trigger CycleDetected on read_directory after IFD1.
        let mut tf_two = TiffFile::open(crate::MemIo::read_only(raw_two.clone()), "r").unwrap();
        assert!(tf_two.read_directory().unwrap());
        let ifd1_off = usize::try_from(tf_two.current_dir_offset()).unwrap();
        let n_entries = usize::from(u16::from_le_bytes([
            raw_two[ifd1_off],
            raw_two[ifd1_off + 1],
        ]));
        let next_off = ifd1_off + 2 + n_entries * 12;
        raw_two[next_off..next_off + 4]
            .copy_from_slice(&u32::try_from(ifd1_off).unwrap().to_le_bytes());
        let strict_opts = crate::IfdReadOptions {
            ignore_invalid_entries: false,
            ..crate::IfdReadOptions::default()
        };
        let mut cyc = TiffFile::open_with_options(
            crate::MemIo::read_only(raw_two.clone()),
            "r",
            OpenOptions::default(),
            strict_opts.clone(),
        )
        .unwrap();
        assert!(cyc.read_directory().unwrap());
        assert!(!cyc.read_directory().unwrap());
        let mut cyc2 = TiffFile::open_with_options(
            crate::MemIo::read_only(raw_two),
            "r",
            OpenOptions::default(),
            strict_opts,
        )
        .unwrap();
        assert!(cyc2.set_directory(2).is_err());

        // 8. TileDepth=1_114_112 with ImageDepth=1 does not multi-GB allocate.
        let mut td_w = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        td_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        td_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        td_w.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![1]))
            .unwrap();
        td_w.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        td_w.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        td_w.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![1_114_112]))
            .unwrap();
        td_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        td_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![24]))
            .unwrap();
        td_w.write_encoded_tile(0, &[5u8; 6144]).unwrap();
        assert_eq!(td_w.tile_size64().unwrap(), 6144);

        // 9. Explicit get_field_defaulted_budgeted (L574), compression re-set flush (L322,334),
        //    SGI LogLuv scanline_size64 via codec_user_row_bytes (L1195), deferred raw_strip_size OOB/0 (L1277-1285),
        //    and max_compression_ratio scratch guard (L2134-2139).
        assert!(
            td_w.get_field_defaulted_budgeted(tag_ids::IMAGEWIDTH)
                .unwrap()
                .is_some()
        );

        let mut rw_same = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        rw_same
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        rw_same
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        rw_same
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        rw_same
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        rw_same
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        let _ = rw_same.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        );
        rw_same.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
        let _ = rw_same.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        );
        rw_same.register_codec(compression::NONE, "tmp_none", || {
            Box::new(crate::codecs::DumpModeCodec::new())
        });
        rw_same.register_raster_codec(compression::NONE, "tmp_r_none", || {
            Box::new(crate::codec_bridge::BasicCodecAdapter::new(Box::new(
                crate::codecs::DumpModeCodec::new(),
            )))
        });
        let _ = rw_same.scanline_size64();
        let mut rw_opt = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        let _ = rw_opt.set_codec_option(tag_ids::JPEGQUALITY, CodecOptionValue::I32(80));
        let _ = rw_opt.unset_field(tag_ids::JPEGQUALITY);

        // SGI LogLuv user_row_bytes scanline_size64 (L1195) & tile_depth == 0 check (L1222-1224).
        let mut sgi_u = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        sgi_u
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        sgi_u
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        sgi_u
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        sgi_u
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        sgi_u
            .set_field(
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![SampleFormat::Int as u16]),
            )
            .unwrap();
        sgi_u
            .set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::LogLuv as u16]),
            )
            .unwrap();
        sgi_u
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::SGILOG]),
            )
            .unwrap();
        sgi_u
            .set_field(tag_ids::SGILOGDATAFMT, TagValue::SLongs(vec![1]))
            .unwrap();
        assert!(sgi_u.scanline_size64().unwrap() > 0);
        sgi_u.state.layout.tile_depth = 0;
        let _ = sgi_u.vtile_size64(1);

        // 6-strip deferred raw_strip_size OOB & 0-byte-count paths (L1277-1285).
        let mut s6 = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        s6.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        s6.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![6]))
            .unwrap();
        s6.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        s6.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        s6.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        for st in 0..6u8 {
            s6.write_encoded_strip(u32::from(st), &[st; 4]).unwrap();
        }
        let mut s6_bytes = s6.close().unwrap().into_vec();
        let s6_def = TiffFile::open(crate::MemIo::read_only(s6_bytes.clone()), "rD").unwrap();
        assert!(s6_def.raw_strip_size(99).is_err());
        // Zero out Strip 1's byte count in out-of-line StripByteCounts table and reopen "rD".
        let ifd_off = usize::try_from(s6_def.current_dir_offset()).unwrap();
        let n_ent = usize::from(u16::from_le_bytes([
            s6_bytes[ifd_off],
            s6_bytes[ifd_off + 1],
        ]));
        let mut s6_bc_off = None;
        for idx in 0..n_ent {
            let off = ifd_off + 2 + idx * 12;
            if u16::from_le_bytes([s6_bytes[off], s6_bytes[off + 1]]) == 279 {
                s6_bc_off = Some(
                    u32::from_le_bytes(s6_bytes[off + 8..off + 12].try_into().unwrap()) as usize,
                );
                break;
            }
        }
        let s6_bc_off = s6_bc_off.unwrap();
        s6_bytes[s6_bc_off + 4..s6_bc_off + 8].copy_from_slice(&0u32.to_le_bytes());
        let s6_zero = TiffFile::open(crate::MemIo::read_only(s6_bytes), "rD").unwrap();
        assert!(s6_zero.raw_strip_size(1).is_err());

        // PackBits large-expansion scratch guard (temp_len > in_buf.len * 1024, L2134-2139).
        let mut pb_w = TiffFile::create(
            crate::MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        pb_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
            .unwrap();
        pb_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![50]))
            .unwrap();
        pb_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        pb_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        pb_w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![50]))
            .unwrap();
        pb_w.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::PACKBITS]),
        )
        .unwrap();
        pb_w.write_raw_strip(0, &[0x80u8]).unwrap(); // 1-byte compressed PackBits NOP for 51200-byte strip
        let pb_bytes = pb_w.close().unwrap().into_vec();
        let mut pb_r = TiffFile::open_with_options(
            crate::MemIo::read_only(pb_bytes),
            "r",
            OpenOptions {
                max_single_mem_alloc: Some(1 << 20),
                ..OpenOptions::default()
            },
            crate::IfdReadOptions::default(),
        )
        .unwrap();
        let _ = pb_r.read_encoded_strip(0, &mut vec![0u8; 51200]);
    }

    #[test]
    fn w3a_read_directory_rollback_on_ifd1_error() {
        use crate::ifd::TagValue as IfdTagValue;
        use crate::io::MemIo;

        // Build a 2-directory TIFF where IFD0 is valid and IFD1 has invalid RowsPerStrip=0.
        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        tf.write_encoded_strip(0, &[10, 20, 30, 40, 50, 60, 70, 80])
            .unwrap();
        tf.write_directory().unwrap();

        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        tf.write_encoded_strip(0, &[1u8; 8]).unwrap();
        let bytes = tf.close().unwrap().into_vec();

        // Corrupt IFD1's RowsPerStrip to 0 cleanly via IfdFile so reload_active_directory fails.
        let mut ifd_w = IfdFile::open(
            MemIo::from_vec(bytes.clone()),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert!(ifd_w.next_directory().unwrap());
        ifd_w
            .set_tag(
                u16::try_from(tag_ids::ROWSPERSTRIP).unwrap(),
                IfdTagValue::Long(vec![0]),
            )
            .unwrap();
        let _ = ifd_w.rewrite_directory().unwrap();
        let bad_ifd1_bytes = ifd_w.into_io().into_vec();

        let mut rd = TiffFile::open(MemIo::read_only(bad_ifd1_bytes), "r").unwrap();
        assert_eq!(rd.current_directory(), Some(0));
        assert!(!rd.read_directory().unwrap());
        assert_eq!(rd.current_directory(), Some(0));
        assert_eq!(rd.state.layout.image_width, 4);
        assert_eq!(rd.state.layout.image_length, 2);
        let mut row0 = [0u8; 4];
        assert_eq!(rd.read_scanline(&mut row0, 0, 0).unwrap(), 4);
        assert_eq!(row0, [10, 20, 30, 40]);

        // Also verify AllocationLimitExceeded during IFD1 reload rolls back to IFD0 cleanly.
        let mut ifd2 = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ifd2.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        ifd2.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        ifd2.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ifd2.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        ifd2.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        ifd2.write_encoded_strip(0, &[10, 20, 30, 40, 50, 60, 70, 80])
            .unwrap();
        ifd2.write_directory().unwrap();
        ifd2.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        ifd2.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![400]))
            .unwrap();
        ifd2.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ifd2.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        ifd2.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        for s in 0..400u32 {
            ifd2.write_encoded_strip(s, &[u8::try_from(s & 0xFF).unwrap(); 4])
                .unwrap();
        }
        let multi_bytes = ifd2.close().unwrap().into_vec();
        let mut capped = TiffFile::open_with_options(
            MemIo::read_only(multi_bytes),
            "r",
            OpenOptions {
                max_single_mem_alloc: Some(2048),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(capped.current_directory(), Some(0));
        assert_eq!(err_kind(capped.read_directory()), "AllocationLimitExceeded");
        assert_eq!(capped.current_directory(), Some(0));
        assert_eq!(capped.state.layout.image_length, 2);
        let mut row1 = [0u8; 4];
        assert_eq!(capped.read_scanline(&mut row1, 1, 0).unwrap(), 4);
        assert_eq!(row1, [50, 60, 70, 80]);
    }

    #[test]
    fn w3a_deferred_rd_get_field_has_field_print_and_defaulted_budget() {
        use crate::io::MemIo;

        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![600]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        for s in 0..600u16 {
            tf.write_encoded_strip(u32::from(s), &[u8::try_from(s & 0xFF).unwrap(); 8])
                .unwrap();
        }
        let bytes = tf.close().unwrap().into_vec();

        let rd = TiffFile::open(MemIo::read_only(bytes.clone()), "rD").unwrap();
        assert!(rd.state.layout.arrays.is_deferred());
        assert!(rd.has_field(tag_ids::STRIPOFFSETS));
        assert!(rd.has_field(tag_ids::STRIPBYTECOUNTS));
        assert!(!rd.has_field(tag_ids::TILEOFFSETS));
        assert_eq!(
            rd.get_field(tag_ids::STRIPOFFSETS).unwrap().element_count(),
            600
        );
        assert_eq!(
            rd.get_field(tag_ids::STRIPBYTECOUNTS)
                .unwrap()
                .element_count(),
            600
        );
        let mut printed = String::new();
        rd.print_directory(&mut printed, PrintFlags::STRIPS)
            .unwrap();
        assert!(printed.contains("600 Strips:"));

        // SAFE-S1T10-W3-004: get_field_defaulted honors tracker budget on TransferFunction
        // and deferred STRIPOFFSETS read honors max_single_mem_alloc (600 * 4 = 2400 > 2048).
        let rd_cap = TiffFile::open_with_options(
            MemIo::read_only(bytes),
            "rD",
            OpenOptions {
                max_single_mem_alloc: Some(2048),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        assert!(rd_cap.get_field(tag_ids::STRIPOFFSETS).is_none());
        assert!(
            rd_cap
                .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
                .is_none()
        );
        assert_eq!(
            err_kind(rd_cap.get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION)),
            "AllocationLimitExceeded"
        );
    }

    #[test]
    fn w3a_set_field_rollback_unset_field_and_merge_field_info() {
        use crate::io::MemIo;

        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert_eq!(tf.merge_field_info(&[]), 0);
        let custom = [FieldInfo::custom(
            65123,
            "W3ACustom",
            crate::tags::TiffDataType::Long,
            crate::tags::FieldCount::Fixed(1),
            crate::tags::FieldCount::Fixed(1),
            true,
            crate::tags::SetGetType::C0Uint32,
            false,
        )];
        assert_eq!(tf.merge_field_info(&custom), 1);
        assert_eq!(tf.merge_field_info(&custom), 0);

        // S1-T14-CONF-W3A-001: Tag validation error does not mutate layout or dirty flag.
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        tf.state.tags_dirty = false;
        assert!(
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8, 8, 8]))
                .is_err()
        );
        assert_eq!(tf.state.layout.bits_per_sample, 1);
        assert_eq!(tf.rgba_header().bits_per_sample, 1);
        assert!(!tf.state.tags_dirty);

        // Codec set_option error rolls back TagStore & leaves layout/rgba clean.
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX3]),
        )
        .unwrap();
        tf.register_raster_codec(compression::CCITT_FAX3, "reject_g3", || {
            Box::new(MockRasterCodec::reject_g3())
        });
        tf.set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![0]))
            .unwrap();
        tf.state.tags_dirty = false;
        assert!(
            tf.set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![4]))
                .is_err()
        );
        assert_eq!(
            tf.get_field(tag_ids::GROUP3OPTIONS).unwrap().first_u64(),
            Some(0)
        );
        assert!(!tf.state.tags_dirty);

        // Reset to NONE and test writing_started type-mismatch check + unset_field ok_to_change.
        tf.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        tf.set_field(tag_ids::SUBFILETYPE, TagValue::Longs(vec![0]))
            .unwrap();
        tf.write_scanline(&[1, 2, 3, 4, 5, 6, 7, 8], 0, 0).unwrap();

        assert!(
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Shorts(vec![16]))
                .is_err()
        );
        assert!(!tf.unset_field(tag_ids::IMAGEWIDTH));
        assert!(tf.unset_field(tag_ids::SUBFILETYPE));
        assert!(!tf.has_field(tag_ids::SUBFILETYPE));
    }

    #[test]
    fn w3a_persistent_budgets_autogrow_oom_and_scanline_cache_direct_read() {
        use crate::io::MemIo;

        // SAFE-S1T14-W3-004: write_scanline auto-grow OOM keeps layout & tags consistent.
        let mut ag = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(256),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        ag.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
            .unwrap();
        ag.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ag.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        ag.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        ag.write_scanline(&[0xAAu8; 32], 0, 0).unwrap();
        let res = ag.write_scanline(&[0xBBu8; 32], 50, 0);
        assert!(res.is_err());
        assert_eq!(ag.state.layout.image_length, 1);
        assert_eq!(
            ag.get_field(tag_ids::IMAGELENGTH).unwrap().first_u64(),
            Some(1)
        );
        assert_eq!(
            ag.state.committed_strips.len(),
            ag.state.layout.arrays.len()
        );

        // SAFE-S1T14-W3-001: non-NONE encode OOM shrinks/releases enc_scratch.
        let mut enc_oom = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(64),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        enc_oom
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
            .unwrap();
        enc_oom
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        enc_oom
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        enc_oom
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        enc_oom
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
            )
            .unwrap();
        assert_eq!(
            err_kind(enc_oom.write_encoded_strip(0, &[0x5Au8; 1024])),
            "AllocationLimitExceeded"
        );
        assert_eq!(enc_oom.state.enc_scratch.capacity(), 0);
        assert_eq!(enc_oom.state.enc_scratch_res.bytes(), 0);

        // PERF-S1T14-W3-001 + PERF-S1T12-W3-001: ScanlineCache + direct read skips raw_buf.
        let mut w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for r in 0..8u8 {
            w.write_scanline(&[r; 8], u32::from(r), 0).unwrap();
        }
        let bytes = w.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let mut row = [0u8; 8];
        for idx in 0..8u8 {
            assert_eq!(r.read_scanline(&mut row, u32::from(idx), 0).unwrap(), 8);
            assert_eq!(row, [idx; 8]);
        }
        assert!(r.state.scanline_cache.valid);
        assert_eq!(r.state.raw_buf.capacity(), 0);
        assert!(r.cached_io_len.is_some());
    }

    #[test]
    fn w3a_fax3_3d_tile_fallback_and_budget() {
        use crate::codecs::ccitt::CcittEncoder;
        use crate::io::MemIo;

        let slice_pixels = vec![0xAAu8; 32]; // 16px wide (=2 B/row) * 16 rows
        for (g3_opts, fax_mode) in [
            (Group3Options::NONE, FaxMode::CLASSIC),
            (Group3Options::NONE, FaxMode::NORTC),
            (Group3Options::ENCODING_2D, FaxMode::CLASSIC),
            (Group3Options::ENCODING_2D, FaxMode::NORTC),
        ] {
            let mut enc_opts = CcittOptions::new(CcittScheme::Fax3, 16, 16);
            enc_opts.group3_options = g3_opts;
            enc_opts.fax_mode = fax_mode;
            let payload = CcittEncoder::new(enc_opts).encode(&slice_pixels).unwrap();

            let mut w = TiffFile::create(
                MemIo::new(),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            w.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
                .unwrap();
            w.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
                .unwrap();
            w.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
                .unwrap();
            w.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
                .unwrap();
            w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
                .unwrap();
            w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            w.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX3]),
            )
            .unwrap();
            w.set_field(
                tag_ids::GROUP3OPTIONS,
                TagValue::Longs(vec![g3_opts.bits()]),
            )
            .unwrap();
            w.write_raw_tile(0, &payload).unwrap();
            let raw = w.close().unwrap().into_vec();

            let mut r = TiffFile::open(MemIo::read_only(raw.clone()), "r").unwrap();
            let _ = r.set_codec_option(tag_ids::FAXMODE, CodecOptionValue::U32(fax_mode.bits()));
            let mut out = vec![0u8; 64];
            let got = r.read_encoded_tile(0, &mut out).unwrap();
            assert_eq!(got, 32);
            assert_eq!(&out[..32], &slice_pixels[..]);

            // Tight cumulated cap forces AllocationLimitExceeded inside decode_with_slice_fallback probe.
            let mut r_oom = TiffFile::open_with_options(
                MemIo::read_only(raw),
                "r",
                OpenOptions {
                    max_single_mem_alloc: Some(4096),
                    max_cumulated_mem_alloc: Some(2500),
                    ..OpenOptions::default()
                },
                IfdReadOptions::default(),
            )
            .unwrap();
            let _ =
                r_oom.set_codec_option(tag_ids::FAXMODE, CodecOptionValue::U32(fax_mode.bits()));
            // Increase tile size or call decode_with_slice_fallback directly with a 16B cap
            // to ensure AllocationLimitExceeded propagates rather than falling through.
            let mut tight_params =
                CodecParams::for_tile(compression::CCITT_FAX3, 16, 16, 1, 1).unwrap();
            tight_params.row_bytes = 2;
            tight_params.open_options = OpenOptions {
                max_single_mem_alloc: Some(48),
                ..OpenOptions::default()
            };
            let mut codec_probe = r_oom
                .codec_registry
                .create_codec(compression::CCITT_FAX3)
                .unwrap();
            let _ = codec_probe.set_option(
                tag_ids::GROUP3OPTIONS,
                &CodecOptionValue::U32(g3_opts.bits()),
            );
            let _ =
                codec_probe.set_option(tag_ids::FAXMODE, &CodecOptionValue::U32(fax_mode.bits()));
            codec_probe.setup_decode(&tight_params).unwrap();
            let mut probe_out = [0u8; 64];
            assert_eq!(
                err_kind(decode_with_slice_fallback(
                    codec_probe.as_mut(),
                    &tight_params,
                    &payload,
                    &mut probe_out,
                    Some(32),
                )),
                "AllocationLimitExceeded"
            );
        }
    }

    #[test]
    fn w3a_tiled_scanline_sizes_omitted_530_and_rgba_ok_guard() {
        use crate::io::MemIo;

        // S1-T18-CONF-W3A-001: Tiled PixarLog scanline_size* uses image_width while tile_row_size uses tile_width.
        let mut pxl = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        pxl.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![10]))
            .unwrap();
        pxl.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        pxl.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        pxl.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        pxl.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        pxl.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        pxl.set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
        pxl.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::PIXARLOG]),
        )
        .unwrap();
        assert_eq!(pxl.scanline_size64().unwrap(), 10);
        assert_eq!(pxl.scanline_size().unwrap(), 10);
        assert_eq!(pxl.raster_scanline_size64().unwrap(), 30);
        assert_eq!(pxl.raster_scanline_size().unwrap(), 30);
        assert_eq!(pxl.tile_row_size64().unwrap(), 16);

        // S1-T20-CONF-W3A-004: rgba_image_ok ignores tag 530 factors when Photometric != YCbCr.
        let mut rgb = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        rgb.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        rgb.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        rgb.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        rgb.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        rgb.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
        rgb.state.layout.ycbcr_subsampling = [3, 3];
        assert!(rgb.rgba_image_ok().is_ok());

        // S1-T19-CONF-W3A-003: omitted tag 530 synced from SOF0 into get_field_defaulted / OJPEG get_field + is_upsampled.
        let mut jpg = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        jpg.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        jpg.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        jpg.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        jpg.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        jpg.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
        jpg.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::JPEG]),
        )
        .unwrap();
        jpg.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 1]))
            .unwrap();
        jpg.set_codec_option(
            tag_ids::YCBCRSUBSAMPLING,
            CodecOptionValue::Bytes(vec![2, 1]),
        )
        .unwrap();
        jpg.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        jpg.set_codec_option(
            tag_ids::JPEGCOLORMODE,
            CodecOptionValue::I32(crate::codecs::jpeg::JPEGCOLORMODE_RGB),
        )
        .unwrap();
        jpg.write_encoded_strip(0, &vec![128u8; 16 * 8 * 3])
            .unwrap();
        let jpg_bytes = jpg.close().unwrap().into_vec();

        // Remove tag 530 on disk cleanly via IfdFile so tag 530 is omitted in the IFD.
        let mut ifd_edit = IfdFile::open(
            MemIo::from_vec(jpg_bytes),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        let _ = ifd_edit
            .remove_tag(u16::try_from(tag_ids::YCBCRSUBSAMPLING).unwrap())
            .unwrap();
        let _ = ifd_edit.rewrite_directory().unwrap();
        let no_530_bytes = ifd_edit.into_io().into_vec();

        let mut rd = TiffFile::open(MemIo::read_only(no_530_bytes), "r").unwrap();
        assert!(!rd.has_field(tag_ids::YCBCRSUBSAMPLING));
        assert_eq!(
            rd.get_field_defaulted(tag_ids::YCBCRSUBSAMPLING),
            Some(Cow::Owned(TagValue::Shorts(vec![2, 1])))
        );
        assert!(!rd.is_upsampled());
        rd.set_codec_option(
            tag_ids::JPEGCOLORMODE,
            CodecOptionValue::I32(crate::codecs::jpeg::JPEGCOLORMODE_RGB),
        )
        .unwrap();
        assert!(rd.is_upsampled());

        // Simulate OJPEG omitted tag 530: get_field + has_field + get_field_defaulted return [2, 1].
        rd.state.layout.compression = compression::OJPEG;
        assert!(rd.has_field(tag_ids::YCBCRSUBSAMPLING));
        assert_eq!(
            rd.get_field(tag_ids::YCBCRSUBSAMPLING),
            Some(Cow::Owned(TagValue::Shorts(vec![2, 1])))
        );
    }

    #[test]
    fn cov_raster_io_helpers_tags_deferred_and_navigation_gaps() {
        use crate::ifd::TagValue as IfdTagValue;
        use crate::io::MemIo;

        // 1. try_reserve_vec no-op branch, reserve_capacity_owned pre-capacity sync (Ok & Err),
        //    sync_vec_capacity_owned OOM release, strile_tag_value_bytes/entry_u64 Long8s & _,
        //    and set_field_ref_checked InvalidTag.
        let mut pre_vec = vec![1u8; 4];
        try_reserve_vec(&mut pre_vec, 2).unwrap();

        let tracker_arc = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let mut pre_cap: Vec<u8> = Vec::with_capacity(16);
        let mut pre_res = OwnedAllocReservation::zero(Arc::clone(&tracker_arc));
        reserve_capacity_owned(&mut pre_cap, &mut pre_res, 8).unwrap();
        assert_eq!(pre_res.bytes(), 16);

        let tight_arc = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(8),
            ..OpenOptions::default()
        }));
        let mut cap_fail_vec: Vec<u8> = Vec::with_capacity(16);
        let mut cap_fail_res = OwnedAllocReservation::zero(Arc::clone(&tight_arc));
        assert_eq!(
            err_kind(reserve_capacity_owned(
                &mut cap_fail_vec,
                &mut cap_fail_res,
                8
            )),
            "AllocationLimitExceeded"
        );
        let mut sync_fail_vec: Vec<u8> = Vec::with_capacity(32);
        let mut sync_fail_res = OwnedAllocReservation::zero(Arc::clone(&tight_arc));
        assert_eq!(
            err_kind(sync_vec_capacity_owned(
                &mut sync_fail_vec,
                &mut sync_fail_res
            )),
            "AllocationLimitExceeded"
        );
        assert_eq!(sync_fail_vec.capacity(), 0);
        assert_eq!(sync_fail_res.bytes(), 0);

        assert_eq!(strile_tag_value_bytes(&TagValue::Long8s(vec![1, 2])), 16);
        assert_eq!(strile_tag_value_bytes(&TagValue::Shorts(vec![1])), 0);
        assert_eq!(
            strile_tag_entry_u64(&TagValue::Long8s(vec![42]), 0),
            Some(42)
        );
        assert_eq!(strile_tag_entry_u64(&TagValue::Shorts(vec![1]), 0), None);

        let mut ts = TagStore::default();
        let core_reg = FieldRegistry::libtiff_core();
        assert_eq!(
            err_kind(set_field_ref_checked(
                &mut ts,
                &core_reg,
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX3]),
                &tracker_arc
            )),
            "InvalidTag"
        );

        // 2. BigTIFF 'rD' cached strile Long8s & print_directory, missing disk entry & print_directory,
        //    allocated get_field(STRIPOFFSETS) budget failure, set_field unknown-tag budget failure,
        //    and unset_field with non-empty pending_codec_options.
        let mut big = TiffFile::create(
            MemIo::new(),
            ContainerFormat::bigtiff_le(),
            OpenOptions::default(),
        )
        .unwrap();
        big.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        big.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        big.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        big.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        big.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        big.write_encoded_strip(0, &[1, 2, 3, 4]).unwrap();
        big.write_encoded_strip(1, &[5, 6, 7, 8]).unwrap();
        let big_bytes = big.close().unwrap().into_vec();

        let mut big_rd = TiffFile::open(MemIo::read_only(big_bytes), "rD").unwrap();
        assert!(is_borrowed_long8s(
            big_rd.get_field(tag_ids::STRIPOFFSETS).as_ref()
        ));
        assert!(!is_borrowed_long8s(
            big_rd.get_field(tag_ids::TILEOFFSETS).as_ref()
        ));
        let mut big_printed = String::new();
        big_rd
            .print_directory(&mut big_printed, PrintFlags::STRIPS)
            .unwrap();
        assert!(big_printed.contains("2 Strips:"));
        assert!(
            big_rd
                .load_or_build_cached_strile_tag(
                    &big_rd.state.cached_strile_offsets,
                    tag_ids::TILEOFFSETS
                )
                .is_none()
        );
        big_rd.state.layout.is_tiled = true;
        big_rd.state.cached_strile_offsets = OnceLock::new();
        big_rd.state.cached_strile_counts = OnceLock::new();
        let mut no_tiles_printed = String::new();
        big_rd
            .print_directory(&mut no_tiles_printed, PrintFlags::STRIPS)
            .unwrap();
        assert!(!no_tiles_printed.contains("Tiles:"));

        let mut cap_rd = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        cap_rd
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        cap_rd
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![20]))
            .unwrap();
        cap_rd
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        cap_rd
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        cap_rd
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        cap_rd.write_encoded_strip(0, &[1, 2, 3, 4]).unwrap();
        let cap_bytes = cap_rd.close().unwrap().into_vec();
        let mut alloc_rd = TiffFile::open_with_options(
            MemIo::read_only(cap_bytes.clone()),
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(1024),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let used = alloc_rd.tracker().used_bytes();
        let fill = 1024u64.saturating_sub(used).saturating_sub(8);
        let hold = alloc_rd.tracker().try_alloc(fill).unwrap();
        assert!(alloc_rd.get_field(tag_ids::STRIPOFFSETS).is_none());
        drop(hold);
        alloc_rd.state.cached_strile_offsets = OnceLock::new();
        assert!(alloc_rd.get_field(tag_ids::STRIPOFFSETS).is_some());

        let mut set_oom = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(32),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            err_kind(set_oom.set_field(65111, TagValue::Ascii(String::from("bad\0nul")))),
            "InvalidParameter"
        );
        set_oom
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX3]),
            )
            .unwrap();
        set_oom
            .set_codec_option(tag_ids::FAXMODE, CodecOptionValue::U32(1))
            .unwrap();
        set_oom
            .set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![0]))
            .unwrap();
        assert!(set_oom.unset_field(tag_ids::GROUP3OPTIONS));
        assert_eq!(set_oom.state.pending_codec_options.len(), 1);

        // 3. read_directory rollback for SubIFD (prev_dir=None, prev_off>0) and "rh" (prev_off=0).
        let mut two = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        for dir_idx in 0..2u8 {
            if dir_idx > 0 {
                two.write_directory().unwrap();
            }
            two.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            two.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .unwrap();
            two.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            two.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            two.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
                .unwrap();
            two.write_encoded_strip(0, &[dir_idx + 1; 8]).unwrap();
        }
        let two_bytes = two.close().unwrap().into_vec();
        let mut ifd_bad1 = IfdFile::open(
            MemIo::from_vec(two_bytes.clone()),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert!(ifd_bad1.next_directory().unwrap());
        ifd_bad1
            .set_tag(
                u16::try_from(tag_ids::ROWSPERSTRIP).unwrap(),
                IfdTagValue::Long(vec![0]),
            )
            .unwrap();
        assert!(ifd_bad1.rewrite_directory().unwrap() > 0);
        let bad1_bytes = ifd_bad1.into_io().into_vec();

        let mut sub_rd = TiffFile::open(MemIo::read_only(bad1_bytes), "r").unwrap();
        let ifd0_off = sub_rd.current_dir_offset();
        sub_rd.set_sub_directory(ifd0_off).unwrap();
        assert_eq!(sub_rd.current_directory(), None);
        assert!(!sub_rd.read_directory().unwrap());
        assert_eq!(sub_rd.current_dir_offset(), ifd0_off);

        let mut ifd_bad0 = IfdFile::open(
            MemIo::from_vec(two_bytes),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        ifd_bad0
            .set_tag(
                u16::try_from(tag_ids::ROWSPERSTRIP).unwrap(),
                IfdTagValue::Long(vec![0]),
            )
            .unwrap();
        assert!(ifd_bad0.rewrite_directory().unwrap() > 0);
        let bad0_bytes = ifd_bad0.into_io().into_vec();
        let mut rh_rd = TiffFile::open(MemIo::read_only(bad0_bytes), "rh").unwrap();
        assert_eq!(rh_rd.current_directory(), None);
        assert_eq!(rh_rd.current_dir_offset(), 0);
        assert!(!rh_rd.read_directory().unwrap());
        assert_eq!(rh_rd.state.layout.image_width, 0);

        // 4. reload_active_directory_opts & ensure_deferred_striles_loaded_if_needed budgets,
        //    inspect_jpeg_ycbcr_subsampling None codec, expected_strile_uncompressed_bytes overflow,
        //    update_strile_cache_entry fallback, read_rgba_tile_clipped, sync_rgba_header Bytes,
        //    and resolve_rgba_sample_type remaining branches.
        let mut r_plus = TiffFile::open_with_options(
            MemIo::from_vec(cap_bytes.clone()),
            "r+",
            OpenOptions {
                max_cumulated_mem_alloc: Some(2000),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let cur_used = r_plus.tracker().used_bytes();
        // Leave enough for StrileArrays (20 * 16 = 320) + IFD reads, but less than +20 committed_strips.
        let hold_reload = r_plus
            .tracker_arc()
            .try_alloc_owned(2000u64.saturating_sub(cur_used).saturating_sub(330))
            .unwrap();
        assert_eq!(
            err_kind(r_plus.reload_active_directory(FieldDomain::Main)),
            "AllocationLimitExceeded"
        );
        drop(hold_reload);

        // Build a 100-strip image to test "r+D" ensure_deferred_striles_loaded_if_needed OOM paths.
        let mut s100 = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        s100.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        s100.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![100]))
            .unwrap();
        s100.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        s100.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        s100.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        for s in 0..100u32 {
            s100.write_encoded_strip(s, &[u8::try_from(s).unwrap(); 4])
                .unwrap();
        }
        let s100_bytes = s100.close().unwrap().into_vec();

        let mut def_fail_load = TiffFile::open_with_options(
            MemIo::from_vec(s100_bytes.clone()),
            "r+D",
            OpenOptions {
                max_single_mem_alloc: Some(700),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            err_kind(def_fail_load.write_check(false)),
            "AllocationLimitExceeded"
        );

        let mut def_fail_commit = TiffFile::open_with_options(
            MemIo::from_vec(s100_bytes.clone()),
            "r+D",
            OpenOptions {
                max_cumulated_mem_alloc: Some(3200),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let def_used = def_fail_commit.tracker().used_bytes();
        // StrileArrays reserves 100 * 16 = 1600 persistent; committed_strips adds 100.
        let hold_def = def_fail_commit
            .tracker_arc()
            .try_alloc_owned(3200u64.saturating_sub(def_used).saturating_sub(1620))
            .unwrap();
        assert_eq!(
            err_kind(def_fail_commit.write_check(false)),
            "AllocationLimitExceeded"
        );
        drop(hold_def);

        let mut rwd_noop = TiffFile::open(MemIo::from_vec(s100_bytes), "r+D").unwrap();
        rwd_noop.state.committed_strips.resize(100, false);
        rwd_noop.write_check(false).unwrap();

        // PixarLog Contig raster_scanline_size64, SGILOG tile overflow, None codec inspect_jpeg_ycbcr_subsampling,
        // update_strile_cache_entry Shorts fallback, sync_rgba_header Bytes ExtraSamples, read_rgba_tile_clipped,
        // and resolve_rgba_sample_type branches.
        let mut misc = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        misc.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![10]))
            .unwrap();
        misc.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![10]))
            .unwrap();
        misc.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        misc.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        misc.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        misc.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        misc.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
        let mut tile_px = vec![0u8; 16 * 16 * 3];
        for (i, b) in tile_px.iter_mut().enumerate() {
            *b = u8::try_from(i % 251).unwrap();
        }
        misc.write_encoded_tile(0, &tile_px).unwrap();
        let clipped = misc
            .read_rgba_tile_clipped(0, 0, Orientation::TopLeft, true)
            .unwrap();
        assert_eq!(clipped.width, 10);
        assert_eq!(clipped.height, 10);

        misc.state.cached_strile_offsets = OnceLock::from(CachedStrileTag {
            value: TagValue::Shorts(vec![0]),
            _res: OwnedAllocReservation::zero(misc.tracker_arc()),
        });
        misc.state.cached_strile_counts = OnceLock::from(CachedStrileTag {
            value: TagValue::Shorts(vec![0]),
            _res: OwnedAllocReservation::zero(misc.tracker_arc()),
        });
        misc.update_strile_cache_entry(0, 1, 2);

        misc.state.tags = TagStore::new(FieldDomain::Exif);
        misc.state
            .tags
            .set_field(
                Arc::make_mut(&mut misc.registry),
                tag_ids::EXTRASAMPLES,
                TagValue::Bytes(vec![2, 99]),
            )
            .unwrap();
        misc.sync_rgba_header();
        assert_eq!(
            misc.rgba_header().extra_samples,
            vec![ExtraSample::UnassociatedAlpha, ExtraSample::Unspecified]
        );

        let mut pxl_c = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        pxl_c
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![6]))
            .unwrap();
        pxl_c
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        pxl_c
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        pxl_c
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        pxl_c
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PIXARLOG]),
            )
            .unwrap();
        assert_eq!(pxl_c.raster_scanline_size64().unwrap(), 18);
        pxl_c.state.layout.bits_per_sample = 32;
        assert_eq!(
            resolve_rgba_sample_type(&pxl_c.state),
            (32, SampleFormat::IeeeFp)
        );

        pxl_c
            .set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::LogL as u16]),
            )
            .unwrap();
        pxl_c
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        pxl_c
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::SGILOG]),
            )
            .unwrap();
        pxl_c
            .set_field(tag_ids::SGILOGDATAFMT, TagValue::SLongs(vec![2]))
            .unwrap();
        assert_eq!(
            resolve_rgba_sample_type(&pxl_c.state),
            (32, SampleFormat::Uint)
        );
        pxl_c.state.active_codec = None;
        pxl_c.state.layout.bits_per_sample = 32;
        pxl_c.state.sample_format = SampleFormat::Int;
        assert_eq!(
            resolve_rgba_sample_type(&pxl_c.state),
            (32, SampleFormat::Uint)
        );

        // Tile size u64 overflow on effective_tile_depth multiplication in expected_strile_uncompressed_bytes.
        let mut ov = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ov.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1 << 30]))
            .unwrap();
        ov.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1 << 30]))
            .unwrap();
        ov.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ov.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::PIXARLOG]),
        )
        .unwrap();
        ov.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        ov.state.layout.is_tiled = true;
        ov.state.layout.tile_width = 1 << 30;
        ov.state.layout.tile_length = 1 << 30;
        ov.state.layout.tile_depth = 8;
        ov.state.layout.image_depth = 8;
        let ov_tr = ov.tracker_arc();
        ov.state.layout.arrays.allocate(1, 1, Some(&ov_tr)).unwrap();
        assert_eq!(
            err_kind(ov.state.expected_strile_uncompressed_bytes(0, true)),
            "Overflow"
        );

        ov.state.layout.photometric = Photometric::YCbCr;
        ov.state.layout.planar_config = PlanarConfig::Separate;
        ov.state.layout.compression = compression::JPEG;
        ov.inspect_jpeg_ycbcr_subsampling();
        ov.state.layout.planar_config = PlanarConfig::Contig;
        ov.state.layout.compression = compression::NONE;
        ov.inspect_jpeg_ycbcr_subsampling();
        ov.state.layout.compression = compression::JPEG;
        ov.state.active_codec = None;
        ov.inspect_jpeg_ycbcr_subsampling();
    }

    #[test]
    fn cov_raster_io_scanline_autogrow_encode_and_slice_fallback_gaps() {
        use crate::codecs::ccitt::CcittEncoder;
        use crate::io::MemIo;

        // 1. read_scanline cache length mismatch (2046), invalidated cache same-strip reuse (2120),
        //    strip_buf OOB (2137-2140), and strip_buf reserve_len_owned budget failure (2100).
        let mut w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        for r in 0..4u8 {
            w.write_scanline(&[r; 8], u32::from(r), 0).unwrap();
        }
        let bytes = w.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(bytes), "rm").unwrap();
        let mut row = [0u8; 8];
        assert_eq!(r.read_scanline(&mut row, 0, 0).unwrap(), 8);
        r.state.scanline_cache.invalidate();
        assert_eq!(r.read_scanline(&mut row, 1, 0).unwrap(), 8);
        assert_eq!(row, [1; 8]);
        r.state.strip_buf.truncate(8);
        assert_eq!(err_kind(r.read_scanline(&mut row, 1, 0)), "OutOfBounds");

        let mut big_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        big_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
            .unwrap();
        big_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        big_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        big_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        big_w
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        big_w.write_encoded_strip(0, &[0x55u8; 1024]).unwrap();
        let big_bytes = big_w.close().unwrap().into_vec();
        let mut r_oom = TiffFile::open_with_options(
            MemIo::read_only(big_bytes),
            "r",
            OpenOptions {
                max_single_mem_alloc: Some(2048),
                max_cumulated_mem_alloc: Some(1200),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let used = r_oom.tracker().used_bytes();
        let hold = r_oom
            .tracker_arc()
            .try_alloc_owned(1200u64.saturating_sub(used).saturating_sub(512))
            .unwrap();
        let mut row1k = [0u8; 1024];
        assert_eq!(
            err_kind(r_oom.read_scanline(&mut row1k, 0, 0)),
            "AllocationLimitExceeded"
        );
        drop(hold);

        // 2. write_scanline auto-grow ensure_ifd_strile_arrays failure rollback (both Some & None prev_img_len).
        for remove_prev_len in [false, true] {
            let mut ag = TiffFile::create(
                MemIo::new(),
                ContainerFormat::classic_le(),
                OpenOptions {
                    max_cumulated_mem_alloc: Some(1200),
                    ..OpenOptions::default()
                },
            )
            .unwrap();
            ag.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
                .unwrap();
            if !remove_prev_len {
                ag.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
                    .unwrap();
            }
            ag.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            ag.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            ag.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .unwrap();
            ag.write_scanline(&[1u8; 8], 0, 0).unwrap();
            if remove_prev_len {
                ag.state.tags.set_writing_started(false);
                assert!(
                    ag.state
                        .tags
                        .unset_field(&ag.registry, tag_ids::IMAGELENGTH)
                );
                ag.state.tags.set_writing_started(true);
            }
            let ag_used = ag.tracker().used_bytes();
            // For row=15 (count=16): grow_strips adds 15*16=240, committed_strips adds 15 -> 255.
            // Classic IFD ensure_ifd_strile_arrays needs 16*8=128 on top -> total 383. Hold leaves 300 bytes.
            let hold_ag = ag
                .tracker_arc()
                .try_alloc_owned(1200u64.saturating_sub(ag_used).saturating_sub(300))
                .unwrap();
            assert_eq!(
                err_kind(ag.write_scanline(&[2u8; 8], 15, 0)),
                "AllocationLimitExceeded"
            );
            drop(hold_ag);
        }

        // 3. decode_raw_slice_into_disjoint FP compute_pred_rows failure (3986),
        //    encode_strile_into_scratch_disjoint pred_scratch OOM (4104),
        //    max_single pre_target + zero remaining_cumulated (4155, 4163),
        //    and sync_vec_capacity_owned post-encode overflow (4178-4179).
        let mut fp_src = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fp_src
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        fp_src
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        fp_src
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        fp_src
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        fp_src
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
            )
            .unwrap();
        fp_src.write_encoded_strip(0, &[0u8; 8]).unwrap();
        let mut raw_deflate = vec![0u8; 64];
        let raw_len = fp_src.read_raw_strip(0, &mut raw_deflate).unwrap();
        raw_deflate.truncate(raw_len);

        let mut fp = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fp.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        fp.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        fp.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        fp.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        fp.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![3]))
            .unwrap();
        fp.set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::FloatingPoint as u16]),
        )
        .unwrap();
        fp.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();
        let mut bad_ctx = fp.ensure_slice_codec_ctx();
        bad_ctx.user_row_bytes = 0;
        let mut fp_out = [0u8; 8];
        assert_eq!(
            err_kind(decode_raw_slice_into_disjoint(
                &mut fp.state,
                &mut fp.registry,
                fp.simd_level,
                FillOrder::Msb2Lsb,
                &bad_ctx,
                0,
                1,
                &raw_deflate,
                &mut fp_out,
                Some(8),
            )),
            "InvalidParameter"
        );

        let mut pred_oom = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(64),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        pred_oom
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![128]))
            .unwrap();
        pred_oom
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        pred_oom
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        pred_oom
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        pred_oom
            .set_field(
                tag_ids::PREDICTOR,
                TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
            )
            .unwrap();
        pred_oom
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
            )
            .unwrap();
        assert_eq!(
            err_kind(pred_oom.write_encoded_strip(0, &[1u8; 128])),
            "AllocationLimitExceeded"
        );

        let mut single_enc = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(128),
                max_cumulated_mem_alloc: Some(256),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        single_enc
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![256]))
            .unwrap();
        single_enc
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        single_enc
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        single_enc
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        single_enc
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PACKBITS]),
            )
            .unwrap();
        single_enc.write_encoded_strip(0, &[0x33u8; 256]).unwrap();

        let mut zero_rem = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(512),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        zero_rem
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
            .unwrap();
        zero_rem
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        zero_rem
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        zero_rem
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        zero_rem
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PACKBITS]),
            )
            .unwrap();
        zero_rem.write_check(false).unwrap();
        let rem_z = zero_rem.tracker().used_bytes();
        let hold_z = zero_rem
            .tracker_arc()
            .try_alloc_owned(512u64.saturating_sub(rem_z))
            .unwrap();
        assert_eq!(
            err_kind(zero_rem.write_encoded_strip(0, &[0x44u8; 64])),
            "AllocationLimitExceeded"
        );
        drop(hold_z);

        let mut pb_post_oom = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(64),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        pb_post_oom.register_raster_codec(compression::PACKBITS, "grow_post_oom", || {
            Box::new(MockRasterCodec {
                name: "grow_post_oom",
                scheme: compression::PACKBITS,
                decode_mode: MockDecodeMode::FillZero,
                reject_nonzero_g3: false,
                bogus_fax_fill_func: false,
                encode_resize: 128,
            })
        });
        pb_post_oom
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
            .unwrap();
        pb_post_oom
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        pb_post_oom
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        pb_post_oom
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        pb_post_oom
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::PACKBITS]),
            )
            .unwrap();
        assert_eq!(
            err_kind(pb_post_oom.write_encoded_strip(0, &[1u8; 32])),
            "AllocationLimitExceeded"
        );

        // 4. decode_with_slice_fallback CCITT rem != 0 (Msb2Lsb & Lsb2Msb), GROUP4OPTIONS closure,
        //    non-FaxFillFunc option, opts_full AllocationLimitExceeded, corrupt slice-1 failure,
        //    no-RTC fallback, and Err(first_err) slice retry OOM & short-return paths.
        let mut pat = vec![0u8; 32];
        for (i, b) in pat.iter_mut().enumerate() {
            *b = if i % 2 == 0 { 0xAA } else { 0x55 };
        }
        let f4_opts = CcittOptions::new(CcittScheme::Fax4, 16, 16);
        let f4_msb = CcittEncoder::new(f4_opts).encode(&pat).unwrap();
        let cut = find_ccitt_rtc_cut_bit(&f4_msb, FillOrder::Msb2Lsb, false, false).unwrap();
        assert_ne!(cut % 8, 0);
        let mut f4_lsb = f4_msb.clone();
        crate::reverse_bits_with_level(&mut f4_lsb, SimdLevel::Scalar);

        let reg = RasterCodecRegistry::with_builtins();
        for (fo, payload) in [(FillOrder::Msb2Lsb, &f4_msb), (FillOrder::Lsb2Msb, &f4_lsb)] {
            let mut p = CodecParams::for_tile(compression::CCITT_FAX4, 16, 16, 1, 1).unwrap();
            p.row_bytes = 2;
            p.fill_order = fo;
            let mut c = reg.create_codec(compression::CCITT_FAX4).unwrap();
            assert!(
                c.set_option(tag_ids::GROUP4OPTIONS, &CodecOptionValue::U32(0))
                    .unwrap()
            );
            c.setup_decode(&p).unwrap();
            let mut out = vec![0u8; 64];
            assert_eq!(
                decode_with_slice_fallback(c.as_mut(), &p, payload, &mut out, Some(32)).unwrap(),
                32
            );
        }

        // opts_full AllocationLimitExceeded: main decode passes 540B cap, then
        // _probe_guard (512B) + _strip_guard leave <=28B so CcittDecoder(opts_full) hits OOM.
        let wide_tile = vec![0u8; 256]; // 128 px wide * 16 rows
        let mut wide_opts = CcittOptions::new(CcittScheme::Fax4, 128, 16);
        wide_opts.fax_mode = FaxMode::CLASSIC;
        let wide_msb = CcittEncoder::new(wide_opts).encode(&wide_tile).unwrap();
        let mut wide_p = CodecParams::for_tile(compression::CCITT_FAX4, 128, 16, 1, 1).unwrap();
        wide_p.row_bytes = 16;
        wide_p.open_options = OpenOptions {
            max_cumulated_mem_alloc: Some(540),
            ..OpenOptions::default()
        };
        wide_p.alloc_tracker = Some(Arc::new(AllocTracker::new(&wide_p.open_options)));
        let mut wide_c = reg.create_codec(compression::CCITT_FAX4).unwrap();
        wide_c.setup_decode(&wide_p).unwrap();
        let mut wide_out = vec![0u8; 512];
        assert_eq!(
            err_kind(decode_with_slice_fallback(
                wide_c.as_mut(),
                &wide_p,
                &wide_msb,
                &mut wide_out,
                Some(256)
            )),
            "AllocationLimitExceeded"
        );

        // Fax3 2D payload with destroyed initial EOL + intact trailing RTC:
        // main decode succeeds via tolerant_recovery=true, while strict opts_full & opts_slice fail.
        let mut f3_2d_opts = CcittOptions::new(CcittScheme::Fax3, 16, 2);
        f3_2d_opts.group3_options = Group3Options::ENCODING_2D;
        f3_2d_opts.fax_mode = FaxMode::CLASSIC;
        let mut bad_f3_payload = CcittEncoder::new(f3_2d_opts)
            .encode(&[0xAA, 0x55, 0xAA, 0x55])
            .unwrap();
        bad_f3_payload[0] = 0xFF;
        bad_f3_payload[1] = 0xFF;
        assert!(find_ccitt_rtc_cut_bit(&bad_f3_payload, FillOrder::Msb2Lsb, true, true).is_some());
        let mut p_f3 = CodecParams::for_tile(compression::CCITT_FAX3, 16, 2, 1, 1).unwrap();
        p_f3.row_bytes = 2;
        let mut c_f3 = reg.create_codec(compression::CCITT_FAX3).unwrap();
        assert!(
            c_f3.set_option(
                tag_ids::GROUP3OPTIONS,
                &CodecOptionValue::U32(Group3Options::ENCODING_2D.bits())
            )
            .unwrap()
        );
        c_f3.setup_decode(&p_f3).unwrap();
        let mut out_f3 = vec![0u8; 8];
        assert_eq!(
            decode_with_slice_fallback(c_f3.as_mut(), &p_f3, &bad_f3_payload, &mut out_f3, Some(4))
                .unwrap(),
            8
        );

        // MockRasterCodec covering bogus FaxFillFunc (4475), no RTC cut bit (4499),
        // Err(first_err) slice OOM (4514), and short slice return (4515).
        let mut bogus_ff = MockRasterCodec {
            name: "f4_mock",
            scheme: compression::CCITT_FAX4,
            decode_mode: MockDecodeMode::FillZero,
            reject_nonzero_g3: false,
            bogus_fax_fill_func: true,
            encode_resize: 0,
        };
        let mut out_16 = vec![0u8; 64];
        let mut p_f4_16 = CodecParams::for_tile(compression::CCITT_FAX4, 16, 16, 1, 1).unwrap();
        p_f4_16.row_bytes = 2;
        assert_eq!(
            decode_with_slice_fallback(&mut bogus_ff, &p_f4_16, &f4_msb, &mut out_16, Some(32))
                .unwrap(),
            32
        );
        assert_eq!(
            decode_with_slice_fallback(
                &mut bogus_ff,
                &p_f4_16,
                &[0xFF, 0xFF],
                &mut out_16,
                Some(32)
            )
            .unwrap(),
            64
        );

        let p_lzw = CodecParams::for_strip(compression::LZW, 4, 2, 8, 1).unwrap();
        let mut err_oom = MockRasterCodec {
            name: "err_oom",
            scheme: compression::LZW,
            decode_mode: MockDecodeMode::ErrThenSlice(Err(TiffError::AllocationLimitExceeded {
                requested: 4,
                limit: 2,
            })),
            reject_nonzero_g3: false,
            bogus_fax_fill_func: false,
            encode_resize: 0,
        };
        let mut out_8 = [0u8; 8];
        assert_eq!(
            err_kind(decode_with_slice_fallback(
                &mut err_oom,
                &p_lzw,
                &[1, 2],
                &mut out_8,
                Some(4)
            )),
            "AllocationLimitExceeded"
        );
        let mut err_short = MockRasterCodec {
            name: "err_short",
            scheme: compression::LZW,
            decode_mode: MockDecodeMode::ErrThenSlice(Ok(1)),
            reject_nonzero_g3: false,
            bogus_fax_fill_func: false,
            encode_resize: 0,
        };
        assert_eq!(
            err_kind(decode_with_slice_fallback(
                &mut err_short,
                &p_lzw,
                &[1, 2],
                &mut out_8,
                Some(4)
            )),
            "CodecError"
        );
    }

    struct FailingFmtWriter {
        fail_after: usize,
        calls: usize,
    }
    impl fmt::Write for FailingFmtWriter {
        fn write_str(&mut self, _s: &str) -> fmt::Result {
            if self.calls >= self.fail_after {
                return Err(fmt::Error);
            }
            self.calls += 1;
            Ok(())
        }
    }

    #[allow(clippy::struct_excessive_bools)]
    struct CovMockCodec {
        scheme: u16,
        encode_supported: bool,
        supports_pred: bool,
        handles_pred: bool,
        user_row_bytes_seq: std::sync::Mutex<Vec<Result<u64>>>,
        sticky_user_row_bytes: Option<Result<u64>>,
        sof_subsampling: Option<[u16; 2]>,
        post_decode_tags: Vec<(u32, TagValue)>,
        setup_encode_err: bool,
        pre_encode_err: bool,
        post_encode_err: bool,
        post_encode_tags: Vec<(u32, TagValue)>,
    }

    impl CovMockCodec {
        fn new(scheme: u16) -> Self {
            Self {
                scheme,
                encode_supported: true,
                supports_pred: true,
                handles_pred: false,
                user_row_bytes_seq: std::sync::Mutex::new(Vec::new()),
                sticky_user_row_bytes: None,
                sof_subsampling: None,
                post_decode_tags: Vec::new(),
                setup_encode_err: false,
                pre_encode_err: false,
                post_encode_err: false,
                post_encode_tags: Vec::new(),
            }
        }
    }

    impl crate::codecs::Codec for CovMockCodec {
        fn name(&self) -> &'static str {
            "cov_mock"
        }
        fn scheme(&self) -> u16 {
            self.scheme
        }
        fn is_encode_supported(&self) -> bool {
            self.encode_supported
        }
        fn supports_predictor(&self) -> bool {
            self.supports_pred
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            o.fill(0x2A);
            Ok(o.len())
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            if self.setup_encode_err {
                return Err(TiffError::CodecError(String::from("injected setup_encode")));
            }
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            if self.pre_encode_err {
                return Err(TiffError::CodecError(String::from("injected pre_encode")));
            }
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            if self.post_encode_err {
                return Err(TiffError::CodecError(String::from("injected post_encode")));
            }
            Ok(())
        }
        fn inspect_sof_subsampling(&self, _data: &[u8]) -> Option<[u16; 2]> {
            self.sof_subsampling
        }
        fn cleanup(&mut self) {}
    }

    impl RasterCodec for CovMockCodec {
        fn supports_predictor(&self) -> bool {
            self.supports_pred
        }
        fn handles_predictor_and_swab_internally(&self) -> bool {
            self.handles_pred
        }
        fn effective_user_row_bytes_for_width(
            &self,
            _layout: &StrileLayout,
            _width: u32,
        ) -> Option<Result<u64>> {
            let mut seq = self.user_row_bytes_seq.lock().unwrap();
            if !seq.is_empty() {
                return Some(seq.remove(0));
            }
            self.sticky_user_row_bytes.clone()
        }
        fn set_option(&mut self, tag: u32, _value: &CodecOptionValue) -> Result<bool> {
            if self.scheme == 55_581 && tag == tag_ids::GROUP3OPTIONS {
                return Err(TiffError::InvalidParameter(String::from("reject g3")));
            }
            Ok(tag == tag_ids::YCBCRSUBSAMPLING || tag == tag_ids::JPEGCOLORMODE)
        }
        fn take_post_decode_tags(&mut self) -> Vec<(u32, TagValue)> {
            core::mem::take(&mut self.post_decode_tags)
        }
        fn take_post_encode_tags(&mut self) -> Vec<(u32, TagValue)> {
            core::mem::take(&mut self.post_encode_tags)
        }
    }

    #[test]
    fn cov_raster_io_open_print_tags_and_deferred_closure() {
        use crate::ifd::TagValue as IfdTagValue;
        use crate::io::{CustomIo, MemIo};
        use std::sync::atomic::{AtomicBool, Ordering};

        // 1. validate_open_options invalid max_compression_ratio (NaN, 0.0, -1.0).
        for bad_ratio in [f64::NAN, 0.0, -2.0] {
            let opts = OpenOptions {
                max_compression_ratio: Some(bad_ratio),
                ..OpenOptions::default()
            };
            assert_eq!(
                err_kind(TiffFile::create(
                    MemIo::new(),
                    ContainerFormat::classic_le(),
                    opts.clone(),
                )),
                "InvalidParameter"
            );
            assert_eq!(
                err_kind(TiffFile::open_with_options(
                    MemIo::read_only(Vec::new()),
                    "r",
                    opts,
                    IfdReadOptions::default(),
                )),
                "InvalidParameter"
            );
        }

        // 2. print_directory_inner (allocated/deferred strips & tiles) + FailingFmtWriter at each write point.
        let assert_print_fails_at_every_step = |file: &TiffFile<MemIo>| {
            for limit in 0..200 {
                let mut w = FailingFmtWriter {
                    fail_after: limit,
                    calls: 0,
                };
                if file.print_directory(&mut w, PrintFlags::STRIPS).is_ok() {
                    break;
                }
            }
            let mut full = String::new();
            file.print_directory(&mut full, PrintFlags::STRIPS).unwrap();
            let mut no_strips = String::new();
            file.print_directory(&mut no_strips, PrintFlags::NONE)
                .unwrap();
            assert!(!no_strips.contains("Strips:") && !no_strips.contains("Tiles:"));
            full
        };

        let mut strip_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        strip_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        strip_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        strip_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        strip_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        strip_w
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        strip_w.write_encoded_strip(0, &[1, 2, 3, 4]).unwrap();
        strip_w.write_encoded_strip(1, &[5, 6, 7, 8]).unwrap();
        let alloc_strip_print = assert_print_fails_at_every_step(&strip_w);
        assert!(alloc_strip_print.contains("2 Strips:"));
        let strip_bytes = strip_w.close().unwrap().into_vec();

        let strip_rd = TiffFile::open(MemIo::read_only(strip_bytes.clone()), "rD").unwrap();
        assert!(assert_print_fails_at_every_step(&strip_rd).contains("2 Strips:"));

        let mut tile_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tile_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_w
            .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_w
            .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tile_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tile_w.write_encoded_tile(0, &[9u8; 256]).unwrap();
        assert!(assert_print_fails_at_every_step(&tile_w).contains("1 Tiles:"));
        let tile_bytes = tile_w.close().unwrap().into_vec();

        let tile_rd = TiffFile::open(MemIo::read_only(tile_bytes.clone()), "rD").unwrap();
        assert!(tile_rd.has_field(tag_ids::TILEOFFSETS));
        assert!(tile_rd.has_field(tag_ids::TILEBYTECOUNTS));
        assert!(assert_print_fails_at_every_step(&tile_rd).contains("1 Tiles:"));

        // 3. Deferred "rD" disk read failures + cumulative reserve_cached_strile_tag failure
        //    + Classic u32 build_strile_tag_value overflow + raw_strip_size64 edge errors.
        let mut many = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        many.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        many.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![100]))
            .unwrap();
        many.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        many.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        many.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        for s in 0..100u32 {
            many.write_encoded_strip(s, &[u8::try_from(s).unwrap(); 4])
                .unwrap();
        }
        let many_bytes = many.close().unwrap().into_vec();

        let fail_flag = Arc::new(AtomicBool::new(false));
        let fail_flag_r = Arc::clone(&fail_flag);
        let bytes_for_io = Arc::new(many_bytes.clone());
        let bytes_for_len = Arc::clone(&bytes_for_io);
        let toggle_io = CustomIo::from_callbacks(
            move |off, dst| {
                if fail_flag_r.load(Ordering::Acquire) {
                    return Err(TiffError::Io(String::from(
                        "injected deferred read failure",
                    )));
                }
                let start = usize::try_from(off).unwrap();
                let end = start + dst.len();
                if end > bytes_for_io.len() {
                    return Err(TiffError::Io(String::from("unexpected EOF")));
                }
                dst.copy_from_slice(&bytes_for_io[start..end]);
                Ok(())
            },
            move || Ok(bytes_for_len.len() as u64),
        );
        let bad_def_rd = TiffFile::open(toggle_io, "rD").unwrap();
        assert_eq!(
            err_kind(bad_def_rd.ifd_file.io().read_at(999_999, &mut [0u8; 1])),
            "Io"
        );
        fail_flag.store(true, Ordering::Release);
        assert!(bad_def_rd.get_field(tag_ids::STRIPOFFSETS).is_none());
        assert_eq!(err_kind(bad_def_rd.strile_loc(0)), "Io");
        assert_eq!(err_kind(bad_def_rd.raw_strip_size64(0)), "Io");

        let mut cum_def_rd = TiffFile::open_with_options(
            MemIo::read_only(many_bytes.clone()),
            "rD",
            OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let used_def = cum_def_rd.tracker().used_bytes();
        // Reserve down to 200B free: read_full_strile_tag_from_disk sees check_single=None (passes),
        // then reserve_cached_strile_tag(400B) hits AllocationLimitExceeded.
        let hold_def_cache = cum_def_rd
            .tracker_arc()
            .try_alloc_owned(4096u64.saturating_sub(used_def).saturating_sub(200))
            .unwrap();
        assert!(cum_def_rd.get_field(tag_ids::STRIPOFFSETS).is_none());
        drop(hold_def_cache);
        cum_def_rd.state.layout.image_length = 0;
        assert_eq!(err_kind(cum_def_rd.raw_strip_size64(0)), "OutOfBounds");
        cum_def_rd.state.layout.image_length = 100;
        cum_def_rd.state.layout.rows_per_strip = 0;
        assert_eq!(err_kind(cum_def_rd.raw_strip_size64(0)), "InvalidTag");

        let ov_tag = TiffFile::open(MemIo::read_only(strip_bytes.clone()), "r").unwrap();
        assert!(
            ov_tag
                .load_or_build_cached_strile_tag(&OnceLock::new(), tag_ids::TILEOFFSETS)
                .is_none()
        );

        // 4. ensure_deferred_striles_loaded_if_needed OOM across checkpoint/rewrite/write/defer/force,
        //    plus defer_strile_array_writing on tiled writer & read_directory errors.
        let mut rwd_oom = TiffFile::open_with_options(
            MemIo::from_vec(many_bytes.clone()),
            "r+D",
            OpenOptions {
                max_single_mem_alloc: Some(700),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            err_kind(rwd_oom.checkpoint_directory()),
            "AllocationLimitExceeded"
        );
        assert_eq!(
            err_kind(rwd_oom.rewrite_directory()),
            "AllocationLimitExceeded"
        );
        assert_eq!(
            err_kind(rwd_oom.write_directory()),
            "AllocationLimitExceeded"
        );
        assert_eq!(
            err_kind(rwd_oom.defer_strile_array_writing()),
            "AllocationLimitExceeded"
        );
        assert_eq!(
            err_kind(rwd_oom.force_strile_array_writing()),
            "AllocationLimitExceeded"
        );

        let mut tiled_rw = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tiled_rw
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled_rw
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled_rw
            .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled_rw
            .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tiled_rw.defer_strile_array_writing().unwrap();
        let mut tiled_rd = TiffFile::open(MemIo::from_vec(tile_bytes.clone()), "r+D").unwrap();
        assert_eq!(
            tiled_rd.force_strile_array_writing().unwrap(),
            StrileKind::Tiles
        );
        let mut zero_tile_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        zero_tile_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        zero_tile_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        zero_tile_w.state.layout.is_tiled = true;
        zero_tile_w.state.layout.tile_width = 0;
        zero_tile_w.state.layout.tile_length = 16;
        assert!(zero_tile_w.defer_strile_array_writing().is_err());
        assert!(zero_tile_w.write_check(true).is_err());

        // 5. reload_active_directory_opts committed_strips OOM (2704) + open_with_options IFD0 fail (496)
        //    + read_directory dirty checkpoint fail (1279), EOF Ok(false) (1301), and I/O fail (1298).
        let mut reload_cap = TiffFile::open_with_options(
            MemIo::from_vec(many_bytes.clone()),
            "r+",
            OpenOptions {
                max_cumulated_mem_alloc: Some(16_384),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        reload_cap
            .reload_active_directory(FieldDomain::Main)
            .unwrap();
        let steady_used = reload_cap.tracker().used_bytes();
        // Step headroom down in 32B increments across the 100B committed_strips window
        // so load_ifd_file_into_state_opts succeeds and reserve_len_owned(committed_strips) fails.
        let arrays_bytes = reload_cap.state.layout.arrays.offsets().len() as u64 * 16;
        let mut hit_reload_oom = false;
        for extra in (0u64..=256).rev().step_by(32) {
            let hold_reload = reload_cap
                .tracker_arc()
                .try_alloc_owned(
                    16_384u64
                        .saturating_sub(steady_used)
                        .saturating_sub(arrays_bytes + extra),
                )
                .unwrap();
            let res = reload_cap.reload_active_directory(FieldDomain::Main);
            drop(hold_reload);
            if res.is_err() {
                assert_eq!(err_kind(res), "AllocationLimitExceeded");
                hit_reload_oom = true;
                break;
            }
        }
        assert!(hit_reload_oom);

        let mut single_ifd = TiffFile::open(MemIo::read_only(strip_bytes.clone()), "r").unwrap();
        assert!(!single_ifd.read_directory().unwrap());
        let mut corrupt_ifd0 = IfdFile::open(
            MemIo::from_vec(strip_bytes),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        corrupt_ifd0
            .set_tag(
                u16::try_from(tag_ids::ROWSPERSTRIP).unwrap(),
                IfdTagValue::Long(vec![0]),
            )
            .unwrap();
        assert!(corrupt_ifd0.rewrite_directory().unwrap() > 0);
        let corrupt0_bytes = corrupt_ifd0.into_io().into_vec();
        assert_eq!(
            err_kind(TiffFile::open(MemIo::read_only(corrupt0_bytes), "r")),
            "InvalidTag"
        );

        let mut two_dir_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        for dir_idx in 0..2u8 {
            if dir_idx > 0 {
                two_dir_w.write_directory().unwrap();
            }
            two_dir_w
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            two_dir_w
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
                .unwrap();
            two_dir_w
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            two_dir_w
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            two_dir_w.write_encoded_strip(0, &[dir_idx + 1; 4]).unwrap();
        }
        let ifd_bytes = Arc::new(two_dir_w.close().unwrap().into_vec());
        let dirty_fail_flag = Arc::new(AtomicBool::new(false));
        let dirty_fail_r = Arc::clone(&dirty_fail_flag);
        let ifd_len = Arc::clone(&ifd_bytes);
        let next_err_io = CustomIo::from_callbacks(
            move |off, dst| {
                if dirty_fail_r.load(Ordering::Acquire) {
                    return Err(TiffError::Io(String::from("injected next_dir io error")));
                }
                let start = usize::try_from(off).unwrap();
                dst.copy_from_slice(&ifd_bytes[start..start + dst.len()]);
                Ok(())
            },
            move || Ok(ifd_len.len() as u64),
        );
        let mut err_nav = TiffFile::open(next_err_io, "r").unwrap();
        dirty_fail_flag.store(true, Ordering::Release);
        assert_eq!(err_kind(err_nav.read_directory()), "Io");
        assert!(!err_nav.read_sub_ifd(0).unwrap());

        rwd_oom.state.tags_dirty = true;
        assert_eq!(
            err_kind(rwd_oom.read_directory()),
            "AllocationLimitExceeded"
        );

        let mut ro_t = TiffFile::open(MemIo::read_only(many_bytes.clone()), "r").unwrap();
        assert_eq!(err_kind(ro_t.write_scanline(&[0u8; 4], 0, 0)), "ReadOnly");

        let mut dirty_rd = TiffFile::open_with_options(
            MemIo::from_vec(many_bytes),
            "r+",
            OpenOptions {
                max_single_mem_alloc: Some(4096),
                max_cumulated_mem_alloc: Some(8192),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            err_kind(dirty_rd.set_field(65111, TagValue::Ascii(String::from("bad\0nul")))),
            "InvalidParameter"
        );
    }

    #[test]
    fn cov_raster_io_sizing_ojpeg_ycbcr_and_rgba_header_closure() {
        use crate::io::MemIo;

        // 1. scanline_size*, raster_scanline_size*, tile_slice_expected_bytes, effective_user_row_bytes errors.
        let mut sz = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        sz.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        sz.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        sz.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        sz.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        sz.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::PIXARLOG]),
        )
        .unwrap();
        assert!(sz.raster_scanline_size64().unwrap() > 0);
        sz.set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
        assert_eq!(sz.raster_scanline_size64().unwrap(), 24);

        let mut urb_err = CovMockCodec::new(compression::PACKBITS);
        urb_err.sticky_user_row_bytes =
            Some(Err(TiffError::InvalidParameter(String::from("bad urb"))));
        sz.install_prepared_raster_codec(Box::new(urb_err));
        assert_eq!(err_kind(sz.scanline_size64()), "InvalidParameter");
        assert_eq!(err_kind(sz.raster_scanline_size64()), "InvalidParameter");
        assert_eq!(err_kind(sz.scanline_size()), "InvalidParameter");
        assert_eq!(err_kind(sz.raster_scanline_size()), "InvalidParameter");

        let mut urb_huge = CovMockCodec::new(compression::PACKBITS);
        urb_huge.sticky_user_row_bytes = Some(Ok((isize::MAX as u64) + 1));
        sz.install_prepared_raster_codec(Box::new(urb_huge));
        assert_eq!(err_kind(sz.scanline_size()), "Overflow");
        assert_eq!(err_kind(sz.raster_scanline_size()), "Overflow");
        sz.state.layout.is_tiled = true;
        sz.state.layout.tile_width = 4;
        sz.state.layout.tile_length = 4;
        sz.state.layout.tile_depth = 2;
        sz.state.layout.image_depth = 2;
        assert!(sz.state.tile_slice_expected_bytes(true).is_none());

        sz.state.active_codec = None;
        sz.state.layout.compression = compression::NONE;
        sz.state.layout.tile_width = u32::MAX;
        sz.state.layout.tile_length = u32::MAX;
        sz.state.layout.image_width = u32::MAX;
        sz.state.layout.bits_per_sample = 64;
        sz.state.layout.samples_per_pixel = u16::MAX;
        sz.state.layout.planar_config = PlanarConfig::Contig;
        assert!(sz.state.tile_slice_expected_bytes(true).is_none());
        sz.state.layout.is_tiled = false;
        sz.state.layout.samples_per_pixel = 3;
        sz.state.layout.photometric = Photometric::YCbCr;
        sz.state.layout.is_upsampled = false;
        sz.state.layout.ycbcr_subsampling = [3, 3];
        assert!(sz.state.effective_user_row_bytes().is_err());

        // 2. OJPEG YCBCRSUBSAMPLING single-alloc failure + prepare_ojpeg_before_decode fail
        //    + inspect_jpeg_ycbcr_subsampling (JPEGTABLES Undefined, OJPEG JPEGIFOFFSET, strip 0).
        let mut oj = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        oj.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        oj.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
        oj.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::OJPEG]),
        )
        .unwrap();
        oj.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::JPEGIFOFFSET, TagValue::Longs(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::JPEGIFBYTECOUNT, TagValue::Longs(vec![4]))
            .unwrap();
        oj.write_raw_strip(0, &[0u8; 16]).unwrap();
        let oj_bytes = oj.close().unwrap().into_vec();

        let mut oj_bad = TiffFile::open(MemIo::read_only(oj_bytes), "r").unwrap();
        assert!(oj_bad.read_scanline(&mut [0u8; 24], 0, 0).is_err());
        assert!(RasterSource::read_decoded_strip(&mut oj_bad, 0).is_err());

        let mut sub_cap = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(2),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        sub_cap.state.layout.compression = compression::OJPEG;
        sub_cap.state.inferred_ycbcr_subsampling = Some([2, 1]);
        assert!(sub_cap.get_field(tag_ids::YCBCRSUBSAMPLING).is_none());
        assert_eq!(
            err_kind(sub_cap.get_field_defaulted_budgeted(tag_ids::YCBCRSUBSAMPLING)),
            "AllocationLimitExceeded"
        );

        // inspect_jpeg_ycbcr_subsampling: JPEGTABLES Undefined, OJPEG JPEGIFOFFSET, strile0.
        let mut jt = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        jt.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        jt.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        jt.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        jt.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        jt.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        jt.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
        jt.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::JPEG]),
        )
        .unwrap();
        jt.set_field(
            tag_ids::JPEGTABLES,
            TagValue::Undefined(vec![0xFF, 0xD8, 0xFF, 0xD9]),
        )
        .unwrap();
        jt.write_raw_strip(0, &[0xFF, 0xD8, 0xFF, 0xD9]).unwrap();
        let mut jt_mock = CovMockCodec::new(compression::JPEG);
        jt_mock.sof_subsampling = Some([2, 1]);
        jt.install_prepared_raster_codec(Box::new(jt_mock));
        jt.inspect_jpeg_ycbcr_subsampling();
        assert_eq!(jt.state.layout.ycbcr_subsampling, [2, 1]);

        jt.unset_field(tag_ids::JPEGTABLES);
        jt.state.layout.ycbcr_subsampling = [2, 2];
        let mut s0_mock = CovMockCodec::new(compression::JPEG);
        s0_mock.sof_subsampling = Some([2, 1]);
        jt.install_prepared_raster_codec(Box::new(s0_mock));
        jt.inspect_jpeg_ycbcr_subsampling();
        assert_eq!(jt.state.layout.ycbcr_subsampling, [2, 1]);

        jt.state.layout.compression = compression::OJPEG;
        jt.state.layout.ycbcr_subsampling = [2, 2];
        jt.state.writing_started = false;
        jt.state.tags.set_writing_started(false);
        jt.set_field(tag_ids::JPEGIFOFFSET, TagValue::Longs(vec![8]))
            .unwrap();
        jt.set_field(tag_ids::JPEGIFBYTECOUNT, TagValue::Longs(vec![4]))
            .unwrap();
        let mut oj_mock = CovMockCodec::new(compression::OJPEG);
        oj_mock.sof_subsampling = Some([2, 1]);
        jt.install_prepared_raster_codec(Box::new(oj_mock));
        jt.inspect_jpeg_ycbcr_subsampling();
        assert_eq!(jt.state.layout.ycbcr_subsampling, [2, 1]);

        // 3. sync_rgba_header_state metadata tags + read_rgba_* prepare_rgba_codec_options errors.
        let mut rgba_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        rgba_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        rgba_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        rgba_w
            .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        rgba_w
            .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        rgba_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        rgba_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        rgba_w
            .set_field(tag_ids::EXTRASAMPLES, TagValue::Bytes(vec![1]))
            .unwrap();
        rgba_w
            .set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0; 768]))
            .unwrap();
        rgba_w
            .set_field(
                tag_ids::YCBCRCOEFFICIENTS,
                TagValue::Floats(vec![0.299, 0.587, 0.114]),
            )
            .unwrap();
        rgba_w
            .set_field(tag_ids::YCBCRPOSITIONING, TagValue::Shorts(vec![2]))
            .unwrap();
        rgba_w
            .set_field(
                tag_ids::REFERENCEBLACKWHITE,
                TagValue::Floats(vec![0.0, 255.0, 128.0, 255.0, 128.0, 255.0]),
            )
            .unwrap();
        rgba_w
            .set_field(tag_ids::WHITEPOINT, TagValue::Floats(vec![0.3127, 0.329]))
            .unwrap();
        rgba_w
            .set_field(
                tag_ids::DECODE,
                TagValue::Floats(vec![0.0, 100.0, -128.0, 127.0, -128.0, 127.0]),
            )
            .unwrap();
        rgba_w
            .set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::YCbCr as u16]),
            )
            .unwrap();
        rgba_w
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::JPEG]),
            )
            .unwrap();
        rgba_w.state.layout.ycbcr_subsampling = [3, 3];
        rgba_w.sync_rgba_header();
        assert_eq!(
            rgba_w.rgba_header().ycbcr.subsampling,
            YCbCrSubsampling::H2V2
        );
        assert!(rgba_w.rgba_header().white_point.is_some());
        assert!(rgba_w.rgba_header().itu_decode.is_some());
        assert_eq!(
            rgba_w.rgba_header().ycbcr.positioning,
            YCbCrPositioning::Cosited
        );
        assert!(
            rgba_w
                .read_rgba_tile_clipped(0, 0, Orientation::TopLeft, true)
                .is_err()
        );
        assert!(
            rgba_w
                .read_rgba_tile(0, 0, Orientation::TopLeft, true)
                .is_err()
        );
        assert!(
            rgba_w
                .read_rgba_image_oriented(Orientation::TopLeft, true)
                .is_err()
        );
        rgba_w.state.layout.is_tiled = false;
        assert!(
            rgba_w
                .read_rgba_strip(0, Orientation::TopLeft, true)
                .is_err()
        );
    }

    #[test]
    fn cov_raster_io_read_write_encode_decode_closure() {
        use crate::codecs::ccitt::CcittEncoder;
        use crate::io::{CustomIo, MemIo};

        // 1. write_scanline auto-grow set_res OOM (2230), non-autogrow vstrip failure, read_only, etc.
        let mut ag_oom = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(128),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        ag_oom
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        ag_oom
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ag_oom
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        ag_oom
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        let ag_used = ag_oom.tracker().used_bytes();
        let hold_set = ag_oom
            .tracker_arc()
            .try_alloc_owned(128u64.saturating_sub(ag_used).saturating_sub(2))
            .unwrap();
        assert_eq!(
            err_kind(ag_oom.write_scanline(&[1, 2], 0, 0)),
            "AllocationLimitExceeded"
        );
        drop(hold_set);

        // 2. read_scanline 2nd effective_user_row_bytes call error (2084) + check_single bc failure
        //    + flush_data vstrip_size error & invalid write_buf_populated_rows.
        let mut seq_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        seq_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        seq_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        seq_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        seq_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        seq_w
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        seq_w.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
        seq_w.state.write_buf_populated_rows = 99;
        assert_eq!(err_kind(seq_w.flush_data()), "InvalidDimensions");
        seq_w.state.write_buf_populated_rows = 1;
        let mut flush_err = CovMockCodec::new(compression::NONE);
        flush_err.sticky_user_row_bytes =
            Some(Err(TiffError::InvalidParameter(String::from("flush urb"))));
        seq_w.state.active_codec = Some(Box::new(flush_err));
        seq_w.state.cached_slice_ctx = None;
        assert_eq!(err_kind(seq_w.flush_data()), "InvalidParameter");
        assert_eq!(
            err_kind(seq_w.write_scanline(&[1, 2, 3, 4], 1, 0)),
            "InvalidParameter"
        );

        let mut valid_s = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        valid_s
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        valid_s
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        valid_s
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        valid_s
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        valid_s
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        valid_s.write_encoded_strip(0, &[1u8; 8]).unwrap();
        let valid_bytes = valid_s.close().unwrap().into_vec();

        let mut rs_seq = TiffFile::open(MemIo::read_only(valid_bytes.clone()), "r").unwrap();
        let two_step = CovMockCodec::new(compression::NONE);
        *two_step.user_row_bytes_seq.lock().unwrap() = vec![
            Ok(4),
            Err(TiffError::InvalidParameter(String::from("2nd urb"))),
        ];
        rs_seq.install_prepared_raster_codec(Box::new(two_step));
        assert_eq!(
            err_kind(rs_seq.read_scanline(&mut [0u8; 4], 0, 0)),
            "InvalidParameter"
        );

        let mut big_s = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        big_s
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2048]))
            .unwrap();
        big_s
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        big_s
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        big_s
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        big_s
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        big_s.write_encoded_strip(0, &[1u8; 2048]).unwrap();
        let big_s_bytes = big_s.close().unwrap().into_vec();

        let mut bc_cap = TiffFile::open_with_options(
            MemIo::read_only(big_s_bytes),
            "r",
            OpenOptions {
                max_single_mem_alloc: Some(1024),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            err_kind(RasterSource::read_decoded_strip(&mut bc_cap, 0)),
            "AllocationLimitExceeded"
        );
        assert_eq!(
            err_kind(bc_cap.read_scanline(&mut [0u8; 2048], 0, 0)),
            "AllocationLimitExceeded"
        );

        // 3. write_encoded_strip YCbCr codec_user_row_bytes error + tile flush_data error.
        let mut y_strip = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        y_strip
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        y_strip
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        y_strip
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        y_strip
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        y_strip
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        y_strip
            .set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::YCbCr as u16]),
            )
            .unwrap();
        y_strip
            .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
            .unwrap();
        let mut y_err = CovMockCodec::new(compression::NONE);
        y_err.sticky_user_row_bytes =
            Some(Err(TiffError::InvalidParameter(String::from("ycbcr urb"))));
        y_strip.install_prepared_raster_codec(Box::new(y_err));
        assert_eq!(
            err_kind(y_strip.write_encoded_strip(0, &[1u8; 12])),
            "InvalidParameter"
        );

        // 4. read_from_user_buffer partial scratch cumulative OOM (2627).
        let mut uf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(256),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        uf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        uf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        uf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        uf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        uf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        uf.write_check(false).unwrap();
        let uf_used = uf.tracker().used_bytes();
        let hold_uf = uf
            .tracker_arc()
            .try_alloc_owned(256u64.saturating_sub(uf_used).saturating_sub(32))
            .unwrap();
        assert_eq!(
            err_kind(uf.read_from_user_buffer(0, &[0u8; 64], &mut [0u8; 4])),
            "AllocationLimitExceeded"
        );
        drop(hold_uf);

        // 5. decode_strile_from_disk_disjoint: raw_buf OOM (3336) & partial FP pred_scratch OOM (3378),
        //    plus read_encoded_tile/read_raw_tile/write_encoded_tile dirty flush error.
        let mut fp_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fp_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        fp_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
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
        fp_w.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();
        fp_w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        fp_w.write_encoded_strip(0, &[0u8; 16]).unwrap();
        let fp_bytes = Arc::new(fp_w.close().unwrap().into_vec());

        let fp_bytes_r = Arc::clone(&fp_bytes);
        let fp_bytes_l = Arc::clone(&fp_bytes);
        let fp_custom = CustomIo::from_callbacks(
            move |off, dst| {
                let s = usize::try_from(off).unwrap();
                dst.copy_from_slice(&fp_bytes_r[s..s + dst.len()]);
                Ok(())
            },
            move || Ok(fp_bytes_l.len() as u64),
        );
        let mut fp_raw_oom = TiffFile::open_with_options(
            fp_custom,
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(2048),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let fp_used = fp_raw_oom.tracker().used_bytes();
        // raw_buf needs bc (<= 16), temp_out + pred_scratch need 16+16. Reserve down to 4B free.
        let hold_raw = fp_raw_oom
            .tracker_arc()
            .try_alloc_owned(2048u64.saturating_sub(fp_used).saturating_sub(4))
            .unwrap();
        assert_eq!(
            err_kind(fp_raw_oom.read_encoded_strip(0, &mut [0u8; 16])),
            "AllocationLimitExceeded"
        );
        drop(hold_raw);
        let hold_fp = fp_raw_oom
            .tracker_arc()
            .try_alloc_owned(2048u64.saturating_sub(fp_used).saturating_sub(20))
            .unwrap();
        assert_eq!(
            err_kind(fp_raw_oom.read_encoded_strip(0, &mut [0u8; 4])),
            "AllocationLimitExceeded"
        );
        drop(hold_fp);

        // 6. encode_strile_into_scratch_disjoint errors + decode_prepared_raw_slice_disjoint post_decode_tags.
        let mut enc_err = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        enc_err
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        enc_err
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        enc_err
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        enc_err
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        let ctx_ok = enc_err.ensure_slice_codec_ctx();
        enc_err.state.active_codec = None;
        let inline_limit = enc_err.ifd_file.format().inline_limit() as u64;
        let tr_e = enc_err.tracker_arc();
        assert_eq!(
            err_kind(encode_strile_into_scratch_disjoint(
                &tr_e,
                &mut enc_err.state,
                &mut enc_err.registry,
                SimdLevel::Scalar,
                FillOrder::Msb2Lsb,
                inline_limit,
                &ctx_ok,
                0,
                1,
                &[1, 2, 3, 4],
            )),
            "UnsupportedCodec"
        );

        let mut no_enc = CovMockCodec::new(compression::PACKBITS);
        no_enc.encode_supported = false;
        enc_err.install_prepared_raster_codec(Box::new(no_enc));
        assert_eq!(
            err_kind(enc_err.write_encoded_strip(0, &[1, 2, 3, 4])),
            "UnsupportedCodec"
        );

        let mut no_pred = CovMockCodec::new(compression::PACKBITS);
        no_pred.supports_pred = false;
        enc_err.install_prepared_raster_codec(Box::new(no_pred));
        enc_err.state.predictor = PredictorKind::Horizontal;
        enc_err.state.cached_slice_ctx = None;
        assert_eq!(
            err_kind(enc_err.write_encoded_strip(0, &[1, 2, 3, 4])),
            "InvalidParameter"
        );

        let mut post_err_c = CovMockCodec::new(compression::PACKBITS);
        post_err_c.post_encode_err = true;
        post_err_c.post_decode_tags =
            vec![(tag_ids::SOFTWARE, TagValue::Ascii(String::from("cov")))];
        enc_err.state.predictor = PredictorKind::None;
        enc_err.install_prepared_raster_codec(Box::new(post_err_c));
        assert_eq!(
            err_kind(enc_err.write_encoded_strip(0, &[1, 2, 3, 4])),
            "CodecError"
        );
        let mut out_pd = [0u8; 4];
        assert_eq!(
            enc_err
                .read_from_user_buffer(0, &[1, 2, 3, 4], &mut out_pd)
                .unwrap(),
            4
        );
        assert!(enc_err.get_field(tag_ids::SOFTWARE).is_some());

        // 7. decode_with_slice_fallback tracker/probe/strip guard failures (4433, 4434, 4437).
        let f4_opts = CcittOptions::new(CcittScheme::Fax4, 16, 16);
        let f4_rtc = CcittEncoder::new(f4_opts).encode(&[0u8; 32]).unwrap();
        let mut c_f4 = CovMockCodec::new(compression::CCITT_FAX4);
        let mut p_bad_ratio = CodecParams::for_tile(compression::CCITT_FAX4, 16, 16, 1, 1).unwrap();
        p_bad_ratio.row_bytes = 2;
        p_bad_ratio.open_options.max_compression_ratio = Some(-1.0);
        p_bad_ratio.alloc_tracker = None;
        let mut fb_out = [0u8; 64];
        assert_eq!(
            err_kind(decode_with_slice_fallback(
                &mut c_f4,
                &p_bad_ratio,
                &f4_rtc,
                &mut fb_out,
                Some(32)
            )),
            "InvalidParameter"
        );

        let mut p_probe_oom = CodecParams::for_tile(compression::CCITT_FAX4, 16, 16, 1, 1).unwrap();
        p_probe_oom.row_bytes = 2;
        p_probe_oom.open_options.max_single_mem_alloc = Some(8);
        assert_eq!(
            err_kind(decode_with_slice_fallback(
                &mut c_f4,
                &p_probe_oom,
                &f4_rtc,
                &mut fb_out,
                Some(32)
            )),
            "AllocationLimitExceeded"
        );

        let mut p_strip_oom = CodecParams::for_tile(compression::CCITT_FAX4, 16, 16, 1, 1).unwrap();
        p_strip_oom.row_bytes = 2;
        p_strip_oom.open_options.max_cumulated_mem_alloc = Some(64);
        p_strip_oom.alloc_tracker = Some(Arc::new(AllocTracker::new(&p_strip_oom.open_options)));
        assert_eq!(
            err_kind(decode_with_slice_fallback(
                &mut c_f4,
                &p_strip_oom,
                &f4_rtc,
                &mut fb_out,
                Some(32)
            )),
            "AllocationLimitExceeded"
        );
    }

    #[test]
    fn cov_raster_io_lib_monomorph_and_edge_closure() {
        use crate::codecs::ccitt::CcittEncoder;
        use crate::io::{CustomIo, FaultTrigger, FaultyIo, MemIo};

        // 1. CovMockCodec trait methods + setup_encode / pre_encode / post_encode_tags errors
        //    + ComplexInt odd bps + use_pred bad bps + big-endian use_swab + raw_buf OOM (L3749).
        let mut mock = CovMockCodec::new(compression::PACKBITS);
        assert_eq!(Codec::name(&mock), "cov_mock");
        assert_eq!(Codec::scheme(&mock), compression::PACKBITS);
        assert!(RasterCodec::supports_predictor(&mock));
        let p_plain = CodecParams::for_strip(compression::PACKBITS, 4, 1, 8, 1).unwrap();
        mock.post_encode(&p_plain, &mut Vec::new()).unwrap();
        mock.cleanup();

        let mut enc = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        enc.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        enc.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        enc.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        enc.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        enc.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::PACKBITS]),
        )
        .unwrap();

        let mut setup_err_c = CovMockCodec::new(compression::PACKBITS);
        setup_err_c.setup_encode_err = true;
        enc.install_prepared_raster_codec(Box::new(setup_err_c));
        assert_eq!(
            err_kind(enc.write_encoded_strip(0, &[1, 2, 3, 4])),
            "CodecError"
        );

        let mut pre_err_c = CovMockCodec::new(compression::PACKBITS);
        pre_err_c.pre_encode_err = true;
        enc.install_prepared_raster_codec(Box::new(pre_err_c));
        assert_eq!(
            err_kind(enc.write_encoded_strip(0, &[1, 2, 3, 4])),
            "CodecError"
        );

        let mut post_tag_err_c = CovMockCodec::new(compression::PACKBITS);
        post_tag_err_c.post_encode_tags = vec![(65111, TagValue::Ascii(String::from("bad\0nul")))];
        enc.install_prepared_raster_codec(Box::new(post_tag_err_c));
        assert_eq!(
            err_kind(enc.write_encoded_strip(0, &[1, 2, 3, 4])),
            "InvalidParameter"
        );

        // Odd ComplexInt bps (L4138-4140) and Horizontal Predictor with 1-bit bps (L4168).
        enc.state.tags.set_writing_started(false);
        enc.state.writing_started = false;
        enc.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![7]))
            .unwrap();
        enc.set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
        enc.install_prepared_raster_codec(Box::new(CovMockCodec::new(compression::PACKBITS)));
        assert_eq!(
            err_kind(enc.write_encoded_strip(0, &[1, 2, 3, 4])),
            "InvalidParameter"
        );

        enc.state.tags.set_writing_started(false);
        enc.state.writing_started = false;
        enc.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        enc.set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::Uint as u16]),
        )
        .unwrap();
        enc.set_field(
            tag_ids::PREDICTOR,
            TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
        )
        .unwrap();
        enc.install_prepared_raster_codec(Box::new(CovMockCodec::new(compression::PACKBITS)));
        assert_eq!(
            err_kind(enc.write_encoded_strip(0, &[1])),
            "InvalidParameter"
        );

        // compute_pred_rows mismatch inside encode_strile_into_scratch_disjoint (L4160).
        let ctx_pred = enc.ensure_slice_codec_ctx();
        let inline_limit = enc.ifd_file.format().inline_limit() as u64;
        let tr_pred = enc.tracker_arc();
        assert_eq!(
            err_kind(encode_strile_into_scratch_disjoint(
                &tr_pred,
                &mut enc.state,
                &mut enc.registry,
                SimdLevel::Scalar,
                FillOrder::Msb2Lsb,
                inline_limit,
                &ctx_pred,
                0,
                1,
                &[1, 2, 3],
            )),
            "InvalidParameter"
        );

        // Big-endian 16-bit write_encoded_strip exercises use_swab branch (L4172).
        let mut be_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        be_w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        be_w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        be_w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        be_w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        be_w.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
        )
        .unwrap();
        assert_eq!(be_w.write_encoded_strip(0, &[1, 2, 3, 4]).unwrap(), 4);

        // raw_buf OOM without FloatingPoint predictor preempting it (L3749).
        let mut defl_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        defl_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        defl_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        defl_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        defl_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        defl_w
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
            )
            .unwrap();
        defl_w.write_encoded_strip(0, &[0xABu8; 16]).unwrap();
        let defl_bytes = Arc::new(defl_w.close().unwrap().into_vec());
        let defl_r = Arc::clone(&defl_bytes);
        let defl_l = Arc::clone(&defl_bytes);
        let defl_custom = CustomIo::from_callbacks(
            move |off, dst| {
                let s = usize::try_from(off).unwrap();
                dst.copy_from_slice(&defl_r[s..s + dst.len()]);
                Ok(())
            },
            move || Ok(defl_l.len() as u64),
        );
        let mut raw_oom = TiffFile::open_with_options(
            defl_custom,
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(2048),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let raw_used = raw_oom.tracker().used_bytes();
        let hold_raw_buf = raw_oom
            .tracker_arc()
            .try_alloc_owned(2048u64.saturating_sub(raw_used).saturating_sub(2))
            .unwrap();
        assert_eq!(
            err_kind(raw_oom.read_encoded_strip(0, &mut [0u8; 16])),
            "AllocationLimitExceeded"
        );
        drop(hold_raw_buf);

        // 2. register_codec / register_raster_codec after writing_started with compression::NONE (L527, 529, 542, 544),
        //    write_scanline & read_scanline & flush_data & read/write_encoded_tile & read_raw_tile MemIo paths.
        let mut ws = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert_eq!(
            err_kind(ws.write_scanline(&[0u8; 4], 0, 0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(ws.defer_strile_array_writing()),
            "InvalidDimensions"
        );
        ws.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        ws.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        ws.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ws.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        ws.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        assert_eq!(
            err_kind(ws.write_scanline(&[0u8; 2], 0, 0)),
            "InvalidDimensions"
        );
        ws.state.layout.is_tiled = true;
        assert_eq!(
            err_kind(ws.write_scanline(&[0u8; 4], 0, 0)),
            "InvalidParameter"
        );
        ws.state.layout.is_tiled = false;
        let saved_comp = ws.state.layout.compression;
        ws.state.layout.compression = 9999;
        assert_eq!(
            err_kind(ws.write_scanline(&[0u8; 4], 0, 0)),
            "UnsupportedCodec"
        );
        ws.state.layout.compression = saved_comp;
        assert_eq!(
            err_kind(ws.write_scanline(&[0u8; 4], u32::MAX, 0)),
            "Overflow"
        );

        ws.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
        // Clean WriteStrip (dirty = false) -> L1941; then two_step failing expected_strile_uncompressed_bytes in write_scanline (L2269).
        ws.state.buf_state = StripBufState::WriteStrip {
            strip: 0,
            dirty: false,
        };
        ws.flush_data().unwrap();

        let two_ws = CovMockCodec::new(compression::NONE);
        *two_ws.user_row_bytes_seq.lock().unwrap() = vec![
            Ok(4),
            Err(TiffError::InvalidParameter(String::from(
                "write_scanline 2nd",
            ))),
        ];
        ws.install_prepared_raster_codec(Box::new(two_ws));
        assert_eq!(
            err_kind(ws.write_scanline(&[1, 2, 3, 4], 0, 0)),
            "InvalidParameter"
        );

        ws.state.writing_started = true;
        ws.register_codec(compression::NONE, "custom_none_basic", || {
            Box::new(crate::codecs::DumpModeCodec::new())
        });
        ws.register_raster_codec(compression::NONE, "custom_none_raster", || {
            Box::new(CovMockCodec::new(compression::NONE))
        });

        // flush_data commit error via FaultyIo with write fault.
        let mut fault_w = TiffFile::create(
            FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(1)),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        fault_w
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        fault_w
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        fault_w
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        fault_w
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        fault_w
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        fault_w.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
        assert_eq!(err_kind(fault_w.flush_data()), "Io");

        // flush_data encode error (L1969) + read_encoded_tile/read_raw_tile dirty flush error (L2477).
        let mut tile_dirty = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tile_dirty
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_dirty
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_dirty
            .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_dirty
            .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tile_dirty
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        tile_dirty
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tile_dirty.write_check(true).unwrap();
        let mut fail_enc_c = CovMockCodec::new(compression::NONE);
        fail_enc_c.post_encode_err = true;
        tile_dirty.state.active_codec = Some(Box::new(fail_enc_c));
        tile_dirty.state.buf_state = StripBufState::WriteStrip {
            strip: 0,
            dirty: true,
        };
        tile_dirty.state.write_buf_populated_rows = 16;
        tile_dirty.state.strip_buf.resize(256, 0);
        assert_eq!(
            err_kind(tile_dirty.read_encoded_tile(0, &mut [0u8; 256])),
            "CodecError"
        );
        assert_eq!(
            err_kind(tile_dirty.read_raw_tile(0, &mut [0u8; 256])),
            "CodecError"
        );
        assert_eq!(
            err_kind(tile_dirty.write_encoded_tile(99, &[0u8; 256])),
            "CodecError"
        );
        tile_dirty.state.buf_state = StripBufState::Empty;
        assert_eq!(
            err_kind(tile_dirty.write_encoded_tile(99, &[0u8; 256])),
            "OutOfBounds"
        );
        let mut urb_tile_c = CovMockCodec::new(compression::NONE);
        urb_tile_c.sticky_user_row_bytes = Some(Ok(16));
        tile_dirty.state.active_codec = Some(Box::new(urb_tile_c));
        tile_dirty.state.layout.tile_depth = 0;
        assert_eq!(
            err_kind(tile_dirty.state.scaled_user_row_bytes(16, 16, true, "test")),
            "InvalidDimensions"
        );
        tile_dirty.state.layout.tile_depth = 1;
        tile_dirty.state.layout.is_tiled = false;
        tile_dirty.state.layout.rows_per_strip = 0;
        assert_eq!(err_kind(tile_dirty.write_check(false)), "InvalidTag");
        assert_eq!(
            err_kind(tile_dirty.defer_strile_array_writing()),
            "InvalidTag"
        );

        // 3. MemIo read_scanline, read_directory, strile_loc, raw_strip_size64,
        //    get_field(YCBCRSUBSAMPLING), has_field(TILEOFFSETS), set_codec_option(JPEGCOLORMODE),
        //    checkpoint/rewrite/write_directory error arms, and inspect_jpeg_ycbcr_subsampling edge branches.
        let mut s_src = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        s_src
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        s_src
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        s_src
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        s_src
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        s_src
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        s_src
            .write_encoded_strip(0, &[10, 20, 30, 40, 50, 60, 70, 80])
            .unwrap();
        let s_bytes = s_src.close().unwrap().into_vec();

        let mut mr = TiffFile::open(MemIo::read_only(s_bytes.clone()), "r").unwrap();
        assert_eq!(err_kind(mr.defer_strile_array_writing()), "ReadOnly");
        assert_eq!(err_kind(mr.strile_loc(99)), "OutOfBounds");
        mr.state.layout.is_tiled = true;
        assert!(mr.has_field(tag_ids::TILEOFFSETS));
        mr.state.layout.is_tiled = false;
        mr.state.layout.photometric = Photometric::YCbCr;
        mr.state.layout.compression = compression::OJPEG;
        mr.state.inferred_ycbcr_subsampling = Some([2, 1]);
        assert!(mr.get_field(tag_ids::YCBCRSUBSAMPLING).is_some());
        mr.state.layout.compression = compression::NONE;
        mr.state.layout.photometric = Photometric::MinIsBlack;
        assert_eq!(
            err_kind(mr.read_scanline(&mut [0u8; 2], 0, 0)),
            "InvalidDimensions"
        );
        mr.state.layout.is_tiled = true;
        assert_eq!(
            err_kind(mr.read_scanline(&mut [0u8; 4], 0, 0)),
            "InvalidParameter"
        );
        mr.state.layout.is_tiled = false;
        let mr_comp = mr.state.layout.compression;
        let mr_codec = mr.state.active_codec.take();
        mr.state.layout.compression = 9999;
        assert_eq!(
            err_kind(mr.read_scanline(&mut [0u8; 4], 0, 0)),
            "UnsupportedCodec"
        );
        mr.state.layout.compression = mr_comp;
        mr.state.active_codec = mr_codec;
        mr.state.layout.image_width = 0;
        assert_eq!(
            err_kind(mr.read_scanline(&mut [0u8; 4], 0, 0)),
            "OutOfBounds"
        );
        mr.state.invalidate_slice_caches();
        mr.state.buf_state = StripBufState::Empty;
        mr.state.layout.image_width = u32::MAX;
        mr.state.layout.bits_per_sample = u16::MAX;
        mr.state.layout.samples_per_pixel = u16::MAX;
        assert_eq!(
            err_kind(mr.read_scanline(&mut [0u8; 4], 0, 0)),
            "InvalidDimensions"
        );
        mr.state.layout.bits_per_sample = 8;
        mr.state.layout.samples_per_pixel = 1;
        mr.state.layout.image_width = 4;
        mr.state.layout.rows_per_strip = 0;
        assert_eq!(err_kind(mr.raw_strip_size64(0)), "InvalidTag");
        mr.state.layout.rows_per_strip = 2;

        // Cached scanline fast hit on MemIo + JPEGCOLORMODE runtime option.
        let mut row4 = [0u8; 4];
        assert_eq!(mr.read_scanline(&mut row4, 0, 0).unwrap(), 4);
        assert_eq!(mr.read_scanline(&mut row4, 1, 0).unwrap(), 4);
        assert_eq!(mr.raster_scanline_size64().unwrap(), 4);

        let mut jpg_opt = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        jpg_opt
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        jpg_opt
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        jpg_opt
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        jpg_opt
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        jpg_opt
            .set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::YCbCr as u16]),
            )
            .unwrap();
        jpg_opt
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::JPEG]),
            )
            .unwrap();
        jpg_opt
            .set_codec_option(
                tag_ids::JPEGCOLORMODE,
                CodecOptionValue::I32(crate::codecs::jpeg::JPEGCOLORMODE_RGB),
            )
            .unwrap();
        assert_eq!(jpg_opt.rgba_header().photometric, Photometric::Rgb);

        // read_sof_subsampling + apply_detected_ycbcr_subsampling edge branches.
        let dummy_c = CovMockCodec::new(compression::JPEG);
        let mem_io = MemIo::read_only(vec![0u8; 4]);
        assert!(read_sof_subsampling(&mem_io, &dummy_c, 0, 0, 4).is_none());
        assert!(read_sof_subsampling(&mem_io, &dummy_c, 10, 4, 4).is_none());
        assert!(read_sof_subsampling(&mem_io, &dummy_c, 0, 4, 4).is_none());
        assert!(!apply_detected_ycbcr_subsampling(&mut jpg_opt.state, None));
        assert!(!apply_detected_ycbcr_subsampling(
            &mut jpg_opt.state,
            Some([3, 3])
        ));
        jpg_opt.state.layout.ycbcr_subsampling = [2, 1];
        assert!(apply_detected_ycbcr_subsampling(
            &mut jpg_opt.state,
            Some([2, 1])
        ));

        // Corrupt IFD0 next_ifd_offset on MemIo -> L1275 read_directory error.
        let mut two_m = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        for _ in 0..2 {
            two_m
                .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            two_m
                .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
                .unwrap();
            two_m
                .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            two_m
                .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
                .unwrap();
            two_m.write_encoded_strip(0, &[1, 2, 3, 4]).unwrap();
            two_m.write_directory().unwrap();
        }
        let full_bytes = two_m.close().unwrap().into_vec();
        let mut two_bytes = full_bytes.clone();
        two_bytes.truncate(two_bytes.len().saturating_sub(20));
        let mut trunc_r = TiffFile::open(MemIo::read_only(two_bytes), "r").unwrap();
        assert!(!trunc_r.read_directory().unwrap());
        let mut oom_r = TiffFile::open_with_options(
            MemIo::read_only(full_bytes),
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let rem_dir = oom_r.tracker().remaining_cumulated().unwrap();
        let _hold_dir = oom_r.tracker_arc().try_alloc_owned(rem_dir).unwrap();
        assert_eq!(err_kind(oom_r.read_directory()), "AllocationLimitExceeded");

        // 4. decode_with_slice_fallback full_res.is_ok() branch (L4548-4552)
        //    and 3D tiled compression::NONE single-slice dump mode in decode_strile_from_disk_disjoint (L3672).
        let mut full_pat = vec![0u8; 64]; // 16px wide (=2B/row) * 32 rows
        full_pat[..4].copy_from_slice(&[0xAA, 0x55, 0xAA, 0x55]);
        let mut f4_full = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 32))
            .encode(&full_pat)
            .unwrap();
        f4_full.extend_from_slice(&[0u8; 4]);
        let mut p_full = CodecParams::for_tile(compression::CCITT_FAX4, 16, 32, 1, 1).unwrap();
        p_full.row_bytes = 2;
        let reg_ccitt = RasterCodecRegistry::with_builtins();
        let mut c_full = reg_ccitt.create_codec(compression::CCITT_FAX4).unwrap();
        c_full.setup_decode(&p_full).unwrap();
        let mut out_full = vec![0u8; 64];
        assert_eq!(
            decode_with_slice_fallback(c_full.as_mut(), &p_full, &f4_full, &mut out_full, Some(32))
                .unwrap(),
            64
        );

        let mut d3 = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        d3.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
            .unwrap();
        d3.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        d3.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
            .unwrap();
        d3.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        d3.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        d3.write_raw_tile(0, &[7u8; 256]).unwrap();
        let d3_bytes = d3.close().unwrap().into_vec();
        let mut d3_r = TiffFile::open(MemIo::read_only(d3_bytes), "r").unwrap();
        let mut d3_out = vec![0u8; 512];
        assert_eq!(d3_r.read_encoded_tile(0, &mut d3_out).unwrap(), 256);
    }

    #[test]
    fn wave3a_stage2b_nav_append_defer_and_safety_fixes() {
        use crate::MemIo;
        use crate::ifd::{TagValue as IfdTv, tag as ifd_tag};

        // 1. S1-T09-CONF-W3A2-001 & SAFE-S1T14-W3R-002: 'rh' IFD0 failure and rollback on all 7 nav fns.
        let mut raw_ifd = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        // Dir 0: bad (width = 0)
        raw_ifd
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTv::Long(vec![0]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTv::Long(vec![1]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTv::Short(vec![8]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTv::Short(vec![1]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTv::Long(vec![8]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTv::Long(vec![1]))
            .unwrap();
        raw_ifd.write_directory().unwrap();
        // Dir 1: good (width = 8)
        raw_ifd
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTv::Long(vec![8]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTv::Long(vec![1]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTv::Short(vec![8]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTv::Short(vec![1]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTv::Long(vec![0]))
            .unwrap();
        raw_ifd
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTv::Long(vec![0]))
            .unwrap();
        raw_ifd.write_strile_payload(0, &[7u8; 8]).unwrap();
        raw_ifd.write_directory().unwrap();
        let rh_bytes = raw_ifd.into_io().into_vec();

        let mut rh = TiffFile::open(MemIo::read_only(rh_bytes), "rh").unwrap();
        assert!(!rh.has_active_ifd());
        assert_eq!(rh.current_directory(), None);
        assert_eq!(rh.current_dir_offset(), 0);
        assert!(rh.last_directory());
        assert!(rh.read_encoded_strip(0, &mut [0u8; 8]).is_err());
        assert!(!rh.read_directory().unwrap());
        assert!(!rh.has_active_ifd());
        assert_eq!(rh.current_directory(), None);
        assert_eq!(rh.current_dir_offset(), 0);
        assert!(rh.last_directory());
        assert_eq!(rh.get_field(tag_ids::IMAGEWIDTH), None);
        // Second read_directory must retry IFD0 rather than silently skipping to IFD1.
        assert!(!rh.read_directory().unwrap());
        assert_eq!(rh.current_directory(), None);
        // Explicit set_directory(1) succeeds and clears suppression.
        assert!(rh.set_directory(1).unwrap());
        assert!(rh.has_active_ifd());
        assert_eq!(rh.current_directory(), Some(1));
        assert_eq!(
            rh.get_field(tag_ids::IMAGEWIDTH)
                .and_then(|v| v.first_u64()),
            Some(8)
        );

        // Build [good0(w=4), bad1(w=0)] plus custom invalid (RowsPerStrip=0) & valid Exif targets.
        let mut nav_ifd = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        nav_ifd.create_custom_directory().unwrap();
        nav_ifd
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTv::Long(vec![0]))
            .unwrap();
        let bad_rps_off = nav_ifd.write_custom_directory().unwrap();

        nav_ifd.create_custom_directory().unwrap();
        nav_ifd.set_tag(40962u16, IfdTv::Long(vec![16])).unwrap();
        let good_exif_off = nav_ifd.write_custom_directory().unwrap();

        // Dir 0: good (w=4) linking bad_rps_off as SubIFDs/GPS/Interop and initially bad Exif.
        nav_ifd
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTv::Long(vec![4]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTv::Long(vec![1]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTv::Short(vec![8]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTv::Short(vec![1]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTv::Long(vec![0]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTv::Long(vec![0]))
            .unwrap();
        nav_ifd.write_strile_payload(0, &[1, 2, 3, 4]).unwrap();
        nav_ifd
            .set_tag(
                ifd_tag::SUB_IFDS,
                IfdTv::Long(vec![u32::try_from(bad_rps_off).unwrap()]),
            )
            .unwrap();
        nav_ifd
            .set_tag(
                ifd_tag::EXIF_IFD,
                IfdTv::Long(vec![u32::try_from(bad_rps_off).unwrap()]),
            )
            .unwrap();
        nav_ifd
            .set_tag(
                ifd_tag::GPS_IFD,
                IfdTv::Long(vec![u32::try_from(bad_rps_off).unwrap()]),
            )
            .unwrap();
        nav_ifd
            .set_tag(
                u16::try_from(tag_ids::INTEROPERABILITYIFD).unwrap(),
                IfdTv::Long(vec![u32::try_from(bad_rps_off).unwrap()]),
            )
            .unwrap();
        nav_ifd.write_directory().unwrap();

        // Dir 1: bad (w=0)
        nav_ifd
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTv::Long(vec![0]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTv::Long(vec![1]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTv::Short(vec![8]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTv::Short(vec![1]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTv::Long(vec![8]))
            .unwrap();
        nav_ifd
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTv::Long(vec![1]))
            .unwrap();
        nav_ifd.write_directory().unwrap();
        let nav_bytes = nav_ifd.into_io().into_vec();

        let mut nav = TiffFile::open(MemIo::read_only(nav_bytes), "r").unwrap();
        assert_eq!(nav.current_directory(), Some(0));
        let dir0_off = nav.current_dir_offset();
        assert!(!nav.read_directory().unwrap());
        assert_eq!(nav.current_directory(), Some(0));
        assert_eq!(nav.current_dir_offset(), dir0_off);
        assert!(nav.set_directory(1).is_err());
        assert_eq!(nav.current_directory(), Some(0));
        assert!(
            nav.set_sub_directory_in_domain(bad_rps_off, FieldDomain::Main)
                .is_err()
        );
        assert_eq!(nav.current_directory(), Some(0));
        assert!(nav.read_sub_ifd(0).is_err());
        assert_eq!(nav.current_directory(), Some(0));
        assert!(nav.read_exif_directory().is_err());
        assert_eq!(nav.current_directory(), Some(0));
        assert!(nav.read_gps_directory().is_err());
        assert_eq!(nav.current_directory(), Some(0));
        assert!(nav.read_interoperability_directory().is_err());
        assert_eq!(nav.current_directory(), Some(0));
        assert_eq!(
            nav.get_field(tag_ids::IMAGEWIDTH)
                .and_then(|v| v.first_u64()),
            Some(4)
        );
        // Switch to good Exif sub-directory, fail set_directory(1), and verify rollback to Exif.
        nav.set_sub_directory_in_domain(good_exif_off, FieldDomain::Exif)
            .unwrap();
        assert_eq!(nav.current_dir_offset(), good_exif_off);
        assert_eq!(nav.state.tags.domain(), FieldDomain::Exif);
        assert!(nav.set_directory(1).is_err());
        assert_eq!(nav.current_dir_offset(), good_exif_off);
        assert_eq!(nav.state.tags.domain(), FieldDomain::Exif);

        // 2. S1-T09-CONF-W3A2-003: 'r+D' write_encoded_strip syncs striles & preserves untouched strip.
        let mut d_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        d_w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        d_w.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
        d_w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        d_w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        d_w.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        d_w.write_encoded_strip(0, &[1u8; 8]).unwrap();
        d_w.write_encoded_strip(1, &[2u8; 8]).unwrap();
        let d_bytes = d_w.close().unwrap().into_vec();

        let mut rp_d = TiffFile::open(MemIo::from_vec(d_bytes), "r+D").unwrap();
        assert_eq!(rp_d.write_encoded_strip(0, &[9u8; 8]).unwrap(), 8);
        let len_after_s0 = rp_d.current_io_len().unwrap();
        rp_d.checkpoint_directory().unwrap();
        let d_bytes2 = rp_d.close().unwrap().into_vec();
        let mut r_check = TiffFile::open(MemIo::read_only(d_bytes2.clone()), "r").unwrap();
        let mut s_out = [0u8; 8];
        r_check.read_encoded_strip(0, &mut s_out).unwrap();
        assert_eq!(s_out, [9u8; 8]);
        r_check.read_encoded_strip(1, &mut s_out).unwrap();
        assert_eq!(s_out, [2u8; 8]);
        assert!(len_after_s0 >= 8);

        // Also verify 'r+D' write_scanline.
        let mut rp_d2 = TiffFile::open(MemIo::from_vec(d_bytes2), "r+D").unwrap();
        rp_d2.write_scanline(&[5u8; 4], 0, 0).unwrap();
        rp_d2.write_scanline(&[6u8; 4], 1, 0).unwrap();
        let d_bytes3 = rp_d2.close().unwrap().into_vec();
        let mut r_check2 = TiffFile::open(MemIo::read_only(d_bytes3), "r").unwrap();
        r_check2.read_encoded_strip(0, &mut s_out).unwrap();
        assert_eq!(s_out, [5, 5, 5, 5, 6, 6, 6, 6]);
        r_check2.read_encoded_strip(1, &mut s_out).unwrap();
        assert_eq!(s_out, [2u8; 8]);

        // 3. S1-T09-CONF-W3A2-004: 'a' append mode on 0-byte and existing multi-IFD streams.
        let mut app_empty = TiffFile::open(MemIo::new(), "a").unwrap();
        app_empty.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        app_empty.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        app_empty.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        app_empty
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        app_empty.write_encoded_strip(0, &[10, 20, 30, 40]).unwrap();
        let one_ifd_bytes = app_empty.close().unwrap().into_vec();

        let app_big = TiffFile::open(MemIo::new(), "a8b").unwrap();
        assert!(app_big.is_bigtiff());

        let mut app_ext = TiffFile::open(MemIo::from_vec(one_ifd_bytes), "a").unwrap();
        app_ext.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        app_ext.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        app_ext.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        app_ext.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        app_ext.write_encoded_strip(0, &[99u8; 8]).unwrap();
        let two_ifd_bytes = app_ext.close().unwrap().into_vec();

        let mut r_two = TiffFile::open(MemIo::read_only(two_ifd_bytes), "r").unwrap();
        assert_eq!(r_two.number_of_directories().unwrap(), 2);
        assert_eq!(
            r_two
                .get_field(tag_ids::IMAGEWIDTH)
                .and_then(|v| v.first_u64()),
            Some(4)
        );
        let mut px4 = [0u8; 4];
        r_two.read_encoded_strip(0, &mut px4).unwrap();
        assert_eq!(px4, [10, 20, 30, 40]);
        assert!(r_two.read_directory().unwrap());
        assert_eq!(
            r_two
                .get_field(tag_ids::IMAGEWIDTH)
                .and_then(|v| v.first_u64()),
            Some(8)
        );
        let mut px8 = [0u8; 8];
        r_two.read_encoded_strip(0, &mut px8).unwrap();
        assert_eq!(px8, [99u8; 8]);

        // 4. SAFE-S1T14-W3R-001: commit_encoded_strile checks set_strile BEFORE EOF write.
        let mut c_tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        c_tf.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        c_tf.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        c_tf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        c_tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        c_tf.write_check(false).unwrap();
        let io_len_before = c_tf.ifd_file.io().len().unwrap();
        c_tf.state.layout.arrays = StrileArrays::new();
        assert!(c_tf.commit_encoded_strile(0, &[1, 2, 3, 4]).is_err());
        assert_eq!(c_tf.ifd_file.io().len().unwrap(), io_len_before);

        // 5. SAFE-S1T14-W3R-003: reload_active_directory_opts set_tracker_checked & defer rollback.
        let mut many_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        many_w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        many_w.set_field_u32(tag_ids::IMAGELENGTH, 128).unwrap();
        many_w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        many_w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        many_w.set_field_u32(tag_ids::ROWSPERSTRIP, 1).unwrap();
        for s in 0..128 {
            many_w.write_encoded_strip(s, &[1u8; 4]).unwrap();
        }
        let many_bytes = many_w.close().unwrap().into_vec();
        // 128 strips => 2 * 128 * 8 = 2048 B persistent arrays (> 2000 B cumulated cap).
        let low_cum_res = TiffFile::open_with_options(
            MemIo::read_only(many_bytes.clone()),
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(2000),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        );
        assert_eq!(err_kind(low_cum_res), "AllocationLimitExceeded");

        let mut def_rb = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(2200),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        def_rb.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        def_rb.set_field_u32(tag_ids::IMAGELENGTH, 64).unwrap();
        def_rb.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        def_rb.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        def_rb.set_field_u32(tag_ids::ROWSPERSTRIP, 1).unwrap();
        let rem_def = def_rb.tracker().remaining_cumulated().unwrap();
        // Reserve just enough that staged_layout (1024B) + committed_strips (64B) fit,
        // while sync_state_to_ifd_file / ifd_file.defer_strile_array_writing runs out of budget.
        let hold_def = def_rb
            .tracker_arc()
            .try_alloc_owned(rem_def - 1100)
            .unwrap();
        assert!(def_rb.defer_strile_array_writing().is_err());
        assert_eq!(def_rb.state.committed_strips_res.bytes(), 0);
        drop(hold_def);
        // Classic defer fails if called a second time after starting; verify rollback via second call.
        let mut def_ok = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        def_ok.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        def_ok.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        def_ok.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        def_ok.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        def_ok.set_field_u32(tag_ids::ROWSPERSTRIP, 1).unwrap();
        def_ok.defer_strile_array_writing().unwrap();
        assert!(def_ok.state.deferred_strile_mode);
        assert_eq!(def_ok.state.committed_strips.len(), 8);

        // 6. SAFE-S1T14-W3R-004: write_scanline auto-grow full rollback on both pre-alloc & post-alloc errors.
        let mut ag1 = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        ag1.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        ag1.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
        ag1.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        ag1.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        let rem1 = ag1.tracker().remaining_cumulated().unwrap();
        let hold1 = ag1.tracker_arc().try_alloc_owned(rem1 - 4).unwrap();
        assert_eq!(
            err_kind(ag1.write_scanline(&[1, 2, 3, 4], 0, 0)),
            "AllocationLimitExceeded"
        );
        assert_eq!(ag1.state.layout.image_length, 0);
        assert_eq!(ag1.get_field(tag_ids::IMAGELENGTH), None);
        assert_eq!(ag1.rgba_header().height, 0);
        assert!(!ag1.state.layout.arrays.is_allocated());
        assert!(!ag1.state.auto_grow_image_length);
        drop(hold1);

        // Post-alloc grow error (writes 4 rows cleanly, fails growing on row 4).
        for r in 0..4 {
            ag1.write_scanline(&[u8::try_from(r + 1).unwrap(); 4], r, 0)
                .unwrap();
        }
        let rem2 = ag1.tracker().remaining_cumulated().unwrap();
        let hold2 = ag1.tracker_arc().try_alloc_owned(rem2 - 16).unwrap();
        assert_eq!(
            err_kind(ag1.write_scanline(&[9; 4], 4, 0)),
            "AllocationLimitExceeded"
        );
        assert_eq!(ag1.state.layout.image_length, 4);
        assert_eq!(
            ag1.get_field(tag_ids::IMAGELENGTH)
                .and_then(|v| v.first_u64()),
            Some(4)
        );
        assert_eq!(ag1.rgba_header().height, 4);
        assert_eq!(ag1.state.layout.arrays.len(), 1);
        assert_eq!(ag1.state.committed_strips.len(), 1);
        drop(hold2);

        // 7. SAFE-S1T14-W3R-006: load_or_build_cached_strile_tag reserves before build & never poisons OnceLock.
        let r_cache = TiffFile::open_with_options(
            MemIo::read_only(many_bytes.clone()),
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(16_384),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let rem_c = r_cache.tracker().remaining_cumulated().unwrap();
        let hold_c = r_cache.tracker_arc().try_alloc_owned(rem_c).unwrap();
        assert!(r_cache.get_field(tag_ids::STRIPOFFSETS).is_none());
        assert!(r_cache.state.cached_strile_offsets.get().is_none());
        drop(hold_c);
        assert!(r_cache.get_field(tag_ids::STRIPOFFSETS).is_some());

        let d_cache = TiffFile::open_with_options(
            MemIo::read_only(many_bytes),
            "rD",
            OpenOptions {
                max_cumulated_mem_alloc: Some(16_384),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let rem_dc = d_cache.tracker().remaining_cumulated().unwrap();
        let hold_dc = d_cache.tracker_arc().try_alloc_owned(rem_dc).unwrap();
        assert!(d_cache.get_field(tag_ids::STRIPOFFSETS).is_none());
        assert!(d_cache.state.cached_strile_offsets.get().is_none());
        drop(hold_dc);
        assert!(d_cache.get_field(tag_ids::STRIPOFFSETS).is_some());
    }

    #[test]
    fn wave3a_stage2b_perf_setters_defaults_and_direct_scanline() {
        use crate::MemIo;
        // 1. SAFE-S1T14-W3R-005: set_fax_fill_func / set_field / unset_field cache invalidation.
        let mut cc_tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        cc_tf.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
        cc_tf.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        cc_tf.set_field_u16(tag_ids::BITSPERSAMPLE, 1).unwrap();
        cc_tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        cc_tf
            .set_field_u16(tag_ids::COMPRESSION, compression::CCITT_FAX3)
            .unwrap();
        cc_tf.state.buf_state = StripBufState::ReadStrip(0);
        cc_tf.state.codec_decode_ready = true;
        cc_tf.state.codec_encode_ready = true;
        let _ = cc_tf.ensure_slice_codec_ctx();
        cc_tf.set_fax_fill_func(Some(noop_fax_fill)).unwrap();
        noop_fax_fill(&mut [0u8; 1], &[], 0);
        assert_eq!(cc_tf.state.buf_state, StripBufState::Empty);
        assert!(!cc_tf.state.codec_decode_ready);
        assert!(!cc_tf.state.codec_encode_ready);
        assert!(cc_tf.state.cached_slice_ctx.is_none());

        cc_tf.state.buf_state = StripBufState::ReadStrip(0);
        cc_tf.state.codec_decode_ready = true;
        cc_tf.state.codec_encode_ready = true;
        let _ = cc_tf.ensure_slice_codec_ctx();
        cc_tf.set_field_u32(tag_ids::GROUP3OPTIONS, 1).unwrap();
        assert_eq!(cc_tf.state.buf_state, StripBufState::Empty);
        assert!(!cc_tf.state.codec_decode_ready);
        assert!(!cc_tf.state.codec_encode_ready);
        assert!(cc_tf.state.cached_slice_ctx.is_none());

        cc_tf.state.buf_state = StripBufState::ReadStrip(0);
        cc_tf.state.codec_decode_ready = true;
        cc_tf.state.codec_encode_ready = true;
        let _ = cc_tf.ensure_slice_codec_ctx();
        assert!(cc_tf.unset_field(tag_ids::GROUP3OPTIONS));
        assert_eq!(cc_tf.state.buf_state, StripBufState::Empty);
        assert!(!cc_tf.state.codec_decode_ready);
        assert!(!cc_tf.state.codec_encode_ready);
        assert!(cc_tf.state.cached_slice_ctx.is_none());

        // 2. PERF-S1T10-W3R-001 & W3R-002: scalar setters, get_field_defaulted fast path, merge_field_info.
        let mut s_tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        for w in [16u32, 32, 64] {
            s_tf.set_field_u32(tag_ids::IMAGEWIDTH, w).unwrap();
        }
        s_tf.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        s_tf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        s_tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
        s_tf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
            .unwrap();
        s_tf.set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
            .unwrap();
        s_tf.set_field_u64(tag_ids::IMAGEDEPTH, 4).unwrap();
        assert_eq!(s_tf.rgba_header().image_depth, 4);
        s_tf.set_field_rational(tag_ids::XRESOLUTION, Rational::new(300, 1))
            .unwrap();
        s_tf.set_field_rational(tag_ids::XRESOLUTION, Rational::new(600, 1))
            .unwrap();
        s_tf.set_field_f64(tag_ids::YRESOLUTION, 150.0).unwrap();
        assert_eq!(
            s_tf.get_field(tag_ids::IMAGEWIDTH)
                .and_then(|v| v.first_u64()),
            Some(64)
        );
        assert_eq!(
            s_tf.get_field(tag_ids::XRESOLUTION),
            Some(Cow::Owned(TagValue::Rationals(vec![Rational::new(600, 1)])))
        );
        assert_eq!(
            s_tf.get_field_defaulted(tag_ids::ORIENTATION)
                .and_then(|v| v.first_u64()),
            Some(1)
        );
        assert_eq!(
            s_tf.get_field_defaulted(tag_ids::FILLORDER)
                .and_then(|v| v.first_u64()),
            Some(1)
        );
        assert!(
            s_tf.get_field_defaulted(tag_ids::TRANSFERFUNCTION)
                .is_some()
        );

        // Idempotent merge_field_info fast path preserves Arc identity.
        let reg_ptr = Arc::as_ptr(&s_tf.registry);
        assert_eq!(s_tf.merge_field_info(&[]), 0);
        assert_eq!(Arc::as_ptr(&s_tf.registry), reg_ptr);

        // 3. S1-T19-CONF-W3A2-002: sync_ycbcr_upsampled works when subsampling == [1, 1].
        let mut y_tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        y_tf.set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
            .unwrap();
        y_tf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::YCbCr as u16)
            .unwrap();
        y_tf.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![1, 1]))
            .unwrap();
        y_tf.set_codec_option(
            tag_ids::JPEGCOLORMODE,
            CodecOptionValue::I32(crate::codecs::jpeg::JPEGCOLORMODE_RGB),
        )
        .unwrap();
        assert!(y_tf.state.layout.is_upsampled);

        // 4. SAFE-S1T20-W3R-003: ColorMap populated only on Palette && bps <= 8.
        let cmap_entries = vec![0u16; 256 * 3];
        y_tf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
            .unwrap();
        y_tf.set_field_u16(tag_ids::COMPRESSION, compression::NONE)
            .unwrap();
        y_tf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        y_tf.set_field(tag_ids::COLORMAP, TagValue::Shorts(cmap_entries.clone()))
            .unwrap();
        assert!(y_tf.rgba_header().color_map.is_none());
        y_tf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Palette as u16)
            .unwrap();
        assert!(y_tf.rgba_header().color_map.is_some());
        y_tf.set_field_u16(tag_ids::BITSPERSAMPLE, 16).unwrap();
        assert!(y_tf.rgba_header().color_map.is_none());

        // 5. SAFE-S1T20-W3R-001: reserve_zeroed_with_tracker checks existing buffer capacity.
        let rz_tracker = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(64),
            ..OpenOptions::default()
        });
        let mut cap_vec = Vec::<u8>::with_capacity(64);
        assert_eq!(
            err_kind(reserve_zeroed_with_tracker(&rz_tracker, &mut cap_vec, 8)),
            "AllocationLimitExceeded"
        );

        // 6. PERF-S1T14-W3R-001: direct mapped read_scanline fast path for rps=1, rps>1, and Separate.
        for (rps, planar) in [
            (1u32, PlanarConfig::Contig),
            (3u32, PlanarConfig::Contig),
            (2u32, PlanarConfig::Separate),
        ] {
            let spp = 3u16;
            let h = 6u32;
            let w = 5u32;
            let mut dw = TiffFile::create(
                MemIo::new(),
                ContainerFormat::classic_le(),
                OpenOptions::default(),
            )
            .unwrap();
            dw.set_field_u32(tag_ids::IMAGEWIDTH, w).unwrap();
            dw.set_field_u32(tag_ids::IMAGELENGTH, h).unwrap();
            dw.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
            dw.set_field_u16(tag_ids::SAMPLESPERPIXEL, spp).unwrap();
            dw.set_field_u16(tag_ids::PLANARCONFIG, planar as u16)
                .unwrap();
            dw.set_field_u32(tag_ids::ROWSPERSTRIP, rps).unwrap();
            let rb = dw.scanline_size().unwrap();
            let planes = if planar == PlanarConfig::Separate {
                spp
            } else {
                1
            };
            for sample in 0..planes {
                for r in 0..h {
                    let row_data: Vec<u8> = (0..rb)
                        .map(|c| {
                            u8::try_from((r as usize * 13 + c + sample as usize * 7) % 251).unwrap()
                        })
                        .collect();
                    dw.write_scanline(&row_data, r, sample).unwrap();
                }
            }
            let bytes = dw.close().unwrap().into_vec();
            let mut dr_fast = TiffFile::open(MemIo::read_only(bytes.clone()), "rc").unwrap();
            let mut dr_slow = TiffFile::open(MemIo::read_only(bytes), "rmc").unwrap();
            let mut row_fast = vec![0u8; rb];
            let mut row_slow = vec![0u8; rb];
            for sample in 0..planes {
                for r in 0..h {
                    let nf = dr_fast.read_scanline(&mut row_fast, r, sample).unwrap();
                    let ns = dr_slow.read_scanline(&mut row_slow, r, sample).unwrap();
                    assert_eq!(nf, rb);
                    assert_eq!(nf, ns);
                    assert_eq!(row_fast, row_slow);
                }
            }
            assert!(is_direct_active(&dr_fast.state.direct_scanline));
            assert!(!is_direct_unsupported(&dr_fast.state.direct_scanline));
            assert!(is_read_strip_direct(dr_fast.state.buf_state));
            assert!(!is_direct_active(&dr_slow.state.direct_scanline));
            assert!(is_direct_unsupported(&dr_slow.state.direct_scanline));
            assert!(!is_read_strip_direct(dr_slow.state.buf_state));
            assert!(
                dr_fast
                    .read_scanline(&mut row_fast[..rb - 1], 0, 0)
                    .is_err()
            );
            assert!(dr_fast.read_scanline(&mut row_fast, h, 0).is_err());
        }
    }

    #[test]
    fn cov2_raster_io_gaps_and_scalar_validation() {
        use crate::io::{CustomIo, MemIo};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct VanishingMmapIo {
            bytes: Vec<u8>,
            mmap_calls: AtomicUsize,
        }
        impl TiffIo for VanishingMmapIo {
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
                let s = usize::try_from(offset).unwrap();
                buf.copy_from_slice(&self.bytes[s..s + buf.len()]);
                Ok(())
            }
            fn write_at(&mut self, _offset: u64, _buf: &[u8]) -> Result<()> {
                Err(TiffError::ReadOnly)
            }
            fn len(&self) -> Result<u64> {
                Ok(self.bytes.len() as u64)
            }
            fn truncate(&mut self, _len: u64) -> Result<()> {
                Err(TiffError::ReadOnly)
            }
            fn flush(&mut self) -> Result<()> {
                Ok(())
            }
            fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
                if self.mmap_calls.fetch_add(1, Ordering::Relaxed) >= 1 {
                    return None;
                }
                let s = usize::try_from(offset).unwrap();
                self.bytes.get(s..s + len)
            }
        }

        // 1. Test helper arms & CovMockCodec trait method + rollback_vec_owned shrink fail.
        assert_eq!(strile_tag_value_bytes(&TagValue::Longs(vec![1, 2])), 8);
        assert_eq!(error_kind(&TiffError::CorruptIfd(String::new())), "Other");
        assert!(crate::codecs::Codec::supports_predictor(
            &CovMockCodec::new(compression::LZW)
        ));

        let tr_shrink = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4),
            ..OpenOptions::default()
        });
        let mut shrink_v = Vec::<u8>::with_capacity(64);
        let mut shrink_res = OwnedAllocReservation::zero(Arc::new(tr_shrink));
        rollback_vec_owned(&mut shrink_v, &mut shrink_res, 0, 16);
        assert_eq!(shrink_v.capacity(), 0);
        assert_eq!(shrink_res.bytes(), 0);

        // 2. Open modes: "wm" (disable_mmap on create), "a" (empty, existing, failing io.len()).
        let wm = TiffFile::open(MemIo::from_vec(vec![0xFF; 16]), "wm").unwrap();
        assert!(wm.mode().disable_mmap);
        let app_empty = TiffFile::open(MemIo::new(), "a").unwrap();
        assert!(app_empty.has_active_ifd());
        let mut seed = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        seed.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        seed.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        seed.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        seed.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        seed.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        seed.write_encoded_strip(0, &[1u8; 8]).unwrap();
        let seed_bytes = seed.close().unwrap().into_vec();
        let app_nonempty = TiffFile::open(MemIo::from_vec(seed_bytes.clone()), "a").unwrap();
        assert!(app_nonempty.has_active_ifd());
        let err_len_io = CustomIo::from_callbacks(
            |_, _| Ok(()),
            || Err(TiffError::Io(String::from("injected len err"))),
        );
        err_len_io.read_at(0, &mut []).unwrap();
        assert_eq!(err_kind(TiffFile::open(err_len_io, "a")), "Io");

        // 3. !has_active_ifd() checks across read/write/navigation methods.
        let mut rh = TiffFile::open(MemIo::read_only(seed_bytes.clone()), "rh").unwrap();
        assert!(!rh.has_active_ifd());
        let mut tmp_buf = [0u8; 8];
        let mut tmp_vec = Vec::new();
        assert_eq!(err_kind(rh.read_sub_ifd(0)), "InvalidParameter");
        assert_eq!(err_kind(rh.read_exif_directory()), "InvalidParameter");
        assert_eq!(err_kind(rh.read_gps_directory()), "InvalidParameter");
        assert_eq!(
            err_kind(rh.read_interoperability_directory()),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(rh.read_encoded_strip(0, &mut tmp_buf)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(rh.read_raw_strip(0, &mut tmp_buf)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(rh.read_encoded_tile(0, &mut tmp_buf)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(rh.read_raw_tile(0, &mut tmp_buf)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(rh.read_scanline(&mut tmp_buf, 0, 0)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(rh.read_decoded_strip_into(0, &mut tmp_vec)),
            "InvalidParameter"
        );

        let mut no_ifd_w = TiffFile::open(MemIo::from_vec(seed_bytes.clone()), "r+").unwrap();
        no_ifd_w.unlink_directory(0).unwrap();
        assert!(!no_ifd_w.has_active_ifd());
        assert_eq!(
            err_kind(no_ifd_w.checkpoint_directory()),
            "InvalidParameter"
        );
        assert_eq!(err_kind(no_ifd_w.rewrite_directory()), "InvalidParameter");
        assert_eq!(err_kind(no_ifd_w.write_directory()), "InvalidParameter");
        assert_eq!(
            err_kind(no_ifd_w.write_custom_directory()),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(no_ifd_w.defer_strile_array_writing()),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(no_ifd_w.force_strile_array_writing()),
            "InvalidParameter"
        );
        assert_eq!(err_kind(no_ifd_w.write_check(false)), "InvalidParameter");
        assert_eq!(
            err_kind(no_ifd_w.write_scanline(&tmp_buf, 0, 0)),
            "InvalidParameter"
        );

        // 4. Scalar setters validation + ScalarArg::as_u64 + rollback_failed_codec_option + get_field_defaulted_budgeted.
        let mut ro = TiffFile::open(MemIo::read_only(seed_bytes.clone()), "r").unwrap();
        assert_eq!(
            err_kind(ro.set_field_u16(tag_ids::IMAGEWIDTH, 4)),
            "ReadOnly"
        );
        ro.set_field_u16(tag_ids::PERSAMPLE, 1).unwrap();
        assert_eq!(
            ro.get_field(tag_ids::PERSAMPLE).as_deref(),
            Some(&TagValue::Shorts(vec![1]))
        );
        assert!(!ro.state.tags_dirty);
        assert_eq!(ro.persample_mode(), PerSampleMode::Multi);
        ro.set_field(tag_ids::PERSAMPLE, TagValue::Shorts(vec![0]))
            .unwrap();
        assert_eq!(ro.persample_mode(), PerSampleMode::Merged);
        assert_eq!(
            err_kind(ro.set_field_u16(tag_ids::PERSAMPLE, 99)),
            "InvalidTag"
        );
        assert_eq!(
            err_kind(ro.set_codec_option(tag_ids::PERSAMPLE, CodecOptionValue::I32(1))),
            "InvalidTag"
        );
        assert_eq!(
            err_kind(ro.set_field_rational(tag_ids::JPEGCOLORMODE, Rational::new(1, 1))),
            "InvalidTag"
        );
        assert_eq!(
            err_kind(ro.set_field_u64(tag_ids::PIXARLOGQUALITY, u64::MAX)),
            "InvalidParameter"
        );

        let mut sc = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::STRIPOFFSETS, 0)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::IMAGEWIDTH, 0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::IMAGEWIDTH, 4.0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::IMAGELENGTH, 0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::IMAGELENGTH, 4.0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::IMAGEDEPTH, 0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::IMAGEDEPTH, 1.0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::TILEWIDTH, 0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::TILEWIDTH, 7)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::TILEWIDTH, 16.0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::TILELENGTH, 0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::TILELENGTH, 7)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::TILELENGTH, 16.0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::TILEDEPTH, 0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::TILEDEPTH, 1.0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sc.set_field_u32(tag_ids::ROWSPERSTRIP, 0)),
            "InvalidTag"
        );
        assert_eq!(
            err_kind(sc.set_field_u16(tag_ids::SAMPLESPERPIXEL, 0)),
            "InvalidTag"
        );
        assert_eq!(
            err_kind(sc.set_field_u16(tag_ids::BITSPERSAMPLE, 0)),
            "InvalidTag"
        );
        let too_big_u16 = u64::from(u16::MAX) + 1;
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::COMPRESSION, too_big_u16)),
            "InvalidTag"
        );
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::PHOTOMETRIC, too_big_u16)),
            "InvalidTag"
        );
        assert!(sc.set_field_u16(tag_ids::PHOTOMETRIC, 999).is_err());
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::PLANARCONFIG, too_big_u16)),
            "InvalidTag"
        );
        assert!(sc.set_field_u16(tag_ids::PLANARCONFIG, 99).is_err());
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::FILLORDER, too_big_u16)),
            "InvalidTag"
        );
        assert!(sc.set_field_u16(tag_ids::FILLORDER, 99).is_err());
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::SAMPLEFORMAT, too_big_u16)),
            "InvalidTag"
        );
        assert!(sc.set_field_u16(tag_ids::SAMPLEFORMAT, 99).is_err());
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::PREDICTOR, too_big_u16)),
            "InvalidTag"
        );
        assert!(sc.set_field_u16(tag_ids::PREDICTOR, 99).is_err());
        assert_eq!(
            err_kind(sc.set_field_u16(tag_ids::YCBCRSUBSAMPLING, 2)),
            "InvalidTag"
        );
        // Unknown / explicit non-fast tag via scalar + get_field_defaulted_budgeted (L1044).
        sc.set_field_rational(tag_ids::XRESOLUTION, Rational::new(300, 1))
            .unwrap();
        assert_eq!(
            sc.get_field_defaulted_budgeted(tag_ids::XRESOLUTION)
                .unwrap()
                .as_deref(),
            Some(&TagValue::Rationals(vec![Rational::new(300, 1)]))
        );
        // ScalarArg::as_u64 + rollback_failed_codec_option on LZW/LERC/JPEG/Mock.
        sc.set_field_u16(tag_ids::COMPRESSION, compression::LZW)
            .unwrap();
        sc.set_field_u64(tag_ids::PREDICTOR, 2).unwrap();
        sc.set_field_u16(tag_ids::COMPRESSION, compression::NONE)
            .unwrap();
        sc.register_raster_codec(55_581, "reject_g3_scalar", || {
            Box::new(CovMockCodec::new(55_581))
        });
        sc.set_field_u16(tag_ids::COMPRESSION, 55_581).unwrap();
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::GROUP3OPTIONS, 99)),
            "InvalidParameter"
        );
        assert!(sc.get_field(tag_ids::GROUP3OPTIONS).is_none());
        sc.set_field_u16(tag_ids::COMPRESSION, compression::NONE)
            .unwrap();
        sc.set_field_u32(tag_ids::GROUP3OPTIONS, 1).unwrap();
        sc.set_field_u16(tag_ids::COMPRESSION, 55_581).unwrap();
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::GROUP3OPTIONS, 99)),
            "InvalidParameter"
        );
        assert_eq!(
            sc.get_field(tag_ids::GROUP3OPTIONS)
                .and_then(|v| v.first_u64()),
            Some(1)
        );
        sc.set_field_u16(tag_ids::COMPRESSION, compression::LERC)
            .unwrap();
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::LERC_MAXZERROR, -1.0)),
            "InvalidParameter"
        );
        sc.set_field_f64(tag_ids::LERC_MAXZERROR, 0.5).unwrap();

        sc.set_field_u64(tag_ids::COMPRESSION, u64::from(compression::JPEG))
            .unwrap();
        sc.set_field_u16(tag_ids::JPEGQUALITY, 85).unwrap();
        assert_eq!(
            err_kind(sc.set_field_u64(tag_ids::JPEGQUALITY, 999)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(sc.set_field_f64(tag_ids::JPEGQUALITY, 999.0)),
            "InvalidParameter"
        );

        // 5. BigTIFF deferred get_field (STRIPOFFSETS + STRIPBYTECOUNTS) + non-FAX post_decode_tags.
        let mut big_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::bigtiff_le(),
            OpenOptions::default(),
        )
        .unwrap();
        big_w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        big_w.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        big_w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        big_w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        big_w.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        big_w.write_encoded_strip(0, &[0x33u8; 8]).unwrap();
        let big_bytes = big_w.close().unwrap().into_vec();
        let big_def = TiffFile::open(MemIo::read_only(big_bytes), "rD").unwrap();
        assert!(is_borrowed_long8s(
            big_def.get_field(tag_ids::STRIPOFFSETS).as_ref()
        ));
        assert!(is_borrowed_long8s(
            big_def.get_field(tag_ids::STRIPBYTECOUNTS).as_ref()
        ));

        let mut pd = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        pd.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        pd.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        pd.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        pd.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        pd.register_raster_codec(55_580, "post_dec_tag", || {
            let mut m = CovMockCodec::new(55_580);
            m.post_decode_tags = vec![(tag_ids::SOFTWARE, TagValue::Ascii(String::from("ok")))];
            Box::new(m)
        });
        pd.set_field_u16(tag_ids::COMPRESSION, 55_580).unwrap();
        pd.write_encoded_strip(0, &[1u8; 4]).unwrap();
        let pd_bytes = pd.close().unwrap().into_vec();
        let mut pd_r = TiffFile::open(MemIo::read_only(pd_bytes), "r").unwrap();
        pd_r.register_raster_codec(55_580, "post_dec_tag", || {
            let mut m = CovMockCodec::new(55_580);
            m.post_decode_tags = vec![
                (tag_ids::BADFAXLINES, TagValue::Longs(vec![1])),
                (tag_ids::SOFTWARE, TagValue::Ascii(String::from("ok"))),
            ];
            Box::new(m)
        });
        let mut pd_out = [0u8; 4];
        assert_eq!(pd_r.read_encoded_strip(0, &mut pd_out).unwrap(), 4);
        assert_eq!(
            pd_r.get_field(tag_ids::SOFTWARE).as_deref(),
            Some(&TagValue::Ascii(String::from("ok")))
        );

        // 6. try_read_scanline_direct flush_data + vanishing mapped_slice + write_scanline overflow/rollback.
        let mut s4 = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        s4.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        s4.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
        s4.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        s4.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        s4.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        s4.write_encoded_strip(0, &[5u8; 8]).unwrap();
        s4.write_encoded_strip(1, &[6u8; 8]).unwrap();
        let s4_bytes = s4.close().unwrap().into_vec();

        let mut rw_dir = TiffFile::open(MemIo::from_vec(s4_bytes.clone()), "r+").unwrap();
        rw_dir.write_scanline(&[9, 9, 9, 9], 2, 0).unwrap();
        let mut row0 = [0u8; 4];
        assert_eq!(rw_dir.read_scanline(&mut row0, 0, 0).unwrap(), 4);
        assert_eq!(row0, [5, 5, 5, 5]);

        let mut flush_fail_io = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        flush_fail_io.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        flush_fail_io
            .set_field_u32(tag_ids::IMAGELENGTH, 4)
            .unwrap();
        flush_fail_io
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        flush_fail_io
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        flush_fail_io
            .set_field_u32(tag_ids::ROWSPERSTRIP, 2)
            .unwrap();
        flush_fail_io.write_scanline(&[9; 4], 2, 0).unwrap();
        flush_fail_io.state.strip_buf.clear();
        assert_eq!(
            err_kind(flush_fail_io.read_scanline(&mut row0, 0, 0)),
            "InvalidDimensions"
        );
        drop(s4_bytes);

        let mut van_io = VanishingMmapIo {
            bytes: seed_bytes,
            mmap_calls: AtomicUsize::new(0),
        };
        assert_eq!(err_kind(van_io.write_at(0, &[0])), "ReadOnly");
        assert_eq!(err_kind(van_io.truncate(0)), "ReadOnly");
        van_io.flush().unwrap();
        let mut van = TiffFile::open(van_io, "r").unwrap();
        van.ifd_file.io().mmap_calls.store(0, Ordering::Relaxed);
        assert_eq!(van.read_scanline(&mut row0, 0, 0).unwrap(), 4);
        assert_eq!(van.read_scanline(&mut row0, 1, 0).unwrap(), 4);

        let mut ov_row = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ov_row.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        ov_row.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        ov_row.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        ov_row.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
        assert_eq!(
            err_kind(ov_row.write_scanline(&[1; 4], u32::MAX, 0)),
            "Overflow"
        );

        // write_check tracker exhaustion rollback with !arrays_allocated + pre-allocated auto_grow rollback with IFD sync.
        let mut wc_rb = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(2048),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        wc_rb.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        wc_rb.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        wc_rb.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        wc_rb.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        wc_rb.set_field_u32(tag_ids::ROWSPERSTRIP, 1).unwrap();
        let wc_rem = wc_rb.tracker().remaining_cumulated().unwrap();
        let wc_hold = wc_rb.tracker_arc().try_alloc_owned(wc_rem - 128).unwrap();
        assert_eq!(
            err_kind(wc_rb.write_check(false)),
            "AllocationLimitExceeded"
        );
        assert!(!wc_rb.state.layout.arrays.is_allocated());
        drop(wc_hold);

        let mut ag_ifd = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        ag_ifd.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        ag_ifd.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        ag_ifd.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        ag_ifd.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        for r in 0..2u32 {
            ag_ifd.write_scanline(&[7u8; 4], r, 0).unwrap();
        }
        assert!(ag_ifd.state.strile_arrays_initialized);
        // Trigger rollback_auto_grow_core -> needs_ifd_sync by tightening budget before growing beyond 2 strips.
        let rem_ag = ag_ifd.tracker().remaining_cumulated().unwrap();
        let hold_ag = ag_ifd.tracker_arc().try_alloc_owned(rem_ag - 8).unwrap();
        assert_eq!(
            err_kind(ag_ifd.write_scanline(&[8u8; 4], 2, 0)),
            "AllocationLimitExceeded"
        );
        assert_eq!(ag_ifd.state.layout.image_length, 2);
        drop(hold_ag);

        let mut d2 = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        d2.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        d2.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        d2.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        d2.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        d2.write_encoded_strip(0, &[1u8; 4]).unwrap();
        let d2_off = d2.write_directory().unwrap();
        d2.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        d2.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        d2.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        d2.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        d2.write_encoded_strip(0, &[2u8; 4]).unwrap();
        let d2_bytes = d2.close().unwrap().into_vec();

        // Trigger rollback_failed_navigation -> !restored -> reset_directory_state.
        let fail_after = Arc::new(AtomicUsize::new(usize::MAX));
        let nav_reads = Arc::new(AtomicUsize::new(0));
        let fail_after_r = Arc::clone(&fail_after);
        let nav_reads_r = Arc::clone(&nav_reads);
        let d2_arc = Arc::new(d2_bytes);
        let d2_len = d2_arc.len() as u64;
        let nav_io = CustomIo::from_callbacks(
            move |off, dst| {
                let n = nav_reads_r.fetch_add(1, Ordering::Relaxed);
                if n >= fail_after_r.load(Ordering::Acquire) {
                    return Err(TiffError::Io(String::from("injected nav fail")));
                }
                let s = usize::try_from(off).unwrap();
                dst.copy_from_slice(&d2_arc[s..s + dst.len()]);
                Ok(())
            },
            move || Ok(d2_len),
        );
        let mut nav_tf = TiffFile::open(nav_io, "r").unwrap();
        assert_ne!(d2_off, 0);
        let base_reads = nav_reads.load(Ordering::Relaxed);
        fail_after.store(base_reads + 1, Ordering::Release);
        assert_eq!(err_kind(nav_tf.set_directory(1)), "Io");

        // ScalarArg + set_field_scalar_inner allocation / writing_started paths.
        assert!(ScalarArg::F64(1.0).as_u64().is_none());
        assert!(
            ScalarArg::Rational(Rational::new(1, 1))
                .to_codec_option(tag_ids::PREDICTOR)
                .is_none()
        );
        assert_eq!(
            ScalarArg::U16(2).to_codec_option(tag_ids::PREDICTOR),
            Some(CodecOptionValue::I32(2))
        );

        let mut sf_cov = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(1024),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        sf_cov.set_field_u16(tag_ids::IMAGEWIDTH, 8).unwrap();
        sf_cov.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        sf_cov.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        sf_cov.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        sf_cov.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        assert_eq!(
            err_kind(sf_cov.set_field_f64(tag_ids::IMAGEWIDTH, 8.0)),
            "InvalidDimensions"
        );
        assert_eq!(
            err_kind(sf_cov.set_field_f64(tag_ids::COMPRESSION, 1.0)),
            "InvalidTag"
        );
        sf_cov
            .set_field_u16(tag_ids::COMPRESSION, compression::LZW)
            .unwrap();
        sf_cov.set_field_u32(tag_ids::PREDICTOR, 2).unwrap();
        sf_cov.set_field_u64(tag_ids::PREDICTOR, 2).unwrap();
        sf_cov
            .set_field_u16(tag_ids::COMPRESSION, compression::CCITT_FAX3)
            .unwrap();
        assert!(ScalarArg::F64(0.0).as_u32().is_none());
        sf_cov.set_field_u16(tag_ids::GROUP3OPTIONS, 0).unwrap();
        sf_cov.set_field_u64(tag_ids::GROUP3OPTIONS, 0).unwrap();
        assert_eq!(
            err_kind(sf_cov.set_field_f64(tag_ids::GROUP3OPTIONS, 0.0)),
            "InvalidParameter"
        );
        sf_cov
            .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
            .unwrap();
        sf_cov.set_field_u16(tag_ids::PREDICTOR, 1).unwrap();

        assert_eq!(
            err_kind(sf_cov.set_field_u16(tag_ids::PAGENUMBER, 1)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(sf_cov.set_field_u32(tag_ids::PAGENUMBER, 1)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(sf_cov.set_field_u64(tag_ids::PAGENUMBER, 1)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(sf_cov.set_field_f64(tag_ids::YCBCRCOEFFICIENTS, 1.0)),
            "InvalidParameter"
        );
        assert_eq!(
            err_kind(sf_cov.set_field_rational(tag_ids::WHITEPOINT, Rational::new(1, 3))),
            "InvalidParameter"
        );
        sf_cov.set_field_u64(31_777, 1).unwrap();

        // writing_started scalar checks (mutable vs immutable) + validate_write_scanline_ready edges.
        sf_cov.write_scanline(&[1u8; 8], 0, 0).unwrap();
        sf_cov.set_field_u16(tag_ids::ORIENTATION, 2).unwrap();
        assert_eq!(
            err_kind(sf_cov.set_field_u32(tag_ids::IMAGEWIDTH, 16)),
            "InvalidParameter"
        );

        let mut ws_err = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        assert_eq!(
            err_kind(ws_err.write_scanline(&[0u8; 4], 0, 0)),
            "InvalidDimensions"
        );
        ws_err.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
        ws_err.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
        ws_err.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        ws_err.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        ws_err.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        ws_err.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
        assert_eq!(
            err_kind(ws_err.write_scanline(&[0u8; 16], 0, 0)),
            "InvalidParameter"
        );
        let mut ws_codec_err = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ws_codec_err.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        ws_codec_err
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        ws_codec_err
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        assert_eq!(
            err_kind(ws_codec_err.write_scanline(&[0u8; 2], 0, 0)),
            "InvalidDimensions"
        );
        ws_codec_err
            .register_raster_codec(55_581, "tmp_cov", || Box::new(CovMockCodec::new(55_581)));
        ws_codec_err
            .set_field_u16(tag_ids::COMPRESSION, 55_581)
            .unwrap();
        ws_codec_err.unregister_codec(55_581).unwrap();
        assert_eq!(
            err_kind(ws_codec_err.write_scanline(&[0u8; 8], 0, 0)),
            "UnsupportedCodec"
        );

        // init_direct_scanline_ctx edge cases: odd complex bps, width=0, row_bytes overflow.
        let mut cx = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        cx.set_field_u32(tag_ids::IMAGEWIDTH, 2).unwrap();
        cx.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        cx.set_field_u16(tag_ids::BITSPERSAMPLE, 24).unwrap();
        cx.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        cx.set_field_u16(tag_ids::SAMPLEFORMAT, 6).unwrap();
        cx.write_encoded_strip(0, &[0u8; 6]).unwrap();
        let cx_bytes = cx.close().unwrap().into_vec();
        let mut cx_r = TiffFile::open(MemIo::read_only(cx_bytes), "r").unwrap();
        let mut cx_out = [0u8; 6];
        assert_eq!(cx_r.read_scanline(&mut cx_out, 0, 0).unwrap(), 6);

        let uncapped_arc = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let uncapped_mode = RasterOpenMode::parse("r", &OpenOptions::default()).unwrap();
        let mut dir_edge = DirectoryRasterState::blank(FieldDomain::Main, &uncapped_arc, false);
        dir_edge.uses_builtin_dump_codec = true;
        dir_edge.layout.image_width = 0;
        dir_edge.layout.image_length = 1;
        dir_edge.layout.rows_per_strip = 1;
        dir_edge.layout.bits_per_sample = 8;
        dir_edge.layout.samples_per_pixel = 1;
        dir_edge.layout.arrays.load(vec![0], vec![1], 1).unwrap();
        let assert_direct_unsupported = |st: DirectScanlineState| {
            assert_eq!(
                core::mem::discriminant(&st),
                core::mem::discriminant(&DirectScanlineState::Unsupported)
            );
        };
        assert_direct_unsupported(dir_edge.init_direct_scanline_ctx(
            &uncapped_mode,
            &OpenOptions::default(),
            ByteOrder::native(),
            true,
        ));

        // Direct state overflow & rollback_strile_arrays_len edge tests.
        let mut st_ov = DirectoryRasterState::blank(FieldDomain::Main, &uncapped_arc, false);
        st_ov.auto_grow_image_length = true;
        st_ov.layout.rows_per_strip = 3;
        st_ov.layout.image_length = 4;
        assert_eq!(
            err_kind(st_ov.prepare_write_strip_buf(0, usize::MAX)),
            "Overflow"
        );
        assert_eq!(
            err_kind(st_ov.write_row_into_strip_buf(&[], 2, 0, usize::MAX)),
            "Overflow"
        );
        assert_eq!(
            err_kind(st_ov.write_row_into_strip_buf(&[], 1, 0, (usize::MAX / 2) + 1)),
            "Overflow"
        );
        assert_eq!(
            err_kind(st_ov.finish_read_scanline_from_buf(&mut [], 0, 2, 0, usize::MAX)),
            "Overflow"
        );
        assert_eq!(
            err_kind(st_ov.finish_read_scanline_from_buf(&mut [], 0, 1, 0, (usize::MAX / 2) + 1)),
            "Overflow"
        );
        assert_eq!(
            err_kind(st_ov.finish_read_scanline_from_buf(&mut [0u8; 4], 0, 0, 0, 4)),
            "OutOfBounds"
        );

        let tight_arc = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(1),
            ..OpenOptions::default()
        }));
        let mut rb_state = DirectoryRasterState::blank(
            FieldDomain::Main,
            &Arc::new(AllocTracker::new(&OpenOptions::default())),
            false,
        );
        rb_state
            .layout
            .arrays
            .load(vec![10, 20], vec![4, 4], 2)
            .unwrap();
        rb_state.rollback_strile_arrays_len(&tight_arc, 2, 2);
        assert!(rb_state.layout.arrays.is_allocated());

        let mut chop_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        chop_w.set_field_u32(tag_ids::IMAGEWIDTH, 2048).unwrap();
        chop_w.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
        chop_w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        chop_w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        chop_w.set_field_u32(tag_ids::ROWSPERSTRIP, 16).unwrap();
        chop_w.write_encoded_strip(0, &vec![0u8; 32_768]).unwrap();
        let chop_bytes = chop_w.close().unwrap().into_vec();
        let mut chop_r = TiffFile::open(MemIo::read_only(chop_bytes), "r").unwrap();
        assert_eq!(
            chop_r.state.layout.arrays.state(),
            crate::strile::StrileState::Chopped
        );
        chop_r
            .state
            .layout
            .arrays
            .set_tracker(Arc::clone(&tight_arc));
        assert!(chop_r.get_field(tag_ids::STRIPOFFSETS).is_none());
        assert!(chop_r.get_field(tag_ids::STRIPBYTECOUNTS).is_none());
        let mut chop_sl = vec![0u8; 2048];
        assert_eq!(chop_r.read_scanline(&mut chop_sl, 0, 0).unwrap(), 2048);
        chop_r.state.rollback_strile_arrays_len(&tight_arc, 0, 1);
        assert!(!chop_r.state.layout.arrays.is_allocated());

        // stage_auto_grow_before_ifd tag rollback when committed_strips capacity fits & IMAGELENGTH tag alloc fails.
        let mut ag_tag_rb = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(2048),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        ag_tag_rb.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        ag_tag_rb.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
        ag_tag_rb.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        ag_tag_rb
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        ag_tag_rb.state.committed_strips.reserve(8);
        let ag_rem = ag_tag_rb.tracker().remaining_cumulated().unwrap();
        let ag_hold = ag_tag_rb.tracker_arc().try_alloc_owned(ag_rem - 2).unwrap();
        assert_eq!(
            err_kind(ag_tag_rb.write_scanline(&[1u8; 4], 0, 0)),
            "AllocationLimitExceeded"
        );
        drop(ag_hold);

        let mut tiled_sz = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tiled_sz.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
        tiled_sz.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
        tiled_sz.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        tiled_sz.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
        tiled_sz.set_field_u32(tag_ids::TILEDEPTH, 2).unwrap();
        tiled_sz.set_field_u16(tag_ids::FILLORDER, 2).unwrap();
        assert!(
            validate_scalar_layout_tag(tag_ids::ORIENTATION, ScalarArg::U16(1))
                .unwrap()
                .is_none()
        );
        assert_eq!(tiled_sz.state.default_strile_buffer_size().unwrap(), 32);

        // Additional region closure: L105, L136, L142, L1785-1798, L2605-2606, L2848-2851, L3659-3660, L3799, L3903, L4638, L4640, L4795.
        let mut ov_res = OwnedAllocReservation::zero(Arc::clone(&uncapped_arc));
        assert_eq!(
            err_kind(reserve_zeroed_with_tracker(
                &uncapped_arc,
                &mut Vec::<u32>::new(),
                usize::MAX
            )),
            "Overflow"
        );
        assert_eq!(
            err_kind(prepare_capacity_owned(usize::MAX, 1, 4, &mut ov_res)),
            "Overflow"
        );
        assert_eq!(
            err_kind(prepare_capacity_owned(0, usize::MAX, 4, &mut ov_res)),
            "Overflow"
        );

        assert!(
            sf_cov
                .get_field_defaulted_budgeted(tag_ids::GROUP3OPTIONS)
                .unwrap()
                .is_some()
        );

        // try_read_scanline_direct PlanarConfig::Separate + out-of-range sample fallback.
        let mut sep_dir = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        sep_dir.set_field_u32(tag_ids::IMAGEWIDTH, 2).unwrap();
        sep_dir.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        sep_dir.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        sep_dir.set_field_u16(tag_ids::SAMPLESPERPIXEL, 2).unwrap();
        sep_dir.set_field_u16(tag_ids::PLANARCONFIG, 2).unwrap();
        sep_dir.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        sep_dir.write_encoded_strip(0, &[10u8; 4]).unwrap();
        sep_dir.write_encoded_strip(1, &[20u8; 4]).unwrap();
        let sep_bytes = sep_dir.close().unwrap().into_vec();
        let mut sep_r = TiffFile::open(MemIo::read_only(sep_bytes), "r").unwrap();
        let mut sep_row = [0u8; 2];
        assert_eq!(sep_r.read_scanline(&mut sep_row, 1, 1).unwrap(), 2);
        assert_eq!(sep_row, [20, 20]);

        // rollback_failed_navigation when prev_off > 0 and prev_dir == None (set_sub_directory rollback fails).
        fail_after.store(usize::MAX, Ordering::Release);
        nav_tf.set_sub_directory(d2_off).unwrap();
        let base_reads2 = nav_reads.load(Ordering::Relaxed);
        fail_after.store(base_reads2 + 1, Ordering::Release);
        assert_eq!(err_kind(nav_tf.set_directory(1)), "Io");

        // Subsampled YCbCr partial write_encoded_strip (compute_write_encoded_strip_rows L1789-1798).
        let mut ycbcr_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ycbcr_w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        ycbcr_w.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
        ycbcr_w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        ycbcr_w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
        ycbcr_w.set_field_u16(tag_ids::PHOTOMETRIC, 6).unwrap();
        ycbcr_w
            .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
            .unwrap();
        ycbcr_w.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
        assert_eq!(
            err_kind(ycbcr_w.write_encoded_strip(0, &[0u8; 1])),
            "InvalidDimensions"
        );
        ycbcr_w.write_encoded_strip(0, &[0u8; 12]).unwrap();

        // Separate PlanarConfig write_scanline -> write_check Err (L3903).
        let mut sep_ws_err = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_cumulated_mem_alloc: Some(1024),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        sep_ws_err.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        sep_ws_err.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        sep_ws_err.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        sep_ws_err
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 2)
            .unwrap();
        sep_ws_err.set_field_u16(tag_ids::PLANARCONFIG, 2).unwrap();
        let sep_rem = sep_ws_err.tracker().remaining_cumulated().unwrap();
        let sep_hold = sep_ws_err.tracker_arc().try_alloc_owned(sep_rem).unwrap();
        assert_eq!(
            err_kind(sep_ws_err.write_scanline(&[0u8; 4], 0, 0)),
            "AllocationLimitExceeded"
        );
        drop(sep_hold);

        // OJPEG prepare_ojpeg_before_decode fail in read_scanline (L3799) & read_decoded_strile_budgeted (L4638),
        // reserve_zeroed_with_tracker fail in read_decoded_strile_budgeted (L4640), and L4795 bc_u64 overflow.
        let mut oj_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        oj_w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        oj_w.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        oj_w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        oj_w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        oj_w.set_field_u16(tag_ids::COMPRESSION, compression::OJPEG)
            .unwrap();
        oj_w.set_field_u32(tag_ids::JPEGIFOFFSET, 999_999).unwrap();
        oj_w.set_field_u32(tag_ids::JPEGIFBYTECOUNT, 16).unwrap();
        oj_w.write_raw_strip(0, &[0xFF, 0xD8, 0xFF, 0xD9]).unwrap();
        let oj_bytes = oj_w.close().unwrap().into_vec();
        let mut oj_r = TiffFile::open(MemIo::read_only(oj_bytes), "r").unwrap();
        let mut oj_row = [0u8; 4];
        assert!(oj_r.read_scanline(&mut oj_row, 0, 0).is_err());
        let mut oj_buf = Vec::new();
        assert!(oj_r.read_decoded_strip_into(0, &mut oj_buf).is_err());

        let mut tiny_strip_w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tiny_strip_w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        tiny_strip_w.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
        tiny_strip_w
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        tiny_strip_w
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        tiny_strip_w
            .set_field_u16(tag_ids::COMPRESSION, compression::PACKBITS)
            .unwrap();
        tiny_strip_w.write_raw_strip(0, &[0u8; 2]).unwrap();
        let tiny_bytes = tiny_strip_w.close().unwrap().into_vec();
        let mut tiny_r = TiffFile::open_with_options(
            MemIo::read_only(tiny_bytes),
            "r",
            OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .unwrap();
        let tiny_rem = tiny_r.tracker().remaining_cumulated().unwrap();
        let tiny_hold = tiny_r.tracker_arc().try_alloc_owned(tiny_rem - 2).unwrap();
        assert_eq!(
            err_kind(tiny_r.read_decoded_strip_into(0, &mut oj_buf)),
            "AllocationLimitExceeded"
        );
        drop(tiny_hold);

        let slice_ctx = tiny_r.ensure_slice_codec_ctx();
        let tiny_mode = RasterOpenMode::parse("r", &OpenOptions::default()).unwrap();
        let mut tiny_reg = Arc::clone(&tiny_r.registry);
        assert_eq!(
            err_kind(decode_strile_from_disk_disjoint(
                &MemIo::new(),
                &uncapped_arc,
                &tiny_mode,
                &mut tiny_r.state,
                &mut tiny_reg,
                SimdLevel::Scalar,
                &slice_ctx,
                0,
                false,
                0,
                u64::MAX,
                4,
                None,
                &mut oj_row,
            )),
            "Overflow"
        );

        // stage_auto_grow_before_ifd tag rollback paths (L1693-1703) with !arrays_allocated & arrays_allocated=true.
        for alloc_arrays in [false, true] {
            let mut ag_dir = DirectoryRasterState::blank(FieldDomain::Exif, &uncapped_arc, false);
            ag_dir.layout.image_width = 4;
            ag_dir.layout.rows_per_strip = 1;
            ag_dir.layout.bits_per_sample = 8;
            ag_dir.layout.samples_per_pixel = 1;
            if alloc_arrays {
                ag_dir.layout.arrays.allocate(1, 1, None).unwrap();
            }
            assert_eq!(
                err_kind(ag_dir.stage_auto_grow_before_ifd(
                    &uncapped_arc,
                    &FieldRegistry::libtiff_core(),
                    2
                )),
                "InvalidTag"
            );
        }

        // L4730 read_sof_subsampling io error, L4757 apply_detected_ycbcr_subsampling codec option,
        // L4252 inspect_jpeg_ycbcr_subsampling JPEGTABLES, and L3678 missing strip offset in Separate.
        assert!(
            read_sof_subsampling(
                &MemIo::new(),
                &CovMockCodec::new(compression::JPEG),
                0,
                8,
                16
            )
            .is_none()
        );
        let mut sub_st = DirectoryRasterState::blank(FieldDomain::Main, &uncapped_arc, false);
        sub_st.active_codec = Some(Box::new(CovMockCodec::new(compression::JPEG)));
        assert!(apply_detected_ycbcr_subsampling(&mut sub_st, Some([2, 2])));

        let mut jpg_tbl = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        jpg_tbl.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        jpg_tbl.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        jpg_tbl.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        jpg_tbl.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
        jpg_tbl.set_field_u16(tag_ids::PHOTOMETRIC, 6).unwrap();
        jpg_tbl
            .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
            .unwrap();
        jpg_tbl
            .set_field(tag_ids::JPEGTABLES, TagValue::Bytes(vec![0xFF, 0xD8]))
            .unwrap();
        jpg_tbl.inspect_jpeg_ycbcr_subsampling();

        let mut sep_short = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        sep_short.set_field_u32(tag_ids::IMAGEWIDTH, 2).unwrap();
        sep_short.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        sep_short.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        sep_short
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 2)
            .unwrap();
        sep_short.set_field_u16(tag_ids::PLANARCONFIG, 2).unwrap();
        sep_short.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        sep_short.write_encoded_strip(0, &[1u8; 4]).unwrap();
        sep_short.write_encoded_strip(1, &[2u8; 4]).unwrap();
        let sep_short_bytes = sep_short.close().unwrap().into_vec();
        let mut sep_short_r = TiffFile::open(MemIo::read_only(sep_short_bytes), "r").unwrap();
        sep_short_r
            .state
            .layout
            .arrays
            .load(vec![8], vec![4], 1)
            .unwrap();
        let mut sep_short_row = [0u8; 2];
        assert!(sep_short_r.read_scanline(&mut sep_short_row, 0, 1).is_err());

        // L2562 load_or_build_cached_strile_tag deferred read failure.
        let mut def_src = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        def_src.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        def_src.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        def_src.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        def_src.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        def_src.set_field_u32(tag_ids::ROWSPERSTRIP, 1).unwrap();
        def_src.write_encoded_strip(0, &[7u8; 4]).unwrap();
        def_src.write_encoded_strip(1, &[8u8; 4]).unwrap();
        let def_bytes = Arc::new(def_src.close().unwrap().into_vec());
        let def_len = def_bytes.len() as u64;
        let def_fail_after = Arc::new(AtomicUsize::new(usize::MAX));
        let def_reads = Arc::new(AtomicUsize::new(0));
        let df_a = Arc::clone(&def_fail_after);
        let df_r = Arc::clone(&def_reads);
        let df_bytes = Arc::clone(&def_bytes);
        let def_io = CustomIo::from_callbacks(
            move |off, dst| {
                let n = df_r.fetch_add(1, Ordering::Relaxed);
                if n >= df_a.load(Ordering::Acquire) {
                    return Err(TiffError::Io(String::from("injected deferred read err")));
                }
                let s = usize::try_from(off).unwrap();
                dst.copy_from_slice(&df_bytes[s..s + dst.len()]);
                Ok(())
            },
            move || Ok(def_len),
        );
        let def_tf = TiffFile::open(def_io, "rD").unwrap();
        def_fail_after.store(def_reads.load(Ordering::Relaxed), Ordering::Release);
        assert!(def_tf.get_field(tag_ids::STRIPOFFSETS).is_none());
    }

    #[test]
    fn cov_w3a6_prepared_commit_and_precheck_unit_branches() {
        use crate::io::MemIo;

        // 1. prepare_field_ref_checked InvalidTag + commit_prepared_tag_update merging codec fields
        let tracker_arc = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let ts = TagStore::default();
        let core_reg = FieldRegistry::libtiff_core();
        assert_eq!(
            err_kind(prepare_field_ref_checked(
                &ts,
                &core_reg,
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::CCITT_FAX3]),
                &tracker_arc,
            )),
            "InvalidTag"
        );

        let mut tf_core = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf_core.registry = Arc::new(FieldRegistry::libtiff_core());
        tf_core
            .set_field_u16(tag_ids::COMPRESSION, compression::CCITT_FAX3)
            .unwrap();
        assert!(
            tf_core
                .field_registry()
                .find_field(tag_ids::GROUP3OPTIONS, None)
                .is_some()
        );
        tf_core
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::LZW]),
            )
            .unwrap();
        assert!(
            tf_core
                .field_registry()
                .find_field(tag_ids::PREDICTOR, None)
                .is_some()
        );

        // 2. commit_prepared_tag_update JPEGTABLES OOM when next_res == prev_res (same length)
        let mut jt_src = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        jt_src.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        jt_src.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        jt_src.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        jt_src.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        jt_src
            .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
            .unwrap();
        jt_src
            .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
            .unwrap();
        jt_src.write_encoded_strip(0, &[1u8; 64]).unwrap();
        let jt = match jt_src.get_field(tag_ids::JPEGTABLES).as_deref() {
            Some(TagValue::Bytes(b) | TagValue::Undefined(b)) => b.clone(),
            other => panic!("unexpected JPEGTABLES: {other:?}"),
        };
        let mut tf_jt_eq = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some((jt.len() as u64) + 16),
                max_cumulated_mem_alloc: Some((jt.len() as u64) + 16),
                ..Default::default()
            },
        )
        .unwrap();
        tf_jt_eq
            .set_field(tag_ids::JPEGTABLES, TagValue::Undefined(jt.clone()))
            .unwrap();
        tf_jt_eq
            .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
            .unwrap();
        // Force an active JpegCodec directly while tags_payload_res == jt.len() and remaining < jt.len()
        tf_jt_eq.state.active_codec = Some(
            tf_jt_eq
                .codec_registry
                .create_codec(compression::JPEG)
                .unwrap(),
        );
        assert_eq!(
            err_kind(tf_jt_eq.set_field(tag_ids::JPEGTABLES, TagValue::Undefined(jt))),
            "AllocationLimitExceeded"
        );

        // 3. precheck_rgba_image_uncompressed: flush_data error, rows_per_strip == 0, tile_depth == 0
        let mut tf_flush_err = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf_flush_err.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        tf_flush_err.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        tf_flush_err
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        tf_flush_err
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        tf_flush_err
            .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
            .unwrap();
        tf_flush_err
            .set_field_u32(tag_ids::ROWSPERSTRIP, 2)
            .unwrap();
        tf_flush_err.state.buf_state = StripBufState::WriteStrip {
            strip: 0,
            dirty: true,
        };
        tf_flush_err.state.write_buf_populated_rows = 10;
        tf_flush_err.state.strip_buf.clear();
        assert!(
            tf_flush_err
                .read_rgba_image_oriented(Orientation::TopLeft, true)
                .is_err()
        );
        tf_flush_err.state.buf_state = StripBufState::Empty;
        tf_flush_err.state.layout.rows_per_strip = 0;
        assert!(
            tf_flush_err
                .read_rgba_image_oriented(Orientation::TopLeft, true)
                .is_err()
        );

        let mut tf_td0 = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf_td0.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
        tf_td0.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
        tf_td0.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        tf_td0.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
        tf_td0.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        tf_td0.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        tf_td0
            .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
            .unwrap();
        tf_td0.state.layout.tile_depth = 0;
        assert!(
            tf_td0
                .read_rgba_image_oriented(Orientation::TopLeft, true)
                .is_err()
        );
    }

    #[test]
    fn flush_pending_lerc_parameters_on_directory_write_without_encode() {
        use crate::io::MemIo;

        // (a) COMPRESSION=LERC + LERC_VERSION=4 + LERC_ADD_COMPRESSION=1 ->
        // checkpoint_directory() + set_directory(0) without encoding preserves [4, 1] and 1.
        let mut wf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        wf.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        wf.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        wf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        wf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        wf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
            .unwrap();
        wf.set_field_u16(tag_ids::COMPRESSION, compression::LERC)
            .unwrap();
        wf.set_field_u32(tag_ids::LERC_VERSION, 4).unwrap();
        wf.set_field_u32(tag_ids::LERC_ADD_COMPRESSION, 1).unwrap();
        wf.checkpoint_directory().unwrap();
        assert!(wf.set_directory(0).unwrap());
        assert!(!wf.state.tags_dirty);
        assert_eq!(
            wf.get_field(tag_ids::LERC_PARAMETERS).as_deref(),
            Some(&TagValue::Longs(vec![4, 1]))
        );
        assert_eq!(
            wf.get_field(tag_ids::LERC_ADD_COMPRESSION).as_deref(),
            Some(&TagValue::Longs(vec![1]))
        );
        // Re-checkpointing after r+ reload does not spuriously mark tags_dirty or emit duplicate work.
        wf.checkpoint_directory().unwrap();
        assert!(!wf.state.tags_dirty);

        // (b) COMPRESSION=LERC alone (no LERC_VERSION/LERC_ADD_COMPRESSION) ->
        // write_directory() without encoding emits tag 50674 [4, 0] on disk, and rewrite_directory() preserves [4, 2].
        let mut wf_def = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        wf_def.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        wf_def.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        wf_def.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        wf_def.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        wf_def
            .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
            .unwrap();
        wf_def
            .set_field_u16(tag_ids::COMPRESSION, compression::LERC)
            .unwrap();
        wf_def.write_directory().unwrap();
        let bytes = wf_def.close().unwrap().into_vec();
        let raw_ifd = IfdFile::open(
            MemIo::read_only(bytes),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            raw_ifd
                .current_ifd()
                .unwrap()
                .get(u16::try_from(tag_ids::LERC_PARAMETERS).unwrap()),
            Some(&crate::ifd::TagValue::Long(vec![4, 0]))
        );

        // (c) rewrite_directory() without encode updates tag 50674 to [4, 2] cleanly.
        wf.set_field_u32(tag_ids::LERC_ADD_COMPRESSION, 2).unwrap();
        wf.rewrite_directory().unwrap();
        assert!(wf.set_directory(0).unwrap());
        assert!(!wf.state.tags_dirty);
        assert_eq!(
            wf.get_field(tag_ids::LERC_PARAMETERS).as_deref(),
            Some(&TagValue::Longs(vec![4, 2]))
        );
        assert_eq!(
            wf.get_field(tag_ids::LERC_ADD_COMPRESSION).as_deref(),
            Some(&TagValue::Longs(vec![2]))
        );

        // (d) flush_pending_codec_tags() error propagation across checkpoint/rewrite/write_directory.
        let mut wf_cap = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(4),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        wf_cap.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        wf_cap.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
        wf_cap.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        wf_cap.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        wf_cap
            .set_field_u16(tag_ids::COMPRESSION, compression::LERC)
            .unwrap();
        assert!(matches!(
            wf_cap.checkpoint_directory(),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        assert!(matches!(
            wf_cap.rewrite_directory(),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        assert!(matches!(
            wf_cap.write_directory(),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
    }

    #[test]
    fn get_raw_ascii_field_preserves_non_utf8_ifd_bytes_and_tracks_updates() {
        let mut ifd = crate::ifd::Ifd::new();
        ifd.set(
            crate::ifd::tag::IMAGE_WIDTH,
            crate::ifd::TagValue::Long(vec![1]),
        );
        ifd.set(
            crate::ifd::tag::IMAGE_LENGTH,
            crate::ifd::TagValue::Long(vec![1]),
        );
        ifd.set(
            crate::ifd::tag::BITS_PER_SAMPLE,
            crate::ifd::TagValue::Short(vec![8]),
        );
        ifd.set(
            crate::ifd::tag::COMPRESSION,
            crate::ifd::TagValue::Short(vec![1]),
        );
        ifd.set(
            crate::ifd::tag::STRIP_OFFSETS,
            crate::ifd::TagValue::Long(vec![8]),
        );
        ifd.set(
            crate::ifd::tag::STRIP_BYTE_COUNTS,
            crate::ifd::TagValue::Long(vec![1]),
        );
        let raw_geo_ascii = b"R\xe9seau|WGS 84|\0".to_vec();
        ifd.set(34737, crate::ifd::TagValue::Ascii(raw_geo_ascii.clone()));

        let mut io = crate::MemIo::new();
        crate::ifd::write_ifd_tree(
            &mut io,
            ContainerFormat::classic_le(),
            &[crate::ifd::IfdNodeSpec {
                ifd,
                ..crate::ifd::IfdNodeSpec::default()
            }],
        )
        .unwrap();

        let mut tf = TiffFile::open(io, "r+").unwrap();
        assert_eq!(
            tf.get_raw_ascii_field(34737),
            Some(raw_geo_ascii.as_slice())
        );
        assert_eq!(tf.get_raw_ascii_field(256), None);
        assert_eq!(tf.get_raw_ascii_field(270), None);

        // Dirtying a different tag keeps raw IFD bytes for untouched tag 34737.
        tf.set_field(tag_ids::IMAGEDESCRIPTION, "desc").unwrap();
        assert_eq!(
            tf.get_raw_ascii_field(34737),
            Some(raw_geo_ascii.as_slice())
        );
        assert_eq!(
            tf.get_raw_ascii_field(u16::try_from(tag_ids::IMAGEDESCRIPTION).unwrap()),
            Some(b"desc".as_slice())
        );

        // Overwriting 34737 returns updated TagStore bytes rather than stale IFD bytes.
        tf.set_field(34737, "Updated|").unwrap();
        assert_eq!(tf.get_raw_ascii_field(34737), Some(b"Updated|".as_slice()));

        // Unsetting 34737 returns None.
        assert!(tf.unset_field(34737));
        assert_eq!(tf.get_raw_ascii_field(34737), None);
    }
}
