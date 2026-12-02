// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Bridge adapting `s1-t15-t16-codecs` (`Codec`, `CodecRegistry`), `s1-t17-t18-codecs`
//! (`CCITT`, `PixarLog`, `SGILog`/`SGILog24`), and pseudo-tag routing into a unified
//! [`RasterCodec`] plugin interface ready for `S1-T19` external codecs.

use std::sync::Arc;

use crate::codecs::ccitt::{
    CcittDecodeReport, CcittDecodeState, CcittDecoder, CcittEncodeState, CcittEncoder,
    CcittOptions, CcittScheme, CleanFaxData, FaxFillFunc, FaxMode, Group3Options, Group4Options,
};
use crate::codecs::pixarlog::{PixarLogCodec, PixarLogDataFmt, PixarLogOptions, PixarLogState};
use crate::codecs::sgilog::{
    SgiLogCodec, SgiLogDataFmt, SgiLogEncode, SgiLogOptions, SgiLogScheme, SgiLogState,
};
use crate::codecs::{
    BUILTIN_SCHEMES, Codec, CodecInfo, CodecParams, CodecRegistry, DeflateCodec, JbigCodec,
    JpegCodec, LercCodec, LzmaCodec, OjpegCodec, WebpCodec, ZstdCodec,
};
use crate::common::{
    AllocTracker, ByteOrder, OwnedAllocReservation, Photometric, PlanarConfig, Result,
    SampleFormat, TiffError, compression,
};
use crate::strile::StrileLayout;
use crate::tags::{TagValue, tag_ids};

/// Typed option value routed to an active [`RasterCodec`] via `set_field` / `get_field`.
#[derive(Debug, Clone, PartialEq)]
#[allow(unpredictable_function_pointer_comparisons)]
pub enum CodecOptionValue {
    /// Unsigned 32-bit integer option (e.g. `GROUP3OPTIONS`, `FAXMODE`, `PIXARLOGDATAFMT`).
    U32(u32),
    /// Signed 32-bit integer option (e.g. `PIXARLOGQUALITY`, `SGILOGDATAFMT`).
    I32(i32),
    /// Unsigned 64-bit integer option.
    U64(u64),
    /// Floating-point option (e.g. `LERC_MAXZERROR`).
    F64(f64),
    /// Raw byte slice option (e.g. `JPEGTABLES`).
    Bytes(Vec<u8>),
    /// Custom CCITT Fax run-filler callback (`TIFFTAG_FAXFILLFUNC`).
    FaxFillFunc(Option<FaxFillFunc>),
}

impl CodecOptionValue {
    /// Converts to a signed `i32` when represented as an integer variant.
    #[must_use]
    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::I32(v) => Some(v),
            Self::U32(v) => i32::try_from(v).ok(),
            Self::U64(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    /// Converts to an unsigned `u32` when represented as a non-negative integer variant.
    #[must_use]
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) => u32::try_from(v).ok(),
            Self::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }
}

fn checked_slice_rows(buf_len: usize, row_bytes: usize, ctx: &'static str) -> Result<u32> {
    if row_bytes == 0 || !buf_len.is_multiple_of(row_bytes) {
        return Err(TiffError::InvalidDimensions(format!(
            "{ctx} buffer length {buf_len} incompatible with row_bytes {row_bytes}"
        )));
    }
    let Ok(rows) = u32::try_from(buf_len / row_bytes) else {
        return Err(TiffError::Overflow(ctx));
    };
    Ok(rows)
}

/// Persistent tracked byte reservation bound to a specific [`AllocTracker`].
///
/// If a subsequent call supplies a different tracker, any live retained
/// byte count is re-charged onto the new tracker before releasing the old
/// reservation so existing live buffers stay bounded by active `OpenOptions` limits.
#[derive(Debug, Default)]
pub(crate) struct TrackedSlot {
    entry: Option<(Arc<AllocTracker>, OwnedAllocReservation)>,
}

impl TrackedSlot {
    /// Creates an empty tracked allocation slot.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { entry: None }
    }

    /// Returns the currently reserved byte count tracked by this slot.
    /// Reserves or resizes this slot to `target_bytes` on `tracker`.
    pub(crate) fn reserve_bytes(
        &mut self,
        tracker: &Arc<AllocTracker>,
        target_bytes: u64,
    ) -> Result<()> {
        if let Some((prev_tracker, prev_res)) = self.entry.as_mut() {
            if Arc::ptr_eq(prev_tracker, tracker) {
                return prev_res.resize(target_bytes);
            }
            let live_or_target = prev_res.bytes().max(target_bytes);
            let mut next_res = OwnedAllocReservation::zero(Arc::clone(tracker));
            if live_or_target > 0 {
                next_res.resize(live_or_target)?;
                if target_bytes != live_or_target {
                    next_res.resize(target_bytes).unwrap_or(());
                }
            }
            prev_res.release_all();
            *prev_tracker = Arc::clone(tracker);
            *prev_res = next_res;
            return Ok(());
        }
        if target_bytes == 0 {
            return Ok(());
        }
        let mut next_res = OwnedAllocReservation::zero(Arc::clone(tracker));
        next_res.resize(target_bytes)?;
        self.entry = Some((Arc::clone(tracker), next_res));
        Ok(())
    }

    /// Reserves or grows a `u8` buffer using `crate::codecs::reserve_exact_tracked`.
    pub(crate) fn reserve_u8_for_params(
        &mut self,
        params: &CodecParams,
        vec: &mut Vec<u8>,
        needed_len: usize,
    ) -> Result<()> {
        let tracker = params.resolved_tracker()?;
        if let Some((prev_tracker, _)) = self.entry.as_ref()
            && !Arc::ptr_eq(prev_tracker, &tracker)
        {
            self.reserve_bytes(&tracker, vec.capacity() as u64)?;
        }
        let (_, res) = self.entry.get_or_insert_with(|| {
            (
                Arc::clone(&tracker),
                OwnedAllocReservation::zero(Arc::clone(&tracker)),
            )
        });
        crate::codecs::reserve_exact_tracked_with_tracker(vec, res, needed_len, params)
    }

    /// Ensures `vec` can hold at least `needed_len` elements without reallocating,
    /// reserving the capacity on `tracker`.
    pub(crate) fn reserve_vec_for_len<T>(
        &mut self,
        tracker: &Arc<AllocTracker>,
        vec: &mut Vec<T>,
        needed_len: usize,
    ) -> Result<()> {
        let elem_bytes = size_of::<T>() as u64;
        let needed_bytes = u64::try_from(needed_len)
            .ok()
            .and_then(|n| n.checked_mul(elem_bytes))
            .ok_or(TiffError::Overflow("buffer size overflow"))?;
        let cur_cap_bytes = (vec.capacity() as u64).saturating_mul(elem_bytes);
        if vec.capacity() >= needed_len
            && let Some((prev_tracker, prev_res)) = self.entry.as_ref()
            && Arc::ptr_eq(prev_tracker, tracker)
            && prev_res.bytes() >= cur_cap_bytes
        {
            return Ok(());
        }
        let target_pre = cur_cap_bytes.max(needed_bytes);
        self.reserve_bytes(tracker, target_pre)?;
        if vec.capacity() < needed_len {
            let additional = needed_len - vec.len();
            crate::codecs::try_reserve_codec(vec, additional, true, "buffer allocation")?;
            let actual_cap_bytes = (vec.capacity() as u64).saturating_mul(elem_bytes);
            self.reserve_bytes(tracker, actual_cap_bytes)?;
        }
        Ok(())
    }

    /// Releases the tracked byte reservation back to its [`AllocTracker`].
    #[inline]
    pub(crate) fn release(&mut self) {
        if let Some((_, mut res)) = self.entry.take() {
            res.release_all();
        }
    }
}

/// Checks decompression ratio/allocation budgets and resolves the active
/// [`AllocTracker`], holding a transient reservation for `output_len` when
/// `params.alloc_tracker` was not supplied by the caller.
pub(crate) fn check_decompression_budget_resolved(
    params: &CodecParams,
    input_len: usize,
    uncompressed_len: usize,
    output_len: usize,
) -> Result<(Arc<AllocTracker>, Option<OwnedAllocReservation>)> {
    let tracker = params.resolve_with_decompression_budget(input_len, uncompressed_len)?;
    let output_guard = if params.alloc_tracker.is_none() && output_len > 0 {
        let mut guard = OwnedAllocReservation::zero(Arc::clone(&tracker));
        guard.resize(output_len as u64)?;
        Some(guard)
    } else {
        None
    };
    Ok((tracker, output_guard))
}

/// Transient guard charging growth of a caller-provided `output: &mut Vec<u8>`
/// against an [`AllocTracker`].
///
/// When `has_external_tracker` is true (`params.alloc_tracker.is_some()`), callers
/// already reserve `initial_cap = output.capacity()`, so only growth beyond
/// `initial_cap` is charged as a delta while `check_single` still checks total bytes.
pub(crate) struct OutputBudgetGuard {
    tracker: Arc<AllocTracker>,
    res: OwnedAllocReservation,
    base_cap: usize,
}

impl OutputBudgetGuard {
    /// Creates an output growth guard anchored at `output.capacity()`.
    pub(crate) fn new(
        tracker: Arc<AllocTracker>,
        has_external_tracker: bool,
        output: &Vec<u8>,
    ) -> Result<Self> {
        let base_cap = if has_external_tracker {
            output.capacity()
        } else {
            0
        };
        let res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let mut guard = Self {
            tracker,
            res,
            base_cap,
        };
        if !has_external_tracker && output.capacity() > 0 {
            guard.reserve_for_cap(output.capacity())?;
        }
        Ok(guard)
    }

    /// Checks `total_cap` against single-alloc limit and updates the cumulative delta.
    #[inline]
    pub(crate) fn reserve_for_cap(&mut self, total_cap: usize) -> Result<()> {
        let total_u64 = total_cap as u64;
        self.tracker.check_single(total_u64)?;
        let delta = total_cap.saturating_sub(self.base_cap) as u64;
        self.res.resize(delta)
    }

    /// Ensures `output` has room for at least `additional` more bytes without violating `tracker`.
    #[inline]
    pub(crate) fn ensure_capacity(
        &mut self,
        output: &mut Vec<u8>,
        additional: usize,
    ) -> Result<()> {
        let needed = output
            .len()
            .checked_add(additional)
            .ok_or(TiffError::Overflow("output buffer overflow"))?;
        if output.capacity() >= needed {
            return Ok(());
        }
        self.grow_to(output, needed)
    }

    #[cold]
    fn grow_to(&mut self, output: &mut Vec<u8>, needed: usize) -> Result<()> {
        if !self.tracker.is_capped() {
            let new_cap = output.capacity().saturating_mul(2).max(needed);
            crate::codecs::try_reserve_codec(
                output,
                new_cap - output.len(),
                true,
                "output allocation",
            )?;
            return self.reserve_for_cap(output.capacity());
        }
        let doubled = output.capacity().saturating_mul(2).max(needed);
        let cap_candidate = if let Some(rem) = self.tracker.remaining_cumulated() {
            let max_total = (self.base_cap as u64)
                .saturating_add(self.res.bytes())
                .saturating_add(rem);
            usize::try_from((doubled as u64).min(max_total))
                .unwrap_or(needed)
                .max(needed)
        } else {
            doubled
        };
        let target_cap = if self.tracker.check_single(cap_candidate as u64).is_ok() {
            cap_candidate
        } else {
            needed
        };
        self.reserve_for_cap(target_cap)?;
        crate::codecs::try_reserve_codec(
            output,
            target_cap - output.len(),
            true,
            "output allocation",
        )?;
        self.reserve_for_cap(output.capacity())
    }

    /// Reserves exact total capacity for at least `additional` extra bytes.
    pub(crate) fn reserve_exact(&mut self, output: &mut Vec<u8>, additional: usize) -> Result<()> {
        let needed = output
            .len()
            .checked_add(additional)
            .ok_or(TiffError::Overflow("output buffer overflow"))?;
        if output.capacity() >= needed {
            return self.reserve_for_cap(output.capacity());
        }
        self.reserve_for_cap(needed)?;
        crate::codecs::try_reserve_codec(output, needed - output.len(), true, "output allocation")?;
        self.reserve_for_cap(output.capacity())
    }
}

/// Extended TIFF raster codec interface adding pseudo-tag routing, internal
/// bit/swab handling flags, and custom user row-byte sizing over [`Codec`].
pub trait RasterCodec: Codec {
    /// Returns `true` when the codec supports horizontal/floating-point TIFF `Predictor` filtering.
    fn supports_predictor(&self) -> bool {
        <Self as Codec>::supports_predictor(self)
    }

    /// Returns `true` when the codec processes `FillOrder` internally (e.g. CCITT Fax).
    fn handles_fill_order_internally(&self) -> bool {
        false
    }

    /// Returns `true` when the codec handles predictor differencing, endian
    /// swabbing, and user-format conversion internally (e.g. `PixarLog`, `SGILog`).
    fn handles_predictor_and_swab_internally(&self) -> bool {
        false
    }

    /// Optional override for user-facing uncompressed bytes per scanline or tile row.
    fn effective_user_row_bytes(&self, _layout: &StrileLayout) -> Option<Result<u64>> {
        None
    }

    /// Optional width-parameterized override for user-facing bytes per scanline (`image_width`)
    /// or tile row (`tile_width`).
    fn effective_user_row_bytes_for_width(
        &self,
        layout: &StrileLayout,
        _width: u32,
    ) -> Option<Result<u64>> {
        self.effective_user_row_bytes(layout)
    }

    /// Routes a tag or pseudo-tag update to the codec, returning `Ok(true)` if handled.
    fn set_option(&mut self, _tag: u32, _value: &CodecOptionValue) -> Result<bool> {
        Ok(false)
    }

    /// Routes a byte-slice option update using `tracker`-accounted fallible reservation,
    /// avoiding duplicate persistent copies when `store_raw_copy` is `false`.
    fn set_bytes_option_tracked(
        &mut self,
        tag: u32,
        bytes: &[u8],
        store_raw_copy: bool,
        tracker: &Arc<AllocTracker>,
    ) -> Result<bool> {
        let _ = (tag, bytes, store_raw_copy, tracker);
        Ok(false)
    }

    /// Queries a codec-managed tag or pseudo-tag value, if supported by this codec.
    fn get_option(&self, _tag: u32) -> Option<CodecOptionValue> {
        None
    }

    /// Drains any directory metadata updated during decoding (e.g. `BadFaxLines`).
    fn take_post_decode_tags(&mut self) -> Vec<(u32, TagValue)> {
        Vec::new()
    }

    /// Drains any directory metadata updated during encoding (e.g. `JPEGTables`, `LercParameters`).
    fn take_post_encode_tags(&mut self) -> Vec<(u32, TagValue)> {
        Vec::new()
    }
}

/// Adapter exposing any standard `s1-t15-t16-codecs` [`Codec`] as a [`RasterCodec`].
pub struct BasicCodecAdapter {
    inner: Box<dyn Codec>,
}

impl BasicCodecAdapter {
    /// Wraps a boxed [`Codec`] into a [`BasicCodecAdapter`].
    #[must_use]
    pub fn new(inner: Box<dyn Codec>) -> Self {
        Self { inner }
    }
}

impl Codec for BasicCodecAdapter {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn scheme(&self) -> u16 {
        self.inner.scheme()
    }

    fn is_encode_supported(&self) -> bool {
        self.inner.is_encode_supported()
    }

    fn supports_predictor(&self) -> bool {
        self.inner.supports_predictor()
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        self.inner.setup_decode(params)
    }

    fn pre_decode(&mut self, params: &CodecParams, sample_plane: u16) -> Result<()> {
        self.inner.pre_decode(params, sample_plane)
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        self.inner.decode_strip_or_tile(params, input, output)
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        self.inner.setup_encode(params)
    }

    fn pre_encode(&mut self, params: &CodecParams, sample_plane: u16) -> Result<()> {
        self.inner.pre_encode(params, sample_plane)
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        self.inner.encode_strip_or_tile(params, input, output)
    }

    fn post_encode(&mut self, params: &CodecParams, output: &mut Vec<u8>) -> Result<()> {
        self.inner.post_encode(params, output)
    }

    fn inspect_sof_subsampling(&self, data: &[u8]) -> Option<[u16; 2]> {
        self.inner.inspect_sof_subsampling(data)
    }

    fn cleanup(&mut self) {
        self.inner.cleanup();
    }
}

impl RasterCodec for BasicCodecAdapter {}

/// Factory closure producing a fresh boxed [`RasterCodec`] instance.
pub type RasterCodecFactory = Arc<dyn Fn() -> Box<dyn RasterCodec> + Send + Sync>;

/// CCITT Fax (`RLE = 2`, `RLEW = 32771`, `Group 3 = 3`, `Group 4 = 4`) [`RasterCodec`].
#[derive(Debug, Clone)]
pub struct CcittTiffCodec {
    scheme: CcittScheme,
    group3_options: Option<Group3Options>,
    group4_options: Option<Group4Options>,
    fax_mode: FaxMode,
    fill_func: Option<FaxFillFunc>,
    y_resolution: Option<f64>,
    resolution_unit: u16,
    decode_ready: bool,
    encode_ready: bool,
    row_bytes: usize,
    encode_rows_written: u32,
    encode_state: CcittEncodeState,
    decode_state: CcittDecodeState,
    total_bad_fax_lines: u32,
    max_consecutive_bad: u32,
    last_clean_data: CleanFaxData,
}

impl CcittTiffCodec {
    /// Creates a new [`CcittTiffCodec`] for the specified [`CcittScheme`].
    #[must_use]
    pub const fn new(scheme: CcittScheme) -> Self {
        let defaults = CcittOptions::new(scheme, 1, 1);
        Self {
            scheme,
            group3_options: None,
            group4_options: None,
            fax_mode: defaults.fax_mode,
            fill_func: None,
            y_resolution: None,
            resolution_unit: 2,
            decode_ready: false,
            encode_ready: false,
            row_bytes: 0,
            encode_rows_written: 0,
            encode_state: CcittEncodeState::new(),
            decode_state: CcittDecodeState::new(),
            total_bad_fax_lines: 0,
            max_consecutive_bad: 0,
            last_clean_data: CleanFaxData::Clean,
        }
    }

    /// Returns cumulative decode health metrics observed across decoded strips/tiles.
    #[must_use]
    pub const fn last_decode_report(&self) -> CcittDecodeReport {
        CcittDecodeReport {
            bad_fax_lines: self.total_bad_fax_lines,
            consecutive_bad_fax_lines: self.max_consecutive_bad,
            clean_fax_data: self.last_clean_data,
        }
    }

    fn build_options(&self, params: &CodecParams, rows: u32) -> CcittOptions {
        let mut opts = CcittOptions::new(self.scheme, params.effective_row_width(), rows);
        opts.fill_order = params.fill_order;
        opts.photometric = params.photometric;
        opts.group3_options = self.group3_options.unwrap_or(Group3Options::NONE);
        opts.group4_options = self.group4_options.unwrap_or(Group4Options::NONE);
        opts.fax_mode = self.fax_mode;
        opts.fill_func = self.fill_func;
        opts.tolerant_recovery = true;
        let yres_dpi = match (self.y_resolution, self.resolution_unit) {
            (Some(y), 3) if y.is_finite() => y * 2.54,
            (Some(y), _) if y.is_finite() => y,
            _ => 0.0,
        };
        opts.k_factor = if yres_dpi > 150.0 { 4 } else { 2 };
        opts.max_single_mem_alloc = params.open_options.max_single_mem_alloc;
        opts.max_cumulated_mem_alloc = params.open_options.max_cumulated_mem_alloc;
        opts
    }

    fn validate_params(params: &CodecParams) -> Result<usize> {
        if params.bits_per_sample != 1 {
            return Err(TiffError::CodecError(format!(
                "CCITT Fax requires 1-bit samples, got {}",
                params.bits_per_sample
            )));
        }
        if params.row_samples_per_pixel() != 1 {
            return Err(TiffError::CodecError(format!(
                "CCITT Fax requires 1 sample per strip plane, got {}",
                params.row_samples_per_pixel()
            )));
        }
        let expected_rb = params.computed_row_bytes()?;
        let rb = if params.row_bytes > 0 {
            params.row_bytes
        } else {
            expected_rb
        };
        if rb == 0 || rb != expected_rb {
            return Err(TiffError::InvalidDimensions(format!(
                "CCITT Fax row_bytes {rb} does not match expected {expected_rb}"
            )));
        }
        Ok(rb)
    }
}

impl Codec for CcittTiffCodec {
    fn name(&self) -> &'static str {
        match self.scheme {
            CcittScheme::Rle => "CCITT RLE",
            CcittScheme::Rlew => "CCITT RLE/W",
            CcittScheme::Fax3 => "CCITT Group 3",
            CcittScheme::Fax4 => "CCITT Group 4",
        }
    }

    fn scheme(&self) -> u16 {
        self.scheme.compression_id()
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        self.row_bytes = Self::validate_params(params)?;
        self.decode_ready = true;
        self.total_bad_fax_lines = 0;
        self.max_consecutive_bad = 0;
        self.last_clean_data = CleanFaxData::Clean;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "CcittTiffCodec::setup_decode must be called before decoding",
            )));
        }
        let (tracker, _output_guard) =
            check_decompression_budget_resolved(params, input.len(), output.len(), output.len())?;
        let rows = checked_slice_rows(output.len(), self.row_bytes, "CCITT decode")?;
        let opts = self.build_options(params, rows);
        let report = CcittDecoder::new(opts).decode_tracked_with_state(
            input,
            output,
            Some(&tracker),
            &mut self.decode_state,
        )?;
        if report.bad_fax_lines > 0 {
            self.total_bad_fax_lines = self
                .total_bad_fax_lines
                .saturating_add(report.bad_fax_lines);
            self.max_consecutive_bad = self
                .max_consecutive_bad
                .max(report.consecutive_bad_fax_lines);
            self.last_clean_data = report.clean_fax_data;
        }
        Ok(output.len())
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        self.row_bytes = Self::validate_params(params)?;
        self.encode_rows_written = 0;
        self.encode_ready = true;
        Ok(())
    }

    fn pre_encode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.encode_ready {
            self.setup_encode(params)?;
        }
        if self.encode_rows_written >= params.image_length {
            self.encode_rows_written = 0;
        }
        Ok(())
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        if !self.encode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "CcittTiffCodec::setup_encode must be called before encoding",
            )));
        }
        let tracker = params.resolved_tracker()?;
        let rows = checked_slice_rows(input.len(), self.row_bytes, "CCITT encode")?;
        let mut opts = self.build_options(params, rows);
        self.encode_rows_written = self.encode_rows_written.saturating_add(rows);
        if self.scheme == CcittScheme::Fax3 && !opts.effective_fax_mode().contains(FaxMode::NORTC) {
            opts.emit_rtc =
                Some(!params.is_tiled && self.encode_rows_written >= params.image_length);
        }
        CcittEncoder::new(opts).encode_into_with_state_tracked(
            input,
            output,
            &mut self.encode_state,
            Some((&tracker, params.alloc_tracker.is_some())),
        )
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.encode_ready = false;
        self.row_bytes = 0;
        self.encode_rows_written = 0;
        self.encode_state.clear();
        self.decode_state.clear();
        self.total_bad_fax_lines = 0;
        self.max_consecutive_bad = 0;
        self.last_clean_data = CleanFaxData::Clean;
    }
}

impl RasterCodec for CcittTiffCodec {
    fn handles_fill_order_internally(&self) -> bool {
        true
    }

    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            tag_ids::GROUP3OPTIONS => {
                let Some(bits) = value.as_u32() else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "Group3Options expects u32",
                    )));
                };
                self.group3_options = Some(Group3Options::from_bits(bits));
                Ok(true)
            }
            tag_ids::GROUP4OPTIONS => {
                let Some(bits) = value.as_u32() else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "Group4Options expects u32",
                    )));
                };
                self.group4_options = Some(Group4Options::from_bits(bits));
                Ok(true)
            }
            tag_ids::FAXMODE => {
                let Some(bits) = value.as_u32() else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "FaxMode expects u32",
                    )));
                };
                self.fax_mode = FaxMode::from_bits(bits);
                Ok(true)
            }
            tag_ids::FAXFILLFUNC => {
                let CodecOptionValue::FaxFillFunc(func) = value else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "FaxFillFunc expects callback value",
                    )));
                };
                self.fill_func = *func;
                Ok(true)
            }
            tag_ids::YRESOLUTION => {
                if let CodecOptionValue::F64(y) = *value {
                    self.y_resolution = Some(y);
                }
                Ok(false)
            }
            tag_ids::RESOLUTIONUNIT => {
                if let Some(u) = value.as_u32()
                    && let Ok(unit) = u16::try_from(u)
                {
                    self.resolution_unit = unit;
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::GROUP3OPTIONS => (self.scheme == CcittScheme::Fax3)
                .then_some(self.group3_options)
                .flatten()
                .map(|o| CodecOptionValue::U32(o.bits())),
            tag_ids::GROUP4OPTIONS => (self.scheme == CcittScheme::Fax4)
                .then_some(self.group4_options)
                .flatten()
                .map(|o| CodecOptionValue::U32(o.bits())),
            tag_ids::FAXMODE => Some(CodecOptionValue::U32(self.fax_mode.bits())),
            tag_ids::FAXFILLFUNC => Some(CodecOptionValue::FaxFillFunc(self.fill_func)),
            _ => None,
        }
    }

    fn take_post_decode_tags(&mut self) -> Vec<(u32, TagValue)> {
        // Per SPEC-S1T17-004, decoding does not mutate directory IFD tags; callers
        // can inspect `last_decode_report()` directly.
        Vec::new()
    }
}

/// `PixarLog` (`COMPRESSION_PIXARLOG = 32909`) [`RasterCodec`].
#[derive(Debug)]
pub struct PixarLogTiffCodec {
    explicit_fmt: Option<PixarLogDataFmt>,
    sample_format: SampleFormat,
    quality: i32,
    decode_ready: bool,
    encode_ready: bool,
    pending_tag_sync: bool,
    state: PixarLogState,
}

impl Default for PixarLogTiffCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl PixarLogTiffCodec {
    /// Creates a new [`PixarLogTiffCodec`] with default quality (`-1`) and format auto-detection.
    #[must_use]
    pub fn new() -> Self {
        Self {
            explicit_fmt: None,
            sample_format: SampleFormat::Uint,
            quality: -1,
            decode_ready: false,
            encode_ready: false,
            pending_tag_sync: false,
            state: PixarLogState::new(),
        }
    }

    fn row_bytes_for_format(
        &self,
        width: u32,
        planar_config: PlanarConfig,
        samples_per_pixel: u16,
        bits_per_sample: u16,
        sample_format: SampleFormat,
    ) -> Result<u64> {
        let fmt = self.resolved_fmt(bits_per_sample, sample_format)?;
        if fmt == PixarLogDataFmt::EightBitAbgr
            && (planar_config == PlanarConfig::Separate || samples_per_pixel != 4)
        {
            return Err(TiffError::InvalidParameter(String::from(
                "PixarLog 8BITABGR requires PlanarConfig::Contig with 4 samples per pixel",
            )));
        }
        let row_spp = match planar_config {
            PlanarConfig::Contig => samples_per_pixel,
            PlanarConfig::Separate => 1,
        };
        if row_spp == 0 {
            return Ok(0);
        }
        fmt.pixel_bytes(usize::from(row_spp))
            .and_then(|px| u64::from(width).checked_mul(px as u64))
            .ok_or(TiffError::Overflow("PixarLog row bytes"))
    }

    fn resolved_fmt(
        &self,
        bits_per_sample: u16,
        sample_format: SampleFormat,
    ) -> Result<PixarLogDataFmt> {
        if let Some(fmt) = self.explicit_fmt {
            return Ok(fmt);
        }
        // Mirror PixarLogGuessDataFmt from libtiff tif_pixarlog.c.
        match (bits_per_sample, sample_format) {
            (32, SampleFormat::IeeeFp) => Ok(PixarLogDataFmt::Float),
            (32, _) => Err(TiffError::CodecError(String::from(
                "PixarLog can't handle 32 bit linear non-float encodings",
            ))),
            (16, SampleFormat::Uint | SampleFormat::Void) => Ok(PixarLogDataFmt::SixteenBit),
            (16, _) => Err(TiffError::CodecError(String::from(
                "PixarLog can't handle 16 bit non-unsigned encodings",
            ))),
            (12, SampleFormat::Int | SampleFormat::Void) => Ok(PixarLogDataFmt::TwelveBitPicio),
            (11, SampleFormat::Uint | SampleFormat::Void) => Ok(PixarLogDataFmt::ElevenBitLog),
            (8, SampleFormat::Uint | SampleFormat::Void) => Ok(PixarLogDataFmt::EightBit),
            _ => Err(TiffError::CodecError(format!(
                "PixarLog can't handle {bits_per_sample}-bit {sample_format:?} encodings"
            ))),
        }
    }

    fn build_options(
        &self,
        params: &CodecParams,
        buf_len: usize,
    ) -> Result<(PixarLogOptions, usize)> {
        let fmt = self.resolved_fmt(params.bits_per_sample, params.sample_format)?;
        let row_spp = params.row_samples_per_pixel();
        if row_spp == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "PixarLog requires SamplesPerPixel >= 1",
            )));
        }
        if fmt == PixarLogDataFmt::EightBitAbgr
            && (params.planar_config == PlanarConfig::Separate || params.samples_per_pixel != 4)
        {
            return Err(TiffError::InvalidParameter(String::from(
                "PixarLog 8BITABGR requires PlanarConfig::Contig with 4 samples per pixel",
            )));
        }
        let width = params.effective_row_width();
        #[cfg(target_pointer_width = "64")]
        let row_bytes = {
            let px_bytes = fmt
                .pixel_bytes(usize::from(row_spp))
                .expect("row_spp <= u16::MAX so pixel_bytes <= 4 * u16::MAX");
            (width as usize) * px_bytes
        };
        #[cfg(not(target_pointer_width = "64"))]
        let row_bytes = {
            let px_bytes = fmt
                .pixel_bytes(usize::from(row_spp))
                .ok_or(TiffError::Overflow("PixarLog pixel byte size"))?;
            (width as usize)
                .checked_mul(px_bytes)
                .ok_or(TiffError::Overflow("PixarLog row_bytes"))?
        };
        let rows = checked_slice_rows(buf_len, row_bytes, "PixarLog")?;
        let opts = PixarLogOptions {
            width,
            rows,
            samples_per_pixel: row_spp,
            stride: row_spp,
            file_byte_order: params.byte_order,
            user_byte_order: ByteOrder::native(),
            data_fmt: fmt,
            quality: self.quality,
        };
        Ok((opts, row_bytes))
    }
}

impl Codec for PixarLogTiffCodec {
    fn name(&self) -> &'static str {
        "PixarLog"
    }

    fn scheme(&self) -> u16 {
        compression::PIXARLOG
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        self.sample_format = params.sample_format;
        let row_bytes = self.row_bytes_for_format(
            params.effective_row_width(),
            params.planar_config,
            params.samples_per_pixel,
            params.bits_per_sample,
            params.sample_format,
        )?;
        if row_bytes == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "PixarLog row_bytes must be non-zero",
            )));
        }
        self.decode_ready = true;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "PixarLogTiffCodec::setup_decode must be called before decoding",
            )));
        }
        let (opts, _) = self.build_options(params, output.len())?;
        let codec = PixarLogCodec::new(opts);
        let row_samples = (opts.width as usize).saturating_mul(usize::from(opts.samples_per_pixel));
        let expected_raw_bytes = row_samples
            .saturating_mul(opts.rows as usize)
            .saturating_mul(2);
        let row_codes_bytes = row_samples.saturating_mul(2);
        let total_internal = expected_raw_bytes.saturating_add(row_codes_bytes);
        let (tracker, _output_guard) = check_decompression_budget_resolved(
            params,
            input.len(),
            total_internal.max(output.len()),
            output.len(),
        )?;
        codec.decode_with_state_tracked(input, output, &mut self.state, Some(&tracker))
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        self.setup_decode(params)?;
        self.encode_ready = true;
        self.pending_tag_sync = true;
        Ok(())
    }

    fn pre_encode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.encode_ready {
            self.setup_encode(params)?;
        }
        Ok(())
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        if !self.encode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "PixarLogTiffCodec::setup_encode must be called before encoding",
            )));
        }
        let (opts, _) = self.build_options(params, input.len())?;
        let tracker = params.resolved_tracker()?;
        PixarLogCodec::new(opts).encode_into_with_state_tracked(
            input,
            output,
            &mut self.state,
            Some((&tracker, params.alloc_tracker.is_some())),
        )
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.encode_ready = false;
        self.pending_tag_sync = false;
        self.state.clear();
    }
}

impl RasterCodec for PixarLogTiffCodec {
    fn handles_predictor_and_swab_internally(&self) -> bool {
        true
    }

    fn effective_user_row_bytes(&self, layout: &StrileLayout) -> Option<Result<u64>> {
        let width = if layout.is_tiled {
            layout.tile_width
        } else {
            layout.image_width
        };
        self.effective_user_row_bytes_for_width(layout, width)
    }

    fn effective_user_row_bytes_for_width(
        &self,
        layout: &StrileLayout,
        width: u32,
    ) -> Option<Result<u64>> {
        Some(self.row_bytes_for_format(
            width,
            layout.planar_config,
            layout.samples_per_pixel,
            layout.bits_per_sample,
            self.sample_format,
        ))
    }

    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            tag_ids::SAMPLEFORMAT => {
                if let Some(raw) = value.as_u32()
                    && let Ok(u) = u16::try_from(raw)
                    && let Ok(sf) = SampleFormat::from_u16(u)
                {
                    self.sample_format = sf;
                }
                Ok(true)
            }
            tag_ids::PIXARLOGDATAFMT => {
                let Some(raw) = value.as_i32() else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "PixarLogDataFmt expects integer",
                    )));
                };
                self.explicit_fmt = Some(PixarLogDataFmt::from_i32(raw)?);
                Ok(true)
            }
            tag_ids::PIXARLOGQUALITY => {
                let Some(q) = value.as_i32() else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "PixarLogQuality expects integer",
                    )));
                };
                if !(-1..=9).contains(&q) {
                    return Err(TiffError::InvalidParameter(format!(
                        "PixarLogQuality {q} out of valid range -1..=9"
                    )));
                }
                self.quality = q;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::PIXARLOGDATAFMT => self
                .explicit_fmt
                .map(|fmt| CodecOptionValue::I32(fmt.as_i32())),
            tag_ids::PIXARLOGQUALITY => Some(CodecOptionValue::I32(self.quality)),
            _ => None,
        }
    }

    fn take_post_encode_tags(&mut self) -> Vec<(u32, TagValue)> {
        if !self.pending_tag_sync {
            return Vec::new();
        }
        self.pending_tag_sync = false;
        vec![
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![SampleFormat::Uint as u16]),
            ),
        ]
    }
}

/// SGI Log (`SGILog = 34676`, `SGILog24 = 34677`) [`RasterCodec`].
#[derive(Debug, Clone)]
pub struct SgiLogTiffCodec {
    scheme: SgiLogScheme,
    explicit_fmt: Option<SgiLogDataFmt>,
    sample_format: SampleFormat,
    encode_mode: SgiLogEncode,
    decode_ready: bool,
    encode_ready: bool,
    pending_tag_sync: bool,
    state: SgiLogState,
}

impl SgiLogTiffCodec {
    /// Creates a new [`SgiLogTiffCodec`] for [`SgiLogScheme`].
    #[must_use]
    pub const fn new(scheme: SgiLogScheme) -> Self {
        let default_encode = match scheme {
            SgiLogScheme::SgiLog => SgiLogEncode::NoDither,
            SgiLogScheme::SgiLog24 => SgiLogEncode::RanDither,
        };
        Self {
            scheme,
            explicit_fmt: None,
            sample_format: SampleFormat::Uint,
            encode_mode: default_encode,
            decode_ready: false,
            encode_ready: false,
            pending_tag_sync: false,
            state: SgiLogState::new(),
        }
    }

    const fn resolved_fmt(
        &self,
        bits_per_sample: u16,
        sample_format: SampleFormat,
    ) -> SgiLogDataFmt {
        if let Some(fmt) = self.explicit_fmt {
            return fmt;
        }
        // Mirror LogLuvGuessDataFmt from libtiff tif_luv.c.
        match (bits_per_sample, sample_format) {
            (16, SampleFormat::Int) => SgiLogDataFmt::SixteenBit,
            (8, _) => SgiLogDataFmt::EightBit,
            (32, SampleFormat::Uint | SampleFormat::Int) => SgiLogDataFmt::Raw,
            _ => SgiLogDataFmt::Float,
        }
    }

    fn pixel_bytes(
        scheme: SgiLogScheme,
        photometric: Photometric,
        data_fmt: SgiLogDataFmt,
    ) -> Result<u64> {
        match (scheme, photometric, data_fmt) {
            (SgiLogScheme::SgiLog, Photometric::LogL, SgiLogDataFmt::SixteenBit) => Ok(2),
            (SgiLogScheme::SgiLog, Photometric::LogL, SgiLogDataFmt::EightBit) => Ok(1),
            (SgiLogScheme::SgiLog, Photometric::LogL, SgiLogDataFmt::Raw) => {
                Err(TiffError::InvalidParameter(String::from(
                    "SGILog LogL does not support SGILOGDATAFMT_RAW",
                )))
            }
            (_, Photometric::LogLuv, SgiLogDataFmt::Float) => Ok(12),
            (_, Photometric::LogLuv, SgiLogDataFmt::SixteenBit) => Ok(6),
            (SgiLogScheme::SgiLog, Photometric::LogL, SgiLogDataFmt::Float)
            | (_, Photometric::LogLuv, SgiLogDataFmt::Raw) => Ok(4),
            (_, Photometric::LogLuv, SgiLogDataFmt::EightBit) => Ok(3),
            _ => Err(TiffError::InvalidParameter(String::from(
                "incompatible SGILog scheme and PhotometricInterpretation",
            ))),
        }
    }

    fn validate_geometry(
        scheme: SgiLogScheme,
        photometric: Photometric,
        planar_config: PlanarConfig,
        samples_per_pixel: u16,
    ) -> Result<()> {
        if planar_config != PlanarConfig::Contig {
            return Err(TiffError::InvalidParameter(String::from(
                "SGILog requires PlanarConfig::Contig",
            )));
        }
        let expected_spp = match (scheme, photometric) {
            (SgiLogScheme::SgiLog, Photometric::LogL) => 1,
            (_, Photometric::LogLuv) => 3,
            _ => {
                return Err(TiffError::InvalidParameter(String::from(
                    "incompatible SGILog scheme and PhotometricInterpretation",
                )));
            }
        };
        if samples_per_pixel != expected_spp {
            return Err(TiffError::InvalidParameter(format!(
                "SGILog {photometric:?} requires SamplesPerPixel={expected_spp}, got {samples_per_pixel}"
            )));
        }
        Ok(())
    }

    fn build_options(
        &self,
        params: &CodecParams,
        buf_len: usize,
    ) -> Result<(SgiLogOptions, usize)> {
        Self::validate_geometry(
            self.scheme,
            params.photometric,
            params.planar_config,
            params.samples_per_pixel,
        )?;
        let data_fmt = self.resolved_fmt(params.bits_per_sample, params.sample_format);
        let per_px = Self::pixel_bytes(self.scheme, params.photometric, data_fmt)?;
        let width = params.effective_row_width();
        #[cfg(target_pointer_width = "64")]
        #[allow(clippy::cast_possible_truncation)]
        let row_bytes = (width as usize) * (per_px as usize);
        #[cfg(not(target_pointer_width = "64"))]
        let row_bytes = usize::try_from(u64::from(width) * per_px)
            .map_err(|_| TiffError::Overflow("SGILog row_bytes"))?;
        let rows = checked_slice_rows(buf_len, row_bytes, "SGILog")?;
        let opts = SgiLogOptions {
            scheme: self.scheme,
            photometric: params.photometric,
            width,
            rows,
            data_fmt,
            encode_mode: self.encode_mode,
            user_byte_order: ByteOrder::native(),
        };
        Ok((opts, row_bytes))
    }
}

impl Codec for SgiLogTiffCodec {
    fn name(&self) -> &'static str {
        match self.scheme {
            SgiLogScheme::SgiLog => "SGILog",
            SgiLogScheme::SgiLog24 => "SGILog24",
        }
    }

    fn scheme(&self) -> u16 {
        match self.scheme {
            SgiLogScheme::SgiLog => compression::SGILOG,
            SgiLogScheme::SgiLog24 => compression::SGILOG24,
        }
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        Self::validate_geometry(
            self.scheme,
            params.photometric,
            params.planar_config,
            params.samples_per_pixel,
        )?;
        self.sample_format = params.sample_format;
        let fmt = self.resolved_fmt(params.bits_per_sample, params.sample_format);
        let _ = Self::pixel_bytes(self.scheme, params.photometric, fmt)?;
        if params.effective_row_width() == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "SGILog width must be non-zero",
            )));
        }
        self.decode_ready = true;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "SgiLogTiffCodec::setup_decode must be called before decoding",
            )));
        }
        let (opts, _) = self.build_options(params, output.len())?;
        let width = opts.width as usize;
        let rows = opts.rows as usize;
        let total_pixels = width.saturating_mul(rows);
        let internal_bytes = match (self.scheme, params.photometric) {
            (SgiLogScheme::SgiLog, Photometric::LogL) => total_pixels
                .saturating_mul(2)
                .saturating_add(width.saturating_mul(2)),
            (SgiLogScheme::SgiLog, _) => total_pixels
                .saturating_mul(4)
                .saturating_add(width.saturating_mul(4)),
            (SgiLogScheme::SgiLog24, _) => total_pixels.saturating_mul(3),
        };
        let (tracker, _output_guard) = check_decompression_budget_resolved(
            params,
            input.len(),
            internal_bytes.max(output.len()),
            output.len(),
        )?;
        SgiLogCodec::new(opts).decode_with_state_tracked(
            input,
            output,
            &mut self.state,
            Some(&tracker),
        )
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        self.setup_decode(params)?;
        if self.resolved_fmt(params.bits_per_sample, params.sample_format)
            == SgiLogDataFmt::EightBit
        {
            return Err(TiffError::InvalidParameter(String::from(
                "SGILog encode does not support SGILOGDATAFMT_8BIT",
            )));
        }
        self.encode_ready = true;
        self.pending_tag_sync = true;
        Ok(())
    }

    fn pre_encode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.encode_ready {
            self.setup_encode(params)?;
        }
        Ok(())
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        if !self.encode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "SgiLogTiffCodec::setup_encode must be called before encoding",
            )));
        }
        let (opts, _) = self.build_options(params, input.len())?;
        let tracker = params.resolved_tracker()?;
        SgiLogCodec::new(opts).encode_into_with_state_tracked(
            input,
            output,
            &mut self.state,
            Some((&tracker, params.alloc_tracker.is_some())),
        )
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.encode_ready = false;
        self.pending_tag_sync = false;
        self.state.clear();
    }
}

impl RasterCodec for SgiLogTiffCodec {
    fn handles_predictor_and_swab_internally(&self) -> bool {
        true
    }

    fn effective_user_row_bytes(&self, layout: &StrileLayout) -> Option<Result<u64>> {
        let width = if layout.is_tiled {
            layout.tile_width
        } else {
            layout.image_width
        };
        self.effective_user_row_bytes_for_width(layout, width)
    }

    fn effective_user_row_bytes_for_width(
        &self,
        layout: &StrileLayout,
        width: u32,
    ) -> Option<Result<u64>> {
        if let Err(err) = Self::validate_geometry(
            self.scheme,
            layout.photometric,
            layout.planar_config,
            layout.samples_per_pixel,
        ) {
            return Some(Err(err));
        }
        let fmt = self.resolved_fmt(layout.bits_per_sample, self.sample_format);
        let res = Self::pixel_bytes(self.scheme, layout.photometric, fmt)
            .map(|per_px| u64::from(width) * per_px);
        Some(res)
    }

    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            tag_ids::SAMPLEFORMAT => {
                if let Some(raw) = value.as_u32()
                    && let Ok(u) = u16::try_from(raw)
                    && let Ok(sf) = SampleFormat::from_u16(u)
                {
                    self.sample_format = sf;
                }
                Ok(true)
            }
            tag_ids::SGILOGDATAFMT => {
                let Some(raw) = value.as_i32() else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "SGILogDataFmt expects integer",
                    )));
                };
                self.explicit_fmt = Some(SgiLogDataFmt::from_i32(raw)?);
                Ok(true)
            }
            tag_ids::SGILOGENCODE => {
                let Some(raw) = value.as_i32() else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "SGILogEncode expects integer",
                    )));
                };
                self.encode_mode = SgiLogEncode::from_i32(raw)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::SGILOGDATAFMT => self
                .explicit_fmt
                .map(|fmt| CodecOptionValue::I32(fmt.as_i32())),
            tag_ids::SGILOGENCODE => Some(CodecOptionValue::I32(self.encode_mode.as_i32())),
            _ => None,
        }
    }

    fn take_post_encode_tags(&mut self) -> Vec<(u32, TagValue)> {
        if !self.pending_tag_sync {
            return Vec::new();
        }
        self.pending_tag_sync = false;
        vec![
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16])),
            (
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![SampleFormat::Int as u16]),
            ),
        ]
    }
}

#[derive(Clone)]
struct RasterEntry {
    scheme: u16,
    name: String,
    factory: RasterCodecFactory,
}

/// Unified codec registry combining all `s1-t15-t16-codecs` built-ins (`None`, `LZW`,
/// `NeXT`, `PackBits`, `ThunderScan`), `s1-t17-t18-codecs` built-ins (`CCITT`,
/// `PixarLog`, `SGILog`), and LIFO user/plugin overrides (`S1-T19` hook).
#[derive(Clone)]
pub struct RasterCodecRegistry {
    base: CodecRegistry,
    builtin_raster: Vec<RasterEntry>,
    user_overrides: Vec<RasterEntry>,
}

impl core::fmt::Debug for RasterCodecRegistry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RasterCodecRegistry")
            .field("base", &self.base)
            .field("builtin_raster_count", &self.builtin_raster.len())
            .field("user_override_count", &self.user_overrides.len())
            .finish()
    }
}

impl Default for RasterCodecRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl RasterCodecRegistry {
    /// Creates a registry populated with all 21 built-in TIFF compression schemes.
    #[must_use]
    pub fn new() -> Self {
        Self::with_builtins()
    }

    /// Creates a registry populated with all 21 built-in TIFF compression schemes.
    #[must_use]
    pub fn with_builtin_codecs() -> Self {
        Self::with_builtins()
    }

    /// Creates a registry populated with all 21 built-in TIFF compression schemes
    /// (`None`, `CCITT RLE/RLEW/G3/G4`, `LZW`, `OJPEG`, `JPEG`, `AdobeDeflate`/`Deflate`,
    /// `NeXT`, `PackBits`, `ThunderScan`, `PixarLog`, `ISO JBIG`, `SGILog`/`SGILog24`,
    /// `LERC`, `LZMA`, `ZSTD`, `WEBP`).
    #[must_use]
    pub fn with_builtins() -> Self {
        let builtin_raster = vec![
            RasterEntry {
                scheme: compression::CCITT_RLE,
                name: String::from("CCITT RLE"),
                factory: Arc::new(|| Box::new(CcittTiffCodec::new(CcittScheme::Rle))),
            },
            RasterEntry {
                scheme: compression::CCITT_FAX3,
                name: String::from("CCITT Group 3"),
                factory: Arc::new(|| Box::new(CcittTiffCodec::new(CcittScheme::Fax3))),
            },
            RasterEntry {
                scheme: compression::CCITT_FAX4,
                name: String::from("CCITT Group 4"),
                factory: Arc::new(|| Box::new(CcittTiffCodec::new(CcittScheme::Fax4))),
            },
            RasterEntry {
                scheme: compression::CCITT_RLEW,
                name: String::from("CCITT RLE/W"),
                factory: Arc::new(|| Box::new(CcittTiffCodec::new(CcittScheme::Rlew))),
            },
            RasterEntry {
                scheme: compression::PIXARLOG,
                name: String::from("PixarLog"),
                factory: Arc::new(|| Box::new(PixarLogTiffCodec::new())),
            },
            RasterEntry {
                scheme: compression::SGILOG,
                name: String::from("SGILog"),
                factory: Arc::new(|| Box::new(SgiLogTiffCodec::new(SgiLogScheme::SgiLog))),
            },
            RasterEntry {
                scheme: compression::SGILOG24,
                name: String::from("SGILog24"),
                factory: Arc::new(|| Box::new(SgiLogTiffCodec::new(SgiLogScheme::SgiLog24))),
            },
            RasterEntry {
                scheme: compression::OJPEG,
                name: String::from("Old-style JPEG"),
                factory: Arc::new(|| Box::new(OjpegCodec::new())),
            },
            RasterEntry {
                scheme: compression::JPEG,
                name: String::from("JPEG"),
                factory: Arc::new(|| Box::new(JpegCodec::new())),
            },
            RasterEntry {
                scheme: compression::ADOBE_DEFLATE,
                name: String::from("AdobeDeflate"),
                factory: Arc::new(|| Box::new(DeflateCodec::adobe_deflate())),
            },
            RasterEntry {
                scheme: compression::DEFLATE,
                name: String::from("Deflate"),
                factory: Arc::new(|| Box::new(DeflateCodec::legacy_deflate())),
            },
            RasterEntry {
                scheme: compression::JBIG,
                name: String::from("ISO JBIG"),
                factory: Arc::new(|| Box::new(JbigCodec::new())),
            },
            RasterEntry {
                scheme: compression::LERC,
                name: String::from("LERC"),
                factory: Arc::new(|| Box::new(LercCodec::new())),
            },
            RasterEntry {
                scheme: compression::LZMA,
                name: String::from("LZMA"),
                factory: Arc::new(|| Box::new(LzmaCodec::new())),
            },
            RasterEntry {
                scheme: compression::ZSTD,
                name: String::from("ZSTD"),
                factory: Arc::new(|| Box::new(ZstdCodec::new())),
            },
            RasterEntry {
                scheme: compression::WEBP,
                name: String::from("WEBP"),
                factory: Arc::new(|| Box::new(WebpCodec::new())),
            },
        ];
        Self {
            base: CodecRegistry::with_builtins(),
            builtin_raster,
            user_overrides: Vec::new(),
        }
    }

    /// Registers a standard `s1-t15-t16-codecs` [`Codec`] plugin factory in LIFO order.
    pub fn register_codec<F>(&mut self, scheme: u16, name: impl Into<String>, factory: F)
    where
        F: Fn() -> Box<dyn Codec> + Send + Sync + 'static,
    {
        let shared: Arc<dyn Fn() -> Box<dyn Codec> + Send + Sync> = Arc::new(factory);
        let name_str = name.into();
        self.user_overrides.push(RasterEntry {
            scheme,
            name: name_str,
            factory: Arc::new(move || Box::new(BasicCodecAdapter::new(shared()))),
        });
    }

    /// Registers a rich [`RasterCodec`] plugin factory (used by `S1-T19` external codecs) in LIFO order.
    pub fn register_raster_codec<F>(&mut self, scheme: u16, name: impl Into<String>, factory: F)
    where
        F: Fn() -> Box<dyn RasterCodec> + Send + Sync + 'static,
    {
        self.user_overrides.push(RasterEntry {
            scheme,
            name: name.into(),
            factory: Arc::new(factory),
        });
    }

    /// Removes the most recent user/plugin registration for `scheme`, restoring any prior override or built-in.
    pub fn unregister_codec(&mut self, scheme: u16) -> Result<()> {
        if let Some(idx) = self.user_overrides.iter().rposition(|e| e.scheme == scheme) {
            self.user_overrides.remove(idx);
            Ok(())
        } else {
            Err(TiffError::UnsupportedCodec(scheme))
        }
    }

    /// Looks up metadata for `scheme`.
    #[must_use]
    pub fn find_codec(&self, scheme: u16) -> Option<CodecInfo> {
        let is_builtin = BUILTIN_SCHEMES.iter().any(|&(s, _)| s == scheme);
        if let Some(u) = self
            .user_overrides
            .iter()
            .rev()
            .find(|e| e.scheme == scheme)
        {
            return Some(CodecInfo {
                scheme,
                name: u.name.clone(),
                is_builtin,
                is_configured: true,
            });
        }
        if let Some(r) = self.builtin_raster.iter().find(|e| e.scheme == scheme) {
            return Some(CodecInfo {
                scheme,
                name: r.name.clone(),
                is_builtin,
                is_configured: true,
            });
        }
        self.base.find_codec(scheme)
    }

    /// Returns `true` when `scheme` has an active factory configured.
    #[must_use]
    pub fn is_codec_configured(&self, scheme: u16) -> bool {
        self.find_codec(scheme)
            .is_some_and(|info| info.is_configured)
    }

    /// Instantiates a fresh [`RasterCodec`] for `scheme`, or returns [`TiffError::UnsupportedCodec`].
    pub fn create_codec(&self, scheme: u16) -> Result<Box<dyn RasterCodec>> {
        if let Some(u) = self
            .user_overrides
            .iter()
            .rev()
            .find(|e| e.scheme == scheme)
        {
            return Ok((u.factory)());
        }
        if let Some(r) = self.builtin_raster.iter().find(|e| e.scheme == scheme) {
            return Ok((r.factory)());
        }
        let basic = self.base.create_codec(scheme)?;
        Ok(Box::new(BasicCodecAdapter::new(basic)))
    }

    /// Lists all currently configured codecs.
    #[must_use]
    pub fn get_configured_codecs(&self) -> Vec<CodecInfo> {
        let mut out = Vec::new();
        let mut seen = Vec::new();
        for u in self.user_overrides.iter().rev() {
            if !seen.contains(&u.scheme) {
                seen.push(u.scheme);
                let is_builtin = BUILTIN_SCHEMES.iter().any(|&(s, _)| s == u.scheme);
                out.push(CodecInfo {
                    scheme: u.scheme,
                    name: u.name.clone(),
                    is_builtin,
                    is_configured: true,
                });
            }
        }
        for b in BUILTIN_SCHEMES {
            if !seen.contains(&b.0)
                && let Some(info) = self.find_codec(b.0)
                && info.is_configured
            {
                seen.push(b.0);
                out.push(info);
            }
        }
        out
    }

    /// Lists all 21 built-in schemes plus any registered custom schemes.
    #[must_use]
    pub fn all_known_codecs(&self) -> Vec<CodecInfo> {
        let mut out = Vec::with_capacity(BUILTIN_SCHEMES.len() + self.user_overrides.len());
        let mut seen = Vec::new();
        for &(scheme, _) in BUILTIN_SCHEMES {
            seen.push(scheme);
            if let Some(info) = self.find_codec(scheme) {
                out.push(info);
            }
        }
        for u in self.user_overrides.iter().rev() {
            if !seen.contains(&u.scheme) {
                seen.push(u.scheme);
                out.push(CodecInfo {
                    scheme: u.scheme,
                    name: u.name.clone(),
                    is_builtin: false,
                    is_configured: true,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::test_asserts::assert_alloc_limit;
    use crate::common::OpenOptions;

    #[test]
    fn ccitt_get_option_scoped_and_classic_rtc_final_strip_only() {
        let rle = CcittTiffCodec::new(CcittScheme::Rle);
        assert_eq!(rle.get_option(tag_ids::GROUP3OPTIONS), None);
        assert_eq!(rle.get_option(tag_ids::GROUP4OPTIONS), None);

        let mut g3 = CcittTiffCodec::new(CcittScheme::Fax3);
        assert_eq!(g3.get_option(tag_ids::GROUP3OPTIONS), None);
        assert_eq!(g3.get_option(tag_ids::GROUP4OPTIONS), None);
        g3.set_option(tag_ids::GROUP3OPTIONS, &CodecOptionValue::U32(4))
            .unwrap();
        assert_eq!(
            g3.get_option(tag_ids::GROUP3OPTIONS),
            Some(CodecOptionValue::U32(4))
        );
        g3.set_option(tag_ids::FAXMODE, &CodecOptionValue::U32(0))
            .unwrap();
        let mut params = CodecParams::for_strip(compression::CCITT_FAX3, 16, 4, 1, 1).unwrap();
        params.rows_per_strip = 2;
        g3.setup_encode(&params).unwrap();
        let mut s0 = Vec::new();
        let mut s1 = Vec::new();
        g3.encode_strip_or_tile(&params, &[0xFF; 4], &mut s0)
            .unwrap();
        g3.encode_strip_or_tile(&params, &[0xFF; 4], &mut s1)
            .unwrap();
        // Final strip includes byte-aligned 6*EOL RTC so it is noticeably longer than strip 0.
        assert!(s1.len() >= s0.len() + 9);
    }

    #[test]
    fn pixarlog_and_sgilog_validation_and_budget() {
        let mut px = PixarLogTiffCodec::new();
        let mut p_bad = CodecParams::for_strip(compression::PIXARLOG, 4, 1, 8, 3).unwrap();
        p_bad.sample_format = SampleFormat::Int;
        assert!(px.setup_decode(&p_bad).is_err());

        px.set_option(
            tag_ids::PIXARLOGDATAFMT,
            &CodecOptionValue::I32(PixarLogDataFmt::EightBitAbgr.as_i32()),
        )
        .unwrap();
        p_bad.sample_format = SampleFormat::Uint;
        assert!(px.setup_decode(&p_bad).is_err());

        // Budget includes row_codes (row_samples * 2) alongside raw_bytes.
        let mut px_8 = PixarLogTiffCodec::new();
        let mut p_wide = CodecParams::for_strip(compression::PIXARLOG, 4096, 1, 8, 1).unwrap();
        p_wide.open_options = OpenOptions {
            max_cumulated_mem_alloc: Some(12_000),
            ..OpenOptions::default()
        };
        px_8.setup_decode(&p_wide).unwrap();
        // raw_bytes = 8192, row_codes = 8192 -> 16384 > 12000.
        crate::codecs::test_asserts::assert_alloc_limit(px_8.decode_strip_or_tile(
            &p_wide,
            &[0x78, 0x9c],
            &mut vec![0u8; 4096],
        ));

        let mut sgi = SgiLogTiffCodec::new(SgiLogScheme::SgiLog);
        let mut p_sep = CodecParams::for_strip(compression::SGILOG, 4, 1, 16, 3).unwrap();
        p_sep.photometric = Photometric::LogLuv;
        p_sep.sample_format = SampleFormat::Int;
        p_sep.planar_config = PlanarConfig::Separate;
        assert!(sgi.setup_decode(&p_sep).is_err());
        assert!(sgi.setup_encode(&p_sep).is_err());

        let mut p_spp = CodecParams::for_strip(compression::SGILOG, 4, 1, 16, 4).unwrap();
        p_spp.photometric = Photometric::LogL;
        p_spp.sample_format = SampleFormat::Int;
        assert!(sgi.setup_decode(&p_spp).is_err());

        // BasicCodecAdapter::inspect_sof_subsampling delegation (L195-197).
        let adapter = BasicCodecAdapter::new(Box::new(crate::codecs::JpegCodec::new()));
        assert_eq!(
            adapter.inspect_sof_subsampling(&[0xFF, 0xD8, 0xFF, 0xD9]),
            None
        );
    }

    #[test]
    fn pixarlog_sgilog_ccitt_effective_row_bytes_void_and_tracker_cleanup() {
        use crate::common::SampleFormat;
        use crate::strile::StrileLayout;

        // PixarLog: (11, Void) & (12, Void) + effective_user_row_bytes_for_width + shared tracker cleanup.
        let px = PixarLogTiffCodec::new();
        let layout_11 = StrileLayout::new_stripped(32, 4, 1, 11, 4);
        assert_eq!(
            px.effective_user_row_bytes_for_width(&layout_11, 64)
                .transpose()
                .unwrap(),
            Some(128)
        );
        let mut px_void_11 = CodecParams::for_strip(compression::PIXARLOG, 8, 2, 11, 1).unwrap();
        px_void_11.sample_format = SampleFormat::Void;
        let mut px_c = PixarLogTiffCodec::new();
        assert!(px_c.setup_decode(&px_void_11).is_ok());

        let mut px_void_12 = CodecParams::for_strip(compression::PIXARLOG, 8, 2, 12, 1).unwrap();
        px_void_12.sample_format = SampleFormat::Void;
        assert!(px_c.setup_decode(&px_void_12).is_ok());

        let mut px_params = CodecParams::for_strip(compression::PIXARLOG, 16, 4, 8, 1).unwrap();
        px_params.open_options.max_cumulated_mem_alloc = Some(4096);
        let px_tracker = px_params.resolved_tracker().unwrap();
        px_params.alloc_tracker = Some(Arc::clone(&px_tracker));
        let mut px_enc = Vec::new();
        let px_in = vec![42u8; 64];
        px_c.setup_encode(&px_params).unwrap();
        px_c.encode_strip_or_tile(&px_params, &px_in, &mut px_enc)
            .unwrap();
        assert!(px_tracker.used_bytes() > 0);
        px_c.cleanup();
        assert_eq!(px_tracker.used_bytes(), 0);

        let mut px_dec = vec![0u8; 64];
        px_c.setup_decode(&px_params).unwrap();
        assert_eq!(
            px_c.decode_strip_or_tile(&px_params, &px_enc, &mut px_dec)
                .unwrap(),
            64
        );
        assert!(px_tracker.used_bytes() > 0);
        px_c.cleanup();
        assert_eq!(px_tracker.used_bytes(), 0);

        // SgiLog: effective_user_row_bytes_for_width + shared tracker plane+output budget + cleanup.
        let mut sgi = SgiLogTiffCodec::new(SgiLogScheme::SgiLog);
        let mut sgi_layout = StrileLayout::new_stripped(16, 4, 3, 16, 4);
        sgi_layout.photometric = Photometric::LogLuv;
        assert_eq!(
            sgi.effective_user_row_bytes_for_width(&sgi_layout, 32)
                .transpose()
                .unwrap(),
            Some(32 * 12)
        );
        let mut sgi_params = CodecParams::for_strip(compression::SGILOG, 16, 4, 16, 3).unwrap();
        sgi_params.photometric = Photometric::LogLuv;
        sgi_params.sample_format = SampleFormat::IeeeFp;
        sgi_params.open_options.max_cumulated_mem_alloc = Some(2048);
        let sgi_tracker = sgi_params.resolved_tracker().unwrap();
        sgi_params.alloc_tracker = Some(Arc::clone(&sgi_tracker));
        let mut sgi_enc = Vec::new();
        let sgi_in = vec![0u8; 16 * 4 * 12];
        sgi.setup_encode(&sgi_params).unwrap();
        sgi.encode_strip_or_tile(&sgi_params, &sgi_in, &mut sgi_enc)
            .unwrap();
        assert!(sgi_tracker.used_bytes() > 0);
        sgi.cleanup();
        assert_eq!(sgi_tracker.used_bytes(), 0);

        let mut sgi_dec = vec![0u8; sgi_in.len()];
        sgi.setup_decode(&sgi_params).unwrap();
        assert_eq!(
            sgi.decode_strip_or_tile(&sgi_params, &sgi_enc, &mut sgi_dec)
                .unwrap(),
            sgi_in.len()
        );
        assert!(sgi_tracker.used_bytes() > 0);
        sgi.cleanup();
        assert_eq!(sgi_tracker.used_bytes(), 0);

        // CcittTiffCodec forwards resolved tracker and transient output guard when alloc_tracker is None.
        let mut f4 = CcittTiffCodec::new(CcittScheme::Fax4);
        let mut cc_params = CodecParams::for_strip(compression::CCITT_FAX4, 64, 4, 1, 1).unwrap();
        f4.setup_encode(&cc_params).unwrap();
        let mut cc_enc = Vec::new();
        f4.encode_strip_or_tile(&cc_params, &[0u8; 32], &mut cc_enc)
            .unwrap();
        cc_params.open_options.max_cumulated_mem_alloc = Some(16);
        f4.setup_decode(&cc_params).unwrap();
        crate::codecs::test_asserts::assert_alloc_limit(f4.decode_strip_or_tile(
            &cc_params,
            &cc_enc,
            &mut [0u8; 32],
        ));
    }

    #[test]
    fn codec_bridge_tracked_slot_edges_defaults_and_tiled_row_bytes() {
        use crate::codecs::dump::DumpModeCodec;
        use crate::common::OpenOptions;
        use crate::strile::StrileLayout;

        crate::codecs::test_asserts::assert_overflow(checked_slice_rows(
            usize::MAX,
            1,
            "overflow_ctx",
        ));

        let t1 = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(512),
            ..OpenOptions::default()
        }));
        let t2 = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(512),
            ..OpenOptions::default()
        }));
        let mut slot = TrackedSlot::new();
        // Empty slot + zero bytes is a no-op (line 125).
        slot.reserve_bytes(&t1, 0).unwrap();
        assert_eq!(t1.used_bytes(), 0);
        // Reserve 64 on t1, then switch to t2 with smaller target_bytes=32 (line 116).
        slot.reserve_bytes(&t1, 64).unwrap();
        assert_eq!(t1.used_bytes(), 64);
        slot.reserve_bytes(&t2, 32).unwrap();
        assert_eq!(t1.used_bytes(), 0);
        assert_eq!(t2.used_bytes(), 32);
        // Zero out on t2, then switch back to t1 with 0 bytes (line 118 false branch).
        slot.reserve_bytes(&t2, 0).unwrap();
        slot.reserve_bytes(&t1, 0).unwrap();
        assert_eq!(t2.used_bytes(), 0);
        assert_eq!(t1.used_bytes(), 0);
        slot.release();

        // CcittTiffCodec::pre_encode resets encode_rows_written when >= image_length (line 679).
        let mut ccitt = CcittTiffCodec::new(CcittScheme::Fax4);
        let cc_params = CodecParams::for_strip(compression::CCITT_FAX4, 8, 2, 1, 1).unwrap();
        ccitt.setup_encode(&cc_params).unwrap();
        let mut cc_out = Vec::new();
        ccitt
            .encode_strip_or_tile(&cc_params, &[0xFF, 0xFF], &mut cc_out)
            .unwrap();
        assert_eq!(ccitt.encode_rows_written, 2);
        ccitt.pre_encode(&cc_params, 1).unwrap();
        assert_eq!(ccitt.encode_rows_written, 0);
        assert!(ccitt.handles_fill_order_internally());
        assert_eq!(ccitt.take_post_decode_tags(), Vec::new());

        // PixarLogTiffCodec & SgiLogTiffCodec effective_user_row_bytes on tiled layouts (line 1060).
        let px = PixarLogTiffCodec::new();
        let tiled_px = StrileLayout::new_tiled(64, 64, 16, 16, 1, 8);
        assert_eq!(
            px.effective_user_row_bytes(&tiled_px).transpose().unwrap(),
            Some(16)
        );
        let mut sgi = SgiLogTiffCodec::new(SgiLogScheme::SgiLog);
        let mut tiled_sgi = StrileLayout::new_tiled(64, 64, 16, 16, 1, 16);
        tiled_sgi.photometric = Photometric::LogL;
        assert_eq!(
            sgi.effective_user_row_bytes(&tiled_sgi)
                .transpose()
                .unwrap(),
            Some(16 * 4)
        );
        assert_eq!(
            sgi.set_option(
                tag_ids::SAMPLEFORMAT,
                &CodecOptionValue::U32(u32::from(SampleFormat::Int as u16))
            ),
            Ok(true)
        );
        assert_eq!(
            sgi.effective_user_row_bytes(&tiled_sgi)
                .transpose()
                .unwrap(),
            Some(16 * 2)
        );
        assert!(
            SgiLogTiffCodec::pixel_bytes(
                SgiLogScheme::SgiLog24,
                Photometric::LogL,
                SgiLogDataFmt::Float,
            )
            .is_err()
        );

        // RasterCodec trait defaults via BasicCodecAdapter + CodecOptionValue edge cases.
        let mut basic = BasicCodecAdapter::new(Box::new(DumpModeCodec::new()));
        assert!(!RasterCodec::supports_predictor(&basic));
        assert!(!basic.handles_fill_order_internally());
        assert!(!basic.handles_predictor_and_swab_internally());
        assert!(basic.effective_user_row_bytes(&tiled_px).is_none());
        assert!(
            basic
                .effective_user_row_bytes_for_width(&tiled_px, 16)
                .is_none()
        );
        assert_eq!(
            basic.set_option(tag_ids::COMPRESSION, &CodecOptionValue::U32(1)),
            Ok(false)
        );
        assert_eq!(basic.get_option(tag_ids::COMPRESSION), None);
        assert_eq!(basic.take_post_decode_tags(), Vec::new());
        assert_eq!(basic.take_post_encode_tags(), Vec::new());

        assert_eq!(CodecOptionValue::U64(u64::MAX).as_i32(), None);
        assert_eq!(CodecOptionValue::U64(u64::MAX).as_u32(), None);
        assert_eq!(CodecOptionValue::F64(1.0).as_i32(), None);
        assert_eq!(CodecOptionValue::F64(1.0).as_u32(), None);
    }

    #[test]
    fn codec_bridge_error_branches_guards_and_registry_overrides() {
        use crate::codecs::dump::DumpModeCodec;
        use crate::codecs::test_asserts::{
            assert_alloc_limit, assert_codec_err, assert_invalid_param, assert_overflow,
        };
        use crate::common::OpenOptions;

        // 1. TrackedSlot::reserve_u8_for_params invalid tracker + tracker switch cap failure.
        let mut slot = TrackedSlot::default();
        let mut u8_buf = Vec::new();
        let mut invalid = CodecParams::default();
        invalid.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(slot.reserve_u8_for_params(&invalid, &mut u8_buf, 16));

        let ok16 = CodecParams::for_strip(compression::NONE, 16, 1, 8, 1).unwrap();
        slot.reserve_u8_for_params(&ok16, &mut u8_buf, 16).unwrap();
        let mut tight8 = ok16.clone();
        tight8.open_options.max_single_mem_alloc = Some(8);
        assert_alloc_limit(slot.reserve_u8_for_params(&tight8, &mut u8_buf, 16));
        slot.release();

        // 2. TrackedSlot::reserve_vec_for_len::<u64>: overflow, OOM capacity overflow, and MIN_NON_ZERO_CAP actual > max_single.
        let uncapped = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let mut u64_buf: Vec<u64> = Vec::new();
        assert_overflow(slot.reserve_vec_for_len(&uncapped, &mut u64_buf, usize::MAX / 2));
        assert_codec_err(slot.reserve_vec_for_len(
            &uncapped,
            &mut u64_buf,
            (isize::MAX as usize) / 8 + 1,
        ));
        let cap16 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(slot.reserve_vec_for_len(&cap16, &mut u64_buf, 1));
        slot.release();

        // 3. check_decompression_budget_resolved output_guard exceeding cap (`output_len > uncompressed_len`).
        let mut p_guard = CodecParams::for_strip(compression::NONE, 8, 1, 8, 1).unwrap();
        p_guard.open_options.max_single_mem_alloc = Some(16);
        assert_alloc_limit(check_decompression_budget_resolved(&p_guard, 1, 8, 32));

        // 4. OutputBudgetGuard::ensure_capacity and reserve_exact error branches.
        let mut out1 = vec![0u8; 1];
        let mut g_uncapped = OutputBudgetGuard::new(Arc::clone(&uncapped), false, &out1).unwrap();
        assert_overflow(g_uncapped.ensure_capacity(&mut out1, usize::MAX));
        assert_overflow(g_uncapped.reserve_exact(&mut out1, usize::MAX));
        let mut out0 = Vec::new();
        assert_codec_err(g_uncapped.ensure_capacity(&mut out0, (isize::MAX as usize) + 1));
        assert_codec_err(g_uncapped.reserve_exact(&mut out0, (isize::MAX as usize) + 1));

        let cap_u64max = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(u64::MAX),
            ..OpenOptions::default()
        }));
        let mut g_capped_huge = OutputBudgetGuard::new(cap_u64max, false, &out0).unwrap();
        assert_codec_err(g_capped_huge.ensure_capacity(&mut out0, (isize::MAX as usize) + 1));

        let mut g16 = OutputBudgetGuard::new(cap16, false, &out0).unwrap();
        assert_alloc_limit(g16.reserve_exact(&mut out0, 32));

        // 5. CcittTiffCodec expected_row_bytes error (image_width == 0 with bps=1, spp=1).
        let mut ccitt = CcittTiffCodec::new(CcittScheme::Fax4);
        let zero_w_ccitt = CodecParams::for_strip(compression::CCITT_FAX4, 0, 1, 1, 1).unwrap();
        crate::codecs::test_asserts::assert_err(
            ccitt.setup_decode(&zero_w_ccitt),
            crate::codecs::test_asserts::ExpectedErr::InvalidDims,
        );

        // 6. PixarLogTiffCodec::encode_strip_or_tile & SgiLogTiffCodec invalid options/tracker.
        let mut pxl = PixarLogTiffCodec::new();
        let pxl_ok = CodecParams::for_strip(compression::PIXARLOG, 4, 1, 8, 1).unwrap();
        pxl.setup_encode(&pxl_ok).unwrap();
        let mut pxl_bad = pxl_ok;
        pxl_bad.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(pxl.encode_strip_or_tile(&pxl_bad, &[1, 2, 3, 4], &mut Vec::new()));

        let mut sgi = SgiLogTiffCodec::new(SgiLogScheme::SgiLog);
        sgi.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(i32::from(crate::codecs::sgilog::SgiLogDataFmt::Raw as u16)),
        )
        .unwrap();
        let mut sgi_p = CodecParams::for_strip(compression::SGILOG, 4, 1, 8, 1).unwrap();
        sgi_p.photometric = Photometric::LogL;
        assert_invalid_param(sgi.setup_decode(&sgi_p));
        sgi.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(i32::from(
                crate::codecs::sgilog::SgiLogDataFmt::SixteenBit as u16,
            )),
        )
        .unwrap();
        let mut sgi_enc_p = sgi_p;
        sgi_enc_p.bits_per_sample = 16;
        sgi_enc_p.sample_format = SampleFormat::Int;
        sgi.setup_encode(&sgi_enc_p).unwrap();
        sgi.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(i32::from(crate::codecs::sgilog::SgiLogDataFmt::Raw as u16)),
        )
        .unwrap();
        assert_invalid_param(sgi.encode_strip_or_tile(&sgi_enc_p, &[0u8; 8], &mut Vec::new()));
        sgi.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(i32::from(
                crate::codecs::sgilog::SgiLogDataFmt::SixteenBit as u16,
            )),
        )
        .unwrap();
        let mut sgi_bad = sgi_enc_p;
        sgi_bad.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(sgi.encode_strip_or_tile(&sgi_bad, &[0u8; 8], &mut Vec::new()));

        // 7. RasterCodecRegistry get_configured_codecs / all_known_codecs when builtin overridden.
        let mut reg = RasterCodecRegistry::with_builtin_codecs();
        reg.register_codec(compression::LZW, "CustomLZW", || {
            Box::new(DumpModeCodec::new())
        });
        let custom = reg.create_codec(compression::LZW).unwrap();
        assert_eq!(custom.name(), "None");
        let configured = reg.get_configured_codecs();
        assert!(
            configured
                .iter()
                .any(|c| c.scheme == compression::LZW && c.name == "CustomLZW")
        );
        let all = reg.all_known_codecs();
        assert!(
            all.iter()
                .any(|c| c.scheme == compression::LZW && c.name == "CustomLZW")
        );
    }

    #[test]
    fn ccitt_codec_bridge_encode_decode_state_and_guard_single_cap() {
        // 1. OutputBudgetGuard::grow_to when max_single_mem_alloc falls between `needed` and `doubled`.
        let cap100 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(100),
            ..OpenOptions::default()
        }));
        let mut buf = vec![0u8; 64];
        let mut g100 = OutputBudgetGuard::new(Arc::clone(&cap100), false, &buf).unwrap();
        // `needed` = 80 <= 100 < `doubled` = 128 -> clamps cleanly to `needed`.
        g100.ensure_capacity(&mut buf, 16).unwrap();
        assert!(buf.capacity() >= 80 && buf.capacity() <= 100);
        // Exceeding `max_single_mem_alloc` fails cleanly.
        assert_alloc_limit(g100.ensure_capacity(&mut buf, 64));

        // 2. CcittTiffCodec multi-strip encode/decode state reuse + Clone + cleanup + encode limit.
        let mut params = CodecParams::for_strip(compression::CCITT_FAX4, 65_536, 1, 1, 1).unwrap();
        params.photometric = Photometric::MinIsWhite;
        params.open_options.max_single_mem_alloc = Some(1024);

        let mut codec = CcittTiffCodec::new(CcittScheme::Fax4);
        codec.setup_encode(&params).unwrap();
        codec.setup_decode(&params).unwrap();

        let white_row = vec![0u8; 65_536 / 8];
        let mut encoded = Vec::new();
        codec.pre_encode(&params, 0).unwrap();
        codec
            .encode_strip_or_tile(&params, &white_row, &mut encoded)
            .unwrap();

        let mut decoded = vec![0xFFu8; white_row.len()];
        // `decode_strip_or_tile` checks `output.len()` (8192) against `max_single_mem_alloc` (1024).
        assert_alloc_limit(codec.decode_strip_or_tile(&params, &encoded, &mut decoded));

        let mut dec_params = params.clone();
        dec_params.open_options.max_single_mem_alloc = Some(16_384);
        codec.pre_decode(&dec_params, 0).unwrap();
        assert_eq!(
            codec
                .decode_strip_or_tile(&dec_params, &encoded, &mut decoded)
                .unwrap(),
            white_row.len()
        );
        assert_eq!(decoded, white_row);

        let cloned = codec.clone();
        assert_eq!(cloned.last_decode_report().bad_fax_lines, 0);

        let dense_row = vec![0xAAu8; 65_536 / 8];
        let mut dense_out = Vec::new();
        assert_alloc_limit(codec.encode_strip_or_tile(&params, &dense_row, &mut dense_out));
        codec.cleanup();
    }
}
