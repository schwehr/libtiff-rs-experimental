// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Strip, strip-chopping, and 2D/3D tile geometry calculations and strile arrays.

use std::sync::{Arc, OnceLock};

use crate::common::{
    AllocTracker, OpenOptions, OwnedAllocReservation, Photometric, PlanarConfig, Result, TiffError,
    compression,
};

/// Default target strip byte size as `u32` (`8 KiB`).
const STRIP_SIZE_DEFAULT_U32: u32 = 8192;

/// Default target strip byte size (`8 KiB`) used by `default_strip_size` and `STRIPCHOP`.
pub const STRIP_SIZE_DEFAULT: u64 = 8192;

/// Default tile dimension (`256`) used by `default_tile_size` when an axis is invalid or unset.
pub const TILE_SIZE_DEFAULT: u32 = 256;

/// Tile dimension rounding granularity (`16` pixels) mandated by the TIFF specification.
pub const TILE_ROUNDUP: u32 = 16;

/// Sentinel value representing an unset `RowsPerStrip` tag (`(uint32_t)-1`).
pub const ROWSPERSTRIP_UNSET: u32 = u32::MAX;

/// Sentinel returned by C-compatible raw strip size helpers on missing/zero/out-of-bounds strips.
pub const INVALID_STRILE_SIZE: u64 = u64::MAX;

/// Parses the `'c'` (disable) / `'C'` (enable) strip-chopping open mode flags left-to-right.
///
/// Matches `LibTIFF` `TIFFOpen` mode semantics where `'C'` enables `STRIPCHOP` and `'c'`
/// disables `STRIPCHOP`. Unrecognized characters leave the current flag unchanged.
#[must_use]
pub fn parse_strip_chop_mode(mode: &str, default_strip_chop: bool) -> bool {
    let mut enabled = default_strip_chop;
    for ch in mode.bytes() {
        match ch {
            b'c' => enabled = false,
            b'C' => enabled = true,
            _ => {}
        }
    }
    enabled
}

/// Strile-relevant open mode flags parsed from a `TIFFOpen`-style mode string and [`OpenOptions`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenModeInfo {
    /// Whether the handle permits writing or appending (`'w'`, `'a'`, or `'+'`).
    pub is_write: bool,
    /// Whether `BigTIFF` (`64`-bit offsets/counts) was explicitly requested (`'8'`).
    pub is_bigtiff: bool,
    /// Whether automatic uncompressed single-strip chopping (`STRIPCHOP`) is enabled.
    pub strip_chop: bool,
    /// Whether strile array loading is deferred on read (`'D'`).
    pub defer_strile_load: bool,
}

impl OpenModeInfo {
    /// Parses a `TIFFOpen` mode string layered onto [`OpenOptions`].
    #[must_use]
    pub fn parse(mode: &str, opts: &OpenOptions) -> Self {
        let mut info = Self {
            is_write: false,
            is_bigtiff: false,
            strip_chop: opts.strip_chop,
            defer_strile_load: false,
        };
        for ch in mode.bytes() {
            match ch {
                b'w' | b'a' | b'+' => info.is_write = true,
                b'8' => info.is_bigtiff = true,
                b'c' => info.strip_chop = false,
                b'C' => info.strip_chop = true,
                b'D' => info.defer_strile_load = true,
                _ => {}
            }
        }
        info
    }
}

/// Converts a `u64` byte size to host `usize`, returning `Err(TiffError::Overflow)` if it exceeds
/// `isize::MAX` (`TIFF_TMSIZE_T_MAX` on 64-bit platforms).
pub fn checked_u64_to_tmsize(val: u64) -> Result<usize> {
    let signed = isize::try_from(val).map_err(|_| TiffError::Overflow("tmsize_t"))?;
    Ok(signed.cast_unsigned())
}

/// Clamps an unsigned `u64` size to host `isize` (`tmsize_t`), returning `0` on signed overflow,
/// matching C `LibTIFF` `_TIFFCastUInt64ToSSize` clamping in `TIFFScanlineSize` / `TIFFVStripSize`.
#[must_use]
pub fn clamp_u64_to_tmsize(val: u64) -> isize {
    isize::try_from(val).unwrap_or(0)
}

/// Clamps an unsigned `u64` size to 32-bit `i32` `tmsize_t`, returning `0` on signed overflow.
#[must_use]
pub fn clamp_u64_to_tmsize_32(val: u64) -> i32 {
    i32::try_from(val).unwrap_or(0)
}

/// Allocation lifecycle state for strip/tile offset and byte-count arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrileState {
    /// Strile arrays have not been allocated yet.
    #[default]
    Uninitialized,
    /// Strile array writing/allocation is deferred (`TIFFDeferStrileArrayWriting`).
    Deferred,
    /// Strile arrays are allocated and sized to the directory strip/tile count.
    Allocated,
    /// Single uncompressed strip is virtually chopped into uniform strips in O(1) memory.
    Chopped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChopLayout {
    orig_offset: u64,
    remaining: u64,
    strip_bytes: u64,
    count: u32,
    full_strips: u32,
}

impl ChopLayout {
    #[inline]
    const fn offset_at(self, idx: u32) -> u64 {
        if self.byte_count_at(idx) == 0 {
            0
        } else {
            self.orig_offset + (idx as u64) * self.strip_bytes
        }
    }

    #[inline]
    const fn byte_count_at(self, idx: u32) -> u64 {
        if idx < self.full_strips {
            self.strip_bytes
        } else if idx == self.full_strips {
            self.remaining - (self.full_strips as u64) * self.strip_bytes
        } else {
            0
        }
    }

    fn fill_offsets_into(&self, out: &mut Vec<u64>) {
        let n = self.count as usize;
        let full = (self.full_strips as usize).min(n);
        let mut off = self.orig_offset;
        for _ in 0..full {
            out.push(off);
            off += self.strip_bytes;
        }
        if full < n {
            let rem = self
                .remaining
                .saturating_sub((full as u64) * self.strip_bytes);
            out.push(if rem == 0 { 0 } else { off });
            if out.len() < n {
                out.resize(n, 0);
            }
        }
    }

    fn fill_byte_counts_into(&self, out: &mut Vec<u64>) {
        let n = self.count as usize;
        let full = (self.full_strips as usize).min(n);
        out.resize(full, self.strip_bytes);
        if full < n {
            let rem = self
                .remaining
                .saturating_sub((full as u64) * self.strip_bytes);
            out.push(rem);
            if out.len() < n {
                out.resize(n, 0);
            }
        }
    }

    fn try_build_with(
        &self,
        fill_fn: fn(&Self, &mut Vec<u64>),
        reserve_fn: fn(&mut Vec<u64>, usize) -> Result<()>,
    ) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        reserve_fn(&mut out, self.count as usize)?;
        fill_fn(self, &mut out);
        Ok(out)
    }

    fn try_build_offsets(&self) -> Result<Vec<u64>> {
        self.try_build_with(Self::fill_offsets_into, try_reserve_u64_exact)
    }

    fn try_build_byte_counts(&self) -> Result<Vec<u64>> {
        self.try_build_with(Self::fill_byte_counts_into, try_reserve_u64_exact)
    }
}

/// Storage and deferred-allocation controller for `StripOffsets`/`StripByteCounts` or
/// `TileOffsets`/`TileByteCounts`.
#[derive(Debug)]
pub struct StrileArrays {
    offsets: Vec<u64>,
    byte_counts: Vec<u64>,
    chop: Option<ChopLayout>,
    chop_offsets_cache: OnceLock<Vec<u64>>,
    chop_counts_cache: OnceLock<Vec<u64>>,
    chop_offsets_res: OnceLock<OwnedAllocReservation>,
    chop_counts_res: OnceLock<OwnedAllocReservation>,
    state: StrileState,
    strips_per_plane: u32,
    tracker: Option<Arc<AllocTracker>>,
    alloc_res: Option<OwnedAllocReservation>,
}

impl Default for StrileArrays {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for StrileArrays {
    fn clone(&self) -> Self {
        Self {
            offsets: self.offsets.clone(),
            byte_counts: self.byte_counts.clone(),
            chop: self.chop,
            chop_offsets_cache: OnceLock::new(),
            chop_counts_cache: OnceLock::new(),
            chop_offsets_res: OnceLock::new(),
            chop_counts_res: OnceLock::new(),
            state: self.state,
            strips_per_plane: self.strips_per_plane,
            tracker: self.tracker.clone(),
            alloc_res: None,
        }
    }
}

impl PartialEq for StrileArrays {
    fn eq(&self, other: &Self) -> bool {
        if self.state != other.state || self.strips_per_plane != other.strips_per_plane {
            return false;
        }
        match self.state {
            StrileState::Chopped => self.chop == other.chop,
            _ => self.offsets == other.offsets && self.byte_counts == other.byte_counts,
        }
    }
}

impl Eq for StrileArrays {}

impl StrileArrays {
    /// Creates an empty, uninitialized [`StrileArrays`] container.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            offsets: Vec::new(),
            byte_counts: Vec::new(),
            chop: None,
            chop_offsets_cache: OnceLock::new(),
            chop_counts_cache: OnceLock::new(),
            chop_offsets_res: OnceLock::new(),
            chop_counts_res: OnceLock::new(),
            state: StrileState::Uninitialized,
            strips_per_plane: 0,
            tracker: None,
            alloc_res: None,
        }
    }

    /// Attaches a shared [`AllocTracker`] so materialized strile arrays retain persistent budget.
    pub fn set_tracker(&mut self, tracker: Arc<AllocTracker>) {
        if let Some(cur) = self.tracker.as_ref()
            && Arc::ptr_eq(cur, &tracker)
        {
            return;
        }
        self.alloc_res = None;
        self.chop_offsets_cache = OnceLock::new();
        self.chop_counts_cache = OnceLock::new();
        self.chop_offsets_res = OnceLock::new();
        self.chop_counts_res = OnceLock::new();
        self.tracker = Some(tracker);
    }

    /// Attaches a shared [`AllocTracker`] and charges any already-loaded strile arrays to it.
    pub fn set_tracker_checked(&mut self, tracker: Arc<AllocTracker>) -> Result<()> {
        let (off_bytes, bc_bytes) = if self.state == StrileState::Chopped {
            (0, 0)
        } else {
            (
                (self.offsets.len() as u64).saturating_mul(8),
                (self.byte_counts.len() as u64).saturating_mul(8),
            )
        };
        let single_max = off_bytes.max(bc_bytes);
        let live_bytes = off_bytes.saturating_add(bc_bytes);
        if let Some(cur) = self.tracker.as_ref()
            && Arc::ptr_eq(cur, &tracker)
        {
            if live_bytes > 0 {
                self.sync_persistent_budget(live_bytes, single_max, None)?;
            } else {
                self.release_budget();
            }
            return Ok(());
        }
        let next_res = if live_bytes > 0 && tracker.is_capped() {
            tracker.check_single(single_max)?;
            Some(tracker.try_alloc_owned_aggregate(live_bytes)?)
        } else {
            None
        };
        self.alloc_res = next_res;
        self.chop_offsets_cache = OnceLock::new();
        self.chop_counts_cache = OnceLock::new();
        self.chop_offsets_res = OnceLock::new();
        self.chop_counts_res = OnceLock::new();
        self.tracker = Some(tracker);
        Ok(())
    }

    /// Releases any persistent strile allocation reservation held by this container.
    pub fn release_budget(&mut self) {
        if let Some(res) = self.alloc_res.as_mut() {
            res.release_all();
        }
    }

    fn sync_persistent_budget(
        &mut self,
        new_bytes: u64,
        single_max_bytes: u64,
        explicit_tracker: Option<&AllocTracker>,
    ) -> Result<()> {
        if let Some(owned) = self.tracker.as_ref() {
            if let Some(et) = explicit_tracker
                && !core::ptr::eq(Arc::as_ptr(owned), core::ptr::from_ref(et))
            {
                et.check_single(single_max_bytes)?;
                let _ = et.try_alloc_aggregate(new_bytes)?;
            }
            if owned.is_capped() || self.alloc_res.is_some() {
                owned.check_single(single_max_bytes)?;
                let res = self
                    .alloc_res
                    .get_or_insert_with(|| OwnedAllocReservation::zero(Arc::clone(owned)));
                res.resize_aggregate(new_bytes)?;
            }
        } else if let Some(et) = explicit_tracker {
            et.check_single(single_max_bytes)?;
            let _ = et.try_alloc_aggregate(new_bytes)?;
        }
        Ok(())
    }

    /// Returns the current lifecycle state of the strile arrays.
    #[must_use]
    pub const fn state(&self) -> StrileState {
        self.state
    }

    /// Returns the number of allocated strile entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        if let Some(chop) = self.chop {
            return chop.count as usize;
        }
        self.offsets.len()
    }

    /// Returns `true` when zero strile entries are currently stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when the strile arrays have been allocated (or virtually chopped).
    #[must_use]
    pub const fn is_allocated(&self) -> bool {
        matches!(self.state, StrileState::Allocated | StrileState::Chopped)
    }

    /// Returns `true` when strile allocation/writing is currently deferred.
    #[must_use]
    pub const fn is_deferred(&self) -> bool {
        matches!(self.state, StrileState::Deferred)
    }

    /// Returns the cached `strips_per_plane` value set during `setup_strips`.
    #[must_use]
    pub const fn strips_per_plane(&self) -> u32 {
        self.strips_per_plane
    }

    fn try_chop_cached<'a>(
        &self,
        chop: ChopLayout,
        cache: &'a OnceLock<Vec<u64>>,
        res_slot: &OnceLock<OwnedAllocReservation>,
        build_fn: fn(&ChopLayout) -> Result<Vec<u64>>,
    ) -> Result<&'a [u64]> {
        if let Some(cached) = cache.get() {
            return Ok(cached);
        }
        let res = if let Some(t) = self.tracker.as_ref()
            && t.is_capped()
        {
            let bytes = u64::from(chop.count).saturating_mul(8);
            Some(t.try_alloc_owned(bytes)?)
        } else {
            None
        };
        let built = build_fn(&chop)?;
        if cache.set(built).is_ok()
            && let Some(r) = res
            && let Err(unused) = res_slot.set(r)
        {
            drop(unused);
        }
        Ok(cache.get().expect("chop cache populated"))
    }

    /// Returns a slice of stored strip/tile file offsets, propagating allocation/budget failures
    /// while materializing lazily chopped arrays.
    pub fn try_offsets(&self) -> Result<&[u64]> {
        if self.state == StrileState::Chopped
            && let Some(chop) = self.chop
        {
            return self.try_chop_cached(
                chop,
                &self.chop_offsets_cache,
                &self.chop_offsets_res,
                ChopLayout::try_build_offsets,
            );
        }
        Ok(&self.offsets)
    }

    /// Returns a slice of stored strip/tile byte counts, propagating allocation/budget failures
    /// while materializing lazily chopped arrays.
    pub fn try_byte_counts(&self) -> Result<&[u64]> {
        if self.state == StrileState::Chopped
            && let Some(chop) = self.chop
        {
            return self.try_chop_cached(
                chop,
                &self.chop_counts_cache,
                &self.chop_counts_res,
                ChopLayout::try_build_byte_counts,
            );
        }
        Ok(&self.byte_counts)
    }

    /// Returns a slice of stored strip/tile file offsets.
    #[must_use]
    pub fn offsets(&self) -> &[u64] {
        self.try_offsets().unwrap_or(&self.offsets)
    }

    /// Returns a slice of stored strip/tile byte counts.
    #[must_use]
    pub fn byte_counts(&self) -> &[u64] {
        self.try_byte_counts().unwrap_or(&self.byte_counts)
    }

    /// Marks strile array allocation/writing as deferred (`TIFFDeferStrileArrayWriting`).
    ///
    /// Fails if strile arrays have already been allocated.
    pub fn defer(&mut self) -> Result<()> {
        if self.is_allocated() {
            return Err(TiffError::InvalidParameter(String::from(
                "cannot defer strile array writing after arrays are allocated",
            )));
        }
        self.state = StrileState::Deferred;
        Ok(())
    }

    fn rollback_budget(&mut self, prev_res_bytes: u64) {
        if let Some(res) = self.alloc_res.as_mut()
            && res.resize_aggregate(prev_res_bytes).is_err()
        {
            res.release_all();
        }
    }

    /// Allocates zero-initialized `offsets` and `byte_counts` arrays for `count` striles,
    /// enforcing `tracker` limits against `count * 16` bytes prior to allocation.
    pub fn allocate(
        &mut self,
        count: u32,
        strips_per_plane: u32,
        tracker: Option<&AllocTracker>,
    ) -> Result<()> {
        self.allocate_with(count, strips_per_plane, tracker, try_alloc_zeroed_u64_pair)
    }

    fn allocate_with(
        &mut self,
        count: u32,
        strips_per_plane: u32,
        tracker: Option<&AllocTracker>,
        pair_alloc: StrilePairAllocFn,
    ) -> Result<()> {
        let single_bytes = u64::from(count) * 8;
        let alloc_bytes = single_bytes * 2;
        let len = count as usize;
        let prev_res_bytes = self
            .alloc_res
            .as_ref()
            .map_or(0, OwnedAllocReservation::bytes);
        self.sync_persistent_budget(alloc_bytes, single_bytes, tracker)?;
        let (offsets, byte_counts) = match pair_alloc(len) {
            Ok(pair) => pair,
            Err(err) => {
                self.rollback_budget(prev_res_bytes);
                return Err(err);
            }
        };
        self.offsets = offsets;
        self.byte_counts = byte_counts;
        self.chop = None;
        self.chop_offsets_cache = OnceLock::new();
        self.chop_counts_cache = OnceLock::new();
        self.chop_offsets_res = OnceLock::new();
        self.chop_counts_res = OnceLock::new();
        self.strips_per_plane = strips_per_plane;
        self.state = StrileState::Allocated;
        Ok(())
    }

    /// Forces materialization of deferred strile arrays (`TIFFForceStrileArrayWriting`).
    pub fn force_allocate(
        &mut self,
        count: u32,
        strips_per_plane: u32,
        tracker: Option<&AllocTracker>,
    ) -> Result<()> {
        if self.is_allocated() {
            return Err(TiffError::InvalidParameter(String::from(
                "strile arrays are already materialized",
            )));
        }
        self.allocate(count, strips_per_plane, tracker)
    }

    fn take_or_build_chop_vec(
        cache: &mut OnceLock<Vec<u64>>,
        n: usize,
        chop: &ChopLayout,
        fill_fn: fn(&ChopLayout, &mut Vec<u64>),
        reserve_fn: fn(&mut Vec<u64>, usize) -> Result<()>,
    ) -> Result<Vec<u64>> {
        if let Some(cached) = cache.take() {
            return Ok(cached);
        }
        let mut v = Vec::new();
        reserve_fn(&mut v, n)?;
        fill_fn(chop, &mut v);
        Ok(v)
    }

    fn materialize_chop_if_needed(&mut self) -> Result<()> {
        self.materialize_chop_with(try_reserve_u64_exact)
    }

    fn materialize_chop_with(
        &mut self,
        reserve_fn: fn(&mut Vec<u64>, usize) -> Result<()>,
    ) -> Result<()> {
        if self.state != StrileState::Chopped {
            return Ok(());
        }
        let Some(chop) = self.chop else {
            return Ok(());
        };
        let single_bytes = u64::from(chop.count).saturating_mul(8);
        let total_bytes = single_bytes.saturating_mul(2);
        // Release any temporary chop cache reservations so persistent `alloc_res` can
        // claim the canonical materialized budget without double-counting.
        let prev_off_res = self.chop_offsets_res.take();
        let prev_cnt_res = self.chop_counts_res.take();
        drop(prev_off_res);
        drop(prev_cnt_res);
        if let Err(err) = self.sync_persistent_budget(total_bytes, single_bytes, None) {
            self.chop_offsets_cache = OnceLock::new();
            self.chop_counts_cache = OnceLock::new();
            return Err(err);
        }

        let n = chop.count as usize;
        let (offsets, counts) = match Self::take_or_build_chop_vec(
            &mut self.chop_offsets_cache,
            n,
            &chop,
            ChopLayout::fill_offsets_into,
            reserve_fn,
        )
        .and_then(|offsets| {
            let counts = Self::take_or_build_chop_vec(
                &mut self.chop_counts_cache,
                n,
                &chop,
                ChopLayout::fill_byte_counts_into,
                reserve_fn,
            )?;
            Ok((offsets, counts))
        }) {
            Ok(pair) => pair,
            Err(err) => {
                self.release_budget();
                return Err(err);
            }
        };

        self.chop = None;
        self.offsets = offsets;
        self.byte_counts = counts;
        self.state = StrileState::Allocated;
        Ok(())
    }

    /// Grows allocated strile arrays to `count` entries when `ImageLength` expands dynamically.
    pub fn grow_strips(
        &mut self,
        count: u32,
        strips_per_plane: u32,
        tracker: Option<&AllocTracker>,
    ) -> Result<()> {
        self.grow_strips_with(count, strips_per_plane, tracker, try_reserve_u64_exact)
    }

    fn grow_strips_with(
        &mut self,
        count: u32,
        strips_per_plane: u32,
        tracker: Option<&AllocTracker>,
        reserve_fn: fn(&mut Vec<u64>, usize) -> Result<()>,
    ) -> Result<()> {
        self.materialize_chop_if_needed()?;
        let len = count as usize;
        if len > self.offsets.len() {
            let add_len = len - self.offsets.len();
            let single_bytes = u64::from(count) * 8;
            let alloc_bytes = single_bytes * 2;
            let prev_res_bytes = self
                .alloc_res
                .as_ref()
                .map_or(0, OwnedAllocReservation::bytes);
            self.sync_persistent_budget(alloc_bytes, single_bytes, tracker)?;
            if let Err(err) = reserve_fn(&mut self.offsets, add_len)
                .and_then(|()| reserve_fn(&mut self.byte_counts, add_len))
            {
                self.rollback_budget(prev_res_bytes);
                return Err(err);
            }
            self.offsets.resize(len, 0);
            self.byte_counts.resize(len, 0);
        }
        self.strips_per_plane = strips_per_plane;
        self.state = StrileState::Allocated;
        Ok(())
    }

    /// Populates the strile arrays from pre-parsed IFD offset and byte-count vectors.
    pub fn load(
        &mut self,
        offsets: Vec<u64>,
        byte_counts: Vec<u64>,
        strips_per_plane: u32,
    ) -> Result<()> {
        if offsets.len() != byte_counts.len() {
            return Err(TiffError::CorruptIfd(format!(
                "strile offset count {} != bytecount count {}",
                offsets.len(),
                byte_counts.len()
            )));
        }
        let single_bytes = (offsets.len().max(byte_counts.len()) as u64).saturating_mul(8);
        let total_bytes = u64::try_from(offsets.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(16);
        self.sync_persistent_budget(total_bytes, single_bytes, None)?;
        self.offsets = offsets;
        self.byte_counts = byte_counts;
        self.chop = None;
        self.chop_offsets_cache = OnceLock::new();
        self.chop_counts_cache = OnceLock::new();
        self.chop_offsets_res = OnceLock::new();
        self.chop_counts_res = OnceLock::new();
        self.strips_per_plane = strips_per_plane;
        self.state = StrileState::Allocated;
        Ok(())
    }

    /// Returns the checked file offset for `strile`, or `Err(TiffError::OutOfBounds)` if
    /// unallocated or out of range.
    pub fn strile_offset(&self, strile: u32) -> Result<u64> {
        if !self.is_allocated() {
            return Err(TiffError::OutOfBounds(format!(
                "strile arrays not allocated when reading offset {strile}"
            )));
        }
        if self.state == StrileState::Chopped
            && let Some(chop) = self.chop
        {
            return (strile < chop.count)
                .then(|| chop.offset_at(strile))
                .ok_or_else(|| {
                    TiffError::OutOfBounds(format!("strile offset {strile} out of range"))
                });
        }
        self.offsets
            .get(strile as usize)
            .copied()
            .ok_or_else(|| TiffError::OutOfBounds(format!("strile offset {strile} out of range")))
    }

    /// Returns the checked byte count for `strile`, or `Err(TiffError::OutOfBounds)` if
    /// unallocated or out of range.
    pub fn strile_bytecount(&self, strile: u32) -> Result<u64> {
        if !self.is_allocated() {
            return Err(TiffError::OutOfBounds(format!(
                "strile arrays not allocated when reading bytecount {strile}"
            )));
        }
        if self.state == StrileState::Chopped
            && let Some(chop) = self.chop
        {
            return (strile < chop.count)
                .then(|| chop.byte_count_at(strile))
                .ok_or_else(|| {
                    TiffError::OutOfBounds(format!("strile bytecount {strile} out of range"))
                });
        }
        self.byte_counts
            .get(strile as usize)
            .copied()
            .ok_or_else(|| {
                TiffError::OutOfBounds(format!("strile bytecount {strile} out of range"))
            })
    }

    /// C-parity lookup matching `TIFFGetStrileOffsetWithErr`: returns `(offset, false)` on
    /// success or `(0, true)` on unallocated/out-of-bounds.
    #[must_use]
    pub fn strile_offset_with_err(&self, strile: u32) -> (u64, bool) {
        match self.strile_offset(strile) {
            Ok(v) => (v, false),
            Err(_) => (0, true),
        }
    }

    /// C-parity lookup matching `TIFFGetStrileByteCountWithErr`: returns `(byte_count, false)` on
    /// success or `(0, true)` on unallocated/out-of-bounds.
    #[must_use]
    pub fn strile_bytecount_with_err(&self, strile: u32) -> (u64, bool) {
        match self.strile_bytecount(strile) {
            Ok(v) => (v, false),
            Err(_) => (0, true),
        }
    }

    /// Updates `(offset, byte_count)` for `strile`, failing if out of range or unallocated.
    pub fn set_strile(&mut self, strile: u32, offset: u64, byte_count: u64) -> Result<()> {
        if !self.is_allocated() {
            return Err(TiffError::OutOfBounds(format!(
                "strile arrays not allocated when writing strile {strile}"
            )));
        }
        self.materialize_chop_if_needed()?;
        let idx = strile as usize;
        let off_slot = self
            .offsets
            .get_mut(idx)
            .ok_or_else(|| TiffError::OutOfBounds(format!("strile {strile} out of range")))?;
        *off_slot = offset;
        self.byte_counts[idx] = byte_count;
        Ok(())
    }
}

type StrilePairAllocFn = fn(usize) -> Result<(Vec<u64>, Vec<u64>)>;

fn try_reserve_u64_exact(v: &mut Vec<u64>, add_len: usize) -> Result<()> {
    v.try_reserve_exact(add_len)
        .map_err(|_| TiffError::AllocationLimitExceeded {
            requested: (add_len as u64).saturating_mul(8),
            limit: 0,
        })
}

fn try_alloc_zeroed_u64(len: usize) -> Result<Vec<u64>> {
    let mut v = Vec::new();
    try_reserve_u64_exact(&mut v, len)?;
    v.resize(len, 0);
    Ok(v)
}

fn try_alloc_zeroed_u64_pair_with(
    len: usize,
    alloc_first: fn(usize) -> Result<Vec<u64>>,
    alloc_second: fn(usize) -> Result<Vec<u64>>,
) -> Result<(Vec<u64>, Vec<u64>)> {
    Ok((alloc_first(len)?, alloc_second(len)?))
}

fn try_alloc_zeroed_u64_pair(len: usize) -> Result<(Vec<u64>, Vec<u64>)> {
    try_alloc_zeroed_u64_pair_with(len, try_alloc_zeroed_u64, try_alloc_zeroed_u64)
}

/// Complete strip, strip-chopping, and 2D/3D tile geometry and layout engine mirroring
/// `LibTIFF` 4.7.2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrileLayout {
    /// Image width in pixels (`ImageWidth`, tag `256`).
    pub image_width: u32,
    /// Image height in pixels (`ImageLength`, tag `257`).
    pub image_length: u32,
    /// Image depth in slices (`ImageDepth`, tag `32997`, default `1`).
    pub image_depth: u32,
    /// Tile width in pixels (`TileWidth`, tag `322`, `0` when stripped).
    pub tile_width: u32,
    /// Tile length in pixels (`TileLength`, tag `323`, `0` when stripped).
    pub tile_length: u32,
    /// Tile depth in slices (`TileDepth`, tag `32998`, default `1`).
    pub tile_depth: u32,
    /// Whether this directory uses tiled organization (`TIFFIsTiled`).
    pub is_tiled: bool,
    /// Rows per strip (`RowsPerStrip`, tag `278`, default [`ROWSPERSTRIP_UNSET`]).
    pub rows_per_strip: u32,
    /// Samples per pixel (`SamplesPerPixel`, tag `277`, default `1`).
    pub samples_per_pixel: u16,
    /// Bits per sample (`BitsPerSample`, tag `258`, default `1`).
    pub bits_per_sample: u16,
    /// Sample planar configuration (`PlanarConfiguration`, tag `284`, default `Contig`).
    pub planar_config: PlanarConfig,
    /// Photometric interpretation (`PhotometricInterpretation`, tag `262`, default `MinIsBlack`).
    pub photometric: Photometric,
    /// `YCbCr` horizontal and vertical chroma subsampling factors (`YCbCrSubSampling`, tag `530`).
    pub ycbcr_subsampling: [u16; 2],
    /// Compression scheme ID (`Compression`, tag `259`, default `1` = `NONE`).
    pub compression: u16,
    /// Whether `YCbCr` data is upsampled by the codec/RGBA pipeline (`TIFFIsUpSampled`).
    pub is_upsampled: bool,
    /// Whether automatic uncompressed single-strip chopping (`STRIPCHOP`) is enabled.
    pub strip_chop: bool,
    /// Strile offset and byte-count arrays plus deferred-allocation state.
    pub arrays: StrileArrays,
}

impl Default for StrileLayout {
    fn default() -> Self {
        Self {
            image_width: 0,
            image_length: 0,
            image_depth: 1,
            tile_width: 0,
            tile_length: 0,
            tile_depth: 1,
            is_tiled: false,
            rows_per_strip: ROWSPERSTRIP_UNSET,
            samples_per_pixel: 1,
            bits_per_sample: 1,
            planar_config: PlanarConfig::Contig,
            photometric: Photometric::MinIsBlack,
            ycbcr_subsampling: [2, 2],
            compression: compression::NONE,
            is_upsampled: false,
            strip_chop: true,
            arrays: StrileArrays::new(),
        }
    }
}

impl StrileLayout {
    /// Creates a stripped layout with standard defaults.
    #[must_use]
    pub fn new_stripped(
        image_width: u32,
        image_length: u32,
        samples_per_pixel: u16,
        bits_per_sample: u16,
        rows_per_strip: u32,
    ) -> Self {
        Self {
            image_width,
            image_length,
            samples_per_pixel,
            bits_per_sample,
            rows_per_strip,
            is_tiled: false,
            ..Self::default()
        }
    }

    /// Creates a permissive 2D tiled layout (`image_depth = 1`, `tile_depth = 1`) for
    /// read-side parsing of existing tiled TIFFs, including legacy/corrupt files whose
    /// `TileWidth` or `TileLength` is not a multiple of 16.
    ///
    /// For write-side validation enforcing the TIFF 6.0 `tile_width % 16 == 0` and
    /// `tile_length % 16 == 0` requirement, use [`Self::try_new_tiled`].
    #[must_use]
    pub fn new_tiled(
        image_width: u32,
        image_length: u32,
        tile_width: u32,
        tile_length: u32,
        samples_per_pixel: u16,
        bits_per_sample: u16,
    ) -> Self {
        Self {
            image_width,
            image_length,
            tile_width,
            tile_length,
            samples_per_pixel,
            bits_per_sample,
            is_tiled: true,
            ..Self::default()
        }
    }

    /// Creates a validated 2D tiled layout enforcing positive `TileWidth`/`TileLength` that are
    /// multiples of `16` (`TILE_ROUNDUP`) per the TIFF 6.0 specification.
    pub fn try_new_tiled(
        image_width: u32,
        image_length: u32,
        tile_width: u32,
        tile_length: u32,
        samples_per_pixel: u16,
        bits_per_sample: u16,
    ) -> Result<Self> {
        if tile_width == 0
            || tile_length == 0
            || !tile_width.is_multiple_of(TILE_ROUNDUP)
            || !tile_length.is_multiple_of(TILE_ROUNDUP)
        {
            return Err(TiffError::InvalidDimensions(format!(
                "tile dimensions ({tile_width}x{tile_length}) must be positive multiples of {TILE_ROUNDUP}"
            )));
        }
        Ok(Self::new_tiled(
            image_width,
            image_length,
            tile_width,
            tile_length,
            samples_per_pixel,
            bits_per_sample,
        ))
    }

    /// Sets `planar_config` in builder style.
    #[must_use]
    pub const fn with_planar_config(mut self, planar_config: PlanarConfig) -> Self {
        self.planar_config = planar_config;
        self
    }

    /// Sets `photometric` in builder style.
    #[must_use]
    pub const fn with_photometric(mut self, photometric: Photometric) -> Self {
        self.photometric = photometric;
        self
    }

    /// Sets `ycbcr_subsampling` in builder style.
    #[must_use]
    pub const fn with_ycbcr_subsampling(mut self, horiz: u16, vert: u16) -> Self {
        self.ycbcr_subsampling = [horiz, vert];
        self
    }

    /// Sets `compression` in builder style.
    #[must_use]
    pub const fn with_compression(mut self, compression: u16) -> Self {
        self.compression = compression;
        self
    }

    /// Sets volumetric `image_depth` and `tile_depth` in builder style.
    #[must_use]
    pub const fn with_depth(mut self, image_depth: u32, tile_depth: u32) -> Self {
        self.image_depth = image_depth;
        self.tile_depth = tile_depth;
        self
    }

    /// Sets `is_upsampled` in builder style.
    #[must_use]
    pub const fn with_upsampled(mut self, is_upsampled: bool) -> Self {
        self.is_upsampled = is_upsampled;
        self
    }

    /// Sets `strip_chop` and deferred-load state from [`OpenOptions`] and a `TIFFOpen` mode string.
    #[must_use]
    pub fn with_open_mode(mut self, mode: &str, opts: &OpenOptions) -> Self {
        let info = OpenModeInfo::parse(mode, opts);
        self.strip_chop = info.strip_chop;
        if info.defer_strile_load {
            self.arrays.state = StrileState::Deferred;
        }
        self
    }

    /// Sets `RowsPerStrip`, rejecting `0` with `TiffError::InvalidTag(278)` to match `LibTIFF`.
    pub fn set_rows_per_strip(&mut self, rows_per_strip: u32) -> Result<()> {
        if rows_per_strip == 0 {
            return Err(TiffError::InvalidTag(278));
        }
        self.rows_per_strip = rows_per_strip;
        Ok(())
    }

    /// Configures `TileWidth` and `TileLength`, validating non-zero multiples of `16`.
    pub fn set_tile_dimensions(&mut self, tile_width: u32, tile_length: u32) -> Result<()> {
        if tile_width == 0
            || tile_length == 0
            || !tile_width.is_multiple_of(TILE_ROUNDUP)
            || !tile_length.is_multiple_of(TILE_ROUNDUP)
        {
            return Err(TiffError::InvalidDimensions(format!(
                "tile dimensions {tile_width}x{tile_length} must be non-zero multiples of {TILE_ROUNDUP}"
            )));
        }
        self.tile_width = tile_width;
        self.tile_length = tile_length;
        self.is_tiled = true;
        Ok(())
    }

    /// Validates and sets `YCbCrSubSampling` (`[horiz, vert]`, each in `{1, 2, 4}`).
    pub fn set_ycbcr_subsampling(&mut self, horiz: u16, vert: u16) -> Result<()> {
        let _ = validate_ycbcr_subsampling([horiz, vert])?;
        self.ycbcr_subsampling = [horiz, vert];
        Ok(())
    }

    /// Returns `true` when subsampled `YCbCr` packing applies to strile calculations.
    #[must_use]
    pub const fn is_subsampled_ycbcr(&self) -> bool {
        matches!(self.photometric, Photometric::YCbCr)
            && matches!(self.planar_config, PlanarConfig::Contig)
            && !self.is_upsampled
    }

    /// Computes packed byte size of one `YCbCr` block-row (`v` scanlines) given validated `[h, v]`.
    #[must_use]
    fn ycbcr_block_row_bytes(&self, width: u32, h: u16, v: u16) -> u64 {
        if width == 0 || self.bits_per_sample == 0 {
            return 0;
        }
        let (h64, v64) = (u64::from(h), u64::from(v));
        let blocks_x = u64::from(width).div_ceil(h64);
        let row_samples = blocks_x * (h64 * v64 + 2);
        let bps = u64::from(self.bits_per_sample);
        if bps.is_multiple_of(8) {
            row_samples * (bps / 8)
        } else {
            (row_samples * bps).div_ceil(8)
        }
    }

    /// Computes packed `YCbCr` byte size for `width` pixels by `nrows` rows across `[h, v]`
    /// subsampling blocks using checked `u64` arithmetic.
    ///
    /// Each horizontal strip of `v` rows (`1` block-row) is byte-padded independently before
    /// multiplying by `blocks_y = ceil(nrows / v)`, matching `LibTIFF` `_TIFFStrileSize64`.
    fn ycbcr_block_bytes(&self, width: u32, nrows: u32, ctx: &'static str) -> Result<u64> {
        if self.samples_per_pixel != 3 {
            return Err(TiffError::InvalidTag(277));
        }
        let (h, v) = validate_ycbcr_subsampling(self.ycbcr_subsampling)?;
        let bytes_per_block_row = self.ycbcr_block_row_bytes(width, h, v);
        let blocks_y = u64::from(nrows).div_ceil(u64::from(v));
        bytes_per_block_row
            .checked_mul(blocks_y)
            .ok_or(TiffError::Overflow(ctx))
    }

    /// Computes packed byte size of `width` pixels for a single plane or contiguous pixel row.
    ///
    /// Because `width` is `u32` and `samples`/`bps` are `u16`, `u32::MAX * u16::MAX * u16::MAX`
    /// is strictly below `u64::MAX` (`1.844618e19 < 1.844674e19`), so `u64` never overflows here.
    #[must_use]
    const fn packed_row_bytes(&self, width: u32, include_samples: bool) -> u64 {
        if width == 0 || self.bits_per_sample == 0 {
            return 0;
        }
        let samples = if include_samples {
            if self.samples_per_pixel == 0 {
                return 0;
            }
            self.samples_per_pixel as u64
        } else {
            1
        };
        let bps = self.bits_per_sample as u64;
        let row_samples = (width as u64) * samples;
        if bps.is_multiple_of(8) {
            row_samples * (bps / 8)
        } else {
            (row_samples * bps).div_ceil(8)
        }
    }

    #[must_use]
    const fn non_ycbcr_scanline_bytes(&self) -> u64 {
        let include_samples = matches!(self.planar_config, PlanarConfig::Contig);
        self.packed_row_bytes(self.image_width, include_samples)
    }

    #[must_use]
    const fn non_ycbcr_tile_row_bytes(&self) -> u64 {
        let include_samples = matches!(self.planar_config, PlanarConfig::Contig);
        self.packed_row_bytes(self.tile_width, include_samples)
    }

    #[must_use]
    const fn raster_scanline_bytes(&self) -> u64 {
        match self.planar_config {
            PlanarConfig::Contig => self.packed_row_bytes(self.image_width, true),
            PlanarConfig::Separate => {
                let plane_bytes = self.packed_row_bytes(self.image_width, false);
                plane_bytes * (self.samples_per_pixel as u64)
            }
        }
    }

    /// Returns the byte size of an unpacked raster scanline across all samples (`TIFFRasterScanlineSize64`).
    ///
    /// For `PlanarConfig::Contig`, all samples are packed together across the scanline before
    /// byte-rounding; for `PlanarConfig::Separate`, each plane's scanline is byte-padded
    /// independently and multiplied by `samples_per_pixel`.
    pub fn raster_scanline_size64(&self) -> Result<u64> {
        Ok(self.raster_scanline_bytes())
    }

    /// Checked `usize` variant of [`Self::raster_scanline_size64`] (`TIFFRasterScanlineSize`).
    pub fn raster_scanline_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.raster_scanline_bytes())
    }

    /// Returns the byte size of one stored scanline (`TIFFScanlineSize64`), including
    /// `YCbCr` chroma-subsampling special cases.
    pub fn scanline_size64(&self) -> Result<u64> {
        if self.is_subsampled_ycbcr() && self.samples_per_pixel == 3 {
            let (h, v) = validate_ycbcr_subsampling(self.ycbcr_subsampling)?;
            let block_bytes = self.ycbcr_block_row_bytes(self.image_width, h, v);
            return Ok(block_bytes / u64::from(v));
        }
        Ok(self.non_ycbcr_scanline_bytes())
    }

    /// Checked `usize` variant of [`Self::scanline_size64`] (`TIFFScanlineSize`).
    pub fn scanline_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.scanline_size64()?)
    }

    #[must_use]
    const fn strips_per_plane_nonzero(&self) -> u32 {
        if self.rows_per_strip == ROWSPERSTRIP_UNSET {
            return 1;
        }
        self.image_length.div_ceil(self.rows_per_strip)
    }

    /// Returns the number of strips in a single sample plane.
    pub fn strips_per_plane(&self) -> Result<u32> {
        if self.rows_per_strip == 0 {
            return Err(TiffError::InvalidTag(278));
        }
        Ok(self.strips_per_plane_nonzero())
    }

    pub(crate) fn count_striles_with_plane(&self) -> Result<(u32, u32)> {
        if self.is_tiled {
            let per_plane = self.tiles_per_plane()?;
            let total = match self.planar_config {
                PlanarConfig::Contig => per_plane,
                PlanarConfig::Separate => per_plane
                    .checked_mul(u32::from(self.samples_per_pixel))
                    .ok_or(TiffError::Overflow("number_of_tiles"))?,
            };
            return Ok((total, per_plane));
        }
        let per_plane = self.strips_per_plane()?;
        let total = match self.planar_config {
            PlanarConfig::Contig => per_plane,
            PlanarConfig::Separate => per_plane
                .checked_mul(u32::from(self.samples_per_pixel))
                .ok_or(TiffError::Overflow("number_of_strips"))?,
        };
        Ok((total, per_plane))
    }

    /// Returns the strip count formula (`TIFFNumberOfStrips`) computed from `image_length`,
    /// `rows_per_strip` (returning `1` or `1 * samples_per_pixel` when `ROWSPERSTRIP_UNSET`),
    /// and `planar_config`, even on tiled directories.
    ///
    /// For the actual strip-or-tile count (`tiles` when `is_tiled`, else `strips`), use
    /// [`Self::number_of_striles`].
    pub fn number_of_strips(&self) -> Result<u32> {
        let per_plane = self.strips_per_plane()?;
        match self.planar_config {
            PlanarConfig::Contig => Ok(per_plane),
            PlanarConfig::Separate => per_plane
                .checked_mul(u32::from(self.samples_per_pixel))
                .ok_or(TiffError::Overflow("number_of_strips")),
        }
    }

    /// Returns the actual strip or tile count (`number_of_tiles` when `is_tiled`, else strip count).
    pub fn number_of_striles(&self) -> Result<u32> {
        self.count_striles_with_plane().map(|(total, _)| total)
    }

    /// Computes the strip index containing `row` and `sample` (`TIFFComputeStrip`).
    pub fn compute_strip(&self, row: u32, sample: u16) -> Result<u32> {
        if self.rows_per_strip == 0 {
            return Err(TiffError::InvalidTag(278));
        }
        let strip = row / self.rows_per_strip;
        match self.planar_config {
            PlanarConfig::Contig => Ok(strip),
            PlanarConfig::Separate => {
                if sample >= self.samples_per_pixel {
                    return Err(TiffError::OutOfBounds(format!(
                        "sample {sample} out of range, max {}",
                        self.samples_per_pixel
                    )));
                }
                let per_plane = self.strips_per_plane_nonzero();
                let plane_off = u32::from(sample)
                    .checked_mul(per_plane)
                    .ok_or(TiffError::Overflow("compute_strip"))?;
                strip
                    .checked_add(plane_off)
                    .ok_or(TiffError::Overflow("compute_strip"))
            }
        }
    }

    /// Computes the strip index after additionally verifying `row < image_length`.
    pub fn compute_strip_checked(&self, row: u32, sample: u16) -> Result<u32> {
        if row >= self.image_length {
            return Err(TiffError::OutOfBounds(format!(
                "row {row} out of range, max {}",
                self.image_length
            )));
        }
        self.compute_strip(row, sample)
    }

    /// Returns the uncompressed byte size of a strip containing `nrows` scanlines (`TIFFVStripSize64`).
    pub fn vstrip_size64(&self, nrows: u32) -> Result<u64> {
        if nrows == 0 {
            return Ok(0);
        }
        if self.is_subsampled_ycbcr() {
            return self.ycbcr_block_bytes(self.image_width, nrows, "vstrip_size64");
        }
        let row_bytes = self.non_ycbcr_scanline_bytes();
        row_bytes
            .checked_mul(u64::from(nrows))
            .ok_or(TiffError::Overflow("vstrip_size64"))
    }

    /// Checked `usize` variant of [`Self::vstrip_size64`] (`TIFFVStripSize`).
    pub fn vstrip_size(&self, nrows: u32) -> Result<usize> {
        checked_u64_to_tmsize(self.vstrip_size64(nrows)?)
    }

    /// Returns the uncompressed byte size of a nominal strip (`TIFFStripSize64`), clamping
    /// `rows_per_strip` to `image_length`.
    pub fn strip_size64(&self) -> Result<u64> {
        if self.rows_per_strip == 0 {
            return Err(TiffError::InvalidTag(278));
        }
        let rps = self.rows_per_strip.min(self.image_length);
        self.vstrip_size64(rps)
    }

    /// Checked `usize` variant of [`Self::strip_size64`] (`TIFFStripSize`).
    pub fn strip_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.strip_size64()?)
    }

    /// Computes the expected uncompressed byte size of `strip`, accurately shrinking the final
    /// edge strip in each plane when `image_length` is not a multiple of `rows_per_strip`.
    pub fn expected_strip_size64(&self, strip: u32) -> Result<u64> {
        if self.is_tiled {
            return Err(TiffError::InvalidParameter(String::from(
                "expected_strip_size64 called on tiled layout",
            )));
        }
        let (total, per_plane) = self.count_striles_with_plane()?;
        if strip >= total {
            return Err(TiffError::OutOfBounds(format!(
                "strip {strip} out of range (total {total})"
            )));
        }
        let strip_in_plane = strip % per_plane;
        let start_row = strip_in_plane.saturating_mul(self.rows_per_strip);
        let remaining = self.image_length.saturating_sub(start_row);
        let nrows = remaining.min(self.rows_per_strip);
        self.vstrip_size64(nrows)
    }

    /// Returns the recorded raw byte count of `strip` (`TIFFRawStripSize64`), returning an error
    /// if `strip` is out of range, unallocated, or `0`.
    pub fn raw_strip_size64(&self, strip: u32) -> Result<u64> {
        let total = self.number_of_strips()?;
        if strip >= total {
            return Err(TiffError::OutOfBounds(format!(
                "strip {strip} out of range (total {total})"
            )));
        }
        let bc = self.arrays.strile_bytecount(strip)?;
        if bc == 0 {
            return Err(TiffError::OutOfBounds(format!(
                "strip {strip} has zero/unset raw byte count"
            )));
        }
        Ok(bc)
    }

    /// C-parity variant of `TIFFRawStripSize64`, returning [`INVALID_STRILE_SIZE`] (`u64::MAX`)
    /// when `strip` is out of range, unallocated, or has a zero byte count.
    #[must_use]
    pub fn raw_strip_size64_clamped(&self, strip: u32) -> u64 {
        self.raw_strip_size64(strip).unwrap_or(INVALID_STRILE_SIZE)
    }

    /// Checked `usize` variant of [`Self::raw_strip_size64`] (`TIFFRawStripSize`).
    pub fn raw_strip_size(&self, strip: u32) -> Result<usize> {
        checked_u64_to_tmsize(self.raw_strip_size64(strip)?)
    }

    /// Returns a sensible default `RowsPerStrip` aiming for ~`8 KiB` strips (`TIFFDefaultStripSize`).
    ///
    /// Positive signed `request` values (`1..=i32::MAX`) are returned verbatim; `0` or values with
    /// the high bit set (`request as i32 < 1`, including `u32::MAX`) trigger automatic sizing.
    pub fn default_strip_size(&self, request: u32) -> Result<u32> {
        if request.cast_signed() >= 1 {
            return Ok(request);
        }
        let scanline = self.scanline_size64()?;
        if scanline == 0 {
            return Ok(STRIP_SIZE_DEFAULT_U32);
        }
        let scanline_u32 = u32::try_from(scanline).unwrap_or(u32::MAX);
        Ok((STRIP_SIZE_DEFAULT_U32 / scanline_u32).max(1))
    }

    /// Initializes or resets the directory's strile arrays (`TIFFSetupStrips`) without an
    /// external allocation limit tracker.
    pub fn setup_strips(&mut self) -> Result<()> {
        self.setup_strips_checked(None)
    }

    /// Initializes or resets the directory's strile arrays (`TIFFSetupStrips`), checking the
    /// allocation against `tracker` when provided.
    pub fn setup_strips_checked(&mut self, tracker: Option<&AllocTracker>) -> Result<()> {
        let (count, per_plane) = self.count_striles_with_plane()?;
        if self.arrays.state() == StrileState::Deferred {
            self.arrays.strips_per_plane = per_plane;
            return Ok(());
        }
        self.arrays.allocate(count, per_plane, tracker)
    }

    /// Returns `true` when this directory is eligible for single-strip chopping (`STRIPCHOP`),
    /// assuming sufficient rows exist to form multiple strips.
    #[must_use]
    pub fn can_strip_chop(&self) -> bool {
        self.strip_chop
            && !self.is_tiled
            && self.compression == compression::NONE
            && matches!(self.planar_config, PlanarConfig::Contig)
            && self.arrays.len() == 1
            && self.image_length > 0
    }

    /// Performs `LibTIFF`'s automatic uncompressed single-strip chopping (`ChopUpSingleUncompressedStrip`),
    /// splitting a single large uncompressed strip into ~`8 KiB` strips if eligible.
    ///
    /// Returns `Ok(true)` if chopping occurred, or `Ok(false)` if unchanged.
    pub fn chop_single_uncompressed_strip(&mut self) -> Result<bool> {
        self.chop_single_uncompressed_strip_with_tracker(None, None)
    }

    /// Like [`Self::chop_single_uncompressed_strip`], optionally clamping against
    /// `max_available_bytes` (to guard >1M synthetic strips on tiny files) and enforcing `tracker`.
    pub fn chop_single_uncompressed_strip_with_tracker(
        &mut self,
        max_available_bytes: Option<u64>,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        if !self.can_strip_chop() {
            return Ok(false);
        }
        let row_block_bytes = self.vstrip_size64(1)?;
        if row_block_bytes == 0 {
            return Ok(false);
        }
        let block_rows: u32 = if self.is_subsampled_ycbcr() {
            u32::from(self.ycbcr_subsampling[1])
        } else {
            1
        };
        let row_block_u32 = u32::try_from(row_block_bytes).unwrap_or(u32::MAX);
        let blocks_per_strip = (STRIP_SIZE_DEFAULT_U32 / row_block_u32).max(1);
        let new_rps = blocks_per_strip * block_rows;
        if new_rps >= self.image_length {
            return Ok(false);
        }
        let strip_bytes = u64::from(blocks_per_strip) * row_block_bytes;
        let total_estimated = self.vstrip_size64(self.image_length)?;
        let orig_offset = self.arrays.strile_offset(0)?;
        let orig_bc = self.arrays.strile_bytecount(0)?;

        let new_nstrips = self.image_length.div_ceil(new_rps);
        if new_nstrips > 1_000_000
            && max_available_bytes.map_or(orig_bc, |avail| orig_bc.min(avail)) < total_estimated
        {
            return Ok(false);
        }

        let eff_tracker = tracker.or(self.arrays.tracker.as_deref());
        if let Some(t) = eff_tracker
            && t.is_capped()
        {
            let chop_bytes = u64::from(new_nstrips).saturating_mul(16);
            if t.try_alloc(chop_bytes).is_err() {
                return Ok(false);
            }
        }

        let remaining = orig_bc.min(total_estimated);
        orig_offset
            .checked_add(remaining)
            .ok_or(TiffError::Overflow("strip_chop offset"))?;

        #[allow(clippy::cast_possible_truncation)]
        let full_strips = (remaining / strip_bytes).min(u64::from(new_nstrips)) as u32;

        self.rows_per_strip = new_rps;
        self.arrays.offsets.clear();
        self.arrays.byte_counts.clear();
        self.arrays.release_budget();
        self.arrays.chop = Some(ChopLayout {
            orig_offset,
            remaining,
            strip_bytes,
            count: new_nstrips,
            full_strips,
        });
        self.arrays.chop_offsets_cache = OnceLock::new();
        self.arrays.chop_counts_cache = OnceLock::new();
        self.arrays.chop_offsets_res = OnceLock::new();
        self.arrays.chop_counts_res = OnceLock::new();
        self.arrays.strips_per_plane = new_nstrips;
        self.arrays.state = StrileState::Chopped;
        Ok(true)
    }

    /// Returns the byte size of one row of a tile (`TIFFTileRowSize64`).
    pub fn tile_row_size64(&self) -> Result<u64> {
        if self.tile_width == 0 || self.tile_length == 0 {
            return Ok(0);
        }
        Ok(self.non_ycbcr_tile_row_bytes())
    }

    /// Checked `usize` variant of [`Self::tile_row_size64`] (`TIFFTileRowSize`).
    pub fn tile_row_size(&self) -> Result<usize> {
        if self.tile_width == 0 || self.tile_length == 0 {
            return Ok(0);
        }
        checked_u64_to_tmsize(self.non_ycbcr_tile_row_bytes())
    }

    /// Computes the byte size of `nrows` rows in a single Z-slice of a tile.
    ///
    /// Note: For 2D tiles (`tile_depth == 1`), this is identical to [`Self::vtile_size64`].
    /// Upstream `LibTIFF` 4.7.2 `TIFFVTileSize64` matches this 2D slice size even when `TileDepth > 1`.
    pub fn vtile_slice_size64(&self, nrows: u32) -> Result<u64> {
        if nrows == 0 || self.tile_width == 0 || self.tile_length == 0 {
            return Ok(0);
        }
        if self.is_subsampled_ycbcr() {
            return self.ycbcr_block_bytes(self.tile_width, nrows, "vtile_slice_size64");
        }
        let row_bytes = self.non_ycbcr_tile_row_bytes();
        row_bytes
            .checked_mul(u64::from(nrows))
            .ok_or(TiffError::Overflow("vtile_slice_size64"))
    }

    /// Returns the full 3D byte size of `nrows` rows across effective Z-slices (`TIFFVTileSize64`),
    /// clamping `tile_depth` to `image_depth.max(1)` so inflated `TileDepth` metadata cannot force
    /// multi-GB allocations on 2D or shallow 3D images.
    pub fn vtile_size64(&self, nrows: u32) -> Result<u64> {
        if self.tile_depth == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "tile_depth must be >= 1",
            )));
        }
        let slice_bytes = self.vtile_slice_size64(nrows)?;
        slice_bytes
            .checked_mul(u64::from(self.effective_tile_depth()))
            .ok_or(TiffError::Overflow("vtile_size64"))
    }

    /// Returns effective tile Z depth clamped by `image_depth.max(1)` for decode allocation safety.
    #[must_use]
    pub fn effective_tile_depth(&self) -> u32 {
        self.tile_depth.min(self.image_depth.max(1))
    }

    /// Checked `usize` tile size clamping `tile_depth` by `image_depth.max(1)` so 2D images with
    /// bogus multi-million `TileDepth` allocate only the active Z slices.
    pub fn capped_tile_size(&self) -> Result<usize> {
        let slice_bytes = self.vtile_slice_size64(self.tile_length)?;
        let total = slice_bytes
            .checked_mul(u64::from(self.effective_tile_depth()))
            .ok_or(TiffError::Overflow("tile_size64"))?;
        checked_u64_to_tmsize(total)
    }

    /// Checked `usize` variant of [`Self::vtile_size64`] (`TIFFVTileSize`).
    pub fn vtile_size(&self, nrows: u32) -> Result<usize> {
        checked_u64_to_tmsize(self.vtile_size64(nrows)?)
    }

    /// Returns the byte size of a single 2D Z-slice of a full tile (`tile_length` rows).
    pub fn tile_slice_size64(&self) -> Result<u64> {
        self.vtile_slice_size64(self.tile_length)
    }

    /// Returns the full 3D byte size of one tile (`TIFFTileSize64`, `tile_length * tile_depth`).
    pub fn tile_size64(&self) -> Result<u64> {
        self.vtile_size64(self.tile_length)
    }

    /// Checked `usize` variant of [`Self::tile_size64`] (`TIFFTileSize`).
    pub fn tile_size(&self) -> Result<usize> {
        checked_u64_to_tmsize(self.tile_size64()?)
    }

    #[must_use]
    const fn tile_grid_dims_unchecked(&self) -> (u32, u32, u32) {
        let dx = self.image_width.div_ceil(self.tile_width);
        let dy = self.image_length.div_ceil(self.tile_length);
        let dz = self.image_depth.div_ceil(self.tile_depth);
        (dx, dy, dz)
    }

    /// Returns the `(across, down, deep)` tile grid dimensions `(dx, dy, dz)`.
    pub fn tile_grid_dims(&self) -> Result<(u32, u32, u32)> {
        if self.tile_width == 0 || self.tile_length == 0 || self.tile_depth == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "tile dimensions must be non-zero",
            )));
        }
        Ok(self.tile_grid_dims_unchecked())
    }

    /// Returns the number of tiles in a single sample plane.
    pub fn tiles_per_plane(&self) -> Result<u32> {
        if !self.is_tiled || self.tile_width == 0 || self.tile_length == 0 || self.tile_depth == 0 {
            return Ok(0);
        }
        let (dx, dy, dz) = self.tile_grid_dims_unchecked();
        dx.checked_mul(dy)
            .and_then(|v| v.checked_mul(dz))
            .ok_or(TiffError::Overflow("tiles_per_plane"))
    }

    /// Returns the total number of tiles across all planes (`TIFFNumberOfTiles`).
    pub fn number_of_tiles(&self) -> Result<u32> {
        let per_plane = self.tiles_per_plane()?;
        if per_plane == 0 {
            return Ok(0);
        }
        match self.planar_config {
            PlanarConfig::Contig => Ok(per_plane),
            PlanarConfig::Separate => per_plane
                .checked_mul(u32::from(self.samples_per_pixel))
                .ok_or(TiffError::Overflow("number_of_tiles")),
        }
    }

    /// Checks whether pixel `(x, y, z)` and `sample` lie inside image bounds (`TIFFCheckTile`).
    #[must_use]
    pub const fn check_tile(&self, x: u32, y: u32, z: u32, s: u16) -> bool {
        if x >= self.image_width || y >= self.image_length || z >= self.image_depth {
            return false;
        }
        if matches!(self.planar_config, PlanarConfig::Separate) && s >= self.samples_per_pixel {
            return false;
        }
        true
    }

    /// Validates pixel `(x, y, z, s)` bounds with an explicit [`TiffError::OutOfBounds`] message.
    pub fn check_tile_checked(&self, x: u32, y: u32, z: u32, s: u16) -> Result<()> {
        if x >= self.image_width {
            return Err(TiffError::OutOfBounds(format!(
                "col {x} out of range, max {}",
                self.image_width
            )));
        }
        if y >= self.image_length {
            return Err(TiffError::OutOfBounds(format!(
                "row {y} out of range, max {}",
                self.image_length
            )));
        }
        if z >= self.image_depth {
            return Err(TiffError::OutOfBounds(format!(
                "depth {z} out of range, max {}",
                self.image_depth
            )));
        }
        if matches!(self.planar_config, PlanarConfig::Separate) && s >= self.samples_per_pixel {
            return Err(TiffError::OutOfBounds(format!(
                "sample {s} out of range, max {}",
                self.samples_per_pixel
            )));
        }
        Ok(())
    }

    /// Computes the linear tile index containing voxel `(x, y, z)` and sample `s`
    /// (`TIFFComputeTile`).
    pub fn compute_tile(&self, x: u32, y: u32, z: u32, s: u16) -> Result<u32> {
        let (dx, dy, dz) = self.tile_grid_dims()?;
        if dx == 0 || dy == 0 || dz == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "image dimensions must be non-zero for compute_tile",
            )));
        }
        let z_eff = if self.image_depth == 1 { 0 } else { z };
        let tx = x / self.tile_width;
        let ty = y / self.tile_length;
        let tz = z_eff / self.tile_depth;
        let in_plane = tz
            .checked_mul(dy)
            .and_then(|v| v.checked_add(ty))
            .and_then(|v| v.checked_mul(dx))
            .and_then(|v| v.checked_add(tx))
            .ok_or(TiffError::Overflow("compute_tile"))?;
        match self.planar_config {
            PlanarConfig::Contig => Ok(in_plane),
            PlanarConfig::Separate => {
                if s >= self.samples_per_pixel {
                    return Err(TiffError::OutOfBounds(format!(
                        "sample {s} out of range, max {}",
                        self.samples_per_pixel
                    )));
                }
                let per_plane = dx
                    .checked_mul(dy)
                    .and_then(|v| v.checked_mul(dz))
                    .ok_or(TiffError::Overflow("compute_tile"))?;
                let plane_off = u32::from(s)
                    .checked_mul(per_plane)
                    .ok_or(TiffError::Overflow("compute_tile"))?;
                in_plane
                    .checked_add(plane_off)
                    .ok_or(TiffError::Overflow("compute_tile"))
            }
        }
    }

    /// Rounds `(tw, th)` up to multiples of `16` (`TIFFDefaultTileSize`), defaulting values `< 1`
    /// (as signed `i32`) or overflowing `u32` to `256`.
    #[must_use]
    pub const fn default_tile_size(tw: u32, th: u32) -> (u32, u32) {
        (round_default_tile_axis(tw), round_default_tile_axis(th))
    }

    /// Checked lookup for strile `strile` file offset (`TIFFGetStrileOffset`).
    pub fn strile_offset(&self, strile: u32) -> Result<u64> {
        self.arrays.strile_offset(strile)
    }

    /// Checked lookup for strile `strile` byte count (`TIFFGetStrileByteCount`).
    pub fn strile_bytecount(&self, strile: u32) -> Result<u64> {
        self.arrays.strile_bytecount(strile)
    }

    /// C-parity strile offset lookup (`TIFFGetStrileOffsetWithErr`).
    #[must_use]
    pub fn strile_offset_with_err(&self, strile: u32) -> (u64, bool) {
        self.arrays.strile_offset_with_err(strile)
    }

    /// C-parity strile byte-count lookup (`TIFFGetStrileByteCountWithErr`).
    #[must_use]
    pub fn strile_bytecount_with_err(&self, strile: u32) -> (u64, bool) {
        self.arrays.strile_bytecount_with_err(strile)
    }

    /// Defers strile array allocation/writing (`TIFFDeferStrileArrayWriting`).
    pub fn defer_strile_array_writing(&mut self) -> Result<()> {
        self.arrays.defer()
    }

    /// Forces materialization of deferred strile arrays (`TIFFForceStrileArrayWriting`).
    pub fn force_strile_array_writing(&mut self, tracker: Option<&AllocTracker>) -> Result<()> {
        let (count, per_plane) = self.count_striles_with_plane()?;
        self.arrays.force_allocate(count, per_plane, tracker)
    }

    /// Records the file `(offset, byte_count)` for `strile`.
    pub fn set_strile(&mut self, strile: u32, offset: u64, byte_count: u64) -> Result<()> {
        self.arrays.set_strile(strile, offset, byte_count)
    }
}

const fn round_default_tile_axis(dim: u32) -> u32 {
    if dim.cast_signed() < 1 {
        return TILE_SIZE_DEFAULT;
    }
    dim.div_ceil(TILE_ROUNDUP) * TILE_ROUNDUP
}

fn validate_ycbcr_subsampling(subsampling: [u16; 2]) -> Result<(u16, u16)> {
    let [h, v] = subsampling;
    if !matches!(h, 1 | 2 | 4) || !matches!(v, 1 | 2 | 4) {
        return Err(TiffError::InvalidTag(530));
    }
    Ok((h, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_reserve_u64_exact_reports_allocation_limit_on_overflow() {
        let mut v = Vec::new();
        assert!(try_reserve_u64_exact(&mut v, usize::MAX).is_err());
    }

    #[test]
    fn chopped_strile_o1_semantics_and_mutations() {
        // 100_000 rows * 1 byte/row -> ~8192-byte strips (13 strips, last strip partial).
        let mut layout = StrileLayout::new_stripped(1, 100_000, 1, 8, ROWSPERSTRIP_UNSET);
        let too_tight = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            max_cumulated_mem_alloc: Some(16),
            ..OpenOptions::default()
        });
        let fits_chop = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(256),
            max_cumulated_mem_alloc: Some(256),
            ..OpenOptions::default()
        });
        layout
            .arrays
            .load(vec![100], vec![100_000], 1)
            .expect("load single strip");
        // Tight capped tracker refuses chop cleanly, leaving 1 unchopped strip.
        assert!(
            !layout
                .chop_single_uncompressed_strip_with_tracker(None, Some(&too_tight))
                .expect("capped chop skip should not error")
        );
        assert_eq!(layout.arrays.len(), 1);
        assert!(
            layout
                .chop_single_uncompressed_strip_with_tracker(None, Some(&fits_chop))
                .expect("O(1) chop succeeds under 256-byte AllocTracker cap")
        );
        assert_eq!(layout.arrays.state(), StrileState::Chopped);
        assert!(layout.arrays.is_allocated());
        assert!(!layout.arrays.is_empty());
        assert_eq!(layout.arrays.len(), 13);
        assert!(layout.arrays.defer().is_err());
        assert!(layout.arrays.force_allocate(13, 13, None).is_err());
        assert_eq!(layout.arrays.strile_offset(0).unwrap(), 100);
        assert_eq!(layout.arrays.strile_bytecount(0).unwrap(), 8192);
        assert_eq!(layout.arrays.strile_offset(12).unwrap(), 100 + 12 * 8192);
        assert_eq!(
            layout.arrays.strile_bytecount(12).unwrap(),
            100_000 - 12 * 8192
        );
        assert!(layout.arrays.strile_offset(13).is_err());
        assert!(layout.arrays.strile_bytecount(13).is_err());

        // Truncated/short bytecount files chop strictly across `orig_bc` (never inflating sparse or `'r+'`).
        let mut trunc = StrileLayout::new_stripped(1, 20_000, 1, 8, ROWSPERSTRIP_UNSET);
        trunc.arrays.load(vec![50], vec![9_000], 1).unwrap();
        assert!(
            trunc
                .chop_single_uncompressed_strip_with_tracker(Some(9_000), None)
                .unwrap()
        );
        assert_eq!(trunc.arrays.len(), 3);
        assert_eq!(trunc.arrays.strile_bytecount(0).unwrap(), 8192);
        assert_eq!(trunc.arrays.strile_bytecount(1).unwrap(), 808);
        assert_eq!(trunc.arrays.strile_bytecount(2).unwrap(), 0);
        assert_eq!(trunc.arrays.strile_offset(1).unwrap(), 50 + 8192);
        assert_eq!(trunc.arrays.strile_offset(2).unwrap(), 0);

        let mut sparse = StrileLayout::new_stripped(100, 1000, 1, 8, ROWSPERSTRIP_UNSET);
        sparse.arrays.load(vec![0], vec![0], 1).unwrap();
        assert!(
            sparse
                .chop_single_uncompressed_strip_with_tracker(Some(100_000), None)
                .unwrap()
        );
        assert_eq!(sparse.rows_per_strip, 81);
        assert_eq!(sparse.arrays.len(), 13);
        for s in 0..13 {
            assert_eq!(sparse.arrays.strile_offset(s).unwrap(), 0);
            assert_eq!(sparse.arrays.strile_bytecount(s).unwrap(), 0);
        }

        let mut full_100x1000 = StrileLayout::new_stripped(100, 1000, 1, 8, ROWSPERSTRIP_UNSET);
        full_100x1000
            .arrays
            .load(vec![8], vec![100_000], 1)
            .unwrap();
        assert!(
            full_100x1000
                .chop_single_uncompressed_strip_with_tracker(Some(5_000), None)
                .unwrap()
        );
        assert_eq!(full_100x1000.rows_per_strip, 81);
        assert_eq!(full_100x1000.arrays.len(), 13);
        assert_eq!(full_100x1000.arrays.strile_bytecount(0).unwrap(), 8100);
        assert_eq!(full_100x1000.arrays.strile_bytecount(12).unwrap(), 2800);

        let cloned = trunc.arrays.clone();
        assert_eq!(cloned, trunc.arrays);
        assert_eq!(trunc.arrays.offsets().len(), 3);
        assert_eq!(trunc.arrays.byte_counts().len(), 3);
        assert_eq!(trunc.arrays.offsets()[1], 50 + 8192);
        assert_eq!(trunc.arrays.byte_counts()[1], 808);
        assert_eq!(trunc.arrays.offsets()[2], 0);
        assert_eq!(trunc.arrays.byte_counts()[2], 0);

        // Zero-byte trailing strips return offset 0 in both O(1) lookup and materialized arrays.
        let chop_zero_tail = ChopLayout {
            orig_offset: 50,
            remaining: 8192,
            strip_bytes: 8192,
            count: 3,
            full_strips: 1,
        };
        assert_eq!(chop_zero_tail.offset_at(0), 50);
        assert_eq!(chop_zero_tail.offset_at(1), 0);
        assert_eq!(chop_zero_tail.offset_at(2), 0);
        assert_eq!(chop_zero_tail.byte_count_at(1), 0);
        assert_eq!(chop_zero_tail.byte_count_at(2), 0);
        assert_eq!(chop_zero_tail.try_build_offsets().unwrap(), vec![50, 0, 0]);
        assert_eq!(
            chop_zero_tail.try_build_byte_counts().unwrap(),
            vec![8192, 0, 0]
        );

        // >1_000_000 strips on a tiny truncated file skips chopping cleanly.
        let mut huge = StrileLayout::new_stripped(10_000, 1_500_000, 1, 8, ROWSPERSTRIP_UNSET);
        huge.arrays.load(vec![8], vec![128], 1).unwrap();
        assert!(
            !huge
                .chop_single_uncompressed_strip_with_tracker(Some(128), None)
                .unwrap()
        );

        // set_strile & grow_strips materialize seamlessly from Chopped -> Allocated.
        let mut mutated = trunc.arrays.clone();
        mutated.set_strile(2, 999, 123).unwrap();
        assert_eq!(mutated.state(), StrileState::Allocated);
        assert_eq!(mutated.strile_offset(2).unwrap(), 999);
        assert_eq!(mutated.strile_bytecount(2).unwrap(), 123);
        assert_ne!(mutated, trunc.arrays);
        let mutated2 = mutated.clone();
        assert_eq!(mutated, mutated2);

        let mut grown = trunc.arrays.clone();
        grown.grow_strips(6, 6, None).unwrap();
        assert_eq!(grown.state(), StrileState::Allocated);
        assert_eq!(grown.len(), 6);
        assert_eq!(grown.strile_bytecount(5).unwrap(), 0);
    }

    #[test]
    fn strile_persistent_budget_and_capped_chop_cache() {
        let tracker = std::sync::Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(128),
            max_cumulated_mem_alloc: Some(128),
            ..OpenOptions::default()
        }));

        // allocate + grow_strips update OwnedAllocReservation by delta (not double-charging)
        let mut arr = StrileArrays::new();
        arr.set_tracker(std::sync::Arc::clone(&tracker));
        arr.allocate(4, 4, Some(&tracker)).unwrap(); // 4 * 16 = 64 B
        assert_eq!(tracker.used_bytes(), 64);
        arr.grow_strips(6, 6, Some(&tracker)).unwrap(); // delta +32 -> 96 B (fits 128)
        assert_eq!(tracker.used_bytes(), 96);
        assert!(arr.grow_strips(10, 10, Some(&tracker)).is_err()); // 160 > 128
        assert_eq!(tracker.used_bytes(), 96);
        arr.release_budget();
        assert_eq!(tracker.used_bytes(), 0);

        // Capped tracker prevents unbudgeted chop_*_cache and materialize_chop_if_needed bypass
        let tight_cache = std::sync::Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(64),
            max_cumulated_mem_alloc: Some(64),
            ..OpenOptions::default()
        }));
        let mut l2 = StrileLayout::new_stripped(1, 40_000, 1, 8, ROWSPERSTRIP_UNSET);
        l2.arrays.load(vec![8], vec![40_000], 1).unwrap(); // 5 strips when chopped (80 B material)
        assert!(l2.chop_single_uncompressed_strip().unwrap());
        assert_eq!(l2.arrays.len(), 5);
        l2.arrays.set_tracker(std::sync::Arc::clone(&tight_cache));
        // 5 * 8 = 40 B <= 64 B -> offsets() fits cleanly, byte_counts() would push cumulated to 80 > 64 -> skipped!
        assert_eq!(l2.arrays.offsets().len(), 5);
        assert!(l2.arrays.byte_counts().is_empty());
        assert!(l2.arrays.set_strile(0, 1, 2).is_err());
        assert_eq!(l2.arrays.state(), StrileState::Chopped);
        assert_eq!(tight_cache.used_bytes(), 0);

        // Materialize reuses cached chop_offsets_cache + chop_counts_cache + adopts persistent 80-byte reservation cleanly
        let ok_cache = std::sync::Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(80),
            max_cumulated_mem_alloc: Some(80),
            ..OpenOptions::default()
        }));
        // Capped chop offsets() skips allocation cleanly when budget < 40B
        let tiny_chop = std::sync::Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            max_cumulated_mem_alloc: Some(16),
            ..OpenOptions::default()
        }));
        let mut l2_tiny = l2.arrays.clone();
        l2_tiny.set_tracker(tiny_chop);
        assert!(l2_tiny.offsets().is_empty());

        l2.arrays.set_tracker(std::sync::Arc::clone(&ok_cache));
        assert_eq!(l2.arrays.offsets().len(), 5);
        assert_eq!(l2.arrays.byte_counts().len(), 5);
        assert_eq!(ok_cache.used_bytes(), 80);
        l2.arrays.set_strile(0, 123, 456).unwrap();
        assert_eq!(l2.arrays.state(), StrileState::Allocated);
        assert_eq!(ok_cache.used_bytes(), 80);
        drop(l2);
        assert_eq!(ok_cache.used_bytes(), 0);

        // Explicit secondary tight tracker check in allocate
        let external_tight = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(8),
            ..OpenOptions::default()
        });
        assert!(arr.allocate(2, 2, Some(&external_tight)).is_err());
        // load enforces attached capped tracker
        assert!(arr.load(vec![1; 20], vec![2; 20], 20).is_err());

        // StrileArrays::default(), strips_per_plane(), sync_persistent_budget with no owned tracker,
        // rollback_budget(), try_alloc_zeroed_u64_pair OOM, and Chopped without ChopLayout guard.
        let mut def_arr = StrileArrays::default();
        assert_eq!(def_arr, StrileArrays::new());
        assert_eq!(def_arr.strips_per_plane(), 0);
        assert!(def_arr.allocate(2, 2, Some(&external_tight)).is_err());
        def_arr.set_tracker(std::sync::Arc::clone(&tracker));
        def_arr.allocate(4, 4, None).unwrap();
        assert_eq!(tracker.used_bytes(), 64);
        def_arr.rollback_budget(32);
        assert_eq!(tracker.used_bytes(), 32);
        def_arr.rollback_budget(u64::MAX);
        assert_eq!(tracker.used_bytes(), 0);
        assert!(try_alloc_zeroed_u64_pair(usize::MAX).is_err());

        let mut orphaned_chop = StrileArrays {
            state: StrileState::Chopped,
            chop: None,
            ..StrileArrays::new()
        };
        orphaned_chop.materialize_chop_if_needed().unwrap();
    }

    #[test]
    fn tiled_number_of_strips_vs_striles_tile_depth_clamp_and_try_new_tiled() {
        let contig = StrileLayout::new_tiled(64, 64, 16, 16, 3, 8);
        assert_eq!(contig.number_of_strips().unwrap(), 1);
        assert_eq!(contig.number_of_striles().unwrap(), 16);

        let sep = StrileLayout::new_tiled(64, 64, 16, 16, 3, 8)
            .with_planar_config(PlanarConfig::Separate);
        assert_eq!(sep.number_of_strips().unwrap(), 3);
        assert_eq!(sep.number_of_striles().unwrap(), 48);

        // TileDepth capped by image_depth.max(1).
        let mut inflated = StrileLayout::new_tiled(64, 64, 16, 16, 1, 8);
        inflated.image_depth = 1;
        inflated.tile_depth = 1_114_112;
        assert_eq!(inflated.tile_size64().unwrap(), 256);

        // try_new_tiled enforces % 16 == 0 and > 0.
        assert!(StrileLayout::try_new_tiled(64, 64, 15, 16, 1, 8).is_err());
        assert!(StrileLayout::try_new_tiled(64, 64, 16, 0, 1, 8).is_err());
        assert!(StrileLayout::try_new_tiled(64, 64, 16, 32, 1, 8).is_ok());
    }

    #[test]
    fn strile_region_coverage_edges() {
        // 1. L1071: Separate strip count overflow
        let sep_ovf = StrileLayout::new_stripped(8, u32::MAX, 2, 8, 1)
            .with_planar_config(PlanarConfig::Separate);
        assert!(sep_ovf.number_of_striles().is_err());

        // 2. L1299 & L1300: chop_single_uncompressed_strip_with_tracker on Deferred / broken Allocated arrays
        let mut def_chop = StrileLayout::new_stripped(16, 4096, 1, 8, 4096);
        def_chop.arrays.defer().unwrap();
        def_chop.arrays.chop = Some(ChopLayout {
            orig_offset: 8,
            remaining: 4096,
            strip_bytes: 16,
            count: 1,
            full_strips: 1,
        });
        assert!(def_chop.chop_single_uncompressed_strip().is_err());

        let mut broken_bc = StrileLayout::new_stripped(16, 4096, 1, 8, 4096);
        broken_bc.arrays = StrileArrays {
            state: StrileState::Allocated,
            offsets: vec![128],
            byte_counts: Vec::new(),
            strips_per_plane: 1,
            ..StrileArrays::new()
        };
        assert!(broken_bc.chop_single_uncompressed_strip().is_err());

        // 3. L530: grow_strips materialization failure under tight tracker
        let tight = Arc::new(AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(16),
            ..Default::default()
        }));
        let mut chopped_arr = StrileArrays::new();
        chopped_arr.state = StrileState::Chopped;
        chopped_arr.chop = Some(ChopLayout {
            orig_offset: 8,
            remaining: 64 * 1024,
            strip_bytes: 1024,
            count: 64,
            full_strips: 64,
        });
        chopped_arr.tracker = Some(tight);
        assert!(chopped_arr.grow_strips(65, 1, None).is_err());

        // 4. L1404 & L1407: capped_tile_size slice and total u64 overflow
        let slice_ovf =
            StrileLayout::new_tiled(u32::MAX, u32::MAX, u32::MAX, u32::MAX, u16::MAX, 64);
        assert!(slice_ovf.capped_tile_size().is_err());

        let mut total_ovf = StrileLayout::new_tiled(1 << 20, 1 << 20, 1 << 20, 1 << 20, 64, 8);
        total_ovf.image_depth = 1 << 20;
        total_ovf.tile_depth = 1 << 20;
        assert!(total_ovf.capped_tile_size().is_err());
    }

    fn fail_reserve(_v: &mut Vec<u64>, _add: usize) -> Result<()> {
        Err(TiffError::AllocationLimitExceeded {
            requested: 8,
            limit: 0,
        })
    }

    fn fail_alloc(_len: usize) -> Result<Vec<u64>> {
        Err(TiffError::AllocationLimitExceeded {
            requested: 8,
            limit: 0,
        })
    }

    fn fail_pair(_len: usize) -> Result<(Vec<u64>, Vec<u64>)> {
        Err(TiffError::AllocationLimitExceeded {
            requested: 16,
            limit: 0,
        })
    }

    fn fail_chop_build(_c: &ChopLayout) -> Result<Vec<u64>> {
        Err(TiffError::AllocationLimitExceeded {
            requested: 8,
            limit: 0,
        })
    }

    static FAIL_SECOND_RESERVE: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(false);

    fn fail_on_second_reserve(v: &mut Vec<u64>, add: usize) -> Result<()> {
        if FAIL_SECOND_RESERVE.swap(false, core::sync::atomic::Ordering::SeqCst) {
            return Err(TiffError::AllocationLimitExceeded {
                requested: 8,
                limit: 0,
            });
        }
        FAIL_SECOND_RESERVE.store(true, core::sync::atomic::Ordering::SeqCst);
        try_reserve_u64_exact(v, add)
    }

    #[test]
    fn wave3a2_try_offsets_set_tracker_checked_and_short_chop() {
        // 1. SAFE-S1T11-W3R-001: try_offsets/try_byte_counts propagate Err and never cache empty
        let tight = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(40),
            max_cumulated_mem_alloc: Some(40),
            ..OpenOptions::default()
        }));
        let mut l = StrileLayout::new_stripped(1, 40_000, 1, 8, ROWSPERSTRIP_UNSET);
        l.arrays.load(vec![8], vec![40_000], 1).unwrap();
        assert!(l.chop_single_uncompressed_strip().unwrap());
        l.arrays.set_tracker(Arc::clone(&tight));
        assert_eq!(l.arrays.try_offsets().unwrap().len(), 5);
        assert!(l.arrays.try_byte_counts().is_err());
        // Still Err on retry, not cached empty
        assert!(l.arrays.try_byte_counts().is_err());
        // set_tracker with same Arc keeps existing reservation/state
        l.arrays.set_tracker(Arc::clone(&tight));
        assert_eq!(tight.used_bytes(), 40);

        // 2. SAFE-S1T11-W3R-002: set_tracker_checked charges loaded arrays, fails atomically, is idempotent
        let t72 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(80),
            max_cumulated_mem_alloc: Some(80),
            ..OpenOptions::default()
        }));
        let mut arr = StrileArrays::new();
        arr.load(vec![10, 20, 30, 40], vec![5, 5, 5, 5], 4).unwrap(); // 4*16 = 64 B
        arr.set_tracker_checked(Arc::clone(&t72)).unwrap();
        assert_eq!(t72.used_bytes(), 64);
        // Idempotent re-attach does not double charge or fail
        arr.set_tracker_checked(Arc::clone(&t72)).unwrap();
        assert_eq!(t72.used_bytes(), 64);

        let too_small = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(32),
            ..OpenOptions::default()
        }));
        assert!(arr.set_tracker_checked(too_small).is_err());
        assert_eq!(t72.used_bytes(), 64);

        // Chopped array with set_tracker_checked switches tracker and clears chop caches cleanly
        let ok80 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(80),
            max_cumulated_mem_alloc: Some(80),
            ..OpenOptions::default()
        }));
        l.arrays.set_tracker_checked(Arc::clone(&ok80)).unwrap();
        assert_eq!(ok80.used_bytes(), 0);
        assert_eq!(l.arrays.try_offsets().unwrap().len(), 5);
        assert_eq!(l.arrays.try_byte_counts().unwrap().len(), 5);
        assert_eq!(ok80.used_bytes(), 80);
        l.arrays.set_tracker_checked(Arc::clone(&ok80)).unwrap();
        assert_eq!(ok80.used_bytes(), 80);
        let chop_5 = l.arrays.clone();
        drop(l);
        assert_eq!(ok80.used_bytes(), 0);

        // 3. S1-T11-CONF-W3A2-001: short 20_000 count on 100x1000 chops strictly to 8100, 8100, 3800, 0...
        let mut short_rplus = StrileLayout::new_stripped(100, 1000, 1, 8, ROWSPERSTRIP_UNSET);
        short_rplus.arrays.load(vec![8], vec![20_000], 1).unwrap();
        assert!(short_rplus.chop_single_uncompressed_strip().unwrap());
        assert_eq!(short_rplus.arrays.len(), 13);
        assert_eq!(short_rplus.arrays.strile_bytecount(0).unwrap(), 8100);
        assert_eq!(short_rplus.arrays.strile_bytecount(1).unwrap(), 8100);
        assert_eq!(short_rplus.arrays.strile_bytecount(2).unwrap(), 3800);
        assert_eq!(short_rplus.arrays.strile_offset(3).unwrap(), 0);
        assert_eq!(short_rplus.arrays.strile_bytecount(3).unwrap(), 0);

        // 4. Pre-occupied chop reservation slot, OOM rollback helpers, and try_build_with / try_chop_cached errors
        let mut pre_res = chop_5.clone();
        pre_res.set_tracker(Arc::clone(&ok80));
        pre_res
            .chop_offsets_res
            .set(OwnedAllocReservation::zero(Arc::clone(&ok80)))
            .unwrap();
        assert_eq!(pre_res.try_offsets().unwrap().len(), 5);
        assert!(
            pre_res
                .try_chop_cached(
                    pre_res.chop.unwrap(),
                    &OnceLock::new(),
                    &OnceLock::new(),
                    fail_chop_build,
                )
                .is_err()
        );
        assert!(
            pre_res
                .chop
                .unwrap()
                .try_build_with(ChopLayout::fill_offsets_into, fail_reserve)
                .is_err()
        );
        drop(pre_res);
        assert_eq!(ok80.used_bytes(), 0);

        let mut rb_arr = StrileArrays::new();
        rb_arr.set_tracker(Arc::clone(&ok80));
        rb_arr.allocate(2, 2, None).unwrap(); // 32 B
        assert_eq!(ok80.used_bytes(), 32);
        assert!(rb_arr.allocate_with(4, 4, None, fail_pair).is_err());
        assert_eq!(ok80.used_bytes(), 32);
        assert!(rb_arr.grow_strips_with(4, 4, None, fail_reserve).is_err());
        assert_eq!(ok80.used_bytes(), 32);

        FAIL_SECOND_RESERVE.store(false, core::sync::atomic::Ordering::SeqCst);
        assert!(
            rb_arr
                .grow_strips_with(4, 4, None, fail_on_second_reserve)
                .is_err()
        );
        assert_eq!(ok80.used_bytes(), 32);
        drop(rb_arr);
        assert_eq!(ok80.used_bytes(), 0);

        let mut chop_fail = chop_5;
        chop_fail.set_tracker(Arc::clone(&ok80));
        assert!(chop_fail.materialize_chop_with(fail_reserve).is_err());
        assert_eq!(ok80.used_bytes(), 0);

        FAIL_SECOND_RESERVE.store(false, core::sync::atomic::Ordering::SeqCst);
        assert!(
            chop_fail
                .materialize_chop_with(fail_on_second_reserve)
                .is_err()
        );
        assert_eq!(ok80.used_bytes(), 0);
        FAIL_SECOND_RESERVE.store(false, core::sync::atomic::Ordering::SeqCst);

        assert!(try_alloc_zeroed_u64_pair_with(1, try_alloc_zeroed_u64, fail_alloc).is_err());

        // sync_persistent_budget explicit_tracker Ok & Err branches (both with & without self.tracker).
        let owned_t = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(2048),
            ..OpenOptions::default()
        }));
        let explicit_ok = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(2048),
            ..OpenOptions::default()
        });
        let explicit_tight = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(32),
            ..OpenOptions::default()
        });
        let mut no_own = StrileArrays::new();
        no_own.allocate(4, 4, Some(&explicit_ok)).unwrap();
        assert!(no_own.allocate(4, 4, Some(&explicit_tight)).is_err());

        no_own.set_tracker(Arc::clone(&owned_t));
        no_own.grow_strips(6, 6, Some(&explicit_ok)).unwrap();
        assert!(no_own.grow_strips(8, 8, Some(&explicit_tight)).is_err());
    }
}
