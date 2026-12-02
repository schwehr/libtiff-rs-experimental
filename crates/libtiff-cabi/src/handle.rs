// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Internal `TIFF` handle state, cached field descriptors, and per-directory C pointer storage.

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};

use crate::abi_types::{
    ThandleT, Tiff, TiffCodec, TiffDataTypeRaw, TiffErrorHandlerExtR, TiffField, TiffTagMethods,
};
use crate::core_bridge::raster::{FieldDomain, FieldInfo, TiffDataType, TiffFile, tag_ids};
use crate::io_adapter::{CabiIo, to_cstring_lossy};
use crate::options::CabiOpenOptions;

/// Stable heap-backed C `TIFFField` mirror returned by `TIFFFindField` / `TIFFFieldWith*`.
#[derive(Debug)]
pub(crate) struct CabiField {
    pub(crate) tag: u32,
    pub(crate) name_cstr: CString,
    pub(crate) data_type: TiffDataType,
    pub(crate) read_count: i16,
    pub(crate) write_count: i16,
    pub(crate) pass_count: bool,
    pub(crate) is_anonymous: bool,
    pub(crate) ok_to_change: bool,
    pub(crate) setget_size: usize,
    pub(crate) setget_count_size: usize,
}

impl CabiField {
    pub(crate) fn from_field_info(info: &FieldInfo) -> Self {
        Self {
            tag: info.tag,
            name_cstr: to_cstring_lossy(info.name()),
            data_type: info.data_type,
            read_count: info.read_count.to_c_i16(),
            write_count: info.write_count.to_c_i16(),
            pass_count: info.pass_count,
            is_anonymous: info.is_anonymous,
            ok_to_change: info.ok_to_change,
            setget_size: info.setget_size(),
            setget_count_size: info.setget_count_size(),
        }
    }

    pub(crate) fn as_tiff_field_ptr(&self) -> *const TiffField {
        (std::ptr::from_ref(self)).cast::<TiffField>()
    }

    pub(crate) fn as_tiff_data_type_raw(&self) -> TiffDataTypeRaw {
        TiffDataTypeRaw(u32::from(self.data_type.as_u16()))
    }
}

#[derive(Debug, Default)]
pub(crate) struct FieldCacheInner {
    by_key: HashMap<(u32, u16), Box<CabiField>>,
    by_name: HashMap<String, Box<CabiField>>,
    // Keep retired heap allocations boxed individually so existing `*const TiffField` pointers
    // do not move when the retirement vector grows.
    #[allow(clippy::vec_box)]
    retired_fields: Vec<Box<CabiField>>,
    retired_names: Vec<CString>,
}

/// Stable `TIFFField` storage for a `Tiff` handle or static Exif/GPS field array.
#[derive(Debug, Default)]
pub(crate) struct FieldCache {
    inner: Option<Box<FieldCacheInner>>,
    pub(crate) has_custom_override: bool,
}

impl FieldCache {
    pub(crate) fn get_or_insert(&mut self, info: &FieldInfo) -> *const TiffField {
        let inner = self.inner.get_or_insert_with(Box::default);
        let key = (info.tag, info.data_type.as_u16());
        let entry = inner
            .by_key
            .entry(key)
            .or_insert_with(|| Box::new(CabiField::from_field_info(info)));
        if entry.is_anonymous && !info.is_anonymous {
            let old_name = std::mem::replace(&mut entry.name_cstr, to_cstring_lossy(info.name()));
            inner.retired_names.push(old_name);
            entry.read_count = info.read_count.to_c_i16();
            entry.write_count = info.write_count.to_c_i16();
            entry.pass_count = info.pass_count;
            entry.is_anonymous = info.is_anonymous;
            entry.ok_to_change = info.ok_to_change;
            entry.setget_size = info.setget_size();
            entry.setget_count_size = info.setget_count_size();
        }
        entry.as_tiff_field_ptr()
    }

    pub(crate) fn get_or_insert_by_name(&mut self, info: &FieldInfo) -> *const TiffField {
        self.inner
            .get_or_insert_with(Box::default)
            .by_name
            .entry(info.name().to_owned())
            .or_insert_with(|| Box::new(CabiField::from_field_info(info)))
            .as_tiff_field_ptr()
    }

    pub(crate) fn upsert_custom(&mut self, custom: CabiField) -> *const TiffField {
        self.has_custom_override = true;
        let inner = self.inner.get_or_insert_with(Box::default);
        let key = (custom.tag, custom.data_type.as_u16());
        let name = custom.name_cstr.to_string_lossy().into_owned();
        let boxed = Box::new(custom);
        let ptr = boxed.as_tiff_field_ptr();
        if let Some(old) = inner.by_key.insert(key, boxed) {
            inner.retired_fields.push(old);
        }
        if !name.is_empty()
            && let Some(cloned) = inner.by_key.get(&key)
        {
            let dup = Box::new(CabiField {
                tag: cloned.tag,
                name_cstr: cloned.name_cstr.clone(),
                data_type: cloned.data_type,
                read_count: cloned.read_count,
                write_count: cloned.write_count,
                pass_count: cloned.pass_count,
                is_anonymous: cloned.is_anonymous,
                ok_to_change: cloned.ok_to_change,
                setget_size: cloned.setget_size,
                setget_count_size: cloned.setget_count_size,
            });
            if let Some(old_named) = inner.by_name.insert(name, dup) {
                inner.retired_fields.push(old_named);
            }
        }
        ptr
    }

    pub(crate) fn find_exact(&self, tag: u32, dt: u16) -> Option<&CabiField> {
        let inner = self.inner.as_deref()?;
        if dt != 0
            && let Some(f) = inner.by_key.get(&(tag, dt))
        {
            return Some(f.as_ref());
        }
        inner
            .by_key
            .values()
            .find(|f| f.tag == tag)
            .map(Box::as_ref)
    }
}

/// Type-erased cached typed array buffer backing `TIFFGetField*` pointers.
#[derive(Debug)]
pub(crate) enum CachedArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl CachedArray {
    pub(crate) fn kind(&self) -> u8 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::U64(_) => 6,
            Self::I64(_) => 7,
            Self::F32(_) => 8,
            Self::F64(_) => 9,
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    pub(crate) fn as_void_ptr(&self) -> *const std::ffi::c_void {
        match self {
            Self::U8(v) => v.as_ptr().cast(),
            Self::I8(v) => v.as_ptr().cast(),
            Self::U16(v) => v.as_ptr().cast(),
            Self::I16(v) => v.as_ptr().cast(),
            Self::U32(v) => v.as_ptr().cast(),
            Self::I32(v) => v.as_ptr().cast(),
            Self::U64(v) => v.as_ptr().cast(),
            Self::I64(v) => v.as_ptr().cast(),
            Self::F32(v) => v.as_ptr().cast(),
            Self::F64(v) => v.as_ptr().cast(),
        }
    }
}

/// Allocated backing maps for slice/string pointers returned by `TIFFGetField*`.
#[derive(Debug, Default)]
pub(crate) struct DirGetCacheInner {
    pub(crate) strings: HashMap<u32, Vec<u8>>,
    pub(crate) split_u16_bufs: HashMap<u32, [Vec<u16>; 3]>,
    pub(crate) arrays: HashMap<u32, CachedArray>,
    pub(crate) cached_tag_bloom: u64,
}

impl DirGetCacheInner {
    #[inline]
    pub(crate) fn mark_cached(&mut self, tag: u32) {
        self.cached_tag_bloom |= 1u64 << (tag & 63);
    }

    pub(crate) fn clear(&mut self) {
        if self.cached_tag_bloom == 0 {
            return;
        }
        self.cached_tag_bloom = 0;
        self.strings.clear();
        self.split_u16_bufs.clear();
        self.arrays.clear();
    }

    #[inline]
    pub(crate) fn invalidate_tag(&mut self, tag: u32) {
        let bit = 1u64 << (tag & 63);
        if (self.cached_tag_bloom & bit) == 0 {
            return;
        }
        self.strings.remove(&tag);
        self.split_u16_bufs.remove(&tag);
        self.arrays.remove(&tag);
    }

    #[inline]
    pub(crate) fn invalidate_striles(&mut self) {
        use crate::core_bridge::raster::tag_ids;
        self.invalidate_tag(tag_ids::STRIPOFFSETS);
        self.invalidate_tag(tag_ids::STRIPBYTECOUNTS);
        self.invalidate_tag(tag_ids::TILEOFFSETS);
        self.invalidate_tag(tag_ids::TILEBYTECOUNTS);
    }
}

/// Lazy wrapper for `DirGetCacheInner` so handles without slice/string `TIFFGetField` calls
/// avoid initializing and dropping 12 `HashMap`s on open/close.
#[derive(Debug, Default)]
pub(crate) struct DirGetCache {
    inner: Option<Box<DirGetCacheInner>>,
}

impl DirGetCache {
    #[inline]
    pub(crate) fn ensure_inner_mut(&mut self) -> &mut DirGetCacheInner {
        self.inner.get_or_insert_with(Box::default)
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.clear();
        }
    }

    #[inline]
    pub(crate) fn invalidate_tag(&mut self, tag: u32) {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.invalidate_tag(tag);
        }
    }

    #[inline]
    pub(crate) fn invalidate_striles(&mut self) {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.invalidate_striles();
        }
    }
}

/// Scalar type for O(1) main-domain scalar fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HotScalarKind {
    U16,
    U32,
}

const fn build_hot_tag_slot_lut() -> [u8; 86] {
    let mut lut = [0xFFu8; 86];
    let entries: [(u32, u8); 16] = [
        (tag_ids::SUBFILETYPE, 0),
        (tag_ids::IMAGEWIDTH, 1),
        (tag_ids::IMAGELENGTH, 2),
        (tag_ids::ROWSPERSTRIP, 3),
        (tag_ids::TILEWIDTH, 4),
        (tag_ids::TILELENGTH, 5),
        (tag_ids::BITSPERSAMPLE, 6),
        (tag_ids::COMPRESSION, 7),
        (tag_ids::PHOTOMETRIC, 8),
        (tag_ids::ORIENTATION, 9),
        (tag_ids::SAMPLESPERPIXEL, 10),
        (tag_ids::PLANARCONFIG, 11),
        (tag_ids::RESOLUTIONUNIT, 12),
        (tag_ids::SAMPLEFORMAT, 13),
        (tag_ids::PREDICTOR, 14),
        (tag_ids::INKSET, 15),
    ];
    let mut i = 0;
    while i < entries.len() {
        let (tag, slot) = entries[i];
        let idx = (tag - 254) as usize;
        assert!(idx < lut.len());
        lut[idx] = slot;
        i += 1;
    }
    lut
}

const HOT_TAG_SLOT: [u8; 86] = build_hot_tag_slot_lut();

const HOT_SLOT_DEFAULT: [Option<u32>; 16] = [
    Some(0),        // 0: SUBFILETYPE
    None,           // 1: IMAGEWIDTH
    None,           // 2: IMAGELENGTH
    Some(u32::MAX), // 3: ROWSPERSTRIP
    None,           // 4: TILEWIDTH
    None,           // 5: TILELENGTH
    Some(1),        // 6: BITSPERSAMPLE
    Some(1),        // 7: COMPRESSION
    None,           // 8: PHOTOMETRIC
    Some(1),        // 9: ORIENTATION
    Some(1),        // 10: SAMPLESPERPIXEL
    Some(1),        // 11: PLANARCONFIG
    Some(2),        // 12: RESOLUTIONUNIT
    Some(1),        // 13: SAMPLEFORMAT
    None,           // 14: PREDICTOR (compression-dependent)
    Some(1),        // 15: INKSET
];

/// Per-directory O(1) cache for hot main-domain integer scalar tags.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HotScalarCache {
    vals: [u32; 16],
    defaulted_vals: [u32; 16],
    known_mask: u16,
    present_mask: u16,
    defaulted_hit_mask: u16,
}

impl HotScalarCache {
    #[inline]
    pub(crate) const fn slot_of(tag: u32) -> Option<usize> {
        let idx = tag.wrapping_sub(254);
        if idx < 86 {
            let slot = HOT_TAG_SLOT[idx as usize];
            if slot < 16 {
                return Some(slot as usize);
            }
        }
        None
    }

    #[inline]
    pub(crate) const fn slot_spec(tag: u32) -> Option<(usize, HotScalarKind, Option<u64>)> {
        let Some(slot) = Self::slot_of(tag) else {
            return None;
        };
        let kind = if slot < 6 {
            HotScalarKind::U32
        } else {
            HotScalarKind::U16
        };
        let def_opt = match HOT_SLOT_DEFAULT[slot] {
            Some(v) => Some(v as u64),
            None => None,
        };
        Some((slot, kind, def_opt))
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.known_mask = 0;
        self.present_mask = 0;
        self.defaulted_hit_mask = 0;
    }

    #[inline]
    pub(crate) fn invalidate(&mut self, tag: u32) {
        if let Some(slot) = Self::slot_of(tag) {
            let bit = 1u16 << slot;
            self.known_mask &= !bit;
            self.present_mask &= !bit;
            self.defaulted_hit_mask &= !bit;
        }
    }

    #[inline]
    pub(crate) fn record_explicit_slot(&mut self, slot: usize, val: u32) {
        let bit = 1u16 << slot;
        self.vals[slot] = val;
        self.defaulted_vals[slot] = val;
        self.known_mask |= bit;
        self.present_mask |= bit;
        self.defaulted_hit_mask |= bit;
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn record_explicit(&mut self, tag: u32, val: u64) {
        if let Some(slot) = Self::slot_of(tag) {
            self.record_explicit_slot(slot, val as u32);
        }
    }

    #[inline]
    pub(crate) fn record_absent_slot(&mut self, slot: usize) {
        let bit = 1u16 << slot;
        self.known_mask |= bit;
        self.present_mask &= !bit;
        if let Some(def_v) = HOT_SLOT_DEFAULT[slot] {
            self.defaulted_vals[slot] = def_v;
            self.defaulted_hit_mask |= bit;
        } else {
            self.defaulted_hit_mask &= !bit;
        }
    }

    #[inline]
    pub(crate) fn record_absent(&mut self, tag: u32) {
        if let Some(slot) = Self::slot_of(tag) {
            self.record_absent_slot(slot);
        }
    }

    #[inline]
    pub(crate) fn fast_get_explicit(&self, tag: u32) -> Option<(usize, u32)> {
        let slot = Self::slot_of(tag)?;
        let bit = 1u16 << slot;
        if (self.present_mask & bit) != 0 {
            Some((slot, self.vals[slot]))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn fast_get_defaulted(&self, tag: u32) -> Option<(usize, u32)> {
        let slot = Self::slot_of(tag)?;
        let bit = 1u16 << slot;
        if (self.defaulted_hit_mask & bit) != 0 {
            Some((slot, self.defaulted_vals[slot]))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn get_cached(
        &self,
        tag: u32,
        defaulted: bool,
    ) -> Option<(HotScalarKind, Option<u64>)> {
        let (slot, kind, def_opt) = Self::slot_spec(tag)?;
        let bit = 1u16 << slot;
        if (self.known_mask & bit) == 0 {
            return None;
        }
        if (self.present_mask & bit) != 0 {
            return Some((kind, Some(u64::from(self.vals[slot]))));
        }
        if !defaulted {
            return Some((kind, None));
        }
        if tag == tag_ids::PREDICTOR {
            return None;
        }
        Some((kind, def_opt))
    }
}

const MAX_DIRECT_STRIPS: u32 = 65536;

/// Cached per-directory strip geometry & offset/bytecount arrays for lock-free mmap fast reads.
#[derive(Debug, Default)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct DirectStripCache {
    pub(crate) probed: bool,
    pub(crate) raw_ok: bool,
    pub(crate) all_raw_ok: bool,
    pub(crate) none_ok: bool,
    pub(crate) all_none_ok: bool,
    pub(crate) packbits_ok: bool,
    pub(crate) image_width: u32,
    pub(crate) image_length: u32,
    pub(crate) rows_per_strip: u32,
    pub(crate) strips_per_plane: u32,
    pub(crate) planes: u16,
    pub(crate) bps: u16,
    pub(crate) spp: u16,
    pub(crate) photometric: u16,
    pub(crate) orientation: u16,
    pub(crate) ink_set: u16,
    pub(crate) extra_samples_empty: bool,
    pub(crate) row_bytes: usize,
    pub(crate) max_single_alloc: usize,
    pub(crate) offsets: Vec<u64>,
    pub(crate) bytecounts: Vec<u64>,
    pub(crate) raw_spans: Vec<(usize, usize)>,
    pub(crate) none_spans: Vec<(usize, usize)>,
    pub(crate) pb_spans: Vec<(usize, usize, usize)>,
}

impl DirectStripCache {
    pub(crate) fn clear(&mut self) {
        self.probed = false;
        self.raw_ok = false;
        self.all_raw_ok = false;
        self.none_ok = false;
        self.all_none_ok = false;
        self.packbits_ok = false;
        self.offsets.clear();
        self.bytecounts.clear();
        self.raw_spans.clear();
        self.none_spans.clear();
        self.pb_spans.clear();
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    pub(crate) fn ensure_populated(
        &mut self,
        file: &TiffFile<CabiIo>,
        active_domain: FieldDomain,
        has_fax_fill: bool,
        has_custom_c_codec: bool,
        cur_dir_fallback_empty: bool,
        max_single_mem_alloc: u64,
    ) {
        if self.probed {
            return;
        }
        self.probed = true;
        self.raw_ok = false;
        self.all_raw_ok = false;
        self.none_ok = false;
        self.all_none_ok = false;
        self.packbits_ok = false;
        self.max_single_alloc = if max_single_mem_alloc == 0 {
            usize::MAX
        } else {
            usize::try_from(max_single_mem_alloc).unwrap_or(usize::MAX)
        };

        let Some(mapped) = file.io().mapped_bytes() else {
            return;
        };
        if file.mode().is_write
            || file.is_tiled()
            || active_domain != FieldDomain::Main
            || has_fax_fill
            || has_custom_c_codec
            || cur_dir_fallback_empty
        {
            return;
        }

        let Ok(n_strips) = file.number_of_strips() else {
            return;
        };
        if n_strips == 0 || n_strips > MAX_DIRECT_STRIPS {
            return;
        }
        let comp = file
            .get_field_defaulted(tag_ids::COMPRESSION)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        if comp == 6 {
            return;
        }

        let n_usize = n_strips as usize;
        if file
            .tracker()
            .try_alloc((n_strips as u64).saturating_mul(32))
            .is_err()
        {
            return;
        }
        self.offsets.clear();
        self.bytecounts.clear();
        self.raw_spans.clear();
        if self.offsets.try_reserve_exact(n_usize).is_err()
            || self.bytecounts.try_reserve_exact(n_usize).is_err()
            || self.raw_spans.try_reserve_exact(n_usize).is_err()
        {
            return;
        }
        let mapped_len = mapped.len();
        let mut all_raw = true;
        for s in 0..n_strips {
            let (off, off_err) = file.strile_offset_with_err(s);
            let (bc, bc_err) = file.strile_byte_count_with_err(s);
            if off_err || bc_err {
                self.offsets.clear();
                self.bytecounts.clear();
                self.raw_spans.clear();
                return;
            }
            self.offsets.push(off);
            self.bytecounts.push(bc);
            if let (Ok(off_u), Ok(bc_u)) = (usize::try_from(off), usize::try_from(bc))
                && bc_u > 0
                && isize::try_from(bc_u).is_ok()
                && off_u.checked_add(bc_u).is_some_and(|e| e <= mapped_len)
            {
                self.raw_spans.push((off_u, bc_u));
            } else {
                all_raw = false;
            }
        }
        self.raw_ok = true;
        self.all_raw_ok = all_raw;
        if !all_raw {
            self.raw_spans.clear();
        }

        if !matches!(comp, 1 | 32773) || file.needs_fill_order_reverse() {
            return;
        }
        let predictor = file
            .get_field_defaulted(tag_ids::PREDICTOR)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        let depth = file
            .get_field_defaulted(tag_ids::IMAGEDEPTH)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        let sample_format = file
            .get_field_defaulted(tag_ids::SAMPLEFORMAT)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        let Some(image_width) = file
            .get_field_defaulted(tag_ids::IMAGEWIDTH)
            .and_then(|v| v.first_u64())
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        else {
            return;
        };
        let Some(image_length) = file
            .get_field_defaulted(tag_ids::IMAGELENGTH)
            .and_then(|v| v.first_u64())
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        else {
            return;
        };
        let raw_rps = file
            .get_field_defaulted(tag_ids::ROWSPERSTRIP)
            .and_then(|v| v.first_u64())
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(image_length);
        let rows_per_strip = if raw_rps == 0 || raw_rps == u32::MAX {
            image_length
        } else {
            raw_rps
        };
        let bps = file
            .get_field_defaulted(tag_ids::BITSPERSAMPLE)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        let spp = file
            .get_field_defaulted(tag_ids::SAMPLESPERPIXEL)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        let planar = file
            .get_field_defaulted(tag_ids::PLANARCONFIG)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        let Some(photometric) = file
            .get_field_defaulted(tag_ids::PHOTOMETRIC)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
        else {
            return;
        };
        let orientation = file
            .get_field_defaulted(tag_ids::ORIENTATION)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        let ink_set = file
            .get_field_defaulted(tag_ids::INKSET)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        let extra_samples_empty = file.get_field(tag_ids::EXTRASAMPLES).is_none();

        if predictor != 1
            || depth > 1
            || photometric == 6
            || matches!(sample_format, 5 | 6)
            || (file.is_byte_swapped() && bps > 8)
            || rows_per_strip == 0
        {
            return;
        }
        let Ok(row_bytes) = file.scanline_size() else {
            return;
        };
        let Ok(strip_sz) = file.strip_size() else {
            return;
        };
        if row_bytes == 0 || strip_sz == 0 {
            return;
        }
        let planes = if planar == 2 { spp.max(1) } else { 1 };
        let strips_per_plane = image_length.div_ceil(rows_per_strip);
        if usize::from(planes).checked_mul(strips_per_plane as usize) != Some(n_usize) {
            return;
        }

        self.image_width = image_width;
        self.image_length = image_length;
        self.rows_per_strip = rows_per_strip;
        self.strips_per_plane = strips_per_plane;
        self.planes = planes;
        self.bps = bps;
        self.spp = spp;
        self.photometric = photometric;
        self.orientation = orientation;
        self.ink_set = ink_set;
        self.extra_samples_empty = extra_samples_empty;
        self.row_bytes = row_bytes;

        if comp == 1 {
            self.none_ok = true;
            if file
                .tracker()
                .try_alloc((n_strips as u64).saturating_mul(16))
                .is_ok()
                && self.none_spans.try_reserve_exact(n_usize).is_ok()
            {
                for s in 0..n_usize {
                    let Some(expected) = strip_expected_bytes(
                        s as u32,
                        strips_per_plane,
                        rows_per_strip,
                        image_length,
                        row_bytes,
                        self.max_single_alloc,
                    ) else {
                        self.none_spans.clear();
                        return;
                    };
                    if self.bytecounts[s] < expected as u64 {
                        self.none_spans.clear();
                        return;
                    }
                    let off_u64 = self.offsets[s];
                    if off_u64 > mapped_len as u64 {
                        self.none_spans.clear();
                        return;
                    }
                    let off = off_u64 as usize;
                    if off.checked_add(expected).is_none_or(|e| e > mapped_len) {
                        self.none_spans.clear();
                        return;
                    }
                    self.none_spans.push((off, expected));
                }
                self.all_none_ok = true;
            }
            return;
        }

        // `comp == 32773` (PackBits): pre-validate bounds & ratio for direct `mapped_bytes()` decode.
        if file
            .tracker()
            .try_alloc((n_strips as u64).saturating_mul(24))
            .is_ok()
            && self.pb_spans.try_reserve_exact(n_usize).is_ok()
        {
            for s in 0..n_usize {
                let Some(expected) = strip_expected_bytes(
                    s as u32,
                    strips_per_plane,
                    rows_per_strip,
                    image_length,
                    row_bytes,
                    self.max_single_alloc,
                ) else {
                    self.pb_spans.clear();
                    return;
                };
                let (off_u64, bc_u64) = (self.offsets[s], self.bytecounts[s]);
                if off_u64 > mapped_len as u64 || bc_u64 > mapped_len as u64 {
                    self.pb_spans.clear();
                    return;
                }
                let (off, bc) = (off_u64 as usize, bc_u64 as usize);
                if bc == 0
                    || file
                        .tracker()
                        .check_decompression_ratio(self.bytecounts[s], expected as u64)
                        .is_err()
                    || off.checked_add(bc).is_none_or(|e| e > mapped_len)
                {
                    self.pb_spans.clear();
                    return;
                }
                self.pb_spans.push((off, bc, expected));
            }
            self.packbits_ok = true;
        }
    }
}

#[inline]
fn strip_expected_bytes(
    strip: u32,
    strips_per_plane: u32,
    rows_per_strip: u32,
    image_length: u32,
    row_bytes: usize,
    max_single_alloc: usize,
) -> Option<usize> {
    let strip_in_plane = strip % strips_per_plane;
    let start_row = strip_in_plane.saturating_mul(rows_per_strip);
    let rows = image_length.saturating_sub(start_row).min(rows_per_strip);
    let expected = (rows as usize).checked_mul(row_bytes)?;
    (expected > 0 && isize::try_from(expected).is_ok() && expected <= max_single_alloc)
        .then_some(expected)
}

/// Cached per-directory tile spans & uncompressed tile offsets for lock-free mmap fast reads.
#[derive(Debug, Default)]
pub(crate) struct DirectTileCache {
    pub(crate) probed: bool,
    pub(crate) all_raw_ok: bool,
    pub(crate) all_none_ok: bool,
    pub(crate) tile_size: usize,
    pub(crate) max_single_alloc: usize,
    pub(crate) raw_spans: Vec<(usize, usize)>,
    pub(crate) none_offsets: Vec<usize>,
}

impl DirectTileCache {
    pub(crate) fn clear(&mut self) {
        self.probed = false;
        self.all_raw_ok = false;
        self.all_none_ok = false;
        self.tile_size = 0;
        self.raw_spans.clear();
        self.none_offsets.clear();
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(crate) fn ensure_populated(
        &mut self,
        file: &TiffFile<CabiIo>,
        active_domain: FieldDomain,
        has_fax_fill: bool,
        has_custom_c_codec: bool,
        cur_dir_fallback_empty: bool,
        max_single_mem_alloc: u64,
    ) {
        if self.probed {
            return;
        }
        self.probed = true;
        self.all_raw_ok = false;
        self.all_none_ok = false;
        self.max_single_alloc = if max_single_mem_alloc == 0 {
            usize::MAX
        } else {
            usize::try_from(max_single_mem_alloc).unwrap_or(usize::MAX)
        };

        let Some(mapped) = file.io().mapped_bytes() else {
            return;
        };
        if file.mode().is_write
            || !file.is_tiled()
            || active_domain != FieldDomain::Main
            || has_fax_fill
            || has_custom_c_codec
            || cur_dir_fallback_empty
        {
            return;
        }
        let Ok(n_tiles) = file.number_of_tiles() else {
            return;
        };
        if n_tiles == 0 || n_tiles > MAX_DIRECT_STRIPS {
            return;
        }
        let comp = file
            .get_field_defaulted(tag_ids::COMPRESSION)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        if comp == 6 {
            return;
        }

        let n_usize = n_tiles as usize;
        let Ok(_raw_res) = file
            .tracker()
            .try_alloc((n_tiles as u64).saturating_mul(16))
        else {
            return;
        };
        self.raw_spans.clear();
        if self.raw_spans.try_reserve_exact(n_usize).is_err() {
            return;
        }
        let mapped_len = mapped.len();
        for t in 0..n_tiles {
            let (off_u64, off_err) = file.strile_offset_with_err(t);
            let (bc_u64, bc_err) = file.strile_byte_count_with_err(t);
            if off_err || bc_err {
                self.raw_spans.clear();
                return;
            }
            if off_u64 > mapped_len as u64 || bc_u64 > mapped_len as u64 {
                self.raw_spans.clear();
                return;
            }
            let (off, bc) = (off_u64 as usize, bc_u64 as usize);
            if bc == 0
                || isize::try_from(bc).is_err()
                || off.checked_add(bc).is_none_or(|e| e > mapped_len)
            {
                self.raw_spans.clear();
                return;
            }
            self.raw_spans.push((off, bc));
        }
        self.all_raw_ok = true;

        if comp != 1 || file.needs_fill_order_reverse() {
            return;
        }
        let predictor = file
            .get_field_defaulted(tag_ids::PREDICTOR)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        let depth = file
            .get_field_defaulted(tag_ids::IMAGEDEPTH)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        let sample_format = file
            .get_field_defaulted(tag_ids::SAMPLEFORMAT)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        let bps = file
            .get_field_defaulted(tag_ids::BITSPERSAMPLE)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        let photometric = file
            .get_field_defaulted(tag_ids::PHOTOMETRIC)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        if predictor != 1
            || depth > 1
            || photometric == 6
            || matches!(sample_format, 5 | 6)
            || (file.is_byte_swapped() && bps > 8)
        {
            return;
        }
        let Ok(tile_sz) = file.tile_size() else {
            return;
        };
        if tile_sz == 0 || isize::try_from(tile_sz).is_err() || tile_sz > self.max_single_alloc {
            return;
        }
        if file
            .tracker()
            .try_alloc((n_tiles as u64).saturating_mul(8))
            .is_err()
        {
            return;
        }
        self.none_offsets.clear();
        if self.none_offsets.try_reserve_exact(n_usize).is_err() {
            return;
        }
        for &(off, bc) in &self.raw_spans {
            if bc < tile_sz || off.checked_add(tile_sz).is_none_or(|e| e > mapped_len) {
                self.none_offsets.clear();
                return;
            }
            self.none_offsets.push(off);
        }
        self.tile_size = tile_sz;
        self.all_none_ok = true;
    }
}

/// Tracked parent `SubIFD` offset patch state across C `TIFFWriteDirectory` chaining.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PendingSubifd {
    pub(crate) slot_base_offset: u64,
    pub(crate) elem_size: u8,
    pub(crate) big_endian: bool,
    pub(crate) total_count: usize,
    pub(crate) next_index: usize,
}

/// Active C-side compression state hooked by `TIFFSetCompressionScheme` / codecs.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ActiveCodecHook {
    pub(crate) scheme: u16,
    pub(crate) codec_ptr: *const TiffCodec,
}

/// Full C ABI handle state pointed to by opaque `*mut TIFF`.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct CabiTiff {
    pub(crate) file: TiffFile<CabiIo>,
    pub(crate) open_opts: CabiOpenOptions,
    pub(crate) mode_int: c_int,
    pub(crate) file_name: CString,
    pub(crate) retired_names: Vec<CString>,
    pub(crate) tag_methods: TiffTagMethods,
    pub(crate) client_info: Vec<(CString, *mut c_void)>,
    pub(crate) field_cache: FieldCache,
    pub(crate) dir_cache: DirGetCache,
    pub(crate) active_c_codec: ActiveCodecHook,
    pub(crate) active_domain: FieldDomain,
    pub(crate) cur_dir_fallback_empty: bool,
    pub(crate) pending_subifds: Vec<PendingSubifd>,
    pub(crate) fax_fill_func: Option<usize>,
    pub(crate) tag_list_cache: Vec<u32>,
    pub(crate) tag_list_dirty: bool,
    pub(crate) dir_dirty: bool,
    pub(crate) persample_multi: bool,
    pub(crate) hot_set_eligible: bool,
    pub(crate) hot_scalars: HotScalarCache,
    pub(crate) direct_strips: DirectStripCache,
    pub(crate) direct_tiles: DirectTileCache,
    pub(crate) cur_strip_override: Option<u32>,
    pub(crate) cur_row_override: Option<u32>,
    pub(crate) cur_tile_override: Option<u32>,
    pub(crate) scratch_buf: Vec<u8>,
}

#[repr(transparent)]
pub(crate) struct BridgeAnchor(*const ());

// SAFETY: Anchor pointers reference immutable code addresses of exported C ABI functions.
unsafe impl Sync for BridgeAnchor {}

/// Anchors the 9 `TIFF*` cross-ABI bridge symbols from `handle.rs` so static
/// archive links (`libgeotiff.a + libtiff.a` without `-rdynamic` or
/// `--whole-archive`) retain all `open_close`/`fields` CGUs when any handle path
/// is linked.
#[used]
#[cfg_attr(
    all(windows, target_env = "gnu"),
    unsafe(export_name = "__libtiff_rs_cabi_bridge_v1")
)]
pub(crate) static LIBTIFF_BRIDGE_ANCHORS: [BridgeAnchor; 9] = [
    BridgeAnchor(crate::open_close::TIFFOpenExt as *const ()),
    BridgeAnchor(crate::open_close::TIFFFdOpenExt as *const ()),
    BridgeAnchor(crate::open_close::TIFFClientOpenExt as *const ()),
    BridgeAnchor(crate::open_close::TIFFClose as *const ()),
    BridgeAnchor(crate::fields::TIFFGetField as *const ()),
    BridgeAnchor(crate::fields::TIFFSetField as *const ()),
    BridgeAnchor(crate::fields::TIFFUnsetField as *const ()),
    BridgeAnchor(crate::fields::TIFFSetTagExtender as *const ()),
    BridgeAnchor(crate::fields::TIFFMergeFieldInfo as *const ()),
];

/// Forces callers in other CGUs (`fields`, `open_close`) to reference a non-weak
/// symbol in `handle.rs` so `LIBTIFF_BRIDGE_ANCHORS` is extracted before weak
/// `libgeotiff.a` references can satisfy `__libtiff_rs_cabi_bridge_v1`.
#[inline(never)]
pub(crate) fn anchor_bridge() {
    let _ = core::hint::black_box(&LIBTIFF_BRIDGE_ANCHORS);
}

impl CabiTiff {
    pub(crate) fn new(
        file: TiffFile<CabiIo>,
        name: &str,
        mode_int: c_int,
        open_opts: CabiOpenOptions,
    ) -> Self {
        anchor_bridge();
        let hot_set_eligible = file.mode().is_write;
        Self {
            file,
            open_opts,
            mode_int,
            file_name: to_cstring_lossy(name),
            retired_names: Vec::new(),
            tag_methods: TiffTagMethods {
                vsetfield: Some(crate::fields::default_vsetfield),
                vgetfield: Some(crate::fields::default_vgetfield),
                printdir: None,
            },
            client_info: Vec::new(),
            field_cache: FieldCache::default(),
            dir_cache: DirGetCache::default(),
            active_c_codec: ActiveCodecHook::default(),
            active_domain: FieldDomain::Main,
            cur_dir_fallback_empty: false,
            pending_subifds: Vec::new(),
            fax_fill_func: None,
            tag_list_cache: Vec::new(),
            tag_list_dirty: true,
            dir_dirty: false,
            persample_multi: false,
            hot_set_eligible,
            hot_scalars: HotScalarCache::default(),
            direct_strips: DirectStripCache::default(),
            direct_tiles: DirectTileCache::default(),
            cur_strip_override: None,
            cur_row_override: None,
            cur_tile_override: None,
            scratch_buf: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn hot_fast_eligible_get(&self) -> bool {
        self.active_domain == FieldDomain::Main
            && !self.field_cache.has_custom_override
            && !self.persample_multi
            && matches!(
                self.tag_methods.vgetfield,
                Some(func)
                    if std::ptr::fn_addr_eq(
                        func,
                        crate::fields::default_vgetfield
                            as unsafe extern "C" fn(
                                *mut Tiff,
                                u32,
                                crate::abi_types::TiffVaList,
                            ) -> c_int,
                    )
            )
    }

    #[inline]
    pub(crate) fn clear_dir_caches(&mut self) {
        self.dir_cache.clear();
        self.hot_scalars.clear();
        self.direct_strips.clear();
        self.direct_tiles.clear();
        self.persample_multi = false;
        self.cur_strip_override = None;
        self.cur_row_override = None;
        self.cur_tile_override = None;
    }

    #[inline]
    pub(crate) fn invalidate_strile_caches(&mut self) {
        self.dir_cache.invalidate_striles();
        self.direct_strips.clear();
        self.direct_tiles.clear();
        self.hot_scalars.invalidate(tag_ids::IMAGELENGTH);
        self.cur_strip_override = None;
        self.cur_row_override = None;
        self.cur_tile_override = None;
    }

    #[inline]
    pub(crate) fn ensure_direct_strips(&mut self) -> &DirectStripCache {
        if !self.direct_strips.probed {
            let has_fax = self.fax_fill_func.is_some();
            let has_codec = !self.active_c_codec.codec_ptr.is_null();
            self.direct_strips.ensure_populated(
                &self.file,
                self.active_domain,
                has_fax,
                has_codec,
                self.cur_dir_fallback_empty,
                self.open_opts.max_single_mem_alloc,
            );
        }
        &self.direct_strips
    }

    #[inline]
    pub(crate) fn ensure_direct_tiles(&mut self) -> &DirectTileCache {
        if !self.direct_tiles.probed {
            let has_fax = self.fax_fill_func.is_some();
            let has_codec = !self.active_c_codec.codec_ptr.is_null();
            self.direct_tiles.ensure_populated(
                &self.file,
                self.active_domain,
                has_fax,
                has_codec,
                self.cur_dir_fallback_empty,
                self.open_opts.max_single_mem_alloc,
            );
        }
        &self.direct_tiles
    }

    pub(crate) fn file_ref(&self) -> &TiffFile<CabiIo> {
        &self.file
    }

    pub(crate) fn file_mut(&mut self) -> &mut TiffFile<CabiIo> {
        &mut self.file
    }
}

/// Borrows `&CabiTiff` from a raw `*mut Tiff` when non-null.
///
/// # Safety
///
/// `tif` must be null or point to a live `CabiTiff` created by `Box::into_raw`.
pub(crate) unsafe fn borrow_tif<'a>(tif: *const Tiff) -> Option<&'a CabiTiff> {
    anchor_bridge();
    if tif.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-null `tif` is a live `CabiTiff` pointer.
    Some(unsafe { &*tif.cast::<CabiTiff>() })
}

/// Mutably borrows `&mut CabiTiff` from a raw `*mut Tiff` when non-null.
///
/// # Safety
///
/// `tif` must be null or point to an exclusively borrowed live `CabiTiff` pointer.
pub(crate) unsafe fn borrow_tif_mut<'a>(tif: *mut Tiff) -> Option<&'a mut CabiTiff> {
    anchor_bridge();
    if tif.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees exclusive mutable access to live `CabiTiff` pointer.
    Some(unsafe { &mut *tif.cast::<CabiTiff>() })
}

pub(crate) fn tif_max_single_mem_alloc(tif: *mut Tiff) -> Option<u64> {
    // SAFETY: Internal helpers only call this while holding/dispatching on valid or null `tif`.
    let handle = unsafe { borrow_tif(tif) }?;
    Some(handle.open_opts.max_single_mem_alloc)
}

pub(crate) fn tif_error_handler_parts(
    tif: *mut Tiff,
) -> (ThandleT, TiffErrorHandlerExtR, *mut c_void) {
    // SAFETY: Diagnostic dispatch reads handle metadata from valid or null `tif`.
    let Some(handle) = (unsafe { borrow_tif(tif) }) else {
        return (std::ptr::null_mut(), None, std::ptr::null_mut());
    };
    (
        handle.file.io().clientdata(),
        handle.open_opts.error_handler,
        handle.open_opts.error_user_data,
    )
}

pub(crate) fn tif_warning_handler_parts(
    tif: *mut Tiff,
) -> (ThandleT, TiffErrorHandlerExtR, *mut c_void) {
    // SAFETY: Diagnostic dispatch reads handle metadata from valid or null `tif`.
    let Some(handle) = (unsafe { borrow_tif(tif) }) else {
        return (std::ptr::null_mut(), None, std::ptr::null_mut());
    };
    (
        handle.file.io().clientdata(),
        handle.open_opts.warning_handler,
        handle.open_opts.warning_user_data,
    )
}

/// Converts raw `*const TiffField` back into `&CabiField`.
///
/// # Safety
///
/// `fld` must be null or point to a valid live `CabiField` owned by a `FieldCache` or static table.
pub(crate) unsafe fn borrow_field<'a>(fld: *const TiffField) -> Option<&'a CabiField> {
    if fld.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-null `fld` points to a live `CabiField`.
    Some(unsafe { &*fld.cast::<CabiField>() })
}

pub(crate) fn c_char_ptr_lossy(ptr: *const c_char) -> Option<String> {
    // SAFETY: Caller passes valid NUL-terminated string or null.
    unsafe { crate::io_adapter::cstr_to_string(ptr) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_bridge::raster::{FieldDomain, FieldRegistry, TagValue};

    #[test]
    fn field_cache_promotes_anonymous_entry_when_merged() {
        let mut cache = FieldCache::default();
        let mut named = FieldRegistry::libtiff_core()
            .find_field(256, None)
            .unwrap()
            .clone();
        named.tag = 65333;
        let anon = FieldInfo::anonymous(65333, named.data_type, FieldDomain::Main);
        let ptr1 = cache.get_or_insert(&anon);
        // SAFETY: `ptr1` points to valid `CabiField` owned by `cache`.
        assert!(unsafe { &*ptr1.cast::<CabiField>() }.is_anonymous);
        let ptr2 = cache.get_or_insert(&named);
        assert_eq!(ptr1, ptr2);
        // SAFETY: `ptr2` points to promoted `CabiField` owned by `cache`.
        assert!(!unsafe { &*ptr2.cast::<CabiField>() }.is_anonymous);
    }

    #[test]
    fn hot_tag_slot_lut_and_direct_strip_cache_guards() {
        assert_eq!(build_hot_tag_slot_lut(), HOT_TAG_SLOT);

        let dir = std::env::temp_dir().join("libtiff_cabi_handle_unit");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("ds_guards_{}.tif", std::process::id()));
        let _ = std::fs::remove_file(&path);

        // Minimal writable classic file exercises empty/missing-tag guards cleanly.
        {
            let f = crate::io_adapter::open_std_file_with_mode(&path, "w").unwrap();
            let io = crate::io_adapter::CabiIo::from_std_file(f, false);
            let mut tf = TiffFile::create(
                io,
                crate::core_bridge::raster::ContainerFormat::classic_le(),
                crate::core_bridge::raster::OpenOptions::default(),
            )
            .unwrap();
            let mut ds = DirectStripCache::default();
            // Write-mode early return & repeat probed early return.
            ds.ensure_populated(&tf, FieldDomain::Main, false, false, false, 0);
            assert!(ds.probed);
            ds.ensure_populated(&tf, FieldDomain::Main, false, false, false, 0);

            // Empty readable mmap directory -> n_strips == 0 early return.
            let _ = tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]));
            let _ = tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
            let _ = tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
            let _ = tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
            let _ = tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]));
            let _ = tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]));
            let _ = tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![1]));
            let _ = tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]));
            let _ = tf.write_scanline(&[1, 2, 3, 4], 0, 0);
            let _ = tf.write_scanline(&[5, 6, 7, 8], 1, 0);
            tf.close().unwrap();
        }

        // Helper writing raw classic-LE TIFF IFD bytes to disk and opening with mmap + custom OpenOptions.
        let open_raw_mapped =
            |name: &str,
             raw_entries: &[(u16, u16, u32, u32)],
             opts: crate::core_bridge::raster::OpenOptions| {
                let p_sub = dir.join(format!("ds_{name}_{}.tif", std::process::id()));
                let mut entries = raw_entries.to_vec();
                entries.sort_by_key(|e| e.0);
                let ifd_end = 8 + 2 + entries.len() * 12 + 4;
                let mut raw = Vec::with_capacity(ifd_end + 16);
                raw.extend_from_slice(b"II*\0");
                raw.extend_from_slice(&8u32.to_le_bytes());
                raw.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
                for (t, ty, cnt, val) in entries {
                    let actual_val = if t == 273 && cnt == 1 && val == u32::MAX {
                        u32::try_from(ifd_end).unwrap()
                    } else {
                        val
                    };
                    raw.extend_from_slice(&t.to_le_bytes());
                    raw.extend_from_slice(&ty.to_le_bytes());
                    raw.extend_from_slice(&cnt.to_le_bytes());
                    raw.extend_from_slice(&actual_val.to_le_bytes());
                }
                raw.extend_from_slice(&0u32.to_le_bytes());
                raw.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
                std::fs::write(&p_sub, &raw).unwrap();

                let f_r = crate::io_adapter::open_std_file_with_mode(&p_sub, "r").unwrap();
                let io_r = crate::io_adapter::CabiIo::from_std_file(f_r, true);
                let res = TiffFile::open_with_options(
                    io_r,
                    "r",
                    opts,
                    crate::core_bridge::raster::IfdReadOptions::default(),
                );
                let _ = std::fs::remove_file(&p_sub);
                res
            };

        let def_opts = || crate::core_bridge::raster::OpenOptions::default();

        // OJPEG comp=6 guard.
        {
            let tf = open_raw_mapped(
                "ojpeg",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 6),
                    (262, 3, 1, 1),
                    (273, 4, 1, u32::MAX),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                ],
                def_opts(),
            )
            .unwrap();
            let mut ds = DirectStripCache::default();
            ds.ensure_populated(&tf, FieldDomain::Main, false, false, false, 0);
            assert!(!ds.raw_ok);
        }
        // AllocTracker failure guard.
        {
            let tight = crate::core_bridge::raster::OpenOptions {
                max_single_mem_alloc: Some(65536),
                max_cumulated_mem_alloc: Some(8192),
                ..Default::default()
            };
            let tf = open_raw_mapped(
                "tight",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (273, 4, 1, u32::MAX),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                ],
                tight,
            )
            .unwrap();
            let _hold = tf
                .tracker()
                .try_alloc(tf.tracker().remaining_cumulated().unwrap())
                .unwrap();
            let mut ds = DirectStripCache::default();
            ds.ensure_populated(&tf, FieldDomain::Main, false, false, false, 0);
            assert!(!ds.raw_ok);
        }
        // Byte-swapped classic-BE with bps=16 -> is_byte_swapped() && bps > 8 -> none_ok=false.
        {
            let p_be = dir.join(format!("ds_be16_{}.tif", std::process::id()));
            let entries: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 2),
                (257, 4, 1, 1),
                (258, 3, 1, 16),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 130),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, 1, 4),
            ];
            let mut raw = Vec::new();
            raw.extend_from_slice(b"MM\0*");
            raw.extend_from_slice(&8u32.to_be_bytes());
            raw.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_be_bytes());
            for &(t, ty, cnt, val) in entries {
                raw.extend_from_slice(&t.to_be_bytes());
                raw.extend_from_slice(&ty.to_be_bytes());
                raw.extend_from_slice(&cnt.to_be_bytes());
                if ty == 3 && cnt == 1 {
                    raw.extend_from_slice(&u16::try_from(val).unwrap().to_be_bytes());
                    raw.extend_from_slice(&0u16.to_be_bytes());
                } else {
                    raw.extend_from_slice(&val.to_be_bytes());
                }
            }
            raw.extend_from_slice(&0u32.to_be_bytes());
            raw.resize(140, 0);
            std::fs::write(&p_be, &raw).unwrap();
            let f_r = crate::io_adapter::open_std_file_with_mode(&p_be, "r").unwrap();
            let io_r = crate::io_adapter::CabiIo::from_std_file(f_r, true);
            let tf = TiffFile::open_with_options(
                io_r,
                "r",
                def_opts(),
                crate::core_bridge::raster::IfdReadOptions::default(),
            )
            .unwrap();
            let _ = std::fs::remove_file(&p_be);
            let mut ds = DirectStripCache::default();
            ds.ensure_populated(&tf, FieldDomain::Main, false, false, false, 0);
            assert!(ds.raw_ok && !ds.none_ok);
        }
        // Predictor=2 -> raw_ok=true, none_ok=false.
        {
            let tf = open_raw_mapped(
                "pred2",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (273, 4, 1, u32::MAX),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                    (317, 3, 1, 2),
                ],
                def_opts(),
            )
            .unwrap();
            let mut ds = DirectStripCache::default();
            ds.ensure_populated(&tf, FieldDomain::Main, false, false, false, 0);
            assert!(ds.raw_ok && !ds.none_ok);
        }
        // Fresh writable file without IFD -> `number_of_strips()` Err -> raw_ok=false.
        {
            let p_sep4 = dir.join(format!("ds_sep4_{}.tif", std::process::id()));
            let tf_w = TiffFile::create(
                crate::io_adapter::CabiIo::from_std_file(
                    crate::io_adapter::open_std_file_with_mode(&p_sep4, "w").unwrap(),
                    false,
                ),
                crate::core_bridge::raster::ContainerFormat::classic_le(),
                def_opts(),
            )
            .unwrap();
            let mut ds = DirectStripCache::default();
            ds.ensure_populated(&tf_w, FieldDomain::Main, false, false, false, 0);
            assert!(!ds.raw_ok);
            let _ = std::fs::remove_file(&p_sep4);
        }

        // PackBits DirectStripCache guards: bc == 0, ratio bomb, OOB offset.
        {
            let pb_zero = open_raw_mapped(
                "pb_zero",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 32773),
                    (262, 3, 1, 1),
                    (273, 4, 1, 9000),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 0),
                ],
                def_opts(),
            )
            .unwrap();
            let mut ds = DirectStripCache::default();
            ds.ensure_populated(&pb_zero, FieldDomain::Main, false, false, false, 0);
            assert!(ds.raw_ok && !ds.all_raw_ok && !ds.packbits_ok);

            let pb_ratio = open_raw_mapped(
                "pb_ratio",
                &[
                    (256, 4, 1, 100),
                    (257, 4, 1, 10),
                    (258, 3, 1, 8),
                    (259, 3, 1, 32773),
                    (262, 3, 1, 1),
                    (273, 4, 1, u32::MAX),
                    (277, 3, 1, 1),
                    (278, 4, 1, 10),
                    (279, 4, 1, 4),
                ],
                crate::core_bridge::raster::OpenOptions {
                    max_compression_ratio: Some(2.0),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut ds_ratio = DirectStripCache::default();
            ds_ratio.ensure_populated(&pb_ratio, FieldDomain::Main, false, false, false, 0);
            assert!(ds_ratio.raw_ok && !ds_ratio.packbits_ok);

            let pb_oob = open_raw_mapped(
                "pb_oob",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 32773),
                    (262, 3, 1, 1),
                    (273, 4, 1, 9000),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 4),
                ],
                def_opts(),
            )
            .unwrap();
            let mut ds_oob = DirectStripCache::default();
            ds_oob.ensure_populated(&pb_oob, FieldDomain::Main, false, false, false, 0);
            assert!(ds_oob.raw_ok && !ds_oob.all_raw_ok && !ds_oob.packbits_ok);

            // Too tight `max_single_mem_alloc` -> strip_expected_bytes returns None -> !all_none_ok / !packbits_ok.
            let mut ds_cap = DirectStripCache::default();
            ds_cap.ensure_populated(&pb_ratio, FieldDomain::Main, false, false, false, 10);
            assert!(ds_cap.raw_ok && !ds_cap.packbits_ok);
        }

        // DirectTileCache guards: write-mode, repeat probed, non-tiled, OJPEG, tracker OOM, OOB/zero bc,
        // predictor=2, byte-swapped bps=16, PackBits, short bc, max_single_alloc cap, and valid classic tile.
        {
            let p_tw = dir.join(format!("dt_w_{}.tif", std::process::id()));
            {
                let tf_w = TiffFile::create(
                    crate::io_adapter::CabiIo::from_std_file(
                        crate::io_adapter::open_std_file_with_mode(&p_tw, "w").unwrap(),
                        false,
                    ),
                    crate::core_bridge::raster::ContainerFormat::classic_le(),
                    def_opts(),
                )
                .unwrap();
                let mut dt = DirectTileCache::default();
                dt.ensure_populated(&tf_w, FieldDomain::Main, false, false, false, 0);
                assert!(dt.probed && !dt.all_raw_ok);
                dt.ensure_populated(&tf_w, FieldDomain::Main, false, false, false, 0);
            }
            let _ = std::fs::remove_file(&p_tw);

            // Non-tiled mapped file -> !file.is_tiled().
            let non_tiled = open_raw_mapped(
                "dt_notile",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (273, 4, 1, u32::MAX),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                ],
                def_opts(),
            )
            .unwrap();
            let mut dt_nt = DirectTileCache::default();
            dt_nt.ensure_populated(&non_tiled, FieldDomain::Main, false, false, false, 0);
            assert!(!dt_nt.all_raw_ok);

            let open_raw_tile_mapped =
                |name: &str, big_endian: bool, raw_entries: &[(u16, u16, u32, u32)], opts| {
                    let p_sub = dir.join(format!("dt_{name}_{}.tif", std::process::id()));
                    let mut entries = raw_entries.to_vec();
                    entries.sort_by_key(|e| e.0);
                    let ifd_end = 8 + 2 + entries.len() * 12 + 4;
                    let mut raw = Vec::with_capacity(ifd_end + 32);
                    raw.extend_from_slice(if big_endian { b"MM\0*" } else { b"II*\0" });
                    raw.extend_from_slice(
                        &(if big_endian {
                            8u32.to_be_bytes()
                        } else {
                            8u32.to_le_bytes()
                        }),
                    );
                    let n = u16::try_from(entries.len()).unwrap();
                    raw.extend_from_slice(
                        &(if big_endian {
                            n.to_be_bytes()
                        } else {
                            n.to_le_bytes()
                        }),
                    );
                    for (t, ty, cnt, val) in entries {
                        let actual_val = if t == 324 && cnt == 1 && val == u32::MAX {
                            u32::try_from(ifd_end).unwrap()
                        } else {
                            val
                        };
                        if big_endian {
                            raw.extend_from_slice(&t.to_be_bytes());
                            raw.extend_from_slice(&ty.to_be_bytes());
                            raw.extend_from_slice(&cnt.to_be_bytes());
                            if ty == 3 && cnt == 1 {
                                raw.extend_from_slice(
                                    &u16::try_from(actual_val).unwrap().to_be_bytes(),
                                );
                                raw.extend_from_slice(&0u16.to_be_bytes());
                            } else {
                                raw.extend_from_slice(&actual_val.to_be_bytes());
                            }
                        } else {
                            raw.extend_from_slice(&t.to_le_bytes());
                            raw.extend_from_slice(&ty.to_le_bytes());
                            raw.extend_from_slice(&cnt.to_le_bytes());
                            raw.extend_from_slice(&actual_val.to_le_bytes());
                        }
                    }
                    raw.extend_from_slice(&0u32.to_le_bytes());
                    raw.resize(ifd_end + 32, 0);
                    std::fs::write(&p_sub, &raw).unwrap();
                    let f_r = crate::io_adapter::open_std_file_with_mode(&p_sub, "r").unwrap();
                    let io_r = crate::io_adapter::CabiIo::from_std_file(f_r, true);
                    let tf = TiffFile::open_with_options(
                        io_r,
                        "r",
                        opts,
                        crate::core_bridge::raster::IfdReadOptions::default(),
                    )
                    .unwrap();
                    let _ = std::fs::remove_file(&p_sub);
                    tf
                };

            let t_ojpeg = open_raw_tile_mapped(
                "ojpeg",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 6),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt = DirectTileCache::default();
            dt.ensure_populated(&t_ojpeg, FieldDomain::Main, false, false, false, 0);
            assert!(!dt.all_raw_ok);

            let t_bc0 = open_raw_tile_mapped(
                "bc0",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 0),
                ],
                def_opts(),
            );
            let mut dt0 = DirectTileCache::default();
            dt0.ensure_populated(&t_bc0, FieldDomain::Main, false, false, false, 0);
            assert!(!dt0.all_raw_ok);

            let t_short = open_raw_tile_mapped(
                "short",
                false,
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 4),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 4),
                    (323, 4, 1, 4),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 8),
                ],
                def_opts(),
            );
            let mut dt_s = DirectTileCache::default();
            dt_s.ensure_populated(&t_short, FieldDomain::Main, false, false, false, 0);
            assert!(dt_s.all_raw_ok && !dt_s.all_none_ok);

            let t_be16 = open_raw_tile_mapped(
                "be16",
                true,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 16),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 8),
                ],
                def_opts(),
            );
            let mut dt_be = DirectTileCache::default();
            dt_be.ensure_populated(&t_be16, FieldDomain::Main, false, false, false, 0);
            assert!(dt_be.all_raw_ok && !dt_be.all_none_ok);

            let t_pb = open_raw_tile_mapped(
                "pb",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 32773),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt_pb = DirectTileCache::default();
            dt_pb.ensure_populated(&t_pb, FieldDomain::Main, false, false, false, 0);
            assert!(dt_pb.all_raw_ok && !dt_pb.all_none_ok);

            let t_ok = open_raw_tile_mapped(
                "ok",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt_cap = DirectTileCache::default();
            dt_cap.ensure_populated(&t_ok, FieldDomain::Main, false, false, false, 2);
            assert!(dt_cap.all_raw_ok && !dt_cap.all_none_ok);

            let mut dt_ok = DirectTileCache::default();
            dt_ok.ensure_populated(&t_ok, FieldDomain::Main, false, false, false, 0);
            assert!(dt_ok.all_raw_ok && dt_ok.all_none_ok && dt_ok.tile_size == 4);

            // Tracker budget failures on raw_spans and none_offsets allocations.
            let tight_t = crate::core_bridge::raster::OpenOptions {
                max_single_mem_alloc: Some(65536),
                max_cumulated_mem_alloc: Some(8192),
                ..Default::default()
            };
            let t_tight = open_raw_tile_mapped(
                "tight",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                tight_t,
            );
            let hold = t_tight
                .tracker()
                .try_alloc(t_tight.tracker().remaining_cumulated().unwrap())
                .unwrap();
            let mut dt_tr1 = DirectTileCache::default();
            dt_tr1.ensure_populated(&t_tight, FieldDomain::Main, false, false, false, 0);
            assert!(!dt_tr1.all_raw_ok);
            drop(hold);
            let _hold2 = t_tight
                .tracker()
                .try_alloc(t_tight.tracker().remaining_cumulated().unwrap() - 16)
                .unwrap();
            let mut dt_tr2 = DirectTileCache::default();
            dt_tr2.ensure_populated(&t_tight, FieldDomain::Main, false, false, false, 0);
            assert!(dt_tr2.all_raw_ok && !dt_tr2.all_none_ok);

            // Predictor=2 on tiled file -> covers explicit PREDICTOR tag branch (`883`).
            let t_pred2 = open_raw_tile_mapped(
                "pred2",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (317, 3, 1, 2),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt_p2 = DirectTileCache::default();
            dt_p2.ensure_populated(&t_pred2, FieldDomain::Main, false, false, false, 0);
            assert!(dt_p2.all_raw_ok && !dt_p2.all_none_ok);

            // `bps=0` tiled -> `tile_size()` Err (`912`).
            let t_bps0 = open_raw_tile_mapped(
                "bps0",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 0),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt_b0 = DirectTileCache::default();
            dt_b0.ensure_populated(&t_bps0, FieldDomain::Main, false, false, false, 0);
            assert!(dt_b0.all_raw_ok && !dt_b0.all_none_ok);

            // Missing second tile bytecount (`325` len=1 for 2 tiles) -> `off_err || bc_err` (`860-861`).
            let t_nooff = open_raw_tile_mapped(
                "nooff",
                false,
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt_no = DirectTileCache::default();
            dt_no.ensure_populated(&t_nooff, FieldDomain::Main, false, false, false, 0);
            assert!(!dt_no.all_raw_ok);

            // Additional DirectStripCache early guards: missing Photometric (`624`), `bps=0` (`648`),
            // `PlanarConfig=2` strip count mismatch (`659`), and `bytecounts < expected` (`696-697`).
            let ds_nopho = open_raw_mapped(
                "ds_nopho",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (273, 4, 1, u32::MAX),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                ],
                def_opts(),
            )
            .unwrap();
            let mut d_np = DirectStripCache::default();
            d_np.ensure_populated(&ds_nopho, FieldDomain::Main, false, false, false, 0);
            assert!(d_np.raw_ok && !d_np.none_ok);

            let ds_pl2 = open_raw_mapped(
                "ds_pl2",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 2),
                    (273, 4, 1, u32::MAX),
                    (277, 3, 1, 3),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                    (284, 3, 1, 2),
                ],
                def_opts(),
            )
            .unwrap();
            let mut d_pl = DirectStripCache::default();
            d_pl.ensure_populated(&ds_pl2, FieldDomain::Main, false, false, false, 0);
            assert!(!d_pl.raw_ok);

            let off_2s = u32::try_from(8 + 2 + 9 * 12 + 4).unwrap();
            let ds_short = open_raw_mapped(
                "ds_short",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (273, 3, 2, off_2s | (off_2s << 16)),
                    (277, 3, 1, 1),
                    (278, 4, 1, 1),
                    (279, 3, 2, 4u32 | (2u32 << 16)),
                ],
                def_opts(),
            )
            .unwrap();
            let mut d_sh = DirectStripCache::default();
            d_sh.ensure_populated(&ds_short, FieldDomain::Main, false, false, false, 0);
            assert!(d_sh.raw_ok && d_sh.none_ok && !d_sh.all_none_ok);

            // Empty/write handle (`number_of_strips` / `number_of_tiles` Err -> lines 504, 831)
            // and `strips_per_plane != n_strips` mismatch (line 659) + `n_strips/n_tiles > MAX` (507, 834).
            let f_w = crate::io_adapter::open_std_file_with_mode(&path, "w").unwrap();
            let tf_w = TiffFile::create(
                CabiIo::from_std_file(f_w, true),
                crate::core_bridge::raster::ContainerFormat::classic_le(),
                def_opts(),
            )
            .unwrap();
            let mut d_empty = DirectStripCache::default();
            d_empty.ensure_populated(&tf_w, FieldDomain::Main, false, false, false, 0);
            assert!(!d_empty.raw_ok);
            let mut dt_empty = DirectTileCache::default();
            dt_empty.ensure_populated(&tf_w, FieldDomain::Main, false, false, false, 0);
            assert!(!dt_empty.all_raw_ok);
            drop(tf_w);

            let open_many_mapped = |name: &str, tiled: bool| {
                let n = MAX_DIRECT_STRIPS + 1;
                let off_arr_off =
                    u32::try_from(8 + 2 + if tiled { 10 } else { 9 } * 12 + 4).unwrap();
                let bc_arr_off = off_arr_off + n * 4;
                let pay_off = bc_arr_off + n * 4;
                let entries: Vec<(u16, u16, u32, u32)> = if tiled {
                    vec![
                        (256, 4, 1, 16),
                        (257, 4, 1, 16 * n),
                        (258, 3, 1, 8),
                        (259, 3, 1, 1),
                        (262, 3, 1, 1),
                        (277, 3, 1, 1),
                        (322, 4, 1, 16),
                        (323, 4, 1, 16),
                        (324, 4, n, off_arr_off),
                        (325, 4, n, bc_arr_off),
                    ]
                } else {
                    vec![
                        (256, 4, 1, 1),
                        (257, 4, 1, n),
                        (258, 3, 1, 8),
                        (259, 3, 1, 1),
                        (262, 3, 1, 1),
                        (273, 4, n, off_arr_off),
                        (277, 3, 1, 1),
                        (278, 4, 1, 1),
                        (279, 4, n, bc_arr_off),
                    ]
                };
                let mut raw = Vec::with_capacity(pay_off as usize + 256);
                raw.extend_from_slice(b"II*\0");
                raw.extend_from_slice(&8u32.to_le_bytes());
                raw.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
                for (t, ty, cnt, val) in entries {
                    raw.extend_from_slice(&t.to_le_bytes());
                    raw.extend_from_slice(&ty.to_le_bytes());
                    raw.extend_from_slice(&cnt.to_le_bytes());
                    raw.extend_from_slice(&val.to_le_bytes());
                }
                raw.extend_from_slice(&0u32.to_le_bytes());
                for _ in 0..n {
                    raw.extend_from_slice(&pay_off.to_le_bytes());
                }
                let bc_val: u32 = if tiled { 256 } else { 1 };
                for _ in 0..n {
                    raw.extend_from_slice(&bc_val.to_le_bytes());
                }
                raw.resize(pay_off as usize + 256, 0);
                let p_many =
                    std::env::temp_dir().join(format!("{name}_{}.tif", std::process::id()));
                std::fs::write(&p_many, &raw).unwrap();
                let fm = crate::io_adapter::open_std_file_with_mode(&p_many, "r").unwrap();
                let io = CabiIo::from_std_file(fm, true);
                let tf_many = TiffFile::open_with_options(
                    io,
                    "r",
                    def_opts(),
                    crate::core_bridge::raster::IfdReadOptions::default(),
                );
                let _ = std::fs::remove_file(&p_many);
                tf_many
            };

            let ds_many = open_many_mapped("ds_many", false).unwrap();
            let mut d_many = DirectStripCache::default();
            d_many.ensure_populated(&ds_many, FieldDomain::Main, false, false, false, 0);
            assert!(!d_many.raw_ok);

            let dt_many = open_many_mapped("dt_many", true).unwrap();
            let mut dt_m = DirectTileCache::default();
            dt_m.ensure_populated(&dt_many, FieldDomain::Main, false, false, false, 0);
            assert!(!dt_m.all_raw_ok);

            assert!(strip_expected_bytes(0, 1, 2, 2, usize::MAX, usize::MAX).is_none());
            let ds_oob = open_raw_mapped(
                "ds_oob",
                &[
                    (256, 4, 1, 4),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (273, 4, 1, 0x7FFF_FFFF),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 8),
                ],
                def_opts(),
            )
            .unwrap();
            let mut d_oob = DirectStripCache::default();
            d_oob.ensure_populated(&ds_oob, FieldDomain::Main, false, false, false, 0);
            assert!(d_oob.raw_ok && d_oob.none_ok && !d_oob.all_none_ok);

            let dt_oob = open_raw_tile_mapped(
                "dtoob",
                false,
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 1),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, 0x7FFF_FFFF),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt_o = DirectTileCache::default();
            dt_o.ensure_populated(&dt_oob, FieldDomain::Main, false, false, false, 0);
            assert!(!dt_o.all_raw_ok);

            let dt_tsz = open_raw_tile_mapped(
                "dttsz",
                false,
                &[
                    (256, 4, 1, 0x7FFF_FFF0),
                    (257, 4, 1, 0x7FFF_FFF0),
                    (258, 3, 1, 32),
                    (259, 3, 1, 1),
                    (262, 3, 1, 1),
                    (277, 3, 1, 4),
                    (322, 4, 1, 0x7FFF_FFF0),
                    (323, 4, 1, 0x7FFF_FFF0),
                    (324, 4, 1, u32::MAX),
                    (325, 4, 1, 4),
                ],
                def_opts(),
            );
            let mut dt_tz = DirectTileCache::default();
            dt_tz.ensure_populated(&dt_tsz, FieldDomain::Main, false, false, false, 0);
            assert!(dt_tz.all_raw_ok && !dt_tz.all_none_ok);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cached_array_methods_cover_all_variants() {
        let cases: [(CachedArray, u8); 10] = [
            (CachedArray::U8(vec![1]), 0),
            (CachedArray::I8(vec![1]), 1),
            (CachedArray::U16(vec![1]), 2),
            (CachedArray::I16(vec![1]), 3),
            (CachedArray::U32(vec![1]), 4),
            (CachedArray::I32(vec![1]), 5),
            (CachedArray::U64(vec![1]), 6),
            (CachedArray::I64(vec![1]), 7),
            (CachedArray::F32(vec![1.0]), 8),
            (CachedArray::F64(vec![1.0]), 9),
        ];
        for (arr, expected_kind) in cases {
            assert_eq!(arr.kind(), expected_kind);
            assert_eq!(arr.len(), 1);
            assert!(!arr.as_void_ptr().is_null());
        }
    }
}
