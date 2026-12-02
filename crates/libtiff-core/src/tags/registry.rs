// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Dynamic tag field registry supporting `merge_field_info`, `TagExtender` hooks,
//! domain-scoped lookups (`Main`, `Exif`, `Gps`, `Interop`, `Codec`), and automatic
//! anonymous tag registration (`is_anonymous`).

use std::sync::{Arc, Mutex, OnceLock};

use crate::tags::catalog::{
    ALL_CODEC_TAG_SCHEMES, DGIWG_FIELDS, DNG_EXTENDED_FIELDS, EXIF_FIELDS, GDAL_FIELDS,
    GEOTIFF_FIELDS, GPS_FIELDS, INTEROP_FIELDS, MAIN_FIELDS, PSEUDO_FIELDS,
    TIFF_EP_EXTENDED_FIELDS, codec_fields,
};
use crate::tags::types::{FieldDomain, FieldInfo, Result, TiffDataType, TiffError};

/// Callback type for `TagExtender` hooks invoked to register custom TIFF tags on a [`FieldRegistry`].
pub type TagExtenderCallback = Arc<dyn Fn(&mut FieldRegistry) + Send + Sync>;

static GLOBAL_TAG_EXTENDER: OnceLock<Mutex<Option<TagExtenderCallback>>> = OnceLock::new();
static SHARED_CORE_CATALOG: OnceLock<Arc<FieldCatalog>> = OnceLock::new();
static SHARED_FULL_CATALOG: OnceLock<Arc<FieldCatalog>> = OnceLock::new();
static SHARED_FULL_REGISTRY: OnceLock<Arc<FieldRegistry>> = OnceLock::new();

#[derive(Debug)]
struct FieldCatalog {
    fields: Vec<FieldInfo>,
    tag_index: Vec<(u32, usize)>,
    custom_tag_list: Vec<u32>,
    custom_tag_sorted: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
enum SlotRef {
    Base(usize),
    Delta(usize),
}

fn global_extender_cell() -> &'static Mutex<Option<TagExtenderCallback>> {
    GLOBAL_TAG_EXTENDER.get_or_init(|| Mutex::new(None))
}

/// Installs a global `TagExtender` hook mirroring C `TIFFSetTagExtender`, returning the previous hook.
///
/// Callers implementing chained extenders (e.g., `XTIFFInitialize`) should invoke the returned
/// previous callback inside their own callback before merging additional tags.
pub fn set_global_tag_extender(
    extender: Option<TagExtenderCallback>,
) -> Option<TagExtenderCallback> {
    let mut guard = global_extender_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    core::mem::replace(&mut *guard, extender)
}

/// Returns a clone of the currently installed global `TagExtender` callback, if any.
#[must_use]
pub fn global_tag_extender() -> Option<TagExtenderCallback> {
    global_extender_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Composable, instance-local `TagExtender` hook chain for lock-free per-handle extension.
#[derive(Clone, Default)]
pub struct TagExtenderChain {
    hooks: Vec<TagExtenderCallback>,
}

impl TagExtenderChain {
    /// Creates an empty [`TagExtenderChain`].
    #[must_use]
    pub const fn new() -> Self {
        Self { hooks: Vec::new() }
    }

    /// Appends a [`TagExtenderCallback`] to the chain.
    pub fn push(&mut self, hook: TagExtenderCallback) {
        self.hooks.push(hook);
    }

    /// Returns the number of hooks in the chain.
    #[must_use]
    pub fn len(&self) -> usize {
        self.hooks.len()
    }

    /// Returns `true` if no hooks are registered in this chain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    /// Runs every hook in registration order against `registry`.
    pub fn apply(&self, registry: &mut FieldRegistry) {
        for hook in &self.hooks {
            hook(registry);
        }
    }
}

/// Per-file / per-context registry of known, merged, and anonymous TIFF tag descriptors.
#[derive(Debug)]
pub struct FieldRegistry {
    base: Arc<FieldCatalog>,
    delta_fields: Vec<FieldInfo>,
    delta_is_override: Vec<bool>,
    overridden_base: Vec<(usize, usize)>,
    delta_index: Vec<(u32, usize)>,
    extra_custom_tags: Vec<u32>,
    extra_custom_sorted: Vec<u32>,
    all_fields_cache: OnceLock<Vec<FieldInfo>>,
}

impl Clone for FieldRegistry {
    fn clone(&self) -> Self {
        Self {
            base: Arc::clone(&self.base),
            delta_fields: self.delta_fields.clone(),
            delta_is_override: self.delta_is_override.clone(),
            overridden_base: self.overridden_base.clone(),
            delta_index: self.delta_index.clone(),
            extra_custom_tags: self.extra_custom_tags.clone(),
            extra_custom_sorted: self.extra_custom_sorted.clone(),
            all_fields_cache: OnceLock::new(),
        }
    }
}

fn build_tag_index(fields: &[FieldInfo]) -> Vec<(u32, usize)> {
    let mut index: Vec<(u32, usize)> = fields
        .iter()
        .enumerate()
        .map(|(pos, f)| (f.tag, pos))
        .collect();
    index.sort_unstable();
    index
}

fn field_semantically_eq(a: &FieldInfo, b: &FieldInfo) -> bool {
    let same_group = a.group == b.group
        || matches!(
            (a.group, b.group),
            (
                crate::tags::types::CatalogGroup::Codec(_),
                crate::tags::types::CatalogGroup::Codec(_)
            )
        );
    same_group
        && a.tag == b.tag
        && a.name() == b.name()
        && a.data_type == b.data_type
        && a.read_count == b.read_count
        && a.write_count == b.write_count
        && a.pass_count == b.pass_count
        && a.setget_type == b.setget_type
        && a.ok_to_change == b.ok_to_change
        && a.bit_pos == b.bit_pos
        && a.domain == b.domain
        && a.is_anonymous == b.is_anonymous
}

fn should_record_custom_tag(incoming: &FieldInfo) -> bool {
    incoming.tag <= 65535
        && (incoming.is_anonymous
            || matches!(
                incoming.group,
                crate::tags::types::CatalogGroup::UserMerged
                    | crate::tags::types::CatalogGroup::GeoTiff
                    | crate::tags::types::CatalogGroup::Gdal
                    | crate::tags::types::CatalogGroup::Dgiwg
            ))
}

fn shared_core_catalog() -> Arc<FieldCatalog> {
    Arc::clone(SHARED_CORE_CATALOG.get_or_init(|| {
        let cap = MAIN_FIELDS.len()
            + EXIF_FIELDS.len()
            + GPS_FIELDS.len()
            + INTEROP_FIELDS.len()
            + PSEUDO_FIELDS.len();
        let mut fields = Vec::with_capacity(cap);
        fields.extend_from_slice(MAIN_FIELDS);
        fields.extend_from_slice(EXIF_FIELDS);
        fields.extend_from_slice(GPS_FIELDS);
        fields.extend_from_slice(INTEROP_FIELDS);
        fields.extend_from_slice(PSEUDO_FIELDS);
        let tag_index = build_tag_index(&fields);
        Arc::new(FieldCatalog {
            fields,
            tag_index,
            custom_tag_list: Vec::new(),
            custom_tag_sorted: Vec::new(),
        })
    }))
}

fn shared_full_catalog() -> Arc<FieldCatalog> {
    Arc::clone(SHARED_FULL_CATALOG.get_or_init(|| {
        let mut reg = FieldRegistry::from_catalog(shared_core_catalog());
        reg.merge_dng_extended_fields();
        reg.merge_tiff_ep_fields();
        reg.merge_gdal_fields();
        reg.merge_dgiwg_fields();
        reg.merge_geotiff_fields();
        for scheme in ALL_CODEC_TAG_SCHEMES {
            reg.merge_codec_fields(scheme);
        }
        let mut fields = Vec::with_capacity(reg.base.fields.len() + reg.delta_fields.len());
        for base_pos in 0..reg.base.fields.len() {
            fields.push(reg.resolve_base(base_pos).clone());
        }
        for (dpos, f) in reg.delta_fields.iter().enumerate() {
            if !reg.delta_is_override[dpos] {
                fields.push(f.clone());
            }
        }
        let tag_index = build_tag_index(&fields);
        Arc::new(FieldCatalog {
            fields,
            tag_index,
            custom_tag_list: reg.extra_custom_tags,
            custom_tag_sorted: reg.extra_custom_sorted,
        })
    }))
}

impl Default for FieldRegistry {
    fn default() -> Self {
        Self::full()
    }
}

fn is_known_static_full_catalog_slice(fields: &[FieldInfo]) -> bool {
    let ptr = fields.as_ptr();
    let len = fields.len();
    (core::ptr::eq(ptr, GEOTIFF_FIELDS.as_ptr()) && len == GEOTIFF_FIELDS.len())
        || (core::ptr::eq(ptr, GDAL_FIELDS.as_ptr()) && len == GDAL_FIELDS.len())
        || (core::ptr::eq(ptr, DGIWG_FIELDS.as_ptr()) && len == DGIWG_FIELDS.len())
        || (core::ptr::eq(ptr, DNG_EXTENDED_FIELDS.as_ptr()) && len == DNG_EXTENDED_FIELDS.len())
        || (core::ptr::eq(ptr, TIFF_EP_EXTENDED_FIELDS.as_ptr())
            && len == TIFF_EP_EXTENDED_FIELDS.len())
}

impl FieldRegistry {
    fn from_catalog(base: Arc<FieldCatalog>) -> Self {
        Self {
            base,
            delta_fields: Vec::new(),
            delta_is_override: Vec::new(),
            overridden_base: Vec::new(),
            delta_index: Vec::new(),
            extra_custom_tags: Vec::new(),
            extra_custom_sorted: Vec::new(),
            all_fields_cache: OnceLock::new(),
        }
    }

    /// Returns a process-wide cached immutable [`FieldRegistry::full()`] inside an [`Arc`].
    #[must_use]
    pub fn shared_full() -> Arc<Self> {
        Arc::clone(SHARED_FULL_REGISTRY.get_or_init(|| Arc::new(Self::full())))
    }

    /// Constructs a registry containing exact `LibTIFF` 4.7.2 core tables
    /// (`MAIN_FIELDS`, `EXIF_FIELDS`, `GPS_FIELDS`, `INTEROP_FIELDS`, and global `PSEUDO_FIELDS`),
    /// without pre-merging codec, `GeoTIFF`, `GDAL`, `DGIWG`, or `DNG` 1.2-1.7 extensions.
    #[must_use]
    pub fn libtiff_core() -> Self {
        Self::from_catalog(shared_core_catalog())
    }

    /// Constructs a complete registry pre-loaded with all baseline, extended,
    /// `TIFF/EP`, `TIFF/FX`, Adobe Tech Note 1-4, `EXIF`, `GPS`, `Interop`, `DNG` 1.0-1.7,
    /// `GDAL`, `DGIWG`, `GeoTIFF`, and all 21 codec tag catalogs.
    #[must_use]
    pub fn full() -> Self {
        Self::from_catalog(shared_full_catalog())
    }

    /// Returns `true` when custom field registrations have overridden any built-in base field.
    #[inline]
    #[must_use]
    pub fn has_overrides(&self) -> bool {
        !self.overridden_base.is_empty()
    }

    #[inline]
    fn resolve_base_slot(&self, base_pos: usize) -> SlotRef {
        if self.overridden_base.is_empty() {
            return SlotRef::Base(base_pos);
        }
        match self
            .overridden_base
            .binary_search_by_key(&base_pos, |&(bp, _)| bp)
        {
            Ok(i) => SlotRef::Delta(self.overridden_base[i].1),
            Err(_) => SlotRef::Base(base_pos),
        }
    }

    #[inline]
    fn resolve_base(&self, base_pos: usize) -> &FieldInfo {
        match self.resolve_base_slot(base_pos) {
            SlotRef::Base(pos) => &self.base.fields[pos],
            SlotRef::Delta(dpos) => &self.delta_fields[dpos],
        }
    }

    #[inline]
    fn slot_info(&self, slot: SlotRef) -> &FieldInfo {
        match slot {
            SlotRef::Base(pos) => &self.base.fields[pos],
            SlotRef::Delta(dpos) => &self.delta_fields[dpos],
        }
    }

    /// Applies the currently installed global `TagExtender` (if any) to this registry.
    pub fn apply_global_extender(&mut self) {
        if let Some(ext) = global_tag_extender() {
            ext(self);
        }
    }

    /// Returns `true` if every descriptor in `fields` is already present with matching definition.
    #[must_use]
    pub fn has_all_fields(&self, fields: &[FieldInfo]) -> bool {
        if fields.is_empty() {
            return true;
        }
        if self.overridden_base.is_empty()
            && let Some(full_cat) = SHARED_FULL_CATALOG.get()
            && Arc::ptr_eq(&self.base, full_cat)
            && is_known_static_full_catalog_slice(fields)
        {
            return true;
        }
        let base_min = self.base.tag_index.first().map_or(u32::MAX, |&(t, _)| t);
        let base_max = self.base.tag_index.last().map_or(0, |&(t, _)| t);
        let has_delta = !self.delta_index.is_empty();
        fields.iter().all(|incoming| {
            let matches_incoming = |existing: &FieldInfo| {
                domains_share_namespace(existing.domain, incoming.domain)
                    && !existing.is_anonymous
                    && (existing.data_type == incoming.data_type
                        || incoming.data_type == TiffDataType::NoType)
                    && field_semantically_eq(existing, incoming)
            };
            if incoming.tag >= base_min && incoming.tag <= base_max {
                let base_start = self
                    .base
                    .tag_index
                    .partition_point(|&(t, _)| t < incoming.tag);
                if self.base.tag_index[base_start..]
                    .iter()
                    .take_while(|&&(t, _)| t == incoming.tag)
                    .any(|&(_, base_pos)| matches_incoming(self.resolve_base(base_pos)))
                {
                    return true;
                }
            }
            if has_delta {
                let delta_start = self.delta_index.partition_point(|&(t, _)| t < incoming.tag);
                return self.delta_index[delta_start..]
                    .iter()
                    .take_while(|&&(t, _)| t == incoming.tag)
                    .any(|&(_, dpos)| matches_incoming(&self.delta_fields[dpos]));
            }
            false
        })
    }

    /// Merges `fields` into the registry (`TIFFMergeFieldInfo`), replacing any existing
    /// anonymous entry or matching `(domain, tag, data_type)` entry and returning the number
    /// of entries inserted or updated.
    pub fn merge_field_info(&mut self, fields: &[FieldInfo]) -> usize {
        if fields.is_empty() {
            return 0;
        }
        if self.has_all_fields(fields) {
            return fields.len();
        }
        let mut merged = 0usize;
        let mut index_dirty = false;
        let mut cache_dirty = false;
        let mut reserved = false;
        let old_delta_index_len = self.delta_index.len();

        for incoming in fields {
            let matches_merge_target = |existing: &FieldInfo| {
                domains_share_namespace(existing.domain, incoming.domain)
                    && (existing.is_anonymous
                        || existing.data_type == incoming.data_type
                        || incoming.data_type == TiffDataType::NoType)
            };

            let base_start = self
                .base
                .tag_index
                .partition_point(|&(t, _)| t < incoming.tag);
            let mut existing_slot = self.base.tag_index[base_start..]
                .iter()
                .take_while(|&&(t, _)| t == incoming.tag)
                .map(|&(_, base_pos)| self.resolve_base_slot(base_pos))
                .find(|&slot| matches_merge_target(self.slot_info(slot)));

            if existing_slot.is_none() && old_delta_index_len > 0 {
                let existing_delta_idx = &self.delta_index[..old_delta_index_len];
                let delta_start = existing_delta_idx.partition_point(|&(t, _)| t < incoming.tag);
                existing_slot = existing_delta_idx[delta_start..]
                    .iter()
                    .take_while(|&&(t, _)| t == incoming.tag)
                    .map(|&(_, dpos)| SlotRef::Delta(dpos))
                    .find(|&slot| matches_merge_target(self.slot_info(slot)));
            }

            if existing_slot.is_none() && self.delta_index.len() > old_delta_index_len {
                existing_slot = self.delta_index[old_delta_index_len..]
                    .iter()
                    .filter(|&&(t, _)| t == incoming.tag)
                    .map(|&(_, dpos)| SlotRef::Delta(dpos))
                    .find(|&slot| matches_merge_target(self.slot_info(slot)));
            }

            let record_custom = should_record_custom_tag(incoming);
            match existing_slot {
                Some(SlotRef::Base(base_pos)) => {
                    if !field_semantically_eq(&self.base.fields[base_pos], incoming) {
                        let dpos = self.delta_fields.len();
                        self.delta_fields.push(incoming.clone());
                        self.delta_is_override.push(true);
                        let ins = self
                            .overridden_base
                            .partition_point(|&(bp, _)| bp < base_pos);
                        self.overridden_base.insert(ins, (base_pos, dpos));
                        cache_dirty = true;
                    }
                    if record_custom {
                        self.record_custom_tag(incoming.tag);
                    }
                }
                Some(SlotRef::Delta(dpos)) => {
                    if !field_semantically_eq(&self.delta_fields[dpos], incoming) {
                        self.delta_fields[dpos] = incoming.clone();
                        cache_dirty = true;
                    }
                    if record_custom {
                        self.record_custom_tag(incoming.tag);
                    }
                }
                None => {
                    if !reserved {
                        let remaining = fields.len() - merged;
                        self.delta_fields.reserve(remaining);
                        self.delta_is_override.reserve(remaining);
                        self.delta_index.reserve(remaining);
                        reserved = true;
                    }
                    let dpos = self.delta_fields.len();
                    self.delta_fields.push(incoming.clone());
                    self.delta_is_override.push(false);
                    self.delta_index.push((incoming.tag, dpos));
                    index_dirty = true;
                    cache_dirty = true;
                    if record_custom {
                        self.record_custom_tag(incoming.tag);
                    }
                }
            }
            merged += 1;
        }
        if index_dirty {
            self.delta_index.sort_unstable();
        }
        if cache_dirty {
            self.all_fields_cache = OnceLock::new();
        }
        merged
    }

    /// Merges codec-specific tags and pseudo-tags for compression `scheme`.
    pub fn merge_codec_fields(&mut self, scheme: u16) -> usize {
        self.merge_field_info(codec_fields(scheme))
    }

    /// Merges `GeoTIFF` 1.0/1.1 tags (`33550..=34737`) matching `XTIFFInitialize`.
    pub fn merge_geotiff_fields(&mut self) -> usize {
        self.merge_field_info(GEOTIFF_FIELDS)
    }

    /// Merges `GDAL` metadata tags (`42112`, `42113`, `50844`).
    pub fn merge_gdal_fields(&mut self) -> usize {
        self.merge_field_info(GDAL_FIELDS)
    }

    /// Merges `DGIWG` metadata tags (`50908`, `50909`).
    pub fn merge_dgiwg_fields(&mut self) -> usize {
        self.merge_field_info(DGIWG_FIELDS)
    }

    /// Merges extended `DNG` 1.2-1.7 tags.
    pub fn merge_dng_extended_fields(&mut self) -> usize {
        self.merge_field_info(DNG_EXTENDED_FIELDS)
    }

    /// Merges extended `TIFF/EP` / `PageMaker` tags.
    pub fn merge_tiff_ep_fields(&mut self) -> usize {
        self.merge_field_info(TIFF_EP_EXTENDED_FIELDS)
    }

    /// Looks up a field descriptor in the `Main` (+ `Codec`) namespace (`TIFFFindField`).
    ///
    /// Passing `Some(TiffDataType::NoType)` or `None` behaves like `TIFF_ANY`.
    #[must_use]
    pub fn find_field(&self, tag: u32, data_type: Option<TiffDataType>) -> Option<&FieldInfo> {
        self.find_field_in(FieldDomain::Main, tag, data_type)
    }

    /// Looks up a field descriptor in a specific [`FieldDomain`].
    ///
    /// Matches C `TIFFFindField`: when `data_type` is `Some(dt)` with `dt != NoType`, only an
    /// entry whose `data_type == dt` matches (`None` and `Some(NoType)` match any type).
    #[must_use]
    pub fn find_field_in(
        &self,
        domain: FieldDomain,
        tag: u32,
        data_type: Option<TiffDataType>,
    ) -> Option<&FieldInfo> {
        let want_dt = data_type.filter(|dt| *dt != TiffDataType::NoType);
        let matches_slot = |f: &FieldInfo| {
            domains_share_namespace(f.domain, domain)
                && match want_dt {
                    Some(dt) => f.data_type == dt,
                    None => true,
                }
        };
        let base_start = self.base.tag_index.partition_point(|&(t, _)| t < tag);
        for &(_, base_pos) in self.base.tag_index[base_start..]
            .iter()
            .take_while(|&&(t, _)| t == tag)
        {
            let f = self.resolve_base(base_pos);
            if matches_slot(f) {
                return Some(f);
            }
        }
        if !self.delta_index.is_empty() {
            let delta_start = self.delta_index.partition_point(|&(t, _)| t < tag);
            for &(_, dpos) in self.delta_index[delta_start..]
                .iter()
                .take_while(|&&(t, _)| t == tag)
            {
                let f = &self.delta_fields[dpos];
                if matches_slot(f) {
                    return Some(f);
                }
            }
        }
        None
    }

    /// Looks up a field descriptor in `domain`, preferring `preferred_dt` when present and
    /// falling back to the first domain-matching descriptor in a single index lookup.
    #[inline]
    #[must_use]
    pub fn find_field_in_preferred(
        &self,
        domain: FieldDomain,
        tag: u32,
        preferred_dt: TiffDataType,
    ) -> Option<&FieldInfo> {
        let want_pref = preferred_dt != TiffDataType::NoType;
        let mut fallback: Option<&FieldInfo> = None;
        let base_start = self.base.tag_index.partition_point(|&(t, _)| t < tag);
        for &(_, base_pos) in self.base.tag_index[base_start..]
            .iter()
            .take_while(|&&(t, _)| t == tag)
        {
            let f = self.resolve_base(base_pos);
            if domains_share_namespace(f.domain, domain) {
                if !want_pref || f.data_type == preferred_dt {
                    return Some(f);
                }
                if fallback.is_none() {
                    fallback = Some(f);
                }
            }
        }
        if !self.delta_index.is_empty() {
            let delta_start = self.delta_index.partition_point(|&(t, _)| t < tag);
            for &(_, dpos) in self.delta_index[delta_start..]
                .iter()
                .take_while(|&&(t, _)| t == tag)
            {
                let f = &self.delta_fields[dpos];
                if domains_share_namespace(f.domain, domain) {
                    if !want_pref || f.data_type == preferred_dt {
                        return Some(f);
                    }
                    if fallback.is_none() {
                        fallback = Some(f);
                    }
                }
            }
        }
        fallback
    }

    /// Looks up a field in `Main` (+ `Codec`) by tag ID (`TIFFFieldWithTag`),
    /// returning [`TiffError::InvalidTag`] when unknown.
    pub fn field_with_tag(&self, tag: u32) -> Result<&FieldInfo> {
        self.field_with_tag_in(FieldDomain::Main, tag)
    }

    /// Looks up a field in `domain` by tag ID, returning [`TiffError::InvalidTag`] when unknown.
    pub fn field_with_tag_in(&self, domain: FieldDomain, tag: u32) -> Result<&FieldInfo> {
        self.find_field_in(domain, tag, None)
            .ok_or(TiffError::InvalidTag(
                u16::try_from(tag).unwrap_or(u16::MAX),
            ))
    }

    /// Looks up a field in `Main` (+ `Codec`) by exact name (`TIFFFieldWithName`).
    pub fn field_with_name(&self, name: &str) -> Result<&FieldInfo> {
        self.field_with_name_in(FieldDomain::Main, name)
    }

    /// Looks up a field in `domain` by exact name (`TIFFFieldWithName`).
    pub fn field_with_name_in(&self, domain: FieldDomain, name: &str) -> Result<&FieldInfo> {
        if name.is_empty() {
            return Err(TiffError::InvalidParameter(
                "empty field name cannot match".into(),
            ));
        }
        (0..self.base.fields.len())
            .map(|pos| self.resolve_base(pos))
            .chain(
                self.delta_fields
                    .iter()
                    .enumerate()
                    .filter(|&(dpos, _)| !self.delta_is_override[dpos])
                    .map(|(_, f)| f),
            )
            .find(|f| domains_share_namespace(f.domain, domain) && f.name() == name)
            .ok_or_else(|| TiffError::InvalidParameter(format!("unknown TIFF field name `{name}`")))
    }

    fn find_anonymous_or_known_slot(
        &self,
        domain: FieldDomain,
        tag: u32,
        data_type: TiffDataType,
    ) -> Option<SlotRef> {
        let matches = |f: &FieldInfo| {
            domains_share_namespace(f.domain, domain)
                && (!f.is_anonymous || f.data_type == data_type)
        };
        let base_start = self.base.tag_index.partition_point(|&(t, _)| t < tag);
        if let Some(slot) = self.base.tag_index[base_start..]
            .iter()
            .take_while(|&&(t, _)| t == tag)
            .map(|&(_, base_pos)| self.resolve_base_slot(base_pos))
            .find(|&slot| matches(self.slot_info(slot)))
        {
            return Some(slot);
        }
        if !self.delta_index.is_empty() {
            let delta_start = self.delta_index.partition_point(|&(t, _)| t < tag);
            return self.delta_index[delta_start..]
                .iter()
                .take_while(|&&(t, _)| t == tag)
                .map(|&(_, dpos)| SlotRef::Delta(dpos))
                .find(|&slot| matches(self.slot_info(slot)));
        }
        None
    }

    /// Auto-registers an unknown on-disk tag as an anonymous [`FieldInfo`] (`TIFFFieldIsAnonymous`).
    ///
    /// If a non-anonymous definition already exists in `domain` for `tag`, returns that existing
    /// descriptor instead of overwriting it.
    pub fn register_anonymous(
        &mut self,
        domain: FieldDomain,
        tag: u32,
        data_type: TiffDataType,
    ) -> &FieldInfo {
        if let Some(slot) = self.find_anonymous_or_known_slot(domain, tag, data_type) {
            return match slot {
                SlotRef::Base(pos) => &self.base.fields[pos],
                SlotRef::Delta(dpos) => &self.delta_fields[dpos],
            };
        }
        let anon = FieldInfo::anonymous(tag, data_type, domain);
        let new_pos = self.delta_fields.len();
        self.delta_fields.push(anon);
        self.delta_is_override.push(false);
        let ins = self
            .delta_index
            .partition_point(|&(t, p)| (t, p) < (tag, new_pos));
        self.delta_index.insert(ins, (tag, new_pos));
        self.all_fields_cache = OnceLock::new();
        self.record_custom_tag(tag);
        &self.delta_fields[new_pos]
    }

    /// Returns the number of custom/anonymous tags recorded (`TIFFGetTagListCount`).
    #[must_use]
    pub fn tag_list_count(&self) -> usize {
        self.base.custom_tag_list.len() + self.extra_custom_tags.len()
    }

    /// Returns the `index`-th custom/anonymous tag ID (`TIFFGetTagListEntry`).
    #[must_use]
    pub fn tag_list_entry(&self, index: usize) -> Option<u32> {
        if index < self.base.custom_tag_list.len() {
            Some(self.base.custom_tag_list[index])
        } else {
            self.extra_custom_tags
                .get(index - self.base.custom_tag_list.len())
                .copied()
        }
    }

    /// Returns all registered field entries across all domains.
    #[must_use]
    pub fn all_fields(&self) -> &[FieldInfo] {
        if self.delta_fields.is_empty() {
            return &self.base.fields;
        }
        self.all_fields_cache.get_or_init(|| {
            let extra_count = self
                .delta_is_override
                .iter()
                .filter(|&&is_ovr| !is_ovr)
                .count();
            let mut out = Vec::with_capacity(self.base.fields.len() + extra_count);
            for base_pos in 0..self.base.fields.len() {
                out.push(self.resolve_base(base_pos).clone());
            }
            for (dpos, f) in self.delta_fields.iter().enumerate() {
                if !self.delta_is_override[dpos] {
                    out.push(f.clone());
                }
            }
            out
        })
    }

    /// Iterates over all fields matching `domain` (including `Codec` when `domain == Main`).
    pub fn fields_for_domain(&self, domain: FieldDomain) -> impl Iterator<Item = &FieldInfo> {
        self.all_fields()
            .iter()
            .filter(move |f| domains_share_namespace(f.domain, domain))
    }

    fn record_custom_tag(&mut self, tag: u32) {
        if self.base.custom_tag_sorted.binary_search(&tag).is_ok() {
            return;
        }
        if let Err(ins) = self.extra_custom_sorted.binary_search(&tag) {
            self.extra_custom_sorted.insert(ins, tag);
            self.extra_custom_tags.push(tag);
        }
    }
}

const fn domains_share_namespace(a: FieldDomain, b: FieldDomain) -> bool {
    matches!(
        (a, b),
        (
            FieldDomain::Main | FieldDomain::Codec,
            FieldDomain::Main | FieldDomain::Codec
        ) | (FieldDomain::Exif, FieldDomain::Exif)
            | (FieldDomain::Gps, FieldDomain::Gps)
            | (FieldDomain::Interop, FieldDomain::Interop)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tags::types::{FieldCount, SetGetType};

    #[test]
    fn test_core_vs_full_and_domain_lookups() {
        let core = FieldRegistry::libtiff_core();
        assert!(core.find_field(256, None).is_some());
        assert!(core.find_field(33550, None).is_none());
        assert!(core.find_field(317, None).is_none());
        assert!(core.find_field_in(FieldDomain::Exif, 33434, None).is_some());
        assert!(core.find_field_in(FieldDomain::Gps, 2, None).is_some());
        assert!(core.find_field_in(FieldDomain::Interop, 1, None).is_some());

        let full = FieldRegistry::default();
        assert!(full.find_field(33550, None).is_some());
        assert!(full.find_field(42112, None).is_some());
        assert!(full.find_field(50844, None).is_some());
        assert!(full.find_field(50908, None).is_some());
        assert!(full.find_field(50909, None).is_some());
        assert!(full.find_field(52525, None).is_some());
        assert!(full.find_field(317, None).is_some());
        assert!(full.find_field(347, None).is_some());
        assert!(full.find_field(50674, None).is_some());

        assert_eq!(full.field_with_tag(256).unwrap().name(), "ImageWidth");
        assert!(full.field_with_tag(65000).is_err());
        assert_eq!(full.field_with_name("ImageWidth").unwrap().tag, 256);
        assert!(full.field_with_name("").is_err());
        assert!(full.field_with_name("DoesNotExist").is_err());
        assert!(full.field_with_tag_in(FieldDomain::Exif, 33434).is_ok());
        assert!(
            full.field_with_name_in(FieldDomain::Gps, "Latitude")
                .is_ok()
        );
        assert!(!full.all_fields().is_empty());
        assert!(full.fields_for_domain(FieldDomain::Main).count() >= 152);
    }

    #[test]
    fn test_anonymous_and_merge_field_info() {
        let mut reg = FieldRegistry::libtiff_core();
        assert_eq!(reg.tag_list_count(), 0);
        assert_eq!(reg.tag_list_entry(0), None);

        {
            let anon = reg.register_anonymous(FieldDomain::Main, 65010, TiffDataType::Short);
            assert!(anon.is_anonymous);
            assert_eq!(anon.name(), "Tag 65010");
            assert_eq!(anon.data_type, TiffDataType::Short);
        }
        assert_eq!(reg.tag_list_count(), 1);
        assert_eq!(reg.tag_list_entry(0), Some(65010));

        // Re-registering same (domain, tag, dt) does not duplicate tag_list
        let _ = reg.register_anonymous(FieldDomain::Main, 65010, TiffDataType::Short);
        assert_eq!(reg.tag_list_count(), 1);

        // Registering known tag returns existing non-anonymous entry
        let known = reg.register_anonymous(FieldDomain::Main, 256, TiffDataType::Long);
        assert!(!known.is_anonymous);
        assert_eq!(known.name(), "ImageWidth");

        // Merging a custom definition over an anonymous tag promotes it to non-anonymous
        let custom = [FieldInfo::custom(
            65010,
            "CustomSensorGain",
            TiffDataType::Short,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint16,
            true,
        )];
        assert_eq!(reg.merge_field_info(&custom), 1);
        let upgraded = reg.field_with_tag(65010).unwrap();
        assert!(!upgraded.is_anonymous);
        assert_eq!(upgraded.name(), "CustomSensorGain");
        assert_eq!(reg.tag_list_count(), 1);

        // Merging distinct data type overload for the same tag preserves both
        let alt = [FieldInfo::custom(
            65010,
            "CustomSensorGainF32",
            TiffDataType::Float,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Float,
            true,
        )];
        assert_eq!(reg.merge_field_info(&alt), 1);
        assert_eq!(
            reg.find_field(65010, Some(TiffDataType::Float))
                .unwrap()
                .name(),
            "CustomSensorGainF32"
        );
        assert_eq!(
            reg.find_field(65010, Some(TiffDataType::Short))
                .unwrap()
                .name(),
            "CustomSensorGain"
        );
        assert_eq!(
            reg.find_field(65010, Some(TiffDataType::NoType))
                .unwrap()
                .name(),
            "CustomSensorGain"
        );

        // Merging wildcard NoType replaces matching entry
        let wildcard = [FieldInfo::custom(
            65010,
            "CustomSensorGainWild",
            TiffDataType::NoType,
            FieldCount::Variable,
            FieldCount::Variable,
            false,
            SetGetType::Double,
            true,
        )];
        assert_eq!(reg.merge_field_info(&wildcard), 1);
        assert_eq!(
            reg.field_with_tag(65010).unwrap().name(),
            "CustomSensorGainWild"
        );
    }

    #[test]
    fn test_tag_extender_chain_and_global_hook() {
        let mut chain = TagExtenderChain::new();
        assert!(chain.is_empty());
        assert_eq!(chain.len(), 0);
        chain.push(Arc::new(|r| {
            r.merge_geotiff_fields();
        }));
        chain.push(Arc::new(|r| {
            r.merge_gdal_fields();
        }));
        assert_eq!(chain.len(), 2);
        assert!(!chain.is_empty());

        let mut reg = FieldRegistry::libtiff_core();
        chain.apply(&mut reg);
        assert!(reg.find_field(33550, None).is_some());
        assert!(reg.find_field(42112, None).is_some());

        // Test global extender chaining while restoring previous hook cleanly
        let prev0 = set_global_tag_extender(Some(Arc::new(|r| {
            r.merge_dgiwg_fields();
        })));
        let prev1 = global_tag_extender();
        let prev2 = set_global_tag_extender(Some(Arc::new(move |r| {
            if let Some(ref p) = prev1 {
                p(r);
            }
            r.merge_field_info(&[FieldInfo::custom(
                65200,
                "ExtenderTag",
                TiffDataType::Long,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::Uint32,
                true,
            )]);
        })));
        assert!(prev2.is_some());

        let mut reg2 = FieldRegistry::libtiff_core();
        reg2.apply_global_extender();
        assert!(reg2.find_field(50908, None).is_some());
        assert!(reg2.find_field(65200, None).is_some());

        let _ = set_global_tag_extender(prev0);
        let mut reg3 = FieldRegistry::libtiff_core();
        reg3.apply_global_extender();
        assert!(reg3.find_field(65200, None).is_none());
    }

    #[test]
    fn test_merge_field_info_noop_and_append_sort() {
        let mut reg = FieldRegistry::libtiff_core();
        assert_eq!(reg.merge_field_info(&[]), 0);

        let same = [
            FieldInfo::custom(
                65010,
                "CustomA",
                TiffDataType::Short,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::C0Uint16,
                true,
            ),
            FieldInfo::custom(
                65005,
                "CustomB",
                TiffDataType::Long,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::C0Uint32,
                true,
            ),
        ];
        assert_eq!(reg.merge_field_info(&same), 2);
        // Re-merging identical descriptors avoids mutating existing slots.
        assert_eq!(reg.merge_field_info(&same), 2);
        assert_eq!(reg.find_field(65005, None).unwrap().name(), "CustomB");
        assert_eq!(reg.find_field(65010, None).unwrap().name(), "CustomA");

        // Cover duplicate custom tag within single merge_field_info slice (L192-199).
        let same_tag = [
            FieldInfo::custom(
                65020,
                "DupAnon",
                TiffDataType::Short,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::C0Uint16,
                false,
            ),
            FieldInfo::custom(
                65020,
                "DupNamed",
                TiffDataType::NoType,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::C0Uint16,
                false,
            ),
        ];
        let _ = reg.merge_field_info(&same_tag);
    }

    #[test]
    fn test_find_field_strict_data_type_match() {
        let reg = FieldRegistry::full();
        // Concrete mismatched types must return None (never fall back to another descriptor).
        assert!(reg.find_field(256, Some(TiffDataType::Short)).is_none());
        assert!(reg.find_field(256, Some(TiffDataType::Byte)).is_none());
        assert_eq!(
            reg.find_field(256, Some(TiffDataType::Long))
                .unwrap()
                .name(),
            "ImageWidth"
        );
        assert!(reg.find_field(305, Some(TiffDataType::Byte)).is_none());
        assert_eq!(
            reg.find_field(305, Some(TiffDataType::Ascii))
                .unwrap()
                .name(),
            "Software"
        );
        // Tag 340 (SMinSampleValue) is registered with NoType (TIFF_ANY); concrete dt -> None,
        // NoType / None -> wildcard match.
        assert!(reg.find_field(340, Some(TiffDataType::Double)).is_none());
        assert!(reg.find_field(340, Some(TiffDataType::Short)).is_none());
        assert_eq!(
            reg.find_field(340, Some(TiffDataType::NoType))
                .unwrap()
                .name(),
            "SMinSampleValue"
        );
        assert_eq!(reg.find_field(340, None).unwrap().name(), "SMinSampleValue");
    }

    #[test]
    fn test_has_all_fields_clone_delta_and_cache_invalidation() {
        let mut core = FieldRegistry::libtiff_core();
        assert!(core.has_all_fields(&[]));
        assert!(!core.has_all_fields(GEOTIFF_FIELDS));

        let mut full = FieldRegistry::full();
        for scheme in [
            crate::common::compression::CCITT_RLE,
            crate::common::compression::CCITT_FAX3,
            crate::common::compression::CCITT_FAX4,
            crate::common::compression::LZW,
            crate::common::compression::OJPEG,
            crate::common::compression::JPEG,
            crate::common::compression::ADOBE_DEFLATE,
            crate::common::compression::PIXARLOG,
            crate::common::compression::DEFLATE,
            crate::common::compression::SGILOG,
            crate::common::compression::LZMA,
            crate::common::compression::ZSTD,
            crate::common::compression::WEBP,
        ] {
            assert!(
                full.has_all_fields(codec_fields(scheme)),
                "full registry should have all codec fields for scheme {scheme}"
            );
        }
        // LERC shares tag 65564 with ZSTD under a distinct name; re-merging LERC updates only delta.
        let lerc = crate::common::compression::LERC;
        let _ = full.merge_codec_fields(lerc);
        assert!(full.has_all_fields(codec_fields(lerc)));

        // Anonymous entry does not satisfy has_all_fields for custom non-anonymous descriptor.
        let _ = core.register_anonymous(FieldDomain::Main, 65123, TiffDataType::Short);
        let custom = [FieldInfo::custom(
            65123,
            "Custom65123",
            TiffDataType::Short,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint16,
            true,
        )];
        assert!(!core.has_all_fields(&custom));
        let _ = core.merge_field_info(&custom);
        assert!(core.has_all_fields(&custom));
        let base_count = core.all_fields().len();

        // Cloning preserves delta entries and isolates subsequent cache updates.
        let mut cloned = core.clone();
        assert_eq!(cloned.all_fields().len(), base_count);

        // Overriding a base catalog slot twice stays in delta override without growing len.
        let ovr1 = [FieldInfo::custom(
            256,
            "ImageWidthCustom1",
            TiffDataType::Long,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint32,
            false,
        )];
        let ovr2 = [FieldInfo::custom(
            256,
            "ImageWidthCustom2",
            TiffDataType::Long,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint32,
            false,
        )];
        assert_eq!(cloned.merge_field_info(&ovr1), 1);
        assert_eq!(
            cloned
                .find_field(256, Some(TiffDataType::Long))
                .unwrap()
                .name(),
            "ImageWidthCustom1"
        );
        assert_eq!(cloned.all_fields().len(), base_count);
        assert!(cloned.field_with_name("ImageWidthCustom1").is_ok());

        assert_eq!(cloned.merge_field_info(&ovr2), 1);
        assert_eq!(
            cloned
                .find_field(256, Some(TiffDataType::Long))
                .unwrap()
                .name(),
            "ImageWidthCustom2"
        );
        assert_eq!(cloned.all_fields().len(), base_count);
        assert!(
            cloned
                .fields_for_domain(FieldDomain::Main)
                .any(|f| f.name() == "ImageWidthCustom2")
        );
        // Original core remains unaffected by cloned overrides.
        assert_eq!(
            core.find_field(256, Some(TiffDataType::Long))
                .unwrap()
                .name(),
            "ImageWidth"
        );

        // Extra custom tag list lookup covers both base and delta custom tags.
        let mut full_clone = full.clone();
        let before_custom = full_clone.tag_list_count();
        let _ = full_clone.merge_field_info(&custom);
        assert_eq!(full_clone.tag_list_count(), before_custom + 1);
        assert_eq!(full_clone.tag_list_entry(before_custom), Some(65123));
        assert_eq!(full_clone.tag_list_entry(before_custom + 1), None);
        // Re-adding base GeoTIFF tag doesn't duplicate custom tag list.
        let _ = full_clone.merge_geotiff_fields();
        assert_eq!(full_clone.tag_list_count(), before_custom + 1);
    }

    #[test]
    fn test_wave3a2_fast_paths_and_preferred_lookup() {
        let mut full = FieldRegistry::full();
        for slice in [
            GEOTIFF_FIELDS,
            GDAL_FIELDS,
            DGIWG_FIELDS,
            DNG_EXTENDED_FIELDS,
            TIFF_EP_EXTENDED_FIELDS,
        ] {
            assert!(full.has_all_fields(slice));
            assert_eq!(full.merge_field_info(slice), slice.len());
        }
        assert!(full.delta_fields.is_empty());

        // Custom 256-tag re-merge fast-path
        let custom_256: Vec<FieldInfo> = (0..256u32)
            .map(|i| {
                FieldInfo::custom(
                    64_000 + i,
                    "BenchCustom",
                    TiffDataType::Long,
                    FieldCount::Fixed(1),
                    FieldCount::Fixed(1),
                    false,
                    SetGetType::Uint32,
                    true,
                )
            })
            .collect();
        assert!(!full.has_all_fields(&custom_256));
        assert_eq!(full.merge_field_info(&custom_256), 256);
        assert!(full.has_all_fields(&custom_256));
        assert_eq!(full.merge_field_info(&custom_256), 256);

        // find_field_in_preferred handles exact match, fallback, and delta lookup
        assert_eq!(
            full.find_field_in_preferred(FieldDomain::Main, 256, TiffDataType::Short)
                .unwrap()
                .data_type,
            TiffDataType::Long
        );
        assert_eq!(
            full.find_field_in_preferred(FieldDomain::Main, 256, TiffDataType::Long)
                .unwrap()
                .data_type,
            TiffDataType::Long
        );
        assert_eq!(
            full.find_field_in_preferred(FieldDomain::Main, 64_005, TiffDataType::Short)
                .unwrap()
                .tag,
            64_005
        );
        assert_eq!(
            full.find_field_in_preferred(FieldDomain::Main, 64_005, TiffDataType::Long)
                .unwrap()
                .tag,
            64_005
        );
        assert!(
            full.find_field_in_preferred(FieldDomain::Main, 64_999, TiffDataType::Long)
                .is_none()
        );
    }
}
