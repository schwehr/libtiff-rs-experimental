// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Directory chain and `SubIFD` tree navigation, creation, checkpoint/rewrite/unlink
//! lifecycle, COG deferred strile coordination, and cycle/bomb defense.

use std::collections::HashSet;
use std::sync::Arc;

use crate::common::{
    AllocReservation, AllocTracker, OpenOptions, OwnedAllocReservation, Result, TiffError, TiffIo,
};

use crate::ifd::reader::{read_ifd_at, read_ifd_at_budgeted, read_ifd_link_info};
use crate::ifd::striles::{
    StrileKind, apply_deferred_strile_placeholders, patch_strile_arrays_from_ifd,
};
use crate::ifd::types::{
    ContainerFormat, Ifd, IfdReadOptions, TagValue, tag, try_reserve_exact_bytes, u64_to_usize,
};
use crate::ifd::writer::{
    EntryWriteRecord, WrittenIfd, try_update_ifd_in_place_returning_budgeted, write_ifd_at,
    write_ifd_at_budgeted,
};

/// Parsed IFD node within a hierarchical TIFF main-chain + `SubIFD` tree.
#[derive(Debug, Clone, PartialEq)]
pub struct IfdNode {
    /// On-disk byte offset of this IFD.
    pub offset: u64,
    /// Offset of the next sibling IFD (`0` when terminal).
    pub next_ifd: u64,
    /// Decoded tags of this IFD.
    pub ifd: Ifd,
    /// Child `SubIFDs (330)` nodes (including any `next_ifd` sibling chains off a `SubIFD`).
    pub sub_ifds: Vec<IfdNode>,
    /// Optional `EXIFIFD (34665)` child directory.
    pub exif_ifd: Option<Box<IfdNode>>,
    /// Optional `GPSIFD (34853)` child directory.
    pub gps_ifd: Option<Box<IfdNode>>,
    /// Optional `INTEROPERABILITYIFD (40965)` child directory.
    pub interop_ifd: Option<Box<IfdNode>>,
}

/// Specification used by [`write_ifd_tree`] to serialize nested IFD hierarchies.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IfdNodeSpec {
    /// Tags to store in this IFD (child pointer tags `330`/`34665`/`34853`/`40965` are populated automatically).
    pub ifd: Ifd,
    /// Child `SubIFDs (330)` specs.
    pub sub_ifds: Vec<IfdNodeSpec>,
    /// Optional `EXIFIFD (34665)` spec.
    pub exif_ifd: Option<Box<IfdNodeSpec>>,
    /// Optional `GPSIFD (34853)` spec.
    pub gps_ifd: Option<Box<IfdNodeSpec>>,
    /// Optional `INTEROPERABILITYIFD (40965)` spec.
    pub interop_ifd: Option<Box<IfdNodeSpec>>,
}

fn try_reserve_visited(visited: &mut HashSet<u64>, add: usize) -> Result<()> {
    visited
        .try_reserve(add)
        .map_err(|_| TiffError::AllocationLimitExceeded {
            requested: (add as u64).saturating_mul(core::mem::size_of::<u64>() as u64),
            limit: core::mem::size_of::<u64>() as u64,
        })
}

#[allow(clippy::too_many_arguments)]
fn read_node_recursive<'a>(
    io: &dyn TiffIo,
    format: ContainerFormat,
    offset: u64,
    tracker: &'a AllocTracker,
    opts: &IfdReadOptions,
    visited: &mut HashSet<u64>,
    depth: usize,
    total_nodes: &mut usize,
    live_payload_reservations: &mut Vec<AllocReservation<'a>>,
) -> Result<IfdNode> {
    if depth > opts.max_subifd_depth {
        return Err(TiffError::CorruptIfd(format!(
            "SubIFD nesting depth exceeded {}",
            opts.max_subifd_depth
        )));
    }
    if let Some(limit) = opts.max_ifd_chain_len
        && *total_nodes >= limit
    {
        return Err(TiffError::CorruptIfd(format!(
            "IFD tree exceeded max_ifd_chain_len ({limit})"
        )));
    }
    let node_overhead = (core::mem::size_of::<IfdNode>() + core::mem::size_of::<u64>()) as u64;
    live_payload_reservations.push(tracker.try_alloc(node_overhead)?);
    try_reserve_visited(visited, 1)?;
    if !visited.insert(offset) {
        return Err(TiffError::CycleDetected(offset));
    }
    *total_nodes += 1;

    let parsed =
        read_ifd_at_budgeted(io, format, offset, tracker, opts, live_payload_reservations)?;
    let mut sub_ifds = Vec::new();
    for sub_off in parsed.ifd.sub_ifd_offsets()? {
        if sub_off == 0 {
            return Err(TiffError::CorruptIfd(
                "SubIFD entry contains zero offset".into(),
            ));
        }
        let mut cursor = sub_off;
        while cursor != 0 {
            let child = read_node_recursive(
                io,
                format,
                cursor,
                tracker,
                opts,
                visited,
                depth + 1,
                total_nodes,
                live_payload_reservations,
            )?;
            cursor = child.next_ifd;
            try_reserve_exact_bytes(&mut sub_ifds, 1, core::mem::size_of::<IfdNode>() as u64)?;
            sub_ifds.push(child);
        }
    }

    let read_named_child = |off_opt: Option<u64>,
                            visited: &mut HashSet<u64>,
                            total_nodes: &mut usize,
                            live_payload_reservations: &mut Vec<AllocReservation<'a>>|
     -> Result<Option<Box<IfdNode>>> {
        match off_opt {
            None => Ok(None),
            Some(0) => Err(TiffError::CorruptIfd(
                "IFD pointer tag contains zero offset".into(),
            )),
            Some(off) => {
                let node = read_node_recursive(
                    io,
                    format,
                    off,
                    tracker,
                    opts,
                    visited,
                    depth + 1,
                    total_nodes,
                    live_payload_reservations,
                )?;
                Ok(Some(Box::new(node)))
            }
        }
    };

    let exif_ifd = read_named_child(
        parsed.ifd.exif_ifd_offset()?,
        visited,
        total_nodes,
        live_payload_reservations,
    )?;
    let gps_ifd = read_named_child(
        parsed.ifd.gps_ifd_offset()?,
        visited,
        total_nodes,
        live_payload_reservations,
    )?;
    let interop_ifd = read_named_child(
        parsed.ifd.interoperability_ifd_offset()?,
        visited,
        total_nodes,
        live_payload_reservations,
    )?;

    Ok(IfdNode {
        offset: parsed.offset,
        next_ifd: parsed.next_ifd,
        ifd: parsed.ifd,
        sub_ifds,
        exif_ifd,
        gps_ifd,
        interop_ifd,
    })
}

/// Recursively reads the entire main IFD chain and all nested `SubIFD`, `EXIFIFD`, `GPSIFD`,
/// and `INTEROPERABILITYIFD` trees with global visited-offset cycle and DAG-bomb defense.
pub fn read_ifd_tree(
    io: &dyn TiffIo,
    format: ContainerFormat,
    first_offset: u64,
    tracker: &AllocTracker,
    opts: &IfdReadOptions,
) -> Result<Vec<IfdNode>> {
    let mut visited = HashSet::new();
    let mut nodes = Vec::new();
    let mut cursor = first_offset;
    let mut total_nodes = 0usize;
    let mut live_payload_reservations = Vec::new();
    while cursor != 0 {
        if let Some(limit) = opts.max_ifd_chain_len
            && nodes.len() >= limit
        {
            return Err(TiffError::CorruptIfd(format!(
                "IFD chain exceeded max_ifd_chain_len ({limit})"
            )));
        }
        let node = read_node_recursive(
            io,
            format,
            cursor,
            tracker,
            opts,
            &mut visited,
            0,
            &mut total_nodes,
            &mut live_payload_reservations,
        )?;
        cursor = node.next_ifd;
        try_reserve_exact_bytes(&mut nodes, 1, core::mem::size_of::<IfdNode>() as u64)?;
        nodes.push(node);
    }
    Ok(nodes)
}

fn pointer_tag_value(format: ContainerFormat, offsets: &[u64]) -> Result<TagValue> {
    if format.is_bigtiff() {
        Ok(TagValue::Ifd8(offsets.to_vec()))
    } else {
        let mut out = Vec::with_capacity(offsets.len());
        for &off in offsets {
            out.push(
                u32::try_from(off)
                    .map_err(|_| TiffError::Overflow("Classic TIFF SubIFD offset exceeds u32"))?,
            );
        }
        Ok(TagValue::Ifd(out))
    }
}

fn long_pointer_tag_value(format: ContainerFormat, offset: u64) -> Result<TagValue> {
    if format.is_bigtiff() {
        Ok(TagValue::Long8(vec![offset]))
    } else {
        let off32 = u32::try_from(offset)
            .map_err(|_| TiffError::Overflow("Classic TIFF IFD offset exceeds u32"))?;
        Ok(TagValue::Long(vec![off32]))
    }
}

fn write_node_recursive(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    spec: &IfdNodeSpec,
    next_ifd: u64,
    cursor: &mut u64,
) -> Result<(u64, u64)> {
    let mut ifd = spec.ifd.clone();

    if !spec.sub_ifds.is_empty() {
        let mut sub_offs = Vec::with_capacity(spec.sub_ifds.len());
        for child in &spec.sub_ifds {
            let (off, _) = write_node_recursive(io, format, child, 0, cursor)?;
            sub_offs.push(off);
        }
        ifd.set(tag::SUB_IFDS, pointer_tag_value(format, &sub_offs)?);
    }
    if let Some(exif) = &spec.exif_ifd {
        let (off, _) = write_node_recursive(io, format, exif, 0, cursor)?;
        ifd.set(tag::EXIF_IFD, long_pointer_tag_value(format, off)?);
    }
    if let Some(gps) = &spec.gps_ifd {
        let (off, _) = write_node_recursive(io, format, gps, 0, cursor)?;
        ifd.set(tag::GPS_IFD, long_pointer_tag_value(format, off)?);
    }
    if let Some(interop) = &spec.interop_ifd {
        let (off, _) = write_node_recursive(io, format, interop, 0, cursor)?;
        ifd.set(
            tag::INTEROPERABILITY_IFD,
            pointer_tag_value(format, &[off])?,
        );
    }

    let written = write_ifd_at(io, format, *cursor, &ifd, next_ifd)?;
    *cursor = written.end_offset;
    Ok((written.offset, written.next_ifd_field_offset))
}

/// Serializes a complete multi-page IFD + nested `SubIFD` hierarchy, returning main IFD offsets.
pub fn write_ifd_tree(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    nodes: &[IfdNodeSpec],
) -> Result<Vec<u64>> {
    if nodes.is_empty() {
        format.write_header(io, 0)?;
        return Ok(Vec::new());
    }
    format.write_header(io, 0)?;
    let mut cursor = format.header_size();
    let mut main_offsets = Vec::with_capacity(nodes.len());
    let mut prev_next_field: Option<u64> = None;

    for node in nodes {
        let (off, next_field_off) = write_node_recursive(io, format, node, 0, &mut cursor)?;
        if let Some(prev_ptr) = prev_next_field {
            format.write_pointer_at(io, prev_ptr, off)?;
        } else {
            format.write_header(io, off)?;
        }
        prev_next_field = Some(next_field_off);
        main_offsets.push(off);
    }
    Ok(main_offsets)
}

#[derive(Debug, Clone)]
enum DirSlot {
    NewMain,
    Main {
        index: u32,
        offset: u64,
        next_ifd: u64,
        written: WrittenIfd,
    },
    Custom {
        offset: u64,
        next_ifd: u64,
        written: Option<WrittenIfd>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct ActiveDirectory {
    pub(crate) ifd: Ifd,
    slot: DirSlot,
    non_strile_dirty: bool,
    strile_dirty: bool,
    deferred_kind: Option<StrileKind>,
}

fn reserve_tracker_bytes(
    tracker: &AllocTracker,
    bytes: u64,
    res_op: &mut dyn FnMut() -> bool,
) -> Result<()> {
    if !tracker.is_capped() {
        let _ = res_op();
        return Ok(());
    }
    let res = tracker.try_alloc(bytes)?;
    if !res_op() {
        return Err(TiffError::AllocationLimitExceeded {
            requested: bytes,
            limit: bytes,
        });
    }
    core::mem::forget(res);
    Ok(())
}

struct MainOffsets {
    len: usize,
    first: u64,
    rest: Vec<u64>,
}

impl MainOffsets {
    const fn new() -> Self {
        Self {
            len: 0,
            first: 0,
            rest: Vec::new(),
        }
    }

    const fn len(&self) -> usize {
        self.len
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn get(&self, idx: usize) -> Option<u64> {
        if idx >= self.len {
            None
        } else if idx == 0 {
            Some(self.first)
        } else {
            self.rest.get(idx - 1).copied()
        }
    }

    fn reserve_slot(&mut self, tracker: &AllocTracker) -> Result<()> {
        if self.len > 0 && self.rest.len() == self.rest.capacity() {
            let batch = self.rest.capacity().max(8);
            let batch_bytes = (batch as u64).saturating_mul(8);
            let rest = &mut self.rest;
            if reserve_tracker_bytes(tracker, batch_bytes, &mut || {
                rest.try_reserve_exact(batch).is_ok()
            })
            .is_err()
            {
                reserve_tracker_bytes(tracker, 8, &mut || self.rest.try_reserve_exact(1).is_ok())?;
            }
        }
        Ok(())
    }

    fn push(&mut self, offset: u64, tracker: &AllocTracker) -> Result<()> {
        if self.len == 0 {
            self.first = offset;
            self.len = 1;
            return Ok(());
        }
        self.reserve_slot(tracker)?;
        self.rest.push(offset);
        self.len += 1;
        Ok(())
    }

    fn set(&mut self, idx: usize, offset: u64) {
        if idx == 0 && self.len > 0 {
            self.first = offset;
        } else if idx > 0 && idx < self.len {
            self.rest[idx - 1] = offset;
        }
    }

    fn remove(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        if self.len == 1 {
            self.len = 0;
            self.first = 0;
        } else if idx == 0 {
            self.first = self.rest.remove(0);
            self.len -= 1;
        } else {
            self.rest.remove(idx - 1);
            self.len -= 1;
        }
    }

    fn truncate(&mut self, new_len: usize) {
        if new_len == 0 {
            self.len = 0;
            self.first = 0;
            self.rest.clear();
        } else if new_len < self.len {
            self.rest.truncate(new_len - 1);
            self.len = new_len;
        }
    }
}

enum MainVisited {
    Empty,
    One(u64),
    Many(HashSet<u64>),
}

impl MainVisited {
    fn reserve_many_slot(set: &mut HashSet<u64>, tracker: &AllocTracker) -> Result<()> {
        if set.len() == set.capacity() {
            let batch = set.capacity().max(8);
            let batch_bytes = (batch as u64).saturating_mul(16);
            if reserve_tracker_bytes(tracker, batch_bytes, &mut || set.try_reserve(batch).is_ok())
                .is_err()
            {
                reserve_tracker_bytes(tracker, 16, &mut || set.try_reserve(1).is_ok())?;
            }
        }
        Ok(())
    }

    fn reserve_slot(&mut self, tracker: &AllocTracker) -> Result<()> {
        if let Self::Many(set) = self {
            Self::reserve_many_slot(set, tracker)?;
        }
        Ok(())
    }

    fn insert(&mut self, offset: u64, tracker: &AllocTracker) -> Result<bool> {
        match self {
            Self::Empty => {
                *self = Self::One(offset);
                Ok(true)
            }
            Self::One(first) if *first == offset => Ok(false),
            Self::One(first) => {
                let first_val = *first;
                let mut set = HashSet::new();
                if reserve_tracker_bytes(tracker, 8 * 16, &mut || set.try_reserve(8).is_ok())
                    .is_err()
                {
                    reserve_tracker_bytes(tracker, 2 * 16, &mut || set.try_reserve(2).is_ok())?;
                }
                set.insert(first_val);
                set.insert(offset);
                *self = Self::Many(set);
                Ok(true)
            }
            Self::Many(set) => {
                if set.contains(&offset) {
                    return Ok(false);
                }
                Self::reserve_many_slot(set, tracker)?;
                Ok(set.insert(offset))
            }
        }
    }

    fn remove(&mut self, offset: u64) {
        match self {
            Self::Empty => {}
            Self::One(first) => {
                if *first == offset {
                    *self = Self::Empty;
                }
            }
            Self::Many(set) => {
                let _ = set.remove(&offset);
            }
        }
    }

    fn replace(&mut self, old: u64, new: u64, tracker: &AllocTracker) -> Result<()> {
        self.remove(old);
        let _ = self.insert(new, tracker)?;
        Ok(())
    }
}

pub(crate) struct IfdFileState {
    pub(crate) format: ContainerFormat,
    writable: bool,
    pub(crate) tracker: Arc<AllocTracker>,
    read_opts: IfdReadOptions,
    first_ifd_offset: u64,
    main_offsets: MainOffsets,
    main_visited: MainVisited,
    last_main_next_ifd: u64,
    last_main_next_ifd_field_offset: Option<u64>,
    main_chain_complete: bool,
    sub_visited: HashSet<u64>,
    sub_visited_res: OwnedAllocReservation,
    deferred_placeholder_res: OwnedAllocReservation,
    strile_tags_res: OwnedAllocReservation,
    current_payload_res: OwnedAllocReservation,
    pub(crate) current: Option<ActiveDirectory>,
}

const fn is_strile_tag_id(tag_id: u16) -> bool {
    matches!(
        tag_id,
        tag::STRIP_OFFSETS | tag::STRIP_BYTE_COUNTS | tag::TILE_OFFSETS | tag::TILE_BYTE_COUNTS
    )
}

fn ifd_tag_payload_bytes(val: &TagValue, inline_limit: u64) -> u64 {
    let elem = match val {
        TagValue::Byte(_) | TagValue::Ascii(_) | TagValue::Undefined(_) | TagValue::SByte(_) => {
            1u64
        }
        TagValue::Short(_) | TagValue::SShort(_) => 2,
        TagValue::Long(_) | TagValue::Ifd(_) | TagValue::SLong(_) | TagValue::Float(_) => 4,
        TagValue::Rational(_)
        | TagValue::SRational(_)
        | TagValue::Double(_)
        | TagValue::Long8(_)
        | TagValue::SLong8(_)
        | TagValue::Ifd8(_) => 8,
    };
    let total = val.count().saturating_mul(elem);
    if total > inline_limit { total } else { 0 }
}

fn compute_ifd_res_bytes(
    ifd: &Ifd,
    format: ContainerFormat,
    deferred_kind: Option<StrileKind>,
) -> (u64, u64) {
    let inline_limit = format.inline_limit() as u64;
    let mut non_strile = 0u64;
    let mut strile = 0u64;
    for (tag_id, val) in ifd.iter() {
        let bytes = ifd_tag_payload_bytes(val, inline_limit);
        if is_strile_tag_id(tag_id) {
            if deferred_kind.is_none() {
                strile = strile.saturating_add(bytes);
            }
        } else {
            non_strile = non_strile.saturating_add(bytes);
        }
    }
    (non_strile, strile)
}

/// Stateful TIFF/BigTIFF directory manager implementing `LibTIFF`-compatible navigation,
/// `SubIFD` inspection, creation, checkpoint/rewrite/unlink, and COG deferred strile writing.
pub struct IfdFile<I: TiffIo> {
    io: I,
    state: IfdFileState,
}

impl<I: TiffIo> IfdFile<I> {
    /// Initializes a brand-new writable TIFF or `BigTIFF` file on `io`.
    pub fn create(mut io: I, format: ContainerFormat, opts: &OpenOptions) -> Result<Self> {
        let tracker = Arc::new(AllocTracker::try_new(opts)?);
        io.set_alloc_tracker(Arc::clone(&tracker));
        let state = IfdFileState::create(&mut io, format, tracker)?;
        Ok(Self { io, state })
    }

    /// Opens an existing TIFF/`BigTIFF` stream, validating its header and loading directory `0`.
    pub fn open(
        io: I,
        writable: bool,
        opts: &OpenOptions,
        read_opts: &IfdReadOptions,
    ) -> Result<Self> {
        let mut file = Self::open_header_only(io, writable, opts, read_opts)?;
        if file.state.first_ifd_offset != 0 {
            let _ = file.set_directory(0)?;
        }
        Ok(file)
    }

    /// Opens an existing TIFF/`BigTIFF` stream without reading directory `0` (`"h"` open mode).
    pub fn open_header_only(
        mut io: I,
        writable: bool,
        opts: &OpenOptions,
        read_opts: &IfdReadOptions,
    ) -> Result<Self> {
        let tracker = Arc::new(AllocTracker::try_new(opts)?);
        io.set_alloc_tracker(Arc::clone(&tracker));
        let state = IfdFileState::open_header_only(&io, writable, tracker, read_opts)?;
        Ok(Self { io, state })
    }

    /// Returns the detected or configured [`ContainerFormat`].
    #[must_use]
    pub const fn format(&self) -> ContainerFormat {
        self.state.format
    }

    /// Returns the [`AllocTracker`] governing directory reads.
    #[must_use]
    pub fn tracker(&self) -> &AllocTracker {
        &self.state.tracker
    }

    /// Returns an [`Arc`] clone of the file's shared [`AllocTracker`].
    #[must_use]
    pub fn tracker_arc(&self) -> Arc<AllocTracker> {
        Arc::clone(&self.state.tracker)
    }

    /// Returns an immutable reference to the underlying [`TiffIo`] stream.
    #[must_use]
    pub const fn io(&self) -> &I {
        &self.io
    }

    /// Returns a mutable reference to the underlying [`TiffIo`] stream.
    pub fn io_mut(&mut self) -> &mut I {
        &mut self.io
    }

    /// Consumes this manager and returns the underlying [`TiffIo`] stream.
    #[must_use]
    pub fn into_io(self) -> I {
        self.io
    }

    #[inline]
    pub(crate) fn state(&self) -> &IfdFileState {
        &self.state
    }

    #[inline]
    pub(crate) fn state_mut(&mut self) -> &mut IfdFileState {
        &mut self.state
    }

    #[inline]
    pub(crate) fn io_and_state(&self) -> (&dyn TiffIo, &IfdFileState) {
        (&self.io, &self.state)
    }

    #[cfg(test)]
    pub(crate) fn active_written_ifd(&self) -> Option<&WrittenIfd> {
        self.state.active_written_ifd()
    }

    pub(crate) fn has_disk_entry(&self, tag_id: u16) -> bool {
        self.state.has_disk_entry(tag_id)
    }

    #[cfg(test)]
    pub(crate) fn read_single_strile_entry_from_disk(
        &self,
        tag_id: u16,
        strile_idx: u32,
    ) -> Result<Option<u64>> {
        self.state
            .read_single_strile_entry_from_disk(&self.io, tag_id, strile_idx)
    }

    pub(crate) fn read_full_strile_tag_from_disk(&self, tag_id: u16) -> Result<Option<Vec<u64>>> {
        self.state.read_full_strile_tag_from_disk(&self.io, tag_id)
    }

    /// Counts directories in the main IFD chain while enforcing cycle detection.
    pub fn number_of_directories(&mut self) -> Result<u32> {
        self.state.number_of_directories(&self.io)
    }

    /// Returns the 0-based index of the current main directory, or `None` for unsaved/custom IFDs.
    #[must_use]
    pub const fn current_directory(&self) -> Option<u32> {
        self.state.current_directory()
    }

    /// Returns the byte offset of the active directory, or `0` when unsaved.
    #[must_use]
    pub const fn current_dir_offset(&self) -> u64 {
        self.state.current_dir_offset()
    }

    /// Returns `true` when the active directory has no successor (`next_ifd == 0`).
    #[must_use]
    pub const fn last_directory(&self) -> bool {
        self.state.last_directory()
    }

    /// Returns a shared reference to the currently loaded [`Ifd`].
    #[must_use]
    pub fn current_ifd(&self) -> Option<&Ifd> {
        self.state.current_ifd()
    }

    /// Inserts or updates `tag` on the active writable directory.
    pub fn set_tag(&mut self, tag_id: u16, value: TagValue) -> Result<()> {
        self.state.set_tag(tag_id, value)
    }

    /// Removes `tag_id` from the active writable directory, returning any prior value.
    pub fn remove_tag(&mut self, tag_id: u16) -> Result<Option<TagValue>> {
        self.state.remove_tag(tag_id)
    }

    /// Switches the active directory to 0-based main directory `dir_index`.
    pub fn set_directory(&mut self, dir_index: u32) -> Result<bool> {
        self.state.set_directory(&self.io, dir_index)
    }

    /// Clears the active directory handle and releases live current-directory reservations.
    pub fn clear_current(&mut self) {
        self.state.clear_current();
    }

    /// Advances to the next IFD in the chain (`TIFFReadDirectory`), returning `false` at chain end.
    pub fn next_directory(&mut self) -> Result<bool> {
        self.state.next_directory(&self.io)
    }

    /// Loads an arbitrary IFD (`SubIFD`, `EXIFIFD`, `GPSIFD`, or `INTEROPERABILITYIFD`) at `offset`.
    pub fn set_sub_directory(&mut self, offset: u64) -> Result<()> {
        self.state.set_sub_directory(&self.io, offset)
    }

    /// Navigates into the `index`-th `SubIFD` listed in the current directory's `SubIFDs (330)`.
    pub fn read_sub_ifd(&mut self, index: usize) -> Result<bool> {
        self.state.read_sub_ifd(&self.io, index)
    }

    /// Navigates into the `EXIFIFD (34665)` referenced by the current directory, if present.
    pub fn read_exif_directory(&mut self) -> Result<bool> {
        self.state.read_pointer_sub_dir(&self.io, tag::EXIF_IFD)
    }

    /// Navigates into the `GPSIFD (34853)` referenced by the current directory, if present.
    pub fn read_gps_directory(&mut self) -> Result<bool> {
        self.state.read_pointer_sub_dir(&self.io, tag::GPS_IFD)
    }

    /// Navigates into the `INTEROPERABILITYIFD (40965)` referenced by the current directory.
    pub fn read_interoperability_directory(&mut self) -> Result<bool> {
        self.state
            .read_pointer_sub_dir(&self.io, tag::INTEROPERABILITY_IFD)
    }

    /// Creates a fresh blank directory to be linked into the main IFD chain when written.
    pub fn create_directory(&mut self) -> Result<()> {
        self.state.create_directory()
    }

    /// Creates a fresh unlinked custom/`SubIFD` directory (for `EXIF`, `GPS`, `Interop`, or `SubIFDs`).
    pub fn create_custom_directory(&mut self) -> Result<()> {
        self.state.create_custom_directory()
    }

    /// Writes the active directory to disk while keeping it loaded (`TIFFCheckpointDirectory`).
    pub fn checkpoint_directory(&mut self) -> Result<u64> {
        self.state.flush_current_keep_slot(&mut self.io, false)
    }

    /// Unconditionally rewrites the active directory at EOF and relinks predecessors (`TIFFRewriteDirectory`).
    pub fn rewrite_directory(&mut self) -> Result<u64> {
        self.state.flush_current_keep_slot(&mut self.io, true)
    }

    /// Writes the active directory to disk and resets to a fresh unsaved directory (`TIFFWriteDirectory`).
    pub fn write_directory(&mut self) -> Result<u64> {
        self.state.write_directory(&mut self.io)
    }

    /// Writes an unlinked custom or `SubIFD` directory to disk and returns its file offset (`TIFFWriteCustomDirectory`).
    pub fn write_custom_directory(&mut self) -> Result<u64> {
        self.state.write_custom_directory(&mut self.io)
    }

    /// Unlinks the 0-based main directory `dir_index` from the IFD chain (`TIFFUnlinkDirectory` logic).
    pub fn unlink_directory(&mut self, dir_index: u32) -> Result<()> {
        self.state.unlink_directory(&mut self.io, dir_index)
    }

    /// Unlinks a 1-based directory number (`1` = first directory), matching C `TIFFUnlinkDirectory`.
    pub fn unlink_directory_one_based(&mut self, dirnum: u32) -> Result<()> {
        self.state.unlink_directory_one_based(&mut self.io, dirnum)
    }

    /// Marks the active unsaved directory for COG metadata-first deferred strile writing.
    pub fn defer_strile_array_writing(&mut self, kind: StrileKind, count: usize) -> Result<()> {
        self.state.defer_strile_array_writing(kind, count)
    }

    /// Appends strile payload `data` at EOF (word-aligned) and records its offset and byte count
    /// in the active directory without marking non-strile tags dirty.
    pub fn write_strile_payload(&mut self, strile_index: usize, data: &[u8]) -> Result<u64> {
        self.state
            .write_strile_payload(&mut self.io, strile_index, data)
    }

    /// Updates one entry `(offset, byte_count)` inside the active directory's strile arrays.
    pub fn set_strile_entry(
        &mut self,
        strile_index: usize,
        offset: u64,
        byte_count: u64,
    ) -> Result<()> {
        self.state
            .set_strile_entry(strile_index, offset, byte_count)
    }

    /// Flushes updated `StripOffsets`/`StripByteCounts` (or `Tile*`) arrays in place into the
    /// previously written IFD (`TIFFForceStrileArrayWriting`).
    pub fn force_strile_array_writing(&mut self) -> Result<StrileKind> {
        self.state.force_strile_array_writing(&mut self.io)
    }

    /// Returns the offset of strile `index` from the active directory (`TIFFGetStrileOffset`).
    pub fn strile_offset(&self, index: usize) -> Result<u64> {
        self.state.strile_field_entry(index, true)
    }

    /// Returns the byte count of strile `index` from the active directory (`TIFFGetStrileByteCount`).
    pub fn strile_byte_count(&self, index: usize) -> Result<u64> {
        self.state.strile_field_entry(index, false)
    }

    /// Reads the entire main-chain + `SubIFD`/`EXIF`/`GPS`/`Interop` hierarchy with cycle defense.
    pub fn read_full_tree(&self) -> Result<Vec<IfdNode>> {
        read_ifd_tree(
            &self.io,
            self.state.format,
            self.state.first_ifd_offset,
            &self.state.tracker,
            &self.state.read_opts,
        )
    }

    /// Flushes the underlying [`TiffIo`] stream.
    pub fn flush(&mut self) -> Result<()> {
        self.io.flush()
    }
}

impl IfdFileState {
    fn create(
        io: &mut dyn TiffIo,
        format: ContainerFormat,
        tracker: Arc<AllocTracker>,
    ) -> Result<Self> {
        format.write_header(io, 0)?;
        io.truncate(format.header_size())?;
        let sub_visited_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let deferred_placeholder_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let strile_tags_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let current_payload_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        Ok(Self {
            format,
            writable: true,
            tracker,
            read_opts: IfdReadOptions::default(),
            first_ifd_offset: 0,
            main_offsets: MainOffsets::new(),
            main_visited: MainVisited::Empty,
            last_main_next_ifd: 0,
            last_main_next_ifd_field_offset: None,
            main_chain_complete: true,
            sub_visited: HashSet::new(),
            sub_visited_res,
            deferred_placeholder_res,
            strile_tags_res,
            current_payload_res,
            current: Some(ActiveDirectory {
                ifd: Ifd::new(),
                slot: DirSlot::NewMain,
                non_strile_dirty: false,
                strile_dirty: false,
                deferred_kind: None,
            }),
        })
    }

    fn open_header_only(
        io: &dyn TiffIo,
        writable: bool,
        tracker: Arc<AllocTracker>,
        read_opts: &IfdReadOptions,
    ) -> Result<Self> {
        let (format, first_ifd_offset) = ContainerFormat::read_header(io)?;
        let sub_visited_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let deferred_placeholder_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let strile_tags_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let current_payload_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        Ok(Self {
            format,
            writable,
            tracker,
            read_opts: read_opts.clone(),
            first_ifd_offset,
            main_offsets: MainOffsets::new(),
            main_visited: MainVisited::Empty,
            last_main_next_ifd: 0,
            last_main_next_ifd_field_offset: None,
            main_chain_complete: first_ifd_offset == 0,
            sub_visited: HashSet::new(),
            sub_visited_res,
            deferred_placeholder_res,
            strile_tags_res,
            current_payload_res,
            current: None,
        })
    }

    pub(crate) fn clear_current(&mut self) {
        self.current = None;
        self.clear_sub_visited();
        self.deferred_placeholder_res.release_all();
        self.strile_tags_res.release_all();
        self.current_payload_res.release_all();
    }

    fn update_active_payload_reservations(
        &mut self,
        ifd: &Ifd,
        deferred_kind: Option<StrileKind>,
    ) -> Result<()> {
        let (non_strile, strile) = compute_ifd_res_bytes(ifd, self.format, deferred_kind);
        let prev_non_strile = self.current_payload_res.bytes();
        self.current_payload_res.resize_aggregate(non_strile)?;
        if let Err(err) = self.strile_tags_res.resize_aggregate(strile) {
            if prev_non_strile == 0
                || self
                    .current_payload_res
                    .resize_aggregate(prev_non_strile)
                    .is_err()
            {
                self.current_payload_res.release_all();
            }
            return Err(err);
        }
        Ok(())
    }

    fn clear_sub_visited(&mut self) {
        if !self.sub_visited.is_empty() || self.sub_visited.capacity() > 0 {
            self.sub_visited = HashSet::new();
        }
        self.sub_visited_res.release_all();
    }

    fn require_writable(&self) -> Result<()> {
        if self.writable {
            Ok(())
        } else {
            Err(TiffError::ReadOnly)
        }
    }

    fn active_dir(&self) -> Result<&ActiveDirectory> {
        Self::active_dir_ref(self.current.as_ref())
    }

    fn active_dir_ref(current: Option<&ActiveDirectory>) -> Result<&ActiveDirectory> {
        current.ok_or_else(|| TiffError::InvalidParameter("no active directory".into()))
    }

    fn active_dir_mut(&mut self) -> Result<&mut ActiveDirectory> {
        self.current
            .as_mut()
            .ok_or_else(|| TiffError::InvalidParameter("no active directory".into()))
    }

    fn reserve_main_chain_slot(&mut self) -> Result<()> {
        self.main_offsets.reserve_slot(&self.tracker)?;
        self.main_visited.reserve_slot(&self.tracker)
    }

    fn ensure_main_chain_up_to(
        &mut self,
        io: &dyn TiffIo,
        target_index: Option<usize>,
    ) -> Result<()> {
        while !self.main_chain_complete
            && target_index.is_none_or(|idx| self.main_offsets.len() <= idx)
        {
            let next_off = if self.main_offsets.is_empty() {
                self.first_ifd_offset
            } else {
                self.last_main_next_ifd
            };
            debug_assert_ne!(next_off, 0);
            if let Some(limit) = self.read_opts.max_ifd_chain_len
                && self.main_offsets.len() >= limit
            {
                return Err(TiffError::CorruptIfd(format!(
                    "IFD chain exceeded max_ifd_chain_len ({limit})"
                )));
            }
            self.reserve_main_chain_slot()?;
            if !self.main_visited.insert(next_off, &self.tracker)? {
                if !self.main_offsets.is_empty() && self.read_opts.ignore_invalid_entries {
                    self.main_chain_complete = true;
                    break;
                }
                return Err(TiffError::CycleDetected(next_off));
            }
            match read_ifd_link_info(io, self.format, next_off, &self.tracker, &self.read_opts) {
                Ok((_, next_ifd)) => {
                    self.main_offsets.push(next_off, &self.tracker)?;
                    self.last_main_next_ifd = next_ifd;
                    self.last_main_next_ifd_field_offset = None;
                    if next_ifd == 0 {
                        self.main_chain_complete = true;
                    }
                }
                Err(e)
                    if !self.main_offsets.is_empty()
                        && self.read_opts.ignore_invalid_entries
                        && matches!(
                            e,
                            TiffError::CorruptIfd(_)
                                | TiffError::Overflow(_)
                                | TiffError::OutOfBounds(_)
                                | TiffError::InvalidDataType(_)
                        ) =>
                {
                    self.main_visited.remove(next_off);
                    self.main_chain_complete = true;
                    break;
                }
                Err(e) => {
                    self.main_visited.remove(next_off);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    fn number_of_directories(&mut self, io: &dyn TiffIo) -> Result<u32> {
        self.ensure_main_chain_up_to(io, None)?;
        u32::try_from(self.main_offsets.len())
            .map_err(|_| TiffError::Overflow("directory count exceeds u32"))
    }

    const fn current_directory(&self) -> Option<u32> {
        match &self.current {
            Some(ActiveDirectory {
                slot: DirSlot::Main { index, .. },
                ..
            }) => Some(*index),
            _ => None,
        }
    }

    const fn current_dir_offset(&self) -> u64 {
        match &self.current {
            Some(ActiveDirectory {
                slot: DirSlot::Main { offset, .. } | DirSlot::Custom { offset, .. },
                ..
            }) => *offset,
            _ => 0,
        }
    }

    const fn last_directory(&self) -> bool {
        match &self.current {
            Some(ActiveDirectory {
                slot: DirSlot::Main { next_ifd, .. } | DirSlot::Custom { next_ifd, .. },
                ..
            }) => *next_ifd == 0,
            _ => true,
        }
    }

    pub(crate) fn set_tag(&mut self, tag_id: u16, value: TagValue) -> Result<()> {
        self.set_tag_replacing_budgeted(tag_id, value, None)
    }

    pub(crate) fn set_tag_replacing_budgeted(
        &mut self,
        tag_id: u16,
        value: TagValue,
        tmp_guard: Option<AllocReservation<'_>>,
    ) -> Result<()> {
        self.require_writable()?;
        let inline_limit = self.format.inline_limit() as u64;
        let new_bytes = ifd_tag_payload_bytes(&value, inline_limit);
        let (old_bytes, is_deferred) = {
            let cur = self.active_dir()?;
            let old = cur
                .ifd
                .get(tag_id)
                .map_or(0, |v| ifd_tag_payload_bytes(v, inline_limit));
            (old, cur.deferred_kind.is_some())
        };
        self.tracker.check_single(new_bytes)?;
        let is_strile = is_strile_tag_id(tag_id);
        let res_slot = if is_strile {
            if is_deferred {
                None
            } else {
                Some(&mut self.strile_tags_res)
            }
        } else {
            Some(&mut self.current_payload_res)
        };
        let next_res_bytes = if let Some(res) = res_slot.as_deref() {
            let next = res
                .bytes()
                .saturating_sub(old_bytes)
                .saturating_add(new_bytes);
            res.prepare_replace_aggregate(next, tmp_guard.as_ref())?;
            Some(next)
        } else {
            None
        };
        let cur = self.active_dir_mut()?;
        let old_val = cur.ifd.set(tag_id, value);
        drop(old_val);
        if is_strile {
            cur.strile_dirty = true;
        } else {
            cur.non_strile_dirty = true;
        }
        if let Some(next) = next_res_bytes {
            let res = if is_strile {
                &mut self.strile_tags_res
            } else {
                &mut self.current_payload_res
            };
            res.commit_replace_aggregate(next, tmp_guard);
        }
        Ok(())
    }

    pub(crate) fn remove_tag(&mut self, tag_id: u16) -> Result<Option<TagValue>> {
        self.require_writable()?;
        let inline_limit = self.format.inline_limit() as u64;
        let (removed, is_deferred) = {
            let cur = self.active_dir_mut()?;
            let removed = cur.ifd.remove(tag_id);
            if removed.is_some() {
                cur.non_strile_dirty = true;
            }
            (removed, cur.deferred_kind.is_some())
        };
        if let Some(ref val) = removed {
            let rem_bytes = ifd_tag_payload_bytes(val, inline_limit);
            if rem_bytes > 0 {
                if is_strile_tag_id(tag_id) {
                    if !is_deferred {
                        let next = self.strile_tags_res.bytes().saturating_sub(rem_bytes);
                        let _ = self.strile_tags_res.resize_aggregate(next);
                    }
                } else {
                    let next = self.current_payload_res.bytes().saturating_sub(rem_bytes);
                    let _ = self.current_payload_res.resize_aggregate(next);
                }
            }
        }
        Ok(removed)
    }

    pub(crate) fn replace_strile_tags(
        &mut self,
        is_tiled: bool,
        offs: TagValue,
        bcs: TagValue,
        new_strile_res: OwnedAllocReservation,
    ) -> Result<()> {
        self.require_writable()?;
        let kind = if is_tiled {
            StrileKind::Tiles
        } else {
            StrileKind::Strips
        };
        let (off_tag, bc_tag) = kind.tag_pair();
        let (clear_off, clear_bc) = match kind {
            StrileKind::Strips => StrileKind::Tiles.tag_pair(),
            StrileKind::Tiles => StrileKind::Strips.tag_pair(),
        };
        let cur = self.active_dir_mut()?;
        if cur.ifd.remove(clear_off).is_some() {
            cur.non_strile_dirty = true;
        }
        if cur.ifd.remove(clear_bc).is_some() {
            cur.non_strile_dirty = true;
        }
        cur.ifd.set(off_tag, offs);
        cur.ifd.set(bc_tag, bcs);
        cur.strile_dirty = true;
        cur.deferred_kind = None;
        self.deferred_placeholder_res.release_all();
        self.strile_tags_res = new_strile_res;
        Ok(())
    }

    fn set_directory(&mut self, io: &dyn TiffIo, dir_index: u32) -> Result<bool> {
        let idx = dir_index as usize;
        let parsed = if idx == 0 && self.main_offsets.is_empty() && !self.main_chain_complete {
            let next_off = self.first_ifd_offset;
            debug_assert_ne!(next_off, 0);
            if self.read_opts.max_ifd_chain_len == Some(0) {
                return Err(TiffError::CorruptIfd(String::from(
                    "IFD chain exceeded max_ifd_chain_len (0)",
                )));
            }
            if !self.main_visited.insert(next_off, &self.tracker)? {
                return Err(TiffError::CycleDetected(next_off));
            }
            let mut live_payload_res = Vec::new();
            match read_ifd_at_budgeted(
                io,
                self.format,
                next_off,
                &self.tracker,
                &self.read_opts,
                &mut live_payload_res,
            ) {
                Ok(p) => {
                    drop(live_payload_res);
                    if let Err(err) = self.update_active_payload_reservations(&p.ifd, None) {
                        self.main_visited.remove(next_off);
                        return Err(err);
                    }
                    self.main_offsets
                        .push(next_off, &self.tracker)
                        .expect("first MainOffsets push is infallible");
                    self.last_main_next_ifd = p.next_ifd;
                    self.last_main_next_ifd_field_offset = None;
                    if p.next_ifd == 0 {
                        self.main_chain_complete = true;
                    }
                    p
                }
                Err(e) => {
                    drop(live_payload_res);
                    self.main_visited.remove(next_off);
                    return Err(e);
                }
            }
        } else {
            self.ensure_main_chain_up_to(io, Some(idx))?;
            let Some(offset) = self.main_offsets.get(idx) else {
                return Ok(false);
            };
            let mut live_payload_res = Vec::new();
            match read_ifd_at_budgeted(
                io,
                self.format,
                offset,
                &self.tracker,
                &self.read_opts,
                &mut live_payload_res,
            ) {
                Ok(p) => {
                    drop(live_payload_res);
                    self.update_active_payload_reservations(&p.ifd, None)?;
                    p
                }
                Err(e)
                    if idx > 0
                        && self.read_opts.ignore_invalid_entries
                        && matches!(
                            e,
                            TiffError::CorruptIfd(_)
                                | TiffError::Overflow(_)
                                | TiffError::OutOfBounds(_)
                                | TiffError::InvalidDataType(_)
                        ) =>
                {
                    drop(live_payload_res);
                    self.main_offsets.truncate(idx);
                    self.main_visited.remove(offset);
                    self.main_chain_complete = true;
                    return Ok(false);
                }
                Err(e) => return Err(e),
            }
        };
        let written = WrittenIfd::from_parsed(&parsed);
        self.clear_sub_visited();
        self.deferred_placeholder_res.release_all();
        self.current = Some(ActiveDirectory {
            ifd: parsed.ifd,
            slot: DirSlot::Main {
                index: dir_index,
                offset: parsed.offset,
                next_ifd: parsed.next_ifd,
                written,
            },
            non_strile_dirty: false,
            strile_dirty: false,
            deferred_kind: None,
        });
        Ok(true)
    }

    fn next_directory(&mut self, io: &dyn TiffIo) -> Result<bool> {
        let Some(cur) = &self.current else {
            return if self.first_ifd_offset == 0 {
                Ok(false)
            } else {
                self.set_directory(io, 0)
            };
        };
        match cur.slot {
            DirSlot::NewMain => Ok(false),
            DirSlot::Main {
                index, next_ifd, ..
            } => {
                if next_ifd == 0 {
                    Ok(false)
                } else {
                    self.set_directory(io, index + 1)
                }
            }
            DirSlot::Custom { next_ifd, .. } => {
                if next_ifd == 0 {
                    Ok(false)
                } else {
                    self.advance_sub_directory(io, next_ifd)?;
                    Ok(true)
                }
            }
        }
    }

    fn reserve_sub_visited_slot(
        &mut self,
        reserve_fn: fn(&mut HashSet<u64>, usize) -> Result<()>,
    ) -> Result<()> {
        if self.sub_visited.len() == self.sub_visited.capacity() {
            let cur_cap = self.sub_visited.capacity();
            let next_cap = if cur_cap == 0 {
                4usize
            } else {
                cur_cap.saturating_mul(2).saturating_add(1)
            };
            let next_bytes = u64::try_from(next_cap)
                .unwrap_or(u64::MAX)
                .saturating_mul(16);
            let prev_bytes = self.sub_visited_res.bytes();
            if self.tracker.is_capped() || prev_bytes > 0 {
                self.sub_visited_res.resize(next_bytes)?;
            }
            if let Err(err) = reserve_fn(&mut self.sub_visited, 1) {
                if prev_bytes == 0 || self.sub_visited_res.resize(prev_bytes).is_err() {
                    self.sub_visited_res.release_all();
                }
                return Err(err);
            }
            if self.tracker.is_capped() || self.sub_visited_res.bytes() > 0 {
                let actual_bytes = u64::try_from(self.sub_visited.capacity())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(16);
                if self.sub_visited_res.resize(actual_bytes).is_err() {
                    self.sub_visited_res.release_all();
                    return Err(TiffError::AllocationLimitExceeded {
                        requested: actual_bytes,
                        limit: actual_bytes,
                    });
                }
            }
        }
        Ok(())
    }

    fn advance_sub_directory(&mut self, io: &dyn TiffIo, offset: u64) -> Result<()> {
        if let Some(limit) = self.read_opts.max_ifd_chain_len
            && self.sub_visited.len() >= limit
        {
            return Err(TiffError::CorruptIfd(format!(
                "SubIFD chain exceeded max_ifd_chain_len ({limit})"
            )));
        }
        if self.sub_visited.contains(&offset) {
            return Err(TiffError::CycleDetected(offset));
        }
        self.reserve_sub_visited_slot(try_reserve_visited)?;
        let inserted = self.sub_visited.insert(offset);
        debug_assert!(inserted);
        let mut live_payload_res = Vec::new();
        let parsed = match read_ifd_at_budgeted(
            io,
            self.format,
            offset,
            &self.tracker,
            &self.read_opts,
            &mut live_payload_res,
        ) {
            Ok(p) => {
                drop(live_payload_res);
                if let Err(err) = self.update_active_payload_reservations(&p.ifd, None) {
                    self.sub_visited.remove(&offset);
                    if self.sub_visited.is_empty() {
                        self.clear_sub_visited();
                    }
                    return Err(err);
                }
                p
            }
            Err(err) => {
                drop(live_payload_res);
                self.sub_visited.remove(&offset);
                if self.sub_visited.is_empty() {
                    self.clear_sub_visited();
                }
                return Err(err);
            }
        };
        let written = WrittenIfd::from_parsed(&parsed);
        self.deferred_placeholder_res.release_all();
        self.current = Some(ActiveDirectory {
            ifd: parsed.ifd,
            slot: DirSlot::Custom {
                offset: parsed.offset,
                next_ifd: parsed.next_ifd,
                written: Some(written),
            },
            non_strile_dirty: false,
            strile_dirty: false,
            deferred_kind: None,
        });
        Ok(())
    }

    fn set_sub_directory(&mut self, io: &dyn TiffIo, offset: u64) -> Result<()> {
        self.clear_sub_visited();
        self.advance_sub_directory(io, offset)
    }

    fn read_sub_ifd(&mut self, io: &dyn TiffIo, index: usize) -> Result<bool> {
        let offsets = self.active_dir()?.ifd.sub_ifd_offsets()?;
        let Some(&off) = offsets.get(index) else {
            return Ok(false);
        };
        self.set_sub_directory(io, off)?;
        Ok(true)
    }

    fn read_pointer_sub_dir(&mut self, io: &dyn TiffIo, pointer_tag: u16) -> Result<bool> {
        let off = self.active_dir()?.ifd.single_ifd_pointer(pointer_tag)?;
        let Some(target) = off else {
            return Ok(false);
        };
        self.set_sub_directory(io, target)?;
        Ok(true)
    }

    fn reset_to_new_main(&mut self) {
        self.clear_sub_visited();
        self.deferred_placeholder_res.release_all();
        self.strile_tags_res.release_all();
        self.current_payload_res.release_all();
        self.current = Some(ActiveDirectory {
            ifd: Ifd::new(),
            slot: DirSlot::NewMain,
            non_strile_dirty: false,
            strile_dirty: false,
            deferred_kind: None,
        });
    }

    fn create_directory(&mut self) -> Result<()> {
        self.require_writable()?;
        self.reset_to_new_main();
        Ok(())
    }

    fn create_custom_directory(&mut self) -> Result<()> {
        self.require_writable()?;
        self.clear_sub_visited();
        self.deferred_placeholder_res.release_all();
        self.strile_tags_res.release_all();
        self.current_payload_res.release_all();
        self.current = Some(ActiveDirectory {
            ifd: Ifd::new(),
            slot: DirSlot::Custom {
                offset: 0,
                next_ifd: 0,
                written: None,
            },
            non_strile_dirty: false,
            strile_dirty: false,
            deferred_kind: None,
        });
        Ok(())
    }

    fn patch_main_predecessor(
        &mut self,
        io: &mut dyn TiffIo,
        index: u32,
        new_target: u64,
    ) -> Result<()> {
        if index == 0 {
            self.first_ifd_offset = new_target;
            self.format.write_header(io, new_target)
        } else if (index as usize) == self.main_offsets.len()
            && let Some(cached_next_field) = self.last_main_next_ifd_field_offset
        {
            self.format
                .write_pointer_at(io, cached_next_field, new_target)
        } else {
            let prev_off = self.main_offsets.get((index - 1) as usize).ok_or_else(|| {
                TiffError::OutOfBounds(format!("missing predecessor for dir {index}"))
            })?;
            let prev_parsed =
                read_ifd_at(io, self.format, prev_off, &self.tracker, &self.read_opts)?;
            self.format
                .write_pointer_at(io, prev_parsed.next_ifd_field_offset, new_target)
        }
    }

    fn flush_current_keep_slot(
        &mut self,
        io: &mut dyn TiffIo,
        force_relocate: bool,
    ) -> Result<u64> {
        self.require_writable()?;
        let _ = self.active_dir()?;
        let mut active = self.current.take().expect("active_dir verified Some");

        let res = (|| -> Result<u64> {
            match active.slot.clone() {
                DirSlot::NewMain => {
                    self.ensure_main_chain_up_to(io, None)?;
                    if self.last_main_next_ifd != 0 {
                        return Err(TiffError::CorruptIfd(format!(
                            "cannot append directory to broken IFD chain (dangling next_ifd={})",
                            self.last_main_next_ifd
                        )));
                    }
                    let new_index = u32::try_from(self.main_offsets.len())
                        .map_err(|_| TiffError::Overflow("directory index exceeds u32"))?;
                    self.reserve_main_chain_slot()?;
                    let eof = io.len()?;
                    let written = write_ifd_at_budgeted(
                        io,
                        self.format,
                        eof,
                        &active.ifd,
                        0,
                        Some(&self.tracker),
                    )?;
                    let off = written.offset;
                    let next_field_off = written.next_ifd_field_offset;
                    self.patch_main_predecessor(io, new_index, off)?;
                    self.main_offsets.push(off, &self.tracker)?;
                    self.main_visited.insert(off, &self.tracker)?;
                    self.last_main_next_ifd = 0;
                    self.last_main_next_ifd_field_offset = Some(next_field_off);
                    self.main_chain_complete = true;
                    active.slot = DirSlot::Main {
                        index: new_index,
                        offset: off,
                        next_ifd: 0,
                        written,
                    };
                    Ok(off)
                }
                DirSlot::Main {
                    index,
                    offset: old_off,
                    next_ifd,
                    mut written,
                } => {
                    if !force_relocate
                        && try_update_ifd_in_place_returning_budgeted(
                            io,
                            self.format,
                            &mut written,
                            &active.ifd,
                            next_ifd,
                            Some(&self.tracker),
                        )?
                    {
                        active.slot = DirSlot::Main {
                            index,
                            offset: old_off,
                            next_ifd,
                            written,
                        };
                        Ok(old_off)
                    } else {
                        let eof = io.len()?;
                        let new_written = write_ifd_at_budgeted(
                            io,
                            self.format,
                            eof,
                            &active.ifd,
                            next_ifd,
                            Some(&self.tracker),
                        )?;
                        let new_off = new_written.offset;
                        let new_next_field = new_written.next_ifd_field_offset;
                        self.patch_main_predecessor(io, index, new_off)?;
                        self.main_offsets.set(index as usize, new_off);
                        self.main_visited.replace(old_off, new_off, &self.tracker)?;
                        if (index as usize) + 1 == self.main_offsets.len() {
                            self.last_main_next_ifd_field_offset = Some(new_next_field);
                        }
                        active.slot = DirSlot::Main {
                            index,
                            offset: new_off,
                            next_ifd,
                            written: new_written,
                        };
                        Ok(new_off)
                    }
                }
                DirSlot::Custom {
                    offset: old_off,
                    next_ifd,
                    mut written,
                } => {
                    if !force_relocate
                        && let Some(ref mut w) = written
                        && try_update_ifd_in_place_returning_budgeted(
                            io,
                            self.format,
                            w,
                            &active.ifd,
                            next_ifd,
                            Some(&self.tracker),
                        )?
                    {
                        active.slot = DirSlot::Custom {
                            offset: old_off,
                            next_ifd,
                            written,
                        };
                        Ok(old_off)
                    } else {
                        let eof = io.len()?;
                        let new_written = write_ifd_at_budgeted(
                            io,
                            self.format,
                            eof,
                            &active.ifd,
                            next_ifd,
                            Some(&self.tracker),
                        )?;
                        let new_off = new_written.offset;
                        active.slot = DirSlot::Custom {
                            offset: new_off,
                            next_ifd,
                            written: Some(new_written),
                        };
                        Ok(new_off)
                    }
                }
            }
        })();

        match res {
            Ok(offset) => {
                active.non_strile_dirty = false;
                active.strile_dirty = false;
                self.current = Some(active);
                Ok(offset)
            }
            Err(e) => {
                self.current = Some(active);
                Err(e)
            }
        }
    }

    fn write_directory(&mut self, io: &mut dyn TiffIo) -> Result<u64> {
        let off = self.flush_current_keep_slot(io, false)?;
        self.reset_to_new_main();
        Ok(off)
    }

    fn write_custom_directory(&mut self, io: &mut dyn TiffIo) -> Result<u64> {
        self.require_writable()?;
        let cur = self.active_dir()?;
        if !matches!(cur.slot, DirSlot::Custom { .. }) {
            return Err(TiffError::InvalidParameter(
                "write_custom_directory requires an active custom/SubIFD directory".into(),
            ));
        }
        let off = self.flush_current_keep_slot(io, false)?;
        self.reset_to_new_main();
        Ok(off)
    }

    fn unlink_directory(&mut self, io: &mut dyn TiffIo, dir_index: u32) -> Result<()> {
        self.require_writable()?;
        self.ensure_main_chain_up_to(io, None)?;
        let idx = dir_index as usize;
        let Some(target_off) = self.main_offsets.get(idx) else {
            return Err(TiffError::OutOfBounds(format!(
                "cannot unlink missing directory index {dir_index}"
            )));
        };
        let target = read_ifd_at(io, self.format, target_off, &self.tracker, &self.read_opts)?;
        self.patch_main_predecessor(io, dir_index, target.next_ifd)?;
        self.main_offsets.remove(idx);
        self.main_visited.remove(target_off);
        self.last_main_next_ifd_field_offset = None;
        if idx == self.main_offsets.len() {
            self.last_main_next_ifd = target.next_ifd;
        }

        if let Some(ActiveDirectory {
            slot: DirSlot::Main {
                index, next_ifd, ..
            },
            ..
        }) = &mut self.current
        {
            if *index == dir_index {
                self.current = None;
                self.clear_sub_visited();
                self.deferred_placeholder_res.release_all();
                self.strile_tags_res.release_all();
                self.current_payload_res.release_all();
            } else {
                if *index > dir_index {
                    *index -= 1;
                }
                *next_ifd = self.main_offsets.get((*index as usize) + 1).unwrap_or(0);
            }
        }
        Ok(())
    }

    fn unlink_directory_one_based(&mut self, io: &mut dyn TiffIo, dirnum: u32) -> Result<()> {
        if dirnum == 0 {
            return Err(TiffError::InvalidParameter(
                "TIFFUnlinkDirectory numbers the first directory starting at 1, not 0".into(),
            ));
        }
        self.unlink_directory(io, dirnum - 1)
    }

    fn defer_strile_array_writing(&mut self, kind: StrileKind, count: usize) -> Result<()> {
        self.require_writable()?;
        let is_bigtiff = self.format.is_bigtiff();
        let elem_bytes = if is_bigtiff { 8u64 } else { 4u64 };
        let single_bytes = u64::try_from(count)
            .ok()
            .and_then(|c| c.checked_mul(elem_bytes))
            .ok_or(TiffError::Overflow("deferred strile array byte size"))?;
        let alloc_bytes = single_bytes
            .checked_mul(2)
            .ok_or(TiffError::Overflow("deferred strile array byte size"))?;
        let on_disk = {
            let cur = self
                .current
                .as_ref()
                .ok_or_else(|| TiffError::InvalidParameter("no active directory".into()))?;
            matches!(
                cur.slot,
                DirSlot::Main { .. }
                    | DirSlot::Custom {
                        written: Some(_),
                        ..
                    }
            )
        };
        if on_disk {
            return Err(TiffError::InvalidParameter(
                "defer_strile_array_writing must be called before writing the directory".into(),
            ));
        }
        self.tracker.check_single(single_bytes)?;
        let prev_bytes = self.deferred_placeholder_res.bytes();
        self.deferred_placeholder_res
            .resize_aggregate(alloc_bytes)?;
        let cur = self
            .current
            .as_mut()
            .expect("active directory checked above");
        if let Err(err) = apply_deferred_strile_placeholders(&mut cur.ifd, is_bigtiff, kind, count)
        {
            if prev_bytes == 0
                || self
                    .deferred_placeholder_res
                    .resize_aggregate(prev_bytes)
                    .is_err()
            {
                self.deferred_placeholder_res.release_all();
            }
            return Err(err);
        }
        cur.deferred_kind = Some(kind);
        cur.non_strile_dirty = true;
        Ok(())
    }

    fn write_strile_payload(
        &mut self,
        io: &mut dyn TiffIo,
        strile_index: usize,
        data: &[u8],
    ) -> Result<u64> {
        self.require_writable()?;
        let is_bigtiff = self.format.is_bigtiff();
        let raw_off = io.len()?;
        let aligned_off = if (raw_off & 1) != 0 {
            raw_off
                .checked_add(1)
                .ok_or(TiffError::Overflow("stream offset alignment overflow"))?
        } else {
            raw_off
        };
        let bc = data.len() as u64;
        {
            let cur = self.active_dir()?;
            let kind = if cur.ifd.contains(tag::TILE_OFFSETS) {
                StrileKind::Tiles
            } else if cur.ifd.contains(tag::STRIP_OFFSETS) {
                StrileKind::Strips
            } else {
                return Err(TiffError::InvalidParameter(
                    "directory has no StripOffsets or TileOffsets array".into(),
                ));
            };
            let (off_tag, bc_tag) = kind.tag_pair();
            validate_strile_slot(
                &cur.ifd,
                off_tag,
                strile_index,
                aligned_off,
                is_bigtiff,
                "Classic strile offset exceeds u32",
            )?;
            validate_strile_slot(
                &cur.ifd,
                bc_tag,
                strile_index,
                bc,
                is_bigtiff,
                "Classic strile bytecount exceeds u32",
            )?;
        }
        let write_off = io.append_aligned(data)?;
        self.set_strile_entry(strile_index, write_off, bc)?;
        Ok(write_off)
    }

    fn set_strile_entry(
        &mut self,
        strile_index: usize,
        offset: u64,
        byte_count: u64,
    ) -> Result<()> {
        self.require_writable()?;
        let is_bigtiff = self.format.is_bigtiff();
        let cur = self.active_dir_mut()?;
        let kind = if cur.ifd.contains(tag::TILE_OFFSETS) {
            StrileKind::Tiles
        } else if cur.ifd.contains(tag::STRIP_OFFSETS) {
            StrileKind::Strips
        } else {
            return Err(TiffError::InvalidParameter(
                "directory has no StripOffsets or TileOffsets array".into(),
            ));
        };
        let (off_tag, bc_tag) = kind.tag_pair();
        set_strile_val_at(
            &mut cur.ifd,
            off_tag,
            strile_index,
            offset,
            is_bigtiff,
            "Classic strile offset exceeds u32",
        )?;
        set_strile_val_at(
            &mut cur.ifd,
            bc_tag,
            strile_index,
            byte_count,
            is_bigtiff,
            "Classic strile bytecount exceeds u32",
        )?;
        cur.strile_dirty = true;
        Ok(())
    }

    fn force_strile_array_writing(&mut self, io: &mut dyn TiffIo) -> Result<StrileKind> {
        self.require_writable()?;
        let cur = Self::active_dir_ref(self.current.as_ref())?;
        if cur.non_strile_dirty {
            return Err(TiffError::InvalidParameter(
                "directory has non-strile changes; call rewrite_directory() instead".into(),
            ));
        }
        let (DirSlot::Main { written, .. }
        | DirSlot::Custom {
            written: Some(written),
            ..
        }) = &cur.slot
        else {
            return Err(TiffError::InvalidParameter(
                "directory has not been written to disk yet".into(),
            ));
        };
        let kind = patch_strile_arrays_from_ifd(io, self.format, written, &cur.ifd)?;
        self.current
            .as_mut()
            .expect("active directory checked")
            .strile_dirty = false;
        Ok(kind)
    }

    fn strile_field_entry(&self, index: usize, want_offset: bool) -> Result<u64> {
        let ifd = &self.active_dir()?.ifd;
        let tag_id = if ifd.contains(tag::TILE_OFFSETS) {
            if want_offset {
                tag::TILE_OFFSETS
            } else {
                tag::TILE_BYTE_COUNTS
            }
        } else if want_offset {
            tag::STRIP_OFFSETS
        } else {
            tag::STRIP_BYTE_COUNTS
        };
        let vals = ifd
            .get(tag_id)
            .and_then(TagValue::as_u64_vec)
            .ok_or(TiffError::InvalidTag(tag_id))?;
        vals.get(index)
            .copied()
            .ok_or_else(|| TiffError::OutOfBounds(format!("strile index {index} out of bounds")))
    }

    pub(crate) fn current_ifd(&self) -> Option<&Ifd> {
        self.current.as_ref().map(|a| &a.ifd)
    }

    pub(crate) fn active_written_ifd(&self) -> Option<&WrittenIfd> {
        match &self.current {
            Some(ActiveDirectory {
                slot:
                    DirSlot::Main { written, .. }
                    | DirSlot::Custom {
                        written: Some(written),
                        ..
                    },
                ..
            }) => Some(written),
            _ => None,
        }
    }

    pub(crate) fn has_disk_entry(&self, tag_id: u16) -> bool {
        self.current
            .as_ref()
            .is_some_and(|a| a.ifd.contains(tag_id))
            || self
                .active_written_ifd()
                .is_some_and(|w| w.entries.iter().any(|e| e.tag == tag_id))
    }

    fn find_written_entry(&self, tag_id: u16) -> Option<&EntryWriteRecord> {
        self.active_written_ifd()?
            .entries
            .iter()
            .find(|e| e.tag == tag_id)
    }

    pub(crate) fn read_single_strile_entry_from_disk(
        &self,
        io: &dyn TiffIo,
        tag_id: u16,
        strile_idx: u32,
    ) -> Result<Option<u64>> {
        if let Some(val) = self.current.as_ref().and_then(|a| a.ifd.get(tag_id)) {
            return Ok(read_tag_value_elem_at(val, strile_idx as usize));
        }
        let Some(rec) = self.find_written_entry(tag_id) else {
            return Ok(None);
        };
        if u64::from(strile_idx) >= rec.count {
            return Err(TiffError::OutOfBounds(format!(
                "strile index {strile_idx} out of bounds (count={})",
                rec.count
            )));
        }
        let width = u64::from(rec.data_type.byte_width());
        if width == 0 {
            return Err(TiffError::InvalidDataType(rec.data_type.as_u16()));
        }
        let base_off = rec
            .out_of_line
            .map_or(rec.value_field_offset, |(off, _)| off);
        let elem_off = base_off
            .checked_add(u64::from(strile_idx) * width)
            .ok_or(TiffError::Overflow("deferred strile entry offset"))?;
        let w_usize = usize::from(rec.data_type.byte_width());
        let mut stack_buf = [0u8; 8];
        let raw = if let Some(mapped) = io.mapped_slice(elem_off, w_usize) {
            mapped
        } else {
            io.read_at(elem_off, &mut stack_buf[..w_usize])?;
            &stack_buf[..w_usize]
        };
        let order = self.format.byte_order;
        let decoded = match rec.data_type {
            crate::common::TiffDataType::Byte => u64::from(raw[0]),
            crate::common::TiffDataType::Short => u64::from(order.read_u16([raw[0], raw[1]])),
            crate::common::TiffDataType::Long | crate::common::TiffDataType::Ifd => {
                u64::from(order.read_u32([raw[0], raw[1], raw[2], raw[3]]))
            }
            crate::common::TiffDataType::Long8 | crate::common::TiffDataType::Ifd8 => order
                .read_u64([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]),
            other => return Err(TiffError::InvalidDataType(other.as_u16())),
        };
        Ok(Some(decoded))
    }

    pub(crate) fn read_full_strile_tag_from_disk(
        &self,
        io: &dyn TiffIo,
        tag_id: u16,
    ) -> Result<Option<Vec<u64>>> {
        if let Some(val) = self.current.as_ref().and_then(|a| a.ifd.get(tag_id)) {
            return Ok(val.as_u64_vec());
        }
        let Some(rec) = self.find_written_entry(tag_id) else {
            return Ok(None);
        };
        let count_usize =
            usize::try_from(rec.count).map_err(|_| TiffError::Overflow("strile tag count"))?;
        let width = rec.data_type.byte_width();
        if width == 0 {
            return Err(TiffError::InvalidDataType(rec.data_type.as_u16()));
        }
        let total_bytes = rec
            .count
            .checked_mul(u64::from(width))
            .ok_or(TiffError::Overflow("strile tag byte size"))?;
        let total_usize = u64_to_usize!(total_bytes, "strile tag byte size");
        let out_bytes = rec
            .count
            .checked_mul(core::mem::size_of::<u64>() as u64)
            .ok_or(TiffError::Overflow("strile u64 buffer size"))?;
        let _out_res = self.tracker.try_alloc(out_bytes)?;
        let mut out = Vec::new();
        try_reserve_exact_bytes(&mut out, count_usize, out_bytes)?;

        let base_off = rec
            .out_of_line
            .map_or(rec.value_field_offset, |(off, _)| off);
        let owned_buf: Option<(Vec<u8>, AllocReservation<'_>)>;
        let raw: &[u8] = if let Some(mapped) = io.mapped_slice(base_off, total_usize) {
            mapped
        } else {
            let scratch_res = self.tracker.try_alloc(total_bytes)?;
            let mut buf = Vec::new();
            try_reserve_exact_bytes(&mut buf, total_usize, total_bytes)?;
            buf.resize(total_usize, 0);
            io.read_at(base_off, &mut buf)?;
            owned_buf = Some((buf, scratch_res));
            &owned_buf.as_ref().expect("just initialized").0
        };

        let order = self.format.byte_order;
        match rec.data_type {
            crate::common::TiffDataType::Byte => {
                out.extend(raw.iter().map(|&b| u64::from(b)));
            }
            crate::common::TiffDataType::Short => {
                for c in raw.chunks_exact(2) {
                    out.push(u64::from(order.read_u16([c[0], c[1]])));
                }
            }
            crate::common::TiffDataType::Long | crate::common::TiffDataType::Ifd => {
                for c in raw.chunks_exact(4) {
                    out.push(u64::from(order.read_u32([c[0], c[1], c[2], c[3]])));
                }
            }
            crate::common::TiffDataType::Long8 | crate::common::TiffDataType::Ifd8 => {
                for c in raw.chunks_exact(8) {
                    out.push(order.read_u64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
                }
            }
            other => return Err(TiffError::InvalidDataType(other.as_u16())),
        }
        Ok(Some(out))
    }
}

fn validate_strile_slot(
    ifd: &Ifd,
    tag_id: u16,
    strile_index: usize,
    value: u64,
    is_bigtiff: bool,
    overflow_msg: &'static str,
) -> Result<()> {
    let val = ifd.get(tag_id).ok_or(TiffError::InvalidTag(tag_id))?;
    let (len, check_u32) = match val {
        TagValue::Long8(v) | TagValue::Ifd8(v) => (v.len(), false),
        TagValue::Long(v) | TagValue::Ifd(v) => (v.len(), true),
        TagValue::Short(v) => (v.len(), true),
        _ => return Err(TiffError::InvalidTag(tag_id)),
    };
    if strile_index >= len {
        return Err(TiffError::OutOfBounds(format!(
            "strile index {strile_index} out of bounds ({len})"
        )));
    }
    if check_u32 && !is_bigtiff && u32::try_from(value).is_err() {
        return Err(TiffError::Overflow(overflow_msg));
    }
    Ok(())
}

fn set_strile_val_at(
    ifd: &mut Ifd,
    tag_id: u16,
    strile_index: usize,
    value: u64,
    is_bigtiff: bool,
    overflow_msg: &'static str,
) -> Result<()> {
    let val = ifd.get_mut(tag_id).ok_or(TiffError::InvalidTag(tag_id))?;
    match val {
        TagValue::Long8(vec) | TagValue::Ifd8(vec) => {
            let len = vec.len();
            let slot = vec.get_mut(strile_index).ok_or_else(|| {
                TiffError::OutOfBounds(format!("strile index {strile_index} out of bounds ({len})"))
            })?;
            *slot = value;
            Ok(())
        }
        TagValue::Long(vec) | TagValue::Ifd(vec) => {
            let len = vec.len();
            if strile_index >= len {
                return Err(TiffError::OutOfBounds(format!(
                    "strile index {strile_index} out of bounds ({len})"
                )));
            }
            if let Ok(v32) = u32::try_from(value) {
                vec[strile_index] = v32;
                Ok(())
            } else if is_bigtiff {
                let mut promoted: Vec<u64> = vec.iter().map(|&x| u64::from(x)).collect();
                promoted[strile_index] = value;
                *val = TagValue::Long8(promoted);
                Ok(())
            } else {
                Err(TiffError::Overflow(overflow_msg))
            }
        }
        TagValue::Short(vec) => {
            let len = vec.len();
            if strile_index >= len {
                return Err(TiffError::OutOfBounds(format!(
                    "strile index {strile_index} out of bounds ({len})"
                )));
            }
            if let Ok(v16) = u16::try_from(value) {
                vec[strile_index] = v16;
                Ok(())
            } else if let Ok(v32) = u32::try_from(value) {
                let mut promoted: Vec<u32> = vec.iter().map(|&x| u32::from(x)).collect();
                promoted[strile_index] = v32;
                *val = TagValue::Long(promoted);
                Ok(())
            } else if is_bigtiff {
                let mut promoted: Vec<u64> = vec.iter().map(|&x| u64::from(x)).collect();
                promoted[strile_index] = value;
                *val = TagValue::Long8(promoted);
                Ok(())
            } else {
                Err(TiffError::Overflow(overflow_msg))
            }
        }
        _ => Err(TiffError::InvalidTag(tag_id)),
    }
}

fn read_tag_value_elem_at(val: &TagValue, idx: usize) -> Option<u64> {
    match val {
        TagValue::Byte(v) => v.get(idx).map(|&x| u64::from(x)),
        TagValue::Short(v) => v.get(idx).map(|&x| u64::from(x)),
        TagValue::Long(v) | TagValue::Ifd(v) => v.get(idx).map(|&x| u64::from(x)),
        TagValue::Long8(v) | TagValue::Ifd8(v) => v.get(idx).copied(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemIo;

    struct NonMmapIo(MemIo);

    impl TiffIo for NonMmapIo {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            self.0.read_at(offset, buf)
        }
        fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
            self.0.write_at(offset, buf)
        }
        fn len(&self) -> Result<u64> {
            self.0.len()
        }
        fn truncate(&mut self, len: u64) -> Result<()> {
            self.0.truncate(len)
        }
        fn flush(&mut self) -> Result<()> {
            self.0.flush()
        }
    }

    #[test]
    fn test_ifd_file_deferred_disk_helpers_and_budgets() {
        let opts = OpenOptions {
            max_single_mem_alloc: Some(64 * 1024),
            max_cumulated_mem_alloc: Some(64 * 1024),
            ..Default::default()
        };
        let mut file = IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
        let _ = file.io_mut();
        assert_eq!(file.current_directory(), None);
        assert!(
            file.defer_strile_array_writing(StrileKind::Strips, 100_000)
                .is_err()
        );
        file.defer_strile_array_writing(StrileKind::Strips, 4)
            .unwrap();
        file.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![16]))
            .unwrap();
        file.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![16]))
            .unwrap();
        for i in 0..4usize {
            file.write_strile_payload(i, &[u8::try_from(i).unwrap(); 8])
                .unwrap();
        }
        file.checkpoint_directory().unwrap();
        assert_eq!(file.current_directory(), Some(0));
        assert!(file.active_written_ifd().is_some());
        assert!(
            file.defer_strile_array_writing(StrileKind::Strips, 4)
                .is_err()
        );
        assert!(file.has_disk_entry(tag::STRIP_OFFSETS));

        let io_bytes = file.into_io().into_vec();
        let ro_opts = IfdReadOptions {
            defer_strile_load: true,
            ..Default::default()
        };
        let ro_file =
            IfdFile::open(MemIo::read_only(io_bytes.clone()), false, &opts, &ro_opts).unwrap();
        assert!(ro_file.has_disk_entry(tag::STRIP_OFFSETS));
        assert!(
            ro_file
                .current_ifd()
                .unwrap()
                .get(tag::STRIP_OFFSETS)
                .is_none()
        );
        let off2 = ro_file
            .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 2)
            .unwrap()
            .unwrap();
        assert!(off2 >= 8);
        assert!(
            ro_file
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 99)
                .is_err()
        );
        let full = ro_file
            .read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
            .unwrap()
            .unwrap();
        assert_eq!(full, vec![8, 8, 8, 8]);

        // Tight AllocTracker during open rejects directory / tree allocation
        let tight = OpenOptions {
            max_single_mem_alloc: Some(8),
            max_cumulated_mem_alloc: Some(8),
            ..Default::default()
        };
        let tight_tracker = AllocTracker::new(&tight);
        assert!(
            read_ifd_tree(
                &MemIo::read_only(io_bytes),
                ContainerFormat::classic_le(),
                8,
                &tight_tracker,
                &IfdReadOptions::default(),
            )
            .is_err()
        );

        // Restore classic_bytes fixture for read_tag_value_elem_at & non-mmap read_single/read_full strile disk paths.
        let mut wf = IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
        wf.set_tag(tag::BITS_PER_SAMPLE, TagValue::Short(vec![8]))
            .unwrap();
        // > 4 bytes per array so Classic TIFF writes StripOffsets/StripByteCounts out-of-line
        // and defer_strile_load actually defers them.
        wf.set_tag(
            tag::STRIP_OFFSETS,
            TagValue::Long(vec![100, 200, 300, 400, 500, 600]),
        )
        .unwrap();
        wf.set_tag(
            tag::STRIP_BYTE_COUNTS,
            TagValue::Byte(vec![8, 9, 10, 11, 12, 13]),
        )
        .unwrap();
        wf.set_tag(tag::SOFTWARE, TagValue::ascii("tree").unwrap())
            .unwrap();
        wf.checkpoint_directory().unwrap();
        let classic_bytes = wf.into_io().into_vec();

        // Non-deferred open exercises read_tag_value_elem_at (Byte/Short/Long/Ascii).
        let nd_classic = IfdFile::open(
            MemIo::read_only(classic_bytes.clone()),
            false,
            &opts,
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            nd_classic
                .read_single_strile_entry_from_disk(tag::BITS_PER_SAMPLE, 0)
                .unwrap(),
            Some(8)
        );
        assert_eq!(
            nd_classic
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 1)
                .unwrap(),
            Some(200)
        );
        assert_eq!(
            nd_classic
                .read_single_strile_entry_from_disk(tag::STRIP_BYTE_COUNTS, 2)
                .unwrap(),
            Some(10)
        );
        assert_eq!(
            nd_classic
                .read_single_strile_entry_from_disk(tag::SOFTWARE, 0)
                .unwrap(),
            None
        );

        // Deferred non-mmap open exercises read_single/full_strile_tag_from_disk Byte/Long paths + io helpers.
        let mut nm_test = NonMmapIo(MemIo::read_only(classic_bytes.clone()));
        assert!(nm_test.write_at(0, &[1]).is_err());
        assert!(nm_test.truncate(0).is_err());
        nm_test.flush().unwrap();
        let def_nm = IfdFile::open(nm_test, false, &opts, &ro_opts).unwrap();
        assert_eq!(
            def_nm
                .read_single_strile_entry_from_disk(tag::STRIP_BYTE_COUNTS, 3)
                .unwrap(),
            Some(11)
        );
        assert_eq!(
            def_nm
                .read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
                .unwrap(),
            Some(vec![8, 9, 10, 11, 12, 13])
        );
        assert_eq!(
            def_nm
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 2)
                .unwrap(),
            Some(300)
        );
        assert_eq!(
            def_nm
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap(),
            Some(vec![100, 200, 300, 400, 500, 600])
        );

        // Classic deferred Short array (> 4 bytes) + mmap read_full_strile_tag_from_disk.
        let mut wf_s = IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
        wf_s.set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![10, 20, 30]))
            .unwrap();
        wf_s.set_tag(tag::STRIP_BYTE_COUNTS, TagValue::Short(vec![5, 6, 7]))
            .unwrap();
        wf_s.checkpoint_directory().unwrap();
        let classic_short = wf_s.into_io().into_vec();
        let def_s_mmap = IfdFile::open(
            MemIo::read_only(classic_short.clone()),
            false,
            &opts,
            &ro_opts,
        )
        .unwrap();
        assert_eq!(
            def_s_mmap
                .read_single_strile_entry_from_disk(tag::STRIP_BYTE_COUNTS, 1)
                .unwrap(),
            Some(6)
        );
        assert_eq!(
            def_s_mmap
                .read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
                .unwrap(),
            Some(vec![5, 6, 7])
        );
        let def_s_nm = IfdFile::open(
            NonMmapIo(MemIo::read_only(classic_short)),
            false,
            &opts,
            &ro_opts,
        )
        .unwrap();
        assert_eq!(
            def_s_nm
                .read_single_strile_entry_from_disk(tag::STRIP_BYTE_COUNTS, 2)
                .unwrap(),
            Some(7)
        );
        assert_eq!(
            def_s_nm
                .read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
                .unwrap(),
            Some(vec![5, 6, 7])
        );

        // Classic deferred invalid Ascii strile tag -> InvalidDataType errors in both single & full.
        let mut wf_bad =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
        wf_bad
            .set_tag(tag::STRIP_OFFSETS, TagValue::ascii("123456").unwrap())
            .unwrap();
        wf_bad.checkpoint_directory().unwrap();
        let bad_bytes = wf_bad.into_io().into_vec();
        let err_mmap =
            IfdFile::open(MemIo::read_only(bad_bytes.clone()), false, &opts, &ro_opts).unwrap();
        assert!(
            err_mmap
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                .is_err()
        );
        assert!(
            err_mmap
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .is_err()
        );

        let err_nm = IfdFile::open(
            NonMmapIo(MemIo::read_only(bad_bytes)),
            false,
            &opts,
            &ro_opts,
        )
        .unwrap();
        assert!(
            err_nm
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                .is_err()
        );
        assert!(
            err_nm
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .is_err()
        );

        // BigTIFF > 8 bytes out-of-line Short & Byte & Long8 deferred reads.
        let mut bwf = IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &opts).unwrap();
        bwf.set_tag(
            tag::STRIP_OFFSETS,
            TagValue::Long8(vec![500, 600, 700, 800, 900, 1000]),
        )
        .unwrap();
        bwf.set_tag(
            tag::STRIP_BYTE_COUNTS,
            TagValue::Short(vec![16, 32, 48, 64, 80, 96]),
        )
        .unwrap();
        bwf.checkpoint_directory().unwrap();
        let big_bytes = bwf.into_io().into_vec();
        let nd_big = IfdFile::open(
            MemIo::read_only(big_bytes.clone()),
            false,
            &opts,
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            nd_big
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 1)
                .unwrap(),
            Some(600)
        );
        let def_big_mmap =
            IfdFile::open(MemIo::read_only(big_bytes.clone()), false, &opts, &ro_opts).unwrap();
        assert_eq!(
            def_big_mmap
                .read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
                .unwrap(),
            Some(vec![16, 32, 48, 64, 80, 96])
        );
        let def_big_nm = IfdFile::open(
            NonMmapIo(MemIo::read_only(big_bytes)),
            false,
            &opts,
            &ro_opts,
        )
        .unwrap();
        assert_eq!(
            def_big_nm
                .read_single_strile_entry_from_disk(tag::STRIP_BYTE_COUNTS, 0)
                .unwrap(),
            Some(16)
        );
        assert_eq!(
            def_big_nm
                .read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
                .unwrap(),
            Some(vec![16, 32, 48, 64, 80, 96])
        );
        assert_eq!(
            def_big_nm
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 1)
                .unwrap(),
            Some(600)
        );
        assert_eq!(
            def_big_nm
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap(),
            Some(vec![500, 600, 700, 800, 900, 1000])
        );

        // Tight AllocTracker budget on read_full_tree (L86-88) & ensure_main_chain_up_to (L821-828).
        for lim in [150u64, 300, 400, 500, 700] {
            let tiny_opts = OpenOptions {
                max_single_mem_alloc: Some(1 << 20),
                max_cumulated_mem_alloc: Some(lim),
                ..OpenOptions::default()
            };
            if let Ok(mut tiny_f) = IfdFile::open(
                MemIo::read_only(classic_bytes.clone()),
                false,
                &tiny_opts,
                &IfdReadOptions::default(),
            ) {
                let _ = tiny_f.number_of_directories();
                let _ = tiny_f.read_full_tree();
            }
        }
    }

    #[test]
    fn unit_read_strile_tags_from_disk_edge_cases() {
        let mut f = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        f.create_directory().unwrap();
        f.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![4]))
            .unwrap();
        f.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![2]))
            .unwrap();
        f.set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![16; 64]))
            .unwrap();
        f.set_tag(tag::SOFTWARE, TagValue::Ascii(b"bad\0".to_vec()))
            .unwrap();
        // Present in current_ifd -> Some(16), Some([16; 64]).
        assert_eq!(
            f.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                .unwrap(),
            Some(16)
        );
        assert_eq!(
            f.read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap(),
            Some(vec![16; 64])
        );
        // Absent tag -> None.
        assert_eq!(
            f.read_single_strile_entry_from_disk(tag::STRIP_BYTE_COUNTS, 0)
                .unwrap(),
            None
        );
        assert_eq!(
            f.read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
                .unwrap(),
            None
        );
        // Deferred on-disk reads via MemIo (`defer_strile_load: true`, count 64 -> out-of-line):
        f.set_tag(tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![4; 64]))
            .unwrap();
        f.write_directory().unwrap();
        let bytes = f.into_io().into_vec();
        let def_opts = crate::ifd::types::IfdReadOptions {
            defer_strile_load: true,
            ..crate::ifd::types::IfdReadOptions::default()
        };
        let mut r_def = IfdFile::open(
            MemIo::read_only(bytes),
            false,
            &OpenOptions::default(),
            &def_opts,
        )
        .unwrap();
        r_def.set_directory(0).unwrap();
        assert_eq!(
            r_def
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 1)
                .unwrap(),
            Some(16)
        );
        assert_eq!(
            r_def
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap()
                .map(|v| v.len()),
            Some(64)
        );
        assert!(
            r_def
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 99)
                .is_err()
        );
        // Also SOFTWARE Ascii in current_ifd -> as_u64_vec() returns None!
        assert_eq!(
            r_def.read_full_strile_tag_from_disk(tag::SOFTWARE).unwrap(),
            None
        );

        let mut nm_edit = NonMmapIo(MemIo::new());
        nm_edit.write_at(0, &[1, 2]).unwrap();
        nm_edit.truncate(1).unwrap();
        nm_edit.flush().unwrap();

        let mut f_mem_nm = IfdFile::open(
            NonMmapIo(MemIo::read_only(
                IfdFile::create(
                    MemIo::new(),
                    ContainerFormat::classic_le(),
                    &OpenOptions::default(),
                )
                .map(|mut wf| {
                    wf.create_directory().unwrap();
                    wf.set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![16; 64]))
                        .unwrap();
                    wf.write_directory().unwrap();
                    wf.into_io().into_vec()
                })
                .unwrap(),
            )),
            false,
            &OpenOptions::default(),
            &crate::ifd::types::IfdReadOptions::default(),
        )
        .unwrap();
        f_mem_nm.set_directory(0).unwrap();
        assert_eq!(
            f_mem_nm
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                .unwrap(),
            Some(16)
        );
        assert_eq!(
            f_mem_nm
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap()
                .map(|v| v.len()),
            Some(64)
        );
        assert_eq!(
            f_mem_nm
                .read_single_strile_entry_from_disk(tag::STRIP_BYTE_COUNTS, 0)
                .unwrap(),
            None
        );
        assert_eq!(
            f_mem_nm
                .read_full_strile_tag_from_disk(tag::STRIP_BYTE_COUNTS)
                .unwrap(),
            None
        );

        for (fmt, off_val) in [
            (ContainerFormat::classic_le(), TagValue::Byte(vec![17; 64])),
            (ContainerFormat::classic_le(), TagValue::Short(vec![19; 64])),
            (ContainerFormat::bigtiff_le(), TagValue::Long8(vec![23; 64])),
        ] {
            let mut tf = IfdFile::create(MemIo::new(), fmt, &OpenOptions::default()).unwrap();
            tf.create_directory().unwrap();
            tf.set_tag(tag::STRIP_OFFSETS, off_val).unwrap();
            tf.write_directory().unwrap();
            let raw = tf.into_io().into_vec();
            let mut r_mm = IfdFile::open(
                MemIo::read_only(raw.clone()),
                false,
                &OpenOptions::default(),
                &def_opts,
            )
            .unwrap();
            r_mm.set_directory(0).unwrap();
            assert!(
                r_mm.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                    .unwrap()
                    .is_some()
            );
            assert_eq!(
                r_mm.read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                    .unwrap()
                    .map(|v| v.len()),
                Some(64)
            );
            assert!(
                r_mm.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 99)
                    .is_err()
            );

            let mut r_nm = IfdFile::open(
                NonMmapIo(MemIo::read_only(raw.clone())),
                false,
                &OpenOptions::default(),
                &def_opts,
            )
            .unwrap();
            r_nm.set_directory(0).unwrap();
            assert!(
                r_nm.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                    .unwrap()
                    .is_some()
            );
            assert_eq!(
                r_nm.read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                    .unwrap()
                    .map(|v| v.len()),
                Some(64)
            );
            assert!(
                r_nm.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 99)
                    .is_err()
            );

            // Single-alloc budget fails on `out_bytes` (512), while cumulated budget allows `out_bytes`
            // on MemIo (mmap) and fails `scratch_res` (`total_bytes`) on NonMmapIo.
            let used_open = r_mm.tracker().used_bytes();
            let small_single = OpenOptions {
                max_single_mem_alloc: Some(400),
                ..OpenOptions::default()
            };
            let r_oom = IfdFile::open(
                MemIo::read_only(raw.clone()),
                false,
                &small_single,
                &def_opts,
            )
            .unwrap();
            assert!(
                r_oom
                    .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                    .is_err()
            );

            let cum_budget = OpenOptions {
                max_cumulated_mem_alloc: Some(used_open + 512 + 16),
                ..OpenOptions::default()
            };
            let r_mm_cum =
                IfdFile::open(MemIo::read_only(raw.clone()), false, &cum_budget, &def_opts)
                    .unwrap();
            assert_eq!(
                r_mm_cum
                    .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                    .unwrap()
                    .map(|v| v.len()),
                Some(64)
            );
            let r_nm_cum = IfdFile::open(
                NonMmapIo(MemIo::read_only(raw)),
                false,
                &cum_budget,
                &def_opts,
            )
            .unwrap();
            assert!(
                r_nm_cum
                    .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                    .is_err()
            );
        }

        // Deferred entry patched to dtype=NoType (0) with ignore_invalid_entries=true on MemIo & NonMmapIo.
        let nt_opts = OpenOptions::default();
        let mut wf_nt =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &nt_opts).unwrap();
        wf_nt
            .set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![10, 20, 30, 40]))
            .unwrap();
        wf_nt.checkpoint_directory().unwrap();
        let mut nt_bytes = wf_nt.into_io().into_vec();
        let ec_nt = usize::from(u16::from_le_bytes([nt_bytes[8], nt_bytes[9]]));
        assert_eq!(ec_nt, 1);
        assert_eq!(
            u16::from_le_bytes([nt_bytes[10], nt_bytes[11]]),
            tag::STRIP_OFFSETS
        );
        nt_bytes[12..14].copy_from_slice(&0u16.to_le_bytes());
        let ro_ignore_invalid = IfdReadOptions {
            defer_strile_load: true,
            ignore_invalid_entries: true,
            ..IfdReadOptions::default()
        };
        let f_nt_mm = IfdFile::open(
            MemIo::read_only(nt_bytes.clone()),
            false,
            &nt_opts,
            &ro_ignore_invalid,
        )
        .unwrap();
        assert_eq!(
            f_nt_mm
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                .unwrap(),
            None
        );
        assert_eq!(
            f_nt_mm
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap(),
            None
        );
        let f_nt_nm = IfdFile::open(
            NonMmapIo(MemIo::read_only(nt_bytes)),
            false,
            &nt_opts,
            &ro_ignore_invalid,
        )
        .unwrap();
        assert_eq!(
            f_nt_nm
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                .unwrap(),
            None
        );
        assert_eq!(
            f_nt_nm
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap(),
            None
        );

        // Custom directory active_written_ifd (L424) & read_tag_value_elem_at Ifd/Long8 (L1532-1533).
        let mut f_cust = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        f_cust.create_custom_directory().unwrap();
        let _ = f_cust.active_written_ifd();
        f_cust
            .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![1]))
            .unwrap();
        f_cust.checkpoint_directory().unwrap();
        assert!(f_cust.active_written_ifd().is_some());
        assert_eq!(read_tag_value_elem_at(&TagValue::Ifd(vec![5]), 0), Some(5));
        assert_eq!(
            read_tag_value_elem_at(&TagValue::Long8(vec![7]), 0),
            Some(7)
        );
    }

    #[test]
    fn test_wave3a_main_chain_compact_storage_and_io_tracker_order() {
        struct TrackerCheckIo {
            inner: MemIo,
            tracker_installed: bool,
            tracker_seen_on_first_rw: bool,
        }
        impl TrackerCheckIo {
            fn new(inner: MemIo) -> Self {
                Self {
                    inner,
                    tracker_installed: false,
                    tracker_seen_on_first_rw: false,
                }
            }
        }
        impl TiffIo for TrackerCheckIo {
            fn set_alloc_tracker(&mut self, _tracker: Arc<AllocTracker>) {
                self.tracker_installed = true;
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
                assert!(
                    self.tracker_installed,
                    "tracker must be installed before read_at"
                );
                self.inner.read_at(offset, buf)
            }
            fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
                if !self.tracker_seen_on_first_rw {
                    assert!(
                        self.tracker_installed,
                        "tracker must be installed before write_at"
                    );
                    self.tracker_seen_on_first_rw = true;
                }
                self.inner.write_at(offset, buf)
            }
            fn len(&self) -> Result<u64> {
                self.inner.len()
            }
            fn truncate(&mut self, len: u64) -> Result<()> {
                self.inner.truncate(len)
            }
            fn flush(&mut self) -> Result<()> {
                self.inner.flush()
            }
        }

        // Verify io.set_alloc_tracker happens before header write (create) and read (open_header_only)
        let mut created = IfdFile::create(
            TrackerCheckIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        for dir in 0..10u32 {
            created
                .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![100 + dir]))
                .unwrap();
            assert!(created.write_directory().unwrap() >= 8);
        }
        created.flush().unwrap();
        let raw_10 = created.into_io().inner.into_vec();

        let mut ro_hdr = IfdFile::open_header_only(
            TrackerCheckIo::new(MemIo::read_only(raw_10.clone())),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert!(ro_hdr.current_dir_offset() == 0);
        // Fast path set_directory(0) loads dir 0 in single pass without link pre-scan
        assert!(ro_hdr.set_directory(0).unwrap());
        assert_eq!(ro_hdr.number_of_directories().unwrap(), 10);
        assert!(!ro_hdr.set_directory(10).unwrap());

        // Relocate dir 0 when single vs unlink dir 0 of multi-dir
        let mut rw = IfdFile::open(
            MemIo::from_vec(raw_10),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        rw.set_tag(
            tag::IMAGE_DESCRIPTION,
            TagValue::ascii("relocated").unwrap(),
        )
        .unwrap();
        assert!(rw.checkpoint_directory().unwrap() >= 8);
        rw.unlink_directory_one_based(1).unwrap();
        assert_eq!(rw.number_of_directories().unwrap(), 9);
        assert!(rw.set_directory(0).unwrap());
        assert_eq!(
            rw.current_ifd().unwrap().get(tag::IMAGE_WIDTH),
            Some(&TagValue::Long(vec![101]))
        );

        // max_ifd_chain_len = Some(0) fails cleanly on dir 0 fast path
        let hdr_limit0 = IfdFile::open_header_only(
            MemIo::read_only(rw.into_io().into_vec()),
            false,
            &OpenOptions::default(),
            &IfdReadOptions {
                max_ifd_chain_len: Some(0),
                ..IfdReadOptions::default()
            },
        );
        let mut limit0_file = hdr_limit0.unwrap();
        assert!(limit0_file.set_directory(0).is_err());

        // Direct unit check on MainOffsets & MainVisited edge branches
        let t = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(1024),
            ..OpenOptions::default()
        });
        let mut offs = MainOffsets::new();
        assert!(offs.is_empty());
        assert_eq!(offs.get(0), None);
        offs.remove(0);
        offs.set(0, 99);
        offs.truncate(1);
        offs.push(10, &t).unwrap();
        assert_eq!(offs.get(0), Some(10));
        offs.set(0, 12);
        assert_eq!(offs.get(0), Some(12));
        offs.push(20, &t).unwrap();
        offs.push(30, &t).unwrap();
        offs.set(2, 32);
        assert_eq!(offs.get(2), Some(32));
        offs.truncate(2);
        assert_eq!(offs.len(), 2);
        offs.remove(0);
        assert_eq!(offs.get(0), Some(20));
        offs.remove(0);
        assert!(offs.is_empty());
        offs.push(5, &t).unwrap();
        offs.truncate(0);
        assert!(offs.is_empty());

        // MainOffsets >8 capped growth + tight fallback (L399)
        let t_grow = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(2048),
            max_cumulated_mem_alloc: Some(2048),
            ..OpenOptions::default()
        });
        let mut offs_big = MainOffsets::new();
        for i in 0..15u64 {
            offs_big.push(100 + i * 10, &t_grow).unwrap();
        }
        assert_eq!(offs_big.len(), 15);
        assert_eq!(offs_big.get(14), Some(240));

        let t_tiny_off = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(12),
            max_cumulated_mem_alloc: Some(12),
            ..OpenOptions::default()
        });
        let mut offs_tight = MainOffsets::new();
        offs_tight.push(10, &t_tiny_off).unwrap();
        offs_tight.push(20, &t_tiny_off).unwrap();
        assert!(offs_tight.push(30, &t_tiny_off).is_err());

        let mut vis = MainVisited::Empty;
        vis.remove(1);
        assert!(vis.insert(10, &t).unwrap());
        assert!(!vis.insert(10, &t).unwrap());
        assert!(vis.insert(20, &t).unwrap());
        assert!(!vis.insert(20, &t).unwrap());
        vis.remove(20);
        assert!(vis.insert(20, &t).unwrap());
        vis.replace(10, 15, &t).unwrap();
        let mut vis1 = MainVisited::One(7);
        vis1.remove(7);
        assert!(vis1.is_empty_for_test());

        // MainVisited >8 capped growth + One->Many tight fallback (L486) + Many reserve_many_slot fallback (L464-470)
        let t_vis_big = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        });
        let mut vis_big = MainVisited::Empty;
        for i in 0..30u64 {
            assert!(vis_big.insert(1000 + i * 8, &t_vis_big).unwrap());
        }
        vis_big.reserve_slot(&t_vis_big).unwrap();

        let t_vis_one = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(32),
            ..OpenOptions::default()
        });
        let mut vis_one_tight = MainVisited::One(1);
        assert!(vis_one_tight.insert(2, &t_vis_one).unwrap());
        let t_vis_zero = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            max_cumulated_mem_alloc: Some(16),
            ..OpenOptions::default()
        });
        let mut vis_one_err = MainVisited::One(1);
        assert_alloc_limit(vis_one_err.insert(2, &t_vis_zero));

        let t_vis_step = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(160),
            max_cumulated_mem_alloc: Some(160),
            ..OpenOptions::default()
        });
        let mut vis_step = MainVisited::Empty;
        let mut step_val = 10u64;
        while let Ok(inserted) = vis_step.insert(step_val, &t_vis_step) {
            assert!(inserted);
            step_val += 8;
        }
        assert_alloc_limit(vis_step.insert(step_val, &t_vis_step));
        assert!(step_val > 26);

        // reserve_tracker_bytes failure when res_op returns false & try_reserve_visited
        assert_alloc_limit(reserve_tracker_bytes(&t, 8, &mut || false));
        let mut hs = HashSet::new();
        assert_alloc_limit(try_reserve_visited(&mut hs, usize::MAX));

        // Empty TIFF open_header_only + set_directory(0) -> Ok(false) (L1022-1023)
        let mut empty_created = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        empty_created.flush().unwrap();
        let empty_raw = empty_created.into_io().into_vec();
        let mut empty_hdr = IfdFile::open_header_only(
            MemIo::read_only(empty_raw),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert!(!empty_hdr.set_directory(0).unwrap());

        // Single-dir TIFF fast path cycle check (L1031), patch_main_predecessor missing predecessor (L1215),
        // and NoType EntryWriteRecord width == 0 in strile disk helpers (L1605, L1652).
        let mut one_f = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        one_f
            .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![8]))
            .unwrap();
        let dir0_off = one_f.write_directory().unwrap();
        let one_raw = one_f.into_io().into_vec();
        let mut one_ro = IfdFile::open_header_only(
            MemIo::read_only(one_raw.clone()),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert!(
            one_ro
                .state
                .main_visited
                .insert(dir0_off, &one_ro.state.tracker)
                .unwrap()
        );
        assert_eq!(
            one_ro.set_directory(0),
            Err(TiffError::CycleDetected(dir0_off))
        );

        let mut one_rw = IfdFile::open(
            MemIo::from_vec(one_raw),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_oob(one_rw.state.patch_main_predecessor(&mut one_rw.io, 99, 128));
        assert!(one_rw.state.active_written_ifd_mut().is_some());
        one_rw
            .state
            .active_written_ifd_mut()
            .unwrap()
            .entries
            .push(EntryWriteRecord {
                tag: tag::STRIP_OFFSETS,
                data_type: crate::common::TiffDataType::NoType,
                count: 1,
                entry_file_offset: 10,
                value_field_offset: 18,
                out_of_line: None,
            });
        assert_invalid_dt(
            one_rw.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0),
            0,
        );
        assert_invalid_dt(one_rw.read_full_strile_tag_from_disk(tag::STRIP_OFFSETS), 0);
    }

    impl MainVisited {
        fn is_empty_for_test(&self) -> bool {
            matches!(self, Self::Empty)
        }
    }

    impl IfdFileState {
        fn active_written_ifd_mut(&mut self) -> Option<&mut WrittenIfd> {
            match &mut self.current {
                Some(ActiveDirectory {
                    slot:
                        DirSlot::Main { written, .. }
                        | DirSlot::Custom {
                            written: Some(written),
                            ..
                        },
                    ..
                }) => Some(written),
                _ => None,
            }
        }
    }

    fn assert_err_kind<T>(res: Result<T>, sample: &TiffError) {
        let err = res.err().expect("expected Err result");
        assert_eq!(
            core::mem::discriminant(&err),
            core::mem::discriminant(sample),
        );
    }

    fn assert_alloc_limit<T>(res: Result<T>) {
        assert_err_kind(
            res,
            &TiffError::AllocationLimitExceeded {
                requested: 0,
                limit: 0,
            },
        );
    }

    fn assert_oob<T>(res: Result<T>) {
        assert_err_kind(res, &TiffError::OutOfBounds(String::new()));
    }

    fn assert_overflow<T>(res: Result<T>) {
        assert_err_kind(res, &TiffError::Overflow(""));
    }

    fn assert_corrupt<T>(res: Result<T>) {
        assert_err_kind(res, &TiffError::CorruptIfd(String::new()));
    }

    fn assert_invalid_dt<T: core::fmt::Debug>(res: Result<T>, expected: u16) {
        assert_eq!(res.unwrap_err(), TiffError::InvalidDataType(expected));
    }

    struct SinkWriteIo;
    impl TiffIo for SinkWriteIo {
        fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<()> {
            Err(TiffError::Io("unread".into()))
        }
        fn write_at(&mut self, _offset: u64, _buf: &[u8]) -> Result<()> {
            Ok(())
        }
        fn len(&self) -> Result<u64> {
            Ok(u64::from(u32::MAX) + 16)
        }
        fn truncate(&mut self, _len: u64) -> Result<()> {
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct ReadFailAfterIo {
        inner: MemIo,
        fail_all_reads: core::sync::atomic::AtomicBool,
    }
    impl TiffIo for ReadFailAfterIo {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            if self
                .fail_all_reads
                .load(core::sync::atomic::Ordering::Relaxed)
            {
                return Err(TiffError::Io("injected read_at fault".into()));
            }
            self.inner.read_at(offset, buf)
        }
        fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
            self.inner.write_at(offset, buf)
        }
        fn len(&self) -> Result<u64> {
            self.inner.len()
        }
        fn truncate(&mut self, len: u64) -> Result<()> {
            self.inner.truncate(len)
        }
        fn flush(&mut self) -> Result<()> {
            self.inner.flush()
        }
    }

    #[test]
    fn test_ifd_tree_region_coverage_edges() {
        // 1. OOM guards on try_reserve_exact_bytes across IfdNode, u64, u8
        let oom = |elem_size: usize| -> usize { (isize::MAX as usize / elem_size) + 1 };
        assert_alloc_limit(try_reserve_exact_bytes(
            &mut Vec::<IfdNode>::new(),
            oom(size_of::<IfdNode>()),
            64,
        ));
        assert_alloc_limit(try_reserve_exact_bytes(&mut Vec::<u64>::new(), oom(8), 64));
        assert_alloc_limit(try_reserve_exact_bytes(&mut Vec::<u8>::new(), oom(1), 64));

        // 2. Classic u32 offset overflow in pointer helpers & write_node_recursive (L232, 244, 264, 268, 272, 278)
        let classic = ContainerFormat::classic_le();
        assert_overflow(pointer_tag_value(classic, &[u64::from(u32::MAX) + 1]));
        assert_overflow(long_pointer_tag_value(classic, u64::from(u32::MAX) + 1));

        let mut child_spec = IfdNodeSpec::default();
        child_spec
            .ifd
            .set(tag::IMAGE_WIDTH, TagValue::Long(vec![1]));
        let make_cursor = || u64::from(u32::MAX) + 16;

        let mut sink_io = SinkWriteIo;
        assert!(sink_io.read_at(0, &mut []).is_err());
        sink_io.write_at(0, &[]).unwrap();
        sink_io.truncate(0).unwrap();
        sink_io.flush().unwrap();
        let _ = sink_io.len().unwrap();

        let mut s_sub = IfdNodeSpec::default();
        s_sub.sub_ifds.push(child_spec.clone());
        assert_overflow(write_node_recursive(
            &mut sink_io,
            classic,
            &s_sub,
            0,
            &mut make_cursor(),
        ));

        let s_exif = IfdNodeSpec {
            exif_ifd: Some(Box::new(child_spec.clone())),
            ..Default::default()
        };
        assert_overflow(write_node_recursive(
            &mut sink_io,
            classic,
            &s_exif,
            0,
            &mut make_cursor(),
        ));

        let s_gps = IfdNodeSpec {
            gps_ifd: Some(Box::new(child_spec.clone())),
            ..Default::default()
        };
        assert_overflow(write_node_recursive(
            &mut sink_io,
            classic,
            &s_gps,
            0,
            &mut make_cursor(),
        ));

        let s_interop = IfdNodeSpec {
            interop_ifd: Some(Box::new(child_spec)),
            ..Default::default()
        };
        assert_overflow(write_node_recursive(
            &mut sink_io,
            classic,
            &s_interop,
            0,
            &mut make_cursor(),
        ));

        // 3. MainVisited::remove mismatch (L518), MainOffsets::reserve_slot & MainVisited::reserve_slot fail (L479, 894)
        let mut vis_miss = MainVisited::One(7);
        vis_miss.remove(99);
        assert!(!vis_miss.is_empty_for_test());

        let t_tiny = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4),
            max_cumulated_mem_alloc: Some(4),
            ..OpenOptions::default()
        });
        let t_ok = AllocTracker::new(&OpenOptions::default());
        let mut vis_full = MainVisited::Empty;
        let mut inserted = 0u64;
        loop {
            vis_full.insert(100 + inserted, &t_ok).unwrap();
            inserted += 1;
            if let MainVisited::Many(ref set) = vis_full
                && set.len() == set.capacity()
            {
                break;
            }
        }
        assert_alloc_limit(vis_full.reserve_slot(&t_tiny));

        let mut offs_full = MainOffsets::new();
        loop {
            offs_full.push(100, &t_ok).unwrap();
            if offs_full.rest.len() == offs_full.rest.capacity() && offs_full.rest.len() >= 2 {
                break;
            }
        }
        assert_alloc_limit(offs_full.reserve_slot(&t_tiny));

        // 4. ensure_main_chain_up_to reserve/insert tight tracker failure on 2-dir TIFF (L919, 920)
        let mut two_f = IfdFile::create(MemIo::new(), classic, &OpenOptions::default()).unwrap();
        for w in [8u32, 16u32] {
            two_f
                .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![w]))
                .unwrap();
            two_f.write_directory().unwrap();
        }
        let two_bytes = two_f.into_io().into_vec();
        let tiny_open = OpenOptions {
            max_single_mem_alloc: Some(128),
            max_cumulated_mem_alloc: Some(128),
            ..OpenOptions::default()
        };
        let mut two_hdr = IfdFile::open_header_only(
            MemIo::read_only(two_bytes.clone()),
            false,
            &tiny_open,
            &IfdReadOptions::default(),
        )
        .unwrap();
        let mut fast_hdr = IfdFile::open_header_only(
            MemIo::read_only(two_bytes),
            false,
            &tiny_open,
            &IfdReadOptions::default(),
        )
        .unwrap();
        fast_hdr.state.tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4),
            max_cumulated_mem_alloc: Some(4),
            ..OpenOptions::default()
        }));
        fast_hdr.state.main_visited = MainVisited::One(999);
        assert_alloc_limit(fast_hdr.set_directory(0));

        two_hdr.set_directory(0).unwrap();
        two_hdr.state.tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4),
            max_cumulated_mem_alloc: Some(4),
            ..OpenOptions::default()
        }));
        two_hdr.state.main_offsets = offs_full;
        two_hdr.state.main_visited = MainVisited::One(two_hdr.state.first_ifd_offset);
        let next_idx = u32::try_from(two_hdr.state.main_offsets.len()).unwrap();
        assert_alloc_limit(two_hdr.set_directory(next_idx));

        // 5. defer_strile_array_writing usize::MAX overflow (L1430) & read_tag_value_elem_at Long8 (L1779)
        let mut ov_def = IfdFile::create(MemIo::new(), classic, &OpenOptions::default()).unwrap();
        assert_overflow(ov_def.defer_strile_array_writing(StrileKind::Strips, usize::MAX));
        assert_eq!(
            read_tag_value_elem_at(&TagValue::Long8(vec![42]), 0),
            Some(42)
        );
        assert_eq!(
            read_tag_value_elem_at(&TagValue::Ifd8(vec![99]), 0),
            Some(99)
        );

        // 6. read_single_strile_entry_from_disk & read_full_strile_tag_from_disk non-mmap/read/overflow paths (L1612, 1618, 1657, 1662, 1678)
        let mut str_f = IfdFile::create(MemIo::new(), classic, &OpenOptions::default()).unwrap();
        str_f
            .set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![10, 20, 30, 40, 50]))
            .unwrap();
        str_f.write_directory().unwrap();
        let str_bytes = str_f.into_io().into_vec();

        let nm_str = IfdFile::open(
            NonMmapIo(MemIo::read_only(str_bytes.clone())),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(
            nm_str
                .read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 2)
                .unwrap(),
            Some(30)
        );
        assert_eq!(
            nm_str
                .read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .unwrap(),
            Some(vec![10, 20, 30, 40, 50])
        );

        let mut rf_f = IfdFile::open(
            ReadFailAfterIo {
                inner: MemIo::read_only(str_bytes),
                fail_all_reads: core::sync::atomic::AtomicBool::new(false),
            },
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        drop(rf_f.io.write_at(0, &[]));
        drop(rf_f.io.truncate(0));
        drop(rf_f.io.flush());
        rf_f.state
            .current
            .as_mut()
            .unwrap()
            .ifd
            .remove(tag::STRIP_OFFSETS);
        rf_f.io
            .fail_all_reads
            .store(true, core::sync::atomic::Ordering::Relaxed);
        assert!(
            rf_f.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 0)
                .is_err()
        );
        assert!(
            rf_f.read_full_strile_tag_from_disk(tag::STRIP_OFFSETS)
                .is_err()
        );

        {
            let rec = rf_f
                .state
                .active_written_ifd_mut()
                .unwrap()
                .entries
                .iter_mut()
                .find(|e| e.tag == tag::STRIP_OFFSETS)
                .unwrap();
            rec.data_type = crate::common::TiffDataType::Short;
            rec.count = (u64::MAX / 2) + 1;
            rec.out_of_line = Some((u64::MAX - 2, 16));
        }
        assert_overflow(rf_f.read_single_strile_entry_from_disk(tag::STRIP_OFFSETS, 2));
        assert_overflow(rf_f.read_full_strile_tag_from_disk(tag::STRIP_OFFSETS));
        {
            let rec = rf_f
                .state
                .active_written_ifd_mut()
                .unwrap()
                .entries
                .iter_mut()
                .find(|e| e.tag == tag::STRIP_OFFSETS)
                .unwrap();
            rec.data_type = crate::common::TiffDataType::Short;
            rec.count = (u64::MAX / 8) + 1;
        }
        assert_overflow(rf_f.read_full_strile_tag_from_disk(tag::STRIP_OFFSETS));
    }

    #[test]
    fn test_wave3a2_sub_visited_budget_chain_limit_and_placeholder_guard() {
        // 1. SAFE-S1T09-W3R-001: 100k SubIFD chain stops cleanly under 4 KiB cap & max_ifd_chain_len
        let mut raw = Vec::new();
        // Minimal Classic LE header pointing to main IFD0 at offset 8
        raw.extend_from_slice(b"II\x2a\x00");
        raw.extend_from_slice(&8u32.to_le_bytes());
        // Main IFD0 at offset 8: 1 entry (IMAGE_WIDTH = 1), next_ifd = 0
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&tag::IMAGE_WIDTH.to_le_bytes());
        raw.extend_from_slice(&4u16.to_le_bytes()); // LONG
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes()); // next_ifd = 0

        let sub_start = u32::try_from(raw.len()).unwrap();
        let chain_len = 100_000u32;
        let entry_sz = 18u32;
        for i in 0..chain_len {
            let next_off = if i + 1 < chain_len {
                sub_start + (i + 1) * entry_sz
            } else {
                0
            };
            raw.extend_from_slice(&1u16.to_le_bytes());
            raw.extend_from_slice(&tag::IMAGE_WIDTH.to_le_bytes());
            raw.extend_from_slice(&4u16.to_le_bytes());
            raw.extend_from_slice(&1u32.to_le_bytes());
            raw.extend_from_slice(&1u32.to_le_bytes());
            raw.extend_from_slice(&next_off.to_le_bytes());
        }

        let cap_4k = OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        };
        let mut capped_file = IfdFile::open(
            MemIo::read_only(raw.clone()),
            false,
            &cap_4k,
            &IfdReadOptions::default(),
        )
        .unwrap();
        capped_file.set_sub_directory(u64::from(sub_start)).unwrap();
        let mut count = 1usize;
        while let Ok(true) = capped_file.next_directory() {
            count += 1;
        }
        assert_alloc_limit(capped_file.next_directory());
        assert!(count < 500, "should cap long before 100k, reached {count}");
        assert!(capped_file.tracker().used_bytes() <= 4096);
        assert!(capped_file.set_directory(0).unwrap());
        assert_eq!(capped_file.tracker().used_bytes(), 0);

        // max_ifd_chain_len: Some(10) stops at exactly 10 SubIFDs
        let mut lim10_file = IfdFile::open(
            MemIo::read_only(raw.clone()),
            false,
            &OpenOptions::default(),
            &IfdReadOptions {
                max_ifd_chain_len: Some(10),
                ..IfdReadOptions::default()
            },
        )
        .unwrap();
        lim10_file.set_sub_directory(u64::from(sub_start)).unwrap();
        let mut visited_10 = 1usize;
        while let Ok(true) = lim10_file.next_directory() {
            visited_10 += 1;
        }
        assert_corrupt(lim10_file.next_directory());
        assert_eq!(visited_10, 10);

        // SubIFD cycle detection + max_ifd_chain_len: Some(0)/Some(1) + failed read_ifd_at rollback
        assert_corrupt(IfdFile::open(
            MemIo::read_only(raw.clone()),
            false,
            &OpenOptions::default(),
            &IfdReadOptions {
                max_ifd_chain_len: Some(0),
                ..IfdReadOptions::default()
            },
        ));
        let mut lim1_file = IfdFile::open(
            MemIo::read_only(raw),
            false,
            &OpenOptions::default(),
            &IfdReadOptions {
                max_ifd_chain_len: Some(1),
                ..IfdReadOptions::default()
            },
        )
        .unwrap();
        lim1_file.set_sub_directory(u64::from(sub_start)).unwrap();
        assert_corrupt(lim1_file.next_directory());
        assert_corrupt(capped_file.set_sub_directory(999_999_999));
        assert_eq!(capped_file.tracker().used_bytes(), 0);

        // Self-cycling SubIFD + non-empty sub_visited rollback on broken SubIFD1
        let mut cyc = Vec::new();
        cyc.extend_from_slice(b"II\x2a\x00");
        cyc.extend_from_slice(&8u32.to_le_bytes());
        cyc.extend_from_slice(&1u16.to_le_bytes());
        cyc.extend_from_slice(&tag::IMAGE_WIDTH.to_le_bytes());
        cyc.extend_from_slice(&4u16.to_le_bytes());
        cyc.extend_from_slice(&1u32.to_le_bytes());
        cyc.extend_from_slice(&1u32.to_le_bytes());
        cyc.extend_from_slice(&8u32.to_le_bytes()); // points back to 8
        let mut cyc_file = IfdFile::open(
            MemIo::read_only(cyc),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        cyc_file.set_sub_directory(8).unwrap();
        assert_eq!(cyc_file.next_directory(), Err(TiffError::CycleDetected(8)));

        let mut broken_sub = Vec::new();
        broken_sub.extend_from_slice(b"II\x2a\x00");
        broken_sub.extend_from_slice(&8u32.to_le_bytes());
        broken_sub.extend_from_slice(&1u16.to_le_bytes());
        broken_sub.extend_from_slice(&tag::IMAGE_WIDTH.to_le_bytes());
        broken_sub.extend_from_slice(&4u16.to_le_bytes());
        broken_sub.extend_from_slice(&1u32.to_le_bytes());
        broken_sub.extend_from_slice(&1u32.to_le_bytes());
        broken_sub.extend_from_slice(&999_999_999u32.to_le_bytes());
        let mut brk_file = IfdFile::open(
            MemIo::read_only(broken_sub),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        brk_file.set_sub_directory(8).unwrap();
        assert_corrupt(brk_file.next_directory());

        // 2. SAFE-S1T14-W3R-003: persistent placeholder guard + release on commit/reset + count=0 rollback
        let def_opts = OpenOptions {
            max_single_mem_alloc: Some(16_384),
            max_cumulated_mem_alloc: Some(16_384),
            ..OpenOptions::default()
        };
        let mut def_f =
            IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &def_opts).unwrap();
        assert!(def_f.state.active_written_ifd_mut().is_none());
        assert!(
            def_f
                .defer_strile_array_writing(StrileKind::Strips, 0)
                .is_err()
        );
        assert_eq!(def_f.tracker().used_bytes(), 0);
        def_f
            .defer_strile_array_writing(StrileKind::Strips, 450)
            .unwrap();
        assert_eq!(def_f.tracker().used_bytes(), 450 * 16);
        // Rolling back with prev_bytes > 0 restores previous placeholder reservation.
        assert!(
            def_f
                .defer_strile_array_writing(StrileKind::Strips, 0)
                .is_err()
        );
        assert_eq!(def_f.tracker().used_bytes(), 450 * 16);
        assert!(
            def_f
                .defer_strile_array_writing(StrileKind::Strips, 1200)
                .is_err()
        );
        assert_eq!(def_f.tracker().used_bytes(), 450 * 16);
        def_f
            .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![1]))
            .unwrap();
        def_f.write_directory().unwrap();
        assert_eq!(def_f.tracker().used_bytes(), 0);

        // Unlink active deferred directory releases reservation
        def_f
            .defer_strile_array_writing(StrileKind::Strips, 450)
            .unwrap();
        def_f
            .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![1]))
            .unwrap();
        def_f.checkpoint_directory().unwrap();
        let after_cp_used = def_f.tracker().used_bytes();
        assert!(after_cp_used >= 450 * 16);
        assert_eq!(def_f.state.deferred_placeholder_res.bytes(), 450 * 16);
        def_f.unlink_directory(1).unwrap();
        assert_eq!(def_f.state.deferred_placeholder_res.bytes(), 0);
        assert_eq!(def_f.tracker().used_bytes(), after_cp_used - 450 * 16);

        // 3. S1-T09-CONF-W3A2-003: write_strile_payload validates before appending EOF bytes
        let mut no_striles =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &def_opts).unwrap();
        let base_len = no_striles.io().len().unwrap();
        assert!(no_striles.write_strile_payload(0, &[1, 2, 3, 4]).is_err());
        assert_eq!(no_striles.io().len().unwrap(), base_len);

        // Missing StripByteCounts / OOB index also fails before appending
        no_striles
            .set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![0]))
            .unwrap();
        assert!(no_striles.write_strile_payload(0, &[1, 2, 3, 4]).is_err());
        assert_eq!(no_striles.io().len().unwrap(), base_len);
        no_striles
            .set_tag(tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![0]))
            .unwrap();
        assert!(no_striles.write_strile_payload(1, &[1, 2, 3, 4]).is_err());
        assert_eq!(no_striles.io().len().unwrap(), base_len);

        // 4. validate_strile_slot all arms + SinkWriteIo Classic overflow + write_strile_payload edge guards
        let mut slot_ifd = Ifd::new();
        slot_ifd.set(tag::STRIP_OFFSETS, TagValue::Ifd8(vec![1]));
        validate_strile_slot(&slot_ifd, tag::STRIP_OFFSETS, 0, 1, true, "ovf").unwrap();
        slot_ifd.set(tag::STRIP_OFFSETS, TagValue::Ifd(vec![1]));
        validate_strile_slot(&slot_ifd, tag::STRIP_OFFSETS, 0, 1, false, "ovf").unwrap();
        slot_ifd.set(tag::STRIP_OFFSETS, TagValue::Short(vec![1]));
        validate_strile_slot(&slot_ifd, tag::STRIP_OFFSETS, 0, 1, false, "ovf").unwrap();
        slot_ifd.set(tag::STRIP_OFFSETS, TagValue::Byte(vec![1]));
        assert_err_kind(
            validate_strile_slot(&slot_ifd, tag::STRIP_OFFSETS, 0, 1, false, "ovf"),
            &TiffError::InvalidTag(0),
        );
        let mut sink_classic = IfdFile::create(
            SinkWriteIo,
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        sink_classic
            .set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![0]))
            .unwrap();
        sink_classic
            .set_tag(tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![0]))
            .unwrap();
        assert_overflow(sink_classic.write_strile_payload(0, &[1, 2]));

        let mut max_f = IfdFile::create(
            MaxLenIo,
            ContainerFormat::bigtiff_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        max_f
            .set_tag(tag::STRIP_OFFSETS, TagValue::Long8(vec![0]))
            .unwrap();
        max_f
            .set_tag(tag::STRIP_BYTE_COUNTS, TagValue::Long8(vec![0]))
            .unwrap();
        assert!(max_f.read_at_test_ok());
        max_f.io_mut().write_at(0, &[]).unwrap();
        max_f.io_mut().truncate(0).unwrap();
        max_f.flush().unwrap();
        assert_overflow(max_f.write_strile_payload(0, &[1]));

        let mut hdr_wr = IfdFile::open_header_only(
            MemIo::from_vec(one_raw_for_hdr()),
            true,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_err_kind(
            hdr_wr.write_strile_payload(0, &[1]),
            &TiffError::InvalidParameter(String::new()),
        );

        // 5. reserve_sub_visited_slot rollback paths (prev_bytes == 0, prev_bytes > 0, actual_bytes > next_bytes)
        let sub_cap = OpenOptions {
            max_single_mem_alloc: Some(256),
            max_cumulated_mem_alloc: Some(256),
            ..OpenOptions::default()
        };
        let mut sub_rb =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &sub_cap).unwrap();
        assert_alloc_limit(sub_rb.state.reserve_sub_visited_slot(fail_sub_reserve));
        assert_eq!(sub_rb.tracker().used_bytes(), 0);
        sub_rb
            .state
            .reserve_sub_visited_slot(try_reserve_visited)
            .unwrap();
        let sub_used = sub_rb.tracker().used_bytes();
        assert!(sub_used > 0);
        for k in 0..sub_rb.state.sub_visited.capacity() {
            sub_rb.state.sub_visited.insert(k as u64 + 1);
        }
        assert_alloc_limit(sub_rb.state.reserve_sub_visited_slot(fail_sub_reserve));
        assert_eq!(sub_rb.tracker().used_bytes(), sub_used);

        let mut sub_over =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &sub_cap).unwrap();
        assert_alloc_limit(sub_over.state.reserve_sub_visited_slot(over_sub_reserve));
        assert_eq!(sub_over.tracker().used_bytes(), 0);

        // 6. NewMain reserve_main_chain_slot failure under tight tracker
        let mut mc_f = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        for i in 0..10u32 {
            mc_f.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![i + 1]))
                .unwrap();
            mc_f.write_directory().unwrap();
            if mc_f.state.main_offsets.rest.len() == mc_f.state.main_offsets.rest.capacity()
                && !mc_f.state.main_offsets.rest.is_empty()
            {
                break;
            }
        }
        mc_f.state.tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4),
            max_cumulated_mem_alloc: Some(4),
            ..OpenOptions::default()
        }));
        mc_f.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![99]))
            .unwrap();
        assert_alloc_limit(mc_f.write_directory());
    }

    struct MaxLenIo;
    impl TiffIo for MaxLenIo {
        fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<()> {
            Ok(())
        }
        fn write_at(&mut self, _offset: u64, _buf: &[u8]) -> Result<()> {
            Ok(())
        }
        fn len(&self) -> Result<u64> {
            Ok(u64::MAX)
        }
        fn truncate(&mut self, _len: u64) -> Result<()> {
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }

    fn fail_sub_reserve(_set: &mut HashSet<u64>, _add: usize) -> Result<()> {
        Err(TiffError::AllocationLimitExceeded {
            requested: 16,
            limit: 0,
        })
    }

    #[allow(clippy::unnecessary_wraps)]
    fn over_sub_reserve(set: &mut HashSet<u64>, _add: usize) -> Result<()> {
        set.reserve(100);
        Ok(())
    }

    fn one_raw_for_hdr() -> Vec<u8> {
        let mut f = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        f.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![1]))
            .unwrap();
        f.write_directory().unwrap();
        f.into_io().into_vec()
    }

    impl<I: TiffIo> IfdFile<I> {
        fn read_at_test_ok(&self) -> bool {
            self.io.read_at(0, &mut []).is_ok()
        }
    }

    #[test]
    fn update_active_payload_reservations_rollback_edges() {
        let opts = OpenOptions {
            max_cumulated_mem_alloc: Some(128),
            ..OpenOptions::default()
        };
        let mut f = IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
        let tracker = Arc::clone(&f.state.tracker);

        // Case 1: prev_non_strile == 0, current_payload_res grows to 64, strile_tags_res (96) fails -> releases all.
        let mut ifd1 = Ifd::new();
        ifd1.set(65_100, TagValue::Undefined(vec![1; 64]));
        ifd1.set(tag::STRIP_OFFSETS, TagValue::Long(vec![1; 24])); // 96 B
        assert!(matches!(
            f.state.update_active_payload_reservations(&ifd1, None),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        assert_eq!(f.state.current_payload_res.bytes(), 0);
        assert_eq!(tracker.used_bytes(), 0);

        // Case 2: prev_non_strile == 32, grows to 64, strile_tags_res (96) fails -> rolls back to 32.
        f.set_tag(65_100, TagValue::Undefined(vec![2; 32])).unwrap();
        assert_eq!(f.state.current_payload_res.bytes(), 32);
        assert!(matches!(
            f.state.update_active_payload_reservations(&ifd1, None),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        assert_eq!(f.state.current_payload_res.bytes(), 32);
        assert_eq!(tracker.used_bytes(), 32);
    }
}
