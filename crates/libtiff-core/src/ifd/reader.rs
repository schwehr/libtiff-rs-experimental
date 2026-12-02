// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Classic and `BigTIFF` IFD reader with pre-allocation bounds checking,
//! [`AllocTracker`] enforcement, and visited-offset cycle detection.

use std::collections::{HashMap, HashSet};

use crate::common::{AllocReservation, AllocTracker, Result, TiffDataType, TiffError, TiffIo};

use crate::ifd::types::{
    ContainerFormat, DuplicateTagPolicy, Ifd, IfdReadOptions, ParsedIfd, RawIfdEntry, TagValue,
    try_reserve_exact_bytes, u64_to_usize,
};

fn read_exact_offset(format: ContainerFormat, bytes: &[u8]) -> u64 {
    if format.is_bigtiff() {
        format.byte_order.read_u64([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    } else {
        u64::from(
            format
                .byte_order
                .read_u32([bytes[0], bytes[1], bytes[2], bytes[3]]),
        )
    }
}

fn validate_ifd_offset(
    offset: u64,
    format: ContainerFormat,
    file_len: u64,
    opts: &IfdReadOptions,
) -> Result<()> {
    if offset == 0 || offset < format.header_size() {
        return Err(TiffError::CorruptIfd(format!(
            "IFD offset {offset} lies inside file header (< {})",
            format.header_size()
        )));
    }
    if !opts.allow_odd_offsets && !offset.is_multiple_of(2) {
        return Err(TiffError::CorruptIfd(format!(
            "IFD offset {offset} is not word-aligned"
        )));
    }
    let min_end = offset
        .checked_add(format.ifd_count_size())
        .and_then(|v| v.checked_add(format.ifd_next_size()))
        .ok_or(TiffError::Overflow("IFD minimum bounds"))?;
    if min_end > file_len {
        return Err(TiffError::CorruptIfd(format!(
            "truncated IFD at offset {offset} (file_len={file_len})"
        )));
    }
    Ok(())
}

fn read_ifd_entry_count(io: &dyn TiffIo, format: ContainerFormat, offset: u64) -> Result<u64> {
    if format.is_bigtiff() {
        let buf: [u8; 8] = if let Some(mapped) = io.mapped_slice(offset, 8) {
            mapped.try_into().expect("mapped_slice length 8")
        } else {
            let mut b = [0u8; 8];
            io.read_at(offset, &mut b)?;
            b
        };
        Ok(format.byte_order.read_u64(buf))
    } else {
        let buf: [u8; 2] = if let Some(mapped) = io.mapped_slice(offset, 2) {
            mapped.try_into().expect("mapped_slice length 2")
        } else {
            let mut b = [0u8; 2];
            io.read_at(offset, &mut b)?;
            b
        };
        Ok(u64::from(format.byte_order.read_u16(buf)))
    }
}

fn compute_table_layout(
    format: ContainerFormat,
    offset: u64,
    entry_count: u64,
    file_len: u64,
    ignore_missing_next_ifd: bool,
) -> Result<(u64, u64, u64, bool)> {
    let entries_start = offset + format.ifd_count_size();
    let entries_bytes = entry_count
        .checked_mul(format.ifd_entry_size())
        .ok_or(TiffError::Overflow("IFD entry table size"))?;
    let entries_end = entries_start
        .checked_add(entries_bytes)
        .ok_or(TiffError::Overflow("IFD entries end offset"))?;
    if entries_end > file_len {
        return Err(TiffError::CorruptIfd(format!(
            "IFD with {entry_count} entries at {offset} exceeds file length {file_len}"
        )));
    }
    let next_bytes = format.ifd_next_size();
    let table_end = entries_end
        .checked_add(next_bytes)
        .ok_or(TiffError::Overflow("IFD table end offset"))?;
    if table_end > file_len {
        if ignore_missing_next_ifd {
            return Ok((entries_start, entries_bytes, entries_bytes, false));
        }
        return Err(TiffError::CorruptIfd(format!(
            "IFD with {entry_count} entries at {offset} exceeds file length {file_len}"
        )));
    }
    let tail_bytes = entries_bytes + next_bytes;
    Ok((entries_start, entries_bytes, tail_bytes, true))
}

/// Reads only `(entry_count, next_ifd)` at `offset`, enforcing file bounds and `AllocTracker`
/// limits before any chain traversal.
pub fn read_ifd_link_info(
    io: &dyn TiffIo,
    format: ContainerFormat,
    offset: u64,
    tracker: &AllocTracker,
    opts: &IfdReadOptions,
) -> Result<(u64, u64)> {
    let file_len = io.len()?;
    validate_ifd_offset(offset, format, file_len, opts)?;
    let entry_count = read_ifd_entry_count(io, format, offset)?;
    if entry_count == 0 && !opts.allow_empty_ifd {
        return Err(TiffError::CorruptIfd(format!(
            "empty IFD (0 entries) at offset {offset}"
        )));
    }
    let (entries_start, entries_bytes, tail_bytes, has_next_ifd) = compute_table_layout(
        format,
        offset,
        entry_count,
        file_len,
        opts.ignore_invalid_entries,
    )?;
    tracker.check_single(tail_bytes)?;
    let next_ifd = if has_next_ifd {
        let next_off = entries_start + entries_bytes;
        if format.is_bigtiff() {
            let buf: [u8; 8] = if let Some(mapped) = io.mapped_slice(next_off, 8) {
                mapped.try_into().expect("mapped_slice length 8")
            } else {
                let mut b = [0u8; 8];
                io.read_at(next_off, &mut b)?;
                b
            };
            format.byte_order.read_u64(buf)
        } else {
            let buf: [u8; 4] = if let Some(mapped) = io.mapped_slice(next_off, 4) {
                mapped.try_into().expect("mapped_slice length 4")
            } else {
                let mut b = [0u8; 4];
                io.read_at(next_off, &mut b)?;
                b
            };
            u64::from(format.byte_order.read_u32(buf))
        }
    } else {
        0
    };
    Ok((entry_count, next_ifd))
}

/// Scans a linked IFD chain starting at `first_offset`, returning all directory offsets
/// in order while rejecting cycles via `HashSet<u64>`.
pub fn scan_ifd_chain(
    io: &dyn TiffIo,
    format: ContainerFormat,
    first_offset: u64,
    tracker: &AllocTracker,
    opts: &IfdReadOptions,
) -> Result<Vec<u64>> {
    let mut visited = HashSet::new();
    let mut offsets = Vec::new();
    let mut reservations = Vec::new();
    let mut cur = first_offset;
    while cur != 0 {
        if !visited.insert(cur) {
            return Err(TiffError::CycleDetected(cur));
        }
        if let Some(limit) = opts.max_ifd_chain_len
            && offsets.len() >= limit
        {
            return Err(TiffError::CorruptIfd(format!(
                "IFD chain exceeded max_ifd_chain_len ({limit})"
            )));
        }
        reservations.push(tracker.try_alloc(core::mem::size_of::<u64>() as u64)?);
        let (_, next) = read_ifd_link_info(io, format, cur, tracker, opts)?;
        offsets.push(cur);
        cur = next;
    }
    Ok(offsets)
}

/// Parses one Classic or `BigTIFF` IFD at `offset`, enforcing pre-allocation limits on
/// `entry_count` and out-of-line payloads via `tracker`.
pub fn read_ifd_at(
    io: &dyn TiffIo,
    format: ContainerFormat,
    offset: u64,
    tracker: &AllocTracker,
    opts: &IfdReadOptions,
) -> Result<ParsedIfd> {
    let mut payload_reservations = Vec::new();
    read_ifd_at_budgeted(io, format, offset, tracker, opts, &mut payload_reservations)
}

pub(crate) fn read_ifd_at_budgeted<'a>(
    io: &dyn TiffIo,
    format: ContainerFormat,
    offset: u64,
    tracker: &'a AllocTracker,
    opts: &IfdReadOptions,
    live_payload_reservations: &mut Vec<AllocReservation<'a>>,
) -> Result<ParsedIfd> {
    let file_len = io.len()?;
    validate_ifd_offset(offset, format, file_len, opts)?;
    let entry_count = read_ifd_entry_count(io, format, offset)?;
    if entry_count == 0 && !opts.allow_empty_ifd {
        return Err(TiffError::CorruptIfd(format!(
            "empty IFD (0 entries) at offset {offset}"
        )));
    }
    let (entries_start, entries_bytes, tail_bytes, has_next_ifd) = compute_table_layout(
        format,
        offset,
        entry_count,
        file_len,
        opts.ignore_invalid_entries,
    )?;

    let entry_count_usize = u64_to_usize!(entry_count, "IFD entry_count");
    let per_entry_bytes = (core::mem::size_of::<RawIfdEntry>() + 32) as u64;
    let meta_bytes = entry_count
        .checked_mul(per_entry_bytes)
        .ok_or(TiffError::Overflow("IFD metadata allocation"))?;
    let tail_usize = u64_to_usize!(tail_bytes, "IFD table byte size");
    let is_capped = tracker.is_capped();

    if is_capped {
        live_payload_reservations.push(tracker.try_alloc(meta_bytes)?);
    }

    let mut stack_tail = [0u8; 256];
    let mut owned_tail: Vec<u8> = Vec::new();
    let _tail_res: Option<AllocReservation<'_>>;
    let tail_slice: &[u8] = if let Some(mapped) = io.mapped_slice(entries_start, tail_usize) {
        mapped
    } else if tail_usize <= stack_tail.len() {
        _tail_res = if is_capped {
            Some(tracker.try_alloc(tail_bytes)?)
        } else {
            None
        };
        io.read_at(entries_start, &mut stack_tail[..tail_usize])?;
        &stack_tail[..tail_usize]
    } else {
        _tail_res = if is_capped {
            Some(tracker.try_alloc(tail_bytes)?)
        } else {
            None
        };
        try_reserve_exact_bytes(&mut owned_tail, tail_usize, tail_bytes)?;
        owned_tail.resize(tail_usize, 0);
        io.read_at(entries_start, &mut owned_tail)?;
        &owned_tail
    };

    let entry_size = format.ifd_entry_size_usize();
    let entries_usize = u64_to_usize!(entries_bytes, "IFD entries byte size");
    let inline_limit = format.inline_limit() as u64;
    let val_field_rel = if format.is_bigtiff() { 12usize } else { 8usize };

    let mut ifd = Ifd::new();
    let mut raw_entries: Vec<RawIfdEntry> = Vec::new();
    try_reserve_exact_bytes(&mut raw_entries, entry_count_usize, meta_bytes)?;
    let mut seen_invalid_tags: Option<HashSet<u16>> = None;
    let mut dup_pos_by_tag: Option<HashMap<u16, usize>> = None;
    let mut prev_tag: Option<u16> = None;
    let mut was_strictly_sorted = true;

    for idx in 0..entry_count_usize {
        let entry_off = idx * entry_size;
        let entry_bytes = &tail_slice[entry_off..entry_off + entry_size];
        let tag = format.byte_order.read_u16([entry_bytes[0], entry_bytes[1]]);
        let raw_dt = format.byte_order.read_u16([entry_bytes[2], entry_bytes[3]]);

        if let Some(prev) = prev_tag
            && tag <= prev
        {
            was_strictly_sorted = false;
            if !opts.allow_unsorted_tags && tag < prev {
                return Err(TiffError::CorruptIfd(format!(
                    "IFD tags out of ascending order: {tag} after {prev}"
                )));
            }
        }
        prev_tag = Some(tag);

        let mut existing_raw_pos: Option<usize> = None;
        if !was_strictly_sorted {
            let already_valid = if ifd.contains(tag) {
                raw_entries.iter().position(|r| r.tag == tag)
            } else if let Some(ref map) = dup_pos_by_tag {
                map.get(&tag).copied()
            } else {
                raw_entries.iter().position(|r| r.tag == tag)
            };
            let already_seen = already_valid.is_some()
                || seen_invalid_tags.as_ref().is_some_and(|s| s.contains(&tag));
            if already_seen {
                match opts.duplicate_policy {
                    DuplicateTagPolicy::Error => {
                        return Err(TiffError::CorruptIfd(format!("duplicate IFD tag {tag}")));
                    }
                    DuplicateTagPolicy::KeepFirst => continue,
                    DuplicateTagPolicy::KeepLast => {
                        existing_raw_pos = already_valid;
                    }
                }
            }
        }

        let record_invalid_seen = |seen: &mut Option<HashSet<u16>>| {
            seen.get_or_insert_with(HashSet::new).insert(tag);
        };

        let dt = match TiffDataType::from_u16(raw_dt) {
            Some(dt)
                if dt != TiffDataType::NoType && (!dt.is_bigtiff_only() || format.is_bigtiff()) =>
            {
                dt
            }
            _ if opts.ignore_invalid_entries => {
                record_invalid_seen(&mut seen_invalid_tags);
                continue;
            }
            _ => return Err(TiffError::InvalidDataType(raw_dt)),
        };

        let elem_count = if format.is_bigtiff() {
            format
                .byte_order
                .read_u64(entry_bytes[4..12].try_into().expect("8-byte BigTIFF count"))
        } else {
            u64::from(
                format
                    .byte_order
                    .read_u32(entry_bytes[4..8].try_into().expect("4-byte Classic count")),
            )
        };

        let count_usize = match isize::try_from(elem_count)
            .ok()
            .and_then(|s| usize::try_from(s).ok())
        {
            Some(v) => v,
            None if opts.ignore_invalid_entries => {
                record_invalid_seen(&mut seen_invalid_tags);
                continue;
            }
            None => return Err(TiffError::Overflow("IFD element count")),
        };
        let total_bytes = match elem_count.checked_mul(u64::from(dt.byte_width())) {
            Some(v) => v,
            None if opts.ignore_invalid_entries => {
                record_invalid_seen(&mut seen_invalid_tags);
                continue;
            }
            None => return Err(TiffError::Overflow("IFD value byte count")),
        };
        let total_usize = match usize::try_from(total_bytes) {
            Ok(v) if isize::try_from(v).is_ok() => v,
            _ if opts.ignore_invalid_entries => {
                record_invalid_seen(&mut seen_invalid_tags);
                continue;
            }
            _ => return Err(TiffError::Overflow("IFD value usize")),
        };

        let entry_file_offset = entries_start + (entry_off as u64);
        let value_field_offset = entry_file_offset + (val_field_rel as u64);
        let val_or_off_bytes = &entry_bytes[val_field_rel..entry_size];

        let (value, value_offset) = if total_bytes <= inline_limit {
            live_payload_reservations.push(tracker.try_alloc(total_bytes)?);
            let decoded = TagValue::decode_bytes(
                dt,
                count_usize,
                &val_or_off_bytes[..total_usize],
                format.byte_order,
                opts.allow_unterminated_ascii,
            )?;
            (Some(decoded), None)
        } else {
            let val_off = read_exact_offset(format, val_or_off_bytes);
            if val_off < format.header_size() {
                if opts.ignore_invalid_entries {
                    record_invalid_seen(&mut seen_invalid_tags);
                    continue;
                }
                return Err(TiffError::CorruptIfd(format!(
                    "tag {tag} value offset {val_off} points inside header"
                )));
            }
            if !opts.allow_odd_offsets && !val_off.is_multiple_of(2) {
                return Err(TiffError::CorruptIfd(format!(
                    "tag {tag} value offset {val_off} is not word-aligned"
                )));
            }
            let val_end = match val_off.checked_add(total_bytes) {
                Some(v) => v,
                None if opts.ignore_invalid_entries => {
                    record_invalid_seen(&mut seen_invalid_tags);
                    continue;
                }
                None => return Err(TiffError::Overflow("tag out-of-line end")),
            };
            if val_end > file_len {
                if opts.ignore_invalid_entries {
                    record_invalid_seen(&mut seen_invalid_tags);
                    continue;
                }
                return Err(TiffError::CorruptIfd(format!(
                    "tag {tag} payload [{val_off}..{val_end}) exceeds file length {file_len}"
                )));
            }

            if opts.defer_strile_load && matches!(tag, 273 | 279 | 324 | 325) {
                (None, Some(val_off))
            } else {
                if is_capped {
                    live_payload_reservations.push(tracker.try_alloc(total_bytes)?);
                }
                let decoded = if let Some(mapped) = io.mapped_slice(val_off, total_usize) {
                    TagValue::decode_bytes(
                        dt,
                        count_usize,
                        mapped,
                        format.byte_order,
                        opts.allow_unterminated_ascii,
                    )?
                } else if !matches!(dt, TiffDataType::Byte | TiffDataType::Undefined)
                    && total_usize <= 256
                {
                    let mut stack_val = [0u8; 256];
                    io.read_at(val_off, &mut stack_val[..total_usize])?;
                    TagValue::decode_bytes(
                        dt,
                        count_usize,
                        &stack_val[..total_usize],
                        format.byte_order,
                        opts.allow_unterminated_ascii,
                    )?
                } else {
                    let _scratch_res = if is_capped {
                        Some(tracker.try_alloc(total_bytes)?)
                    } else {
                        None
                    };
                    let mut buf = Vec::new();
                    try_reserve_exact_bytes(&mut buf, total_usize, total_bytes)?;
                    buf.resize(total_usize, 0);
                    io.read_at(val_off, &mut buf)?;
                    match dt {
                        TiffDataType::Byte => TagValue::Byte(buf),
                        TiffDataType::Undefined => TagValue::Undefined(buf),
                        _ => TagValue::decode_bytes(
                            dt,
                            count_usize,
                            &buf,
                            format.byte_order,
                            opts.allow_unterminated_ascii,
                        )?,
                    }
                };
                (Some(decoded), Some(val_off))
            }
        };

        if let Some(decoded) = value {
            ifd.set(tag, decoded);
        }
        let raw_entry = RawIfdEntry {
            tag,
            data_type: dt,
            count: elem_count,
            entry_file_offset,
            value_field_offset,
            value_offset,
            total_bytes,
        };
        if let Some(pos) = existing_raw_pos {
            raw_entries[pos] = raw_entry;
        } else {
            let new_pos = raw_entries.len();
            raw_entries.push(raw_entry);
            if !was_strictly_sorted && raw_entries.len() > 32 {
                let map = dup_pos_by_tag.get_or_insert_with(|| {
                    raw_entries
                        .iter()
                        .enumerate()
                        .map(|(i, r)| (r.tag, i))
                        .collect()
                });
                map.insert(tag, new_pos);
            }
        }
    }

    let next_ifd_field_offset = entries_start + entries_bytes;
    let next_ifd = if has_next_ifd {
        let next_slice = &tail_slice[entries_usize..];
        let next = read_exact_offset(format, next_slice);
        if next != 0 && next < format.header_size() && !opts.ignore_invalid_entries {
            return Err(TiffError::CorruptIfd(format!(
                "next_ifd offset {next} lies inside header"
            )));
        }
        next
    } else {
        0
    };

    if !was_strictly_sorted {
        raw_entries.sort_by_key(|r| r.tag);
    }

    Ok(ParsedIfd {
        offset,
        next_ifd,
        next_ifd_field_offset,
        table_byte_len: format.ifd_count_size() + tail_bytes,
        was_strictly_sorted,
        ifd,
        raw_entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::OpenOptions;
    use crate::ifd::types::tag;
    use crate::io::MemIo;

    struct NonMmapMem(MemIo);

    impl TiffIo for NonMmapMem {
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

    struct SyntheticMockIo {
        len_val: u64,
        buf: Vec<u8>,
        fail_read_from: Option<u64>,
    }
    impl TiffIo for SyntheticMockIo {
        fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<()> {
            if let Some(fail_off) = self.fail_read_from
                && offset >= fail_off
            {
                return Err(TiffError::Io("injected read fault".into()));
            }
            let start = usize::try_from(offset).map_err(|_| TiffError::Overflow("test offset"))?;
            let end = start + out.len();
            out.copy_from_slice(&self.buf[start..end]);
            Ok(())
        }
        fn write_at(&mut self, _offset: u64, _buf: &[u8]) -> Result<()> {
            Err(TiffError::ReadOnly)
        }
        fn len(&self) -> Result<u64> {
            Ok(self.len_val)
        }
        fn truncate(&mut self, _len: u64) -> Result<()> {
            Err(TiffError::ReadOnly)
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_reader_defer_striles_duplicate_invalid_and_budgets() {
        let fmt = ContainerFormat::classic_le();
        let mut io = MemIo::new();
        fmt.write_header(&mut io, 8).unwrap();

        // Build an unsorted IFD with duplicate IMAGE_WIDTH where duplicate #1 has invalid OOB offset,
        // plus an out-of-line StripOffsets tag.
        let mut bytes = vec![0u8; 8];
        // Header: Classic LE pointing to offset 8
        bytes[..8].copy_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
        // Entry count = 4
        bytes.extend_from_slice(&4u16.to_le_bytes());
        let entry = |tag_id: u16, dt: u16, cnt: u32, val: u32| -> [u8; 12] {
            let mut e = [0u8; 12];
            e[0..2].copy_from_slice(&tag_id.to_le_bytes());
            e[2..4].copy_from_slice(&dt.to_le_bytes());
            e[4..8].copy_from_slice(&cnt.to_le_bytes());
            e[8..12].copy_from_slice(&val.to_le_bytes());
            e
        };
        let payload_off = 8u32 + 2 + 4 * 12 + 4;
        // 1. Duplicate #1 IMAGE_WIDTH with out-of-range offset (ignored as invalid)
        bytes.extend_from_slice(&entry(tag::IMAGE_WIDTH, 4, 100, 9999));
        // 2. Duplicate #2 IMAGE_WIDTH (must be dropped under KeepFirst!)
        bytes.extend_from_slice(&entry(tag::IMAGE_WIDTH, 4, 1, 77));
        // 3. IMAGE_LENGTH inline = 33
        bytes.extend_from_slice(&entry(tag::IMAGE_LENGTH, 4, 1, 33));
        // 4. STRIP_OFFSETS out-of-line (2x u32) at payload_off
        bytes.extend_from_slice(&entry(tag::STRIP_OFFSETS, 4, 2, payload_off));
        // next_ifd = 0
        bytes.extend_from_slice(&0u32.to_le_bytes());
        // payload for STRIP_OFFSETS: [100, 200]
        bytes.extend_from_slice(&100u32.to_le_bytes());
        bytes.extend_from_slice(&200u32.to_le_bytes());

        let mem = MemIo::read_only(bytes);
        let opts = IfdReadOptions {
            ignore_invalid_entries: true,
            duplicate_policy: DuplicateTagPolicy::KeepFirst,
            defer_strile_load: true,
            ..Default::default()
        };
        let default_tracker = AllocTracker::new(&OpenOptions::default());
        let parsed = read_ifd_at(&mem, fmt, 8, &default_tracker, &opts).unwrap();
        assert!(!parsed.was_strictly_sorted);
        assert!(parsed.ifd.get(tag::IMAGE_WIDTH).is_none());
        assert_eq!(
            parsed.ifd.get(tag::IMAGE_LENGTH),
            Some(&TagValue::Long(vec![33]))
        );
        // Deferred strile is omitted from Ifd but retained in raw_entries.
        assert!(parsed.ifd.get(tag::STRIP_OFFSETS).is_none());
        let raw_strip = parsed
            .raw_entries
            .iter()
            .find(|r| r.tag == tag::STRIP_OFFSETS)
            .expect("raw StripOffsets");
        assert_eq!(raw_strip.value_offset, Some(u64::from(payload_off)));
        assert_eq!(raw_strip.total_bytes, 8);

        // Tight AllocTracker rejects large entry tables.
        let tight = OpenOptions {
            max_single_mem_alloc: Some(16),
            max_cumulated_mem_alloc: Some(16),
            ..Default::default()
        };
        let tracker = AllocTracker::new(&tight);
        let mut res = Vec::new();
        assert!(read_ifd_at_budgeted(&mem, fmt, 8, &tracker, &opts, &mut res).is_err());

        // read_ifd_link_info hits mapped_slice fast path as well.
        let (entry_count, next_ifd) =
            read_ifd_link_info(&mem, fmt, 8, &default_tracker, &opts).unwrap();
        assert_eq!(entry_count, 4);
        assert_eq!(next_ifd, 0);

        // > 32 unsorted tags + non-mmap Undefined tag exercises L295 & L436 & L470-477.
        let mut big = vec![0u8; 8];
        big[..8].copy_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
        let n_big = 36u16;
        big.extend_from_slice(&n_big.to_le_bytes());
        let tbl_end = 8u32 + 2 + u32::from(n_big) * 12 + 4;
        // Write 35 descending-ish invalid/short tags plus an out-of-line Undefined tag (dt=7) & duplicate.
        for i in 0..34u16 {
            let t = 65050 - i;
            big.extend_from_slice(&entry(t, 4, 1, u32::from(i)));
        }
        // Out-of-line Undefined tag (type 7, count 8) at tbl_end
        big.extend_from_slice(&entry(65000, 7, 8, tbl_end));
        // Duplicate of 65050 after len > 32
        big.extend_from_slice(&entry(65050, 4, 1, 999));
        big.extend_from_slice(&0u32.to_le_bytes());
        big.extend_from_slice(b"undef123");
        let keep_last = IfdReadOptions {
            duplicate_policy: DuplicateTagPolicy::KeepLast,
            ..opts.clone()
        };
        let mut nm_mem = NonMmapMem(MemIo::read_only(big));
        assert!(nm_mem.write_at(0, &[1]).is_err());
        assert!(nm_mem.truncate(0).is_err());
        nm_mem.flush().unwrap();
        let parsed_big = read_ifd_at(&nm_mem, fmt, 8, &default_tracker, &keep_last).unwrap();
        assert_eq!(parsed_big.raw_entries.len(), 35);

        // Cover BigTIFF elem_count overflow (u64::MAX) with ignore_invalid_entries=false and true (L345-350).
        let mut bt = vec![0u8; 16];
        bt[..8].copy_from_slice(&[b'I', b'I', 43, 0, 8, 0, 0, 0]);
        bt[8..16].copy_from_slice(&16u64.to_le_bytes());
        bt.extend_from_slice(&1u64.to_le_bytes());
        bt.extend_from_slice(&65011u16.to_le_bytes());
        bt.extend_from_slice(&3u16.to_le_bytes()); // Short -> elem_count * 2 overflows u64
        bt.extend_from_slice(&u64::MAX.to_le_bytes());
        bt.extend_from_slice(&0u64.to_le_bytes());
        bt.extend_from_slice(&0u64.to_le_bytes());
        let bt_fmt = ContainerFormat::bigtiff_le();
        let bt_nm = NonMmapMem(MemIo::read_only(bt));
        let strict_opts = IfdReadOptions {
            ignore_invalid_entries: false,
            ..IfdReadOptions::default()
        };
        assert!(read_ifd_at(&bt_nm, bt_fmt, 16, &default_tracker, &strict_opts).is_err());
        let ign_opts = IfdReadOptions {
            ignore_invalid_entries: true,
            ..IfdReadOptions::default()
        };
        let parsed_ign = read_ifd_at(&bt_nm, bt_fmt, 16, &default_tracker, &ign_opts).unwrap();
        assert!(parsed_ign.ifd.is_empty());

        // BigTIFF Byte tag with elem_count = u64::MAX hits count_usize overflow path (L360-364)
        let mut bt_count = vec![0u8; 16];
        bt_count[..8].copy_from_slice(&[b'I', b'I', 43, 0, 8, 0, 0, 0]);
        bt_count[8..16].copy_from_slice(&16u64.to_le_bytes());
        bt_count.extend_from_slice(&1u64.to_le_bytes());
        bt_count.extend_from_slice(&65011u16.to_le_bytes());
        bt_count.extend_from_slice(&1u16.to_le_bytes()); // Byte
        bt_count.extend_from_slice(&u64::MAX.to_le_bytes());
        bt_count.extend_from_slice(&0u64.to_le_bytes());
        bt_count.extend_from_slice(&0u64.to_le_bytes());
        let bt_count_nm = NonMmapMem(MemIo::read_only(bt_count));
        let Err(TiffError::Overflow(_)) =
            read_ifd_at(&bt_count_nm, bt_fmt, 16, &default_tracker, &strict_opts)
        else {
            panic!("expected Overflow");
        };
        let parsed_count_ign =
            read_ifd_at(&bt_count_nm, bt_fmt, 16, &default_tracker, &ign_opts).unwrap();
        assert!(parsed_count_ign.ifd.is_empty());

        // BigTIFF Long (4 B) with elem_count = isize::MAX fits count_usize, overflows total_bytes (L371-373, 375)
        let mut bt_mul = vec![0u8; 16];
        bt_mul[..8].copy_from_slice(&[b'I', b'I', 43, 0, 8, 0, 0, 0]);
        bt_mul[8..16].copy_from_slice(&16u64.to_le_bytes());
        bt_mul.extend_from_slice(&1u64.to_le_bytes());
        bt_mul.extend_from_slice(&65011u16.to_le_bytes());
        bt_mul.extend_from_slice(&4u16.to_le_bytes()); // Long
        bt_mul.extend_from_slice(&(isize::MAX as u64).to_le_bytes());
        bt_mul.extend_from_slice(&0u64.to_le_bytes());
        bt_mul.extend_from_slice(&0u64.to_le_bytes());
        let bt_mul_nm = NonMmapMem(MemIo::read_only(bt_mul));
        assert!(matches!(
            read_ifd_at(&bt_mul_nm, bt_fmt, 16, &default_tracker, &strict_opts),
            Err(TiffError::Overflow("IFD value byte count"))
        ));
        let parsed_mul_ign =
            read_ifd_at(&bt_mul_nm, bt_fmt, 16, &default_tracker, &ign_opts).unwrap();
        assert!(parsed_mul_ign.ifd.is_empty());

        // BigTIFF Short (2 B) with elem_count = (isize::MAX / 2) + 1 gives total_bytes > isize::MAX (L379-383)
        let mut bt_isize = vec![0u8; 16];
        bt_isize[..8].copy_from_slice(&[b'I', b'I', 43, 0, 8, 0, 0, 0]);
        bt_isize[8..16].copy_from_slice(&16u64.to_le_bytes());
        bt_isize.extend_from_slice(&1u64.to_le_bytes());
        bt_isize.extend_from_slice(&65011u16.to_le_bytes());
        bt_isize.extend_from_slice(&3u16.to_le_bytes()); // Short
        let half_plus = (isize::MAX as u64 / 2) + 1;
        bt_isize.extend_from_slice(&half_plus.to_le_bytes());
        bt_isize.extend_from_slice(&0u64.to_le_bytes());
        bt_isize.extend_from_slice(&0u64.to_le_bytes());
        let bt_isize_nm = NonMmapMem(MemIo::read_only(bt_isize));
        assert!(matches!(
            read_ifd_at(&bt_isize_nm, bt_fmt, 16, &default_tracker, &strict_opts),
            Err(TiffError::Overflow("IFD value usize"))
        ));
        let parsed_isize_ign =
            read_ifd_at(&bt_isize_nm, bt_fmt, 16, &default_tracker, &ign_opts).unwrap();
        assert!(parsed_isize_ign.ifd.is_empty());
    }

    #[test]
    fn test_stack_vs_heap_table_and_payload_reads_non_mmap() {
        let entry = |tag: u16, dt: u16, count: u32, val: u32| -> [u8; 12] {
            let mut b = [0u8; 12];
            b[0..2].copy_from_slice(&tag.to_le_bytes());
            b[2..4].copy_from_slice(&dt.to_le_bytes());
            b[4..8].copy_from_slice(&count.to_le_bytes());
            b[8..12].copy_from_slice(&val.to_le_bytes());
            b
        };
        let fmt = ContainerFormat::classic_le();
        let default_tracker = AllocTracker::new(&OpenOptions::default());
        let opts = IfdReadOptions::default();

        // Small IFD (3 entries -> tail = 40 <= 256 B) with <=256B out-of-line Rational & >256B Longs
        let mut raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        let n = 3u16;
        raw.extend_from_slice(&n.to_le_bytes());
        let rat_off = 8u32 + 2 + u32::from(n) * 12 + 4;
        let big_long_off = rat_off + 8;
        raw.extend_from_slice(&entry(256, 4, 1, 16));
        raw.extend_from_slice(&entry(282, 5, 1, rat_off)); // Rational (8 B -> stack buffer)
        raw.extend_from_slice(&entry(273, 4, 70, big_long_off)); // 70 Longs = 280 B (>256 -> heap)
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&300u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        for i in 0..70u32 {
            raw.extend_from_slice(&(1000 + i).to_le_bytes());
        }

        let nm = NonMmapMem(MemIo::read_only(raw.clone()));
        let parsed = read_ifd_at(&nm, fmt, 8, &default_tracker, &opts).unwrap();
        assert_eq!(
            parsed.ifd.get(282),
            Some(&TagValue::Rational(vec![(300, 1)]))
        );
        assert_eq!(parsed.ifd.get(273).unwrap().count(), 70);

        // Tight single limit still rejects tail even on stack-sized IFDs.
        let tight_tail = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(32),
            ..OpenOptions::default()
        });
        assert!(read_ifd_at(&nm, fmt, 8, &tight_tail, &opts).is_err());

        // Capped limit that fits IFD + payloads succeeds and returns used_bytes to 0 on return.
        let ok_capped = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(8 * 1024),
            max_cumulated_mem_alloc: Some(8 * 1024),
            ..OpenOptions::default()
        });
        let parsed_capped = read_ifd_at(&nm, fmt, 8, &ok_capped, &opts).unwrap();
        assert_eq!(
            parsed_capped.ifd.get(282),
            Some(&TagValue::Rational(vec![(300, 1)]))
        );
        assert_eq!(ok_capped.used_bytes(), 0);

        // Capped limit failing on >256B out-of-line scratch payload returns AllocationLimitExceeded.
        let tight_payload = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(260),
            ..OpenOptions::default()
        });
        assert!(read_ifd_at(&nm, fmt, 8, &tight_payload, &opts).is_err());
        assert_eq!(tight_payload.used_bytes(), 0);

        // read_ifd_link_info: empty IFD error, BigTIFF non-mmap next_ifd, truncated missing next_ifd with ignore_invalid_entries
        let mut empty_raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        empty_raw.extend_from_slice(&0u16.to_le_bytes());
        empty_raw.extend_from_slice(&0u32.to_le_bytes());
        let Err(TiffError::CorruptIfd(_)) = read_ifd_link_info(
            &MemIo::read_only(empty_raw),
            fmt,
            8,
            &default_tracker,
            &opts,
        ) else {
            panic!("expected CorruptIfd");
        };

        let mut bt_link = vec![b'I', b'I', 43, 0, 8, 0, 0, 0];
        bt_link.extend_from_slice(&16u64.to_le_bytes());
        bt_link.extend_from_slice(&1u64.to_le_bytes());
        bt_link.extend_from_slice(&256u16.to_le_bytes());
        bt_link.extend_from_slice(&4u16.to_le_bytes());
        bt_link.extend_from_slice(&1u64.to_le_bytes());
        bt_link.extend_from_slice(&16u64.to_le_bytes());
        bt_link.extend_from_slice(&0u64.to_le_bytes());
        let bt_nm_link = NonMmapMem(MemIo::read_only(bt_link));
        assert_eq!(
            read_ifd_link_info(
                &bt_nm_link,
                ContainerFormat::bigtiff_le(),
                16,
                &default_tracker,
                &opts
            )
            .unwrap(),
            (1, 0)
        );

        let mut trunc_next = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        trunc_next.extend_from_slice(&1u16.to_le_bytes());
        trunc_next.extend_from_slice(&entry(256, 4, 1, 16));
        let ign_opts = IfdReadOptions {
            ignore_invalid_entries: true,
            ..IfdReadOptions::default()
        };
        assert_eq!(
            read_ifd_link_info(
                &MemIo::read_only(trunc_next),
                fmt,
                8,
                &default_tracker,
                &ign_opts
            )
            .unwrap(),
            (1, 0)
        );

        // >256B non-mmap unterminated ASCII tag with allow_unterminated_ascii=false hits L476 decode error
        let mut bad_ascii = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        bad_ascii.extend_from_slice(&1u16.to_le_bytes());
        let ascii_off = 8u32 + 2 + 12 + 4;
        bad_ascii.extend_from_slice(&entry(270, 2, 260, ascii_off));
        bad_ascii.extend_from_slice(&0u32.to_le_bytes());
        bad_ascii.extend_from_slice(&[b'A'; 260]);
        let nm_bad_ascii = NonMmapMem(MemIo::read_only(bad_ascii));
        let strict_ascii_opts = IfdReadOptions {
            allow_unterminated_ascii: false,
            ..IfdReadOptions::default()
        };
        assert!(read_ifd_at(&nm_bad_ascii, fmt, 8, &default_tracker, &strict_ascii_opts).is_err());

        // L103: compute_table_layout table_end overflow
        assert!(compute_table_layout(fmt, u64::MAX - 16, 1, u64::MAX, false).is_err());

        // L193: scan_ifd_chain pointing next_ifd to empty IFD
        let mut chain_bad = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        chain_bad.extend_from_slice(&1u16.to_le_bytes());
        chain_bad.extend_from_slice(&entry(256, 4, 1, 10));
        let second_off = u32::try_from(chain_bad.len() + 4).unwrap();
        chain_bad.extend_from_slice(&second_off.to_le_bytes());
        chain_bad.extend_from_slice(&0u16.to_le_bytes());
        chain_bad.extend_from_slice(&0u32.to_le_bytes());
        assert!(
            scan_ifd_chain(
                &MemIo::read_only(chain_bad),
                fmt,
                8,
                &default_tracker,
                &opts,
            )
            .is_err()
        );

        // Mock TiffIo for BigTIFF metadata overflow (L241) and read_at faults (L270, L469)
        // L241: BigTIFF huge entry count within u64::MAX stream len overflows meta_bytes
        let mut bt_huge_meta = vec![b'I', b'I', 43, 0, 8, 0, 0, 0];
        bt_huge_meta.extend_from_slice(&16u64.to_le_bytes());
        bt_huge_meta.extend_from_slice(&(u64::MAX / 24).to_le_bytes());
        let mut huge_meta_io = SyntheticMockIo {
            len_val: u64::MAX,
            buf: bt_huge_meta,
            fail_read_from: None,
        };
        drop(huge_meta_io.write_at(0, &[]));
        drop(huge_meta_io.truncate(0));
        huge_meta_io.flush().unwrap();
        assert!(
            read_ifd_at(
                &huge_meta_io,
                ContainerFormat::bigtiff_le(),
                16,
                &default_tracker,
                &opts,
            )
            .is_err()
        );

        // RawIfdEntry OOM guard
        assert!(
            try_reserve_exact_bytes(
                &mut Vec::<RawIfdEntry>::new(),
                (isize::MAX as usize / core::mem::size_of::<RawIfdEntry>()) + 1,
                64,
            )
            .is_err()
        );

        // L256: tail_usize <= 256 non-mmap stack_tail cap fail
        let mut small10 = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        small10.extend_from_slice(&10u16.to_le_bytes());
        for i in 0..10u16 {
            small10.extend_from_slice(&entry(60100 + i, 4, 1, u32::from(i)));
        }
        small10.extend_from_slice(&0u32.to_le_bytes());
        let per_meta = (core::mem::size_of::<RawIfdEntry>() + 32) as u64;
        let cum_stack_cap = AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(10 * per_meta + 50),
            ..OpenOptions::default()
        });
        let nm10 = NonMmapMem(MemIo::read_only(small10));
        assert!(read_ifd_at(&nm10, fmt, 8, &cum_stack_cap, &opts).is_err());

        // L264 & L270: tail_usize > 256 non-mmap cumulative cap fail & read_at error
        let mut big22 = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        big22.extend_from_slice(&22u16.to_le_bytes());
        for i in 0..22u16 {
            big22.extend_from_slice(&entry(60000 + i, 4, 1, u32::from(i)));
        }
        big22.extend_from_slice(&0u32.to_le_bytes());
        let cum_tail_cap = AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(22 * per_meta + 100),
            ..OpenOptions::default()
        });
        let nm22 = NonMmapMem(MemIo::read_only(big22.clone()));
        assert!(read_ifd_at(&nm22, fmt, 8, &cum_tail_cap, &opts).is_err());

        let fault_tail = SyntheticMockIo {
            len_val: big22.len() as u64,
            buf: big22,
            fail_read_from: Some(10),
        };
        assert!(read_ifd_at(&fault_tail, fmt, 8, &default_tracker, &opts).is_err());

        // L462 & L469: >256B Byte payload out-of-line single cap fail & read_at error
        let mut big_byte = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        big_byte.extend_from_slice(&1u16.to_le_bytes());
        let byte_off = 8u32 + 2 + 12 + 4;
        big_byte.extend_from_slice(&entry(65020, 1, 300, byte_off));
        big_byte.extend_from_slice(&0u32.to_le_bytes());
        big_byte.extend_from_slice(&[7u8; 300]);
        let single_byte_cap = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(256),
            ..OpenOptions::default()
        });
        let nm_byte = NonMmapMem(MemIo::read_only(big_byte.clone()));
        assert!(read_ifd_at(&nm_byte, fmt, 8, &single_byte_cap, &opts).is_err());

        let fault_byte = SyntheticMockIo {
            len_val: big_byte.len() as u64,
            buf: big_byte,
            fail_read_from: Some(u64::from(byte_off)),
        };
        assert!(read_ifd_at(&fault_byte, fmt, 8, &default_tracker, &opts).is_err());
    }
}
