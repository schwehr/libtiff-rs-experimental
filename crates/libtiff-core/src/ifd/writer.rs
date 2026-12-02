// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Classic and `BigTIFF` IFD serializer supporting word-aligned out-of-line
//! value layout, ascending tag sort order, and in-place checkpoint updates.

use crate::common::{AllocTracker, Result, TiffDataType, TiffError, TiffIo};

use crate::ifd::types::{
    ContainerFormat, Ifd, ParsedIfd, TagValue, align_even, try_reserve_exact_bytes, u64_to_usize,
};

/// On-disk byte locations recorded when writing or parsing one IFD entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryWriteRecord {
    /// Numeric tag identifier.
    pub tag: u16,
    /// Serialized TIFF data type.
    pub data_type: TiffDataType,
    /// Number of serialized elements.
    pub count: u64,
    /// File offset of this 12-byte (Classic) or 20-byte (`BigTIFF`) entry slot.
    pub entry_file_offset: u64,
    /// File offset of the 4-byte or 8-byte `value_or_offset` field.
    pub value_field_offset: u64,
    /// `(offset, capacity_bytes)` when stored out-of-line (`None` when inline).
    pub out_of_line: Option<(u64, u64)>,
}

/// Complete on-disk layout descriptor of a written IFD directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenIfd {
    /// Word-aligned byte offset where this IFD directory starts.
    pub offset: u64,
    /// Byte offset of the trailing `next_ifd` pointer field.
    pub next_ifd_field_offset: u64,
    /// Word-aligned byte offset immediately following the IFD and its out-of-line payloads.
    pub end_offset: u64,
    /// Recorded layout for each entry in ascending tag order.
    pub entries: Vec<EntryWriteRecord>,
}

impl WrittenIfd {
    /// Builds a [`WrittenIfd`] layout view from a previously parsed [`ParsedIfd`].
    #[must_use]
    pub fn from_parsed(parsed: &ParsedIfd) -> Self {
        let entries = parsed
            .raw_entries
            .iter()
            .map(|r| EntryWriteRecord {
                tag: r.tag,
                data_type: r.data_type,
                count: r.count,
                entry_file_offset: r.entry_file_offset,
                value_field_offset: r.value_field_offset,
                out_of_line: r.value_offset.map(|off| (off, r.total_bytes)),
            })
            .collect();
        Self {
            offset: parsed.offset,
            next_ifd_field_offset: parsed.next_ifd_field_offset,
            end_offset: parsed.offset + parsed.table_byte_len,
            entries,
        }
    }
}

fn validate_entry_for_format(format: ContainerFormat, dt: TiffDataType) -> Result<()> {
    if !format.is_bigtiff() && dt.is_bigtiff_only() {
        return Err(TiffError::InvalidDataType(dt.as_u16()));
    }
    Ok(())
}

struct PreparedEntryMeta {
    dt: TiffDataType,
    actual_count: u64,
    encoded_len: usize,
}

fn prepare_entry_meta_parts(
    format: ContainerFormat,
    dt: TiffDataType,
    val_count: u64,
    byte_len_u64: u64,
) -> Result<PreparedEntryMeta> {
    validate_entry_for_format(format, dt)?;
    let encoded_len = u64_to_usize!(byte_len_u64, "tag byte capacity");
    let actual_count = if dt == TiffDataType::Ascii {
        byte_len_u64
    } else {
        val_count
    };
    if !format.is_bigtiff() && u32::try_from(actual_count).is_err() {
        return Err(TiffError::Overflow("Classic TIFF entry count exceeds u32"));
    }
    Ok(PreparedEntryMeta {
        dt,
        actual_count,
        encoded_len,
    })
}

fn prepare_entry_meta(format: ContainerFormat, val: &TagValue) -> Result<PreparedEntryMeta> {
    let dt = val.data_type();
    let byte_len_u64 = val.encoded_byte_len()?;
    prepare_entry_meta_parts(format, dt, val.count(), byte_len_u64)
}

fn encode_entry_header(
    format: ContainerFormat,
    tag: u16,
    dt: TiffDataType,
    count: u64,
    out: &mut Vec<u8>,
) {
    out.extend_from_slice(&format.byte_order.write_u16(tag));
    out.extend_from_slice(&format.byte_order.write_u16(dt.as_u16()));
    if format.is_bigtiff() {
        out.extend_from_slice(&format.byte_order.write_u64(count));
    } else {
        debug_assert!(u32::try_from(count).is_ok());
        #[allow(clippy::cast_possible_truncation)]
        let count32 = count as u32;
        out.extend_from_slice(&format.byte_order.write_u32(count32));
    }
}

fn encode_entry_slot(
    format: ContainerFormat,
    tag: u16,
    dt: TiffDataType,
    count: u64,
    val_or_off: &[u8],
    out: &mut Vec<u8>,
) {
    encode_entry_header(format, tag, dt, count, out);
    debug_assert_eq!(val_or_off.len(), format.inline_limit());
    out.extend_from_slice(val_or_off);
}

fn pack_out_of_line_offset(format: ContainerFormat, off: u64) -> [u8; 8] {
    let mut slot = [0u8; 8];
    if format.is_bigtiff() {
        slot.copy_from_slice(&format.byte_order.write_u64(off));
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let off32 = off as u32;
        slot[..4].copy_from_slice(&format.byte_order.write_u32(off32));
    }
    slot
}

fn push_entry_count(format: ContainerFormat, entry_count: u64, out: &mut Vec<u8>) -> Result<()> {
    if format.is_bigtiff() {
        out.extend_from_slice(&format.byte_order.write_u64(entry_count));
    } else {
        let count16 = u16::try_from(entry_count)
            .map_err(|_| TiffError::Overflow("Classic TIFF IFD entry count exceeds u16"))?;
        out.extend_from_slice(&format.byte_order.write_u16(count16));
    }
    Ok(())
}

fn push_next_ifd(format: ContainerFormat, next_ifd: u64, out: &mut Vec<u8>) -> Result<()> {
    if format.is_bigtiff() {
        out.extend_from_slice(&format.byte_order.write_u64(next_ifd));
    } else {
        let next32 = u32::try_from(next_ifd)
            .map_err(|_| TiffError::Overflow("Classic TIFF next_ifd offset exceeds u32"))?;
        out.extend_from_slice(&format.byte_order.write_u32(next32));
    }
    Ok(())
}

/// Serializes `ifd` (with trailing `next_ifd`) starting at or after `write_pos`, aligned to a
/// 2-byte word boundary, with entries sorted ascending by tag and out-of-line data word-aligned.
pub fn write_ifd_at(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    write_pos: u64,
    ifd: &Ifd,
    next_ifd: u64,
) -> Result<WrittenIfd> {
    write_ifd_at_budgeted(io, format, write_pos, ifd, next_ifd, None)
}

pub(crate) fn write_ifd_at_budgeted(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    write_pos: u64,
    ifd: &Ifd,
    next_ifd: u64,
    tracker: Option<&AllocTracker>,
) -> Result<WrittenIfd> {
    if ifd.is_empty() {
        return Err(TiffError::CorruptIfd(
            "cannot serialize empty IFD with 0 entries".into(),
        ));
    }
    let ifd_off = align_even(write_pos.max(format.header_size()))?;
    if !format.is_bigtiff() && u32::try_from(ifd_off).is_err() {
        return Err(TiffError::Overflow("Classic TIFF IFD offset exceeds u32"));
    }

    let entry_count = ifd.len() as u64;
    // `Ifd` keys are `u16`, so `ifd.len() <= 65_536` and table_size <= ~1.3 MiB.
    let entries_bytes = entry_count * format.ifd_entry_size();
    let table_size = format.ifd_count_size() + entries_bytes + format.ifd_next_size();

    let mut data_cursor = ifd_off
        .checked_add(table_size)
        .ok_or(TiffError::Overflow("IFD out-of-line start"))?;
    let inline_limit = format.inline_limit();
    let entries_start = ifd_off + format.ifd_count_size();
    let entry_size = format.ifd_entry_size_usize();
    let val_rel = if format.is_bigtiff() { 12u64 } else { 8u64 };

    let records_bytes = (ifd.len() * core::mem::size_of::<EntryWriteRecord>()) as u64;
    let _table_res = tracker.map(|t| t.try_alloc(table_size)).transpose()?;
    let _records_res = tracker.map(|t| t.try_alloc(records_bytes)).transpose()?;

    // Pre-scan out-of-line size and validate Classic u32 value offsets BEFORE reserving/allocating.
    let mut total_ool_bytes = 0u64;
    let mut scan_cursor = data_cursor;
    for (_, val) in ifd.iter() {
        let meta = prepare_entry_meta(format, val)?;
        if meta.encoded_len > inline_limit {
            if !format.is_bigtiff() && u32::try_from(scan_cursor).is_err() {
                return Err(TiffError::Overflow("Classic TIFF value offset exceeds u32"));
            }
            let odd_pad = meta.encoded_len & 1;
            let cap_usize = meta
                .encoded_len
                .checked_add(odd_pad)
                .ok_or(TiffError::Overflow("IFD out-of-line entry length"))?;
            let cap_bytes = cap_usize as u64;
            scan_cursor = scan_cursor
                .checked_add(cap_bytes)
                .ok_or(TiffError::Overflow("IFD out-of-line cursor"))?;
            total_ool_bytes = total_ool_bytes
                .checked_add(cap_bytes)
                .ok_or(TiffError::Overflow("IFD out-of-line total bytes"))?;
        }
    }
    let _ool_res = if total_ool_bytes > 0 {
        tracker.map(|t| t.try_alloc(total_ool_bytes)).transpose()?
    } else {
        None
    };

    let mut table_buf = Vec::new();
    try_reserve_exact_bytes(
        &mut table_buf,
        u64_to_usize!(table_size, "table_buf usize"),
        table_size,
    )?;
    push_entry_count(format, entry_count, &mut table_buf)?;

    let mut out_of_line_buf = Vec::new();
    if total_ool_bytes > 0 {
        try_reserve_exact_bytes(
            &mut out_of_line_buf,
            u64_to_usize!(total_ool_bytes, "out_of_line_buf usize"),
            total_ool_bytes,
        )?;
    }
    let mut records = Vec::new();
    try_reserve_exact_bytes(&mut records, ifd.len(), records_bytes)?;

    for (idx, (tag, val)) in ifd.iter().enumerate() {
        let meta = prepare_entry_meta(format, val)?;
        let entry_file_offset = entries_start + (idx as u64) * (entry_size as u64);
        let value_field_offset = entry_file_offset + val_rel;

        let out_of_line = if meta.encoded_len <= inline_limit {
            encode_entry_header(format, tag, meta.dt, meta.actual_count, &mut table_buf);
            let slot_start = table_buf.len();
            val.append_encoded_bytes(format.byte_order, &mut table_buf);
            table_buf.resize(slot_start + inline_limit, 0);
            None
        } else {
            debug_assert!(data_cursor.is_multiple_of(2));
            let val_off = data_cursor;
            let odd_pad = meta.encoded_len & 1;
            let cap_bytes = (meta.encoded_len + odd_pad) as u64;
            val.append_encoded_bytes(format.byte_order, &mut out_of_line_buf);
            if odd_pad != 0 {
                out_of_line_buf.push(0);
            }
            data_cursor += cap_bytes;
            let slot = pack_out_of_line_offset(format, val_off);
            encode_entry_slot(
                format,
                tag,
                meta.dt,
                meta.actual_count,
                &slot[..inline_limit],
                &mut table_buf,
            );
            Some((val_off, cap_bytes))
        };

        records.push(EntryWriteRecord {
            tag,
            data_type: meta.dt,
            count: meta.actual_count,
            entry_file_offset,
            value_field_offset,
            out_of_line,
        });
    }

    let next_ifd_field_offset = ifd_off + format.ifd_count_size() + entries_bytes;
    push_next_ifd(format, next_ifd, &mut table_buf)?;
    io.write_at(ifd_off, &table_buf)?;
    if !out_of_line_buf.is_empty() {
        io.write_at(ifd_off + table_size, &out_of_line_buf)?;
    }

    Ok(WrittenIfd {
        offset: ifd_off,
        next_ifd_field_offset,
        end_offset: data_cursor,
        entries: records,
    })
}

/// Attempts to update `written` in place on disk without relocating the IFD.
///
/// Returns `Ok(true)` if every tag, type compatibility, unaliased out-of-line slot, and capacity
/// fits inside the existing IFD slot; returns `Ok(false)` when relocation to EOF is required.
pub fn try_update_ifd_in_place(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    written: &WrittenIfd,
    ifd: &Ifd,
    next_ifd: u64,
) -> Result<bool> {
    let mut snapshot = written.clone();
    try_update_ifd_in_place_returning(io, format, &mut snapshot, ifd, next_ifd)
}

fn raw_encoded_slice<'a>(val: &'a TagValue, meta: &PreparedEntryMeta) -> Option<&'a [u8]> {
    let slice = match val {
        TagValue::Byte(v) | TagValue::Undefined(v) => v.as_slice(),
        TagValue::Ascii(v) if v.last() == Some(&0) => v.as_slice(),
        _ => return None,
    };
    debug_assert_eq!(slice.len(), meta.encoded_len);
    Some(slice)
}

/// Attempts to update `written` in place on disk without relocating the IFD, refreshing
/// `written.entries` metadata (types/counts) when the in-place overwrite succeeds.
pub fn try_update_ifd_in_place_returning(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    written: &mut WrittenIfd,
    ifd: &Ifd,
    next_ifd: u64,
) -> Result<bool> {
    try_update_ifd_in_place_returning_budgeted(io, format, written, ifd, next_ifd, None)
}

pub(crate) fn try_update_ifd_in_place_returning_budgeted(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    written: &mut WrittenIfd,
    ifd: &Ifd,
    next_ifd: u64,
    tracker: Option<&AllocTracker>,
) -> Result<bool> {
    if ifd.is_empty() || ifd.len() != written.entries.len() {
        return Ok(false);
    }
    let entries_start = written.offset.checked_add(format.ifd_count_size());
    let expected_next_off = entries_start
        .and_then(|s| s.checked_add((written.entries.len() as u64) * format.ifd_entry_size()));
    if expected_next_off != Some(written.next_ifd_field_offset) {
        return Ok(false);
    }
    let table_start = written.offset;
    let Some(table_end) = written
        .next_ifd_field_offset
        .checked_add(format.ifd_next_size())
    else {
        return Ok(false);
    };
    let entries_start = entries_start.expect("checked above");
    let entry_size = format.ifd_entry_size();
    let header_size = format.header_size();

    let mut out_intervals: Vec<(u64, u64)> = Vec::new();
    let inline_limit = format.inline_limit();
    let mut prepared: Vec<(usize, u16, PreparedEntryMeta, &TagValue, Option<u64>)> =
        Vec::with_capacity(ifd.len());
    let mut max_scratch = 0usize;
    for (idx, ((tag, val), old)) in ifd.iter().zip(&written.entries).enumerate() {
        if tag != old.tag {
            return Ok(false);
        }
        let expected_entry_off = entries_start + (idx as u64) * entry_size;
        if old.entry_file_offset != expected_entry_off {
            return Ok(false);
        }
        let meta = prepare_entry_meta(format, val)?;
        let needs_out = meta.encoded_len > inline_limit;
        match (needs_out, old.out_of_line) {
            (false, None) => prepared.push((idx, tag, meta, val, None)),
            (true, Some((off, cap))) if cap > 0 && (meta.encoded_len as u64) <= cap => {
                if off < header_size {
                    return Ok(false);
                }
                let Some(end) = off.checked_add(cap) else {
                    return Ok(false);
                };
                if off < table_end && end > table_start {
                    return Ok(false);
                }
                if raw_encoded_slice(val, &meta).is_none() {
                    max_scratch = max_scratch.max(meta.encoded_len);
                }
                out_intervals.push((off, end));
                prepared.push((idx, tag, meta, val, Some(off)));
            }
            _ => return Ok(false),
        }
    }

    if out_intervals.len() > 1 {
        out_intervals.sort_unstable_by_key(|&(start, _)| start);
        for pair in out_intervals.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Ok(false);
            }
        }
    }

    let table_len = u64_to_usize!(
        format.ifd_count_size() + (ifd.len() as u64) * entry_size + format.ifd_next_size(),
        "in-place table size"
    );
    let _table_guard = tracker.map(|t| t.try_alloc(table_len as u64)).transpose()?;
    let _scratch_guard = if max_scratch > 0 {
        tracker
            .map(|t| t.try_alloc(max_scratch as u64))
            .transpose()?
    } else {
        None
    };
    let mut table_buf = Vec::new();
    try_reserve_exact_bytes(&mut table_buf, table_len, table_len as u64)?;
    if format.is_bigtiff() {
        table_buf.extend_from_slice(&format.byte_order.write_u64(ifd.len() as u64));
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let count16 = ifd.len() as u16;
        table_buf.extend_from_slice(&format.byte_order.write_u16(count16));
    }

    let mut out_scratch = Vec::new();
    if max_scratch > 0 {
        try_reserve_exact_bytes(&mut out_scratch, max_scratch, max_scratch as u64)?;
    }
    for (idx, tag, meta, val, out_off) in prepared {
        if let Some(off) = out_off {
            if let Some(raw) = raw_encoded_slice(val, &meta) {
                io.write_at(off, raw)?;
            } else {
                out_scratch.clear();
                val.append_encoded_bytes(format.byte_order, &mut out_scratch);
                io.write_at(off, &out_scratch)?;
            }
            let slot = pack_out_of_line_offset(format, off);
            encode_entry_slot(
                format,
                tag,
                meta.dt,
                meta.actual_count,
                &slot[..inline_limit],
                &mut table_buf,
            );
        } else {
            encode_entry_header(format, tag, meta.dt, meta.actual_count, &mut table_buf);
            let slot_start = table_buf.len();
            val.append_encoded_bytes(format.byte_order, &mut table_buf);
            table_buf.resize(slot_start + inline_limit, 0);
        }
        written.entries[idx].data_type = meta.dt;
        written.entries[idx].count = meta.actual_count;
    }

    push_next_ifd(format, next_ifd, &mut table_buf)?;
    io.write_at(written.offset, &table_buf)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ifd::types::tag;
    use crate::io::MemIo;

    #[test]
    fn test_try_update_ifd_in_place_guards_and_bigtiff() {
        let fmt = ContainerFormat::bigtiff_le();
        let mut io = MemIo::new();
        fmt.write_header(&mut io, 16).unwrap();

        let mut ifd = Ifd::new();
        ifd.set(tag::IMAGE_WIDTH, TagValue::Long(vec![10]));
        ifd.set(tag::SOFTWARE, TagValue::Ascii("test-software-long".into()));
        let written = write_ifd_at(&mut io, fmt, 16, &ifd, 0).unwrap();

        // In-place update succeeds for same-or-smaller out-of-line BigTIFF payload (> 8 bytes).
        let mut updated = ifd.clone();
        updated.set(tag::IMAGE_WIDTH, TagValue::Long(vec![20]));
        updated.set(tag::SOFTWARE, TagValue::Ascii("longer-str".into()));
        assert!(try_update_ifd_in_place(&mut io, fmt, &written, &updated, 0).unwrap());

        // Switching an out-of-line entry to inline falls back to relocation (Ok(false)).
        let mut switched_inline = ifd.clone();
        switched_inline.set(tag::SOFTWARE, TagValue::Ascii("short".into()));
        assert!(!try_update_ifd_in_place(&mut io, fmt, &written, &switched_inline, 0).unwrap());

        // Guards returning Ok(false): empty, length mismatch, bad next_ifd_field_offset,
        // tag mismatch, entry offset mismatch, header out-of-line offset, table overlap, aliased out-of-line.
        let empty = Ifd::new();
        assert!(!try_update_ifd_in_place(&mut io, fmt, &written, &empty, 0).unwrap());

        let mut bad_next = written.clone();
        bad_next.next_ifd_field_offset += 1;
        assert!(!try_update_ifd_in_place(&mut io, fmt, &bad_next, &updated, 0).unwrap());

        let mut overflow_next = written.clone();
        overflow_next.next_ifd_field_offset = u64::MAX;
        assert!(!try_update_ifd_in_place(&mut io, fmt, &overflow_next, &updated, 0).unwrap());

        let mut bad_entry_off = written.clone();
        bad_entry_off.entries[0].entry_file_offset += 1;
        assert!(!try_update_ifd_in_place(&mut io, fmt, &bad_entry_off, &updated, 0).unwrap());

        let mut bad_tag = updated.clone();
        bad_tag.remove(tag::SOFTWARE);
        bad_tag.set(315, TagValue::Ascii("test-artist-long".into()));
        assert!(!try_update_ifd_in_place(&mut io, fmt, &written, &bad_tag, 0).unwrap());

        let mut hdr_overlap = written.clone();
        hdr_overlap.entries[1].out_of_line = Some((4, 100));
        assert!(!try_update_ifd_in_place(&mut io, fmt, &hdr_overlap, &updated, 0).unwrap());

        let mut table_overlap = written.clone();
        table_overlap.entries[1].out_of_line = Some((written.offset, 100));
        assert!(!try_update_ifd_in_place(&mut io, fmt, &table_overlap, &updated, 0).unwrap());

        let mut out_end_overflow = written.clone();
        out_end_overflow.entries[1].out_of_line = Some((u64::MAX - 2, 100));
        assert!(!try_update_ifd_in_place(&mut io, fmt, &out_end_overflow, &updated, 0).unwrap());

        // Aliased out-of-line slots across two tags
        let mut two_out = Ifd::new();
        two_out.set(tag::SOFTWARE, TagValue::Ascii("software-payload-1".into()));
        two_out.set(315, TagValue::Ascii("artist-payload-123".into()));
        let mut aliased = write_ifd_at(&mut io, fmt, 512, &two_out, 0).unwrap();
        let off0 = aliased.entries[0].out_of_line.unwrap().0;
        aliased.entries[1].out_of_line = Some((off0, 32));
        assert!(!try_update_ifd_in_place(&mut io, fmt, &aliased, &two_out, 0).unwrap());

        let res = prepare_entry_meta_parts(
            ContainerFormat::classic_le(),
            TiffDataType::Byte,
            u64::from(u32::MAX) + 1,
            1,
        );
        let Err(TiffError::Overflow(_)) = res else {
            panic!("expected Overflow");
        };

        // Cover L388 table_end checked_add overflow in try_update_ifd_in_place_returning_budgeted.
        let entry_sz = ContainerFormat::bigtiff_le().ifd_entry_size();
        let cnt_sz = ContainerFormat::bigtiff_le().ifd_count_size();
        let mut table_end_ov = written.clone();
        table_end_ov.entries.truncate(1);
        table_end_ov.next_ifd_field_offset = u64::MAX;
        table_end_ov.offset = u64::MAX - cnt_sz - entry_sz;
        let mut single_ifd = Ifd::new();
        single_ifd.set(tag::IMAGE_WIDTH, TagValue::Long(vec![1]));
        assert!(
            !try_update_ifd_in_place(
                &mut io,
                ContainerFormat::bigtiff_le(),
                &table_end_ov,
                &single_ifd,
                0
            )
            .unwrap()
        );
    }
}
