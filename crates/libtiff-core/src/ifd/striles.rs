// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Cloud Optimized `GeoTIFF` (COG) metadata-first deferred strile array writing
//! (`TIFFDeferStrileArrayWriting` and `TIFFForceStrileArrayWriting`).

use crate::common::{Result, TiffDataType, TiffError, TiffIo};

use crate::ifd::types::{ContainerFormat, Ifd, TagValue, tag, try_reserve_exact_bytes};
use crate::ifd::writer::{EntryWriteRecord, WrittenIfd};

/// Raster organization kind for deferred strile array placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StrileKind {
    /// Strip-organized raster (`StripOffsets` / `StripByteCounts`).
    Strips,
    /// Tile-organized raster (`TileOffsets` / `TileByteCounts`).
    Tiles,
}

impl StrileKind {
    /// Returns the `(offsets_tag, byte_counts_tag)` pair for this strile kind.
    #[must_use]
    pub const fn tag_pair(self) -> (u16, u16) {
        match self {
            Self::Strips => (tag::STRIP_OFFSETS, tag::STRIP_BYTE_COUNTS),
            Self::Tiles => (tag::TILE_OFFSETS, tag::TILE_BYTE_COUNTS),
        }
    }
}

/// Inserts zero-filled placeholder `Strip*` or `Tile*` arrays of length `count` into `ifd`
/// so directory serialization reserves exact inline or out-of-line slots up front.
pub fn apply_deferred_strile_placeholders(
    ifd: &mut Ifd,
    is_bigtiff: bool,
    kind: StrileKind,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Err(TiffError::InvalidParameter(
            "deferred strile count must be greater than zero".into(),
        ));
    }
    let elem_bytes = if is_bigtiff { 8usize } else { 4usize };
    let single_bytes = count
        .checked_mul(elem_bytes)
        .ok_or(TiffError::Overflow("deferred strile array byte size"))?;
    if isize::try_from(single_bytes).is_err() {
        return Err(TiffError::AllocationLimitExceeded {
            requested: single_bytes as u64,
            limit: isize::MAX as u64,
        });
    }
    let (off_tag, bc_tag) = kind.tag_pair();
    let (other_off, other_bc) = match kind {
        StrileKind::Strips => StrileKind::Tiles.tag_pair(),
        StrileKind::Tiles => StrileKind::Strips.tag_pair(),
    };
    if is_bigtiff {
        let mut offs = Vec::new();
        let mut bcs = Vec::new();
        try_reserve_exact_bytes(&mut offs, count, single_bytes as u64)?;
        try_reserve_exact_bytes(&mut bcs, count, single_bytes as u64)?;
        offs.resize(count, 0u64);
        bcs.resize(count, 0u64);
        let _ = ifd.remove(other_off);
        let _ = ifd.remove(other_bc);
        ifd.set(off_tag, TagValue::Long8(offs));
        ifd.set(bc_tag, TagValue::Long8(bcs));
    } else {
        let mut offs = Vec::new();
        let mut bcs = Vec::new();
        try_reserve_exact_bytes(&mut offs, count, single_bytes as u64)?;
        try_reserve_exact_bytes(&mut bcs, count, single_bytes as u64)?;
        offs.resize(count, 0u32);
        bcs.resize(count, 0u32);
        let _ = ifd.remove(other_off);
        let _ = ifd.remove(other_bc);
        ifd.set(off_tag, TagValue::Long(offs));
        ifd.set(bc_tag, TagValue::Long(bcs));
    }
    Ok(())
}

fn encode_strile_iter(
    format: ContainerFormat,
    rec: &EntryWriteRecord,
    count: u64,
    values: &mut dyn Iterator<Item = u64>,
) -> Result<Vec<u8>> {
    if count != rec.count {
        return Err(TiffError::InvalidParameter(format!(
            "strile tag {} expected {} entries, got {}",
            rec.tag, rec.count, count
        )));
    }
    let count_usize =
        usize::try_from(count).map_err(|_| TiffError::Overflow("strile tag count"))?;
    let cap = count_usize
        .checked_mul(usize::from(rec.data_type.byte_width()))
        .ok_or(TiffError::Overflow("strile tag byte size"))?;
    let mut out = Vec::new();
    try_reserve_exact_bytes(&mut out, cap, cap as u64)?;
    match rec.data_type {
        TiffDataType::Long | TiffDataType::Ifd => {
            for v in values {
                let v32 = u32::try_from(v).map_err(|_| {
                    TiffError::Overflow("strile value exceeds 32-bit LONG tag capacity")
                })?;
                out.extend_from_slice(&format.byte_order.write_u32(v32));
            }
        }
        TiffDataType::Long8 | TiffDataType::Ifd8 => {
            for v in values {
                out.extend_from_slice(&format.byte_order.write_u64(v));
            }
        }
        TiffDataType::Short => {
            for v in values {
                let v16 = u16::try_from(v).map_err(|_| {
                    TiffError::Overflow("strile value exceeds 16-bit SHORT tag capacity")
                })?;
                out.extend_from_slice(&format.byte_order.write_u16(v16));
            }
        }
        other => return Err(TiffError::InvalidDataType(other.as_u16())),
    }
    Ok(out)
}

fn encode_strile_values(
    format: ContainerFormat,
    rec: &EntryWriteRecord,
    values: &[u64],
) -> Result<Vec<u8>> {
    encode_strile_iter(
        format,
        rec,
        values.len() as u64,
        &mut values.iter().copied(),
    )
}

fn patch_entry_bytes(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    rec: &EntryWriteRecord,
    encoded: &[u8],
) -> Result<()> {
    if let Some((off, cap)) = rec.out_of_line {
        if (encoded.len() as u64) > cap {
            return Err(TiffError::InvalidParameter(format!(
                "patched strile tag {} ({}B) exceeds reserved slot ({cap}B)",
                rec.tag,
                encoded.len()
            )));
        }
        io.write_at(off, encoded)
    } else {
        if encoded.len() > format.inline_limit() {
            return Err(TiffError::InvalidParameter(format!(
                "patched inline strile tag {} exceeds inline capacity",
                rec.tag
            )));
        }
        let mut padded = vec![0u8; format.inline_limit()];
        padded[..encoded.len()].copy_from_slice(encoded);
        io.write_at(rec.value_field_offset, &padded)
    }
}

fn encode_strile_tag_value(
    format: ContainerFormat,
    rec: &EntryWriteRecord,
    val: &TagValue,
) -> Result<Vec<u8>> {
    let count = val.count();
    match val {
        TagValue::Short(v) => {
            let mut it = v.iter().map(|&x| u64::from(x));
            encode_strile_iter(format, rec, count, &mut it)
        }
        TagValue::Long(v) | TagValue::Ifd(v) => {
            let mut it = v.iter().map(|&x| u64::from(x));
            encode_strile_iter(format, rec, count, &mut it)
        }
        TagValue::Long8(v) | TagValue::Ifd8(v) => {
            let mut it = v.iter().copied();
            encode_strile_iter(format, rec, count, &mut it)
        }
        _ => Err(TiffError::InvalidDataType(rec.data_type.as_u16())),
    }
}

fn checked_add_corrupt(lhs: u64, rhs: u64, msg: &'static str) -> Result<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| TiffError::CorruptIfd(msg.into()))
}

fn validate_inline_or_out_of_line_record(
    format: ContainerFormat,
    rec: &EntryWriteRecord,
    table_start: u64,
    table_end: u64,
) -> Result<()> {
    let header_size = format.header_size();
    if let Some((off, cap)) = rec.out_of_line {
        if cap == 0 || off < header_size {
            return Err(TiffError::CorruptIfd(format!(
                "strile tag {} out-of-line offset {off} (cap={cap}) is invalid",
                rec.tag
            )));
        }
        let end = checked_add_corrupt(off, cap, "strile out-of-line end overflow")?;
        if off < table_end && end > table_start {
            return Err(TiffError::CorruptIfd(format!(
                "strile tag {} out-of-line [{off}..{end}) overlaps IFD table [{table_start}..{table_end})",
                rec.tag
            )));
        }
    } else {
        let inline_end = checked_add_corrupt(
            rec.value_field_offset,
            format.inline_limit() as u64,
            "inline field offset overflow",
        )?;
        if rec.value_field_offset < header_size
            || rec.value_field_offset < table_start
            || inline_end > table_end
        {
            return Err(TiffError::CorruptIfd(format!(
                "strile tag {} inline slot [{}, {inline_end}) lies outside IFD table [{table_start}, {table_end})",
                rec.tag, rec.value_field_offset
            )));
        }
    }
    Ok(())
}

fn validate_in_place_strile_layout(
    format: ContainerFormat,
    written: &WrittenIfd,
    off_rec: &EntryWriteRecord,
    bc_rec: &EntryWriteRecord,
) -> Result<()> {
    let header_size = format.header_size();
    let table_start = written.offset;
    let table_end = checked_add_corrupt(
        written.next_ifd_field_offset,
        format.ifd_next_size(),
        "IFD table end overflow",
    )?;
    if table_start < header_size || written.next_ifd_field_offset < table_start {
        return Err(TiffError::CorruptIfd(format!(
            "invalid IFD table bounds [{table_start}..{table_end})"
        )));
    }
    validate_inline_or_out_of_line_record(format, off_rec, table_start, table_end)?;
    validate_inline_or_out_of_line_record(format, bc_rec, table_start, table_end)?;

    let mut out_intervals: Vec<(u64, u64)> = Vec::new();
    for entry in &written.entries {
        if let Some((off, cap)) = entry.out_of_line {
            if cap == 0 {
                continue;
            }
            if off < header_size {
                return Err(TiffError::CorruptIfd(format!(
                    "entry tag {} out-of-line offset {off} lies inside header",
                    entry.tag
                )));
            }
            let end = checked_add_corrupt(off, cap, "entry out-of-line end overflow")?;
            if off < table_end && end > table_start {
                return Err(TiffError::CorruptIfd(format!(
                    "entry tag {} out-of-line [{off}..{end}) overlaps IFD table [{table_start}..{table_end})",
                    entry.tag
                )));
            }
            out_intervals.push((off, end));
        }
    }
    if out_intervals.len() > 1 {
        out_intervals.sort_unstable_by_key(|&(start, _)| start);
        for pair in out_intervals.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(TiffError::CorruptIfd(format!(
                    "aliased or overlapping out-of-line IFD entries at [{}, {}) and [{}, {})",
                    pair[0].0, pair[0].1, pair[1].0, pair[1].1
                )));
            }
        }
    }
    Ok(())
}

/// Patches `StripOffsets`/`StripByteCounts` (or `TileOffsets`/`TileByteCounts`) directly on disk
/// inside a previously written IFD without moving the IFD itself (`TIFFForceStrileArrayWriting`).
pub fn patch_strile_arrays_in_place(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    written: &WrittenIfd,
    offsets: &[u64],
    byte_counts: &[u64],
) -> Result<StrileKind> {
    let find_pair =
        |kind: StrileKind| -> Option<(StrileKind, &EntryWriteRecord, &EntryWriteRecord)> {
            let (off_tag, bc_tag) = kind.tag_pair();
            let off_rec = written.entries.iter().find(|e| e.tag == off_tag)?;
            let bc_rec = written.entries.iter().find(|e| e.tag == bc_tag)?;
            Some((kind, off_rec, bc_rec))
        };

    let (kind, off_rec, bc_rec) = find_pair(StrileKind::Tiles)
        .or_else(|| find_pair(StrileKind::Strips))
        .ok_or_else(|| {
            TiffError::InvalidParameter(
                "directory lacks StripOffsets/StripByteCounts or TileOffsets/TileByteCounts".into(),
            )
        })?;

    let off_bytes = encode_strile_values(format, off_rec, offsets)?;
    let bc_bytes = encode_strile_values(format, bc_rec, byte_counts)?;
    validate_in_place_strile_layout(format, written, off_rec, bc_rec)?;
    patch_entry_bytes(io, format, off_rec, &off_bytes)?;
    patch_entry_bytes(io, format, bc_rec, &bc_bytes)?;
    Ok(kind)
}

pub(crate) fn patch_strile_arrays_from_ifd(
    io: &mut dyn TiffIo,
    format: ContainerFormat,
    written: &WrittenIfd,
    ifd: &Ifd,
) -> Result<StrileKind> {
    let find_pair =
        |kind: StrileKind| -> Option<(StrileKind, &EntryWriteRecord, &EntryWriteRecord)> {
            let (off_tag, bc_tag) = kind.tag_pair();
            let off_rec = written.entries.iter().find(|e| e.tag == off_tag)?;
            let bc_rec = written.entries.iter().find(|e| e.tag == bc_tag)?;
            Some((kind, off_rec, bc_rec))
        };

    let (kind, off_rec, bc_rec) = find_pair(StrileKind::Tiles)
        .or_else(|| find_pair(StrileKind::Strips))
        .ok_or_else(|| {
            TiffError::InvalidParameter(
                "directory lacks StripOffsets/StripByteCounts or TileOffsets/TileByteCounts".into(),
            )
        })?;

    let (off_tag, bc_tag) = kind.tag_pair();
    let off_val = ifd.get(off_tag).ok_or(TiffError::InvalidTag(off_tag))?;
    let bc_val = ifd.get(bc_tag).ok_or(TiffError::InvalidTag(bc_tag))?;
    let off_bytes = encode_strile_tag_value(format, off_rec, off_val)?;
    let bc_bytes = encode_strile_tag_value(format, bc_rec, bc_val)?;
    validate_in_place_strile_layout(format, written, off_rec, bc_rec)?;
    patch_entry_bytes(io, format, off_rec, &off_bytes)?;
    patch_entry_bytes(io, format, bc_rec, &bc_bytes)?;
    Ok(kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemIo;

    #[test]
    fn test_apply_deferred_and_layout_validation() {
        let mut ifd = Ifd::new();
        assert!(
            apply_deferred_strile_placeholders(&mut ifd, false, StrileKind::Strips, 0).is_err()
        );
        assert!(
            apply_deferred_strile_placeholders(&mut ifd, false, StrileKind::Strips, usize::MAX)
                .is_err()
        );
        apply_deferred_strile_placeholders(&mut ifd, false, StrileKind::Strips, 2).unwrap();
        assert_eq!(
            ifd.get(tag::STRIP_OFFSETS),
            Some(&TagValue::Long(vec![0, 0]))
        );
        apply_deferred_strile_placeholders(&mut ifd, true, StrileKind::Tiles, 2).unwrap();
        assert_eq!(
            ifd.get(tag::TILE_BYTE_COUNTS),
            Some(&TagValue::Long8(vec![0, 0]))
        );

        let fmt = ContainerFormat::classic_le();
        let rec_ok =
            |tag_id: u16, dt: TiffDataType, count: u64, vfo: u64, ool: Option<(u64, u64)>| {
                EntryWriteRecord {
                    tag: tag_id,
                    data_type: dt,
                    count,
                    entry_file_offset: vfo - 8,
                    value_field_offset: vfo,
                    out_of_line: ool,
                }
            };
        let written = WrittenIfd {
            offset: 8,
            next_ifd_field_offset: 34,
            end_offset: 54,
            entries: vec![
                rec_ok(tag::STRIP_OFFSETS, TiffDataType::Long, 2, 18, Some((38, 8))),
                rec_ok(
                    tag::STRIP_BYTE_COUNTS,
                    TiffDataType::Long,
                    2,
                    30,
                    Some((46, 8)),
                ),
            ],
        };
        validate_in_place_strile_layout(fmt, &written, &written.entries[0], &written.entries[1])
            .unwrap();

        // Corrupt table bounds
        let mut bad_tbl = written.clone();
        bad_tbl.offset = 4;
        assert!(
            validate_in_place_strile_layout(
                fmt,
                &bad_tbl,
                &bad_tbl.entries[0],
                &bad_tbl.entries[1]
            )
            .is_err()
        );

        // Inline slot outside table
        let mut bad_inline = written.clone();
        bad_inline.entries[0].out_of_line = None;
        bad_inline.entries[0].count = 1;
        bad_inline.entries[0].value_field_offset = 100;
        assert!(
            validate_in_place_strile_layout(
                fmt,
                &bad_inline,
                &bad_inline.entries[0],
                &bad_inline.entries[1]
            )
            .is_err()
        );

        // Aliased out-of-line entries
        let mut aliased = written.clone();
        aliased.entries[1].out_of_line = Some((40, 8));
        assert!(
            validate_in_place_strile_layout(
                fmt,
                &aliased,
                &aliased.entries[0],
                &aliased.entries[1]
            )
            .is_err()
        );

        // Table overlap & header overlap
        let mut hdr_ol = written.clone();
        hdr_ol.entries[0].out_of_line = Some((4, 8));
        assert!(
            validate_in_place_strile_layout(fmt, &hdr_ol, &hdr_ol.entries[0], &hdr_ol.entries[1])
                .is_err()
        );
        let mut tbl_ol = written.clone();
        tbl_ol.entries[0].out_of_line = Some((12, 8));
        assert!(
            validate_in_place_strile_layout(fmt, &tbl_ol, &tbl_ol.entries[0], &tbl_ol.entries[1])
                .is_err()
        );

        // End-to-end reject corrupt aliased layout during patch_strile_arrays_in_place
        let mut io = MemIo::new();
        assert!(patch_strile_arrays_in_place(&mut io, fmt, &aliased, &[1, 2], &[3, 4]).is_err());

        // cap == 0 third entry & non-strile overlap with table (L264, L276-279)
        let mut zero_cap = written.clone();
        zero_cap.entries.push(EntryWriteRecord {
            tag: tag::IMAGE_DESCRIPTION,
            data_type: TiffDataType::Ascii,
            count: 0,
            entry_file_offset: 10,
            value_field_offset: 18,
            out_of_line: Some((4, 0)),
        });
        validate_in_place_strile_layout(fmt, &zero_cap, &zero_cap.entries[0], &zero_cap.entries[1])
            .unwrap();
        let mut ol_non_strile = written.clone();
        ol_non_strile.entries.push(EntryWriteRecord {
            tag: tag::IMAGE_DESCRIPTION,
            data_type: TiffDataType::Ascii,
            count: 8,
            entry_file_offset: 10,
            value_field_offset: 18,
            out_of_line: Some((40, 8)),
        });
        assert!(
            validate_in_place_strile_layout(
                fmt,
                &ol_non_strile,
                &ol_non_strile.entries[0],
                &ol_non_strile.entries[1],
            )
            .is_err()
        );
        let mut hdr_ol = written.clone();
        hdr_ol.entries.push(EntryWriteRecord {
            tag: tag::IMAGE_DESCRIPTION,
            data_type: TiffDataType::Ascii,
            count: 8,
            entry_file_offset: 10,
            value_field_offset: 18,
            out_of_line: Some((4, 8)),
        });
        assert!(
            validate_in_place_strile_layout(fmt, &hdr_ol, &hdr_ol.entries[0], &hdr_ol.entries[1])
                .is_err()
        );
        let mut ifd_ol = written.clone();
        ifd_ol.entries.push(EntryWriteRecord {
            tag: tag::IMAGE_DESCRIPTION,
            data_type: TiffDataType::Ascii,
            count: 8,
            entry_file_offset: 10,
            value_field_offset: 18,
            out_of_line: Some((12, 8)),
        });
        assert!(
            validate_in_place_strile_layout(fmt, &ifd_ol, &ifd_ol.entries[0], &ifd_ol.entries[1])
                .is_err()
        );
        let mut ovf_tbl = written.clone();
        ovf_tbl.next_ifd_field_offset = u64::MAX;
        assert!(
            validate_in_place_strile_layout(
                fmt,
                &ovf_tbl,
                &ovf_tbl.entries[0],
                &ovf_tbl.entries[1]
            )
            .is_err()
        );

        let mut ovf_inline = written.clone();
        ovf_inline.entries[0].out_of_line = None;
        ovf_inline.entries[0].count = 1;
        ovf_inline.entries[0].value_field_offset = u64::MAX;
        assert!(
            validate_in_place_strile_layout(
                fmt,
                &ovf_inline,
                &ovf_inline.entries[0],
                &ovf_inline.entries[1]
            )
            .is_err()
        );

        let too_large_count = (isize::MAX as usize / 8) + 1;
        let Err(TiffError::AllocationLimitExceeded { .. }) =
            apply_deferred_strile_placeholders(&mut ifd, true, StrileKind::Strips, too_large_count)
        else {
            panic!("expected AllocationLimitExceeded");
        };

        // L105: encode_strile_iter byte size overflow
        let ovf_rec = EntryWriteRecord {
            tag: tag::STRIP_OFFSETS,
            data_type: TiffDataType::Long,
            count: ((usize::MAX / 4) + 1) as u64,
            value_field_offset: 16,
            entry_file_offset: 8,
            out_of_line: None,
        };
        assert!(
            encode_strile_iter(fmt, &ovf_rec, ovf_rec.count, &mut core::iter::empty()).is_err()
        );

        // L218, L263, L277: out_of_line end overflow on strile/non-strile entry & invalid bc_rec
        let mut ol_ovf = written.clone();
        ol_ovf.entries[0].out_of_line = Some((u64::MAX - 2, 16));
        assert!(
            validate_inline_or_out_of_line_record(
                fmt,
                &ol_ovf.entries[0],
                ol_ovf.offset,
                ol_ovf.next_ifd_field_offset + 8,
            )
            .is_err()
        );

        let mut bc_bad = written.clone();
        bc_bad.entries[1].out_of_line = Some((u64::MAX - 2, 16));
        assert!(
            validate_in_place_strile_layout(fmt, &bc_bad, &bc_bad.entries[0], &bc_bad.entries[1])
                .is_err()
        );

        let mut other_ifd = Ifd::new();
        other_ifd.set(tag::STRIP_OFFSETS, TagValue::Long(vec![10, 20]));
        other_ifd.set(tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![30, 40]));
        other_ifd.set(tag::SOFTWARE, TagValue::Ascii("software-payload-1".into()));
        let mut io3 = MemIo::new();
        let mut with_other =
            crate::ifd::writer::write_ifd_at(&mut io3, fmt, 8, &other_ifd, 0).unwrap();
        let sw_idx = with_other
            .entries
            .iter()
            .position(|e| e.tag == tag::SOFTWARE)
            .unwrap();
        with_other.entries[sw_idx].out_of_line = Some((u64::MAX - 2, 16));
        let off_idx = with_other
            .entries
            .iter()
            .position(|e| e.tag == tag::STRIP_OFFSETS)
            .unwrap();
        let bc_idx = with_other
            .entries
            .iter()
            .position(|e| e.tag == tag::STRIP_BYTE_COUNTS)
            .unwrap();
        assert!(
            validate_in_place_strile_layout(
                fmt,
                &with_other,
                &with_other.entries[off_idx],
                &with_other.entries[bc_idx],
            )
            .is_err()
        );

        // L357, L358, L360, L361: patch_strile_arrays_from_ifd errors
        let mut missing_off = other_ifd.clone();
        missing_off.remove(tag::STRIP_OFFSETS);
        assert!(patch_strile_arrays_from_ifd(&mut io, fmt, &written, &missing_off).is_err());

        let mut missing_bc = other_ifd.clone();
        missing_bc.remove(tag::STRIP_BYTE_COUNTS);
        assert!(patch_strile_arrays_from_ifd(&mut io, fmt, &written, &missing_bc).is_err());

        let mut bad_bc_type = other_ifd.clone();
        bad_bc_type.set(tag::STRIP_BYTE_COUNTS, TagValue::Ascii(b"nope".to_vec()));
        assert!(patch_strile_arrays_from_ifd(&mut io, fmt, &written, &bad_bc_type).is_err());

        assert!(patch_strile_arrays_from_ifd(&mut io, fmt, &ovf_tbl, &other_ifd).is_err());
    }
}
