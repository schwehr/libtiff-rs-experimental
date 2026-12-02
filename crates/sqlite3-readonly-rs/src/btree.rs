// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `SQLite` v3 B-tree page parser, overflow payload reader, and table/index search & scan engine.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::ops::Bound;
use std::sync::Arc;

use crate::error::{Result, SqliteError};
use crate::header::MIN_USABLE_PAGE_SIZE;
use crate::pager::Pager;
use crate::record::{
    Collation, SortOrder, Value, ValueRef, cmp_record_against_bounds_raw, decode_record,
};
use crate::varint::{decode_varint, decode_varint_i64};

/// Maximum B-tree traversal depth permitted before rejecting a database as corrupt.
pub const MAX_BTREE_DEPTH: usize = 64;

/// B-tree kind expected for a traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BTreeKind {
    /// Table B-tree (`0x05` interior table, `0x0D` leaf table).
    Table,
    /// Index or `WITHOUT ROWID` B-tree (`0x02` interior index, `0x0A` leaf index).
    Index,
}

/// Composite prefix + optional range bounds for searching an index or `WITHOUT ROWID` B-tree.
pub struct IndexSearchSpec<'a> {
    /// Exact equality values for leading columns `0..eq_prefix.len()`.
    pub eq_prefix: &'a [Value],
    /// Optional SQL lower bound on column `eq_prefix.len()`.
    pub lower: Bound<&'a Value>,
    /// Optional SQL upper bound on column `eq_prefix.len()`.
    pub upper: Bound<&'a Value>,
    /// Collations per leading key column (defaults to [`Collation::Binary`] beyond slice length).
    pub collations: &'a [Collation],
    /// Sort orders per leading key column (defaults to [`SortOrder::Asc`] beyond slice length).
    pub orders: &'a [SortOrder],
}

struct ParsedPageHeader {
    is_interior: bool,
    cell_count: usize,
    ptr_array_offset: usize,
    right_child: u32,
}

fn read_be_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([buf[off], buf[off + 1]])
}

fn read_be_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn parse_page_header(
    page: &[u8],
    page_no: u32,
    usable_size: usize,
    expected: BTreeKind,
) -> Result<ParsedPageHeader> {
    let bhdr = if page_no == 1 { 100 } else { 0 };
    let flag = page[bhdr];
    let is_interior = match (expected, flag) {
        (BTreeKind::Index, 0x02) | (BTreeKind::Table, 0x05) => true,
        (BTreeKind::Index, 0x0A) | (BTreeKind::Table, 0x0D) => false,
        _ => {
            return Err(SqliteError::CorruptPage {
                page: page_no,
                detail: format!("unexpected B-tree page flag 0x{flag:02X} for {expected:?}"),
            });
        }
    };

    let hdr_len = if is_interior { 12 } else { 8 };
    let ptr_array_offset = bhdr + hdr_len;
    let cell_count = usize::from(read_be_u16(page, bhdr + 3));
    let raw_content_start = usize::from(read_be_u16(page, bhdr + 5));
    let content_start = if raw_content_start == 0 {
        65_536
    } else {
        raw_content_start
    };
    let ptr_array_end = ptr_array_offset + cell_count * 2;
    if ptr_array_end > usable_size || content_start > usable_size || ptr_array_end > content_start {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!(
                "invalid page geometry: ptr_end={ptr_array_end}, content_start={content_start}, usable={usable_size}"
            ),
        });
    }

    let right_child = if is_interior {
        read_be_u32(page, bhdr + 8)
    } else {
        0
    };

    Ok(ParsedPageHeader {
        is_interior,
        cell_count,
        ptr_array_offset,
        right_child,
    })
}

fn cell_offset(
    page: &[u8],
    page_no: u32,
    hdr: &ParsedPageHeader,
    idx: usize,
    usable: usize,
) -> Result<usize> {
    let ptr_pos = hdr.ptr_array_offset + idx * 2;
    let off = usize::from(read_be_u16(page, ptr_pos));
    let ptr_end = hdr.ptr_array_offset + hdr.cell_count * 2;
    if off < ptr_end || off >= usable {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!("cell {idx} pointer {off} out of bounds [{ptr_end}..{usable})"),
        });
    }
    Ok(off)
}

/// Compute `(max_local, min_local)` payload thresholds for the given usable page size.
///
/// Returns `(0, 0)` if `usable_size` is below [`MIN_USABLE_PAGE_SIZE`].
#[must_use]
pub fn payload_thresholds(usable_size: usize, is_table_leaf: bool) -> (usize, usize) {
    if usable_size < MIN_USABLE_PAGE_SIZE as usize {
        return (0, 0);
    }
    let u = usable_size - 12;
    let min_local = (u.saturating_mul(32) / 255).saturating_sub(23);
    let max_local = if is_table_leaf {
        usable_size - 35
    } else {
        (u.saturating_mul(64) / 255).saturating_sub(23)
    };
    (max_local, min_local)
}

/// Compute local inline byte count for `payload_size` using `SQLite`'s exact `K` overflow formula.
///
/// Returns `0` if `usable_size` is below [`MIN_USABLE_PAGE_SIZE`].
#[must_use]
pub fn compute_local_payload_len(
    payload_size: usize,
    usable_size: usize,
    is_table_leaf: bool,
) -> usize {
    if usable_size < MIN_USABLE_PAGE_SIZE as usize {
        return 0;
    }
    let (max_local, min_local) = payload_thresholds(usable_size, is_table_leaf);
    if payload_size <= max_local {
        payload_size
    } else {
        let chunk = usable_size - 4;
        let k = min_local.saturating_add((payload_size - min_local) % chunk);
        if k <= max_local { k } else { min_local }
    }
}

#[inline]
fn reserve_payload(buf: &mut Vec<u8>, extra: usize, page: u32) -> Result<()> {
    if buf.try_reserve(extra).is_err() {
        return Err(SqliteError::CorruptPage {
            page,
            detail: format!("failed to reserve {extra} payload bytes"),
        });
    }
    Ok(())
}

#[inline]
fn slice_inline_payload(page_no: u32, rest: &[u8], payload_size: usize) -> Result<&[u8]> {
    if rest.len() < payload_size {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!(
                "truncated inline payload: need {payload_size}, have {}",
                rest.len()
            ),
        });
    }
    Ok(&rest[..payload_size])
}

fn read_payload<'a>(
    pager: &Pager,
    page_no: u32,
    usable_size: usize,
    payload_size_u64: u64,
    rest: &'a [u8],
    is_table_leaf: bool,
) -> Result<Cow<'a, [u8]>> {
    let max_possible_base = u64::from(pager.page_count()).saturating_mul((usable_size - 4) as u64);
    let max_possible = (usable_size as u64).saturating_add(max_possible_base);
    if payload_size_u64 > max_possible {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!(
                "payload size {payload_size_u64} exceeds maximum possible {max_possible}"
            ),
        });
    }
    let max_payload = pager.max_payload_bytes();
    let payload_size = usize::try_from(payload_size_u64)
        .ok()
        .filter(|&sz| sz <= max_payload)
        .ok_or_else(|| SqliteError::CorruptPage {
            page: page_no,
            detail: format!("payload size {payload_size_u64} exceeds payload budget {max_payload}"),
        })?;
    let (max_local, _) = payload_thresholds(usable_size, is_table_leaf);
    if payload_size <= max_local {
        return Ok(Cow::Borrowed(slice_inline_payload(
            page_no,
            rest,
            payload_size,
        )?));
    }

    let local_len = compute_local_payload_len(payload_size, usable_size, is_table_leaf);
    if rest.len() < local_len + 4 {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!(
                "truncated overflow cell: need {}, have {}",
                local_len + 4,
                rest.len()
            ),
        });
    }

    let mut next_pg = read_be_u32(rest, local_len);
    let mut out = Vec::new();
    let mut visited_overflow = HashSet::new();
    let chunk_cap = usable_size - 4;
    let mut copied_local = false;

    loop {
        let current_len = if copied_local { out.len() } else { local_len };
        if current_len >= payload_size {
            break;
        }
        if next_pg == 0 {
            return Err(SqliteError::CorruptPage {
                page: page_no,
                detail: "overflow chain terminated early".to_owned(),
            });
        }
        if next_pg == 1 {
            return Err(SqliteError::CorruptPage {
                page: page_no,
                detail: "page 1 referenced as overflow page".to_owned(),
            });
        }
        if !visited_overflow.insert(next_pg) {
            return Err(SqliteError::CycleDetected {
                kind: "overflow",
                page: next_pg,
            });
        }
        let ov_page = pager.read_page(next_pg)?;
        if !copied_local {
            reserve_payload(&mut out, payload_size.min(64 * 1024), page_no)?;
            out.extend_from_slice(&rest[..local_len]);
            copied_local = true;
        }
        let needed = payload_size - out.len();
        let take = needed.min(chunk_cap);
        reserve_payload(&mut out, take, page_no)?;
        out.extend_from_slice(&ov_page[4..4 + take]);
        next_pg = read_be_u32(&ov_page, 0);
    }

    if next_pg != 0 {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!("overflow chain has trailing page {next_pg} after payload completion"),
        });
    }

    Ok(Cow::Owned(out))
}

pub(crate) enum FoundPayload {
    Inline {
        page: Arc<[u8]>,
        start: usize,
        end: usize,
    },
    Overflow(Vec<u8>),
}

impl FoundPayload {
    #[inline]
    fn from_parts(page: Arc<[u8]>, payload_off: usize, len: usize, owned: Option<Vec<u8>>) -> Self {
        match owned {
            None => Self::Inline {
                page,
                start: payload_off,
                end: payload_off + len,
            },
            Some(buf) => Self::Overflow(buf),
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { page, start, end } => &page[*start..*end],
            Self::Overflow(buf) => buf.as_slice(),
        }
    }
}

fn read_table_interior_cell(
    page: &[u8],
    page_no: u32,
    hdr: &ParsedPageHeader,
    idx: usize,
    usable: usize,
) -> Result<(u32, i64)> {
    let off = cell_offset(page, page_no, hdr, idx, usable)?;
    let cell = &page[off..usable];
    if cell.len() < 5 {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!("truncated interior table cell {idx}"),
        });
    }
    let left_child = read_be_u32(cell, 0);
    let (key_rowid, _) = decode_varint_i64(&cell[4..])?;
    Ok((left_child, key_rowid))
}

fn read_table_leaf_rowid(
    page: &[u8],
    page_no: u32,
    hdr: &ParsedPageHeader,
    idx: usize,
    usable: usize,
) -> Result<(i64, usize, u64)> {
    let off = cell_offset(page, page_no, hdr, idx, usable)?;
    let cell = &page[off..usable];
    let (payload_size, n1) = decode_varint(cell)?;
    let (rowid, n2) = decode_varint_i64(&cell[n1..])?;
    Ok((rowid, off + n1 + n2, payload_size))
}

fn read_table_leaf_row(
    pager: &Pager,
    page: &[u8],
    page_no: u32,
    hdr: &ParsedPageHeader,
    idx: usize,
    usable: usize,
) -> Result<(i64, Vec<Value>)> {
    let (rowid, payload_off, payload_size) =
        read_table_leaf_rowid(page, page_no, hdr, idx, usable)?;
    let payload = read_payload(
        pager,
        page_no,
        usable,
        payload_size,
        &page[payload_off..usable],
        true,
    )?;
    let record = decode_record(&payload, pager.header().text_encoding)?;
    Ok((rowid, record))
}

#[inline]
fn read_index_cell_raw<'a>(
    pager: &Pager,
    page: &'a [u8],
    page_no: u32,
    hdr: &ParsedPageHeader,
    idx: usize,
    usable: usize,
    max_inline_local: usize,
) -> Result<(u32, usize, Cow<'a, [u8]>)> {
    let off = cell_offset(page, page_no, hdr, idx, usable)?;
    let cell = &page[off..usable];
    let (left_child, varint_start) = if hdr.is_interior {
        if cell.len() < 5 {
            return Err(SqliteError::CorruptPage {
                page: page_no,
                detail: format!("truncated interior index cell {idx}"),
            });
        }
        (read_be_u32(cell, 0), 4)
    } else {
        (0, 0)
    };
    let (payload_size, n1) = decode_varint(&cell[varint_start..])?;
    let payload_off = off + varint_start + n1;
    let rest = &page[payload_off..usable];
    let payload = if payload_size <= max_inline_local as u64 {
        #[allow(clippy::cast_possible_truncation)]
        Cow::Borrowed(slice_inline_payload(page_no, rest, payload_size as usize)?)
    } else {
        read_payload(pager, page_no, usable, payload_size, rest, false)?
    };
    Ok((left_child, payload_off, payload))
}

fn read_index_cell(
    pager: &Pager,
    page: &[u8],
    page_no: u32,
    hdr: &ParsedPageHeader,
    idx: usize,
    usable: usize,
) -> Result<(u32, Vec<Value>)> {
    let max_inline_local = payload_thresholds(usable, false)
        .0
        .min(pager.max_payload_bytes());
    let (left_child, _, payload) =
        read_index_cell_raw(pager, page, page_no, hdr, idx, usable, max_inline_local)?;
    let record = decode_record(&payload, pager.header().text_encoding)?;
    Ok((left_child, record))
}

/// Scan all rows `(rowid, columns)` in a table B-tree in ascending `rowid` order.
pub fn scan_table<F>(pager: &Pager, root_page: u32, mut visit: F) -> Result<()>
where
    F: FnMut(i64, Vec<Value>) -> Result<bool>,
{
    let mut visited = HashSet::new();
    let _ = scan_table_node(pager, root_page, 0, &mut visited, &mut visit)?;
    Ok(())
}

fn load_checked_page(
    pager: &Pager,
    page_no: u32,
    depth: usize,
    expected: BTreeKind,
) -> Result<(Arc<[u8]>, ParsedPageHeader, usize)> {
    if depth > 0 && page_no == 1 {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: "page 1 referenced as B-tree child page".to_owned(),
        });
    }
    let usable = pager.header().usable_size as usize;
    let page = pager.read_page(page_no)?;
    let hdr = parse_page_header(&page, page_no, usable, expected)?;
    Ok((page, hdr, usable))
}

fn enter_page(
    pager: &Pager,
    page_no: u32,
    depth: usize,
    visited: &mut HashSet<u32>,
    expected: BTreeKind,
) -> Result<(Arc<[u8]>, ParsedPageHeader, usize)> {
    if depth >= MAX_BTREE_DEPTH {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!("B-tree depth exceeds maximum {MAX_BTREE_DEPTH}"),
        });
    }
    if !visited.insert(page_no) {
        return Err(SqliteError::CycleDetected {
            kind: "btree",
            page: page_no,
        });
    }
    load_checked_page(pager, page_no, depth, expected)
}

fn enter_page_point(
    pager: &Pager,
    page_no: u32,
    depth: usize,
    visited: &mut [u32; MAX_BTREE_DEPTH],
    expected: BTreeKind,
) -> Result<(Arc<[u8]>, ParsedPageHeader, usize)> {
    if depth >= MAX_BTREE_DEPTH {
        return Err(SqliteError::CorruptPage {
            page: page_no,
            detail: format!("B-tree depth exceeds maximum {MAX_BTREE_DEPTH}"),
        });
    }
    if visited[..depth].contains(&page_no) {
        return Err(SqliteError::CycleDetected {
            kind: "btree",
            page: page_no,
        });
    }
    visited[depth] = page_no;
    load_checked_page(pager, page_no, depth, expected)
}

fn scan_table_node(
    pager: &Pager,
    page_no: u32,
    depth: usize,
    visited: &mut HashSet<u32>,
    visit: &mut dyn FnMut(i64, Vec<Value>) -> Result<bool>,
) -> Result<bool> {
    let (page, hdr, usable) = enter_page(pager, page_no, depth, visited, BTreeKind::Table)?;

    if hdr.is_interior {
        for i in 0..hdr.cell_count {
            let (left_child, _) = read_table_interior_cell(&page, page_no, &hdr, i, usable)?;
            if !scan_table_node(pager, left_child, depth + 1, visited, visit)? {
                return Ok(false);
            }
        }
        scan_table_node(pager, hdr.right_child, depth + 1, visited, visit)
    } else {
        for i in 0..hdr.cell_count {
            let (rowid, row) = read_table_leaf_row(pager, &page, page_no, &hdr, i, usable)?;
            if !visit(rowid, row)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

pub(crate) fn find_rowid_cell(
    pager: &Pager,
    root_page: u32,
    target: i64,
) -> Result<Option<FoundPayload>> {
    let mut visited = [0_u32; MAX_BTREE_DEPTH];
    let mut depth = 0;
    let mut page_no = root_page;

    loop {
        let (page, hdr, usable) =
            enter_page_point(pager, page_no, depth, &mut visited, BTreeKind::Table)?;

        if hdr.is_interior {
            let mut lo = 0;
            let mut hi = hdr.cell_count;
            let mut left_target = None;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let (left_child, key) =
                    read_table_interior_cell(&page, page_no, &hdr, mid, usable)?;
                if key < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                    left_target = Some(left_child);
                }
            }
            page_no = left_target.unwrap_or(hdr.right_child);
            depth += 1;
        } else {
            let mut lo = 0;
            let mut hi = hdr.cell_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let (rowid, payload_off, payload_size) =
                    read_table_leaf_rowid(&page, page_no, &hdr, mid, usable)?;
                match rowid.cmp(&target) {
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                    Ordering::Equal => {
                        let payload = read_payload(
                            pager,
                            page_no,
                            usable,
                            payload_size,
                            &page[payload_off..usable],
                            true,
                        )?;
                        let len = payload.len();
                        let owned = match payload {
                            Cow::Borrowed(_) => None,
                            Cow::Owned(buf) => Some(buf),
                        };
                        return Ok(Some(FoundPayload::from_parts(
                            page,
                            payload_off,
                            len,
                            owned,
                        )));
                    }
                }
            }
            return Ok(None);
        }
    }
}

pub(crate) fn find_index_cell(
    pager: &Pager,
    root_page: u32,
    keys: &[ValueRef<'_>],
    collations: &[Collation],
    orders: &[SortOrder],
) -> Result<Option<FoundPayload>> {
    let mut visited = [0_u32; MAX_BTREE_DEPTH];
    let mut depth = 0;
    let mut page_no = root_page;
    let encoding = pager.header().text_encoding;
    let max_inline_local = payload_thresholds(pager.header().usable_size as usize, false)
        .0
        .min(pager.max_payload_bytes());
    let mut utf16_scratch = String::new();

    loop {
        let (page, hdr, usable) =
            enter_page_point(pager, page_no, depth, &mut visited, BTreeKind::Index)?;

        let mut lo = 0;
        let mut hi = hdr.cell_count;
        let mut left_target = None;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (left_child, payload_off, payload) =
                read_index_cell_raw(pager, &page, page_no, &hdr, mid, usable, max_inline_local)?;
            let ord = cmp_record_against_bounds_raw(
                &payload,
                keys,
                None,
                collations,
                orders,
                encoding,
                &mut utf16_scratch,
            )?;
            match ord {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => {
                    hi = mid;
                    left_target = Some(left_child);
                }
                Ordering::Equal => {
                    let len = payload.len();
                    let owned = match payload {
                        Cow::Borrowed(_) => None,
                        Cow::Owned(buf) => Some(buf),
                    };
                    return Ok(Some(FoundPayload::from_parts(
                        page,
                        payload_off,
                        len,
                        owned,
                    )));
                }
            }
        }
        if !hdr.is_interior {
            return Ok(None);
        }
        page_no = left_target.unwrap_or(hdr.right_child);
        depth += 1;
    }
}

/// Binary-search a table B-tree by `rowid`.
pub fn lookup_rowid(pager: &Pager, root_page: u32, target: i64) -> Result<Option<Vec<Value>>> {
    let Some(found) = find_rowid_cell(pager, root_page, target)? else {
        return Ok(None);
    };
    let row = decode_record(found.as_slice(), pager.header().text_encoding)?;
    Ok(Some(row))
}

/// Range-scan a table B-tree across `low..=high` rowid bounds.
pub fn range_rowid<F>(
    pager: &Pager,
    root_page: u32,
    low: Bound<i64>,
    high: Bound<i64>,
    mut visit: F,
) -> Result<()>
where
    F: FnMut(i64, Vec<Value>) -> Result<bool>,
{
    let mut visited = HashSet::new();
    let _ = range_rowid_node(pager, root_page, 0, low, high, &mut visited, &mut visit)?;
    Ok(())
}

fn rowid_meets_low(rowid: i64, low: Bound<i64>) -> bool {
    match low {
        Bound::Unbounded => true,
        Bound::Included(v) => rowid >= v,
        Bound::Excluded(v) => rowid > v,
    }
}

fn rowid_exceeds_high(rowid: i64, high: Bound<i64>) -> bool {
    match high {
        Bound::Unbounded => false,
        Bound::Included(v) => rowid > v,
        Bound::Excluded(v) => rowid >= v,
    }
}

fn range_rowid_node(
    pager: &Pager,
    page_no: u32,
    depth: usize,
    low: Bound<i64>,
    high: Bound<i64>,
    visited: &mut HashSet<u32>,
    visit: &mut dyn FnMut(i64, Vec<Value>) -> Result<bool>,
) -> Result<bool> {
    let (page, hdr, usable) = enter_page(pager, page_no, depth, visited, BTreeKind::Table)?;

    if hdr.is_interior {
        let mut lo = 0;
        let mut hi = hdr.cell_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (_, sep) = read_table_interior_cell(&page, page_no, &hdr, mid, usable)?;
            if rowid_meets_low(sep, low) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        for i in lo..hdr.cell_count {
            let (left_child, sep) = read_table_interior_cell(&page, page_no, &hdr, i, usable)?;
            if !range_rowid_node(pager, left_child, depth + 1, low, high, visited, visit)? {
                return Ok(false);
            }
            if rowid_exceeds_high(sep, high) {
                return Ok(true);
            }
        }
        range_rowid_node(pager, hdr.right_child, depth + 1, low, high, visited, visit)
    } else {
        let mut lo = 0;
        let mut hi = hdr.cell_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (rowid, _, _) = read_table_leaf_rowid(&page, page_no, &hdr, mid, usable)?;
            if rowid_meets_low(rowid, low) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        for i in lo..hdr.cell_count {
            let (rowid, _, _) = read_table_leaf_rowid(&page, page_no, &hdr, i, usable)?;
            if rowid_exceeds_high(rowid, high) {
                break;
            }
            let (_, row) = read_table_leaf_row(pager, &page, page_no, &hdr, i, usable)?;
            if !visit(rowid, row)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Scan all entries in an index or `WITHOUT ROWID` B-tree in sorted index order.
pub fn scan_index<F>(pager: &Pager, root_page: u32, mut visit: F) -> Result<()>
where
    F: FnMut(Vec<Value>) -> Result<bool>,
{
    let mut visited = HashSet::new();
    let _ = scan_index_node(pager, root_page, 0, &mut visited, &mut visit)?;
    Ok(())
}

fn scan_index_node(
    pager: &Pager,
    page_no: u32,
    depth: usize,
    visited: &mut HashSet<u32>,
    visit: &mut dyn FnMut(Vec<Value>) -> Result<bool>,
) -> Result<bool> {
    let (page, hdr, usable) = enter_page(pager, page_no, depth, visited, BTreeKind::Index)?;

    if hdr.is_interior {
        for i in 0..hdr.cell_count {
            let (left_child, entry) = read_index_cell(pager, &page, page_no, &hdr, i, usable)?;
            if !scan_index_node(pager, left_child, depth + 1, visited, visit)? {
                return Ok(false);
            }
            if !visit(entry)? {
                return Ok(false);
            }
        }
        scan_index_node(pager, hdr.right_child, depth + 1, visited, visit)
    } else {
        for i in 0..hdr.cell_count {
            let (_, entry) = read_index_cell(pager, &page, page_no, &hdr, i, usable)?;
            if !visit(entry)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Search an index or `WITHOUT ROWID` B-tree over a prefix equality + optional range specification.
pub fn search_index<F>(
    pager: &Pager,
    root_page: u32,
    spec: &IndexSearchSpec<'_>,
    mut visit: F,
) -> Result<()>
where
    F: FnMut(Vec<Value>) -> Result<bool>,
{
    let mut visited = HashSet::new();
    let eq_refs: Vec<ValueRef<'_>> = spec.eq_prefix.iter().map(Value::as_ref).collect();
    let col_idx = spec.eq_prefix.len();
    let (coll, ord) = key_col_meta(spec, col_idx);
    let btree_low = match ord {
        SortOrder::Asc => spec.lower.map(Value::as_ref),
        SortOrder::Desc => spec.upper.map(Value::as_ref),
    };
    let lower_next = Some((btree_low, coll, ord));
    let mut utf16_scratch = String::new();
    let _ = search_index_node(
        pager,
        root_page,
        0,
        spec,
        &eq_refs,
        lower_next,
        &mut utf16_scratch,
        &mut visited,
        &mut visit,
    )?;
    Ok(())
}

fn key_col_meta(spec: &IndexSearchSpec<'_>, idx: usize) -> (Collation, SortOrder) {
    let coll = spec
        .collations
        .get(idx)
        .copied()
        .unwrap_or(Collation::Binary);
    let ord = spec.orders.get(idx).copied().unwrap_or(SortOrder::Asc);
    (coll, ord)
}

fn cmp_entry_prefix(
    entry: &[Value],
    spec: &IndexSearchSpec<'_>,
    encoding: crate::header::TextEncoding,
) -> Ordering {
    for (idx, target) in spec.eq_prefix.iter().enumerate() {
        let Some(actual) = entry.get(idx) else {
            return Ordering::Less;
        };
        let (coll, ord) = key_col_meta(spec, idx);
        let c = crate::record::cmp_index_value(actual, target, coll, ord, encoding);
        if c != Ordering::Equal {
            return c;
        }
    }
    Ordering::Equal
}

fn entry_after_upper(
    entry: &[Value],
    spec: &IndexSearchSpec<'_>,
    encoding: crate::header::TextEncoding,
) -> bool {
    match cmp_entry_prefix(entry, spec, encoding) {
        Ordering::Less => return false,
        Ordering::Greater => return true,
        Ordering::Equal => {}
    }
    let col_idx = spec.eq_prefix.len();
    let (coll, ord) = key_col_meta(spec, col_idx);
    let btree_high = match ord {
        SortOrder::Asc => spec.upper,
        SortOrder::Desc => spec.lower,
    };
    let Some(actual) = entry.get(col_idx) else {
        return false;
    };
    match btree_high {
        Bound::Unbounded => false,
        Bound::Included(v) => {
            crate::record::cmp_index_value(actual, v, coll, ord, encoding) == Ordering::Greater
        }
        Bound::Excluded(v) => {
            crate::record::cmp_index_value(actual, v, coll, ord, encoding) != Ordering::Less
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn search_index_node(
    pager: &Pager,
    page_no: u32,
    depth: usize,
    spec: &IndexSearchSpec<'_>,
    eq_refs: &[ValueRef<'_>],
    lower_next: Option<(Bound<ValueRef<'_>>, Collation, SortOrder)>,
    utf16_scratch: &mut String,
    visited: &mut HashSet<u32>,
    visit: &mut dyn FnMut(Vec<Value>) -> Result<bool>,
) -> Result<bool> {
    let encoding = pager.header().text_encoding;
    let (page, hdr, usable) = enter_page(pager, page_no, depth, visited, BTreeKind::Index)?;
    let max_inline_local = payload_thresholds(usable, false)
        .0
        .min(pager.max_payload_bytes());

    let mut lo = 0;
    let mut hi = hdr.cell_count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let (_, _, payload) =
            read_index_cell_raw(pager, &page, page_no, &hdr, mid, usable, max_inline_local)?;
        let ord = cmp_record_against_bounds_raw(
            &payload,
            eq_refs,
            lower_next,
            spec.collations,
            spec.orders,
            encoding,
            utf16_scratch,
        )?;
        if ord == Ordering::Less {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if hdr.is_interior {
        for i in lo..hdr.cell_count {
            let (left_child, entry) = read_index_cell(pager, &page, page_no, &hdr, i, usable)?;
            if !search_index_node(
                pager,
                left_child,
                depth + 1,
                spec,
                eq_refs,
                lower_next,
                utf16_scratch,
                visited,
                visit,
            )? {
                return Ok(false);
            }
            if entry_after_upper(&entry, spec, encoding) {
                return Ok(true);
            }
            if !visit(entry)? {
                return Ok(false);
            }
        }
        search_index_node(
            pager,
            hdr.right_child,
            depth + 1,
            spec,
            eq_refs,
            lower_next,
            utf16_scratch,
            visited,
            visit,
        )
    } else {
        for i in lo..hdr.cell_count {
            let (_, entry) = read_index_cell(pager, &page, page_no, &hdr, i, usable)?;
            if entry_after_upper(&entry, spec, encoding) {
                break;
            }
            if !visit(entry)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::reserve_payload;
    use crate::error::SqliteError;

    #[test]
    fn reserve_payload_oom_returns_corrupt_page() {
        let mut buf = Vec::new();
        assert!(matches!(
            reserve_payload(core::hint::black_box(&mut buf), usize::MAX, 7),
            Err(SqliteError::CorruptPage { page: 7, .. })
        ));
    }
}
