// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Read-only `SQLite` page reader with bounded LRU page cache.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use crate::error::{Result, SqliteError};
use crate::header::DatabaseHeader;

/// Default number of cached database pages in the bounded LRU cache.
pub const DEFAULT_CACHE_PAGES: usize = 256;

/// Default maximum decoded record/overflow payload size in bytes (64 MiB).
pub const DEFAULT_MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
struct PageIdHasher(u64);

impl Hasher for PageIdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// Runtime statistics for the pager's bounded LRU page cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    /// Number of page requests served from cache.
    pub hits: u64,
    /// Number of page requests that required reading from the underlying backing store.
    pub misses: u64,
    /// Number of pages evicted from the cache due to capacity limits.
    pub evictions: u64,
    /// Current number of resident pages in cache.
    pub entries: usize,
    /// Maximum number of resident pages permitted in cache.
    pub capacity: usize,
}

struct LruNode {
    page: u32,
    prev: usize,
    next: usize,
    data: Arc<[u8]>,
}

struct LruCache {
    capacity: usize,
    index: HashMap<u32, usize, BuildHasherDefault<PageIdHasher>>,
    slots: Vec<LruNode>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl LruCache {
    fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity.min(1024) + 1);
        slots.push(LruNode {
            page: 0,
            prev: 0,
            next: 0,
            data: Arc::from([]),
        });
        Self {
            capacity,
            index: HashMap::with_capacity_and_hasher(
                capacity.min(1024),
                BuildHasherDefault::default(),
            ),
            slots,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    fn detach(&mut self, idx: usize) {
        let p = self.slots[idx].prev;
        let n = self.slots[idx].next;
        self.slots[p].next = n;
        self.slots[n].prev = p;
    }

    #[inline]
    fn attach_front(&mut self, idx: usize) {
        let first = self.slots[0].next;
        self.slots[idx].prev = 0;
        self.slots[idx].next = first;
        self.slots[first].prev = idx;
        self.slots[0].next = idx;
    }

    #[inline]
    fn get(&mut self, page: u32) -> Option<Arc<[u8]>> {
        let &idx = self.index.get(&page)?;
        if self.slots[0].next != idx {
            self.detach(idx);
            self.attach_front(idx);
        }
        self.hits += 1;
        Some(Arc::clone(&self.slots[idx].data))
    }

    fn insert(&mut self, page: u32, data: Arc<[u8]>) {
        if self.capacity == 0 {
            return;
        }
        if self.index.len() >= self.capacity {
            let victim = self.slots[0].prev;
            let old_page = self.slots[victim].page;
            self.index.remove(&old_page);
            self.detach(victim);
            self.slots[victim].page = page;
            self.slots[victim].data = data;
            self.attach_front(victim);
            self.index.insert(page, victim);
            self.evictions += 1;
            return;
        }
        let idx = self.slots.len();
        self.slots.push(LruNode {
            page,
            prev: 0,
            next: 0,
            data,
        });
        self.attach_front(idx);
        self.index.insert(page, idx);
    }

    fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.index.len(),
            capacity: self.capacity,
        }
    }
}

enum PageSource {
    File(File),
    Bytes(Arc<[u8]>),
}

impl PageSource {
    fn read_page_raw(&mut self, page: u32, page_size: usize) -> Result<Arc<[u8]>> {
        match self {
            Self::File(file) => {
                let file_offset = u64::from(page - 1) * (page_size as u64);
                file.seek(SeekFrom::Start(file_offset))?;
                let mut buf = vec![0_u8; page_size];
                file.read_exact(&mut buf)?;
                Ok(Arc::from(buf))
            }
            Self::Bytes(bytes) => {
                let start = (page as usize - 1) * page_size;
                let end = start + page_size;
                Ok(Arc::from(&bytes[start..end]))
            }
        }
    }
}

struct PagerState {
    source: PageSource,
    cache: LruCache,
}

/// Read-only page-level I/O manager backed by a file or in-memory slice and a bounded LRU cache.
pub struct Pager {
    header: DatabaseHeader,
    page_count: u32,
    max_payload_bytes: usize,
    state: RefCell<PagerState>,
}

impl Pager {
    /// Open a `SQLite` v3 database file with the given LRU cache capacity (in pages).
    pub fn open_file(path: &Path, cache_capacity: usize) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.seek(SeekFrom::End(0))?;
        if file_len < 100 {
            return Err(SqliteError::InvalidHeader(format!(
                "file length {file_len} is smaller than 100-byte header"
            )));
        }
        file.seek(SeekFrom::Start(0))?;
        let mut hdr_buf = [0_u8; 100];
        file.read_exact(&mut hdr_buf)?;
        let header = DatabaseHeader::parse(&hdr_buf)?;
        let page_count = compute_page_count(file_len, header.page_size)?;
        Ok(Self {
            header,
            page_count,
            max_payload_bytes: DEFAULT_MAX_PAYLOAD_BYTES,
            state: RefCell::new(PagerState {
                source: PageSource::File(file),
                cache: LruCache::new(cache_capacity),
            }),
        })
    }

    /// Open a `SQLite` v3 database from an in-memory byte slice with the given LRU cache capacity.
    pub fn open_bytes(bytes: &[u8], cache_capacity: usize) -> Result<Self> {
        let header = DatabaseHeader::parse(bytes)?;
        let file_len = bytes.len() as u64;
        let page_count = compute_page_count(file_len, header.page_size)?;
        Ok(Self {
            header,
            page_count,
            max_payload_bytes: DEFAULT_MAX_PAYLOAD_BYTES,
            state: RefCell::new(PagerState {
                source: PageSource::Bytes(Arc::from(bytes)),
                cache: LruCache::new(cache_capacity),
            }),
        })
    }

    /// Return the parsed 100-byte database header.
    #[must_use]
    pub fn header(&self) -> &DatabaseHeader {
        &self.header
    }

    /// Return the number of complete database pages available in the backing store.
    #[must_use]
    pub fn page_count(&self) -> u32 {
        self.page_count
    }

    /// Return the configured maximum record/overflow payload memory budget in bytes.
    #[must_use]
    pub fn max_payload_bytes(&self) -> usize {
        self.max_payload_bytes
    }

    /// Set the maximum permitted record/overflow payload memory budget in bytes.
    pub fn set_max_payload_bytes(&mut self, max_bytes: usize) {
        self.max_payload_bytes = max_bytes;
    }

    /// Return current LRU page-cache hit/miss/eviction counters.
    #[must_use]
    pub fn cache_stats(&self) -> CacheStats {
        self.state.borrow().cache.stats()
    }

    /// Read a 1-based database page, serving from the LRU cache when resident.
    pub fn read_page(&self, page: u32) -> Result<Arc<[u8]>> {
        if page == 0 || page > self.page_count {
            return Err(SqliteError::PageOutOfBounds {
                page,
                page_count: self.page_count,
            });
        }
        let mut state = self.state.borrow_mut();
        if let Some(cached) = state.cache.get(page) {
            return Ok(cached);
        }
        state.cache.misses += 1;
        let page_size = self.header.page_size as usize;
        let data = state.source.read_page_raw(page, page_size)?;
        state.cache.insert(page, Arc::clone(&data));
        Ok(data)
    }
}

fn compute_page_count(file_len: u64, page_size: u32) -> Result<u32> {
    let ps = u64::from(page_size);
    if file_len < ps {
        return Err(SqliteError::InvalidHeader(format!(
            "file length {file_len} is smaller than one {page_size}-byte page"
        )));
    }
    let count = file_len / ps;
    if count > u64::from(u32::MAX) {
        return Err(SqliteError::InvalidHeader(format!(
            "page count exceeds u32::MAX for length {file_len}"
        )));
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok(count as u32)
}

#[cfg(test)]
mod tests {
    use super::PageIdHasher;
    use std::hash::Hasher;

    #[test]
    fn page_id_hasher_bytes_and_u32() {
        let mut h = PageIdHasher::default();
        h.write(&[1, 2, 3, 4]);
        assert_ne!(h.finish(), 0);
        h.write_u32(42);
        assert_ne!(h.finish(), 0);
    }
}
