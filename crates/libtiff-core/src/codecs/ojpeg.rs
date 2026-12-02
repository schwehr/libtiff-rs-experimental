// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Decode-only Old-style JPEG (`Compression = 6`, Adobe TIFF `TechNote` 2 `OJPEG`) stream
//! reconstructor delegating decoded frames to `jpeg-rs`.

use core::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use crate::codec_bridge::{
    CodecOptionValue, RasterCodec, TrackedSlot, check_decompression_budget_resolved,
};
use crate::codecs::{Codec, CodecParams};
use crate::common::{
    AllocTracker, OwnedAllocReservation, Photometric, PlanarConfig, Result, TiffError, TiffIo,
    compression,
};
use crate::raster_io::TiffFile;
use crate::strile::StrileLayout;
use crate::tags::{TagValue, tag_ids};
use jpeg_rs::{decode_raw_mcu, decode_with_options};

use super::jpeg::{
    JPEGCOLORMODE_RAW, JPEGCOLORMODE_RGB, JPEGPROC_BASELINE, JPEGPROC_LOSSLESS, JpegCodec,
};
use super::{req_i32, req_u32, req_u64, strile_geometry};

const MARKER_SOI: u8 = 0xD8;
const MARKER_EOI: u8 = 0xD9;
const MARKER_SOS: u8 = 0xDA;
const MARKER_DQT: u8 = 0xDB;
const MARKER_DRI: u8 = 0xDD;
const MARKER_DHT: u8 = 0xC4;
const MARKER_SOF0: u8 = 0xC0;
const MARKER_SOF3: u8 = 0xC3;

const OJPEG_MAX_TABLES: usize = 4;
const OJPEG_OPT_PREPARE_STATE: u32 = 0x7FFF_0001;

/// Decode-only Old-style JPEG (`Compression = 6`, `OJPEG`) TIFF raster codec.
pub struct OjpegCodec {
    jpeg_proc: u32,
    jpeg_if_offset: u64,
    jpeg_if_byte_count: u64,
    restart_interval: u16,
    color_mode: i32,
    q_tables: Option<Arc<[Vec<u8>]>>,
    dc_tables: Option<Arc<[Vec<u8>]>>,
    ac_tables: Option<Arc<[Vec<u8>]>>,
    jif_stream: Option<Arc<Vec<u8>>>,
    jif_summary: Option<MarkerSummary>,
    tables_res: Option<Arc<Vec<OwnedAllocReservation>>>,
    explicit_subsampling: Option<[u8; 2]>,
    observed_subsampling: AtomicU32,
    scratch_stream: Vec<u8>,
    scratch_res: TrackedSlot,
}

impl core::fmt::Debug for OjpegCodec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OjpegCodec")
            .field("jpeg_proc", &self.jpeg_proc)
            .field("jpeg_if_offset", &self.jpeg_if_offset)
            .field("jpeg_if_byte_count", &self.jpeg_if_byte_count)
            .field("restart_interval", &self.restart_interval)
            .field("q_tables", &self.q_tables_slice().len())
            .field("dc_tables", &self.dc_tables_slice().len())
            .field("ac_tables", &self.ac_tables_slice().len())
            .field("has_jif_stream", &self.jif_stream.is_some())
            .finish_non_exhaustive()
    }
}

impl Clone for OjpegCodec {
    fn clone(&self) -> Self {
        Self {
            jpeg_proc: self.jpeg_proc,
            jpeg_if_offset: self.jpeg_if_offset,
            jpeg_if_byte_count: self.jpeg_if_byte_count,
            restart_interval: self.restart_interval,
            color_mode: self.color_mode,
            q_tables: self.q_tables.clone(),
            dc_tables: self.dc_tables.clone(),
            ac_tables: self.ac_tables.clone(),
            jif_stream: self.jif_stream.clone(),
            jif_summary: self.jif_summary,
            tables_res: self.tables_res.clone(),
            explicit_subsampling: self.explicit_subsampling,
            observed_subsampling: AtomicU32::new(self.observed_subsampling.load(Ordering::Relaxed)),
            scratch_stream: Vec::new(),
            scratch_res: TrackedSlot::new(),
        }
    }
}

impl Default for OjpegCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl OjpegCodec {
    /// Creates an `OJPEG` (`Compression = 6`) decode-only codec.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            jpeg_proc: JPEGPROC_BASELINE,
            jpeg_if_offset: 0,
            jpeg_if_byte_count: 0,
            restart_interval: 0,
            color_mode: JPEGCOLORMODE_RAW,
            q_tables: None,
            dc_tables: None,
            ac_tables: None,
            jif_stream: None,
            jif_summary: None,
            tables_res: None,
            explicit_subsampling: None,
            observed_subsampling: AtomicU32::new(0),
            scratch_stream: Vec::new(),
            scratch_res: TrackedSlot::new(),
        }
    }

    #[inline]
    fn q_tables_slice(&self) -> &[Vec<u8>] {
        self.q_tables.as_deref().unwrap_or(&[])
    }

    #[inline]
    fn dc_tables_slice(&self) -> &[Vec<u8>] {
        self.dc_tables.as_deref().unwrap_or(&[])
    }

    #[inline]
    fn ac_tables_slice(&self) -> &[Vec<u8>] {
        self.ac_tables.as_deref().unwrap_or(&[])
    }

    /// Inspects an OJPEG stream's first `SOF` marker (or embedded JIF header) for `[H, V]`.
    #[must_use]
    pub fn inspect_sof_subsampling(data: &[u8]) -> Option<[u8; 2]> {
        JpegCodec::inspect_sof_subsampling(data)
    }

    /// Attaches an embedded JPEG Interchange Format stream read from `JPEGIFOFFSET`.
    pub fn set_jif_stream(&mut self, jif: Vec<u8>) {
        self.tables_res = None;
        self.jif_summary = Self::scan_markers(&jif).ok();
        self.jif_stream = Some(Arc::new(jif));
    }

    /// Sets parsed raw quantization table payloads (`64` bytes for 8-bit, `128` bytes for 16-bit).
    pub fn set_q_tables(&mut self, tables: Vec<Vec<u8>>) -> Result<()> {
        for tbl in &tables {
            if tbl.len() != 64 && tbl.len() != 128 {
                return Err(TiffError::CodecError(format!(
                    "invalid OJPEG quantization table length {}",
                    tbl.len()
                )));
            }
        }
        self.q_tables = Some(Arc::from(tables));
        Ok(())
    }

    /// Sets parsed raw Huffman table payloads (`16` BITS bytes + symbol values).
    pub fn set_huff_tables(&mut self, is_ac: bool, tables: Vec<Vec<u8>>) -> Result<()> {
        for tbl in &tables {
            let _ = Self::validate_huff_spec(tbl)?;
        }
        if is_ac {
            self.ac_tables = Some(Arc::from(tables));
        } else {
            self.dc_tables = Some(Arc::from(tables));
        }
        Ok(())
    }

    fn current_subsampling(&self) -> [u8; 2] {
        let obs = self.observed_subsampling.load(Ordering::Relaxed);
        if obs != 0 {
            return [((obs >> 16) & 0xFF) as u8, (obs & 0xFF) as u8];
        }
        self.explicit_subsampling.unwrap_or([2, 2])
    }

    fn validate_huff_spec(tbl: &[u8]) -> Result<usize> {
        if tbl.len() < 16 {
            return Err(TiffError::CodecError(String::from(
                "OJPEG Huffman table shorter than 16 count bytes",
            )));
        }
        let val_count: usize = tbl[..16].iter().map(|&b| usize::from(b)).sum();
        if val_count > 256 || tbl.len() != 16 + val_count {
            return Err(TiffError::CodecError(format!(
                "OJPEG Huffman table count sum {val_count} mismatches byte length {}",
                tbl.len()
            )));
        }
        Ok(16 + val_count)
    }

    fn parse_q_tables_blob(blob: &[u8]) -> Result<Vec<Vec<u8>>> {
        if blob.is_empty() {
            return Err(TiffError::CodecError(String::from(
                "empty OJPEG JPEGQTables payload",
            )));
        }
        if blob.len() >= 4 && blob[0] == 0xFF && blob[1] == MARKER_DQT {
            return Self::extract_dqt_chunks(blob);
        }
        if blob.len().is_multiple_of(64) {
            let tables: Vec<Vec<u8>> = blob.chunks_exact(64).map(<[u8]>::to_vec).collect();
            if tables.len() <= 4 {
                return Ok(tables);
            }
        }
        Err(TiffError::CodecError(format!(
            "invalid OJPEG JPEGQTables length {}",
            blob.len()
        )))
    }

    fn extract_dqt_chunks(mut blob: &[u8]) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::new();
        while !blob.is_empty() {
            if blob.len() < 4 || blob[0] != 0xFF || blob[1] != MARKER_DQT {
                return Err(TiffError::CodecError(String::from(
                    "malformed OJPEG DQT marker sequence",
                )));
            }
            let seg_len = usize::from(u16::from_be_bytes([blob[2], blob[3]]));
            if seg_len < 67 || 2 + seg_len > blob.len() {
                return Err(TiffError::CodecError(String::from(
                    "truncated OJPEG DQT marker segment",
                )));
            }
            let mut pos = 4usize;
            let seg_end = 2 + seg_len;
            while pos < seg_end {
                let pq_tq = blob[pos];
                pos += 1;
                let pq = pq_tq >> 4;
                let bytes = match pq {
                    0 => 64usize,
                    1 => 128usize,
                    _ => {
                        return Err(TiffError::CodecError(String::from(
                            "invalid OJPEG DQT precision",
                        )));
                    }
                };
                if pos + bytes > seg_end {
                    return Err(TiffError::CodecError(String::from(
                        "truncated OJPEG DQT table data",
                    )));
                }
                out.push(blob[pos..pos + bytes].to_vec());
                pos += bytes;
            }
            blob = &blob[seg_end..];
        }
        Ok(out)
    }

    fn parse_huff_tables_blob(mut blob: &[u8]) -> Result<Vec<Vec<u8>>> {
        if blob.is_empty() {
            return Err(TiffError::CodecError(String::from(
                "empty OJPEG Huffman tables payload",
            )));
        }
        let mut out = Vec::new();
        if blob.len() >= 4 && blob[0] == 0xFF && blob[1] == MARKER_DHT {
            while !blob.is_empty() {
                if blob.len() < 4 || blob[0] != 0xFF || blob[1] != MARKER_DHT {
                    return Err(TiffError::CodecError(String::from(
                        "malformed OJPEG DHT marker sequence",
                    )));
                }
                let seg_len = usize::from(u16::from_be_bytes([blob[2], blob[3]]));
                if seg_len < 19 || 2 + seg_len > blob.len() {
                    return Err(TiffError::CodecError(String::from(
                        "truncated OJPEG DHT marker segment",
                    )));
                }
                let mut pos = 4usize;
                let seg_end = 2 + seg_len;
                while pos < seg_end {
                    pos += 1; // skip Tc/Th
                    if pos + 16 > seg_end {
                        return Err(TiffError::CodecError(String::from(
                            "truncated OJPEG DHT counts",
                        )));
                    }
                    let count: usize = blob[pos..pos + 16].iter().map(|&b| usize::from(b)).sum();
                    if count > 256 || pos + 16 + count > seg_end {
                        return Err(TiffError::CodecError(String::from(
                            "invalid OJPEG DHT symbol count",
                        )));
                    }
                    out.push(blob[pos..pos + 16 + count].to_vec());
                    pos += 16 + count;
                }
                blob = &blob[seg_end..];
            }
            return Ok(out);
        }

        while !blob.is_empty() {
            if blob.len() < 16 {
                return Err(TiffError::CodecError(String::from(
                    "truncated OJPEG Huffman specification",
                )));
            }
            let count: usize = blob[..16].iter().map(|&b| usize::from(b)).sum();
            let total = 16 + count;
            if count > 256 || total > blob.len() {
                return Err(TiffError::CodecError(String::from(
                    "OJPEG Huffman symbol counts exceed buffer",
                )));
            }
            out.push(blob[..total].to_vec());
            blob = &blob[total..];
        }
        Ok(out)
    }

    fn scan_markers(data: &[u8]) -> Result<MarkerSummary> {
        let mut summary = MarkerSummary::default();
        let mut i = 0usize;
        while i + 1 < data.len() {
            if data[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < data.len() && data[i] == 0xFF {
                i += 1;
            }
            if i >= data.len() {
                break;
            }
            let marker = data[i];
            i += 1;
            match marker {
                0x00 | 0xD0..=0xD7 | 0x01 => {}
                MARKER_SOI => summary.flags |= MarkerSummary::SOI,
                MARKER_EOI => {
                    summary.flags |= MarkerSummary::EOI;
                    break;
                }
                MARKER_DQT
                | MARKER_DHT
                | MARKER_DRI
                | MARKER_SOF0..=0xCF
                | MARKER_SOS
                | 0xE0..=0xEF
                | 0xFE => {
                    if i + 2 > data.len() {
                        return Err(TiffError::CodecError(String::from(
                            "truncated JPEG marker length in OJPEG stream",
                        )));
                    }
                    let seg_len = usize::from(u16::from_be_bytes([data[i], data[i + 1]]));
                    if seg_len < 2 || i + seg_len > data.len() {
                        return Err(TiffError::CodecError(String::from(
                            "invalid JPEG marker segment length in OJPEG stream",
                        )));
                    }
                    match marker {
                        MARKER_DQT => summary.flags |= MarkerSummary::DQT,
                        MARKER_DHT => summary.flags |= MarkerSummary::DHT,
                        MARKER_DRI => summary.flags |= MarkerSummary::DRI,
                        MARKER_SOF0..=MARKER_SOF3 => summary.flags |= MarkerSummary::SOF,
                        MARKER_SOS => {
                            summary.sos_pos.get_or_insert(i - 2);
                            break;
                        }
                        _ => {}
                    }
                    i += seg_len;
                }
                _ => {
                    return Err(TiffError::CodecError(format!(
                        "unexpected JPEG marker 0xFF{marker:02X} in OJPEG stream"
                    )));
                }
            }
        }
        Ok(summary)
    }

    fn emit_dqt(out: &mut Vec<u8>, q_tables: &[Vec<u8>]) {
        for (idx, tbl) in q_tables.iter().take(4).enumerate() {
            let pq = u8::from(tbl.len() == 128);
            let seg_len = u16::try_from(3 + tbl.len()).unwrap_or(67);
            let id = u8::try_from(idx).unwrap_or(3);
            out.push(0xFF);
            out.push(MARKER_DQT);
            out.extend_from_slice(&seg_len.to_be_bytes());
            out.push((pq << 4) | id);
            out.extend_from_slice(tbl);
        }
    }

    fn max_huff_tables(&self) -> usize {
        if self.jpeg_proc == JPEGPROC_LOSSLESS {
            OJPEG_MAX_TABLES
        } else {
            // ITU-T T.81 Table B.3 restricts Baseline SOF0 Huffman selectors Td, Ta to 0..=1.
            2
        }
    }

    fn plan_huff_tables(
        tables: &[Vec<u8>],
        max_tables: usize,
    ) -> ([usize; OJPEG_MAX_TABLES], usize, [u8; OJPEG_MAX_TABLES]) {
        let cap = max_tables.min(OJPEG_MAX_TABLES);
        let mut unique_indices = [0usize; OJPEG_MAX_TABLES];
        let mut unique_len = 0usize;
        let mut selectors = [0u8; OJPEG_MAX_TABLES];
        for (idx, tbl) in tables.iter().take(OJPEG_MAX_TABLES).enumerate() {
            if let Some(slot) = (0..unique_len).find(|&s| tables[unique_indices[s]] == *tbl) {
                selectors[idx] = u8::try_from(slot).unwrap_or(0);
            } else if unique_len < cap {
                let slot = unique_len;
                unique_indices[slot] = idx;
                unique_len += 1;
                selectors[idx] = u8::try_from(slot).unwrap_or(0);
            } else {
                selectors[idx] = u8::try_from(cap.saturating_sub(1)).unwrap_or(0);
            }
        }
        (unique_indices, unique_len, selectors)
    }

    fn emit_dht_entries<'a>(out: &mut Vec<u8>, tc: u8, entries: impl Iterator<Item = &'a Vec<u8>>) {
        for (idx, tbl) in entries.take(OJPEG_MAX_TABLES).enumerate() {
            let seg_len = u16::try_from(3 + tbl.len()).unwrap_or(19);
            let id = u8::try_from(idx).unwrap_or(3);
            out.push(0xFF);
            out.push(MARKER_DHT);
            out.extend_from_slice(&seg_len.to_be_bytes());
            out.push((tc << 4) | id);
            out.extend_from_slice(tbl);
        }
    }

    fn emit_dht(&self, out: &mut Vec<u8>, tc: u8, tables: &[Vec<u8>], dedup: bool) {
        let cap = self.max_huff_tables();
        if dedup {
            let (unique_idx, unique_len, _) = Self::plan_huff_tables(tables, cap);
            Self::emit_dht_entries(
                out,
                tc,
                unique_idx[..unique_len].iter().map(|&idx| &tables[idx]),
            );
        } else {
            Self::emit_dht_entries(out, tc, tables.iter().take(cap));
        }
    }

    fn emit_dri(out: &mut Vec<u8>, interval: u16) {
        out.extend_from_slice(&[0xFF, MARKER_DRI, 0x00, 0x04]);
        out.extend_from_slice(&interval.to_be_bytes());
    }

    fn append_eoi_if_missing(out: &mut Vec<u8>, input: &[u8], summary: &MarkerSummary) {
        if !summary.has(MarkerSummary::EOI) && !input.ends_with(&[0xFF, MARKER_EOI]) {
            out.extend_from_slice(&[0xFF, MARKER_EOI]);
        }
    }

    fn emit_sof(
        &self,
        out: &mut Vec<u8>,
        params: &CodecParams,
        w: u32,
        h: u32,
        spp: usize,
    ) -> Result<()> {
        let marker = if self.jpeg_proc == JPEGPROC_LOSSLESS {
            MARKER_SOF3
        } else {
            MARKER_SOF0
        };
        let Ok(prec) = u8::try_from(params.bits_per_sample) else {
            return Err(TiffError::InvalidTag(258));
        };
        let Ok(ww) = u16::try_from(w) else {
            return Err(TiffError::InvalidDimensions(String::from(
                "OJPEG width > 65535",
            )));
        };
        let Ok(hh) = u16::try_from(h) else {
            return Err(TiffError::InvalidDimensions(String::from(
                "OJPEG height > 65535",
            )));
        };
        let Ok(nf) = u8::try_from(spp) else {
            return Err(TiffError::InvalidTag(277));
        };
        let seg_len = 8u16 + 3 * u16::from(nf);

        // Emit Adobe APP14 RGB marker when RGB so jpeg-rs preserves RGB cleanly instead of YCbCr.
        if params.photometric == Photometric::Rgb && spp == 3 {
            out.extend_from_slice(&[
                0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00,
                0x00, 0x00,
            ]);
        }

        out.push(0xFF);
        out.push(marker);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.push(prec);
        out.extend_from_slice(&hh.to_be_bytes());
        out.extend_from_slice(&ww.to_be_bytes());
        out.push(nf);

        let [hs, vs] = if params.photometric == Photometric::YCbCr && spp == 3 {
            self.current_subsampling()
        } else {
            [1, 1]
        };
        for c in 0..spp {
            let cid = if params.photometric == Photometric::Rgb && spp == 3 {
                [b'R', b'G', b'B'][c]
            } else {
                u8::try_from(c + 1).expect("spp <= 254 or 255 validated")
            };
            let hv = if c == 0 { (hs << 4) | vs } else { 0x11 };
            let qt = if self.jpeg_proc == JPEGPROC_LOSSLESS || self.q_tables_slice().is_empty() {
                0
            } else {
                u8::try_from(c.min(self.q_tables_slice().len() - 1)).unwrap_or(3)
            };
            out.extend_from_slice(&[cid, hv, qt]);
        }
        Ok(())
    }

    fn emit_sos(&self, out: &mut Vec<u8>, params: &CodecParams, spp: usize) {
        let nf = u8::try_from(spp).unwrap_or(1);
        let seg_len = 6u16 + 2 * u16::from(nf);
        let max_tables = self.max_huff_tables();
        let dc_tables = self.dc_tables_slice();
        let ac_tables = self.ac_tables_slice();
        let (_, _, dc_selectors) = Self::plan_huff_tables(dc_tables, max_tables);
        let (_, _, ac_selectors) = Self::plan_huff_tables(ac_tables, max_tables);
        out.push(0xFF);
        out.push(MARKER_SOS);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.push(nf);
        for c in 0..spp {
            let cid = if params.photometric == Photometric::Rgb && spp == 3 {
                [b'R', b'G', b'B'][c]
            } else {
                u8::try_from(c + 1).unwrap_or(1)
            };
            let dc_idx = if dc_tables.is_empty() {
                0
            } else {
                let idx = c.min(dc_tables.len().min(OJPEG_MAX_TABLES) - 1);
                dc_selectors[idx]
            };
            let ac_idx = if ac_tables.is_empty() {
                0
            } else {
                let idx = c.min(ac_tables.len().min(OJPEG_MAX_TABLES) - 1);
                ac_selectors[idx]
            };
            out.push(cid);
            out.push((dc_idx << 4) | ac_idx);
        }
        if self.jpeg_proc == JPEGPROC_LOSSLESS {
            out.extend_from_slice(&[1, 0, 0]);
        } else {
            out.extend_from_slice(&[0, 63, 0]);
        }
    }

    /// Synthesizes a valid standalone JPEG bitstream from an `OJPEG` strip/tile payload and the
    /// configured OJPEG IFD tags, enforcing `AllocTracker` limits and malformed-input guards.
    pub fn reconstruct_jpeg_stream(
        &self,
        params: &CodecParams,
        input: &[u8],
        strip_rows: u32,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut slot = TrackedSlot::new();
        self.reconstruct_jpeg_stream_into(params, input, strip_rows, &mut out, &mut slot)?;
        Ok(out)
    }

    fn reconstruct_jpeg_stream_into(
        &self,
        params: &CodecParams,
        input: &[u8],
        strip_rows: u32,
        out: &mut Vec<u8>,
        out_res: &mut TrackedSlot,
    ) -> Result<()> {
        let tracker = params.resolved_tracker()?;
        self.reconstruct_jpeg_stream_with_tracker(params, input, strip_rows, out, out_res, &tracker)
    }

    fn reconstruct_jpeg_stream_with_tracker(
        &self,
        params: &CodecParams,
        input: &[u8],
        strip_rows: u32,
        out: &mut Vec<u8>,
        out_res: &mut TrackedSlot,
        tracker: &Arc<AllocTracker>,
    ) -> Result<()> {
        if self.jpeg_if_byte_count > 0
            && self.jif_stream.as_ref().is_some_and(|j| {
                u64::try_from(j.len()).unwrap_or(u64::MAX) != self.jpeg_if_byte_count
            })
        {
            return Err(TiffError::CodecError(String::from(
                "OJPEG JIF stream byte length disagrees with JPEGIFBYTECOUNT",
            )));
        }
        if input.is_empty() {
            if let Some(ref jif) = self.jif_stream
                && !jif.is_empty()
            {
                let jif_sum = match self.jif_summary {
                    Some(s) => s,
                    None => Self::scan_markers(jif)?,
                };
                if !jif_sum.has(MarkerSummary::SOI) {
                    return Err(TiffError::CodecError(String::from(
                        "OJPEG JIF stream missing SOI marker",
                    )));
                }
                let has_jif_entropy = jif_sum.sos_pos.is_some_and(|jif_sos| {
                    let sos_end = jif_sos
                        + 2
                        + usize::from(u16::from_be_bytes([jif[jif_sos + 2], jif[jif_sos + 3]]));
                    jif.len() > sos_end
                });
                if has_jif_entropy {
                    let max_alloc = jif.len().saturating_add(2);
                    out.clear();
                    out_res.reserve_vec_for_len(tracker, out, max_alloc)?;
                    out.extend_from_slice(jif);
                    Self::append_eoi_if_missing(out, jif, &jif_sum);
                    return Ok(());
                }
            }
            return Err(TiffError::CodecError(String::from(
                "empty OJPEG strip payload",
            )));
        }

        let (width, _) = strile_geometry(params)?;
        let spp = if params.planar_config == PlanarConfig::Separate {
            1usize
        } else {
            usize::from(params.samples_per_pixel.max(1))
        };

        let q_tables = self.q_tables_slice();
        let dc_tables = self.dc_tables_slice();
        let ac_tables = self.ac_tables_slice();
        let table_overhead: usize = q_tables
            .iter()
            .take(OJPEG_MAX_TABLES)
            .map(|v| v.len() + 5)
            .sum::<usize>()
            + dc_tables
                .iter()
                .take(OJPEG_MAX_TABLES)
                .map(|v| v.len() + 5)
                .sum::<usize>()
            + ac_tables
                .iter()
                .take(OJPEG_MAX_TABLES)
                .map(|v| v.len() + 5)
                .sum::<usize>()
            + self.jif_stream.as_ref().map_or(0, |j| j.len())
            + 16
            + (10 + 3 * spp)
            + (8 + 2 * spp)
            + 16;
        let max_alloc = input.len().saturating_add(table_overhead);
        out.clear();
        out_res.reserve_vec_for_len(tracker, out, max_alloc)?;

        let summary = if input.first() == Some(&0xFF) {
            Self::scan_markers(input)?
        } else {
            MarkerSummary::default()
        };

        // Case 1: Strip already begins with SOI (0xFF 0xD8).
        if input.len() >= 2 && input[0] == 0xFF && input[1] == MARKER_SOI {
            if !summary.has(MarkerSummary::DQT)
                && self.jpeg_proc == JPEGPROC_BASELINE
                && q_tables.is_empty()
            {
                return Err(TiffError::CodecError(String::from(
                    "OJPEG stream lacks both inline DQT and JPEGQTABLES",
                )));
            }
            if !summary.has(MarkerSummary::SOF) && self.jif_stream.is_none() {
                out.extend_from_slice(&[0xFF, MARKER_SOI]);
                if self.restart_interval > 0 && !summary.has(MarkerSummary::DRI) {
                    Self::emit_dri(out, self.restart_interval);
                }
                if !summary.has(MarkerSummary::DQT) {
                    Self::emit_dqt(out, q_tables);
                }
                if !summary.has(MarkerSummary::DHT) {
                    self.emit_dht(out, 0, dc_tables, false);
                    if self.jpeg_proc == JPEGPROC_BASELINE {
                        self.emit_dht(out, 1, ac_tables, false);
                    }
                }
                self.emit_sof(out, params, width, strip_rows, spp)?;
                out.extend_from_slice(&input[2..]);
            } else {
                out.extend_from_slice(&input[..2]);
                if self.restart_interval > 0 && !summary.has(MarkerSummary::DRI) {
                    Self::emit_dri(out, self.restart_interval);
                }
                if !summary.has(MarkerSummary::DQT) && !q_tables.is_empty() {
                    Self::emit_dqt(out, q_tables);
                }
                if !summary.has(MarkerSummary::DHT) {
                    if !dc_tables.is_empty() {
                        self.emit_dht(out, 0, dc_tables, false);
                    }
                    if self.jpeg_proc == JPEGPROC_BASELINE && !ac_tables.is_empty() {
                        self.emit_dht(out, 1, ac_tables, false);
                    }
                }
                out.extend_from_slice(&input[2..]);
            }
            Self::append_eoi_if_missing(out, input, &summary);
            return Ok(());
        }

        // Case 2: JIF prefix stream supplied via JPEGIFOFFSET/JPEGIFBYTECOUNT + strip entropy.
        if let Some(ref jif) = self.jif_stream {
            let jif_sum = match self.jif_summary {
                Some(s) => s,
                None => Self::scan_markers(jif)?,
            };
            if !jif_sum.has(MarkerSummary::SOI) {
                return Err(TiffError::CodecError(String::from(
                    "OJPEG JIF stream missing SOI marker",
                )));
            }
            if let Some(jif_sos) = jif_sum.sos_pos {
                if summary.sos_pos.is_some() {
                    out.extend_from_slice(&jif[..jif_sos]);
                    if self.restart_interval > 0
                        && !jif_sum.has(MarkerSummary::DRI)
                        && !summary.has(MarkerSummary::DRI)
                    {
                        Self::emit_dri(out, self.restart_interval);
                    }
                    out.extend_from_slice(input);
                } else {
                    let sos_len =
                        usize::from(u16::from_be_bytes([jif[jif_sos + 2], jif[jif_sos + 3]]));
                    let sos_end = jif_sos + 2 + sos_len;
                    out.extend_from_slice(&jif[..sos_end]);
                    out.extend_from_slice(input);
                }
                Self::append_eoi_if_missing(out, input, &summary);
                return Ok(());
            }

            // Abbreviated header-only JIF stream (SOI + tables [+ SOF], without SOS).
            let jif_body = jif.strip_suffix(&[0xFF, MARKER_EOI]).unwrap_or(jif);
            out.extend_from_slice(jif_body);
            if self.restart_interval > 0
                && !jif_sum.has(MarkerSummary::DRI)
                && !summary.has(MarkerSummary::DRI)
            {
                Self::emit_dri(out, self.restart_interval);
            }
            if !jif_sum.has(MarkerSummary::DQT)
                && !summary.has(MarkerSummary::DQT)
                && !q_tables.is_empty()
            {
                Self::emit_dqt(out, q_tables);
            }
            if !jif_sum.has(MarkerSummary::DHT) && !summary.has(MarkerSummary::DHT) {
                let dedup = summary.sos_pos.is_none();
                if !dc_tables.is_empty() {
                    self.emit_dht(out, 0, dc_tables, dedup);
                }
                if self.jpeg_proc == JPEGPROC_BASELINE && !ac_tables.is_empty() {
                    self.emit_dht(out, 1, ac_tables, dedup);
                }
            }
            if !jif_sum.has(MarkerSummary::SOF) && !summary.has(MarkerSummary::SOF) {
                self.emit_sof(out, params, width, strip_rows, spp)?;
            }
            if summary.sos_pos.is_none() {
                self.emit_sos(out, params, spp);
            }
            out.extend_from_slice(input);
            Self::append_eoi_if_missing(out, input, &summary);
            return Ok(());
        }

        // Case 3: Headerless / SOS-only / bare entropy OJPEG strip reconstructed from IFD tags.
        if self.jpeg_proc == JPEGPROC_BASELINE
            && !summary.has(MarkerSummary::DQT)
            && q_tables.is_empty()
        {
            return Err(TiffError::CodecError(String::from(
                "OJPEG baseline strip missing JPEGQTables",
            )));
        }
        if !summary.has(MarkerSummary::DHT) && dc_tables.is_empty() {
            return Err(TiffError::CodecError(String::from(
                "OJPEG strip missing JPEGDCTables",
            )));
        }
        if self.jpeg_proc == JPEGPROC_BASELINE
            && !summary.has(MarkerSummary::DHT)
            && ac_tables.is_empty()
        {
            return Err(TiffError::CodecError(String::from(
                "OJPEG baseline strip missing JPEGACTables",
            )));
        }

        out.extend_from_slice(&[0xFF, MARKER_SOI]);
        if self.restart_interval > 0 && !summary.has(MarkerSummary::DRI) {
            Self::emit_dri(out, self.restart_interval);
        }
        if !summary.has(MarkerSummary::DQT) && !q_tables.is_empty() {
            Self::emit_dqt(out, q_tables);
        }
        if !summary.has(MarkerSummary::DHT) {
            let dedup = summary.sos_pos.is_none();
            self.emit_dht(out, 0, dc_tables, dedup);
            if self.jpeg_proc == JPEGPROC_BASELINE {
                self.emit_dht(out, 1, ac_tables, dedup);
            }
        }
        if !summary.has(MarkerSummary::SOF) {
            self.emit_sof(out, params, width, strip_rows, spp)?;
        }
        if summary.sos_pos.is_none() {
            self.emit_sos(out, params, spp);
        }
        out.extend_from_slice(input);
        Self::append_eoi_if_missing(out, input, &summary);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct MarkerSummary {
    flags: u8,
    sos_pos: Option<usize>,
}

impl MarkerSummary {
    const SOI: u8 = 1 << 0;
    const DQT: u8 = 1 << 1;
    const DHT: u8 = 1 << 2;
    const DRI: u8 = 1 << 3;
    const SOF: u8 = 1 << 4;
    const EOI: u8 = 1 << 5;

    const fn has(&self, bit: u8) -> bool {
        (self.flags & bit) != 0
    }
}

impl Codec for OjpegCodec {
    fn name(&self) -> &'static str {
        "Old-style JPEG"
    }

    fn scheme(&self) -> u16 {
        compression::OJPEG
    }

    fn is_encode_supported(&self) -> bool {
        false
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = strile_geometry(params)?;
        Ok(())
    }

    fn pre_decode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        let effective_input_len = if input.is_empty() {
            self.jif_stream.as_deref().map_or(0, Vec::len)
        } else {
            input.len()
        };
        let (tracker, _frame_guard) = check_decompression_budget_resolved(
            params,
            effective_input_len,
            output.len(),
            output.len(),
        )?;
        let (width, max_rows) = strile_geometry(params)?;
        let expected_spp = if params.planar_config == PlanarConfig::Separate {
            1usize
        } else {
            usize::from(params.samples_per_pixel.max(1))
        };

        let is_raw_ycbcr = params.photometric == Photometric::YCbCr
            && params.planar_config == PlanarConfig::Contig
            && self.color_mode == JPEGCOLORMODE_RAW;

        let strip_rows = JpegCodec::infer_decode_rows(
            params,
            width,
            max_rows,
            expected_spp,
            is_raw_ycbcr,
            self.current_subsampling(),
            output.len(),
        )?;

        let mut reconstructed = core::mem::take(&mut self.scratch_stream);
        let mut scratch_res = core::mem::take(&mut self.scratch_res);
        let rec_res = self.reconstruct_jpeg_stream_with_tracker(
            params,
            input,
            strip_rows,
            &mut reconstructed,
            &mut scratch_res,
            &tracker,
        );
        if let Err(err) = rec_res {
            self.scratch_stream = reconstructed;
            self.scratch_res = scratch_res;
            return Err(err);
        }
        let dec_opts = JpegCodec::decode_options_for_input_with_tracker(
            params,
            width,
            strip_rows,
            effective_input_len,
            output.len(),
            Some(&tracker),
            0,
        );

        let result = if is_raw_ycbcr {
            let decoded = JpegCodec::lift_jpeg_codec(
                decode_raw_mcu(&reconstructed, None, &dec_opts),
                "ojpeg raw mcu decode",
                &tracker,
                u64::try_from(output.len()).unwrap_or(u64::MAX),
            );
            match decoded {
                Ok(decoded) => {
                    if decoded.width != width || decoded.height == 0 || decoded.height > strip_rows
                    {
                        Err(TiffError::CodecError(format!(
                            "OJPEG MCU frame {}x{} incompatible with TIFF strile {width}x<= {strip_rows}",
                            decoded.width, decoded.height
                        )))
                    } else {
                        self.observed_subsampling.store(
                            (u32::from(decoded.h_samp) << 16) | u32::from(decoded.v_samp),
                            Ordering::Relaxed,
                        );
                        let h = usize::from(decoded.h_samp.max(1));
                        let v = usize::from(decoded.v_samp.max(1));
                        let block_row_samples = (width as usize).div_ceil(h) * (h * v + 2);
                        let blocks_y = (decoded.height as usize).div_ceil(v);
                        JpegCodec::copy_decoded_image_to_output(
                            &decoded.samples,
                            decoded.precision,
                            params.bits_per_sample,
                            block_row_samples,
                            blocks_y,
                            params.byte_order,
                            output,
                        )
                    }
                }
                Err(err) => Err(err),
            }
        } else {
            let decoded = JpegCodec::lift_jpeg_codec(
                decode_with_options(&reconstructed, &dec_opts),
                "ojpeg decode",
                &tracker,
                u64::try_from(output.len()).unwrap_or(u64::MAX),
            );
            match decoded {
                Ok(decoded) => {
                    if decoded.width != width || decoded.height == 0 || decoded.height > strip_rows
                    {
                        Err(TiffError::CodecError(format!(
                            "OJPEG frame {}x{} incompatible with TIFF strile {width}x<= {strip_rows}",
                            decoded.width, decoded.height
                        )))
                    } else if decoded.components.len() != expected_spp {
                        Err(TiffError::CodecError(format!(
                            "OJPEG component count {} != expected {expected_spp}",
                            decoded.components.len()
                        )))
                    } else {
                        if decoded.jpeg_color_space == jpeg_rs::ColorSpace::YCbCr
                            && !decoded.components.is_empty()
                        {
                            let max_h = decoded
                                .components
                                .iter()
                                .map(|c| c.h_samp)
                                .max()
                                .unwrap_or(1);
                            let max_v = decoded
                                .components
                                .iter()
                                .map(|c| c.v_samp)
                                .max()
                                .unwrap_or(1);
                            self.observed_subsampling.store(
                                (u32::from(max_h) << 16) | u32::from(max_v),
                                Ordering::Relaxed,
                            );
                        }
                        let row_samples = super::checked_product3(
                            decoded.width as usize,
                            expected_spp,
                            1,
                            "OJPEG row samples",
                        );
                        row_samples.and_then(|rs| {
                            JpegCodec::copy_decoded_image_to_output(
                                &decoded.samples,
                                decoded.precision,
                                params.bits_per_sample,
                                rs,
                                decoded.height as usize,
                                params.byte_order,
                                output,
                            )
                        })
                    }
                }
                Err(err) => Err(err),
            }
        };
        self.scratch_stream = reconstructed;
        self.scratch_res = scratch_res;
        result
    }

    fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    }

    fn pre_encode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        _input: &[u8],
        _output: &mut Vec<u8>,
    ) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    }

    fn inspect_sof_subsampling(&self, data: &[u8]) -> Option<[u16; 2]> {
        Self::inspect_sof_subsampling(data)
            .or_else(|| {
                self.jif_stream
                    .as_deref()
                    .and_then(|v| Self::inspect_sof_subsampling(v))
            })
            .map(|[h, v]| [u16::from(h), u16::from(v)])
    }

    fn cleanup(&mut self) {
        self.scratch_stream.clear();
        self.scratch_stream.shrink_to_fit();
        self.scratch_res.release();
    }
}

impl RasterCodec for OjpegCodec {
    fn effective_user_row_bytes(&self, layout: &StrileLayout) -> Option<Result<u64>> {
        JpegCodec::ycbcr_rgb_row_bytes(self.color_mode, layout)
    }

    fn effective_user_row_bytes_for_width(
        &self,
        layout: &StrileLayout,
        width: u32,
    ) -> Option<Result<u64>> {
        JpegCodec::ycbcr_rgb_row_bytes_for_width(self.color_mode, layout, width)
    }

    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            OJPEG_OPT_PREPARE_STATE => {
                let CodecOptionValue::Bytes(blob) = value else {
                    return Err(TiffError::InvalidParameter(String::from(
                        "OJPEG prepared state expects Bytes",
                    )));
                };
                self.apply_packed_state(blob)?;
                Ok(true)
            }
            tag_ids::JPEGPROC => {
                let proc_val = req_u32(value, "TIFFTAG_JPEGPROC")?;
                if proc_val != JPEGPROC_BASELINE && proc_val != JPEGPROC_LOSSLESS {
                    return Err(TiffError::InvalidTag(512));
                }
                self.jpeg_proc = proc_val;
                Ok(true)
            }
            tag_ids::JPEGIFOFFSET => {
                if let CodecOptionValue::Bytes(bytes) = value {
                    self.set_jif_stream(bytes.clone());
                    return Ok(true);
                }
                self.jpeg_if_offset = req_u64(value, "TIFFTAG_JPEGIFOFFSET")?;
                Ok(true)
            }
            tag_ids::JPEGIFBYTECOUNT => {
                self.jpeg_if_byte_count = req_u64(value, "TIFFTAG_JPEGIFBYTECOUNT")?;
                Ok(true)
            }
            tag_ids::JPEGRESTARTINTERVAL => {
                let dri = req_u32(value, "TIFFTAG_JPEGRESTARTINTERVAL")?;
                self.restart_interval =
                    u16::try_from(dri).map_err(|_| TiffError::InvalidTag(515))?;
                Ok(true)
            }
            tag_ids::JPEGQTABLES => {
                if let CodecOptionValue::Bytes(blob) = value {
                    let parsed = Self::parse_q_tables_blob(blob)?;
                    self.tables_res = None;
                    self.q_tables = Some(Arc::from(parsed));
                    return Ok(true);
                }
                Ok(req_u64(value, "TIFFTAG_JPEGQTABLES").is_ok())
            }
            tag_ids::JPEGDCTABLES => {
                if let CodecOptionValue::Bytes(blob) = value {
                    let parsed = Self::parse_huff_tables_blob(blob)?;
                    self.tables_res = None;
                    self.dc_tables = Some(Arc::from(parsed));
                    return Ok(true);
                }
                Ok(req_u64(value, "TIFFTAG_JPEGDCTABLES").is_ok())
            }
            tag_ids::JPEGACTABLES => {
                if let CodecOptionValue::Bytes(blob) = value {
                    let parsed = Self::parse_huff_tables_blob(blob)?;
                    self.tables_res = None;
                    self.ac_tables = Some(Arc::from(parsed));
                    return Ok(true);
                }
                Ok(req_u64(value, "TIFFTAG_JPEGACTABLES").is_ok())
            }
            tag_ids::JPEGCOLORMODE => {
                let mode = req_i32(value, "TIFFTAG_JPEGCOLORMODE")?;
                if mode != JPEGCOLORMODE_RAW && mode != JPEGCOLORMODE_RGB {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported TIFFTAG_JPEGCOLORMODE {mode}"
                    )));
                }
                self.color_mode = mode;
                Ok(true)
            }
            tag_ids::YCBCRSUBSAMPLING => {
                let [h, v] =
                    JpegCodec::parse_subsampling_opt(value, self.current_subsampling()[1])?;
                self.explicit_subsampling = Some([h, v]);
                self.observed_subsampling
                    .store((u32::from(h) << 16) | u32::from(v), Ordering::Relaxed);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::JPEGPROC => Some(CodecOptionValue::U32(self.jpeg_proc)),
            tag_ids::JPEGIFOFFSET => Some(CodecOptionValue::U64(self.jpeg_if_offset)),
            tag_ids::JPEGIFBYTECOUNT => Some(CodecOptionValue::U64(self.jpeg_if_byte_count)),
            tag_ids::JPEGRESTARTINTERVAL => {
                Some(CodecOptionValue::U32(u32::from(self.restart_interval)))
            }
            tag_ids::JPEGCOLORMODE => Some(CodecOptionValue::I32(self.color_mode)),
            _ => None,
        }
    }
}

impl OjpegCodec {
    fn apply_packed_state(&mut self, blob: &[u8]) -> Result<()> {
        if blob.len() < 30 {
            return Err(TiffError::CodecError(String::from(
                "truncated OJPEG packed state",
            )));
        }
        let mut p = 0usize;
        self.jpeg_proc = u32::from_le_bytes([blob[p], blob[p + 1], blob[p + 2], blob[p + 3]]);
        p += 4;
        self.jpeg_if_offset = u64::from_le_bytes(blob[p..p + 8].try_into().expect("8B"));
        p += 8;
        self.jpeg_if_byte_count = u64::from_le_bytes(blob[p..p + 8].try_into().expect("8B"));
        p += 8;
        self.restart_interval = u16::from_le_bytes([blob[p], blob[p + 1]]);
        p += 2;
        let jif_len_u64 = u64::from_le_bytes(blob[p..p + 8].try_into().expect("8B"));
        p += 8;
        if jif_len_u64 == u64::MAX {
            self.jif_stream = None;
            self.jif_summary = None;
        } else {
            #[cfg(target_pointer_width = "64")]
            #[allow(clippy::cast_possible_truncation)]
            let jif_len = jif_len_u64 as usize;
            #[cfg(not(target_pointer_width = "64"))]
            let jif_len =
                usize::try_from(jif_len_u64).map_err(|_| TiffError::Overflow("OJPEG JIF len"))?;
            let end = p
                .checked_add(jif_len)
                .filter(|&e| e <= blob.len())
                .ok_or_else(|| TiffError::CodecError(String::from("truncated OJPEG JIF state")))?;
            self.set_jif_stream(blob[p..end].to_vec());
            p = end;
        }
        let read_tables = |pos: &mut usize| -> Result<Vec<Vec<u8>>> {
            if *pos >= blob.len() {
                return Err(TiffError::CodecError(String::from(
                    "truncated OJPEG table state",
                )));
            }
            let count = usize::from(blob[*pos]).min(OJPEG_MAX_TABLES);
            *pos += 1;
            let mut tables = Vec::with_capacity(count);
            for _ in 0..count {
                if *pos + 4 > blob.len() {
                    return Err(TiffError::CodecError(String::from(
                        "truncated OJPEG table len",
                    )));
                }
                let tlen = usize::try_from(u32::from_le_bytes([
                    blob[*pos],
                    blob[*pos + 1],
                    blob[*pos + 2],
                    blob[*pos + 3],
                ]))
                .unwrap_or(usize::MAX);
                *pos += 4;
                let end = pos
                    .checked_add(tlen)
                    .filter(|&e| e <= blob.len())
                    .ok_or_else(|| {
                        TiffError::CodecError(String::from("truncated OJPEG table payload"))
                    })?;
                tables.push(blob[*pos..end].to_vec());
                *pos = end;
            }
            Ok(tables)
        };
        self.q_tables = Some(Arc::from(read_tables(&mut p)?));
        self.dc_tables = Some(Arc::from(read_tables(&mut p)?));
        self.ac_tables = Some(Arc::from(read_tables(&mut p)?));
        Ok(())
    }
}

fn tag_offsets(
    tv: Option<&TagValue>,
    tag_name: &'static str,
) -> Result<([u64; OJPEG_MAX_TABLES], usize)> {
    let mut out = [0u64; OJPEG_MAX_TABLES];
    let len = match tv {
        Some(TagValue::Longs(v)) => {
            if v.len() > OJPEG_MAX_TABLES {
                return Err(TiffError::CodecError(format!(
                    "{tag_name} table count {} exceeds maximum {OJPEG_MAX_TABLES}",
                    v.len()
                )));
            }
            for (dst, &src) in out.iter_mut().zip(v.iter()) {
                *dst = u64::from(src);
            }
            v.len()
        }
        Some(TagValue::Long8s(v)) => {
            if v.len() > OJPEG_MAX_TABLES {
                return Err(TiffError::CodecError(format!(
                    "{tag_name} table count {} exceeds maximum {OJPEG_MAX_TABLES}",
                    v.len()
                )));
            }
            out[..v.len()].copy_from_slice(v);
            v.len()
        }
        Some(TagValue::Shorts(v)) => {
            if v.len() > OJPEG_MAX_TABLES {
                return Err(TiffError::CodecError(format!(
                    "{tag_name} table count {} exceeds maximum {OJPEG_MAX_TABLES}",
                    v.len()
                )));
            }
            for (dst, &src) in out.iter_mut().zip(v.iter()) {
                *dst = u64::from(src);
            }
            v.len()
        }
        _ => return Ok((out, 0)),
    };
    Ok((out, len))
}

fn read_huff_table_at(
    io: &dyn TiffIo,
    io_len: u64,
    offset: u64,
    tracker: &Arc<AllocTracker>,
) -> Result<(Vec<u8>, OwnedAllocReservation)> {
    let hdr_end = offset
        .checked_add(16)
        .ok_or(TiffError::Overflow("OJPEG Huffman table offset"))?;
    if hdr_end > io_len {
        return Err(TiffError::Io(format!(
            "OJPEG Huffman header [{offset}, {hdr_end}) exceeds stream length {io_len}"
        )));
    }
    let mut counts = [0u8; 16];
    io.read_at(offset, &mut counts)?;
    let sum: usize = counts.iter().map(|&b| usize::from(b)).sum();
    if sum > 256 {
        return Err(TiffError::CodecError(format!(
            "OJPEG Huffman count sum {sum} > 256 at offset {offset}"
        )));
    }
    let total = 16 + sum;
    let total_end = offset
        .checked_add(total as u64)
        .ok_or(TiffError::Overflow("OJPEG Huffman table end"))?;
    if total_end > io_len {
        return Err(TiffError::Io(format!(
            "OJPEG Huffman payload [{offset}, {total_end}) exceeds stream length {io_len}"
        )));
    }
    let mut guard = OwnedAllocReservation::zero(Arc::clone(tracker));
    guard.resize(total as u64)?;
    let mut out = Vec::new();
    super::try_reserve_codec(&mut out, total, true, "OJPEG Huffman table alloc")?;
    out.resize(total, 0);
    out[..16].copy_from_slice(&counts);
    if sum > 0 {
        io.read_at(hdr_end, &mut out[16..])?;
    }
    Ok((out, guard))
}

/// Reads `OJPEG` offset-referenced tables (`JPEGIFOFFSET`, `JPEGQTABLES`, `JPEGDCTABLES`,
/// `JPEGACTABLES`, `JPEGRESTARTINTERVAL`, `JPEGPROC`, `YCBCRSUBSAMPLING`) from an open
/// [`TiffFile`], returning a configured [`OjpegCodec`] and installing it on `file`.
pub fn prepare_ojpeg_from_file<I: TiffIo>(file: &mut TiffFile<I>) -> Result<OjpegCodec> {
    let color_mode = file.get_codec_option(tag_ids::JPEGCOLORMODE);
    let f_proc = file.get_field(tag_ids::JPEGPROC);
    let f_dri = file.get_field(tag_ids::JPEGRESTARTINTERVAL);
    let f_sub = file.get_field(tag_ids::YCBCRSUBSAMPLING);
    let f_jif_off = file.get_field(tag_ids::JPEGIFOFFSET);
    let f_jif_bc = file.get_field(tag_ids::JPEGIFBYTECOUNT);
    let f_q = file.get_field(tag_ids::JPEGQTABLES);
    let f_dc = file.get_field(tag_ids::JPEGDCTABLES);
    let f_ac = file.get_field(tag_ids::JPEGACTABLES);
    let tracker = file.tracker_arc();

    let codec = prepare_ojpeg_from_parts(
        file.io(),
        &tracker,
        color_mode.as_ref(),
        f_proc.as_deref(),
        f_dri.as_deref(),
        f_sub.as_deref(),
        f_jif_off.as_deref(),
        f_jif_bc.as_deref(),
        f_q.as_deref(),
        f_dc.as_deref(),
        f_ac.as_deref(),
    )?;

    file.install_prepared_raster_codec(Box::new(codec.clone()));
    Ok(codec)
}

#[allow(clippy::too_many_arguments)]
fn prepare_ojpeg_from_parts(
    io: &dyn TiffIo,
    tracker: &Arc<AllocTracker>,
    color_mode: Option<&CodecOptionValue>,
    f_proc: Option<&TagValue>,
    f_dri: Option<&TagValue>,
    f_sub: Option<&TagValue>,
    f_jif_off: Option<&TagValue>,
    f_jif_bc: Option<&TagValue>,
    f_q: Option<&TagValue>,
    f_dc: Option<&TagValue>,
    f_ac: Option<&TagValue>,
) -> Result<OjpegCodec> {
    let mut codec = OjpegCodec::new();
    if let Some(cm) = color_mode {
        let _ = codec.set_option(tag_ids::JPEGCOLORMODE, cm)?;
    }

    if let Some(proc_val) = f_proc.and_then(TagValue::first_u64)
        && let Ok(p) = u32::try_from(proc_val)
    {
        let _ = codec.set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(p))?;
    }
    if let Some(dri) = f_dri.and_then(TagValue::first_u64)
        && let Ok(d) = u32::try_from(dri)
    {
        let _ = codec.set_option(tag_ids::JPEGRESTARTINTERVAL, &CodecOptionValue::U32(d))?;
    }
    if let Some(TagValue::Shorts(ss)) = f_sub
        && ss.len() >= 2
    {
        let _ = codec.set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::Bytes(vec![
                u8::try_from(ss[0]).unwrap_or(2),
                u8::try_from(ss[1]).unwrap_or(2),
            ]),
        )?;
    }

    let jif_off = f_jif_off.and_then(TagValue::first_u64).unwrap_or(0);
    let jif_bc = f_jif_bc.and_then(TagValue::first_u64).unwrap_or(0);
    let (q_buf, q_len) = tag_offsets(f_q, "JPEGQTables")?;
    let (dc_buf, dc_len) = tag_offsets(f_dc, "JPEGDCTables")?;
    let (ac_buf, ac_len) = tag_offsets(f_ac, "JPEGACTables")?;

    prepare_ojpeg_tables(
        io,
        tracker,
        &mut codec,
        jif_off,
        jif_bc,
        &q_buf[..q_len],
        &dc_buf[..dc_len],
        &ac_buf[..ac_len],
    )?;

    Ok(codec)
}

#[allow(clippy::too_many_arguments)]
fn prepare_ojpeg_tables(
    io: &dyn TiffIo,
    tracker: &Arc<AllocTracker>,
    codec: &mut OjpegCodec,
    jif_off: u64,
    jif_bc: u64,
    q_offsets: &[u64],
    dc_offsets: &[u64],
    ac_offsets: &[u64],
) -> Result<()> {
    let io_len = io.len()?;
    let mut live_guards: Vec<OwnedAllocReservation> = Vec::new();

    if jif_off > 0 && jif_bc > 0 {
        if jif_bc > u64::try_from(isize::MAX).unwrap_or(u64::MAX) {
            return Err(TiffError::Overflow("OJPEG JIF size exceeds isize::MAX"));
        }
        #[allow(clippy::cast_possible_truncation)]
        let len = jif_bc as usize;
        let jif_end = jif_off
            .checked_add(jif_bc)
            .ok_or(TiffError::Overflow("OJPEG JIF offset + byte count"))?;
        if jif_end > io_len {
            return Err(TiffError::Io(format!(
                "OJPEG JIF range [{jif_off}, {jif_end}) exceeds stream length {io_len}"
            )));
        }
        codec.jpeg_if_offset = jif_off;
        codec.jpeg_if_byte_count = jif_bc;
        let mut guard = OwnedAllocReservation::zero(Arc::clone(tracker));
        guard.resize(jif_bc)?;
        live_guards.push(guard);
        let mut buf = Vec::new();
        super::try_reserve_codec(&mut buf, len, true, "OJPEG JIF alloc")?;
        buf.resize(len, 0);
        io.read_at(jif_off, &mut buf)?;
        codec.set_jif_stream(buf);
    }

    if !q_offsets.is_empty() {
        let mut q_tables = Vec::with_capacity(q_offsets.len());
        for &off in q_offsets {
            let q_end = off
                .checked_add(64)
                .ok_or(TiffError::Overflow("OJPEG QTable end"))?;
            if q_end > io_len {
                return Err(TiffError::Io(format!(
                    "OJPEG QTable [{off}, {q_end}) exceeds stream length {io_len}"
                )));
            }
            let mut guard = OwnedAllocReservation::zero(Arc::clone(tracker));
            guard.resize(64)?;
            live_guards.push(guard);
            let mut tbl = vec![0u8; 64];
            io.read_at(off, &mut tbl)?;
            q_tables.push(tbl);
        }
        codec.q_tables = Some(Arc::from(q_tables));
    }

    if !dc_offsets.is_empty() {
        let mut tables = Vec::with_capacity(dc_offsets.len());
        for &off in dc_offsets {
            let (tbl, guard) = read_huff_table_at(io, io_len, off, tracker)?;
            live_guards.push(guard);
            tables.push(tbl);
        }
        codec.dc_tables = Some(Arc::from(tables));
    }

    if !ac_offsets.is_empty() {
        let mut tables = Vec::with_capacity(ac_offsets.len());
        for &off in ac_offsets {
            let (tbl, guard) = read_huff_table_at(io, io_len, off, tracker)?;
            live_guards.push(guard);
            tables.push(tbl);
        }
        codec.ac_tables = Some(Arc::from(tables));
    }

    codec.tables_res = if live_guards.is_empty() {
        None
    } else {
        Some(Arc::new(live_guards))
    };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ojpeg_sof_hook_inspects_stream_and_jif_fallback() {
        let mut ojpeg = OjpegCodec::new();
        assert_eq!(Codec::inspect_sof_subsampling(&ojpeg, &[0x00, 0x01]), None);
        // Minimal SOI + SOF0 (1x1 component)
        let sof_1x1 = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 4, 0, 4, 1, 1, 0x11, 0,
        ];
        assert_eq!(
            Codec::inspect_sof_subsampling(&ojpeg, &sof_1x1),
            Some([1, 1])
        );
        ojpeg.set_jif_stream(sof_1x1.to_vec());
        // Bare entropy strip falls back to JIF stream SOF.
        assert_eq!(
            Codec::inspect_sof_subsampling(&ojpeg, &[0x12, 0x34]),
            Some([1, 1])
        );

        // Cover apply_packed_state (1 table each + errors) and tag_offsets Shorts (L1114-1159).
        assert!(ojpeg.apply_packed_state(&[0u8; 4]).is_err());
        let mut blob = Vec::new();
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&0u64.to_le_bytes());
        blob.extend_from_slice(&0u64.to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes());
        blob.extend_from_slice(&u64::MAX.to_le_bytes());
        for tbl_bytes in [[1u8, 2, 3], [4u8, 5, 6], [7u8, 8, 9]] {
            blob.push(1);
            blob.extend_from_slice(&3u32.to_le_bytes());
            blob.extend_from_slice(&tbl_bytes);
        }
        ojpeg.apply_packed_state(&blob).unwrap();
        let (offs, len) = tag_offsets(Some(&TagValue::Shorts(vec![10, 20])), "test").unwrap();
        assert_eq!(&offs[..len], &[10, 20]);
        assert!(tag_offsets(Some(&TagValue::Longs(vec![1, 2, 3, 4, 5])), "JPEGQTables").is_err());
    }

    #[test]
    fn ojpeg_retains_persistent_table_and_scratch_reservations() {
        use crate::io::MemIo;

        // Build minimal in-memory blob containing 64-byte QTable + 128-byte JIF header.
        let mut file_bytes = vec![0xAAu8; 256];
        let sof_1x1 = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 4, 0, 4, 1, 1, 0x11, 0,
        ];
        file_bytes[16..16 + sof_1x1.len()].copy_from_slice(&sof_1x1);
        let mut codec = OjpegCodec::new();
        let params = CodecParams::for_strip(compression::OJPEG, 4, 4, 8, 1).unwrap();
        let mut p_tracker = params.clone();
        p_tracker.open_options.max_cumulated_mem_alloc = Some(4096);
        let tracker = p_tracker.resolved_tracker().unwrap();

        let io = MemIo::from_vec(file_bytes);
        let f_jif_off = TagValue::Long8s(vec![16]);
        let f_jif_bc = TagValue::Long8s(vec![sof_1x1.len() as u64]);
        let f_q = TagValue::Long8s(vec![64]);
        let prepared = prepare_ojpeg_from_parts(
            &io,
            &tracker,
            None,
            None,
            None,
            None,
            Some(&f_jif_off),
            Some(&f_jif_bc),
            Some(&f_q),
            None,
            None,
        )
        .unwrap();
        let expected_tables = (sof_1x1.len() as u64) + 64;
        assert_eq!(tracker.used_bytes(), expected_tables);
        drop(prepared);
        assert_eq!(tracker.used_bytes(), 0);

        // Scratch reservation persists across reconstruct_jpeg_stream_into until cleanup().
        let mut blob = Vec::new();
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&0u64.to_le_bytes());
        blob.extend_from_slice(&0u64.to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes());
        blob.extend_from_slice(&u64::MAX.to_le_bytes());
        let tbl64 = [16u8; 64];
        blob.push(1);
        blob.extend_from_slice(&u32::try_from(tbl64.len()).unwrap().to_le_bytes());
        blob.extend_from_slice(&tbl64);
        for htbl in [[1u8, 2, 3], [4u8, 5, 6]] {
            blob.push(1);
            blob.extend_from_slice(&3u32.to_le_bytes());
            blob.extend_from_slice(&htbl);
        }
        codec.apply_packed_state(&blob).unwrap();
        codec.set_jif_stream(sof_1x1.to_vec());
        p_tracker.alloc_tracker = Some(Arc::clone(&tracker));
        let mut reconstructed = core::mem::take(&mut codec.scratch_stream);
        let mut scratch_res = core::mem::take(&mut codec.scratch_res);
        codec
            .reconstruct_jpeg_stream_into(
                &p_tracker,
                &[0x12, 0x34],
                4,
                &mut reconstructed,
                &mut scratch_res,
            )
            .unwrap();
        codec.scratch_stream = reconstructed;
        codec.scratch_res = scratch_res;
        assert!(tracker.used_bytes() > 0);
        codec.cleanup();
        assert_eq!(tracker.used_bytes(), 0);
    }

    #[test]
    fn ojpeg_effective_row_bytes_prepare_option_and_tag_offsets_edges() {
        let mut codec = OjpegCodec::new();
        let stripped = StrileLayout::new_stripped(32, 16, 3, 8, 16)
            .with_photometric(Photometric::YCbCr)
            .with_ycbcr_subsampling(2, 2);
        let tiled = StrileLayout::new_tiled(64, 64, 16, 16, 8, 3)
            .with_photometric(Photometric::YCbCr)
            .with_ycbcr_subsampling(2, 2);
        assert!(codec.effective_user_row_bytes(&stripped).is_none());
        codec
            .set_option(
                tag_ids::JPEGCOLORMODE,
                &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
            )
            .unwrap();
        assert_eq!(
            codec
                .effective_user_row_bytes(&stripped)
                .transpose()
                .unwrap(),
            Some(32 * 3)
        );
        assert_eq!(
            codec.effective_user_row_bytes(&tiled).transpose().unwrap(),
            Some(16 * 3)
        );

        assert!(
            codec
                .set_option(OJPEG_OPT_PREPARE_STATE, &CodecOptionValue::U32(1))
                .is_err()
        );
        let mut blob = Vec::new();
        blob.extend_from_slice(&JPEGPROC_BASELINE.to_le_bytes());
        blob.extend_from_slice(&0u64.to_le_bytes());
        blob.extend_from_slice(&0u64.to_le_bytes());
        blob.extend_from_slice(&0u16.to_le_bytes());
        blob.extend_from_slice(&u64::MAX.to_le_bytes());
        for tbl_bytes in [[1u8, 2, 3], [4u8, 5, 6], [7u8, 8, 9]] {
            blob.push(1);
            blob.extend_from_slice(&3u32.to_le_bytes());
            blob.extend_from_slice(&tbl_bytes);
        }
        assert_eq!(
            codec.set_option(OJPEG_OPT_PREPARE_STATE, &CodecOptionValue::Bytes(blob)),
            Ok(true)
        );

        let (long_offs, long_len) =
            tag_offsets(Some(&TagValue::Longs(vec![100, 200])), "JPEGQTables").unwrap();
        assert_eq!(&long_offs[..long_len], &[100, 200]);
        assert!(tag_offsets(Some(&TagValue::Shorts(vec![1, 2, 3, 4, 5])), "Shorts").is_err());
        assert!(tag_offsets(Some(&TagValue::Long8s(vec![1, 2, 3, 4, 5])), "Long8s").is_err());
        assert_eq!(tag_offsets(None, "Empty").unwrap(), ([0; 4], 0));
    }

    #[test]
    fn ojpeg_reconstruct_tracker_and_prepare_parts_error_branches() {
        use crate::codecs::test_asserts::{assert_codec_err, assert_invalid_param};
        use crate::common::OpenOptions;

        let codec = OjpegCodec::new();
        let mut bad_ratio = CodecParams::for_strip(compression::OJPEG, 8, 8, 8, 3).unwrap();
        bad_ratio.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(codec.reconstruct_jpeg_stream(
            &bad_ratio,
            &[0xFF, 0xD8, 0xFF, 0xD9],
            8,
        ));

        assert_eq!(
            codec
                .effective_user_row_bytes_for_width(
                    &StrileLayout::new_stripped(16, 16, 3, 8, 16),
                    8
                )
                .transpose()
                .unwrap(),
            None
        );

        let io = crate::io::MemIo::from_vec(Vec::new());
        let tracker = Arc::new(AllocTracker::new(&OpenOptions::default()));
        // Invalid JPEGCOLORMODE (`L1318`).
        assert_invalid_param(prepare_ojpeg_from_parts(
            &io,
            &tracker,
            Some(&CodecOptionValue::I32(99)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ));
        // Overflow JPEGRESTARTINTERVAL (`L1329`).
        let dri_over = TagValue::Longs(vec![70_000]);
        assert!(
            prepare_ojpeg_from_parts(
                &io,
                &tracker,
                None,
                None,
                Some(&dri_over),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .is_err()
        );
        // Too many DC tables (`L1346`) and AC tables (`L1347`).
        let too_many = TagValue::Longs(vec![1, 2, 3, 4, 5]);
        assert_codec_err(prepare_ojpeg_from_parts(
            &io,
            &tracker,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&too_many),
            None,
        ));
        assert_codec_err(prepare_ojpeg_from_parts(
            &io,
            &tracker,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&too_many),
        ));
    }

    #[allow(clippy::type_complexity)]
    fn extract_baseline_jpeg_tables(
        jpeg_bytes: &[u8],
    ) -> (Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<u8>) {
        let mut q = [const { Vec::new() }; 4];
        let mut dc = [const { Vec::new() }; 4];
        let mut ac = [const { Vec::new() }; 4];
        let mut max_q = 0usize;
        let mut max_dc = 0usize;
        let mut max_ac = 0usize;
        let mut i = 0usize;
        let mut sos_end = None;
        while i + 1 < jpeg_bytes.len() {
            if jpeg_bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < jpeg_bytes.len() && jpeg_bytes[i] == 0xFF {
                i += 1;
            }
            let m = jpeg_bytes[i];
            i += 1;
            if m == MARKER_SOI || m == MARKER_EOI {
                continue;
            }
            let seg_len = usize::from(u16::from_be_bytes([jpeg_bytes[i], jpeg_bytes[i + 1]]));
            let seg = &jpeg_bytes[i + 2..i + seg_len];
            match m {
                MARKER_DQT => {
                    let mut p = 0usize;
                    while p < seg.len() {
                        let id = usize::from(seg[p] & 0x0F);
                        q[id] = seg[p + 1..p + 65].to_vec();
                        max_q = max_q.max(id + 1);
                        p += 65;
                    }
                }
                MARKER_DHT => {
                    let mut p = 0usize;
                    while p < seg.len() {
                        let tc = seg[p] >> 4;
                        let id = usize::from(seg[p] & 0x0F);
                        let sum: usize = seg[p + 1..p + 17].iter().map(|&b| usize::from(b)).sum();
                        let tbl = seg[p + 1..p + 17 + sum].to_vec();
                        if tc == 0 {
                            dc[id] = tbl;
                            max_dc = max_dc.max(id + 1);
                        } else {
                            ac[id] = tbl;
                            max_ac = max_ac.max(id + 1);
                        }
                        p += 17 + sum;
                    }
                }
                MARKER_SOS => {
                    sos_end = Some(i + seg_len);
                    break;
                }
                _ => {}
            }
            i += seg_len;
        }
        let entropy = jpeg_bytes[sos_end.expect("SOS marker present")..].to_vec();
        (
            q[..max_q].to_vec(),
            dc[..max_dc].to_vec(),
            ac[..max_ac].to_vec(),
            entropy,
        )
    }

    fn count_markers_and_sos_selectors(stream: &[u8]) -> (Vec<(u8, u8)>, Vec<u8>) {
        let mut dhts = Vec::new();
        let mut sos_selectors = Vec::new();
        let mut i = 0usize;
        while i + 1 < stream.len() {
            if stream[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < stream.len() && stream[i] == 0xFF {
                i += 1;
            }
            if i >= stream.len() {
                break;
            }
            let m = stream[i];
            i += 1;
            if m == 0x00 || m == MARKER_SOI || m == MARKER_EOI {
                continue;
            }
            let seg_len = usize::from(u16::from_be_bytes([stream[i], stream[i + 1]]));
            let seg = &stream[i + 2..i + seg_len];
            if m == MARKER_DHT && !seg.is_empty() {
                dhts.push((seg[0] >> 4, seg[0] & 0x0F));
            } else if m == MARKER_SOS && !seg.is_empty() {
                let ns = usize::from(seg[0]);
                for c in 0..ns {
                    sos_selectors.push(seg[1 + 2 * c + 1]);
                }
                break;
            }
            i += seg_len;
        }
        (dhts, sos_selectors)
    }

    #[test]
    fn ojpeg_headerless_3comp_ycbcr_dedups_dht_and_maps_baseline_selectors() {
        use crate::io::MemIo;
        use jpeg_rs::{ColorSpace, EncodeConfig, Subsampling, encode_u8};

        let width = 16u32;
        let height = 16u32;
        let mut ycbcr = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                ycbcr.push(((x * 13 + y * 7) & 0xFF) as u8);
                ycbcr.push(((x * 5 + 90) & 0xFF) as u8);
                ycbcr.push(((y * 9 + 110) & 0xFF) as u8);
            }
        }

        for (ss, hs, vs) in [
            (Subsampling::S420, 2u8, 2u8),
            (Subsampling::S422, 2u8, 1u8),
            (Subsampling::S444, 1u8, 1u8),
        ] {
            let cfg = EncodeConfig::new(width, height, ColorSpace::YCbCr)
                .with_subsampling(ss)
                .with_optimize_huffman(false)
                .with_quality(85);
            let full_jpeg = encode_u8(&ycbcr, &cfg).unwrap();
            let expected_rgb = decode_with_options(&full_jpeg, &jpeg_rs::DecodeOptions::default())
                .unwrap()
                .samples;
            let expected_rgb_bytes = match expected_rgb {
                jpeg_rs::SampleBuffer::U8(v) => v,
                jpeg_rs::SampleBuffer::U16(_) => unreachable!(),
            };

            let (q, dc, ac, entropy) = extract_baseline_jpeg_tables(&full_jpeg);
            assert_eq!(q.len(), 2);
            assert_eq!(dc.len(), 2);
            assert_eq!(ac.len(), 2);

            // Place tables in an in-memory TIFF stream including BOTH shared-offset `[0, 1, 1]`
            // and 3 distinct offsets `[0, 1, 2]` where table 2 has an identical payload to table 1.
            let mut blob = vec![0u8; 4096];
            let mut cursor = 16usize;
            let q0_off = cursor as u64;
            blob[cursor..cursor + 64].copy_from_slice(&q[0]);
            cursor += 64;
            let q1_off = cursor as u64;
            blob[cursor..cursor + 64].copy_from_slice(&q[1]);
            cursor += 64;
            let dc0_off = cursor as u64;
            blob[cursor..cursor + dc[0].len()].copy_from_slice(&dc[0]);
            cursor += dc[0].len();
            let dc1_off = cursor as u64;
            blob[cursor..cursor + dc[1].len()].copy_from_slice(&dc[1]);
            cursor += dc[1].len();
            let dc2_dup_off = cursor as u64;
            blob[cursor..cursor + dc[1].len()].copy_from_slice(&dc[1]);
            cursor += dc[1].len();
            let ac0_off = cursor as u64;
            blob[cursor..cursor + ac[0].len()].copy_from_slice(&ac[0]);
            cursor += ac[0].len();
            let ac1_off = cursor as u64;
            blob[cursor..cursor + ac[1].len()].copy_from_slice(&ac[1]);
            cursor += ac[1].len();
            let ac2_dup_off = cursor as u64;
            blob[cursor..cursor + ac[1].len()].copy_from_slice(&ac[1]);

            let io = MemIo::from_vec(blob);
            let tracker = Arc::new(AllocTracker::new(&crate::common::OpenOptions::default()));
            let f_proc = TagValue::Shorts(vec![1]);
            let f_sub = TagValue::Shorts(vec![u16::from(hs), u16::from(vs)]);
            let f_q = TagValue::Long8s(vec![q0_off, q1_off, q1_off]);

            for (dc_offs, ac_offs) in [
                (
                    vec![dc0_off, dc1_off, dc1_off],
                    vec![ac0_off, ac1_off, ac1_off],
                ),
                (
                    vec![dc0_off, dc1_off, dc2_dup_off],
                    vec![ac0_off, ac1_off, ac2_dup_off],
                ),
            ] {
                let mut codec = prepare_ojpeg_from_parts(
                    &io,
                    &tracker,
                    Some(&CodecOptionValue::I32(JPEGCOLORMODE_RGB)),
                    Some(&f_proc),
                    None,
                    Some(&f_sub),
                    None,
                    None,
                    Some(&f_q),
                    Some(&TagValue::Long8s(dc_offs)),
                    Some(&TagValue::Long8s(ac_offs)),
                )
                .unwrap();

                let mut params =
                    CodecParams::for_strip(compression::OJPEG, width, height, 8, 3).unwrap();
                params.photometric = Photometric::YCbCr;
                codec.setup_decode(&params).unwrap();

                let reconstructed = codec
                    .reconstruct_jpeg_stream(&params, &entropy, height)
                    .unwrap();
                let (dhts, selectors) = count_markers_and_sos_selectors(&reconstructed);
                assert_eq!(dhts, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
                assert_eq!(selectors, vec![0x00, 0x11, 0x11]);

                let mut out_rgb = vec![0u8; expected_rgb_bytes.len()];
                let written = codec
                    .decode_strip_or_tile(&params, &entropy, &mut out_rgb)
                    .unwrap();
                assert_eq!(written, expected_rgb_bytes.len());
                assert_eq!(out_rgb, expected_rgb_bytes);

                codec
                    .set_option(
                        tag_ids::JPEGCOLORMODE,
                        &CodecOptionValue::I32(JPEGCOLORMODE_RAW),
                    )
                    .unwrap();
                let mcu_len =
                    jpeg_rs::raw_mcu_buffer_len(width as usize, height as usize, hs, vs).unwrap();
                let mut out_raw = vec![0u8; mcu_len];
                let raw_written = codec
                    .decode_strip_or_tile(&params, &entropy, &mut out_raw)
                    .unwrap();
                assert_eq!(raw_written, mcu_len);
            }
        }
    }

    #[test]
    fn ojpeg_plan_huff_tables_inline_sos_lossless_and_cumulated_budget() {
        let t0 = vec![0u8; 16];
        let mut t1 = vec![0u8; 16];
        t1[0] = 1;
        let mut t2 = vec![0u8; 16];
        t2[0] = 2;

        // Distinct 3rd Baseline table maps to selector 1 (`cap = 2`) and emits only 2 DHTs.
        let tables3 = [t0.clone(), t1.clone(), t2.clone()];
        let (u_base, len_base, sel_base) = OjpegCodec::plan_huff_tables(&tables3, 2);
        assert_eq!(len_base, 2);
        assert_eq!(&u_base[..len_base], &[0, 1]);
        assert_eq!(&sel_base[..3], &[0, 1, 1]);

        // Lossless SOF3 allows 4 distinct slots.
        let (u_loss, len_loss, sel_loss) = OjpegCodec::plan_huff_tables(&tables3, 4);
        assert_eq!(len_loss, 3);
        assert_eq!(&u_loss[..len_loss], &[0, 1, 2]);
        assert_eq!(&sel_loss[..3], &[0, 1, 2]);

        // Direct (inline SOS) emission emits up to `cap` slots verbatim even for identical entries.
        let mut codec = OjpegCodec::new();
        let mut dht_buf = Vec::new();
        codec.emit_dht(
            &mut dht_buf,
            0,
            &[t0.clone(), t0.clone(), t0.clone()],
            false,
        );
        let (dhts_inline, _) = count_markers_and_sos_selectors(&dht_buf);
        assert_eq!(dhts_inline, vec![(0, 0), (0, 1)]);

        codec.jpeg_proc = JPEGPROC_LOSSLESS;
        codec.dc_tables = Some(Arc::from(tables3));
        let mut params_lossless = CodecParams::for_strip(compression::OJPEG, 8, 8, 8, 3).unwrap();
        params_lossless.photometric = Photometric::YCbCr;
        let mut sos_buf = Vec::new();
        codec.emit_sos(&mut sos_buf, &params_lossless, 3);
        let (_, sel_sos) = count_markers_and_sos_selectors(&sos_buf);
        assert_eq!(sel_sos, vec![0x00, 0x10, 0x20]);

        // Verify OjpegCodec::decode_strip_or_tile honors tracker.remaining_cumulated().
        let cfg = jpeg_rs::EncodeConfig::new(16, 16, jpeg_rs::ColorSpace::YCbCr)
            .with_optimize_huffman(false);
        let standalone = jpeg_rs::encode_u8(&vec![128u8; 16 * 16 * 3], &cfg).unwrap();
        let tracker = Arc::new(AllocTracker::new(&crate::common::OpenOptions {
            max_cumulated_mem_alloc: Some(4096),
            ..crate::common::OpenOptions::default()
        }));
        let mut hold = OwnedAllocReservation::zero(Arc::clone(&tracker));
        hold.resize(3072).unwrap();
        let mut p_tight = CodecParams::for_strip(compression::OJPEG, 16, 16, 8, 3).unwrap();
        p_tight.photometric = Photometric::YCbCr;
        p_tight.alloc_tracker = Some(Arc::clone(&tracker));
        let mut out = vec![0u8; 16 * 16 * 3];
        let mut oj = OjpegCodec::new();
        let err = oj
            .decode_strip_or_tile(&p_tight, &standalone, &mut out)
            .unwrap_err();
        assert!(
            matches!(err, TiffError::AllocationLimitExceeded { .. }),
            "expected AllocationLimitExceeded, got {err:?}"
        );
        // Raw MCU decode mode (JPEGCOLORMODE_RAW) also honors tight remaining_cumulated().
        oj.set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RAW),
        )
        .unwrap();
        let err_raw = oj
            .decode_strip_or_tile(&p_tight, &standalone, &mut out)
            .unwrap_err();
        assert!(
            matches!(err_raw, TiffError::AllocationLimitExceeded { .. }),
            "expected AllocationLimitExceeded in raw MCU mode, got {err_raw:?}"
        );
    }
}
