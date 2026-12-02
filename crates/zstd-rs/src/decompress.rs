// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 8878 Zstandard single-pass and streaming decompression.

use std::io::Read;

use crate::dict::Dictionary;
use crate::error::Error;
use crate::frame::{
    BLOCK_SIZE_MAX, BlockType, DEFAULT_MAX_WINDOW_SIZE, FrameHeader, FrameKind, parse_block_header,
    parse_frame_header, parse_zstd_frame_header,
};
use crate::huffman::{HuffmanTable, LiteralsKind, parse_literals_header};
use crate::sequences::{
    FastSeqTables, INITIAL_REPCODES, OutputLimit, check_output_limit,
    decode_and_execute_sequences_with_opts,
};
use crate::xxhash64::XxHash64;

/// Default maximum decompressed output size (`256 MiB`) enforced by `DecompressOptions::default()`.
pub const DEFAULT_MAX_OUTPUT_SIZE: usize = 256 * 1024 * 1024;

/// Configuration options for Zstandard decompression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecompressOptions {
    /// Maximum allowed frame `Window_Size` in bytes (default: 128 MiB).
    pub max_window_size: u64,
    /// Optional cap on total decompressed output bytes (default: 256 MiB).
    pub max_output_size: Option<usize>,
    /// Whether to verify the frame XXH64 content checksum trailer (default: true).
    pub verify_checksum: bool,
}

impl Default for DecompressOptions {
    fn default() -> Self {
        Self {
            max_window_size: DEFAULT_MAX_WINDOW_SIZE,
            max_output_size: Some(DEFAULT_MAX_OUTPUT_SIZE),
            verify_checksum: true,
        }
    }
}

impl DecompressOptions {
    /// Returns decompression options with `max_output_size: None` for trusted callers
    /// decoding payloads larger than 256 MiB.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_window_size: DEFAULT_MAX_WINDOW_SIZE,
            max_output_size: None,
            verify_checksum: true,
        }
    }
}

struct FrameState {
    huffman: HuffmanTable,
    has_huffman: bool,
    seq_tables: FastSeqTables,
    rep: [u32; 3],
    literals_buf: Vec<u8>,
    block_buf: Vec<u8>,
}

impl FrameState {
    fn empty() -> Self {
        Self {
            huffman: HuffmanTable::empty(),
            has_huffman: false,
            seq_tables: FastSeqTables::new(),
            rep: INITIAL_REPCODES,
            literals_buf: Vec::with_capacity(16 * 1024),
            block_buf: Vec::new(),
        }
    }

    fn reset(&mut self, dict: Option<&Dictionary>, frame_dict_id: u32) -> Result<(), Error> {
        if frame_dict_id != 0 {
            let Some(d) = dict else {
                return Err(Error::DictionaryRequired(frame_dict_id));
            };
            if d.dict_id() != frame_dict_id {
                return Err(Error::DictionaryMismatch {
                    expected: frame_dict_id,
                    actual: d.dict_id(),
                });
            }
        }
        if let Some(d) = dict {
            if let Some(h) = d.huffman() {
                self.huffman = h.clone();
                self.has_huffman = true;
            } else {
                self.has_huffman = false;
            }
            self.seq_tables.reset(Some(d.seq_tables()));
            self.rep = d.rep_offsets();
        } else {
            self.has_huffman = false;
            self.seq_tables.reset(None);
            self.rep = INITIAL_REPCODES;
        }
        Ok(())
    }

    #[inline]
    fn ensure_literals_buf(&mut self, needed: usize) {
        let cap = needed + 32;
        if self.literals_buf.len() < cap {
            self.literals_buf.resize(cap, 0);
        }
    }
}

enum LitSource {
    Payload { start: usize, len: usize },
    Buf { len: usize },
}

fn decode_literals_section(
    payload: &[u8],
    state: &mut FrameState,
    block_size_max: usize,
    out_pos: usize,
    output_limit: OutputLimit,
) -> Result<(usize, LitSource), Error> {
    let (kind, regen_size, comp_opt, hdr_len) = parse_literals_header(payload)?;
    if regen_size > block_size_max {
        return Err(Error::Corruption(
            "literals regenerated size exceeds block maximum",
        ));
    }
    check_output_limit(out_pos.saturating_add(regen_size), output_limit)?;
    let mut pos = hdr_len;

    let src = match kind {
        LiteralsKind::Raw => {
            let end = pos.saturating_add(regen_size);
            if payload.len() < end {
                return Err(Error::UnexpectedEof);
            }
            if regen_size <= 2048 {
                state.ensure_literals_buf(regen_size);
                state.literals_buf[..regen_size].copy_from_slice(&payload[pos..end]);
                state.literals_buf[regen_size..regen_size + 32].fill(0);
                pos = end;
                LitSource::Buf { len: regen_size }
            } else {
                let start = pos;
                pos = end;
                LitSource::Payload {
                    start,
                    len: regen_size,
                }
            }
        }
        LiteralsKind::Rle => {
            let &byte = payload.get(pos).ok_or(Error::UnexpectedEof)?;
            pos += 1;
            state.ensure_literals_buf(regen_size);
            state.literals_buf[..regen_size].fill(byte);
            state.literals_buf[regen_size..regen_size + 32].fill(0);
            LitSource::Buf { len: regen_size }
        }
        LiteralsKind::Compressed { four_streams } => {
            let comp_size = comp_opt.unwrap_or(0);
            let end = pos.saturating_add(comp_size);
            let comp_slice = payload.get(pos..end).ok_or(Error::UnexpectedEof)?;
            let tree_used = state.huffman.decode_description_fast(comp_slice)?;
            let stream_data = &comp_slice[tree_used..];
            if four_streams {
                if (1024..=BLOCK_SIZE_MAX).contains(&regen_size)
                    && state.huffman.should_use_dual_for(regen_size)
                {
                    state.ensure_literals_buf(131_076);
                    state.huffman.prepare_dual();
                    state.huffman.decompress_4_stream_padded(
                        stream_data,
                        regen_size,
                        &mut state.literals_buf,
                    )?;
                } else if regen_size >= 256 {
                    state.ensure_literals_buf(131_076);
                    state.huffman.decompress_4_stream_padded(
                        stream_data,
                        regen_size,
                        &mut state.literals_buf,
                    )?;
                } else {
                    state.ensure_literals_buf(regen_size);
                    state.huffman.decompress_4_stream_into(
                        stream_data,
                        &mut state.literals_buf[..regen_size],
                    )?;
                }
            } else {
                state.ensure_literals_buf(regen_size);
                state
                    .huffman
                    .decompress_1_stream_into(stream_data, &mut state.literals_buf[..regen_size])?;
            }
            state.literals_buf[regen_size..regen_size + 32].fill(0);
            state.has_huffman = true;
            pos = end;
            LitSource::Buf { len: regen_size }
        }
        LiteralsKind::Treeless { four_streams } => {
            let comp_size = comp_opt.unwrap_or(0);
            let end = pos.saturating_add(comp_size);
            let stream_data = payload.get(pos..end).ok_or(Error::UnexpectedEof)?;
            if !state.has_huffman {
                return Err(Error::Corruption(
                    "treeless literals without previous Huffman table",
                ));
            }
            if four_streams {
                if (1024..=BLOCK_SIZE_MAX).contains(&regen_size)
                    && state.huffman.should_use_dual_for(regen_size)
                {
                    state.ensure_literals_buf(131_076);
                    state.huffman.prepare_dual();
                    state.huffman.decompress_4_stream_padded(
                        stream_data,
                        regen_size,
                        &mut state.literals_buf,
                    )?;
                } else if regen_size >= 256 {
                    state.ensure_literals_buf(131_076);
                    state.huffman.decompress_4_stream_padded(
                        stream_data,
                        regen_size,
                        &mut state.literals_buf,
                    )?;
                } else {
                    state.ensure_literals_buf(regen_size);
                    state.huffman.decompress_4_stream_into(
                        stream_data,
                        &mut state.literals_buf[..regen_size],
                    )?;
                }
            } else {
                state.ensure_literals_buf(regen_size);
                state
                    .huffman
                    .decompress_1_stream_into(stream_data, &mut state.literals_buf[..regen_size])?;
            }
            state.literals_buf[regen_size..regen_size + 32].fill(0);
            pos = end;
            LitSource::Buf { len: regen_size }
        }
    };

    Ok((pos, src))
}

#[allow(clippy::too_many_arguments)]
fn decode_compressed_block_into_slice(
    payload: &[u8],
    state: &mut FrameState,
    hdr: &FrameHeader,
    dict_content: &[u8],
    frame_base: usize,
    total_before_window: u64,
    strict_no_overshoot: bool,
    dst: &mut [u8],
    out_pos: &mut usize,
    output_limit: OutputLimit,
) -> Result<(), Error> {
    let block_max = hdr.block_size_max();
    let (seq_start, lit_src) =
        decode_literals_section(payload, state, block_max, *out_pos, output_limit)?;
    let (lits, lits_len) = match lit_src {
        LitSource::Payload { start, len } => (&payload[start..start + len], len),
        LitSource::Buf { len } => (&state.literals_buf[..len + 32], len),
    };
    decode_and_execute_sequences_with_opts(
        &payload[seq_start..],
        &mut state.seq_tables,
        &mut state.rep,
        lits,
        lits_len,
        strict_no_overshoot,
        dst,
        out_pos,
        frame_base,
        total_before_window,
        hdr.window_size,
        dict_content,
        block_max,
        output_limit,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_compressed_block_into_vec(
    payload: &[u8],
    state: &mut FrameState,
    hdr: &FrameHeader,
    dict_content: &[u8],
    frame_base: usize,
    out: &mut Vec<u8>,
    out_pos: &mut usize,
    output_limit: OutputLimit,
    frame_fcs_abs: Option<usize>,
    need_cap: usize,
    last_block: bool,
    src_rem: usize,
    max_output_size: Option<usize>,
    fcs_presized: &mut bool,
) -> Result<(), Error> {
    let block_max = hdr.block_size_max();
    let (seq_start, lit_src) =
        decode_literals_section(payload, state, block_max, *out_pos, output_limit)?;
    let (lits, lits_len) = match lit_src {
        LitSource::Payload { start, len } => (&payload[start..start + len], len),
        LitSource::Buf { len } => (&state.literals_buf[..len + 32], len),
    };
    let seq_payload = &payload[seq_start..];
    if out.capacity() < need_cap {
        let ceiling = owned_ceiling(frame_fcs_abs, max_output_size);
        if !*fcs_presized
            && !last_block
            && let Some(fcs_end) = frame_fcs_abs
            && fcs_end <= ceiling
            && fcs_end > out.capacity()
            && fcs_end.saturating_sub(*out_pos)
                <= (*out_pos)
                    .saturating_mul(4)
                    .max((src_rem / 4).saturating_mul(block_max))
        {
            reserve_owned_for_need(
                out,
                fcs_end,
                false,
                src_rem,
                block_max,
                frame_fcs_abs,
                max_output_size,
            )?;
            *fcs_presized = true;
        } else {
            reserve_owned_for_need(
                out,
                need_cap,
                last_block,
                src_rem,
                block_max,
                frame_fcs_abs,
                max_output_size,
            )?;
        }
    }
    let use_vec_direct = dict_content.is_empty()
        && out.len() == *out_pos
        && out.capacity() >= need_cap
        && crate::sequences::parse_nb_seq_count(seq_payload).is_some_and(|n| n <= 64);
    let exec_res = if use_vec_direct {
        crate::sequences::decode_and_execute_sequences_vec(
            seq_payload,
            &mut state.seq_tables,
            &mut state.rep,
            lits,
            lits_len,
            out,
            out_pos,
            frame_base,
            0,
            hdr.window_size,
            dict_content,
            block_max,
            output_limit,
        )
    } else {
        if out.len() < need_cap {
            out.resize(need_cap, 0);
        }
        decode_and_execute_sequences_with_opts(
            seq_payload,
            &mut state.seq_tables,
            &mut state.rep,
            lits,
            lits_len,
            false,
            out,
            out_pos,
            frame_base,
            0,
            hdr.window_size,
            dict_content,
            block_max,
            output_limit,
        )
    };
    if let Err(err) = exec_res {
        if *fcs_presized && matches!(err, Error::DstTooSmall { .. }) {
            return Err(Error::Corruption("decoded size exceeds Frame_Content_Size"));
        }
        return Err(err);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_owned_block0_scratch(
    payload: &[u8],
    state: &mut FrameState,
    hdr: &FrameHeader,
    dict_content: &[u8],
    out_pos: usize,
    max_output_size: Option<usize>,
) -> Result<usize, Error> {
    const CAP: usize = BLOCK_SIZE_MAX + 96;
    let blk_limit = max_output_size.map_or(OutputLimit::None, |lim| {
        OutputLimit::MaxOutput(lim.saturating_sub(out_pos))
    });
    let block_max = hdr.block_size_max();
    let (seq_start, lit_src) = decode_literals_section(payload, state, block_max, 0, blk_limit)
        .map_err(|e| match e {
            Error::OutputLimitExceeded { size, .. } => Error::OutputLimitExceeded {
                size: size.saturating_add(out_pos as u64),
                limit: max_output_size.unwrap_or(0),
            },
            other => other,
        })?;
    let (lits, lits_len) = match lit_src {
        LitSource::Payload { start, len } => (&payload[start..start + len], len),
        LitSource::Buf { len } => (&state.literals_buf[..len + 32], len),
    };
    let seq_payload = &payload[seq_start..];
    if state.block_buf.len() < CAP {
        state.block_buf.resize(CAP, 0);
    }
    let mut blk_pos = 0usize;
    decode_and_execute_sequences_with_opts(
        seq_payload,
        &mut state.seq_tables,
        &mut state.rep,
        lits,
        lits_len,
        false,
        &mut state.block_buf[..block_max],
        &mut blk_pos,
        0,
        0,
        hdr.window_size,
        dict_content,
        block_max,
        blk_limit,
    )
    .map_err(|e| match e {
        Error::OutputLimitExceeded { size, .. } => Error::OutputLimitExceeded {
            size: size.saturating_add(out_pos as u64),
            limit: max_output_size.unwrap_or(0),
        },
        other => other,
    })?;
    Ok(blk_pos)
}

fn owned_ceiling(frame_fcs_abs: Option<usize>, max_output_size: Option<usize>) -> usize {
    match (max_output_size, frame_fcs_abs) {
        (Some(m), Some(f)) => m.min(f),
        (Some(m), None) => m,
        (None, Some(f)) => f,
        (None, None) => usize::MAX,
    }
}

fn reserve_owned_for_need(
    out: &mut Vec<u8>,
    need_total: usize,
    last_block: bool,
    src_rem: usize,
    block_max: usize,
    frame_fcs_abs: Option<usize>,
    max_output_size: Option<usize>,
) -> Result<(), Error> {
    let ceiling = owned_ceiling(frame_fcs_abs, max_output_size);
    if need_total <= out.capacity() {
        return Ok(());
    }
    let max_rem = (src_rem / 4).saturating_mul(block_max);
    let target_cap = if last_block {
        need_total
    } else if let Some(fcs_end) = frame_fcs_abs
        && fcs_end <= ceiling
        && ((!out.is_empty()
            && fcs_end.saturating_sub(out.len()) <= out.len().saturating_mul(4).max(max_rem))
            || fcs_end.saturating_sub(need_total) <= src_rem)
    {
        fcs_end
    } else {
        out.capacity()
            .saturating_mul(2)
            .max(need_total)
            .min(ceiling)
    };
    let extra = target_cap.max(need_total).saturating_sub(out.len());
    out.try_reserve_exact(extra)
        .map_err(|_| Error::InputTooLarge)
}

enum DecodeTarget<'a> {
    Owned(&'a mut Vec<u8>),
    Borrowed(&'a mut [u8]),
}

impl DecodeTarget<'_> {
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(v) => v.as_mut_slice(),
            Self::Borrowed(s) => s,
        }
    }
}

thread_local! {
    static TLS_FRAME_STATE: std::cell::RefCell<Option<Box<FrameState>>> =
        const { std::cell::RefCell::new(None) };
}

struct FrameStateGuard(Option<Box<FrameState>>);

impl FrameStateGuard {
    fn take() -> Self {
        let state = TLS_FRAME_STATE
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(|| Box::new(FrameState::empty()));
        Self(Some(state))
    }

    fn state_mut(&mut self) -> &mut FrameState {
        self.0.as_deref_mut().expect("FrameStateGuard active")
    }
}

impl Drop for FrameStateGuard {
    fn drop(&mut self) {
        let state = self.0.take();
        TLS_FRAME_STATE.with(|cell| {
            *cell.borrow_mut() = state;
        });
    }
}

fn decompress_into_target(
    src: &[u8],
    dict: Option<&Dictionary>,
    opts: DecompressOptions,
    mut target: DecodeTarget<'_>,
) -> Result<usize, Error> {
    let mut pos = 0usize;
    let mut out_pos = 0usize;
    let dict_content = dict.map_or(&[][..], Dictionary::content);
    let mut state_guard = FrameStateGuard::take();
    let state = state_guard.state_mut();

    while pos < src.len() {
        match parse_frame_header(&src[pos..])? {
            FrameKind::Skippable {
                payload_len,
                header_len,
                ..
            } => {
                let end = pos
                    .checked_add(header_len)
                    .and_then(|v| v.checked_add(payload_len as usize))
                    .ok_or(Error::InputTooLarge)?;
                if src.len() < end {
                    return Err(Error::UnexpectedEof);
                }
                pos = end;
            }
            FrameKind::Zstd(hdr) => {
                if hdr.window_size > opts.max_window_size {
                    return Err(Error::WindowTooLarge {
                        window_size: hdr.window_size,
                        max_window_size: opts.max_window_size,
                    });
                }

                let output_limit = match &target {
                    DecodeTarget::Borrowed(dst) => {
                        if let Some(fcs) = hdr.frame_content_size {
                            let needed = (out_pos as u64).saturating_add(fcs);
                            if needed > dst.len() as u64 {
                                return Err(Error::DstTooSmall {
                                    needed: usize::try_from(needed).unwrap_or(usize::MAX),
                                    available: dst.len(),
                                });
                            }
                        }
                        OutputLimit::DstBuffer(dst.len())
                    }
                    DecodeTarget::Owned(_) => {
                        if let (Some(fcs), Some(limit)) =
                            (hdr.frame_content_size, opts.max_output_size)
                        {
                            let total_expected = (out_pos as u64).saturating_add(fcs);
                            if total_expected > limit as u64 {
                                return Err(Error::OutputLimitExceeded {
                                    size: total_expected,
                                    limit,
                                });
                            }
                        }
                        opts.max_output_size
                            .map_or(OutputLimit::None, OutputLimit::MaxOutput)
                    }
                };

                let frame_fcs_abs = hdr
                    .frame_content_size
                    .map(|f| out_pos.saturating_add(usize::try_from(f).unwrap_or(usize::MAX)));

                pos += hdr.header_len;
                let frame_data_start = pos;
                let frame_start = out_pos;
                let ceiling = owned_ceiling(frame_fcs_abs, opts.max_output_size);
                let mut fcs_presized = false;
                state.reset(dict, hdr.dict_id)?;
                if let DecodeTarget::Owned(out) = &mut target
                    && frame_start == 0
                    && out.capacity() == 0
                    && let Some(fcs_end) = frame_fcs_abs
                    && (128 * 1024..=32 * 1024 * 1024).contains(&fcs_end)
                    && fcs_end <= ceiling
                    && (src.len() - pos) >= 256
                    && fcs_end <= (src.len() - pos).saturating_mul(64)
                    && let Some(bh0) = src.get(pos..pos + 3)
                {
                    let btype = (bh0[0] >> 1) & 3;
                    let bsize = (u32::from_le_bytes([bh0[0], bh0[1], bh0[2], 0]) >> 3) as usize;
                    if btype == 2 && src.get(pos + 3..pos + 3 + bsize).is_some() {
                        out.try_reserve_exact(fcs_end)
                            .map_err(|_| Error::InputTooLarge)?;
                        fcs_presized = true;
                    }
                }

                loop {
                    let bh = parse_block_header(src.get(pos..).ok_or(Error::UnexpectedEof)?)?;
                    pos += 3;
                    let block_max = hdr.block_size_max();
                    if bh.block_size > block_max {
                        return Err(Error::Corruption("block size exceeds frame block_size_max"));
                    }

                    if matches!(bh.block_type, BlockType::Raw | BlockType::Rle) {
                        let potential = out_pos.saturating_add(bh.block_size);
                        check_output_limit(potential, output_limit)?;
                        if let Some(fcs_end) = frame_fcs_abs
                            && potential > fcs_end
                        {
                            return Err(Error::Corruption(
                                "decoded size exceeds Frame_Content_Size",
                            ));
                        }
                    }

                    match bh.block_type {
                        BlockType::Raw => {
                            let end = pos.saturating_add(bh.block_size);
                            let slice = src.get(pos..end).ok_or(Error::UnexpectedEof)?;
                            match &mut target {
                                DecodeTarget::Owned(out) => {
                                    let need = out_pos + bh.block_size;
                                    if out.len() >= need {
                                        out[out_pos..need].copy_from_slice(slice);
                                    } else {
                                        if out.len() > out_pos {
                                            out.truncate(out_pos);
                                        }
                                        if out.capacity() < need {
                                            reserve_owned_for_need(
                                                out,
                                                need,
                                                bh.last_block,
                                                src.len() - end,
                                                block_max,
                                                frame_fcs_abs,
                                                opts.max_output_size,
                                            )?;
                                        }
                                        out.extend_from_slice(slice);
                                    }
                                }
                                DecodeTarget::Borrowed(dst_slice) => {
                                    dst_slice[out_pos..out_pos + bh.block_size]
                                        .copy_from_slice(slice);
                                }
                            }
                            out_pos += bh.block_size;
                            pos = end;
                        }
                        BlockType::Rle => {
                            let &byte = src.get(pos).ok_or(Error::UnexpectedEof)?;
                            pos += 1;
                            match &mut target {
                                DecodeTarget::Owned(out) => {
                                    let need = out_pos + bh.block_size;
                                    if out.len() >= need {
                                        out[out_pos..need].fill(byte);
                                    } else {
                                        if out.len() > out_pos {
                                            out.truncate(out_pos);
                                        }
                                        if out.capacity() < need {
                                            reserve_owned_for_need(
                                                out,
                                                need,
                                                bh.last_block,
                                                src.len() - pos,
                                                block_max,
                                                frame_fcs_abs,
                                                opts.max_output_size,
                                            )?;
                                        }
                                        out.resize(need, byte);
                                    }
                                }
                                DecodeTarget::Borrowed(dst_slice) => {
                                    dst_slice[out_pos..out_pos + bh.block_size].fill(byte);
                                }
                            }
                            out_pos += bh.block_size;
                        }
                        BlockType::Compressed => {
                            if bh.block_size == 0 {
                                return Err(Error::Corruption("empty compressed block payload"));
                            }
                            let end = pos.saturating_add(bh.block_size);
                            let payload = src.get(pos..end).ok_or(Error::UnexpectedEof)?;
                            match &mut target {
                                DecodeTarget::Owned(out) => {
                                    if out_pos == frame_start && !fcs_presized {
                                        let blk_written = decode_owned_block0_scratch(
                                            payload,
                                            state,
                                            &hdr,
                                            dict_content,
                                            out_pos,
                                            opts.max_output_size,
                                        )?;
                                        let next_total = out_pos + blk_written;
                                        if let Some(fcs_end) = frame_fcs_abs
                                            && next_total > fcs_end
                                        {
                                            return Err(Error::Corruption(
                                                "decoded size exceeds Frame_Content_Size",
                                            ));
                                        }
                                        if !bh.last_block
                                            && frame_start == 0
                                            && out.capacity() == 0
                                            && let Some(fcs_end) = frame_fcs_abs
                                            && fcs_end <= ceiling
                                            && (128 * 1024..=32 * 1024 * 1024).contains(&fcs_end)
                                            && blk_written >= 32 * 1024
                                            && fcs_end
                                                <= (src.len() - frame_data_start)
                                                    .saturating_mul(256)
                                        {
                                            out.try_reserve_exact(fcs_end)
                                                .map_err(|_| Error::InputTooLarge)?;
                                            out.extend_from_slice(&state.block_buf[..blk_written]);
                                            fcs_presized = true;
                                        } else if !bh.last_block
                                            && let Some(fcs_end) = frame_fcs_abs
                                            && fcs_end <= ceiling
                                            && fcs_end.saturating_sub(next_total)
                                                <= blk_written.saturating_mul(4).max(
                                                    ((src.len() - end) / 4)
                                                        .saturating_mul(block_max),
                                                )
                                        {
                                            if out.len() > out_pos {
                                                out.truncate(out_pos);
                                            }
                                            reserve_owned_for_need(
                                                out,
                                                fcs_end,
                                                false,
                                                src.len() - end,
                                                block_max,
                                                frame_fcs_abs,
                                                opts.max_output_size,
                                            )?;
                                            out.extend_from_slice(&state.block_buf[..blk_written]);
                                            fcs_presized = true;
                                        } else {
                                            if out.len() > out_pos {
                                                out.truncate(out_pos);
                                            }
                                            reserve_owned_for_need(
                                                out,
                                                next_total,
                                                bh.last_block,
                                                src.len() - end,
                                                block_max,
                                                frame_fcs_abs,
                                                opts.max_output_size,
                                            )?;
                                            out.extend_from_slice(&state.block_buf[..blk_written]);
                                        }
                                        out_pos = next_total;
                                    } else {
                                        let need = out_pos.saturating_add(block_max).min(ceiling);
                                        decode_compressed_block_into_vec(
                                            payload,
                                            state,
                                            &hdr,
                                            dict_content,
                                            frame_start,
                                            out,
                                            &mut out_pos,
                                            output_limit,
                                            frame_fcs_abs,
                                            need,
                                            bh.last_block,
                                            src.len() - end,
                                            opts.max_output_size,
                                            &mut fcs_presized,
                                        )?;
                                    }
                                }
                                DecodeTarget::Borrowed(dst_slice) => {
                                    let full_len = dst_slice.len();
                                    let borrowed_cap =
                                        frame_fcs_abs.map_or(full_len, |f| f.min(full_len));
                                    let strict_no_overshoot = frame_fcs_abs.is_none();
                                    if let Err(err) = decode_compressed_block_into_slice(
                                        payload,
                                        state,
                                        &hdr,
                                        dict_content,
                                        frame_start,
                                        0,
                                        strict_no_overshoot,
                                        &mut dst_slice[..borrowed_cap],
                                        &mut out_pos,
                                        output_limit,
                                    ) {
                                        if let Error::DstTooSmall { needed, .. } = err
                                            && borrowed_cap < full_len
                                            && needed <= full_len
                                        {
                                            return Err(Error::Corruption(
                                                "decoded size exceeds Frame_Content_Size",
                                            ));
                                        }
                                        return Err(err);
                                    }
                                }
                            }
                            pos = end;
                        }
                    }

                    let frame_len = (out_pos - frame_start) as u64;
                    if let Some(fcs) = hdr.frame_content_size
                        && frame_len > fcs
                    {
                        return Err(Error::Corruption("decoded size exceeds Frame_Content_Size"));
                    }

                    if bh.last_block {
                        break;
                    }
                }

                let frame_len = (out_pos - frame_start) as u64;
                if let Some(fcs) = hdr.frame_content_size
                    && frame_len != fcs
                {
                    return Err(Error::Corruption(
                        "decoded size does not match Frame_Content_Size",
                    ));
                }
                if hdr.has_checksum {
                    if src.len() < pos + 4 {
                        return Err(Error::UnexpectedEof);
                    }
                    let expected =
                        u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
                    pos += 4;
                    if opts.verify_checksum {
                        let frame_bytes = &target.as_mut_slice()[frame_start..out_pos];
                        let actual =
                            (crate::xxhash64::xxhash64(frame_bytes, 0) & 0xFFFF_FFFF) as u32;
                        if actual != expected {
                            return Err(Error::ChecksumMismatch { expected, actual });
                        }
                    }
                }
            }
        }
    }

    Ok(out_pos)
}

fn decompress_internal(
    src: &[u8],
    dict: Option<&Dictionary>,
    opts: DecompressOptions,
) -> Result<Vec<u8>, Error> {
    let ceiling = opts.max_output_size.unwrap_or(usize::MAX);
    if src.len() >= 256
        && let Ok(FrameKind::Zstd(hdr)) = parse_frame_header(src)
        && hdr.window_size <= opts.max_window_size
        && let Some(fcs) = hdr.frame_content_size
        && let Ok(fcs_usize) = usize::try_from(fcs)
        && fcs_usize <= ceiling
        && fcs_usize <= src.len().saturating_mul(64)
        && let Some(bh0) = src.get(hdr.header_len..hdr.header_len + 3)
        && ((bh0[0] >> 1) & 3) == 2
        && (fcs_usize > 3_500_000 || src.len() >= 900_000)
    {
        let mut out = vec![0u8; fcs_usize];
        match decompress_into_target(src, dict, opts, DecodeTarget::Borrowed(&mut out)) {
            Ok(out_pos) => {
                out.truncate(out_pos);
                return Ok(out);
            }
            Err(Error::DstTooSmall { .. }) => drop(out),
            Err(e) => return Err(e),
        }
    }
    let mut out = Vec::new();
    let out_pos = decompress_into_target(src, dict, opts, DecodeTarget::Owned(&mut out))?;
    out.truncate(out_pos);
    Ok(out)
}

/// Decompresses one or more concatenated RFC 8878 Zstandard or skippable frames using default
/// limits (128 MiB max window size, 256 MiB max output size, XXH64 checksum verification).
///
/// Intentional strictness choices relative to reference libzstd:
/// - **Window cap (`max_window_size`)**: one-shot helpers default to [`DEFAULT_MAX_WINDOW_SIZE`]
///   (128 MiB); larger windows require [`decompress_with_options`] or [`Decoder`].
/// - **Strict trailing bits**: reverse FSE/Huffman bitstreams must terminate cleanly at the
///   exact bit/byte boundary rather than ignoring trailing slack bits on malformed frames.
///
/// One-shot helpers (`decompress`, `decompress_into`, `decompress_with_*`) retain a single
/// thread-local `FrameState` (`TLS_FRAME_STATE`) per thread to avoid per-frame literal/table
/// buffer reallocations; callers wanting explicit memory bounds or isolation should use [`Decoder`].
pub fn decompress(src: &[u8]) -> Result<Vec<u8>, Error> {
    decompress_internal(src, None, DecompressOptions::default())
}

/// Decompresses `src` while enforcing a strict maximum output byte limit `max_output_size`.
pub fn decompress_with_limit(src: &[u8], max_output_size: usize) -> Result<Vec<u8>, Error> {
    let opts = DecompressOptions {
        max_output_size: Some(max_output_size),
        ..DecompressOptions::default()
    };
    decompress_internal(src, None, opts)
}

/// Decompresses `src` with explicit [`DecompressOptions`].
pub fn decompress_with_options(src: &[u8], opts: DecompressOptions) -> Result<Vec<u8>, Error> {
    decompress_internal(src, None, opts)
}

/// Decompresses `src` directly in place into caller-provided `dst`, returning bytes written.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let opts = DecompressOptions {
        max_output_size: Some(dst.len()),
        ..DecompressOptions::default()
    };
    decompress_into_target(src, None, opts, DecodeTarget::Borrowed(dst))
}

/// Decompresses `src` using a raw-content or RFC 8878 formatted `dict` with default safe limits.
pub fn decompress_with_dict(src: &[u8], dict: &[u8]) -> Result<Vec<u8>, Error> {
    if dict.is_empty() {
        return decompress(src);
    }
    let parsed = Dictionary::parse(dict)?;
    decompress_internal(src, Some(&parsed), DecompressOptions::default())
}

/// Decompresses `src` using `dict` while enforcing `max_output_size`.
pub fn decompress_with_dict_and_limit(
    src: &[u8],
    dict: &[u8],
    max_output_size: usize,
) -> Result<Vec<u8>, Error> {
    let opts = DecompressOptions {
        max_output_size: Some(max_output_size),
        ..DecompressOptions::default()
    };
    if dict.is_empty() {
        return decompress_internal(src, None, opts);
    }
    let parsed = Dictionary::parse(dict)?;
    decompress_internal(src, Some(&parsed), opts)
}

/// Streaming Zstandard decoder implementing [`std::io::Read`].
pub struct Decoder<R: Read> {
    reader: R,
    core: DecoderCore,
}

struct DecoderCore {
    opts: DecompressOptions,
    dict: Option<Dictionary>,
    active_frame: Option<StreamingFrame>,
    block_buf: Vec<u8>,
    out_buf: Vec<u8>,
    out_pos: usize,
    total_decoded_all: u64,
    finished_eof: bool,
    skip_scratch: [u8; 4096],
}

struct StreamingFrame {
    hdr: FrameHeader,
    state: FrameState,
    window: Vec<u8>,
    window_cap: usize,
    total_before_window: u64,
    total_decoded: u64,
    hasher: XxHash64,
    last_block_seen: bool,
}

impl<R: Read> Decoder<R> {
    /// Creates a new streaming Zstandard decoder reading from `reader` with default safe limits
    /// (128 MiB max window size, 256 MiB max output size).
    #[must_use]
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            core: DecoderCore {
                opts: DecompressOptions::default(),
                dict: None,
                active_frame: None,
                block_buf: Vec::new(),
                out_buf: Vec::new(),
                out_pos: 0,
                total_decoded_all: 0,
                finished_eof: false,
                skip_scratch: [0u8; 4096],
            },
        }
    }

    /// Configures a maximum allowed window size on this streaming decoder.
    #[must_use]
    pub fn with_max_window_size(mut self, max_window_size: u64) -> Self {
        self.core.opts.max_window_size = max_window_size;
        self
    }

    /// Configures a maximum allowed total decompressed output size (`None` disables the limit).
    #[must_use]
    pub fn with_max_output_size(mut self, max_output_size: Option<usize>) -> Self {
        self.core.opts.max_output_size = max_output_size;
        self
    }

    /// Attaches a raw-content or formatted RFC 8878 dictionary to this streaming decoder.
    pub fn with_dict(mut self, dict: &[u8]) -> Result<Self, Error> {
        if !dict.is_empty() {
            self.core.dict = Some(Dictionary::parse(dict)?);
        }
        Ok(self)
    }
}

impl DecoderCore {
    fn read_exact_or_eof(reader: &mut dyn Read, buf: &mut [u8]) -> Result<bool, Error> {
        let mut read_total = 0usize;
        while read_total < buf.len() {
            let n = reader.read(&mut buf[read_total..])?;
            if n == 0 {
                if read_total == 0 {
                    return Ok(false);
                }
                return Err(Error::UnexpectedEof);
            }
            read_total += n;
        }
        Ok(true)
    }

    fn read_exact(reader: &mut dyn Read, buf: &mut [u8]) -> Result<(), Error> {
        if !Self::read_exact_or_eof(reader, buf)? {
            return Err(Error::UnexpectedEof);
        }
        Ok(())
    }

    fn start_next_frame(&mut self, reader: &mut dyn Read) -> Result<bool, Error> {
        loop {
            let mut prefix = [0u8; 4];
            if !Self::read_exact_or_eof(reader, &mut prefix)? {
                self.finished_eof = true;
                return Ok(false);
            }

            let magic = u32::from_le_bytes(prefix);
            if (magic & crate::frame::SKIPPABLE_MAGIC_MASK) == crate::frame::SKIPPABLE_MAGIC_START {
                let mut len_bytes = [0u8; 4];
                Self::read_exact(reader, &mut len_bytes)?;
                let skip_len = u64::from(u32::from_le_bytes(len_bytes));
                let mut discarded = 0u64;
                while discarded < skip_len {
                    let chunk = (skip_len - discarded).min(self.skip_scratch.len() as u64) as usize;
                    Self::read_exact(reader, &mut self.skip_scratch[..chunk])?;
                    discarded += chunk as u64;
                }
                continue;
            }

            let mut hdr_buf = [0u8; 18];
            hdr_buf[..4].copy_from_slice(&prefix);
            Self::read_exact(reader, &mut hdr_buf[4..5])?;
            if magic != crate::frame::ZSTD_MAGIC {
                return Err(parse_frame_header(&hdr_buf[..5]).unwrap_err());
            }
            let fhd = hdr_buf[4];
            // Only bit 3 (Reserved_bit) must be 0 per RFC 8878 §3.1.1.1.1.3; ignore bit 4 (Unused_bit).
            if (fhd & 0x08) != 0 {
                return Err(Error::ReservedBitSet);
            }
            let fcs_flag = fhd >> 6;
            let single_segment = ((fhd >> 5) & 1) != 0;
            let dict_id_flag = fhd & 0x03;
            let extra = usize::from(!single_segment)
                + match dict_id_flag {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => 4,
                }
                + match fcs_flag {
                    0 => usize::from(single_segment),
                    1 => 2,
                    2 => 4,
                    _ => 8,
                };
            Self::read_exact(reader, &mut hdr_buf[5..5 + extra])?;

            let hdr = parse_zstd_frame_header(&hdr_buf[..5 + extra])?;
            if hdr.window_size > self.opts.max_window_size {
                return Err(Error::WindowTooLarge {
                    window_size: hdr.window_size,
                    max_window_size: self.opts.max_window_size,
                });
            }
            if let (Some(fcs), Some(limit)) = (hdr.frame_content_size, self.opts.max_output_size) {
                let total_expected = self.total_decoded_all.saturating_add(fcs);
                if total_expected > limit as u64 {
                    return Err(Error::OutputLimitExceeded {
                        size: total_expected,
                        limit,
                    });
                }
            }
            let mut state = FrameState::empty();
            state.reset(self.dict.as_ref(), hdr.dict_id)?;
            let window_cap = hdr
                .window_size
                .max(BLOCK_SIZE_MAX as u64)
                .min(self.opts.max_window_size) as usize;

            self.active_frame = Some(StreamingFrame {
                hdr,
                state,
                window: Vec::with_capacity(window_cap.min(64 * 1024)),
                window_cap,
                total_before_window: 0,
                total_decoded: 0,
                hasher: XxHash64::new(0),
                last_block_seen: false,
            });
            return Ok(true);
        }
    }

    fn decode_next_block(&mut self, reader: &mut dyn Read) -> Result<bool, Error> {
        loop {
            if self.active_frame.is_none() && !self.start_next_frame(reader)? {
                return Ok(false);
            }
            let frame = self.active_frame.as_mut().expect("active frame present");
            if frame.last_block_seen {
                if frame.hdr.has_checksum {
                    let mut csum = [0u8; 4];
                    Self::read_exact(reader, &mut csum)?;
                    let expected = u32::from_le_bytes(csum);
                    let actual = frame.hasher.digest32();
                    if self.opts.verify_checksum && actual != expected {
                        return Err(Error::ChecksumMismatch { expected, actual });
                    }
                }
                if let Some(fcs) = frame.hdr.frame_content_size
                    && frame.total_decoded != fcs
                {
                    return Err(Error::Corruption(
                        "decoded size does not match Frame_Content_Size",
                    ));
                }
                self.active_frame = None;
                continue;
            }

            let mut bh_bytes = [0u8; 3];
            Self::read_exact(reader, &mut bh_bytes)?;
            let bh = parse_block_header(&bh_bytes)?;
            let block_max = frame.hdr.block_size_max();
            if bh.block_size > block_max {
                return Err(Error::Corruption("block size exceeds frame block_size_max"));
            }

            if matches!(bh.block_type, BlockType::Raw | BlockType::Rle)
                && let Some(limit) = self.opts.max_output_size
            {
                let potential = self.total_decoded_all.saturating_add(bh.block_size as u64);
                if potential > limit as u64 {
                    return Err(Error::OutputLimitExceeded {
                        size: potential,
                        limit,
                    });
                }
            }

            let comp_limit = self.opts.max_output_size.map(|limit| {
                let rem = (limit as u64).saturating_sub(self.total_decoded_all);
                let rem_usize = usize::try_from(rem).unwrap_or(usize::MAX);
                OutputLimit::MaxOutput(frame.window.len().saturating_add(rem_usize))
            });

            let out_start = frame.window.len();
            let mut end_pos = out_start;
            match bh.block_type {
                BlockType::Raw => {
                    frame.window.resize(out_start + bh.block_size, 0);
                    Self::read_exact(
                        reader,
                        &mut frame.window[out_start..out_start + bh.block_size],
                    )?;
                    end_pos = out_start + bh.block_size;
                }
                BlockType::Rle => {
                    let mut b = [0u8; 1];
                    Self::read_exact(reader, &mut b)?;
                    frame.window.resize(out_start + bh.block_size, b[0]);
                    end_pos = out_start + bh.block_size;
                }
                BlockType::Compressed => {
                    if bh.block_size == 0 {
                        return Err(Error::Corruption("empty compressed block payload"));
                    }
                    self.block_buf.resize(bh.block_size, 0);
                    Self::read_exact(reader, &mut self.block_buf)?;
                    let dict_content = self.dict.as_ref().map_or(&[][..], Dictionary::content);
                    frame.window.resize(out_start + block_max, 0);
                    decode_compressed_block_into_slice(
                        &self.block_buf,
                        &mut frame.state,
                        &frame.hdr,
                        dict_content,
                        0,
                        frame.total_before_window,
                        false,
                        &mut frame.window,
                        &mut end_pos,
                        comp_limit.unwrap_or(OutputLimit::None),
                    )?;
                    frame.window.truncate(end_pos);
                }
            }

            let produced = &frame.window[out_start..end_pos];
            frame.total_decoded += produced.len() as u64;
            self.total_decoded_all += produced.len() as u64;
            if let Some(fcs) = frame.hdr.frame_content_size
                && frame.total_decoded > fcs
            {
                return Err(Error::Corruption("decoded size exceeds Frame_Content_Size"));
            }
            if frame.hdr.has_checksum {
                frame.hasher.update(produced);
            }
            self.out_buf.clear();
            self.out_buf.extend_from_slice(produced);
            self.out_pos = 0;

            if frame.window.len() > frame.window_cap {
                let drop_len = frame.window.len() - frame.window_cap;
                frame.window.drain(..drop_len);
                frame.total_before_window += drop_len as u64;
            }
            frame.last_block_seen = bh.last_block;

            if !self.out_buf.is_empty() {
                return Ok(true);
            }
        }
    }

    fn read(&mut self, reader: &mut dyn Read, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.out_pos >= self.out_buf.len() {
            if self.finished_eof {
                return Ok(0);
            }
            if !self.decode_next_block(reader)? {
                return Ok(0);
            }
        }
        let avail = self.out_buf.len() - self.out_pos;
        let copy_len = avail.min(buf.len());
        buf[..copy_len].copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + copy_len]);
        self.out_pos += copy_len;
        Ok(copy_len)
    }
}

impl<R: Read> Read for Decoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.core.read(&mut self.reader, buf)
    }
}

#[cfg(test)]
mod r3_coverage_tests {
    use super::*;

    fn zstd_hdr_single(fcs: u64, checksum: bool) -> Vec<u8> {
        let fhd = 0x20u8 | (3u8 << 6) | if checksum { 0x04 } else { 0 };
        let mut out = Vec::with_capacity(13);
        out.extend_from_slice(&crate::frame::ZSTD_MAGIC.to_le_bytes());
        out.push(fhd);
        out.extend_from_slice(&fcs.to_le_bytes());
        out
    }

    fn push_block_hdr(out: &mut Vec<u8>, last: bool, btype: u32, size: usize) {
        let v = ((size as u32) << 3) | (btype << 1) | u32::from(last);
        out.extend_from_slice(&v.to_le_bytes()[..3]);
    }

    #[test]
    fn frame_and_decompress_edge_paths() {
        // 1. frame.rs coverage: invalid skippable magic_low, header-only EOF, reserved block, RLE EOF, truncated checksum.
        assert!(crate::frame::write_skippable_frame(&mut Vec::new(), 16, &[1, 2]).is_err());

        let msg: Vec<u8> = (0..1920usize)
            .map(|i| ((i % 7) + (i / 64 % 3)) as u8)
            .collect();
        let comp_msg = crate::compress(&msg, 3).unwrap();
        let fhd = comp_msg[4];
        let single = ((fhd >> 5) & 1) != 0;
        let fh_len = 5
            + usize::from(!single)
            + match fhd & 3 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 4,
            }
            + match fhd >> 6 {
                0 => usize::from(single),
                1 => 2,
                2 => 4,
                _ => 8,
            };
        assert!(crate::frame::find_frame_compressed_size(&comp_msg[..fh_len]).is_err());

        let mut f_res = zstd_hdr_single(16, false);
        push_block_hdr(&mut f_res, true, 3, 0);
        assert!(crate::frame::find_frame_compressed_size(&f_res).is_err());

        let mut f_rle_eof = zstd_hdr_single(16, false);
        push_block_hdr(&mut f_rle_eof, true, 1, 16);
        assert!(crate::frame::find_frame_compressed_size(&f_rle_eof).is_err());

        let mut f_ck_trunc = comp_msg.clone();
        f_ck_trunc[4] |= 0x04;
        assert!(crate::frame::find_frame_compressed_size(&f_ck_trunc).is_err());

        // 2. decompress_into with checksum (DecodeTarget::Borrowed::as_mut_slice) + DecompressOptions::unlimited().
        let mut comp_ck = comp_msg.clone();
        comp_ck[4] |= 0x04;
        let csum = crate::xxhash64(&msg, 0) as u32;
        comp_ck.extend_from_slice(&csum.to_le_bytes());
        let mut dst_ck = vec![0u8; msg.len() + 16];
        let n_ck = decompress_into(&comp_ck, &mut dst_ck).unwrap();
        assert_eq!(&dst_ck[..n_ck], &msg[..]);
        assert_eq!(
            decompress_with_options(&comp_ck, DecompressOptions::unlimited()).unwrap(),
            msg
        );

        // 3. Block 0 Raw + Block 1 Compressed with FCS -> hits decode_compressed_block_into_vec late fcs reserve & max_output.
        let prefix = vec![b'P'; 128];
        let mut two_blk = zstd_hdr_single((prefix.len() + msg.len()) as u64, false);
        push_block_hdr(&mut two_blk, false, 0, prefix.len());
        two_blk.extend_from_slice(&prefix);
        two_blk.extend_from_slice(&comp_msg[fh_len..]);
        let dec2 = decompress(&two_blk).unwrap();
        assert_eq!(&dec2[..128], &prefix[..]);
        assert_eq!(&dec2[128..], &msg[..]);
        let opts_lim = DecompressOptions {
            max_output_size: Some(1500),
            ..DecompressOptions::default()
        };
        assert!(decompress_with_options(&two_blk, opts_lim).is_err());

        // 4. Valid FCS > 3_500_000 (decompress tries Borrowed/decompress_into path) + lying FCS > 3_500_000 DstTooSmall fallback.
        let mut big_rle = zstd_hdr_single(3_600_000, false);
        for blk_i in 0..36usize {
            push_block_hdr(&mut big_rle, blk_i == 35, 1, 100_000);
            big_rle.push(b'Z');
        }
        let dec_big = decompress(&big_rle).unwrap();
        assert_eq!(dec_big.len(), 3_600_000);

        let mut lying_big = zstd_hdr_single(3_600_000, false);
        for blk_i in 0..37usize {
            push_block_hdr(&mut lying_big, blk_i == 36, 1, 100_000);
            lying_big.push(b'Z');
        }
        assert!(decompress(&lying_big).is_err());

        // 5. decompress_into error paths: Raw/RLE dst too small, empty compressed payload, oversized block, block > fcs when dst > fcs.
        let mut raw_32 = zstd_hdr_single(32, false);
        push_block_hdr(&mut raw_32, true, 0, 32);
        raw_32.extend_from_slice(&[b'R'; 32]);
        assert!(decompress_into(&raw_32, &mut [0u8; 16]).is_err());

        let mut rle_32 = zstd_hdr_single(32, false);
        push_block_hdr(&mut rle_32, true, 1, 32);
        rle_32.push(b'R');
        assert!(decompress_into(&rle_32, &mut [0u8; 16]).is_err());

        let mut empty_cmp = zstd_hdr_single(0, false);
        push_block_hdr(&mut empty_cmp, true, 2, 0);
        assert!(decompress_into(&empty_cmp, &mut [0u8; 32]).is_err());

        let mut over_blk = zstd_hdr_single(100, false);
        push_block_hdr(&mut over_blk, true, 2, 140_000);
        assert!(decompress_into(&over_blk, &mut [0u8; 256]).is_err());

        let mut fcs_small = zstd_hdr_single(10, false);
        fcs_small.extend_from_slice(&comp_msg[fh_len..]);
        let mut big_dst = vec![0u8; msg.len() + 64];
        assert!(decompress_into(&fcs_small, &mut big_dst).is_err());

        // Trigger block 1 exceeding fcs in decompress_into when dst > fcs (two blocks, fcs < sum).
        let mut two_over_fcs = zstd_hdr_single((prefix.len() + msg.len() - 10) as u64, false);
        push_block_hdr(&mut two_over_fcs, false, 0, prefix.len());
        two_over_fcs.extend_from_slice(&prefix);
        two_over_fcs.extend_from_slice(&comp_msg[fh_len..]);
        assert!(decompress_into(&two_over_fcs, &mut big_dst).is_err());
    }
}
