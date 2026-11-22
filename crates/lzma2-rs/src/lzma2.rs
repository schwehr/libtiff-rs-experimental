// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Streaming and one-shot LZMA2 chunk encoder and decoder.

use crate::error::{LzmaError, Result, StepResult, StreamAction, StreamStatus};
use crate::lzma::{DICT_SIZE_MIN, Lzma1DecoderCore, Lzma1EncoderCore, LzmaOptions, LzmaProperties};

/// Default dictionary memory safety limit (`256 MiB`) for LZMA2 decoding.
pub const DEFAULT_MAX_DICT_SIZE: u32 = 256 * 1024 * 1024;
/// Default output size safety cap (`256 MiB`) for LZMA2 / XZ decoding.
pub const DEFAULT_MAX_OUTPUT_SIZE: usize = 256 * 1024 * 1024;

const MAX_CHUNK_UNCOMP: usize = 2 * 1024 * 1024;
const MAX_UNCOMP_CHUNK_SIZE: usize = 65536;
const CHUNK_ACCUM_THRESHOLD: usize = 65_536 + 4096;
const SYMBOL_LOOKAHEAD: usize = 64;

/// Safety configuration options for [`Lzma2Decoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lzma2DecodeOptions {
    /// Maximum dictionary size in bytes allowed for allocation (`default = 256 MiB`).
    pub max_dict_size: u32,
    /// Optional cap on total decompressed output bytes (`default = Some(256 MiB)`).
    pub max_output_size: Option<usize>,
}

impl Default for Lzma2DecodeOptions {
    fn default() -> Self {
        Self {
            max_dict_size: DEFAULT_MAX_DICT_SIZE,
            max_output_size: Some(DEFAULT_MAX_OUTPUT_SIZE),
        }
    }
}

impl Lzma2DecodeOptions {
    /// Construct decode options with no dictionary or output size caps.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_dict_size: u32::MAX,
            max_output_size: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecState {
    Control,
    UncompHeader {
        reset_dict: bool,
        have: usize,
        buf: [u8; 2],
    },
    UncompData {
        remaining: usize,
    },
    LzmaHeader {
        ctrl: u8,
        need_prop: bool,
        have: usize,
        buf: [u8; 5],
    },
    LzmaInit {
        uncomp_rem: usize,
        comp_rem: usize,
        have: usize,
        buf: [u8; 5],
    },
    LzmaData {
        uncomp_rem: usize,
        comp_rem: usize,
    },
    Finished,
    Failed,
}

/// Streaming LZMA2 decoder supporting arbitrary 1-byte..4K chunk boundaries.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Lzma2Decoder {
    core: Lzma1DecoderCore,
    dict_size: u32,
    options: Lzma2DecodeOptions,
    state: DecState,
    need_dict_reset: bool,
    need_state_reset: bool,
    need_props: bool,
    skip_dict_history: bool,
    rc_buf: [u8; SYMBOL_LOOKAHEAD],
    rc_buf_len: usize,
    total_out: usize,
}

impl Lzma2Decoder {
    /// Create a new LZMA2 decoder with `dict_size` and [`Lzma2DecodeOptions::default()`].
    pub fn new(dict_size: u32) -> Result<Self> {
        Self::with_options(dict_size, Lzma2DecodeOptions::default())
    }

    /// Create a new LZMA2 decoder enforcing dictionary and output size caps from `options`.
    pub fn with_options(dict_size: u32, options: Lzma2DecodeOptions) -> Result<Self> {
        if dict_size < DICT_SIZE_MIN {
            return Err(LzmaError::InvalidOptions(
                "LZMA2 dict_size must be at least 4096 bytes",
            ));
        }
        if dict_size > options.max_dict_size {
            return Err(LzmaError::DictLimitExceeded {
                requested: dict_size,
                max: options.max_dict_size,
            });
        }
        Ok(Self {
            core: Lzma1DecoderCore::new(dict_size),
            dict_size,
            options,
            state: DecState::Control,
            need_dict_reset: true,
            need_state_reset: true,
            need_props: true,
            skip_dict_history: false,
            rc_buf: [0u8; SYMBOL_LOOKAHEAD],
            rc_buf_len: 0,
            total_out: 0,
        })
    }

    /// Create a new LZMA2 decoder decoding directly into a contiguous output buffer.
    pub(crate) fn with_direct_options(
        dict_size: u32,
        init_cap: usize,
        prezero: bool,
        options: Lzma2DecodeOptions,
    ) -> Result<Self> {
        if dict_size < DICT_SIZE_MIN {
            return Err(LzmaError::InvalidOptions(
                "LZMA2 dict_size must be at least 4096 bytes",
            ));
        }
        if dict_size > options.max_dict_size {
            return Err(LzmaError::DictLimitExceeded {
                requested: dict_size,
                max: options.max_dict_size,
            });
        }
        Ok(Self {
            core: Lzma1DecoderCore::with_direct_dict(
                dict_size,
                init_cap,
                options.max_output_size.unwrap_or(usize::MAX),
                prezero,
            ),
            dict_size,
            options,
            state: DecState::Control,
            need_dict_reset: true,
            need_state_reset: true,
            need_props: true,
            skip_dict_history: false,
            rc_buf: [0u8; SYMBOL_LOOKAHEAD],
            rc_buf_len: 0,
            total_out: 0,
        })
    }

    pub(crate) fn reconfigure_direct(
        &mut self,
        dict_size: u32,
        init_cap: usize,
        prezero: bool,
        options: Lzma2DecodeOptions,
    ) -> Result<()> {
        if dict_size < DICT_SIZE_MIN {
            return Err(LzmaError::InvalidOptions(
                "LZMA2 dict_size must be at least 4096 bytes",
            ));
        }
        if dict_size > options.max_dict_size {
            return Err(LzmaError::DictLimitExceeded {
                requested: dict_size,
                max: options.max_dict_size,
            });
        }
        self.dict_size = dict_size;
        self.options = options;
        self.state = DecState::Control;
        self.need_dict_reset = true;
        self.need_state_reset = true;
        self.need_props = true;
        self.skip_dict_history = false;
        self.rc_buf_len = 0;
        self.total_out = 0;
        self.core.reconfigure_direct(
            dict_size,
            init_cap,
            options.max_output_size.unwrap_or(usize::MAX),
            prezero,
        );
        Ok(())
    }

    pub(crate) fn take_direct_output(&mut self) -> Vec<u8> {
        let mut out = core::mem::take(&mut self.core.dict.buf);
        out.truncate(self.core.dict.pos);
        out
    }

    pub(crate) fn decode_direct_slice(&mut self, input: &[u8]) -> Result<usize> {
        let mut in_pos = 0usize;
        loop {
            if in_pos >= input.len() {
                return Err(LzmaError::UnexpectedEof);
            }
            let ctrl = input[in_pos];
            in_pos += 1;
            if ctrl == 0x00 {
                self.state = DecState::Finished;
                return Ok(in_pos);
            } else if ctrl == 0x01 || ctrl == 0x02 {
                let reset_dict = ctrl == 0x01;
                if !reset_dict && self.need_dict_reset {
                    return Err(LzmaError::CorruptData(
                        "LZMA2 uncompressed no-reset chunk before dictionary reset",
                    ));
                }
                if input.len() - in_pos < 2 {
                    return Err(LzmaError::UnexpectedEof);
                }
                let uncomp_len =
                    usize::from(u16::from_be_bytes([input[in_pos], input[in_pos + 1]])) + 1;
                in_pos += 2;
                self.check_output_limit(uncomp_len)?;
                if reset_dict {
                    self.core.reset_dict();
                    self.need_dict_reset = false;
                    self.need_state_reset = true;
                }
                if input.len() - in_pos < uncomp_len {
                    return Err(LzmaError::UnexpectedEof);
                }
                self.core
                    .dict
                    .put_uncompressed(&input[in_pos..in_pos + uncomp_len]);
                in_pos += uncomp_len;
                self.total_out += uncomp_len;
            } else if ctrl < 0x80 {
                return Err(LzmaError::CorruptData("invalid LZMA2 chunk control byte"));
            } else {
                let mode = (ctrl >> 5) & 0x03;
                let need_prop = mode >= 2;
                if mode == 2 && self.need_dict_reset {
                    return Err(LzmaError::CorruptData(
                        "LZMA2 chunk requires dictionary reset first",
                    ));
                } else if mode <= 1 {
                    if self.need_dict_reset || self.need_props {
                        return Err(LzmaError::CorruptData(
                            "LZMA2 chunk missing initial dictionary/properties",
                        ));
                    }
                    if mode == 0 && self.need_state_reset {
                        return Err(LzmaError::CorruptData(
                            "LZMA2 chunk missing required state reset",
                        ));
                    }
                }
                let hdr_len = if need_prop { 5 } else { 4 };
                if input.len() - in_pos < hdr_len {
                    return Err(LzmaError::UnexpectedEof);
                }
                let uncomp_len = ((usize::from(ctrl & 0x1F)) << 16)
                    + usize::from(u16::from_be_bytes([input[in_pos], input[in_pos + 1]]))
                    + 1;
                let comp_len =
                    usize::from(u16::from_be_bytes([input[in_pos + 2], input[in_pos + 3]])) + 1;
                if comp_len < 5 {
                    return Err(LzmaError::CorruptData(
                        "LZMA2 compressed chunk smaller than 5-byte range prefix",
                    ));
                }
                self.check_output_limit(uncomp_len)?;
                let new_props = if need_prop {
                    Some(LzmaProperties::decode_lzma2(input[in_pos + 4])?)
                } else {
                    None
                };
                in_pos += hdr_len;
                if mode == 3 {
                    self.core.reset_dict();
                    self.need_dict_reset = false;
                }
                self.core.dict.ensure_chunk_cap(uncomp_len);
                if mode >= 1 {
                    self.core.reset_state(new_props);
                    self.need_state_reset = false;
                    if need_prop {
                        self.need_props = false;
                    }
                }
                if input.len() - in_pos < 5 {
                    return Err(LzmaError::UnexpectedEof);
                }
                let rc_init = [
                    input[in_pos],
                    input[in_pos + 1],
                    input[in_pos + 2],
                    input[in_pos + 3],
                    input[in_pos + 4],
                ];
                self.core.rc.init_from_bytes(rc_init)?;
                in_pos += 5;
                let mut comp_rem = comp_len - 5;
                let mut uncomp_rem = uncomp_len;

                if self.core.dict.total_pos() == 0
                    && uncomp_rem > 0
                    && comp_rem > 0
                    && in_pos < input.len()
                {
                    let avail_in = (input.len() - in_pos).min(comp_rem);
                    let mut rc_pos = 0usize;
                    match self.core.decode_symbol(
                        &input[in_pos..in_pos + avail_in],
                        &mut rc_pos,
                        uncomp_rem,
                    ) {
                        Ok(sym_len) => {
                            in_pos += rc_pos;
                            comp_rem -= rc_pos;
                            uncomp_rem -= sym_len;
                            self.total_out += sym_len;
                        }
                        Err(e) => {
                            if input.len() - in_pos < comp_rem {
                                return Err(LzmaError::UnexpectedEof);
                            }
                            return Err(e);
                        }
                    }
                }

                while uncomp_rem >= 273
                    && self.core.dict.total_pos() > 0
                    && (input.len() - in_pos).min(comp_rem) > 64
                {
                    let avail_in = (input.len() - in_pos).min(comp_rem);
                    let (used, prod) = self.core.decode_fast(
                        &input[in_pos..in_pos + avail_in],
                        uncomp_rem,
                        uncomp_rem,
                    )?;
                    if used == 0 && prod == 0 {
                        break;
                    }
                    in_pos += used;
                    comp_rem -= used;
                    uncomp_rem -= prod;
                    self.total_out += prod;
                }

                while uncomp_rem > 0 {
                    let avail_in = (input.len() - in_pos).min(comp_rem);
                    if avail_in == 0 && comp_rem > 0 {
                        return Err(LzmaError::UnexpectedEof);
                    }
                    let mut rc_pos = 0usize;
                    match self.core.decode_symbol(
                        &input[in_pos..in_pos + avail_in],
                        &mut rc_pos,
                        uncomp_rem,
                    ) {
                        Ok(sym_len) => {
                            in_pos += rc_pos;
                            comp_rem -= rc_pos;
                            uncomp_rem -= sym_len;
                            self.total_out += sym_len;
                        }
                        Err(e) => {
                            if input.len() - in_pos < comp_rem {
                                return Err(LzmaError::UnexpectedEof);
                            }
                            return Err(e);
                        }
                    }
                }

                if comp_rem != 0 || !self.core.rc.is_finished() {
                    return Err(LzmaError::CorruptData(
                        "LZMA2 compressed chunk range coder mismatch at end of chunk",
                    ));
                }
            }
        }
    }

    /// Return the configured dictionary size in bytes.
    #[must_use]
    pub const fn dict_size(&self) -> u32 {
        self.dict_size
    }

    fn check_output_limit(&self, add: usize) -> Result<()> {
        if let Some(max) = self.options.max_output_size
            && self.total_out.saturating_add(add) > max
        {
            return Err(LzmaError::OutputLimitExceeded { max });
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn try_drain_pending_fast(&mut self, output: &mut [u8]) -> Option<StepResult> {
        if self.state != DecState::Failed && !output.is_empty() {
            let pend = self.core.dict.pending_emit();
            if pend > output.len() || (pend == output.len() && self.state != DecState::Finished) {
                let n = self.core.dict.emit_pending(output);
                return Some(StepResult {
                    consumed: 0,
                    produced: n,
                    status: StreamStatus::Continue,
                });
            }
        }
        None
    }

    fn flush_direct_history(
        &mut self,
        output: &[u8],
        out_pos: usize,
        direct_hist_start: &mut Option<usize>,
    ) {
        if let Some(base) = direct_hist_start.take() {
            self.core
                .dict
                .load_history(&output[base..out_pos], self.core.dict.total_pos());
        }
    }

    #[cold]
    #[inline(never)]
    fn fail_err(&mut self, e: LzmaError) -> LzmaError {
        self.state = DecState::Failed;
        self.core.dict.clear_pending_emit();
        e
    }

    fn uncomp_history_unused_ahead(ahead: &[u8]) -> bool {
        let mut p = 0usize;
        for _ in 0..256 {
            let Some(&ctrl) = ahead.get(p) else {
                return false;
            };
            if ctrl == 0x00 || ctrl == 0x01 || ctrl >= 0xE0 {
                return true;
            }
            if ctrl != 0x02 || p + 3 > ahead.len() {
                return false;
            }
            let chunk_len = usize::from(u16::from_be_bytes([ahead[p + 1], ahead[p + 2]])) + 1;
            let next_p = p + 3 + chunk_len;
            if next_p > ahead.len() {
                return false;
            }
            p = next_p;
        }
        false
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn try_decompress_uncomp_fast(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Option<StepResult> {
        if self.core.dict.pending_emit() == 0
            && (output.len() < 8192 || self.core.dict.total_pos() > 0)
            && self.check_output_limit(output.len()).is_ok()
            && let DecState::UncompData { remaining } = &mut self.state
            && *remaining > output.len()
            && input.len() >= output.len()
        {
            let take = output.len();
            let slice = &input[..take];
            output.copy_from_slice(slice);
            if self.skip_dict_history {
                self.core.dict.advance_total_pos(take);
            } else if !self.core.dict.put_uncompressed_nowrap(slice) {
                self.core.dict.put_uncompressed(slice);
            }
            self.total_out += take;
            *remaining -= take;
            return Some(StepResult {
                consumed: take,
                produced: take,
                status: StreamStatus::Continue,
            });
        }
        None
    }

    /// Incrementally decode compressed `input` into `output`.
    #[inline]
    pub fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
    ) -> Result<StepResult> {
        if self.state == DecState::Failed {
            self.core.dict.clear_pending_emit();
            return Err(LzmaError::CorruptData("LZMA2 decoder is in failed state"));
        }
        if !output.is_empty() {
            if self.core.dict.pending_emit() >= output.len() {
                let n = self.core.dict.emit_pending(output);
                return Ok(StepResult {
                    consumed: 0,
                    produced: n,
                    status: StreamStatus::Continue,
                });
            }
            if let Some(step) = self.try_decompress_uncomp_fast(input, output) {
                return Ok(step);
            }
        }
        match self.decompress_inner(input, output, action) {
            Ok(step) => Ok(step),
            Err(e) => Err(self.fail_err(e)),
        }
    }

    #[inline(never)]
    fn decompress_inner(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
    ) -> Result<StepResult> {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut direct_hist_start: Option<usize> = if self.core.dict.total_pos() == 0
            && self.core.dict.pending_emit() == 0
            && self.rc_buf_len == 0
            && output.len() >= 8192
        {
            Some(0)
        } else {
            None
        };

        macro_rules! ret_continue {
            () => {{
                self.flush_direct_history(output, out_pos, &mut direct_hist_start);
                return Ok(StepResult {
                    consumed: in_pos,
                    produced: out_pos,
                    status: StreamStatus::Continue,
                });
            }};
        }

        loop {
            // Drain any pending decoded bytes from the dictionary ring buffer first.
            if self.core.dict.pending_emit() > 0 {
                let n = self.core.dict.emit_pending(&mut output[out_pos..]);
                out_pos += n;
                if self.core.dict.pending_emit() > 0 {
                    ret_continue!();
                }
            }

            if let DecState::UncompData { remaining } = &mut self.state {
                let avail_in = input.len() - in_pos;
                let avail_out = output.len() - out_pos;
                let take = (*remaining).min(avail_in).min(avail_out);
                if take > 0 {
                    let slice = &input[in_pos..in_pos + take];
                    output[out_pos..out_pos + take].copy_from_slice(slice);
                    if direct_hist_start.is_some() || self.skip_dict_history {
                        self.core.dict.advance_total_pos(take);
                    } else if !self.core.dict.put_uncompressed_nowrap(slice) {
                        self.core.dict.put_uncompressed(slice);
                    }
                    in_pos += take;
                    out_pos += take;
                    self.total_out += take;
                    *remaining -= take;
                }
                if *remaining == 0 {
                    self.state = DecState::Control;
                    continue;
                }
                if action == StreamAction::Finish && in_pos >= input.len() && out_pos < output.len()
                {
                    return Err(LzmaError::UnexpectedEof);
                }
                ret_continue!();
            }

            let state = core::mem::replace(&mut self.state, DecState::Failed);
            match state {
                DecState::Failed => unreachable!("failed state rejected at entry"),
                DecState::Finished => {
                    self.state = DecState::Finished;
                    return Ok(StepResult {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::StreamEnd,
                    });
                }
                DecState::Control => {
                    if in_pos >= input.len() {
                        if action == StreamAction::Finish {
                            self.state = DecState::Failed;
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = DecState::Control;
                        ret_continue!();
                    }
                    let ctrl = input[in_pos];
                    in_pos += 1;
                    if ctrl == 0x00 {
                        self.skip_dict_history = false;
                        self.state = DecState::Finished;
                    } else if ctrl == 0x01 || ctrl == 0x02 {
                        let reset_dict = ctrl == 0x01;
                        if !reset_dict && self.need_dict_reset {
                            return Err(LzmaError::CorruptData(
                                "LZMA2 uncompressed no-reset chunk before dictionary reset",
                            ));
                        }
                        self.state = DecState::UncompHeader {
                            reset_dict,
                            have: 0,
                            buf: [0; 2],
                        };
                    } else if ctrl < 0x80 {
                        return Err(LzmaError::CorruptData("invalid LZMA2 chunk control byte"));
                    } else {
                        self.skip_dict_history = false;
                        let mode = (ctrl >> 5) & 0x03;
                        if mode == 2 && self.need_dict_reset {
                            return Err(LzmaError::CorruptData(
                                "LZMA2 chunk requires dictionary reset first",
                            ));
                        } else if mode <= 1 {
                            if self.need_dict_reset || self.need_props {
                                return Err(LzmaError::CorruptData(
                                    "LZMA2 chunk missing initial dictionary/properties",
                                ));
                            }
                            if mode == 0 && self.need_state_reset {
                                return Err(LzmaError::CorruptData(
                                    "LZMA2 chunk missing required state reset",
                                ));
                            }
                        }
                        self.state = DecState::LzmaHeader {
                            ctrl,
                            need_prop: mode >= 2,
                            have: 0,
                            buf: [0; 5],
                        };
                    }
                }
                DecState::UncompHeader {
                    reset_dict,
                    mut have,
                    mut buf,
                } => {
                    let need = 2 - have;
                    let avail = input.len() - in_pos;
                    let take = need.min(avail);
                    buf[have..have + take].copy_from_slice(&input[in_pos..in_pos + take]);
                    in_pos += take;
                    have += take;
                    if have < 2 {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = DecState::UncompHeader {
                            reset_dict,
                            have,
                            buf,
                        };
                        ret_continue!();
                    }
                    let uncomp_len = usize::from(u16::from_be_bytes(buf)) + 1;
                    self.check_output_limit(uncomp_len)?;
                    if reset_dict {
                        self.core.reset_dict();
                        self.need_dict_reset = false;
                        self.need_state_reset = true;
                        self.skip_dict_history = false;
                        direct_hist_start = if output.len() - out_pos >= 8192 {
                            Some(out_pos)
                        } else {
                            None
                        };
                    }
                    if direct_hist_start.is_none()
                        && !self.skip_dict_history
                        && input.len() - in_pos >= uncomp_len
                        && Self::uncomp_history_unused_ahead(&input[in_pos + uncomp_len..])
                    {
                        self.skip_dict_history = true;
                    }
                    if direct_hist_start.is_none() && !self.skip_dict_history {
                        self.core.dict.reserve_chunk_cap(uncomp_len);
                    }
                    self.state = DecState::UncompData {
                        remaining: uncomp_len,
                    };
                }
                DecState::UncompData { .. } => unreachable!("handled above"),
                DecState::LzmaHeader {
                    ctrl,
                    need_prop,
                    mut have,
                    mut buf,
                } => {
                    let hdr_len = if need_prop { 5 } else { 4 };
                    let take = (hdr_len - have).min(input.len() - in_pos);
                    buf[have..have + take].copy_from_slice(&input[in_pos..in_pos + take]);
                    in_pos += take;
                    have += take;
                    if have < hdr_len {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = DecState::LzmaHeader {
                            ctrl,
                            need_prop,
                            have,
                            buf,
                        };
                        ret_continue!();
                    }
                    let uncomp_len = ((usize::from(ctrl & 0x1F)) << 16)
                        + usize::from(u16::from_be_bytes([buf[0], buf[1]]))
                        + 1;
                    let comp_len = usize::from(u16::from_be_bytes([buf[2], buf[3]])) + 1;
                    if comp_len < 5 {
                        return Err(LzmaError::CorruptData(
                            "LZMA2 compressed chunk smaller than 5-byte range prefix",
                        ));
                    }
                    self.check_output_limit(uncomp_len)?;

                    let new_props = if need_prop {
                        Some(LzmaProperties::decode_lzma2(buf[4])?)
                    } else {
                        None
                    };
                    let mode = (ctrl >> 5) & 0x03;
                    if mode == 3 {
                        self.core.reset_dict();
                        self.need_dict_reset = false;
                        direct_hist_start = if output.len() - out_pos >= 8192 {
                            Some(out_pos)
                        } else {
                            None
                        };
                    }
                    if mode >= 1 {
                        self.core.reset_state(new_props);
                        self.need_state_reset = false;
                        if need_prop {
                            self.need_props = false;
                        }
                    }
                    if direct_hist_start.is_some() && !self.core.is_default_props() {
                        self.flush_direct_history(output, out_pos, &mut direct_hist_start);
                    }
                    if direct_hist_start.is_none() {
                        self.core.dict.ensure_chunk_cap(uncomp_len);
                    }
                    self.rc_buf_len = 0;
                    self.state = DecState::LzmaInit {
                        uncomp_rem: uncomp_len,
                        comp_rem: comp_len,
                        have: 0,
                        buf: [0; 5],
                    };
                }
                DecState::LzmaInit {
                    uncomp_rem,
                    comp_rem,
                    mut have,
                    mut buf,
                } => {
                    let take = (5 - have).min(input.len() - in_pos);
                    buf[have..have + take].copy_from_slice(&input[in_pos..in_pos + take]);
                    in_pos += take;
                    have += take;
                    if have < 5 {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = DecState::LzmaInit {
                            uncomp_rem,
                            comp_rem,
                            have,
                            buf,
                        };
                        ret_continue!();
                    }
                    self.core.rc.init_from_bytes(buf)?;
                    self.state = DecState::LzmaData {
                        uncomp_rem,
                        comp_rem: comp_rem - 5,
                    };
                }
                DecState::LzmaData {
                    mut uncomp_rem,
                    mut comp_rem,
                } => {
                    if out_pos >= output.len() {
                        self.state = DecState::LzmaData {
                            uncomp_rem,
                            comp_rem,
                        };
                        ret_continue!();
                    }

                    if let Some(hist_base) = direct_hist_start {
                        if self.rc_buf_len == 0
                            && self.core.is_default_props()
                            && (output.len() - out_pos) >= uncomp_rem.min(273)
                            && (input.len() - in_pos) >= comp_rem.min(SYMBOL_LOOKAHEAD)
                        {
                            if self.core.dict.total_pos() == 0 && uncomp_rem > 0 {
                                let avail_slice =
                                    &input[in_pos..in_pos + comp_rem.min(input.len() - in_pos)];
                                let mut rc_pos = 0usize;
                                let sym_len = self.core.decode_symbol_linear(
                                    &mut output[hist_base..],
                                    out_pos - hist_base,
                                    avail_slice,
                                    &mut rc_pos,
                                    uncomp_rem,
                                )?;
                                in_pos += rc_pos;
                                comp_rem -= rc_pos;
                                uncomp_rem -= sym_len;
                                out_pos += sym_len;
                                self.total_out += sym_len;
                            }

                            while uncomp_rem > 281
                                && self.core.dict.total_pos() > 0
                                && (output.len() - out_pos) > 281
                                && (input.len() - in_pos).min(comp_rem) >= 49
                            {
                                let avail_in = (input.len() - in_pos).min(comp_rem);
                                let (used, prod) = self.core.decode_fast_linear(
                                    &input[in_pos..in_pos + avail_in],
                                    &mut output[hist_base..],
                                    out_pos - hist_base,
                                    uncomp_rem,
                                )?;
                                if used == 0 && prod == 0 {
                                    break;
                                }
                                in_pos += used;
                                comp_rem -= used;
                                uncomp_rem -= prod;
                                out_pos += prod;
                                self.total_out += prod;
                            }

                            while uncomp_rem > 0
                                && (output.len() - out_pos) >= uncomp_rem.min(273)
                                && (input.len() - in_pos) >= comp_rem.min(SYMBOL_LOOKAHEAD)
                            {
                                let avail_slice =
                                    &input[in_pos..in_pos + comp_rem.min(input.len() - in_pos)];
                                let mut rc_pos = 0usize;
                                let sym_len = self.core.decode_symbol_linear(
                                    &mut output[hist_base..],
                                    out_pos - hist_base,
                                    avail_slice,
                                    &mut rc_pos,
                                    uncomp_rem,
                                )?;
                                in_pos += rc_pos;
                                comp_rem -= rc_pos;
                                uncomp_rem -= sym_len;
                                out_pos += sym_len;
                                self.total_out += sym_len;
                            }

                            if uncomp_rem == 0 {
                                if comp_rem != 0 || !self.core.rc.is_finished() {
                                    return Err(LzmaError::CorruptData(
                                        "LZMA2 compressed chunk range coder mismatch at end of chunk",
                                    ));
                                }
                                self.state = DecState::Control;
                                continue;
                            }
                        }
                        self.flush_direct_history(output, out_pos, &mut direct_hist_start);
                        self.core.dict.ensure_chunk_cap(uncomp_rem);
                    }

                    // Decode initial byte when dictionary is empty so decode_fast handles chunk 0 too.
                    if self.core.dict.total_pos() == 0
                        && uncomp_rem > 0
                        && (out_pos + self.core.dict.pending_emit()) < output.len()
                        && self.rc_buf_len == 0
                        && (input.len() - in_pos) >= comp_rem.min(SYMBOL_LOOKAHEAD)
                    {
                        self.core.dict.ensure_chunk_cap(uncomp_rem);
                        let avail_slice =
                            &input[in_pos..in_pos + comp_rem.min(input.len() - in_pos)];
                        let mut rc_pos = 0usize;
                        let sym_len =
                            self.core
                                .decode_symbol(avail_slice, &mut rc_pos, uncomp_rem)?;
                        in_pos += rc_pos;
                        comp_rem -= rc_pos;
                        uncomp_rem -= sym_len;
                        self.total_out += sym_len;
                    }

                    // Inner fast-path loop when contiguous compressed input and output space suffice.
                    let use_batch = (output.len() - out_pos) >= 1024;
                    while uncomp_rem >= 273
                        && self.rc_buf_len == 0
                        && self.core.dict.total_pos() > 0
                        && (input.len() - in_pos).min(comp_rem) >= 49
                    {
                        let max_out = if use_batch {
                            if self.core.dict.pending_emit() > 0 {
                                out_pos += self.core.dict.emit_pending(&mut output[out_pos..]);
                                if out_pos >= output.len() {
                                    break;
                                }
                            }
                            let dict_room = self
                                .core
                                .dict
                                .capacity()
                                .saturating_sub(self.core.dict.pending_emit());
                            let batch_out = if self.core.dict.is_slide() {
                                ((output.len() - out_pos) * 512)
                                    .clamp(256 * 1024, 1024 * 1024)
                                    .min(dict_room)
                            } else {
                                ((output.len() - out_pos) * 1024)
                                    .clamp(512 * 1024, 2048 * 1024)
                                    .min(dict_room)
                            };
                            batch_out.max(output.len() - out_pos).min(dict_room)
                        } else {
                            let emit_space = (output.len() - out_pos)
                                .saturating_sub(self.core.dict.pending_emit());
                            if emit_space < 273 {
                                out_pos += self.core.dict.emit_pending(&mut output[out_pos..]);
                                if out_pos >= output.len() {
                                    break;
                                }
                                if (output.len() - out_pos)
                                    .saturating_sub(self.core.dict.pending_emit())
                                    < 273
                                {
                                    break;
                                }
                            }
                            (output.len() - out_pos).saturating_sub(self.core.dict.pending_emit())
                        };
                        if max_out < 273 {
                            break;
                        }
                        self.core
                            .dict
                            .ensure_slide_headroom(max_out.min(uncomp_rem) + 305);
                        self.core
                            .dict
                            .ensure_chunk_cap(max_out.min(uncomp_rem).saturating_add(305));
                        let avail_in = (input.len() - in_pos).min(comp_rem);
                        let (used, prod) = self.core.decode_fast(
                            &input[in_pos..in_pos + avail_in],
                            uncomp_rem,
                            max_out,
                        )?;
                        if used == 0 && prod == 0 {
                            break;
                        }
                        in_pos += used;
                        comp_rem -= used;
                        uncomp_rem -= prod;
                        self.total_out += prod;
                        out_pos += self.core.dict.emit_pending(&mut output[out_pos..]);
                        if out_pos >= output.len() {
                            break;
                        }
                    }

                    // Fast zero-copy path when rc_buf is empty and contiguous input is large enough.
                    while uncomp_rem > 0
                        && (out_pos + self.core.dict.pending_emit()) < output.len()
                        && self.rc_buf_len == 0
                        && (input.len() - in_pos) >= comp_rem.min(SYMBOL_LOOKAHEAD)
                    {
                        self.core.dict.ensure_chunk_cap(uncomp_rem);
                        let avail_slice =
                            &input[in_pos..in_pos + comp_rem.min(input.len() - in_pos)];
                        let mut rc_pos = 0usize;
                        let sym_len =
                            self.core
                                .decode_symbol(avail_slice, &mut rc_pos, uncomp_rem)?;
                        in_pos += rc_pos;
                        comp_rem -= rc_pos;
                        uncomp_rem -= sym_len;
                        self.total_out += sym_len;
                        if self.core.dict.pending_emit() >= 2048 {
                            out_pos += self.core.dict.emit_pending(&mut output[out_pos..]);
                        }
                    }
                    out_pos += self.core.dict.emit_pending(&mut output[out_pos..]);

                    // Buffered path for tiny streaming input chunks (< 64 bytes).
                    while uncomp_rem > 0
                        && out_pos < output.len()
                        && self.core.dict.pending_emit() == 0
                    {
                        self.core.dict.ensure_chunk_cap(uncomp_rem);
                        let unread_in_chunk = comp_rem - self.rc_buf_len;
                        let want = (SYMBOL_LOOKAHEAD - self.rc_buf_len).min(unread_in_chunk);
                        let take = want.min(input.len() - in_pos);
                        if take > 0 {
                            self.rc_buf[self.rc_buf_len..self.rc_buf_len + take]
                                .copy_from_slice(&input[in_pos..in_pos + take]);
                            self.rc_buf_len += take;
                            in_pos += take;
                        }
                        if self.rc_buf_len < SYMBOL_LOOKAHEAD && self.rc_buf_len < comp_rem {
                            if action == StreamAction::Finish && out_pos < output.len() {
                                return Err(LzmaError::UnexpectedEof);
                            }
                            self.state = DecState::LzmaData {
                                uncomp_rem,
                                comp_rem,
                            };
                            ret_continue!();
                        }
                        let mut rc_pos = 0usize;
                        let sym_len = self.core.decode_symbol(
                            &self.rc_buf[..self.rc_buf_len],
                            &mut rc_pos,
                            uncomp_rem,
                        )?;
                        self.rc_buf.copy_within(rc_pos..self.rc_buf_len, 0);
                        self.rc_buf_len -= rc_pos;
                        comp_rem -= rc_pos;
                        uncomp_rem -= sym_len;
                        self.total_out += sym_len;
                        let emitted = self.core.dict.emit_pending(&mut output[out_pos..]);
                        out_pos += emitted;
                    }

                    if uncomp_rem == 0 {
                        if comp_rem != 0 || self.rc_buf_len != 0 || !self.core.rc.is_finished() {
                            return Err(LzmaError::CorruptData(
                                "LZMA2 compressed chunk range coder mismatch at end of chunk",
                            ));
                        }
                        self.state = DecState::Control;
                    } else {
                        self.state = DecState::LzmaData {
                            uncomp_rem,
                            comp_rem,
                        };
                        ret_continue!();
                    }
                }
            }
        }
    }
}

std::thread_local! {
    static DIRECT_DECODER_CACHE: std::cell::RefCell<Option<Box<Lzma2Decoder>>> =
        const { std::cell::RefCell::new(None) };
}

struct CachedDirectDecoder {
    dec: Option<Box<Lzma2Decoder>>,
}

impl Drop for CachedDirectDecoder {
    fn drop(&mut self) {
        if let Some(mut dec) = self.dec.take() {
            dec.core.dict.buf = Vec::new();
            let _ = DIRECT_DECODER_CACHE.try_with(|slot| {
                if let Ok(mut cached) = slot.try_borrow_mut()
                    && cached.is_none()
                {
                    *cached = Some(dec);
                }
            });
        }
    }
}

pub(crate) fn with_cached_direct_decoder<T>(
    dict_size: u32,
    init_cap: usize,
    prezero: bool,
    options: Lzma2DecodeOptions,
    f: impl FnOnce(&mut Lzma2Decoder) -> Result<T>,
) -> Result<T> {
    let mut cached = DIRECT_DECODER_CACHE
        .try_with(|slot| slot.try_borrow_mut().ok().and_then(|mut g| g.take()))
        .ok()
        .flatten();
    let dec = if let Some(mut existing) = cached.take() {
        existing.reconfigure_direct(dict_size, init_cap, prezero, options)?;
        existing
    } else {
        Box::new(Lzma2Decoder::with_direct_options(
            dict_size, init_cap, prezero, options,
        )?)
    };
    let mut guard = CachedDirectDecoder { dec: Some(dec) };
    f(guard.dec.as_mut().expect("cached decoder present"))
}

/// Decode a complete raw LZMA2 stream into a `Vec<u8>`.
pub fn decode_to_vec(
    dict_size: u32,
    input: &[u8],
    options: &Lzma2DecodeOptions,
) -> Result<Vec<u8>> {
    let cap_limit = options.max_output_size.unwrap_or(usize::MAX);
    let init_cap = input
        .len()
        .saturating_mul(3)
        .saturating_add(4096)
        .min(4 * 1024 * 1024)
        .min(cap_limit);
    let prezero = input.first().copied() > Some(0x02);
    with_cached_direct_decoder(dict_size, init_cap, prezero, *options, |dec| {
        let in_pos = dec.decode_direct_slice(input)?;
        if in_pos != input.len() {
            return Err(LzmaError::CorruptData(
                "trailing bytes after LZMA2 end-of-stream marker",
            ));
        }
        Ok(dec.take_direct_output())
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncSyncState {
    NeedDictAndProps,
    NeedStateAndProps,
    NeedStateReset,
    Ready,
}

/// Streaming LZMA2 encoder supporting `Run`, `SyncFlush`, and `Finish`.
#[derive(Debug, Clone)]
pub struct Lzma2Encoder {
    core: Lzma1EncoderCore,
    sync_state: EncSyncState,
    pending_flush: Option<StreamAction>,
    eos_written: bool,
    out_buf: Vec<u8>,
    out_pos: usize,
}

impl Lzma2Encoder {
    /// Construct a new LZMA2 encoder from validated [`LzmaOptions`].
    pub fn new(options: LzmaOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            core: Lzma1EncoderCore::new(options),
            sync_state: EncSyncState::NeedDictAndProps,
            pending_flush: None,
            eos_written: false,
            out_buf: Vec::with_capacity(68 * 1024),
            out_pos: 0,
        })
    }

    /// Return the encoder's configured dictionary size.
    #[must_use]
    pub const fn dict_size(&self) -> u32 {
        self.core.options.dict_size
    }

    /// Update `lc`/`lp`/`pb` properties at the next chunk boundary (after flushing pending data).
    pub fn set_properties(&mut self, lc: u8, lp: u8, pb: u8) -> Result<()> {
        let props = LzmaProperties::new(lc, lp, pb)?;
        props.validate_lzma2()?;
        if self.core.options.props != props {
            self.core.reset_state(Some(props));
            if self.sync_state != EncSyncState::NeedDictAndProps {
                self.sync_state = EncSyncState::NeedStateAndProps;
            }
        }
        Ok(())
    }

    fn drain_out(&mut self, output: &mut [u8], out_pos: &mut usize) -> bool {
        if self.out_pos < self.out_buf.len() {
            let avail_out = output.len() - *out_pos;
            let rem = self.out_buf.len() - self.out_pos;
            let take = avail_out.min(rem);
            output[*out_pos..*out_pos + take]
                .copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + take]);
            *out_pos += take;
            self.out_pos += take;
            if self.out_pos == self.out_buf.len() {
                self.out_buf.clear();
                self.out_pos = 0;
            }
        }
        self.out_pos == self.out_buf.len()
    }

    fn emit_uncompressed_chunk(&mut self, data: &[u8]) {
        let needs_prop = matches!(
            self.sync_state,
            EncSyncState::NeedDictAndProps | EncSyncState::NeedStateAndProps
        );
        for slice in data.chunks(MAX_UNCOMP_CHUNK_SIZE) {
            let ctrl = if self.sync_state == EncSyncState::NeedDictAndProps {
                0x01
            } else {
                0x02
            };
            let len_m1 = (slice.len() - 1) as u16;
            self.out_buf.push(ctrl);
            self.out_buf.extend_from_slice(&len_m1.to_be_bytes());
            self.out_buf.extend_from_slice(slice);
            self.sync_state = if needs_prop {
                EncSyncState::NeedStateAndProps
            } else {
                EncSyncState::NeedStateReset
            };
        }
        self.core.reset_state(None);
    }

    fn emit_chunk(&mut self, flush_all: bool) {
        let (uncomp_len, force_uncomp) = self
            .core
            .encode_chunk_with_bailout(flush_all, MAX_CHUNK_UNCOMP);
        debug_assert!(uncomp_len > 0);
        if force_uncomp {
            let hist_copy = self.core.mf.history_tail(uncomp_len).to_vec();
            self.emit_uncompressed_chunk(&hist_copy);
            return;
        }
        self.emit_chunk_from_rc(uncomp_len)
            .expect("encode_chunk enforces CHUNK_COMP_LIMIT < 65536");
    }

    fn emit_chunk_from_rc(&mut self, uncomp_len: usize) -> Result<()> {
        let prop_byte = self.core.options.props.encode().expect("validated props");
        let comp_slice = self.core.rc.finish();
        let comp_len = comp_slice.len();
        let needs_prop = matches!(
            self.sync_state,
            EncSyncState::NeedDictAndProps | EncSyncState::NeedStateAndProps
        );
        let header_len = if needs_prop { 6 } else { 5 };

        if uncomp_len <= MAX_UNCOMP_CHUNK_SIZE && (header_len + comp_len >= 3 + uncomp_len) {
            // Uncompressed chunk fits in history_tail (keep_before >= 65536 + 4352).
            let hist_copy = self.core.mf.history_tail(uncomp_len).to_vec();
            self.emit_uncompressed_chunk(&hist_copy);
            return Ok(());
        }
        let Ok(comp_m1) = u16::try_from(comp_len - 1) else {
            if let Some(hist) = self.core.mf.history_tail_opt(uncomp_len) {
                let hist_copy = hist.to_vec();
                self.emit_uncompressed_chunk(&hist_copy);
                return Ok(());
            }
            return Err(LzmaError::CorruptData(
                "LZMA2 compressed chunk exceeded 65536 bytes",
            ));
        };
        let mode_bits = match self.sync_state {
            EncSyncState::NeedDictAndProps => 0xE0u8,
            EncSyncState::NeedStateAndProps => 0xC0u8,
            EncSyncState::NeedStateReset => 0xA0u8,
            EncSyncState::Ready => 0x80u8,
        };
        let uncomp_m1 = (uncomp_len - 1) as u32;
        self.out_buf
            .push(mode_bits | ((uncomp_m1 >> 16) as u8 & 0x1F));
        self.out_buf
            .extend_from_slice(&(uncomp_m1 as u16).to_be_bytes());
        self.out_buf.extend_from_slice(&comp_m1.to_be_bytes());
        if mode_bits >= 0xC0 {
            self.out_buf.push(prop_byte);
        }
        self.out_buf.extend_from_slice(comp_slice);
        self.sync_state = EncSyncState::Ready;
        Ok(())
    }

    /// Incrementally compress `input` into `output`, honoring `action` (`Run`, `SyncFlush`, `Finish`).
    pub fn compress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
    ) -> Result<StepResult> {
        if let Some(pending) = self.pending_flush {
            if !input.is_empty() {
                return Err(LzmaError::InvalidOptions(
                    "new input supplied while LZMA2 flush is pending",
                ));
            }
            if action != pending {
                return Err(LzmaError::InvalidOptions(
                    "stream action changed while LZMA2 flush is pending",
                ));
            }
        } else if self.eos_written && (!input.is_empty() || action != StreamAction::Finish) {
            return Err(LzmaError::InvalidOptions("LZMA2 stream already finished"));
        }

        let mut in_pos = 0usize;
        let mut out_pos = 0usize;

        loop {
            if !self.drain_out(output, &mut out_pos) {
                return Ok(StepResult {
                    consumed: in_pos,
                    produced: out_pos,
                    status: StreamStatus::Continue,
                });
            }

            if self.eos_written {
                self.pending_flush = None;
                return Ok(StepResult {
                    consumed: in_pos,
                    produced: out_pos,
                    status: StreamStatus::StreamEnd,
                });
            }

            if in_pos < input.len() {
                let fed = self.core.mf.feed(&input[in_pos..]);
                in_pos += fed;
            }

            let flushing = action != StreamAction::Run && in_pos == input.len();
            if flushing {
                self.pending_flush = Some(action);
            }
            let want_chunk = if flushing {
                self.core.mf.available() >= 1
            } else {
                self.core.mf.available() >= CHUNK_ACCUM_THRESHOLD
                    || (self.core.mf.free_space() == 0 && self.core.mf.available() > 0)
            };
            if want_chunk {
                self.emit_chunk(flushing);
                continue;
            }

            if flushing && self.core.mf.available() == 0 {
                if action == StreamAction::Finish && !self.eos_written {
                    self.out_buf.push(0x00);
                    self.eos_written = true;
                    continue;
                }
                self.pending_flush = None;
                return Ok(StepResult {
                    consumed: in_pos,
                    produced: out_pos,
                    status: StreamStatus::StreamEnd,
                });
            }

            return Ok(StepResult {
                consumed: in_pos,
                produced: out_pos,
                status: StreamStatus::Continue,
            });
        }
    }
}

/// Compress a full slice into raw LZMA2 format using `options`.
pub fn encode_to_vec(input: &[u8], options: LzmaOptions) -> Result<Vec<u8>> {
    let mut enc = Lzma2Encoder::new(options)?;
    let mut out = Vec::with_capacity(input.len() / 2 + 32);
    let mut in_pos = 0usize;
    let mut scratch = [0u8; 16 * 1024];
    loop {
        let step = enc
            .compress(&input[in_pos..], &mut scratch, StreamAction::Finish)
            .expect("lzma2 encode cannot fail after option validation");
        in_pos += step.consumed;
        out.extend_from_slice(&scratch[..step.produced]);
        if step.status == StreamStatus::StreamEnd {
            return Ok(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_chunk_fallback_and_state_reset_transitions() {
        let opts = LzmaOptions::from_preset(0).unwrap();
        let mut enc = Lzma2Encoder::new(opts).unwrap();

        // NeedDictAndProps -> NeedStateAndProps -> Ready via compressed 128-byte chunk
        enc.emit_uncompressed_chunk(b"ABCD");
        let e_run = vec![b'E'; 128];
        assert_eq!(enc.core.mf.feed(&e_run), e_run.len());
        enc.emit_chunk(true);

        // Ready -> NeedStateReset via uncompressed chunk (0x02), then 0xA0 compressed chunk
        enc.emit_uncompressed_chunk(b"IJKL");
        let m_run = vec![b'M'; 128];
        assert_eq!(enc.core.mf.feed(&m_run), m_run.len());
        enc.emit_chunk(true);

        assert_eq!(enc.core.mf.history_tail_opt(0), Some(&[][..]));
        assert!(enc.core.mf.history_tail_opt(usize::MAX).is_none());

        enc.out_buf.push(0x00);
        let decoded = decode_to_vec(
            enc.dict_size(),
            &enc.out_buf,
            &Lzma2DecodeOptions::unlimited(),
        )
        .unwrap();
        let mut expected = b"ABCD".to_vec();
        expected.extend_from_slice(&e_run);
        expected.extend_from_slice(b"IJKL");
        expected.extend_from_slice(&m_run);
        assert_eq!(decoded, expected);

        // Also stream-decode `enc.out_buf` (exercises 0xA0 mode=1 reset without props)
        let mut sdec = Lzma2Decoder::new(enc.dict_size()).unwrap();
        let mut sout = vec![0u8; expected.len() + 64];
        let step = sdec
            .decompress(&enc.out_buf, &mut sout, StreamAction::Finish)
            .unwrap();
        assert_eq!(step.status, StreamStatus::StreamEnd);
        assert_eq!(&sout[..step.produced], expected.as_slice());

        // Cover `emit_chunk_from_rc` comp_len > 65_536 fallback (`Some(hist)` split & `None` error)
        let mut fb_opts = LzmaOptions::from_preset(0).unwrap();
        fb_opts.dict_size = 1 << 20;
        let mut enc_fb = Lzma2Encoder::new(fb_opts).unwrap();
        let big_z = vec![b'Z'; 70_000];
        assert_eq!(enc_fb.core.mf.feed(&big_z), big_z.len());
        let u = enc_fb.core.encode_chunk(true, 70_000);
        assert_eq!(u, 70_000);
        for i in 0..600_000u32 {
            let mut prob = 1024u16;
            enc_fb.core.rc.encode_bit(&mut prob, i & 1);
        }
        enc_fb.emit_chunk_from_rc(u).unwrap();
        enc_fb.out_buf.push(0x00);
        assert_eq!(
            decode_to_vec(
                enc_fb.dict_size(),
                &enc_fb.out_buf,
                &Lzma2DecodeOptions::default()
            )
            .unwrap(),
            big_z
        );

        enc_fb.core.rc.reset();
        for i in 0..600_000u32 {
            let mut prob = 1024u16;
            enc_fb.core.rc.encode_bit(&mut prob, i & 1);
        }
        assert!(enc_fb.emit_chunk_from_rc(usize::MAX).is_err());

        // Cover TLS cache nested fallback (cached.is_some() on outer drop)
        let inner =
            with_cached_direct_decoder(4096, 4096, false, Lzma2DecodeOptions::default(), |_| {
                decode_to_vec(
                    4096,
                    &[0x01, 0x00, 0x00, b'T', 0x00],
                    &Lzma2DecodeOptions::default(),
                )
            })
            .unwrap();
        assert_eq!(inner, b"T");
    }

    #[test]
    fn test_coverage_lzma2_streaming_uncomp_and_failed() {
        // 300 uncompressed chunks (> 256 lookahead limit -> uncomp_history_unused_ahead returns false,
        // exercising try_decompress_uncomp_fast dict update + DecState::UncompData streaming).
        let mut raw = Vec::new();
        let mut expected = Vec::new();
        for i in 0..300usize {
            let b = (i & 0xFF) as u8;
            raw.push(if i == 0 { 0x01 } else { 0x02 });
            raw.extend_from_slice(&99u16.to_be_bytes());
            raw.extend(core::iter::repeat_n(b, 100));
            expected.extend(core::iter::repeat_n(b, 100));
        }
        raw.push(0x00);

        let mut dec = Lzma2Decoder::new(4096).unwrap();
        assert!(dec.try_drain_pending_fast(&mut []).is_none());
        let mut out = Vec::new();
        let mut obuf = [0u8; 37];
        let mut ip = 0usize;
        // Pass full remaining slice `&raw[ip..]` so `uncomp_history_unused_ahead` scans > 256 chunks (`470: false`).
        loop {
            let st = dec
                .decompress(&raw[ip..], &mut obuf, StreamAction::Finish)
                .unwrap();
            ip += st.consumed;
            out.extend_from_slice(&obuf[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(out, expected);

        // Also stream `&raw` in 53-byte input chunks so `uncomp_history_unused_ahead` returns false early
        // and `try_decompress_uncomp_fast` updates dict history (`492-493`).
        let mut dec_s = Lzma2Decoder::new(4096).unwrap();
        let mut out_s = Vec::new();
        let mut ip_s = 0usize;
        loop {
            let iend = (ip_s + 53).min(raw.len());
            let act = if iend == raw.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let st = dec_s.decompress(&raw[ip_s..iend], &mut obuf, act).unwrap();
            ip_s += st.consumed;
            out_s.extend_from_slice(&obuf[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(out_s, expected);

        // Truncated uncompressed chunk with StreamAction::Finish hits UnexpectedEof in UncompData.
        let mut trunc_dec = Lzma2Decoder::new(4096).unwrap();
        let mut tout = [0u8; 64];
        let res = trunc_dec.decompress(
            &[0x01, 0x00, 50, b'A', b'B'],
            &mut tout,
            StreamAction::Finish,
        );
        assert_eq!(res, Err(LzmaError::UnexpectedEof));
        // Repeated call in DecState::Failed with empty & non-empty output.
        assert_eq!(
            trunc_dec.decompress(&[], &mut tout, StreamAction::Finish),
            Err(LzmaError::CorruptData("LZMA2 decoder is in failed state"))
        );

        // Corrupt LZMA2 compressed chunk in large direct linear output triggers RC mismatch at chunk end,
        // and partial compressed input falls through linear fast-path into `flush_direct_history`.
        let opts = LzmaOptions::from_preset(1).unwrap();
        let payload = vec![b'K'; 12_000];
        let mut comp = encode_to_vec(&payload, opts).unwrap();
        assert!(comp.len() > 16);
        let flip = comp.len() - 2;
        comp[flip] ^= 0xFF;
        let mut ldec = Lzma2Decoder::new(opts.dict_size).unwrap();
        let mut lout = vec![0u8; 16_384];
        assert!(
            ldec.decompress(&comp, &mut lout, StreamAction::Finish)
                .is_err()
        );
        assert!(ldec.decompress(&[], &mut [], StreamAction::Finish).is_err());

        // Partial input on large linear output exercises `uncomp_rem > 0` fallthrough (`flush_direct_history`).
        let mut pat = Vec::with_capacity(50_000);
        let mut st_rng: u32 = 0xCAFE_BABE;
        for i in 0..50_000usize {
            if (i % 17) < 4 {
                st_rng = st_rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                pat.push((st_rng >> 24) as u8);
            } else {
                pat.push(((i / 16) ^ (i & 7)) as u8);
            }
        }
        let comp_pat = encode_to_vec(&pat, opts).unwrap();
        assert_eq!(comp_pat[0] & 0xE0, 0xE0);
        assert!(comp_pat.len() > 200);
        let mid = comp_pat.len() / 2;
        let mut ldec2 = Lzma2Decoder::new(opts.dict_size).unwrap();
        let mut lout2 = vec![0u8; 56_000];
        let s1 = ldec2
            .decompress(&comp_pat[..20], &mut lout2, StreamAction::Run)
            .unwrap();
        let s1b = ldec2
            .decompress(
                &comp_pat[s1.consumed..mid],
                &mut lout2[s1.produced..],
                StreamAction::Run,
            )
            .unwrap();
        let s2 = ldec2
            .decompress(
                &comp_pat[mid..],
                &mut lout2[s1.produced + s1b.produced..],
                StreamAction::Finish,
            )
            .unwrap();
        assert_eq!(s2.status, StreamStatus::StreamEnd);
        assert_eq!(
            &lout2[..s1.produced + s1b.produced + s2.produced],
            pat.as_slice()
        );

        // Corrupt bytes inside `decode_symbol_linear`, `decode_fast_linear`, and small-output `decode_symbol`/`decode_fast`.
        let mut comp_bad_start = comp_pat.clone();
        comp_bad_start[7] ^= 0xFF;
        let mut bds = Lzma2Decoder::new(opts.dict_size).unwrap();
        let mut bos = vec![0u8; 56_000];
        let _ = bds.decompress(&comp_bad_start, &mut bos, StreamAction::Finish);

        let mut comp_bad_mid = comp_pat.clone();
        let bmid = comp_bad_mid.len() / 2;
        comp_bad_mid[bmid] ^= 0xFF;
        let mut bd = Lzma2Decoder::new(opts.dict_size).unwrap();
        let mut bo = vec![0u8; 56_000];
        let _ = bd.decompress(&comp_bad_mid, &mut bo, StreamAction::Finish);

        let mut comp_bad_tail = comp_pat.clone();
        let bt = comp_bad_tail.len() - 4;
        comp_bad_tail[bt] ^= 0xFF;
        let mut bdt = Lzma2Decoder::new(opts.dict_size).unwrap();
        let mut bot = vec![0u8; 56_000];
        let _ = bdt.decompress(&comp_bad_tail, &mut bot, StreamAction::Finish);

        // 500-byte noisy-compressible payload -> compressed ~150 B, corrupting near end hits trailing `decode_symbol_linear` & small output `decode_symbol`.
        let comp_500 = encode_to_vec(&pat[..500], opts).unwrap();
        assert_eq!(comp_500[0] & 0xE0, 0xE0);
        let mut c500_start = comp_500.clone();
        c500_start[7] ^= 0xFF;
        let _ = Lzma2Decoder::new(opts.dict_size).unwrap().decompress(
            &c500_start,
            &mut vec![0u8; 1024],
            StreamAction::Finish,
        );
        let mut c500_tail = comp_500.clone();
        let ct = c500_tail.len() - 3;
        c500_tail[ct] ^= 0xFF;
        let _ = Lzma2Decoder::new(opts.dict_size).unwrap().decompress(
            &c500_tail,
            &mut vec![0u8; 16_384],
            StreamAction::Finish,
        );
        let _ = Lzma2Decoder::new(opts.dict_size).unwrap().decompress(
            &c500_tail,
            &mut vec![0u8; 1024],
            StreamAction::Finish,
        );

        let mut comp_150 = encode_to_vec(&pat[..150], opts).unwrap();
        assert_eq!(comp_150[0] & 0xE0, 0xE0);
        comp_150[7] ^= 0xFF;
        let _ = Lzma2Decoder::new(opts.dict_size).unwrap().decompress(
            &comp_150,
            &mut vec![0u8; 512],
            StreamAction::Finish,
        );

        // Large noisy-compressible payload (> 200 B compressed):
        // (a) corrupt byte 40 looped in small output hits `decode_fast` error (`974`)
        // (b) feeding a 70-byte chunk into `[0u8; 512]` leaves < 64 B so `decode_fast` breaks (`979`)
        let mut noisy = Vec::with_capacity(6000);
        let mut sr: u32 = 0x1029_3847;
        for i in 0..6000usize {
            if i % 9 < 3 {
                sr = sr.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                noisy.push((sr >> 24) as u8);
            } else {
                noisy.push(((i / 8) ^ (i & 3)) as u8);
            }
        }
        let comp_noisy = encode_to_vec(&noisy, opts).unwrap();
        assert!(comp_noisy.len() > 300);
        for off in (40..240).step_by(20) {
            let mut bad_noisy = comp_noisy.clone();
            bad_noisy[off] ^= 0xFF;
            let mut bnd = Lzma2Decoder::new(opts.dict_size).unwrap();
            let mut bnout = [0u8; 4096];
            let _ = bnd.decompress(&bad_noisy, &mut bnout, StreamAction::Finish);
        }

        let mut sd = Lzma2Decoder::new(opts.dict_size).unwrap();
        let mut s_out = [0u8; 512];
        let mut sp = 0usize;
        while sp < comp_noisy.len() {
            let iend = (sp + 66).min(comp_noisy.len());
            let act = if iend == comp_noisy.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let st = sd
                .decompress(&comp_noisy[sp..iend], &mut s_out, act)
                .unwrap();
            sp += st.consumed;
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }

        // TLS DirectDecoderCache replacement (`1109`): drop small cached decoder then huge 200k one.
        let small_one =
            encode_to_vec(b"small_cache", LzmaOptions::from_preset(0).unwrap()).unwrap();
        assert_eq!(
            decode_to_vec(4096, &small_one, &Lzma2DecodeOptions::default()).unwrap(),
            b"small_cache"
        );
        let big_200k = vec![0x5Au8; 200_000];
        let comp_200k = encode_to_vec(&big_200k, LzmaOptions::from_preset(1).unwrap()).unwrap();
        assert_eq!(
            decode_to_vec(1 << 20, &comp_200k, &Lzma2DecodeOptions::default()).unwrap(),
            big_200k
        );

        // UncompData partial input with output > remaining and StreamAction::Run (`ret_continue` line 607).
        let mut udec = Lzma2Decoder::new(4096).unwrap();
        let mut uout = [0u8; 128];
        let st1 = udec
            .decompress(
                &[0x01, 0x00, 19, b'A', b'B', b'C'],
                &mut uout,
                StreamAction::Run,
            )
            .unwrap();
        assert_eq!(st1.consumed, 6);
        assert_eq!(st1.produced, 3);
        let mut rest = vec![b'D'; 17];
        rest.push(0x00);
        let st2 = udec
            .decompress(&rest, &mut uout[3..], StreamAction::Finish)
            .unwrap();
        assert_eq!(st2.status, StreamStatus::StreamEnd);
    }
}
