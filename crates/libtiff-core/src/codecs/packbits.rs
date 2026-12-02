// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Macintosh `PackBits` byte-oriented RLE codec (`COMPRESSION_PACKBITS = 32773`).

use std::sync::Arc;

use crate::codec_bridge::OutputBudgetGuard;
use crate::codecs::{Codec, CodecParams};
use crate::common::{Result, TiffError, compression};

#[cold]
#[inline(never)]
fn packbits_not_ready_decode() -> TiffError {
    TiffError::InvalidParameter(String::from(
        "PackBitsCodec::setup_decode must be called before decoding",
    ))
}

/// Decodes a `PackBits` stream from `input` into `output`, returning decoded byte count.
///
/// Handles literal runs (`0..=127`), repeat runs (`-127..=-1`), and `-128` (`0x80`) NOP
/// headers per TIFF 6.0 Section 9, rejecting truncated streams while cleanly truncating
/// any token overrun at the end of `output` to match `LibTIFF`'s `PackBitsDecode`.
pub fn decode_packbits(input: &[u8], output: &mut [u8]) -> Result<usize> {
    let in_len = input.len();
    let out_len = output.len();
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;

    // Fast loop when >= 128 output bytes and >= 129 input bytes remain: any valid token is in-bounds.
    while out_len - out_pos >= 128 && in_len - in_pos >= 129 {
        let h = input[in_pos].cast_signed();
        in_pos += 1;
        if h == 127 {
            let src128: &[u8; 128] = input[in_pos..in_pos + 128].try_into().unwrap();
            let dst128: &mut [u8; 128] = (&mut output[out_pos..out_pos + 128]).try_into().unwrap();
            *dst128 = *src128;
            in_pos += 128;
            out_pos += 128;
        } else if h >= 0 {
            let count = usize::from(h.cast_unsigned()) + 1;
            if h < 16 {
                let chunk: [u8; 16] = input[in_pos..in_pos + 16].try_into().unwrap();
                output[out_pos..out_pos + 16].copy_from_slice(&chunk);
            } else if h < 32 {
                let chunk: [u8; 32] = input[in_pos..in_pos + 32].try_into().unwrap();
                output[out_pos..out_pos + 32].copy_from_slice(&chunk);
            } else {
                let s128 = &input[in_pos..in_pos + 128];
                let d128 = &mut output[out_pos..out_pos + 128];
                let mut off = 0usize;
                while off < count {
                    let chunk: [u8; 32] = s128[off..off + 32].try_into().unwrap();
                    d128[off..off + 32].copy_from_slice(&chunk);
                    off += 32;
                }
            }
            in_pos += count;
            out_pos += count;
        } else if h > -128 {
            let count = 257 - usize::from(h.cast_unsigned());
            let val = input[in_pos];
            in_pos += 1;
            if count <= 16 {
                output[out_pos..out_pos + 16].copy_from_slice(&[val; 16]);
            } else if count <= 32 {
                output[out_pos..out_pos + 32].copy_from_slice(&[val; 32]);
            } else {
                output[out_pos..out_pos + count].fill(val);
            }
            out_pos += count;
        }
    }

    while out_pos < out_len {
        let rem_in = in_len - in_pos;
        if rem_in == 0 {
            return Err(TiffError::CodecError(format!(
                "PackBitsDecode: truncated stream at output {out_pos}/{out_len}"
            )));
        }
        let h = input[in_pos].cast_signed();
        in_pos += 1;
        let rem_in = rem_in - 1;
        let rem_out = out_len - out_pos;

        if h == -128 {
            continue;
        }
        if h >= 0 {
            let count = usize::from(h.cast_unsigned()) + 1;
            let copy_len = count.min(rem_out);
            if rem_in < copy_len {
                return Err(TiffError::CodecError(format!(
                    "PackBitsDecode: truncated literal run of {copy_len} bytes"
                )));
            }
            if rem_out >= 16 && rem_in >= 16 && copy_len <= 16 {
                let chunk: [u8; 16] = input[in_pos..in_pos + 16].try_into().unwrap();
                output[out_pos..out_pos + 16].copy_from_slice(&chunk);
            } else {
                output[out_pos..out_pos + copy_len]
                    .copy_from_slice(&input[in_pos..in_pos + copy_len]);
            }
            in_pos += copy_len;
            out_pos += copy_len;
        } else {
            let count = 257 - usize::from(h.cast_unsigned());
            if rem_in == 0 {
                return Err(TiffError::CodecError(String::from(
                    "PackBitsDecode: truncated repeat run value byte",
                )));
            }
            let val = input[in_pos];
            in_pos += 1;
            let fill_len = count.min(rem_out);
            if rem_out >= 16 && fill_len <= 16 {
                output[out_pos..out_pos + 16].copy_from_slice(&[val; 16]);
            } else if fill_len <= 16 {
                let dst = &mut output[out_pos..out_pos + fill_len];
                for slot in dst {
                    *slot = val;
                }
            } else {
                output[out_pos..out_pos + fill_len].fill(val);
            }
            out_pos += fill_len;
        }
    }

    Ok(out_pos)
}

#[derive(Clone, Copy)]
enum PackBitsState {
    Base,
    Literal {
        hdr_idx: usize,
        lit_n: u8,
        last: u8,
    },
    Run {
        hdr_idx: usize,
        run_val: u8,
        cur_run: u8,
    },
    LiteralRun {
        lit_hdr_idx: usize,
        lit_n: u8,
        run_hdr_idx: usize,
        run_val: u8,
    },
}

#[inline]
fn scan_run_len(slice: &[u8], byte: u8) -> usize {
    let mut n = 0usize;
    let len = slice.len();
    if len >= 8 {
        let pat = u64::from_ne_bytes([byte; 8]);
        while n + 8 <= len {
            let word = u64::from_ne_bytes(slice[n..n + 8].try_into().unwrap());
            let diff = word ^ pat;
            if diff != 0 {
                #[cfg(target_endian = "little")]
                let offset = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let offset = (diff.leading_zeros() >> 3) as usize;
                return n + offset;
            }
            n += 8;
        }
    }
    while n < len && slice[n] == byte {
        n += 1;
    }
    n
}

#[inline]
fn scan_literal_span(slice: &[u8], first: u8) -> usize {
    let mut prev = first;
    let mut span = 1usize;
    let len = slice.len();
    while span + 4 <= len {
        let b1 = slice[span];
        if b1 == prev {
            return span;
        }
        let b2 = slice[span + 1];
        if b2 == b1 {
            return span + 1;
        }
        let b3 = slice[span + 2];
        if b3 == b2 {
            return span + 2;
        }
        let b4 = slice[span + 3];
        if b4 == b3 {
            return span + 3;
        }
        prev = b4;
        span += 4;
    }
    while span < len {
        let next = slice[span];
        if next == prev {
            break;
        }
        prev = next;
        span += 1;
    }
    span
}

#[inline]
fn maybe_reserve(
    guard: &mut Option<&mut OutputBudgetGuard>,
    output: &mut Vec<u8>,
    additional: usize,
) -> Result<()> {
    if let Some(g) = guard.as_deref_mut() {
        g.ensure_capacity(output, additional)?;
    }
    Ok(())
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn encode_packbits_row_short_stack(row: &[u8], output: &mut Vec<u8>) {
    let len = row.len();
    debug_assert!(len <= 512);
    let mut tmp = [0u8; 644];
    let mut out_pos = 0usize;
    let mut i = 0usize;

    while i < len {
        let b = row[i];
        if i + 1 < len && row[i + 1] == b {
            let end = (i + 128).min(len);
            let run = 2 + scan_run_len(&row[i + 2..end], b);
            tmp[out_pos] = (-((run - 1) as i8)).cast_unsigned();
            tmp[out_pos + 1] = b;
            out_pos += 2;
            i += run;
            continue;
        }

        let hdr_idx = out_pos;
        tmp[hdr_idx] = 0;
        tmp[hdr_idx + 1] = b;
        out_pos += 2;
        i += 1;
        let mut lit_n = 0u8;
        let mut last = b;

        while i < len {
            let cur = row[i];
            if cur == last {
                debug_assert!(lit_n > 0);
                let new_lit_n = lit_n - 1;
                tmp[hdr_idx] = new_lit_n;
                let run_hdr_idx = out_pos - 1;
                tmp[run_hdr_idx] = (-1i8).cast_unsigned();
                tmp[run_hdr_idx + 1] = cur;
                out_pos = run_hdr_idx + 2;
                i += 1;
                if i >= len {
                    break;
                }
                let next = row[i];
                if next == cur {
                    let end = (i + 126).min(len);
                    let add = 1 + scan_run_len(&row[i + 1..end], cur);
                    tmp[run_hdr_idx] = (-((add as i16 + 1) as i8)).cast_unsigned();
                    i += add;
                    break;
                }
                if new_lit_n <= 125 && row.get(i + 1) != Some(&next) {
                    tmp[run_hdr_idx] = cur;
                    tmp[run_hdr_idx + 1] = cur;
                    lit_n = new_lit_n + 2;
                    tmp[hdr_idx] = lit_n;
                    if lit_n == 127 {
                        break;
                    }
                    last = cur;
                    continue;
                }
                break;
            }
            if lit_n == 127 {
                break;
            }
            let rem_lit = 127 - usize::from(lit_n);
            let avail_end = (i + rem_lit).min(len);
            let span = scan_literal_span(&row[i..avail_end], cur);
            lit_n += span as u8;
            tmp[hdr_idx] = lit_n;
            tmp[out_pos..out_pos + span].copy_from_slice(&row[i..i + span]);
            out_pos += span;
            last = row[i + span - 1];
            i += span;
        }
    }
    output.extend_from_slice(&tmp[..out_pos]);
}

fn encode_packbits_row_impl(
    row: &[u8],
    output: &mut Vec<u8>,
    mut guard: Option<&mut OutputBudgetGuard>,
) -> Result<()> {
    let len = row.len();
    if len == 0 {
        return Ok(());
    }
    if guard.is_none() && len <= 512 {
        encode_packbits_row_short_stack(row, output);
        return Ok(());
    }

    let mut state = PackBitsState::Base;
    let mut i = 0usize;

    while i < len {
        let b = row[i];
        match state {
            PackBitsState::Base => {
                let end = (i + 128).min(len);
                let run = 1 + scan_run_len(&row[i + 1..end], b);
                maybe_reserve(&mut guard, output, 2)?;
                if run >= 2 {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let hdr = (-((run - 1) as i8)).cast_unsigned();
                    let hdr_idx = output.len();
                    output.push(hdr);
                    output.push(b);
                    i += run;
                    state = if run == 128 {
                        PackBitsState::Base
                    } else {
                        PackBitsState::Run {
                            hdr_idx,
                            run_val: b,
                            #[allow(clippy::cast_possible_truncation)]
                            cur_run: run as u8,
                        }
                    };
                } else {
                    let hdr_idx = output.len();
                    output.push(0);
                    output.push(b);
                    i += 1;
                    state = PackBitsState::Literal {
                        hdr_idx,
                        lit_n: 0,
                        last: b,
                    };
                }
            }
            PackBitsState::Literal {
                hdr_idx,
                lit_n,
                last,
            } => {
                if b == last {
                    debug_assert!(lit_n > 0);
                    let new_lit_n = lit_n - 1;
                    output[hdr_idx] = new_lit_n;
                    output.pop();
                    maybe_reserve(&mut guard, output, 2)?;
                    let run_hdr_idx = output.len();
                    output.push((-1i8).cast_unsigned());
                    output.push(b);
                    i += 1;
                    state = PackBitsState::LiteralRun {
                        lit_hdr_idx: hdr_idx,
                        lit_n: new_lit_n,
                        run_hdr_idx,
                        run_val: b,
                    };
                } else if lit_n == 127 {
                    state = PackBitsState::Base;
                } else {
                    let rem_lit = 127 - usize::from(lit_n);
                    let avail_end = (i + rem_lit).min(len);
                    let span = scan_literal_span(&row[i..avail_end], b);
                    maybe_reserve(&mut guard, output, span)?;
                    #[allow(clippy::cast_possible_truncation)]
                    let new_lit_n = lit_n + span as u8;
                    output[hdr_idx] = new_lit_n;
                    let src = &row[i..i + span];
                    output.extend_from_slice(src);
                    let new_last = row[i + span - 1];
                    i += span;
                    state = PackBitsState::Literal {
                        hdr_idx,
                        lit_n: new_lit_n,
                        last: new_last,
                    };
                }
            }
            PackBitsState::Run {
                hdr_idx,
                run_val,
                cur_run,
            } => {
                if b == run_val && cur_run < 128 {
                    let max_add = (len - i).min(128 - usize::from(cur_run));
                    let add = 1 + scan_run_len(&row[i + 1..i + max_add], b);
                    #[allow(clippy::cast_possible_truncation)]
                    let new_run = cur_run + add as u8;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    {
                        output[hdr_idx] = (-((new_run as i16 - 1) as i8)).cast_unsigned();
                    }
                    i += add;
                    state = if new_run == 128 {
                        PackBitsState::Base
                    } else {
                        PackBitsState::Run {
                            hdr_idx,
                            run_val,
                            cur_run: new_run,
                        }
                    };
                } else {
                    state = PackBitsState::Base;
                }
            }
            PackBitsState::LiteralRun {
                lit_hdr_idx,
                lit_n,
                run_hdr_idx,
                run_val,
            } => {
                if b == run_val {
                    output[run_hdr_idx] = (-2i8).cast_unsigned();
                    i += 1;
                    state = PackBitsState::Run {
                        hdr_idx: run_hdr_idx,
                        run_val,
                        cur_run: 3,
                    };
                } else if lit_n <= 125 && row.get(i + 1) != Some(&b) {
                    // Merge the tentative 2-byte repeat back into the preceding literal.
                    output[run_hdr_idx] = run_val;
                    output[run_hdr_idx + 1] = run_val;
                    let merged_n = lit_n + 2;
                    output[lit_hdr_idx] = merged_n;
                    state = if merged_n == 127 {
                        PackBitsState::Base
                    } else {
                        PackBitsState::Literal {
                            hdr_idx: lit_hdr_idx,
                            lit_n: merged_n,
                            last: run_val,
                        }
                    };
                } else {
                    state = PackBitsState::Base;
                }
            }
        }
    }
    Ok(())
}

/// Encodes one uncompressed scanline/chunk `row` in `PackBits` format, appending to `output`.
///
/// Mirrors `LibTIFF`'s `PackBitsEncode` state machine byte-for-byte while scanning long
/// runs and literals with slice operations.
pub fn encode_packbits_row(row: &[u8], output: &mut Vec<u8>) {
    if row.is_empty() {
        return;
    }
    // Worst-case PackBits expansion (`[a, b, b, c, c, ...]`) is `<= len + ceil(len / 4) + 2`.
    output.reserve(row.len() + row.len().div_ceil(4) + 2);
    encode_packbits_row_impl(row, output, None).unwrap_or(());
}

/// Macintosh `PackBits` RLE TIFF codec (`COMPRESSION_PACKBITS = 32773`).
#[derive(Debug, Default, Clone, Copy)]
pub struct PackBitsCodec {
    decode_ready: bool,
    encode_ready: bool,
    row_bytes: usize,
}

impl PackBitsCodec {
    /// Creates a new `PackBitsCodec` instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            decode_ready: false,
            encode_ready: false,
            row_bytes: 0,
        }
    }
}

impl Codec for PackBitsCodec {
    fn name(&self) -> &'static str {
        "PackBits"
    }

    fn scheme(&self) -> u16 {
        compression::PACKBITS
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        self.row_bytes = params.effective_row_bytes()?;
        self.decode_ready = true;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        Ok(())
    }

    #[inline]
    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(packbits_not_ready_decode());
        }
        if params.open_options.max_single_mem_alloc.is_some()
            || params.open_options.max_cumulated_mem_alloc.is_some()
            || params.open_options.max_compression_ratio.is_some()
        {
            params.check_decompression_budget(input.len(), output.len())?;
        }
        decode_packbits(input, output)
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        self.row_bytes = params.effective_row_bytes()?;
        self.encode_ready = true;
        Ok(())
    }

    fn pre_encode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.encode_ready {
            self.setup_encode(params)?;
        }
        Ok(())
    }

    #[inline]
    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        if !self.encode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "PackBitsCodec::setup_encode must be called before encoding",
            )));
        }
        let uncapped_fast = match params.alloc_tracker.as_ref() {
            Some(t) => !t.is_capped(),
            None => {
                params.open_options.max_single_mem_alloc.is_none()
                    && params.open_options.max_cumulated_mem_alloc.is_none()
                    && params.open_options.max_compression_ratio.is_none()
            }
        };
        if uncapped_fast
            && !input.is_empty()
            && input.len() <= 512
            && (self.row_bytes == 0 || input.len() <= self.row_bytes)
        {
            let hint = input
                .len()
                .saturating_add(input.len().div_ceil(127))
                .saturating_add(2);
            if output.capacity() - output.len() < hint {
                output.reserve(hint);
            }
            encode_packbits_row_short_stack(input, output);
            return Ok(());
        }

        let tracker_opt = if uncapped_fast {
            None
        } else {
            let t = params.resolved_tracker()?;
            t.is_capped().then_some(t)
        };

        let mut out_guard_storage;
        let mut row_guard = if let Some(tracker) = tracker_opt {
            let worst_case = if self.row_bytes == 0 || input.len() <= self.row_bytes {
                input
                    .len()
                    .saturating_add(input.len().div_ceil(4))
                    .saturating_add(2)
            } else {
                let full = input.len() / self.row_bytes;
                let rem = input.len() % self.row_bytes;
                let per_row = self.row_bytes.div_ceil(4).saturating_add(2);
                input
                    .len()
                    .saturating_add(full.saturating_mul(per_row))
                    .saturating_add(rem.div_ceil(4).saturating_add(2))
            };
            out_guard_storage = OutputBudgetGuard::new(
                Arc::clone(&tracker),
                params.alloc_tracker.is_some(),
                output,
            )?;
            let single_ok = params
                .open_options
                .max_single_mem_alloc
                .is_none_or(|m| (output.len().saturating_add(worst_case) as u64) <= m);
            let rem_ok = tracker.remaining_cumulated().is_none_or(|rem| {
                let needed_extra = output
                    .len()
                    .saturating_add(worst_case)
                    .saturating_sub(output.capacity()) as u64;
                needed_extra <= rem
            });
            if single_ok && rem_ok {
                out_guard_storage.reserve_exact(output, worst_case)?;
                None
            } else {
                Some(&mut out_guard_storage)
            }
        } else {
            let hint = if self.row_bytes == 0 || input.len() <= self.row_bytes {
                input.len().saturating_add(input.len().div_ceil(128))
            } else {
                let full = input.len() / self.row_bytes;
                let rem = input.len() % self.row_bytes;
                input
                    .len()
                    .saturating_add(full.saturating_mul(self.row_bytes.div_ceil(128)))
                    .saturating_add(rem.div_ceil(128))
            };
            if output.capacity() - output.len() < hint {
                output.reserve(hint);
            }
            None
        };

        if self.row_bytes == 0 || (row_guard.is_none() && input.len() <= self.row_bytes) {
            encode_packbits_row_impl(input, output, row_guard.as_deref_mut())?;
        } else {
            for row in input.chunks(self.row_bytes) {
                encode_packbits_row_impl(row, output, row_guard.as_deref_mut())?;
            }
        }
        Ok(())
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.encode_ready = false;
        self.row_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_literal_run_clamps_input_to_remaining_output() {
        // Header says 10 literal bytes (9), only 3 bytes remain in input & output -> matches C PackBitsDecode.
        let input = [9u8, 0x11, 0x22, 0x33];
        let mut out = [0u8; 3];
        assert_eq!(decode_packbits(&input, &mut out).unwrap(), 3);
        assert_eq!(out, [0x11, 0x22, 0x33]);

        // Truncated before copy_len still fails.
        let mut out4 = [0u8; 4];
        assert!(decode_packbits(&input, &mut out4).is_err());
    }

    #[test]
    fn encode_128_literal_boundary_matches_libtiff() {
        let mut row_repeat = (0u8..=126).collect::<Vec<_>>();
        row_repeat.extend_from_slice(&[0x7f, 0x7f]);
        let mut enc_repeat = Vec::new();
        encode_packbits_row(&row_repeat, &mut enc_repeat);
        assert_eq!(enc_repeat.len(), 130);
        assert_eq!(enc_repeat[0], 0x7e);
        assert_eq!(&enc_repeat[128..], &[0xff, 0x7f]);
        let mut dec = vec![0u8; row_repeat.len()];
        assert_eq!(
            decode_packbits(&enc_repeat, &mut dec).unwrap(),
            row_repeat.len()
        );
        assert_eq!(dec, row_repeat);

        let mut row_lit = (0u8..=126).collect::<Vec<_>>();
        row_lit.extend_from_slice(&[0x7f, 0x80]);
        let mut enc_lit = Vec::new();
        encode_packbits_row(&row_lit, &mut enc_lit);
        assert_eq!(enc_lit.len(), 131);
        assert_eq!(enc_lit[0], 0x7f);
        assert_eq!(&enc_lit[129..], &[0x00, 0x80]);
        let mut dec_lit = vec![0u8; row_lit.len()];
        assert_eq!(
            decode_packbits(&enc_lit, &mut dec_lit).unwrap(),
            row_lit.len()
        );
        assert_eq!(dec_lit, row_lit);
    }

    #[test]
    fn packbits_short_run_fast_and_tail_roundtrip_and_budget() {
        // Exercise mixed short/medium literals (1..34) and repeats (2..34) across bulk (>128) and tail,
        // including short runs in the tail with rem_in < 16 / rem_out < 16.
        let mut src = Vec::new();
        for len in 1usize..=34 {
            for k in 0..len {
                src.push(((len * 17 + k * 7) & 0xFF).to_le_bytes()[0]);
            }
            for _ in 0..len.max(2) {
                src.push((len * 31).to_le_bytes()[0]);
            }
        }
        src.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xCC, 0xDD]);
        let mut enc = Vec::new();
        encode_packbits_row(&src, &mut enc);
        let mut dec = vec![0u8; src.len()];
        assert_eq!(decode_packbits(&enc, &mut dec).unwrap(), src.len());
        assert_eq!(dec, src);

        // Short literal and short repeat explicitly in tight tail (`rem_in < 16` and `rem_out < 16`).
        let tiny_lit_enc = [2u8, 10, 20, 30];
        let mut tiny_lit_dec = [0u8; 3];
        assert_eq!(
            decode_packbits(&tiny_lit_enc, &mut tiny_lit_dec).unwrap(),
            3
        );
        assert_eq!(tiny_lit_dec, [10, 20, 30]);

        let tiny_rep_enc = [0xFDu8, 0x7E]; // repeat 4 bytes
        let mut tiny_rep_dec = [0u8; 4];
        assert_eq!(
            decode_packbits(&tiny_rep_enc, &mut tiny_rep_dec).unwrap(),
            4
        );
        assert_eq!(tiny_rep_dec, [0x7E; 4]);

        let mid_lit: Vec<u8> = (0u8..20).collect();
        let mut mid_enc = vec![19u8];
        mid_enc.extend_from_slice(&mid_lit);
        let mut mid_dec = vec![0u8; 20];
        assert_eq!(decode_packbits(&mid_enc, &mut mid_dec).unwrap(), 20);
        assert_eq!(mid_dec, mid_lit);

        // Compressible zero strip succeeds under tight cap via incremental tracked growth,
        // while incompressible input rejects before exceeding cap.
        let mut params = CodecParams::for_strip(compression::PACKBITS, 64, 4, 8, 1).unwrap();
        let mut codec = PackBitsCodec::new();
        codec.setup_decode(&params).unwrap();
        let mut uncapped_dec = vec![0u8; src.len()];
        assert_eq!(
            codec
                .decode_strip_or_tile(&params, &enc, &mut uncapped_dec)
                .unwrap(),
            src.len()
        );
        assert_eq!(uncapped_dec, src);

        params.open_options.max_cumulated_mem_alloc = Some(32);
        codec.setup_encode(&params).unwrap();
        let zeros = vec![0u8; 256];
        let mut z_enc = Vec::new();
        codec
            .encode_strip_or_tile(&params, &zeros, &mut z_enc)
            .unwrap();
        assert!(z_enc.len() <= 32);

        let noisy: Vec<u8> = (0usize..256)
            .map(|i| (i * 29 + 3).to_le_bytes()[0])
            .collect();
        let mut n_enc = Vec::new();
        crate::codecs::test_asserts::assert_alloc_limit(
            codec.encode_strip_or_tile(&params, &noisy, &mut n_enc),
        );
    }

    #[test]
    fn packbits_fast_loop_nop_and_zero_row_bytes_paths() {
        // NOP (0x80) inside fast decode loop (>=128 out, >=129 in), plus short (<16), medium (32..126),
        // repeat > 32 (`fill(val)`), and 128-byte literal runs.
        let mut fast_in = vec![0x80u8; 4];
        fast_in.push(3u8); // 4-byte literal (h < 16)
        fast_in.extend_from_slice(&[1, 2, 3, 4]);
        fast_in.push((-41i8).cast_unsigned()); // 42-byte repeat (> 32)
        fast_in.push(0x33);
        fast_in.push(39u8); // 40-byte literal (32 <= h < 127)
        fast_in.extend(0u8..40);
        fast_in.push(0x7F); // literal 128 bytes (h == 127)
        fast_in.extend(core::iter::repeat_n(0x5Au8, 128));
        let mut fast_out = vec![0u8; 4 + 42 + 40 + 128];
        assert_eq!(decode_packbits(&fast_in, &mut fast_out).unwrap(), 214);
        assert_eq!(&fast_out[..4], &[1, 2, 3, 4]);
        assert!(fast_out[4..46].iter().all(|&b| b == 0x33));
        assert!(fast_out[46..86].iter().copied().eq(0u8..40));
        assert!(fast_out[86..].iter().all(|&b| b == 0x5A));

        // row_bytes == 0 empty input hits empty guard; capped non-empty input hits incremental path.
        let mut empty_out = Vec::new();
        encode_packbits_row_impl(&[], &mut empty_out, None).unwrap();
        assert!(empty_out.is_empty());

        let mut zero_w = CodecParams::for_strip(compression::PACKBITS, 0, 1, 8, 1).unwrap();
        zero_w.open_options.max_single_mem_alloc = Some(32);
        let mut codec = PackBitsCodec::new();
        codec.setup_encode(&zero_w).unwrap();
        let mut out = Vec::new();
        codec
            .encode_strip_or_tile(&zero_w, &[0u8; 64], &mut out)
            .unwrap();
        assert!(!out.is_empty());
        let mut dec = vec![0u8; 64];
        assert_eq!(decode_packbits(&out, &mut dec).unwrap(), 64);
        assert_eq!(dec, vec![0u8; 64]);

        // Zero-width row_bytes incremental budget failure (`row_bytes == 0` `?`).
        zero_w.open_options.max_single_mem_alloc = Some(4);
        let mut fail_zero = Vec::new();
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_strip_or_tile(
            &zero_w,
            &[1, 2, 3, 4, 5, 6, 7],
            &mut fail_zero,
        ));
    }

    #[test]
    fn packbits_encode_budget_errors_and_literal_run_transition() {
        let mut codec = PackBitsCodec::new();

        // Invalid tracker options (`params.resolved_tracker()?`).
        let mut invalid = CodecParams::for_strip(compression::PACKBITS, 4, 1, 8, 1).unwrap();
        invalid.open_options.max_compression_ratio = Some(f64::NAN);
        codec.setup_encode(&invalid).unwrap();
        let mut out = Vec::new();
        crate::codecs::test_asserts::assert_invalid_param(codec.encode_strip_or_tile(
            &invalid,
            &[1, 2, 3, 4],
            &mut out,
        ));

        // Pre-allocated output exceeding single cap (`OutputBudgetGuard::new()?`).
        let mut pre_over = CodecParams::for_strip(compression::PACKBITS, 4, 1, 8, 1).unwrap();
        pre_over.open_options.max_single_mem_alloc = Some(4);
        let mut oversized_vec = Vec::with_capacity(16);
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_strip_or_tile(
            &pre_over,
            &[1, 2, 3, 4],
            &mut oversized_vec,
        ));

        // Attached tighter tracker overrides open_options cap: `can_prealloc_worst` is true
        // while `out_guard.reserve_exact(output, worst_case)?` fails.
        let tight_tracker = std::sync::Arc::new(
            crate::common::AllocTracker::try_new(&crate::common::OpenOptions {
                max_single_mem_alloc: Some(4),
                ..crate::common::OpenOptions::default()
            })
            .unwrap(),
        );
        let mut with_tracker = CodecParams::for_strip(compression::PACKBITS, 8, 1, 8, 1).unwrap();
        with_tracker.alloc_tracker = Some(tight_tracker);
        let mut pre_out = Vec::new();
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_strip_or_tile(
            &with_tracker,
            &[1u8; 8],
            &mut pre_out,
        ));

        // Tracked Literal -> LiteralRun (`b == last`) failure at `maybe_reserve(&mut guard, output, 2)?`.
        // `[1, 2, 3]` writes 4 bytes (`[2, 1, 2, 3]`) fitting cap=4; second `3` pops 1 byte (`len=3`)
        // and needs `3 + 2 = 5 > 4`.
        let mut lit_run_params = CodecParams::for_strip(compression::PACKBITS, 4, 1, 8, 1).unwrap();
        lit_run_params.open_options.max_single_mem_alloc = Some(4);
        let mut lit_out = Vec::with_capacity(4);
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_strip_or_tile(
            &lit_run_params,
            &[1, 2, 3, 3],
            &mut lit_out,
        ));

        // Tracked Literal -> LiteralRun success roundtrip (`[1, 2, 3, 3, 4]`).
        lit_run_params.open_options.max_single_mem_alloc = Some(7);
        let mut ok_lit = Vec::new();
        codec
            .encode_strip_or_tile(&lit_run_params, &[1, 2, 3, 3, 4], &mut ok_lit)
            .unwrap();
        let mut dec = vec![0u8; 5];
        assert_eq!(decode_packbits(&ok_lit, &mut dec).unwrap(), 5);
        assert_eq!(dec, vec![1, 2, 3, 3, 4]);
        codec.cleanup();
    }

    #[test]
    fn packbits_trait_methods_long_literal_repeat_and_row_edges() {
        let mut codec = PackBitsCodec::new();
        assert_eq!(codec.name(), "PackBits");
        assert_eq!(codec.scheme(), compression::PACKBITS);

        let params = CodecParams::for_strip(compression::PACKBITS, 35, 1, 8, 1).unwrap();
        let mut dummy = [0u8; 4];
        assert!(
            codec
                .decode_strip_or_tile(&params, &[], &mut dummy)
                .is_err()
        );
        assert!(
            codec
                .encode_strip_or_tile(&params, &[], &mut Vec::new())
                .is_err()
        );

        codec.pre_decode(&params, 0).unwrap();
        codec.pre_encode(&params, 0).unwrap();

        // 35-byte literal (`>16` chunks + tail) and 16-byte repeat run.
        let mut lit_pkt = vec![34u8];
        lit_pkt.extend(1u8..=35u8);
        let mut lit_out = vec![0u8; 35];
        assert_eq!(
            codec
                .decode_strip_or_tile(&params, &lit_pkt, &mut lit_out)
                .unwrap(),
            35
        );
        assert_eq!(lit_out, (1u8..=35u8).collect::<Vec<u8>>());

        let rep16 = [(-15i8).cast_unsigned(), 0xA5];
        let mut rep_out = [0u8; 16];
        assert_eq!(decode_packbits(&rep16, &mut rep_out).unwrap(), 16);
        assert_eq!(rep_out, [0xA5; 16]);
        assert!(decode_packbits(&[(-2i8).cast_unsigned()], &mut rep_out).is_err());

        // Encode empty row, 129-byte run (==128 reset), 127-byte literal+run merge, and literal-run continuation.
        let mut empty_out = Vec::new();
        encode_packbits_row(&[], &mut empty_out);
        assert!(empty_out.is_empty());

        let mut enc_129 = Vec::new();
        encode_packbits_row(&[7u8; 129], &mut enc_129);
        let mut dec_129 = vec![0u8; 129];
        assert_eq!(decode_packbits(&enc_129, &mut dec_129).unwrap(), 129);
        assert_eq!(dec_129, vec![7u8; 129]);

        let mut merge127 = Vec::with_capacity(128);
        for i in 0u8..126u8 {
            merge127.push((i % 17).wrapping_add(1));
        }
        merge127[124] = 99;
        merge127[125] = 99;
        merge127.push(77);
        merge127.push(77);
        merge127.push(55);
        let mut enc_merge = Vec::new();
        encode_packbits_row(&merge127, &mut enc_merge);
        let mut dec_merge = vec![0u8; merge127.len()];
        assert_eq!(
            decode_packbits(&enc_merge, &mut dec_merge).unwrap(),
            merge127.len()
        );
        assert_eq!(dec_merge, merge127);

        let lit_cont = [1u8, 2, 2, 3, 4, 4, 5, 5, 6];
        let mut enc_cont = Vec::new();
        encode_packbits_row(&lit_cont, &mut enc_cont);
        let mut dec_cont = vec![0u8; lit_cont.len()];
        assert_eq!(
            decode_packbits(&enc_cont, &mut dec_cont).unwrap(),
            lit_cont.len()
        );
        assert_eq!(dec_cont, lit_cont);
        codec.cleanup();
    }
}
