// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Uncompressed `DumpMode` (`COMPRESSION_NONE = 1`) codec.

use crate::common::{Result, TiffError, compression};

use crate::codecs::{Codec, CodecParams};

/// Uncompressed raw byte-copy TIFF codec (`COMPRESSION_NONE = 1`).
#[derive(Debug, Default, Clone, Copy)]
pub struct DumpModeCodec {
    decode_ready: bool,
    encode_ready: bool,
}

impl DumpModeCodec {
    /// Creates a new `DumpModeCodec` instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            decode_ready: false,
            encode_ready: false,
        }
    }
}

impl Codec for DumpModeCodec {
    fn name(&self) -> &'static str {
        "None"
    }

    fn scheme(&self) -> u16 {
        compression::NONE
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = params.effective_row_bytes()?;
        self.decode_ready = true;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "DumpModeCodec::setup_decode must be called before decoding",
            )));
        }
        params.check_decompression_budget(input.len(), output.len())?;
        if input.len() < output.len() {
            return Err(TiffError::CodecError(format!(
                "DumpModeDecode: truncated uncompressed data ({} < {})",
                input.len(),
                output.len()
            )));
        }
        output.copy_from_slice(&input[..output.len()]);
        Ok(output.len())
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = params.effective_row_bytes()?;
        self.encode_ready = true;
        Ok(())
    }

    fn pre_encode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.encode_ready {
            self.setup_encode(params)?;
        }
        Ok(())
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        if !self.encode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "DumpModeCodec::setup_encode must be called before encoding",
            )));
        }
        output.extend_from_slice(input);
        Ok(())
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.encode_ready = false;
    }
}
