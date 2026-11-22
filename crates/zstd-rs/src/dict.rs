// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 8878 formatted and raw-content Zstandard dictionary parsing and representation.

use crate::error::Error;
use crate::frame::DICT_MAGIC;
use crate::fse::FseTable;
use crate::huffman::HuffmanTable;
use crate::sequences::{
    INITIAL_REPCODES, LL_MAX_CODE, LL_ML_MAX_TABLELOG, ML_MAX_CODE, OF_MAX_CODE, OF_MAX_TABLELOG,
    SequenceTables,
};

/// A parsed Zstandard dictionary (either RFC 8878 formatted or raw prefix content).
#[derive(Debug, Clone)]
pub struct Dictionary {
    dict_id: u32,
    content: Vec<u8>,
    huffman: Option<HuffmanTable>,
    seq_tables: SequenceTables,
    rep_offsets: [u32; 3],
}

impl Dictionary {
    /// Creates a raw-content dictionary (`dict_id = 0`, default tables/repcodes).
    #[must_use]
    pub fn from_raw(content: &[u8]) -> Self {
        Self {
            dict_id: 0,
            content: content.to_vec(),
            huffman: None,
            seq_tables: SequenceTables::default(),
            rep_offsets: INITIAL_REPCODES,
        }
    }

    /// Parses `bytes` as either a formatted RFC 8878 dictionary (if starting with `DICT_MAGIC`)
    /// or a raw-content dictionary otherwise.
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() >= 4 {
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if magic == DICT_MAGIC {
                return Self::from_formatted(bytes);
            }
        }
        Ok(Self::from_raw(bytes))
    }

    /// Strictly parses an RFC 8878 formatted dictionary (magic `0xEC30A437`, dict ID,
    /// Huffman table, OF/ML/LL FSE tables, 3 repcodes, and prefix content).
    pub fn from_formatted(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 8 {
            return Err(Error::DictionaryCorrupted(
                "formatted dictionary shorter than 8 bytes",
            ));
        }
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != DICT_MAGIC {
            return Err(Error::DictionaryCorrupted(
                "invalid formatted dictionary magic",
            ));
        }
        let dict_id = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if dict_id == 0 {
            return Err(Error::DictionaryCorrupted(
                "formatted dictionary ID cannot be 0",
            ));
        }

        let mut pos = 8usize;
        let (huf, huf_used) = HuffmanTable::decode_description(&bytes[pos..])
            .map_err(|_| Error::DictionaryCorrupted("invalid dictionary Huffman table"))?;
        pos += huf_used;

        // Dictionary order per RFC 8878 Section 5: Offsets, Match_Lengths, Literal_Lengths.
        let (of_table, of_used) =
            FseTable::decode_header(&bytes[pos..], OF_MAX_CODE, OF_MAX_TABLELOG)
                .map_err(|_| Error::DictionaryCorrupted("invalid dictionary OF FSE table"))?;
        pos += of_used;

        let (ml_table, ml_used) =
            FseTable::decode_header(&bytes[pos..], ML_MAX_CODE, LL_ML_MAX_TABLELOG)
                .map_err(|_| Error::DictionaryCorrupted("invalid dictionary ML FSE table"))?;
        pos += ml_used;

        let (ll_table, ll_used) =
            FseTable::decode_header(&bytes[pos..], LL_MAX_CODE, LL_ML_MAX_TABLELOG)
                .map_err(|_| Error::DictionaryCorrupted("invalid dictionary LL FSE table"))?;
        pos += ll_used;

        if bytes.len() < pos + 12 {
            return Err(Error::DictionaryCorrupted(
                "truncated dictionary repeat offsets",
            ));
        }
        let r0 = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let r1 = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        let r2 = u32::from_le_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
        ]);
        pos += 12;

        let content = bytes[pos..].to_vec();
        for r in [r0, r1, r2] {
            if r == 0 || (r as usize) > content.len() {
                return Err(Error::DictionaryCorrupted(
                    "dictionary repeat offset out of content bounds",
                ));
            }
        }

        Ok(Self {
            dict_id,
            content,
            huffman: Some(huf),
            seq_tables: SequenceTables {
                ll: Some(ll_table),
                of: Some(of_table),
                ml: Some(ml_table),
            },
            rep_offsets: [r0, r1, r2],
        })
    }

    /// Returns the dictionary ID (`0` for raw-content dictionaries).
    #[must_use]
    pub fn dict_id(&self) -> u32 {
        self.dict_id
    }

    /// Returns the dictionary prefix content bytes.
    #[must_use]
    pub fn content(&self) -> &[u8] {
        &self.content
    }

    /// Returns the preloaded Huffman table if this is a formatted dictionary.
    #[must_use]
    pub fn huffman(&self) -> Option<&HuffmanTable> {
        self.huffman.as_ref()
    }

    /// Returns the preloaded sequence FSE tables.
    #[must_use]
    pub fn seq_tables(&self) -> &SequenceTables {
        &self.seq_tables
    }

    /// Returns the initial repeat offsets (`[1, 4, 8]` for raw dictionaries).
    #[must_use]
    pub fn rep_offsets(&self) -> [u32; 3] {
        self.rep_offsets
    }
}

/// Extracts the dictionary ID from raw dictionary bytes, matching `ZSTD_getDictID_fromDict`
/// (`0` if not a formatted dictionary or too short).
#[must_use]
pub fn dict_id_from_bytes(dict: &[u8]) -> u32 {
    if dict.len() < 8 {
        return 0;
    }
    let magic = u32::from_le_bytes([dict[0], dict[1], dict[2], dict[3]]);
    if magic != DICT_MAGIC {
        return 0;
    }
    u32::from_le_bytes([dict[4], dict[5], dict[6], dict[7]])
}
