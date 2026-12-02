// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Classic TIFF and `BigTIFF` IFD reader, writer, `SubIFD` tree
//! navigator, COG deferred strile writer, and cycle/bomb defense.

pub mod reader;
pub mod striles;
pub mod tree;
pub mod types;
pub mod writer;

pub use reader::{read_ifd_at, read_ifd_link_info, scan_ifd_chain};
pub use striles::{StrileKind, apply_deferred_strile_placeholders, patch_strile_arrays_in_place};
pub use tree::{IfdFile, IfdNode, IfdNodeSpec, read_ifd_tree, write_ifd_tree};
pub use types::{
    ContainerFormat, DuplicateTagPolicy, Ifd, IfdEntry, IfdReadOptions, ParsedIfd, RawIfdEntry,
    TagValue, align_even, tag,
};
pub use writer::{EntryWriteRecord, WrittenIfd, try_update_ifd_in_place, write_ifd_at};

pub use crate::io::MemIo;
