// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Complete TIFF tag registry, all 18 `TIFFDataType`s, custom/anonymous tags,
//! typed `TagValue` storage, and `print_directory` formatter.

pub mod catalog;
pub mod print;
pub mod registry;
pub mod types;
pub mod values;

pub use catalog::tag_ids;
pub use print::{PrintFlags, format_directory, print_directory};
pub use registry::{
    FieldRegistry, TagExtenderCallback, TagExtenderChain, global_tag_extender,
    set_global_tag_extender,
};
pub use types::{
    ALL_DATA_TYPES, CatalogGroup, FieldCount, FieldDomain, FieldInfo, HeaderKind, Result,
    SetGetType, TiffDataType, TiffError, can_promote_on_read, container_write_type, entry_byte_len,
    field_bits, fits_inline, is_floating_point, is_rational, is_signed_integer,
    is_unsigned_integer, is_valid_in_container, tiff_data_type_name, tiff_data_width,
    tiff_data_width_raw,
};
pub use values::{
    FieldArg, IntoFieldValue, PerSampleMode, Rational, SRational, TagStore, TagValue,
    encode_multi_ascii, encode_single_ascii, parse_multi_ascii, parse_single_ascii,
};
