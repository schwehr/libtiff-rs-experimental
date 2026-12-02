// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Classic TIFF, `BigTIFF`, and MDI container, IFD/tag engine,
//! strip/tile geometry, sample packing & predictors, built-in codecs,
//! colorimetry, and `TIFFRGBAImage` raster pipeline.

#![forbid(unsafe_code)]

pub mod codec_bridge;
pub mod codecs;
pub mod color;
pub mod common;
pub mod error;
pub mod header;
pub mod ifd;
pub mod io;
pub mod math;
pub mod predictor;
pub mod raster_io;
pub mod rgba;
pub mod samples;
pub mod strile;
pub mod tag_sync;
pub mod tags;

pub use codec_bridge::{
    BasicCodecAdapter, CcittTiffCodec, CodecOptionValue, PixarLogTiffCodec, RasterCodec,
    RasterCodecFactory, RasterCodecRegistry, SgiLogTiffCodec,
};
pub use codecs::ccitt::{
    CcittDecodeReport, CcittDecoder, CcittEncoder, CcittOptions, CcittScheme, CleanFaxData,
    FaxFillFunc, FaxMode, Group3Options, Group4Options, default_fill_runs,
};
pub use codecs::pixarlog::{
    PixarLogCodec, PixarLogDataFmt, PixarLogOptions, eleven_bit_to_float, float_to_11bit,
    u8_to_11bit, u16_to_11bit,
};
pub use codecs::sgilog::{
    SgiLogCodec, SgiLogDataFmt, SgiLogEncode, SgiLogOptions, SgiLogScheme, log_l10_from_y,
    log_l10_to_y, log_l16_from_y, log_l16_to_y, log_luv24_from_xyz, log_luv24_to_xyz,
    log_luv32_from_xyz, log_luv32_to_xyz, uv_decode, uv_encode, xyz_to_rgb24,
};
pub use codecs::{
    BUILTIN_SCHEMES, Codec, CodecFactory, CodecInfo, CodecParams, CodecRegistry, DeflateCodec,
    DumpModeCodec, EXTERNAL_CODEC_SPECS, ExternalCodecFactory, JbigCodec, JpegCodec, LercCodec,
    LzmaCodec, LzwCodec, LzwDecodeMode, NextCodec, NoopPredictor, OjpegCodec, PackBitsCodec,
    PredictedCodec, PredictorHook, ThunderScanCodec, WebpCodec, ZstdCodec, deflate, jbig, jpeg,
    lerc, lzma, ojpeg, prepare_ojpeg_from_file, register_external_codecs,
    register_external_codecs_on_file, webp, zstd,
};
pub use color::{
    CIELAB_TABLE_RANGE, CieLabToRgb, ColorMap, D50_WHITE, D65_WHITE, ItuLabDecode, LabEncoding,
    PaletteKind, PaletteTable, PaletteWarning, TiffDisplay, YCbCrConfig, YCbCrPositioning,
    YCbCrSubsampling, YCbCrToRgb, YCbCrUpsampleMode, white_point_xy_to_xyz,
};
pub use common::{
    AllocReservation, AllocTracker, ByteOrder, FillOrder, HeaderKind, OpenOptions,
    OwnedAllocReservation, Photometric, PlanarConfig, PredictorKind, SampleFormat, TiffDataType,
    TiffIo, compression,
};
pub use error::{Result, TiffError};
pub use header::{
    BIGTIFF_HEADER_LEN, BIGTIFF_OFFSET_SIZE, BIGTIFF_RESERVED, CLASSIC_HEADER_LEN,
    MAGIC_BIG_ENDIAN, MAGIC_LITTLE_ENDIAN, MAGIC_MDI_BIG_ENDIAN, MAGIC_MDI_LITTLE_ENDIAN,
    MDI_HEADER_LEN, TIFF_VERSION_BIG, TIFF_VERSION_CLASSIC, TiffHeader,
};
pub use ifd::{
    ContainerFormat, DuplicateTagPolicy, EntryWriteRecord, Ifd, IfdEntry, IfdFile, IfdNode,
    IfdNodeSpec, IfdReadOptions, ParsedIfd, RawIfdEntry, StrileKind, TagValue as IfdTagValue,
    WrittenIfd, align_even, apply_deferred_strile_placeholders, patch_strile_arrays_in_place,
    read_ifd_at, read_ifd_link_info, read_ifd_tree, scan_ifd_chain, try_update_ifd_in_place,
    write_ifd_at, write_ifd_tree,
};
pub use io::{
    CustomIo, FaultTrigger, FaultyIo, FaultyStats, FileIo, MemIo, checked_range, checked_subslice,
    checked_subslice_mut, read_exact_at, read_exact_loop, view_or_read, write_all_loop,
};
pub use math::{
    BudgetedBuffer, add_ssize, add64, align_up_u64, alloc_budgeted_bytes, cast_isize_to_usize,
    cast_u64_to_isize, cast_u64_to_u32, cast_u64_to_usize, cast_usize_to_isize, cast_usize_to_u32,
    cast_usize_to_u64, check_alloc_budget, check_decompression_budget, checked_alloc_size,
    checked_array_bytes, clamp_f64_to_u32, compute_bit_offset, compute_row_offset,
    compute_row_size64, how_many_u64, multiply_ssize, multiply32, multiply64,
    validate_open_options, validated_tracker,
};
pub use predictor::{
    PredictorSpec, decode_fp_predictor, decode_fp_predictor_with_level, decode_horizontal_subbyte,
    decode_horizontal_u8, decode_horizontal_u8_with_level, decode_horizontal_u16,
    decode_horizontal_u16_with_level, decode_horizontal_u32, decode_horizontal_u32_with_level,
    decode_horizontal_u64, decode_row_file_order, decode_stream_to_host_row,
    decode_stream_to_host_strip, decode_strip_file_order, encode_fp_predictor,
    encode_fp_predictor_with_level, encode_horizontal_subbyte, encode_horizontal_u8,
    encode_horizontal_u8_with_level, encode_horizontal_u16, encode_horizontal_u16_with_level,
    encode_horizontal_u32, encode_horizontal_u32_with_level, encode_horizontal_u64,
    encode_row_file_order, encode_row_host_to_stream, encode_strip_file_order,
    encode_strip_host_to_stream,
};
pub use raster_io::TiffFile;
pub use rgba::{
    AbgrBufferSink, AlphaPolicy, ExtraSample, Orientation, PixelSink, RasterSource, RawPutHook,
    RgbaImage, RgbaImageHeader, RgbaImageReader, abgr_to_rgba_bytes, bitdepth_16_to_8, cmyk_to_rgb,
    pack_abgr, read_rgba_image_oriented, read_rgba_image_oriented_into, read_rgba_image_with_sink,
    read_rgba_strip, read_rgba_tile, read_rgba_tile_clipped, read_rgba_tile_padded, rgba_image_ok,
    rgba_image_ok_with_ink_set, transform_orientation, ua_to_aa, ua_to_aa_lut, unpack_abgr,
};
pub use samples::{
    SampleValue, apply_fill_order, apply_fill_order_with_level, bit_rev_table, decode_row_to_f64,
    decode_row_to_values, encode_values_to_row, f16_to_f32, f16_to_f64, f32_to_f16, f32_to_fp24,
    f64_to_f16, f64_to_fp24, fp24_to_f32, fp24_to_f64, mask_i64_to_u64, pack_row_u8, pack_row_u16,
    pack_row_u32, pack_row_u64, pack_rows_u64, reverse_bits, reverse_bits_with_level, row_byte_len,
    row_byte_len_for_format, sample_to_u8_normalized, sample_to_u16_normalized, sign_extend_u64,
    swab_sample_bytes, swab_triples, swab_u16, swab_u16_with_level, swab_u32, swab_u32_with_level,
    swab_u64, swab_u64_with_level, unpack_row_u8, unpack_row_u16, unpack_row_u32, unpack_row_u64,
    unpack_rows_u64,
};
pub use strile::{
    INVALID_STRILE_SIZE, OpenModeInfo, ROWSPERSTRIP_UNSET, STRIP_SIZE_DEFAULT, StrileArrays,
    StrileLayout, StrileState, TILE_ROUNDUP, TILE_SIZE_DEFAULT, checked_u64_to_tmsize,
    clamp_u64_to_tmsize, clamp_u64_to_tmsize_32, parse_strip_chop_mode,
};
pub use tag_sync::RasterOpenMode;
pub use tags::{
    ALL_DATA_TYPES, CatalogGroup, FieldArg, FieldCount, FieldDomain, FieldInfo, FieldRegistry,
    IntoFieldValue, PerSampleMode, PrintFlags, Rational, SRational, SetGetType,
    TagExtenderCallback, TagExtenderChain, TagStore, TagValue, can_promote_on_read,
    container_write_type, encode_multi_ascii, encode_single_ascii, entry_byte_len, field_bits,
    fits_inline, format_directory, global_tag_extender, is_floating_point, is_rational,
    is_signed_integer, is_unsigned_integer, is_valid_in_container, parse_multi_ascii,
    parse_single_ascii, print_directory, set_global_tag_extender, tag_ids, tiff_data_type_name,
    tiff_data_width, tiff_data_width_raw,
};
pub use tiff_simd::SimdLevel;
