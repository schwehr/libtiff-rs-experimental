// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust TIFF codec trait framework, overridable codec registry, and built-in
//! codecs for all 21 TIFF compression schemes (`None`, `CCITT`, `LZW`, `OJPEG`,
//! `JPEG`, `AdobeDeflate`/`Deflate`, `NeXT`, `PackBits`, `ThunderScan`, `PixarLog`,
//! `JBIG`, `SGILog`/`SGILog24`, `LERC`, `LZMA`, `ZSTD`, and `WEBP`).

pub mod ccitt;
pub mod deflate;
pub mod dump;
pub mod jbig;
pub mod jpeg;
pub mod lerc;
pub mod lzma;
pub mod lzw;
pub mod next;
pub mod ojpeg;
pub mod packbits;
pub mod pixarlog;
pub mod registry;
pub mod sgilog;
pub mod thunderscan;
pub mod webp;
pub mod zstd;

use core::fmt::Display;
use std::sync::Arc;

use crate::codec_bridge::{RasterCodec, RasterCodecRegistry};
use crate::common::{
    AllocTracker, ByteOrder, FillOrder, OpenOptions, OwnedAllocReservation, Photometric,
    PlanarConfig, PredictorKind, Result, SampleFormat, TiffError, TiffIo, compression,
};
use crate::raster_io::TiffFile;

pub use deflate::DeflateCodec;
pub use dump::DumpModeCodec;
pub use jbig::JbigCodec;
pub use jpeg::JpegCodec;
pub use lerc::LercCodec;
pub use lzma::LzmaCodec;
pub use lzw::{LzwCodec, LzwDecodeMode};
pub use next::NextCodec;
pub use ojpeg::{OjpegCodec, prepare_ojpeg_from_file};
pub use packbits::PackBitsCodec;
pub use registry::{BUILTIN_SCHEMES, CodecFactory, CodecInfo, CodecRegistry};
pub use thunderscan::ThunderScanCodec;
pub use webp::WebpCodec;
pub use zstd::ZstdCodec;

/// Factory function type constructing an external [`RasterCodec`].
pub type ExternalCodecFactory = fn() -> Box<dyn RasterCodec>;

/// All external compression schemes registered by [`register_external_codecs`]:
/// `(scheme_id, canonical_name, factory)`.
pub const EXTERNAL_CODEC_SPECS: &[(u16, &str, ExternalCodecFactory)] = &[
    (compression::OJPEG, "Old-style JPEG", || {
        Box::new(OjpegCodec::new())
    }),
    (compression::JPEG, "JPEG", || Box::new(JpegCodec::new())),
    (compression::ADOBE_DEFLATE, "AdobeDeflate", || {
        Box::new(DeflateCodec::adobe_deflate())
    }),
    (compression::DEFLATE, "Deflate", || {
        Box::new(DeflateCodec::legacy_deflate())
    }),
    (compression::JBIG, "ISO JBIG", || Box::new(JbigCodec::new())),
    (compression::LERC, "LERC", || Box::new(LercCodec::new())),
    (compression::LZMA, "LZMA", || Box::new(LzmaCodec::new())),
    (compression::ZSTD, "ZSTD", || Box::new(ZstdCodec::new())),
    (compression::WEBP, "WEBP", || Box::new(WebpCodec::new())),
];

/// Registers all 9 external pure-Rust codecs (`OJPEG`, `JPEG`, `AdobeDeflate`, `Deflate`,
/// `ISO JBIG`, `LERC`, `LZMA`, `ZSTD`, `WEBP`) onto `registry`.
pub fn register_external_codecs(registry: &mut RasterCodecRegistry) {
    for &(scheme, name, factory) in EXTERNAL_CODEC_SPECS {
        registry.register_raster_codec(scheme, name, factory);
    }
}

/// Registers all 9 external pure-Rust codecs directly onto an open [`TiffFile`].
pub fn register_external_codecs_on_file<I: TiffIo>(file: &mut TiffFile<I>) {
    for &(scheme, name, factory) in EXTERNAL_CODEC_SPECS {
        file.register_raster_codec(scheme, name, factory);
    }
}

/// Image, strip/tile geometry, and resource-limit parameters supplied to [`Codec`] methods.
#[derive(Debug, Clone)]
pub struct CodecParams {
    /// Numeric `Compression` (`259`) scheme ID.
    pub compression: u16,
    /// Full image width in pixels (`ImageWidth`, tag `256`).
    pub image_width: u32,
    /// Full image height in scanlines (`ImageLength`, tag `257`).
    pub image_length: u32,
    /// Scanlines per strip (`RowsPerStrip`, tag `278`).
    pub rows_per_strip: u32,
    /// Tile width in pixels (`TileWidth`, tag `322`, `0` when stripped).
    pub tile_width: u32,
    /// Tile height in scanlines (`TileLength`, tag `323`, `0` when stripped).
    pub tile_length: u32,
    /// `true` when encoding/decoding tiles rather than strips.
    pub is_tiled: bool,
    /// Bits per sample (`BitsPerSample`, tag `258`).
    pub bits_per_sample: u16,
    /// Samples per pixel (`SamplesPerPixel`, tag `277`).
    pub samples_per_pixel: u16,
    /// Planar sample layout (`PlanarConfiguration`, tag `284`).
    pub planar_config: PlanarConfig,
    /// Bit ordering within bytes (`FillOrder`, tag `266`).
    pub fill_order: FillOrder,
    /// File endianness (`II` or `MM`).
    pub byte_order: ByteOrder,
    /// Color interpretation (`PhotometricInterpretation`, tag `262`).
    pub photometric: Photometric,
    /// Sample numeric interpretation (`SampleFormat`, tag `339`).
    pub sample_format: SampleFormat,
    /// Differencing predictor (`Predictor`, tag `317`).
    pub predictor: PredictorKind,
    /// Uncompressed bytes per scanline or tile row (`0` means auto-compute from geometry).
    pub row_bytes: usize,
    /// Resource caps (`max_single_mem_alloc`, `max_compression_ratio`, etc.).
    pub open_options: OpenOptions,
    /// Optional shared [`AllocTracker`] propagated from the owning [`TiffFile`].
    pub alloc_tracker: Option<Arc<AllocTracker>>,
}

impl PartialEq for CodecParams {
    fn eq(&self, other: &Self) -> bool {
        self.compression == other.compression
            && self.image_width == other.image_width
            && self.image_length == other.image_length
            && self.rows_per_strip == other.rows_per_strip
            && self.tile_width == other.tile_width
            && self.tile_length == other.tile_length
            && self.is_tiled == other.is_tiled
            && self.bits_per_sample == other.bits_per_sample
            && self.samples_per_pixel == other.samples_per_pixel
            && self.planar_config == other.planar_config
            && self.fill_order == other.fill_order
            && self.byte_order == other.byte_order
            && self.photometric == other.photometric
            && self.sample_format == other.sample_format
            && self.predictor == other.predictor
            && self.row_bytes == other.row_bytes
            && self.open_options == other.open_options
    }
}

impl Default for CodecParams {
    fn default() -> Self {
        Self {
            compression: compression::NONE,
            image_width: 1,
            image_length: 1,
            rows_per_strip: 1,
            tile_width: 0,
            tile_length: 0,
            is_tiled: false,
            bits_per_sample: 8,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Contig,
            fill_order: FillOrder::Msb2Lsb,
            byte_order: ByteOrder::native(),
            photometric: Photometric::MinIsBlack,
            sample_format: SampleFormat::Uint,
            predictor: PredictorKind::None,
            row_bytes: 1,
            open_options: OpenOptions::default(),
            alloc_tracker: None,
        }
    }
}

impl CodecParams {
    /// Creates strip-oriented [`CodecParams`] and computes `row_bytes` with checked arithmetic.
    pub fn for_strip(
        compression: u16,
        image_width: u32,
        image_length: u32,
        bits_per_sample: u16,
        samples_per_pixel: u16,
    ) -> Result<Self> {
        let mut params = Self {
            compression,
            image_width,
            image_length,
            rows_per_strip: image_length.max(1),
            tile_width: 0,
            tile_length: 0,
            is_tiled: false,
            bits_per_sample,
            samples_per_pixel,
            row_bytes: 0,
            ..Self::default()
        };
        params.row_bytes = params.computed_row_bytes()?;
        Ok(params)
    }

    /// Creates tile-oriented [`CodecParams`] and computes `row_bytes` with checked arithmetic.
    pub fn for_tile(
        compression: u16,
        tile_width: u32,
        tile_length: u32,
        bits_per_sample: u16,
        samples_per_pixel: u16,
    ) -> Result<Self> {
        let mut params = Self {
            compression,
            image_width: tile_width,
            image_length: tile_length,
            rows_per_strip: 0,
            tile_width,
            tile_length,
            is_tiled: true,
            bits_per_sample,
            samples_per_pixel,
            row_bytes: 0,
            ..Self::default()
        };
        params.row_bytes = params.computed_row_bytes()?;
        Ok(params)
    }

    /// Updates `planar_config` and recomputes `row_bytes` accordingly.
    pub fn with_planar_config(mut self, planar_config: PlanarConfig) -> Result<Self> {
        self.planar_config = planar_config;
        self.row_bytes = self.computed_row_bytes()?;
        Ok(self)
    }

    /// Returns the pixel width of one decoded/encoded row (`tile_width` if tiled, else `image_width`).
    #[must_use]
    pub const fn effective_row_width(&self) -> u32 {
        if self.is_tiled {
            self.tile_width
        } else {
            self.image_width
        }
    }

    /// Returns the number of samples packed sequentially in one row of one strip/tile plane.
    #[must_use]
    pub const fn row_samples_per_pixel(&self) -> u16 {
        match self.planar_config {
            PlanarConfig::Contig => self.samples_per_pixel,
            PlanarConfig::Separate => 1,
        }
    }

    /// Computes uncompressed byte width of a single scanline or tile row using checked arithmetic.
    pub fn computed_row_bytes(&self) -> Result<usize> {
        let width = u64::from(self.effective_row_width());
        let spp = u64::from(self.row_samples_per_pixel());
        let bps = u64::from(self.bits_per_sample);
        if bps == 0 || spp == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "bits_per_sample and samples_per_pixel must be non-zero",
            )));
        }
        // `(u32::MAX as u64) * (u16::MAX as u64) * (u16::MAX as u64) + 7 < u64::MAX`.
        let bits = width * spp * bps;
        let bytes = bits.div_ceil(8);
        #[cfg(target_pointer_width = "64")]
        #[allow(clippy::cast_possible_truncation)]
        let row_bytes = bytes as usize;
        #[cfg(not(target_pointer_width = "64"))]
        let row_bytes = usize::try_from(bytes)
            .map_err(|_| TiffError::Overflow("CodecParams::computed_row_bytes"))?;
        Ok(row_bytes)
    }

    /// Returns explicit `row_bytes` if non-zero, otherwise falls back to [`Self::computed_row_bytes`].
    pub fn effective_row_bytes(&self) -> Result<usize> {
        if self.row_bytes > 0 {
            Ok(self.row_bytes)
        } else {
            self.computed_row_bytes()
        }
    }

    /// Returns the shared [`AllocTracker`] attached to these params, or constructs one from `open_options`.
    pub fn resolved_tracker(&self) -> Result<Arc<AllocTracker>> {
        if let Some(tracker) = &self.alloc_tracker {
            Ok(Arc::clone(tracker))
        } else {
            Ok(Arc::new(AllocTracker::try_new(&self.open_options)?))
        }
    }

    fn check_budget_on_tracker(
        tracker: &AllocTracker,
        compressed_len: usize,
        uncompressed_len: usize,
    ) -> Result<()> {
        #[cfg(target_pointer_width = "64")]
        let (unc, cmp) = (uncompressed_len as u64, compressed_len as u64);
        #[cfg(not(target_pointer_width = "64"))]
        let (unc, cmp) = (
            u64::try_from(uncompressed_len).map_err(|_| TiffError::Overflow("uncompressed_len"))?,
            u64::try_from(compressed_len).map_err(|_| TiffError::Overflow("compressed_len"))?,
        );
        let _reservation = tracker.try_alloc(unc)?;
        tracker.check_decompression_ratio(cmp, unc)?;
        Ok(())
    }

    pub(crate) fn resolve_with_decompression_budget(
        &self,
        compressed_len: usize,
        uncompressed_len: usize,
    ) -> Result<Arc<AllocTracker>> {
        if let Some(tracker) = &self.alloc_tracker {
            self.check_decompression_budget(compressed_len, uncompressed_len)?;
            Ok(Arc::clone(tracker))
        } else {
            let tracker = Arc::new(AllocTracker::try_new(&self.open_options)?);
            Self::check_budget_on_tracker(&tracker, compressed_len, uncompressed_len)?;
            Ok(tracker)
        }
    }

    /// Validates `uncompressed_len` against `OpenOptions` single-allocation, cumulative-allocation,
    /// and compression-ratio limits.
    pub fn check_decompression_budget(
        &self,
        compressed_len: usize,
        uncompressed_len: usize,
    ) -> Result<()> {
        let tracker = AllocTracker::try_new(&self.open_options)?;
        Self::check_budget_on_tracker(&tracker, compressed_len, uncompressed_len)
    }
}

/// Core TIFF strip/tile compression and decompression codec interface.
pub trait Codec: Send + Sync {
    /// Human-readable canonical codec name (e.g., `"None"`, `"PackBits"`, `"LZW"`).
    fn name(&self) -> &str;

    /// Numeric `Compression` (`259`) scheme identifier.
    fn scheme(&self) -> u16;

    /// Returns `true` when encoding is supported (`false` for decode-only codecs).
    fn is_encode_supported(&self) -> bool {
        true
    }

    /// Returns `true` when this codec supports horizontal/floating-point TIFF `Predictor` filtering.
    fn supports_predictor(&self) -> bool {
        false
    }

    /// Configures decoder state for a directory / strip-or-tile geometry.
    fn setup_decode(&mut self, params: &CodecParams) -> Result<()>;

    /// Resets per-strip/per-tile decoder state before decoding `sample_plane`.
    fn pre_decode(&mut self, params: &CodecParams, sample_plane: u16) -> Result<()>;

    /// Decodes a compressed strip or tile from `input` into `output`, returning bytes written.
    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize>;

    /// Configures encoder state for a directory / strip-or-tile geometry.
    fn setup_encode(&mut self, params: &CodecParams) -> Result<()>;

    /// Resets per-strip/per-tile encoder state before encoding `sample_plane`.
    fn pre_encode(&mut self, params: &CodecParams, sample_plane: u16) -> Result<()>;

    /// Encodes an uncompressed strip or tile from `input` into `output`.
    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()>;

    /// Finalizes the encoded strip/tile stream (e.g., flushing trailing bits and `EOI`).
    fn post_encode(&mut self, params: &CodecParams, output: &mut Vec<u8>) -> Result<()>;

    /// Inspects a raw JPEG/OJPEG strip or tile header for SOF subsampling factors `[horiz, vert]`.
    fn inspect_sof_subsampling(&self, _data: &[u8]) -> Option<[u16; 2]> {
        None
    }

    /// Releases internal buffers and resets codec state.
    fn cleanup(&mut self);
}

/// Hook interface allowing horizontal/floating-point predictors (`Predictor = 1, 2, 3`)
/// to wrap any [`Codec`] in the encode/decode pipeline.
pub trait PredictorHook: Send + Sync {
    /// Validates and initializes predictor state for decoding.
    fn setup_decode(&mut self, params: &CodecParams) -> Result<()>;

    /// Validates and initializes predictor state for encoding.
    fn setup_encode(&mut self, params: &CodecParams) -> Result<()>;

    /// Inverse-predicts decoded raster bytes in place.
    fn decode_predict(&mut self, params: &CodecParams, data: &mut [u8]) -> Result<()>;

    /// Forward-predicts uncompressed raster bytes in place prior to compression.
    fn encode_predict(&mut self, params: &CodecParams, data: &mut [u8]) -> Result<()>;

    /// Releases any predictor scratch buffers.
    fn cleanup(&mut self);
}

/// Identity [`PredictorHook`] supporting `Predictor = 1` (`PredictorKind::None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopPredictor;

impl PredictorHook for NoopPredictor {
    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        if params.predictor != PredictorKind::None {
            return Err(TiffError::InvalidParameter(format!(
                "NoopPredictor requires Predictor=None, got {:?}",
                params.predictor
            )));
        }
        Ok(())
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        if params.predictor != PredictorKind::None {
            return Err(TiffError::InvalidParameter(format!(
                "NoopPredictor requires Predictor=None, got {:?}",
                params.predictor
            )));
        }
        Ok(())
    }

    fn decode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn encode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {}
}

/// Decorator composing a [`Codec`] with a [`PredictorHook`], applying forward prediction
/// before encoding and inverse prediction after decoding.
pub struct PredictedCodec<C, P> {
    codec: C,
    predictor: P,
    scratch: Vec<u8>,
    decode_ready: bool,
    encode_ready: bool,
}

impl<C: Codec, P: PredictorHook> PredictedCodec<C, P> {
    /// Wraps `codec` with `predictor`.
    #[must_use]
    pub const fn new(codec: C, predictor: P) -> Self {
        Self {
            codec,
            predictor,
            scratch: Vec::new(),
            decode_ready: false,
            encode_ready: false,
        }
    }

    /// Returns a shared reference to the inner codec.
    #[must_use]
    pub const fn inner_codec(&self) -> &C {
        &self.codec
    }

    /// Returns a mutable reference to the inner predictor.
    #[must_use]
    pub const fn predictor_mut(&mut self) -> &mut P {
        &mut self.predictor
    }
}

impl<C: Codec, P: PredictorHook> Codec for PredictedCodec<C, P> {
    fn name(&self) -> &str {
        self.codec.name()
    }

    fn scheme(&self) -> u16 {
        self.codec.scheme()
    }

    fn is_encode_supported(&self) -> bool {
        self.codec.is_encode_supported()
    }

    fn supports_predictor(&self) -> bool {
        self.codec.supports_predictor()
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        self.decode_ready = false;
        self.codec.setup_decode(params)?;
        if let Err(err) = self.predictor.setup_decode(params) {
            self.codec.cleanup();
            return Err(err);
        }
        self.decode_ready = true;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        self.codec.pre_decode(params, sample_plane)
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "PredictedCodec::setup_decode must be called before decoding",
            )));
        }
        let decoded = self.codec.decode_strip_or_tile(params, input, output)?;
        self.predictor
            .decode_predict(params, &mut output[..decoded])?;
        Ok(decoded)
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        self.encode_ready = false;
        self.codec.setup_encode(params)?;
        if let Err(err) = self.predictor.setup_encode(params) {
            self.codec.cleanup();
            return Err(err);
        }
        self.encode_ready = true;
        Ok(())
    }

    fn pre_encode(&mut self, params: &CodecParams, sample_plane: u16) -> Result<()> {
        if !self.encode_ready {
            self.setup_encode(params)?;
        }
        self.codec.pre_encode(params, sample_plane)
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        if !self.encode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "PredictedCodec::setup_encode must be called before encoding",
            )));
        }
        if params.predictor == PredictorKind::None {
            return self.codec.encode_strip_or_tile(params, input, output);
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(input);
        self.predictor.encode_predict(params, &mut self.scratch)?;
        self.codec
            .encode_strip_or_tile(params, &self.scratch, output)
    }

    fn post_encode(&mut self, params: &CodecParams, output: &mut Vec<u8>) -> Result<()> {
        if !self.encode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "PredictedCodec::setup_encode must be called before post_encode",
            )));
        }
        self.codec.post_encode(params, output)
    }

    fn inspect_sof_subsampling(&self, data: &[u8]) -> Option<[u16; 2]> {
        self.codec.inspect_sof_subsampling(data)
    }

    fn cleanup(&mut self) {
        self.codec.cleanup();
        self.predictor.cleanup();
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.decode_ready = false;
        self.encode_ready = false;
    }
}

pub(crate) fn map_codec_err(context: &str, err: impl Display) -> TiffError {
    TiffError::CodecError(format!("{context}: {err}"))
}

pub(crate) fn lift_codec<T, E: Display>(
    res: core::result::Result<T, E>,
    context: &str,
) -> Result<T> {
    match res {
        Ok(v) => Ok(v),
        Err(e) => Err(map_codec_err(context, e)),
    }
}

/// Reserves capacity in `vec` for at least `additional` more elements, mapping allocation
/// errors into [`TiffError::CodecError`].
pub(crate) fn try_reserve_codec<T>(
    vec: &mut Vec<T>,
    additional: usize,
    exact: bool,
    context: &str,
) -> Result<()> {
    let res = if exact {
        vec.try_reserve_exact(additional)
    } else {
        vec.try_reserve(additional)
    };
    lift_codec(res, context)
}

pub(crate) fn reserve_exact_tracked_with_tracker(
    buf: &mut Vec<u8>,
    res: &mut OwnedAllocReservation,
    target_len: usize,
    params: &CodecParams,
) -> Result<()> {
    let desired = buf.capacity().max(target_len);
    let desired_u64 = u64::try_from(desired).unwrap_or(u64::MAX);
    res.resize(desired_u64)?;
    if target_len > buf.capacity() {
        let extra = target_len - buf.len();
        if buf.try_reserve_exact(extra).is_err() {
            return Err(TiffError::AllocationLimitExceeded {
                requested: desired_u64,
                limit: params.open_options.max_single_mem_alloc.unwrap_or(u64::MAX),
            });
        }
        let actual_u64 = u64::try_from(buf.capacity()).unwrap_or(u64::MAX);
        res.resize(actual_u64).unwrap_or(());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn reserve_exact_tracked(
    buf: &mut Vec<u8>,
    res: &mut Option<OwnedAllocReservation>,
    target_len: usize,
    params: &CodecParams,
) -> Result<()> {
    let tracker = params.resolved_tracker()?;
    let r = res.get_or_insert_with(|| OwnedAllocReservation::zero(tracker));
    reserve_exact_tracked_with_tracker(buf, r, target_len, params)
}

pub(crate) fn req_i32(
    value: &crate::codec_bridge::CodecOptionValue,
    tag_name: &str,
) -> Result<i32> {
    use crate::codec_bridge::CodecOptionValue;
    match value {
        CodecOptionValue::I32(v) => Ok(*v),
        CodecOptionValue::U32(v) => match i32::try_from(*v) {
            Ok(x) => Ok(x),
            Err(_) => Err(TiffError::InvalidParameter(format!(
                "{tag_name} u32 overflow"
            ))),
        },
        CodecOptionValue::U64(v) => match i32::try_from(*v) {
            Ok(x) => Ok(x),
            Err(_) => Err(TiffError::InvalidParameter(format!(
                "{tag_name} u64 overflow"
            ))),
        },
        _ => Err(TiffError::InvalidParameter(format!(
            "{tag_name} expects integer"
        ))),
    }
}

pub(crate) fn req_u32(
    value: &crate::codec_bridge::CodecOptionValue,
    tag_name: &str,
) -> Result<u32> {
    use crate::codec_bridge::CodecOptionValue;
    match value {
        CodecOptionValue::U32(v) => Ok(*v),
        CodecOptionValue::I32(v) => match u32::try_from(*v) {
            Ok(x) => Ok(x),
            Err(_) => Err(TiffError::InvalidParameter(format!(
                "{tag_name} negative integer"
            ))),
        },
        CodecOptionValue::U64(v) => match u32::try_from(*v) {
            Ok(x) => Ok(x),
            Err(_) => Err(TiffError::InvalidParameter(format!(
                "{tag_name} u64 overflow"
            ))),
        },
        _ => Err(TiffError::InvalidParameter(format!(
            "{tag_name} expects unsigned integer"
        ))),
    }
}

pub(crate) fn req_u32_bits(
    value: &crate::codec_bridge::CodecOptionValue,
    tag_name: &str,
) -> Result<u32> {
    use crate::codec_bridge::CodecOptionValue;
    match value {
        CodecOptionValue::U32(v) => Ok(*v),
        CodecOptionValue::I32(v) => Ok(v.cast_unsigned()),
        CodecOptionValue::U64(v) => match u32::try_from(*v) {
            Ok(x) => Ok(x),
            Err(_) => Err(TiffError::InvalidParameter(format!(
                "{tag_name} u64 overflow"
            ))),
        },
        _ => Err(TiffError::InvalidParameter(format!(
            "{tag_name} expects integer"
        ))),
    }
}

pub(crate) fn req_u64(
    value: &crate::codec_bridge::CodecOptionValue,
    tag_name: &str,
) -> Result<u64> {
    use crate::codec_bridge::CodecOptionValue;
    match value {
        CodecOptionValue::U64(v) => Ok(*v),
        CodecOptionValue::U32(v) => Ok(u64::from(*v)),
        CodecOptionValue::I32(v) => match u64::try_from(*v) {
            Ok(x) => Ok(x),
            Err(_) => Err(TiffError::InvalidParameter(format!(
                "{tag_name} negative integer"
            ))),
        },
        _ => Err(TiffError::InvalidParameter(format!(
            "{tag_name} expects u64"
        ))),
    }
}

pub(crate) fn req_bool_int(
    value: &crate::codec_bridge::CodecOptionValue,
    tag_name: &str,
) -> Result<bool> {
    Ok(req_i32(value, tag_name)? != 0)
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn req_f64(
    value: &crate::codec_bridge::CodecOptionValue,
    tag_name: &str,
) -> Result<f64> {
    use crate::codec_bridge::CodecOptionValue;
    match value {
        CodecOptionValue::F64(v) => Ok(*v),
        CodecOptionValue::I32(v) => Ok(f64::from(*v)),
        CodecOptionValue::U32(v) => Ok(f64::from(*v)),
        CodecOptionValue::U64(v) => Ok(*v as f64),
        _ => Err(TiffError::InvalidParameter(format!(
            "{tag_name} expects float"
        ))),
    }
}

pub(crate) fn strile_geometry(params: &CodecParams) -> Result<(u32, u32)> {
    if params.is_tiled {
        if params.tile_width == 0 || params.tile_length == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "tiled strile has zero tile width or length",
            )));
        }
        return Ok((params.tile_width, params.tile_length));
    }
    if params.image_width == 0 || params.image_length == 0 {
        return Err(TiffError::InvalidDimensions(String::from(
            "stripped image has zero width or length",
        )));
    }
    let max_rows = if params.rows_per_strip == 0 || params.rows_per_strip == u32::MAX {
        params.image_length
    } else {
        params.rows_per_strip.min(params.image_length)
    };
    Ok((params.image_width, max_rows))
}

pub(crate) fn checked_product3(a: usize, b: usize, c: usize, msg: &'static str) -> Result<usize> {
    match a.checked_mul(b).and_then(|v| v.checked_mul(c)) {
        Some(n) => Ok(n),
        None => Err(TiffError::Overflow(msg)),
    }
}

pub(crate) fn strip_actual_rows(
    is_tiled: bool,
    max_rows: u32,
    buf_len: usize,
    row_bytes: usize,
) -> Result<u32> {
    if row_bytes == 0 || !buf_len.is_multiple_of(row_bytes) {
        return Err(TiffError::InvalidDimensions(format!(
            "buffer length {buf_len} is not a multiple of row bytes {row_bytes}"
        )));
    }
    let rows_usize = buf_len / row_bytes;
    let max_usize = usize::try_from(max_rows).unwrap_or(usize::MAX);
    if is_tiled {
        if rows_usize != max_usize {
            return Err(TiffError::InvalidDimensions(format!(
                "tiled buffer rows {rows_usize} != expected TileLength {max_rows}"
            )));
        }
    } else if rows_usize == 0 || rows_usize > max_usize {
        return Err(TiffError::InvalidDimensions(format!(
            "strip row count {rows_usize} outside 1..={max_rows}"
        )));
    }
    Ok(u32::try_from(rows_usize).unwrap_or(max_rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::dump::DumpModeCodec;

    #[test]
    fn predicted_codec_enforces_setup_guards_and_lifts_output() {
        let mut pc = PredictedCodec::new(DumpModeCodec::new(), NoopPredictor);
        let params = CodecParams {
            image_width: 4,
            image_length: 1,
            rows_per_strip: 1,
            bits_per_sample: 8,
            samples_per_pixel: 1,
            predictor: PredictorKind::Horizontal,
            ..CodecParams::default()
        };
        let mut out = vec![0u8; 4];
        assert!(
            pc.decode_strip_or_tile(&params, &[1, 2, 3, 4], &mut out)
                .is_err()
        );
        assert!(pc.pre_decode(&params, 0).is_err());
        let mut enc_out = Vec::new();
        assert!(
            pc.encode_strip_or_tile(&params, &[1, 2, 3, 4], &mut enc_out)
                .is_err()
        );
        assert!(pc.pre_encode(&params, 0).is_err());
        assert!(pc.post_encode(&params, &mut enc_out).is_err());

        let mut ok_params = params;
        ok_params.predictor = PredictorKind::None;
        pc.pre_decode(&ok_params, 0).unwrap();
        assert_eq!(
            pc.decode_strip_or_tile(&ok_params, &[1, 2, 3, 4], &mut out)
                .unwrap(),
            4
        );
        pc.pre_encode(&ok_params, 0).unwrap();
        pc.encode_strip_or_tile(&ok_params, &[1, 2, 3, 4], &mut enc_out)
            .unwrap();
        assert_eq!(enc_out, vec![1, 2, 3, 4]);
        pc.post_encode(&ok_params, &mut enc_out).unwrap();
        pc.cleanup();
        assert!(
            pc.decode_strip_or_tile(&ok_params, &[1, 2, 3, 4], &mut out)
                .is_err()
        );

        assert!(DumpModeCodec::new().inspect_sof_subsampling(&[]).is_none());
        assert!(pc.inspect_sof_subsampling(&[]).is_none());
        let mut huge = Vec::new();
        let mut res = None;
        test_asserts::assert_alloc_limit(reserve_exact_tracked(
            &mut huge,
            &mut res,
            usize::MAX / 2,
            &ok_params,
        ));
        let mut small_buf = Vec::new();
        assert!(reserve_exact_tracked(&mut small_buf, &mut res, 16, &ok_params).is_ok());
        assert!(res.as_ref().is_some_and(|r| r.bytes() >= 16));

        let mut capped_params = ok_params;
        capped_params.open_options.max_single_mem_alloc = Some(8);
        let mut capped_buf = Vec::new();
        let mut capped_res = None;
        test_asserts::assert_alloc_limit_exact(
            reserve_exact_tracked(&mut capped_buf, &mut capped_res, 32, &capped_params),
            32,
            8,
        );
    }

    #[test]
    fn try_reserve_codec_and_codec_params_partial_eq() {
        let mut buf = Vec::<u8>::new();
        assert!(try_reserve_codec(&mut buf, 16, true, "exact ok").is_ok());
        assert!(buf.capacity() >= 16);
        assert!(try_reserve_codec(&mut buf, 32, false, "grow ok").is_ok());
        assert!(buf.capacity() >= 32);

        let err_exact = try_reserve_codec(&mut buf, usize::MAX, true, "exact oom").unwrap_err();
        assert!(matches!(err_exact, TiffError::CodecError(ref msg) if msg.contains("exact oom")));
        let err_grow = try_reserve_codec(&mut buf, usize::MAX, false, "grow oom").unwrap_err();
        assert!(matches!(err_grow, TiffError::CodecError(ref msg) if msg.contains("grow oom")));

        let base = CodecParams {
            byte_order: ByteOrder::Little,
            ..Default::default()
        };
        let mut same_diff_tracker = base.clone();
        same_diff_tracker.alloc_tracker =
            Some(Arc::new(AllocTracker::new(&OpenOptions::default())));
        assert_eq!(base, same_diff_tracker);

        let mut diff = base.clone();
        diff.compression = compression::LZW;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.image_width = 2;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.image_length = 2;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.rows_per_strip = 2;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.tile_width = 16;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.tile_length = 16;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.is_tiled = true;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.bits_per_sample = 16;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.samples_per_pixel = 3;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.planar_config = PlanarConfig::Separate;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.fill_order = FillOrder::Lsb2Msb;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.byte_order = ByteOrder::Big;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.photometric = Photometric::Rgb;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.sample_format = SampleFormat::Int;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.predictor = PredictorKind::Horizontal;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.row_bytes = 4;
        assert_ne!(base, diff);

        diff = base.clone();
        diff.open_options.max_single_mem_alloc = Some(1024);
        assert_ne!(base, diff);
    }

    #[test]
    fn tracker_reserve_and_predicted_codec_error_paths() {
        use crate::codecs::dump::DumpModeCodec;

        struct FailPredictor;
        impl PredictorHook for FailPredictor {
            fn setup_decode(&mut self, _params: &CodecParams) -> Result<()> {
                Ok(())
            }
            fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
                Ok(())
            }
            fn decode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
                Err(TiffError::CodecError(String::from("forced decode_predict")))
            }
            fn encode_predict(&mut self, _params: &CodecParams, _data: &mut [u8]) -> Result<()> {
                Err(TiffError::CodecError(String::from("forced encode_predict")))
            }
            fn cleanup(&mut self) {}
        }

        let mut invalid = CodecParams::default();
        invalid.open_options.max_compression_ratio = Some(f64::NAN);
        test_asserts::assert_invalid_param(invalid.resolved_tracker());
        test_asserts::assert_invalid_param(invalid.resolve_with_decompression_budget(1, 16));

        let mut buf = Vec::new();
        let mut res = None;
        test_asserts::assert_invalid_param(reserve_exact_tracked(&mut buf, &mut res, 16, &invalid));

        let mut codec = PredictedCodec::new(DumpModeCodec::new(), FailPredictor);
        let mut params = CodecParams {
            image_width: 2,
            image_length: 1,
            rows_per_strip: 1,
            bits_per_sample: 8,
            samples_per_pixel: 1,
            predictor: PredictorKind::Horizontal,
            ..CodecParams::default()
        };
        codec.setup_decode(&params).unwrap();
        let mut out = [0u8; 2];
        // Inner codec decode error triggers `?` at `self.codec.decode_strip_or_tile(...)`.
        test_asserts::assert_codec_err(codec.decode_strip_or_tile(&params, &[1], &mut out));
        // Inner codec succeeds, then `self.predictor.decode_predict(...)` triggers `?`.
        test_asserts::assert_codec_err(codec.decode_strip_or_tile(&params, &[1, 2], &mut out));

        codec.setup_encode(&params).unwrap();
        let mut enc_out = Vec::new();
        // Non-None predictor triggers `self.predictor.encode_predict(...)` `?`.
        test_asserts::assert_codec_err(codec.encode_strip_or_tile(&params, &[1, 2], &mut enc_out));

        // Valid resolve_with_decompression_budget with and without attached tracker, plus invalid ratio with attached tracker (`L318`).
        params.predictor = PredictorKind::None;
        let t_none = params.resolve_with_decompression_budget(2, 2).unwrap();
        let mut with_tracker = params;
        with_tracker.alloc_tracker = Some(t_none);
        assert!(with_tracker.resolve_with_decompression_budget(2, 2).is_ok());
        with_tracker.open_options.max_compression_ratio = Some(f64::NAN);
        test_asserts::assert_invalid_param(with_tracker.resolve_with_decompression_budget(2, 2));
        codec.cleanup();
    }
}

#[cfg(test)]
pub(crate) mod test_asserts {
    use crate::error::{Result, TiffError};

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum ExpectedErr {
        AllocLimit,
        AllocLimitExact(u64, u64),
        Codec,
        InvalidParam,
        InvalidDims,
        InvalidTag(u16),
        Overflow,
    }

    #[track_caller]
    pub(crate) fn assert_err<T>(res: Result<T>, expected: ExpectedErr) {
        let ok = match (res.as_ref().err(), expected) {
            (
                Some(TiffError::AllocationLimitExceeded { requested, limit }),
                ExpectedErr::AllocLimitExact(er, el),
            ) => *requested == er && *limit == el,
            (Some(TiffError::InvalidTag(got)), ExpectedErr::InvalidTag(exp)) => *got == exp,
            (Some(TiffError::AllocationLimitExceeded { .. }), ExpectedErr::AllocLimit)
            | (Some(TiffError::CodecError(_)), ExpectedErr::Codec)
            | (Some(TiffError::InvalidParameter(_)), ExpectedErr::InvalidParam)
            | (Some(TiffError::InvalidDimensions(_)), ExpectedErr::InvalidDims)
            | (Some(TiffError::Overflow(_)), ExpectedErr::Overflow) => true,
            _ => false,
        };
        assert!(ok, "expected {expected:?}, got {:?}", res.err());
    }

    #[track_caller]
    pub(crate) fn assert_alloc_limit<T>(res: Result<T>) {
        assert_err(res, ExpectedErr::AllocLimit);
    }

    #[track_caller]
    pub(crate) fn assert_alloc_limit_exact<T>(
        res: Result<T>,
        expected_requested: u64,
        expected_limit: u64,
    ) {
        assert_err(
            res,
            ExpectedErr::AllocLimitExact(expected_requested, expected_limit),
        );
    }

    #[track_caller]
    pub(crate) fn assert_codec_err<T>(res: Result<T>) {
        assert_err(res, ExpectedErr::Codec);
    }

    #[track_caller]
    pub(crate) fn assert_invalid_param<T>(res: Result<T>) {
        assert_err(res, ExpectedErr::InvalidParam);
    }

    #[track_caller]
    pub(crate) fn assert_overflow<T>(res: Result<T>) {
        assert_err(res, ExpectedErr::Overflow);
    }
}
