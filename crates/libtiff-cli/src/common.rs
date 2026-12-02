// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Shared I/O, compression/layout parsing, tag copying, RGBA bridging, and CLI helpers
//! wired directly to `libtiff-core`.

use std::collections::BTreeSet;
use std::io::Write;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

pub use libtiff_core::{
    AllocTracker, ByteOrder, CleanFaxData, CodecOptionValue, ColorMap, ContainerFormat, FaxMode,
    FieldDomain, FieldInfo, FieldRegistry, FileIo, FillOrder, Group3Options, Group4Options,
    HeaderKind, IfdReadOptions, MemIo, OpenOptions, Orientation, OwnedAllocReservation,
    PaletteTable, PerSampleMode, Photometric, PlanarConfig, PrintFlags, ROWSPERSTRIP_UNSET,
    Rational, SRational, SampleFormat, TagValue, TiffDataType, TiffError, TiffFile, TiffIo,
    compression, read_rgba_strip, read_rgba_tile, tag_ids, unpack_abgr,
};

/// Default tile edge dimension (pixels) used when `-t` omits explicit `-w`/`-l`.
pub const DEFAULT_TILE_DIM: u32 = 256;

/// Default memory limit (256 MiB) matching upstream `LibTIFF` 4.7.2 CLI tools.
pub const DEFAULT_MEM_LIMIT_MIB: u64 = 256;

/// Default single and cumulative CLI memory cap in bytes (256 MiB).
pub const DEFAULT_CLI_MAX_MEM_BYTES: u64 = DEFAULT_MEM_LIMIT_MIB * 1024 * 1024;

/// Type-erased [`TiffIo`] stream wrapper avoiding duplicate generic monomorphizations
/// across file, memory, and fault-injected streams.
pub struct BoxedIo(Box<dyn TiffIo>);

impl BoxedIo {
    /// Wraps any [`TiffIo`] stream inside a heap-allocated trait object.
    #[must_use]
    pub fn new(inner: impl TiffIo + 'static) -> Self {
        Self(Box::new(inner))
    }
}

impl TiffIo for BoxedIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> libtiff_core::Result<()> {
        self.0.read_at(offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> libtiff_core::Result<()> {
        self.0.write_at(offset, buf)
    }

    fn len(&self) -> libtiff_core::Result<u64> {
        self.0.len()
    }

    fn truncate(&mut self, len: u64) -> libtiff_core::Result<()> {
        self.0.truncate(len)
    }

    fn flush(&mut self) -> libtiff_core::Result<()> {
        self.0.flush()
    }

    fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        self.0.mapped_slice(offset, len)
    }
}

/// Converts a CLI `i32` return code into a process [`ExitCode`].
#[must_use]
pub fn exit_code_from_i32(code: i32) -> ExitCode {
    let byte = u8::try_from(code).unwrap_or(1);
    ExitCode::from(byte)
}

/// Formats a [`TiffError`] as a CLI diagnostic string.
#[must_use]
#[allow(clippy::needless_pass_by_value)]
pub fn tiff_err(err: TiffError) -> String {
    err.to_string()
}

/// Parses a C-style unsigned integer (`0x...` hex, `0...` octal, or decimal).
pub fn parse_c_u64(text: &str) -> Result<u64, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(format!("invalid integer value '{text}'"));
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex value '{text}'"))
    } else if trimmed.len() > 1 && trimmed.starts_with('0') {
        u64::from_str_radix(&trimmed[1..], 8).map_err(|_| format!("invalid octal value '{text}'"))
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|_| format!("invalid integer value '{text}'"))
    }
}

/// Parses a MiB allocation limit argument (`0` disables the cap -> `None`).
pub fn parse_mib_limit(text: &str, flag: &str) -> Result<Option<u64>, String> {
    let mib = parse_c_u64(text).map_err(|_| format!("invalid {flag} memory limit '{text}'"))?;
    if mib == 0 {
        Ok(None)
    } else {
        mib.checked_mul(1024 * 1024)
            .map(Some)
            .ok_or_else(|| format!("{flag} memory limit '{text}' MiB overflows u64"))
    }
}

/// Builds [`OpenOptions`] from an optional byte limit and strip-chopping preference.
#[must_use]
pub fn make_open_options(max_mem_bytes: Option<u64>, strip_chop: bool) -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: max_mem_bytes,
        max_cumulated_mem_alloc: max_mem_bytes,
        max_compression_ratio: None,
        strip_chop,
    }
}

/// Converts an optional memory limit in MiB (`Some(0)` disables the cap) into [`OpenOptions`].
#[must_use]
pub fn open_options_from_mib(max_mem_mib: Option<u64>) -> OpenOptions {
    let strip_chop = OpenOptions::default().strip_chop;
    match max_mem_mib {
        None => make_open_options(Some(DEFAULT_CLI_MAX_MEM_BYTES), strip_chop),
        Some(0) => make_open_options(None, strip_chop),
        Some(mib) => make_open_options(Some(mib.saturating_mul(1024 * 1024)), strip_chop),
    }
}

/// Owned buffer paired with an optional live [`OwnedAllocReservation`] on its [`AllocTracker`].
#[derive(Debug)]
pub struct TrackedBuf<T> {
    data: Vec<T>,
    res: Option<Arc<OwnedAllocReservation>>,
}

/// Owned byte buffer paired with an optional live [`OwnedAllocReservation`].
pub type TrackedVec = TrackedBuf<u8>;

impl<T> TrackedBuf<T> {
    /// Wraps an already-allocated vector without an [`OwnedAllocReservation`].
    #[must_use]
    pub const fn new_untracked(data: Vec<T>) -> Self {
        Self { data, res: None }
    }

    /// Wraps an allocated vector together with its live reservation.
    #[must_use]
    pub const fn from_parts(data: Vec<T>, res: Option<Arc<OwnedAllocReservation>>) -> Self {
        Self { data, res }
    }

    /// Unwraps the vector together with its optional live reservation.
    #[must_use]
    pub fn into_parts(self) -> (Vec<T>, Option<Arc<OwnedAllocReservation>>) {
        (self.data, self.res)
    }

    /// Unwraps the inner vector, dropping any associated reservation.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }
}

impl<T> Deref for TrackedBuf<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T> DerefMut for TrackedBuf<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

fn try_alloc_filled<T: Clone>(len: usize, fill: T) -> Result<Vec<T>, String> {
    let bytes = len.saturating_mul(std::mem::size_of::<T>());
    let mut buf = Vec::new();
    if buf.try_reserve_exact(len).is_err() {
        return Err(format!("allocation of {bytes} bytes failed"));
    }
    buf.resize(len, fill);
    Ok(buf)
}

/// Reserves `bytes_u64` against `tracker` (or checks [`DEFAULT_CLI_MAX_MEM_BYTES`] when `None`).
pub fn reserve_tracked_bytes(
    tracker: Option<&Arc<AllocTracker>>,
    bytes_u64: u64,
) -> Result<Option<OwnedAllocReservation>, String> {
    if let Some(t) = tracker {
        Ok(Some(t.try_alloc_owned(bytes_u64).map_err(tiff_err)?))
    } else if bytes_u64 > DEFAULT_CLI_MAX_MEM_BYTES {
        Err(format!(
            "allocation of {bytes_u64} bytes exceeds {DEFAULT_CLI_MAX_MEM_BYTES}-byte CLI memory limit"
        ))
    } else {
        Ok(None)
    }
}

/// Allocates a filled [`TrackedBuf`] of length `len`, reserving against `tracker` when provided
/// (or enforcing [`DEFAULT_CLI_MAX_MEM_BYTES`] when `None`) without aborting on OOM.
pub fn alloc_tracked_vec<T: Clone>(
    tracker: Option<&Arc<AllocTracker>>,
    len: usize,
    fill: T,
) -> Result<TrackedBuf<T>, String> {
    let bytes = checked_mul_msg(
        len,
        std::mem::size_of::<T>(),
        "allocation size overflows usize",
    )?;
    let bytes_u64 = u64::try_from(bytes).unwrap_or(u64::MAX);
    let res = reserve_tracked_bytes(tracker, bytes_u64)?.map(Arc::new);
    let data = try_alloc_filled(len, fill)?;
    Ok(TrackedBuf { data, res })
}

/// Allocates a zeroed [`TrackedVec`] of length `len` bounded by `tracker` without aborting on OOM.
pub fn alloc_budgeted_cli_vec(
    tracker: &Arc<AllocTracker>,
    len: usize,
) -> Result<TrackedVec, String> {
    alloc_tracked_vec(Some(tracker), len, 0u8)
}

/// Allocates a zeroed `Vec<u8>` of length `len` bounded by `max_bytes` without aborting on OOM.
pub fn alloc_budgeted_bytes_capped(max_bytes: u64, len: usize) -> Result<Vec<u8>, String> {
    let bytes_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    if max_bytes > 0 && bytes_u64 > max_bytes {
        return Err(format!(
            "allocation of {bytes_u64} bytes exceeds {max_bytes}-byte CLI memory limit"
        ));
    }
    try_alloc_filled(len, 0u8)
}

/// Opens an existing TIFF file using `mode` (`"r"`, `"r+"`, `"rM"`, etc.) and [`OpenOptions`].
pub fn open_tiff_file(
    path: &Path,
    mode: &str,
    open_opts: OpenOptions,
) -> Result<TiffFile<BoxedIo>, String> {
    let io = if mode.contains('+') || mode.starts_with('a') || mode.starts_with('w') {
        FileIo::open_rw(path)
    } else {
        FileIo::open(path)
    }
    .map_err(|e| format!("TIFFOpen: {}: {e}", path.display()))?;
    TiffFile::open_with_options(BoxedIo::new(io), mode, open_opts, IfdReadOptions::default())
        .map_err(|e| format!("TIFFOpen: {}: {e}", path.display()))
}

/// Opens an existing TIFF file for reading with optional single-allocation MiB cap.
pub fn open_tiff_read(path: &Path, max_mem_mib: Option<u64>) -> Result<TiffFile<BoxedIo>, String> {
    open_tiff_file(path, "r", open_options_from_mib(max_mem_mib))
}

/// Opens an in-memory TIFF byte buffer for reading.
pub fn open_tiff_read_bytes(
    bytes: Vec<u8>,
    max_mem_mib: Option<u64>,
) -> Result<TiffFile<BoxedIo>, String> {
    TiffFile::open_with_options(
        BoxedIo::new(MemIo::from_vec(bytes)),
        "r",
        open_options_from_mib(max_mem_mib),
        IfdReadOptions::default(),
    )
    .map_err(|e| format!("failed to parse TIFF stream: {e}"))
}

/// Creates a new writable TIFF file using `mode` (`"w"`, `"w8"`, `"wB"`, `"wL"`, etc.).
pub fn create_tiff_file(
    path: &Path,
    mode: &str,
    open_opts: OpenOptions,
) -> Result<TiffFile<BoxedIo>, String> {
    let io = FileIo::create(path).map_err(|e| format!("TIFFOpen: {}: {e}", path.display()))?;
    TiffFile::open_with_options(BoxedIo::new(io), mode, open_opts, IfdReadOptions::default())
        .map_err(|e| format!("TIFFOpen: {}: {e}", path.display()))
}

/// Creates a new writable TIFF file (Classic or `BigTIFF`, little-endian).
pub fn create_tiff_write(path: &Path, bigtiff: bool) -> Result<TiffFile<BoxedIo>, String> {
    let mode = build_write_mode(false, bigtiff, Some(ByteOrder::Little), false);
    create_tiff_file(path, &mode, OpenOptions::default())
}

/// Parses an open-mode string (`"w"`, `"w8l"`, `"a"`, etc.) with options.
#[must_use]
pub fn build_write_mode(
    append: bool,
    bigtiff: bool,
    byte_order: Option<ByteOrder>,
    disable_mmap: bool,
) -> String {
    let mut mode = String::from(if append { "a" } else { "w" });
    if !append && bigtiff {
        mode.push('8');
    } else if !append {
        mode.push('4');
    }
    match byte_order {
        Some(ByteOrder::Little) => mode.push('l'),
        Some(ByteOrder::Big) => mode.push('b'),
        None => {}
    }
    if disable_mmap {
        mode.push('m');
    }
    mode
}

/// Parsed `-c <scheme[:opts]>` compression specification shared across the CLI tools.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressionSpec {
    /// Numeric TIFF `Compression` (`259`) scheme ID.
    pub scheme: u16,
    /// Optional `Predictor` (`317`) value (`1`, `2`, `3`).
    pub predictor: Option<u16>,
    /// Optional CCITT Group 3 options bitmask (`292`).
    pub group3_options: Option<u32>,
    /// Optional `ZipQuality` / `LZMAPreset` / `ZstdLevel` / `WebPLevel` / `LercVersion` / `PixarLogQuality`.
    pub level: Option<i32>,
    /// Optional `DeflateSubCodec` (`0=zlib`, `1=libdeflate`) or `LercAddCompression` (`0..=2`).
    pub subcodec: Option<i32>,
    /// Optional `JpegQuality` (`1..=100`).
    pub jpeg_quality: Option<i32>,
    /// Optional `JpegColorMode` (`0=raw`, `1=rgb`).
    pub jpeg_color_mode: Option<i32>,
    /// Optional `LercMaxZError`.
    pub lerc_max_z_error: Option<f64>,
    /// Optional `WebPLossless` (`0` or `1`).
    pub webp_lossless: Option<i32>,
}

impl CompressionSpec {
    /// Constructs a [`CompressionSpec`] with no codec sub-options.
    #[must_use]
    pub const fn simple(scheme: u16) -> Self {
        Self {
            scheme,
            predictor: None,
            group3_options: None,
            level: None,
            subcodec: None,
            jpeg_quality: None,
            jpeg_color_mode: None,
            lerc_max_z_error: None,
            webp_lossless: None,
        }
    }
}

/// Parses a `-c <scheme[:opts]>` compression flag matching `LibTIFF` 4.7.2 syntax.
pub fn parse_compression_spec(raw: &str) -> Result<CompressionSpec, String> {
    let mut parts = raw.split(':');
    let head = parts.next().unwrap_or_default().to_ascii_lowercase();
    let opts: Vec<String> = parts.map(str::to_ascii_lowercase).collect();

    let scheme = match head.as_str() {
        "none" => compression::NONE,
        "packbits" => compression::PACKBITS,
        "lzw" => compression::LZW,
        "zip" | "deflate" => compression::ADOBE_DEFLATE,
        "rle" | "ccittrle" => compression::CCITT_RLE,
        "rlew" | "ccittrlew" => compression::CCITT_RLEW,
        "g3" | "ccittfax3" | "fax3" => compression::CCITT_FAX3,
        "g4" | "ccittfax4" | "fax4" => compression::CCITT_FAX4,
        "lzma" => compression::LZMA,
        "zstd" => compression::ZSTD,
        "webp" => compression::WEBP,
        "jpeg" => compression::JPEG,
        "lerc" => compression::LERC,
        "jbig" => compression::JBIG,
        "pixarlog" => compression::PIXARLOG,
        "sgilog" => compression::SGILOG,
        "sgilog24" => compression::SGILOG24,
        _ => return Err(format!("unknown compression scheme '{raw}'")),
    };

    let mut spec = CompressionSpec::simple(scheme);
    for opt in opts {
        if opt.is_empty() {
            continue;
        }
        parse_compression_option(&head, &opt, &mut spec)?;
    }

    Ok(spec)
}

/// Parses `-c <scheme[:opts]>` and restricts the resulting scheme to `allowed` (when non-empty).
pub fn parse_compression_spec_allowed(
    raw: &str,
    allowed: &[u16],
) -> Result<CompressionSpec, String> {
    let spec = parse_compression_spec(raw)?;
    if !allowed.is_empty() && !allowed.contains(&spec.scheme) {
        let head = raw.split(':').next().unwrap_or(raw).to_ascii_lowercase();
        return Err(format!(
            "compression '{head}' is not supported by this tool"
        ));
    }
    Ok(spec)
}

fn parse_predictor_opt(opt: &str, ctx: &str) -> Result<u16, String> {
    match opt {
        "1" => Ok(1),
        "2" => Ok(2),
        "3" => Ok(3),
        _ => Err(format!("invalid {ctx} predictor option ':{opt}'")),
    }
}

fn parse_compression_option(
    head: &str,
    opt: &str,
    spec: &mut CompressionSpec,
) -> Result<(), String> {
    match spec.scheme {
        compression::LZW => {
            spec.predictor = Some(parse_predictor_opt(opt, "lzw")?);
        }
        compression::ADOBE_DEFLATE | compression::LZMA | compression::ZSTD | compression::WEBP => {
            if let Some(p) = opt.strip_prefix('p') {
                let lvl = p
                    .parse::<i32>()
                    .map_err(|_| format!("invalid {head} preset ':{opt}'"))?;
                spec.level = Some(lvl);
            } else if spec.scheme == compression::ADOBE_DEFLATE
                && let Some(s) = opt.strip_prefix('s')
            {
                let sub = s
                    .parse::<i32>()
                    .map_err(|_| format!("invalid zip subcodec ':{opt}'"))?;
                spec.subcodec = Some(sub);
            } else if spec.scheme == compression::WEBP && opt == "lossless" {
                spec.webp_lossless = Some(1);
            } else {
                spec.predictor = Some(parse_predictor_opt(opt, head)?);
            }
        }
        compression::CCITT_FAX3 => {
            let bits = spec.group3_options.get_or_insert(0);
            match opt {
                "1d" => *bits &= !1,
                "2d" => *bits |= 1,
                "fill" => *bits |= 4,
                _ => return Err(format!("unknown g3 option ':{opt}'")),
            }
        }
        compression::JPEG => match opt {
            "r" | "rgb" => spec.jpeg_color_mode = Some(1),
            "raw" => spec.jpeg_color_mode = Some(0),
            _ => {
                let q = opt
                    .parse::<i32>()
                    .map_err(|_| format!("invalid jpeg option ':{opt}'"))?;
                if !(1..=100).contains(&q) {
                    return Err(format!("jpeg quality {q} out of range 1..=100"));
                }
                spec.jpeg_quality = Some(q);
            }
        },
        compression::LERC => {
            if let Some(p) = opt.strip_prefix('p') {
                let lvl = p
                    .parse::<i32>()
                    .map_err(|_| format!("invalid lerc preset ':{opt}'"))?;
                spec.level = Some(lvl);
            } else if let Some(s) = opt.strip_prefix('s') {
                let sub = s
                    .parse::<i32>()
                    .map_err(|_| format!("invalid lerc subcodec ':{opt}'"))?;
                spec.subcodec = Some(sub);
            } else {
                let err = opt
                    .parse::<f64>()
                    .map_err(|_| format!("invalid lerc max_z_error ':{opt}'"))?;
                spec.lerc_max_z_error = Some(err);
            }
        }
        compression::PIXARLOG => {
            let q = opt
                .parse::<i32>()
                .map_err(|_| format!("invalid pixarlog option ':{opt}'"))?;
            if !(1..=9).contains(&q) {
                return Err(format!("pixarlog quality {q} out of range 1..=9"));
            }
            spec.level = Some(q);
        }
        _ => {
            return Err(format!(
                "compression '{head}' does not accept option ':{opt}'"
            ));
        }
    }
    Ok(())
}

/// Output strip/tile geometry override parsed from `-s`, `-r`, `-t`, `-w`, `-l`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayoutSpec {
    /// Preserve the source directory's strip vs tile layout.
    #[default]
    Preserve,
    /// Write tiled output with optional `(tile_width, tile_length)`.
    Tiled {
        /// Optional tile width override (`-w`).
        width: Option<u32>,
        /// Optional tile length override (`-l`).
        height: Option<u32>,
    },
    /// Write stripped output with optional `RowsPerStrip` (`-r`).
    Stripped {
        /// Optional rows-per-strip override (`None` = auto/source, `Some(0)` = default ~8 KiB, `Some(u32::MAX)` = single strip).
        rows_per_strip: Option<u32>,
    },
}

/// Resolved output strip or tile geometry for a concrete directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedLayout {
    /// Tiled output with validated `width` and `height`.
    Tiled {
        /// Tile width in pixels.
        width: u32,
        /// Tile length in pixels.
        height: u32,
    },
    /// Stripped output with resolved `rows_per_strip`.
    Stripped {
        /// Rows per strip (`>= 1`).
        rows_per_strip: u32,
    },
}

/// Resolves concrete output geometry from source/destination files and [`LayoutSpec`].
#[must_use]
pub fn resolve_layout(
    src: Option<&TiffFile<BoxedIo>>,
    dst: &TiffFile<BoxedIo>,
    image_length: u32,
    spec: LayoutSpec,
) -> ResolvedLayout {
    let src_is_tiled = src.is_some_and(TiffFile::is_tiled);
    let src_tw = src
        .and_then(|s| opt_pos_u32_field(s, tag_ids::TILEWIDTH))
        .unwrap_or(DEFAULT_TILE_DIM);
    let src_th = src
        .and_then(|s| opt_pos_u32_field(s, tag_ids::TILELENGTH))
        .unwrap_or(DEFAULT_TILE_DIM);
    let src_rps = src.and_then(|s| opt_pos_u32_field(s, tag_ids::ROWSPERSTRIP));
    let auto_rps = dst.default_strip_size(0).unwrap_or(image_length.max(1));

    match spec {
        LayoutSpec::Tiled { width, height } => ResolvedLayout::Tiled {
            width: width.unwrap_or(if src_is_tiled {
                src_tw
            } else {
                DEFAULT_TILE_DIM
            }),
            height: height.unwrap_or(if src_is_tiled {
                src_th
            } else {
                DEFAULT_TILE_DIM
            }),
        },
        LayoutSpec::Stripped { rows_per_strip } => {
            let rps = match rows_per_strip {
                None => {
                    if src_is_tiled {
                        auto_rps
                    } else {
                        src_rps.unwrap_or(auto_rps)
                    }
                }
                Some(0) => auto_rps,
                Some(v) => v,
            };
            ResolvedLayout::Stripped {
                rows_per_strip: rps.max(1),
            }
        }
        LayoutSpec::Preserve => {
            if src_is_tiled {
                ResolvedLayout::Tiled {
                    width: src_tw,
                    height: src_th,
                }
            } else {
                ResolvedLayout::Stripped {
                    rows_per_strip: src_rps.unwrap_or(auto_rps).max(1),
                }
            }
        }
    }
}

/// Reads an optional positive `u32` tag from `file`.
#[must_use]
pub fn opt_pos_u32_field(file: &TiffFile<BoxedIo>, tag: u32) -> Option<u32> {
    file.get_field(tag)
        .and_then(|v| v.first_u64())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
}

/// Reads a required `u32` tag from `file`.
pub fn req_u32_field(file: &TiffFile<BoxedIo>, tag: u32, name: &str) -> Result<u32, String> {
    let Some(v) = opt_pos_u32_field(file, tag) else {
        return Err(format!("directory missing or invalid {name} (tag {tag})"));
    };
    Ok(v)
}

/// Reads an optional `u16` tag from `file`.
#[must_use]
pub fn opt_u16_field(file: &TiffFile<BoxedIo>, tag: u32) -> Option<u16> {
    file.get_field(tag)
        .and_then(|v| v.first_u64())
        .and_then(|v| u16::try_from(v).ok())
}

/// Returns `true` when the active directory uses subsampled `YCbCr` (`Photometric=6` with
/// `YCbCrSubSampling != [1, 1]`).
#[must_use]
pub fn is_subsampled_ycbcr(file: &TiffFile<BoxedIo>) -> bool {
    if opt_u16_field(file, tag_ids::PHOTOMETRIC) != Some(Photometric::YCbCr as u16) {
        return false;
    }
    !matches!(
        file.get_field_defaulted(tag_ids::YCBCRSUBSAMPLING)
            .as_deref(),
        Some(TagValue::Shorts(v)) if v.as_slice() == [1, 1]
    )
}

/// Reads the per-sample `BitsPerSample` vector (`len == spp`) from `file`.
#[must_use]
pub fn read_bps_vec(file: &TiffFile<BoxedIo>, spp: u16) -> Vec<u16> {
    let n = usize::from(spp.max(1));
    match file.get_field(tag_ids::BITSPERSAMPLE).as_deref() {
        Some(TagValue::Shorts(vals)) if vals.len() == n => vals.clone(),
        Some(TagValue::Shorts(vals)) if !vals.is_empty() => vec![vals[0]; n],
        _ => vec![1; n],
    }
}

/// Returns `true` for layout/strile/pointer/codec-table tags managed explicitly rather than blindly copied.
#[must_use]
pub const fn is_managed_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::IMAGEWIDTH
            | tag_ids::IMAGELENGTH
            | tag_ids::SAMPLESPERPIXEL
            | tag_ids::BITSPERSAMPLE
            | tag_ids::PLANARCONFIG
            | tag_ids::COMPRESSION
            | tag_ids::PREDICTOR
            | tag_ids::FILLORDER
            | tag_ids::GROUP3OPTIONS
            | tag_ids::GROUP4OPTIONS
            | tag_ids::ROWSPERSTRIP
            | tag_ids::TILEWIDTH
            | tag_ids::TILELENGTH
            | tag_ids::STRIPOFFSETS
            | tag_ids::STRIPBYTECOUNTS
            | tag_ids::TILEOFFSETS
            | tag_ids::TILEBYTECOUNTS
            | tag_ids::FREEOFFSETS
            | tag_ids::FREEBYTECOUNTS
            | tag_ids::JPEGTABLES
            | tag_ids::LERC_PARAMETERS
            | tag_ids::SUBIFD
            | tag_ids::EXIFIFD
            | tag_ids::GPSIFD
            | tag_ids::INTEROPERABILITYIFD
    )
}

/// Sets a TIFF tag and formats errors consistently.
pub fn set_tag(file: &mut TiffFile<BoxedIo>, tag: u32, val: TagValue) -> Result<(), String> {
    file.set_field(tag, val)
        .map_err(|e| format!("failed to set tag {tag}: {e}"))
}

/// Sets multiple TIFF tags in order, avoiding repeated error mapping at call sites.
pub fn set_tags(file: &mut TiffFile<BoxedIo>, tags: &[(u32, TagValue)]) -> Result<(), String> {
    for (tag, val) in tags {
        set_tag(file, *tag, val.clone())?;
    }
    Ok(())
}

/// Copies the listed tags verbatim from `src` to `dst` if set on `src`.
pub fn copy_tags(src: &TiffFile<BoxedIo>, dst: &mut TiffFile<BoxedIo>, tags: &[u32]) {
    for &tag in tags {
        if let Some(val) = src.get_field(tag) {
            let _ = dst.set_field(tag, val.into_owned());
        }
    }
}

/// Applies `spec` (`Compression`, `Predictor`, `Group3Options`, and codec pseudo-tags)
/// onto a writable [`TiffFile`], rejecting unconfigured codecs cleanly.
pub fn apply_compression(
    file: &mut TiffFile<BoxedIo>,
    spec: CompressionSpec,
) -> Result<(), String> {
    if !file.is_codec_configured(spec.scheme) {
        return Err(format!(
            "compression scheme {} is not configured in this build",
            spec.scheme
        ));
    }
    let mut tags = vec![(tag_ids::COMPRESSION, TagValue::Shorts(vec![spec.scheme]))];
    if let Some(pred) = spec.predictor {
        tags.push((tag_ids::PREDICTOR, TagValue::Shorts(vec![pred])));
    }
    if spec.scheme == compression::CCITT_FAX3
        && let Some(g3) = spec.group3_options
    {
        tags.push((tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![g3])));
    }
    set_tags(file, &tags)?;
    apply_codec_options(file, &spec)
}

fn set_codec_opt(
    dst: &mut TiffFile<BoxedIo>,
    tag: u32,
    val: CodecOptionValue,
) -> Result<(), String> {
    dst.set_codec_option(tag, val).map_err(tiff_err)
}

fn apply_codec_options(dst: &mut TiffFile<BoxedIo>, spec: &CompressionSpec) -> Result<(), String> {
    let mut opts: Vec<(u32, CodecOptionValue)> = Vec::new();
    match spec.scheme {
        compression::ADOBE_DEFLATE | compression::DEFLATE => {
            if let Some(lvl) = spec.level {
                opts.push((tag_ids::ZIPQUALITY, CodecOptionValue::I32(lvl)));
            }
            if let Some(sub) = spec.subcodec {
                opts.push((tag_ids::DEFLATE_SUBCODEC, CodecOptionValue::I32(sub)));
            }
        }
        compression::LZMA => {
            if let Some(lvl) = spec.level {
                let preset = u32::try_from(lvl)
                    .map_err(|_| format!("lzma preset {lvl} must be non-negative"))?;
                opts.push((tag_ids::LZMAPRESET, CodecOptionValue::U32(preset)));
            }
        }
        compression::ZSTD => {
            if let Some(lvl) = spec.level {
                opts.push((tag_ids::ZSTD_LEVEL, CodecOptionValue::I32(lvl)));
            }
        }
        compression::WEBP => {
            if let Some(lvl) = spec.level {
                opts.push((tag_ids::WEBP_LEVEL, CodecOptionValue::I32(lvl)));
            }
            if let Some(lossless) = spec.webp_lossless {
                opts.push((tag_ids::WEBP_LOSSLESS, CodecOptionValue::I32(lossless)));
            }
        }
        compression::JPEG => {
            if let Some(q) = spec.jpeg_quality {
                opts.push((tag_ids::JPEGQUALITY, CodecOptionValue::I32(q)));
            }
            if let Some(cm) = spec.jpeg_color_mode {
                opts.push((tag_ids::JPEGCOLORMODE, CodecOptionValue::I32(cm)));
            }
        }
        compression::LERC => {
            if let Some(sub) = spec.subcodec {
                let add = u32::try_from(sub)
                    .map_err(|_| format!("lerc add-compression {sub} must be non-negative"))?;
                opts.push((tag_ids::LERC_ADD_COMPRESSION, CodecOptionValue::U32(add)));
            }
            if let Some(lvl) = spec.level {
                let tag = if spec.subcodec == Some(2) {
                    tag_ids::ZSTD_LEVEL
                } else {
                    tag_ids::ZIPQUALITY
                };
                opts.push((tag, CodecOptionValue::I32(lvl)));
            }
            if let Some(err) = spec.lerc_max_z_error {
                opts.push((tag_ids::LERC_MAXZERROR, CodecOptionValue::F64(err)));
            }
        }
        compression::PIXARLOG => {
            if let Some(q) = spec.level {
                opts.push((tag_ids::PIXARLOGQUALITY, CodecOptionValue::I32(q)));
            }
        }
        _ => {}
    }
    for (tag, val) in opts {
        set_codec_opt(dst, tag, val)?;
    }
    Ok(())
}

/// Copies all non-managed tags and configures required geometric, planar, compression,
/// and strip/tile layout tags on `dst`.
#[allow(clippy::too_many_arguments)]
pub fn copy_and_configure_directory(
    src: &TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    dst_width: u32,
    dst_height: u32,
    dst_planar: PlanarConfig,
    dst_fill_order: FillOrder,
    comp_spec: &CompressionSpec,
    layout: ResolvedLayout,
) -> Result<(), String> {
    let spp = opt_u16_field(src, tag_ids::SAMPLESPERPIXEL)
        .unwrap_or(1)
        .max(1);
    let bps_vec = read_bps_vec(src, spp);

    let mut head_tags = vec![
        (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![dst_width])),
        (tag_ids::IMAGELENGTH, TagValue::Longs(vec![dst_height])),
        (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp])),
        (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps_vec[0]])),
    ];
    head_tags.push((
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![dst_planar as u16]),
    ));
    if dst_fill_order != FillOrder::Msb2Lsb || src.has_field(tag_ids::FILLORDER) {
        head_tags.push((
            tag_ids::FILLORDER,
            TagValue::Shorts(vec![dst_fill_order as u16]),
        ));
    }
    set_tags(dst, &head_tags)?;

    // Copy remaining non-managed tags in deterministic ascending order.
    let mut tags_seen = BTreeSet::new();
    for field in src.field_registry().all_fields() {
        if field.domain == FieldDomain::Main && field.tag < 65536 {
            let _ = tags_seen.insert(field.tag);
        }
    }
    for tag in tags_seen {
        if is_managed_tag(tag) {
            continue;
        }
        if let Some(val) = src.get_field(tag) {
            let _ = dst.set_field(tag, val.into_owned());
        }
    }

    apply_compression(dst, *comp_spec)?;

    let mut layout_tags = match layout {
        ResolvedLayout::Tiled { width, height } => vec![
            (tag_ids::TILEWIDTH, TagValue::Longs(vec![width])),
            (tag_ids::TILELENGTH, TagValue::Longs(vec![height])),
        ],
        ResolvedLayout::Stripped { rows_per_strip } => {
            vec![(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rows_per_strip]))]
        }
    };
    if !dst.has_field(tag_ids::ORIENTATION) {
        layout_tags.push((tag_ids::ORIENTATION, TagValue::Shorts(vec![1])));
    }
    if !dst.has_field(tag_ids::PHOTOMETRIC) {
        let photo = opt_u16_field(src, tag_ids::PHOTOMETRIC).unwrap_or(1);
        layout_tags.push((tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo])));
    }
    set_tags(dst, &layout_tags)
}

/// Derives a [`CompressionSpec`] preserving the source directory's compression and options.
#[must_use]
pub fn compression_from_src(src: &TiffFile<BoxedIo>) -> CompressionSpec {
    let scheme = opt_u16_field(src, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    let mut spec = CompressionSpec::simple(scheme);
    if matches!(
        scheme,
        compression::LZW
            | compression::ADOBE_DEFLATE
            | compression::DEFLATE
            | compression::PIXARLOG
            | compression::LZMA
            | compression::ZSTD
            | compression::WEBP
    ) {
        spec.predictor = opt_u16_field(src, tag_ids::PREDICTOR);
    }
    if scheme == compression::CCITT_FAX3 {
        spec.group3_options = opt_pos_u32_field(src, tag_ids::GROUP3OPTIONS);
    }
    spec
}

/// Sets directory tags, applies compression, resolves `RowsPerStrip`, and copies metadata tags
/// from `src` (when present) to `dst`.
pub fn prepare_tiff_write(
    src: Option<&TiffFile<BoxedIo>>,
    dst: &mut TiffFile<BoxedIo>,
    tags: &[(u32, TagValue)],
    comp: CompressionSpec,
    req_rps: Option<u32>,
    copy_list: &[u32],
) -> Result<(), String> {
    set_tags(dst, tags)?;
    apply_compression(dst, comp)?;
    let rps = resolve_rows_per_strip(dst, req_rps)?;
    set_tag(dst, tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))?;
    if let Some(s) = src {
        copy_tags(s, dst, copy_list);
    }
    Ok(())
}

/// Resolves `RowsPerStrip` to `req` if given, or `default_strip_size(0)`.
pub fn resolve_rows_per_strip(file: &TiffFile<BoxedIo>, req: Option<u32>) -> Result<u32, String> {
    match req {
        Some(r) if r > 0 => Ok(r),
        Some(_) => Err(String::from("rows per strip must be positive")),
        None => map_tiff_err(
            "failed to compute default strip size",
            file.default_strip_size(0),
        ),
    }
}

/// Function signature for concrete tool entrypoints dispatched via [`dispatch_tool`].
pub type ToolRunner = fn(&[String], &mut dyn Write, &mut dyn Write) -> Result<(), String>;

/// Dispatches a tool entrypoint (`Result`-returning) with uniform `<tool>: ` error prefixing.
pub fn dispatch_tool(
    tool: &str,
    args: &[String],
    out: &mut dyn Write,
    err: &mut dyn Write,
    inner: ToolRunner,
) -> i32 {
    if let Err(msg) = inner(args, out, err) {
        if msg
            .strip_prefix(tool)
            .is_some_and(|rest| rest.starts_with(": "))
            || msg.starts_with("usage:")
        {
            let _ = writeln!(err, "{msg}");
        } else {
            let _ = writeln!(err, "{tool}: {msg}");
        }
        return 1;
    }
    0
}

/// Converts a `libtiff_core::Result<T>` error into a contextual `String`.
pub fn map_tiff_err<T>(ctx: &str, res: libtiff_core::Result<T>) -> Result<T, String> {
    res.map_err(|e| format!("{ctx}: {e}"))
}

/// Converts a `std::io::Result<T>` error into a contextual `String`.
pub fn map_io_err<T>(ctx: &str, res: std::io::Result<T>) -> Result<T, String> {
    res.map_err(|e| format!("{ctx}: {e}"))
}

/// Multiplies `a` and `b`, returning `Err(msg.to_owned())` on `usize` overflow.
pub fn checked_mul_msg(a: usize, b: usize, msg: &str) -> Result<usize, String> {
    a.checked_mul(b).ok_or_else(|| msg.to_owned())
}

/// Multiplies `a` and `b` as `u32`, returning `Err(msg.to_owned())` on `u32` overflow.
pub fn checked_u32_mul_msg(a: u32, b: u32, msg: &str) -> Result<u32, String> {
    a.checked_mul(b).ok_or_else(|| msg.to_owned())
}

/// Computes `usize` byte count for `width * height * factor`, returning `Err(msg.to_owned())` on overflow.
pub fn checked_raster_bytes(
    width: u32,
    height: u32,
    factor: usize,
    msg: &str,
) -> Result<usize, String> {
    usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|px| px.checked_mul(factor))
        .ok_or_else(|| msg.to_owned())
}

/// Verifies that `comp_id` is configured on `file`, returning a uniform diagnostic error if not.
pub fn require_codec(file: &TiffFile<BoxedIo>, comp_id: u16, prefix: &str) -> Result<(), String> {
    if !file.is_codec_configured(comp_id) {
        return Err(if prefix.is_empty() {
            format!("input compression scheme {comp_id} is not configured")
        } else {
            format!("{prefix}: input compression scheme {comp_id} is not configured")
        });
    }
    Ok(())
}

/// Closes a writable [`TiffFile`], mapping any flush/header error with the tool prefix.
pub fn close_tiff_write(file: TiffFile<BoxedIo>, tool: &str) -> Result<(), String> {
    file.close()
        .map(|_| ())
        .map_err(|e| format!("{tool}: failed closing output: {e}"))
}

/// Returns a numeric tag as `u32` (defaulted when present in TIFF defaults).
#[must_use]
pub fn get_u32_defaulted(file: &TiffFile<BoxedIo>, tag: u32) -> Option<u32> {
    file.get_field_defaulted(tag)
        .and_then(|v| v.first_u64())
        .and_then(|n| u32::try_from(n).ok())
}

/// Returns an explicit numeric tag as `u32`.
#[must_use]
pub fn get_u32(file: &TiffFile<BoxedIo>, tag: u32) -> Option<u32> {
    file.get_field(tag)
        .and_then(|v| v.first_u64())
        .and_then(|n| u32::try_from(n).ok())
}

/// Returns a numeric tag as `u16` (defaulted when applicable).
#[must_use]
pub fn get_u16_defaulted(file: &TiffFile<BoxedIo>, tag: u32) -> Option<u16> {
    get_u32_defaulted(file, tag).and_then(|n| u16::try_from(n).ok())
}

/// Returns an explicit string tag value.
#[must_use]
pub fn get_string(file: &TiffFile<BoxedIo>, tag: u32) -> Option<String> {
    match file.get_field(tag)?.as_ref() {
        TagValue::Ascii(s) => Some(s.clone()),
        TagValue::MultiAscii(v) => v.first().cloned(),
        _ => None,
    }
}

/// Reads a single floating-point or rational tag as `f64`.
#[must_use]
pub fn get_f64(file: &TiffFile<BoxedIo>, tag: u32) -> Option<f64> {
    file.get_field(tag)
        .and_then(|v| v.to_f64_lossy_vec())
        .and_then(|vec| vec.into_iter().next())
}

/// Returns `(x_dpi, y_dpi)` converted to dots per inch using `ResolutionUnit` (`2` = inch, `3` = cm).
#[must_use]
pub fn get_resolution_dpi(file: &TiffFile<BoxedIo>) -> (Option<f64>, Option<f64>) {
    let unit = get_u16_defaulted(file, tag_ids::RESOLUTIONUNIT).unwrap_or(2);
    let scale = if unit == 3 { 2.54 } else { 1.0 };
    let x = get_f64(file, tag_ids::XRESOLUTION).map(|v| v * scale);
    let y = get_f64(file, tag_ids::YRESOLUTION).map(|v| v * scale);
    (x, y)
}

/// Decoded plane-major raster buffer used for layout conversion, cropping, rotation, and comparison.
#[derive(Debug, Clone)]
pub struct RasterBuffer {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Samples per pixel.
    pub spp: u16,
    /// Per-sample bit widths (`len == spp`).
    pub bps: Vec<u16>,
    /// Active planar configuration of `planes`.
    pub planar: PlanarConfig,
    /// Decoded row-major plane buffers (`1` buffer for `Contig`, `spp` buffers for `Separate`).
    pub planes: Vec<Vec<u8>>,
    /// Byte stride per scanline for each plane in `planes`.
    pub strides: Vec<usize>,
    /// Live cumulative allocation reservations backing `planes`.
    #[doc(hidden)]
    pub reservations: Vec<Arc<OwnedAllocReservation>>,
}

/// Computes total bits per pixel for a TIFF sample plane with overflow protection.
#[doc(hidden)]
pub fn plane_bpp_checked(bps: &[u16], planar: PlanarConfig, plane: u16) -> Result<usize, String> {
    match planar {
        PlanarConfig::Contig => {
            let mut total = 0usize;
            for &b in bps {
                let Some(next) = total.checked_add(usize::from(b)) else {
                    return Err("bits per pixel overflows usize".to_owned());
                };
                total = next;
            }
            Ok(total)
        }
        PlanarConfig::Separate => Ok(usize::from(bps[usize::from(plane)])),
    }
}

/// Computes total byte count of a raster plane with overflow protection.
#[doc(hidden)]
pub fn checked_plane_bytes(height: usize, row_bytes: usize) -> Result<usize, String> {
    let Some(total) = height.checked_mul(row_bytes) else {
        return Err("raster plane size overflows usize".to_owned());
    };
    Ok(total)
}

/// Computes scanline stride and total byte count of a raster plane with overflow protection.
#[doc(hidden)]
pub fn checked_plane_layout(
    w_px: usize,
    h_px: usize,
    bpp: usize,
) -> Result<(usize, usize), String> {
    let stride = w_px.checked_mul(bpp).map(|bits| bits.div_ceil(8));
    let bytes = stride.and_then(|s| h_px.checked_mul(s));
    match (stride, bytes) {
        (Some(s), Some(total)) => Ok((s, total)),
        _ => Err("raster buffer size overflows usize".to_owned()),
    }
}

/// Computes byte offset and byte width for a tile horizontal span.
#[doc(hidden)]
pub fn tile_x_span(x: u32, valid_cols: u32, bpp_plane: usize) -> Result<(usize, usize), String> {
    let x_u = usize::try_from(x).unwrap_or(0);
    let cols_u = usize::try_from(valid_cols).unwrap_or(0);
    match (x_u.checked_mul(bpp_plane), cols_u.checked_mul(bpp_plane)) {
        (Some(x_bits), Some(col_bits)) => Ok((x_bits / 8, col_bits.div_ceil(8))),
        _ => Err("tile bit offset overflows usize".to_owned()),
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_tile_rows(
    src: &[u8],
    src_stride: usize,
    src_y: u32,
    src_x_byte: usize,
    dst: &mut [u8],
    dst_stride: usize,
    dst_y: u32,
    dst_x_byte: usize,
    copy_rows: u32,
    valid_bytes: usize,
) -> Result<(), String> {
    for r in 0..copy_rows {
        let sy = usize::try_from(src_y + r).unwrap_or(0);
        let dy = usize::try_from(dst_y + r).unwrap_or(0);
        let src_off = sy * src_stride + src_x_byte;
        let dst_off = dy * dst_stride + dst_x_byte;
        let (Some(s), Some(d)) = (
            src.get(src_off..src_off + valid_bytes),
            dst.get_mut(dst_off..dst_off + valid_bytes),
        ) else {
            return Err("tile row slice exceeds buffer".to_owned());
        };
        d.copy_from_slice(s);
    }
    Ok(())
}

/// Reads an entire stripped or tiled directory into a [`RasterBuffer`].
pub fn read_raster_buffer(src: &mut TiffFile<BoxedIo>) -> Result<RasterBuffer, String> {
    let comp_id = get_u16_defaulted(src, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    if !src.is_codec_configured(comp_id) {
        return Err(format!(
            "input compression scheme {comp_id} is not configured"
        ));
    }

    let width = req_u32_field(src, tag_ids::IMAGEWIDTH, "ImageWidth")?;
    let height = req_u32_field(src, tag_ids::IMAGELENGTH, "ImageLength")?;
    let spp = opt_u16_field(src, tag_ids::SAMPLESPERPIXEL)
        .unwrap_or(1)
        .max(1);
    let bps = read_bps_vec(src, spp);
    let planar_raw = get_u16_defaulted(src, tag_ids::PLANARCONFIG).unwrap_or(1);
    let planar = map_tiff_err("invalid PlanarConfig", PlanarConfig::from_u16(planar_raw))?;

    let num_planes = if planar == PlanarConfig::Separate {
        spp
    } else {
        1
    };
    let h_usize = usize::try_from(height).unwrap_or(0);
    let w_usize = usize::try_from(width).unwrap_or(0);
    let tracker = src.tracker_arc();
    let mut planes = Vec::with_capacity(usize::from(num_planes));
    let mut strides = Vec::with_capacity(usize::from(num_planes));
    let mut reservations = Vec::with_capacity(usize::from(num_planes));

    if src.is_tiled() {
        let tw = req_u32_field(src, tag_ids::TILEWIDTH, "TileWidth")?;
        let th = req_u32_field(src, tag_ids::TILELENGTH, "TileLength")?;
        let tile_row_bytes = src.tile_row_size().map_err(tiff_err)?;
        let tile_bytes = src.tile_size().map_err(tiff_err)?;
        let mut tile_buf = alloc_budgeted_cli_vec(&tracker, tile_bytes)?;

        for plane in 0..num_planes {
            let bpp_plane = plane_bpp_checked(&bps, planar, plane)?;
            let (row_bytes, plane_bytes) = checked_plane_layout(w_usize, h_usize, bpp_plane)?;
            let mut out = alloc_budgeted_cli_vec(&tracker, plane_bytes)?;
            let mut y = 0u32;
            while y < height {
                let copy_rows = (height - y).min(th);
                let mut x = 0u32;
                while x < width {
                    let valid_cols = (width - x).min(tw);
                    let tile = src.compute_tile(x, y, 0, plane).map_err(tiff_err)?;
                    let _ = src
                        .read_encoded_tile(tile, &mut tile_buf)
                        .map_err(tiff_err)?;
                    let (dst_x_byte, valid_bytes) = tile_x_span(x, valid_cols, bpp_plane)?;
                    copy_tile_rows(
                        &tile_buf,
                        tile_row_bytes,
                        0,
                        0,
                        &mut out,
                        row_bytes,
                        y,
                        dst_x_byte,
                        copy_rows,
                        valid_bytes,
                    )?;
                    x = x.saturating_add(tw);
                }
                y = y.saturating_add(th);
            }
            let (out_vec, out_res) = out.into_parts();
            planes.push(out_vec);
            strides.push(row_bytes);
            reservations.extend(out_res);
        }
    } else {
        let row_bytes = src.vstrip_size(1).map_err(tiff_err)?;
        let photo = opt_u16_field(src, tag_ids::PHOTOMETRIC).unwrap_or(1);
        let strip_fast = if photo != 6
            && let (Ok(nstrips), Ok(strip_sz)) = (src.number_of_strips(), src.strip_size())
            && nstrips > 0
            && strip_sz > 0
            && row_bytes > 0
            && strip_sz.is_multiple_of(row_bytes)
            && let Ok(rps) = u32::try_from(strip_sz / row_bytes)
            && rps > 0
        {
            let spp_u32 = u32::from(num_planes);
            let per_plane = nstrips / spp_u32;
            (nstrips == per_plane * spp_u32 && per_plane == height.div_ceil(rps))
                .then_some((per_plane, rps))
        } else {
            None
        };
        for plane in 0..num_planes {
            let plane_bytes = checked_plane_bytes(h_usize, row_bytes)?;
            let mut out = alloc_budgeted_cli_vec(&tracker, plane_bytes)?;
            if let Some((per_plane, rps)) = strip_fast {
                let mut row = 0u32;
                for s in 0..per_plane {
                    let strip_idx = u32::from(plane) * per_plane + s;
                    let rows_here = (height - row).min(rps);
                    let bytes_here = usize::try_from(rows_here).unwrap_or(0) * row_bytes;
                    let off = usize::try_from(row).unwrap_or(0) * row_bytes;
                    let got = src
                        .read_encoded_strip(strip_idx, &mut out[off..off + bytes_here])
                        .map_err(tiff_err)?;
                    if got < bytes_here {
                        return Err(format!("truncated strip {strip_idx}"));
                    }
                    row += rows_here;
                }
            } else {
                for row in 0..height {
                    let start = usize::try_from(row).unwrap_or(0) * row_bytes;
                    let _ = src
                        .read_scanline(&mut out[start..start + row_bytes], row, plane)
                        .map_err(tiff_err)?;
                }
            }
            let (out_vec, out_res) = out.into_parts();
            planes.push(out_vec);
            strides.push(row_bytes);
            reservations.extend(out_res);
        }
    }

    Ok(RasterBuffer {
        width,
        height,
        spp,
        bps,
        planar,
        planes,
        strides,
        reservations,
    })
}

/// Decoded raw raster dimensions, layout, and contiguous sample byte buffer.
pub type RawRasterData = (u32, u32, u16, u16, PlanarConfig, Vec<u8>);

/// Decoded raw raster dimensions, layout, and tracked contiguous sample byte buffer.
pub type TrackedRawRasterData = (u32, u32, u16, u16, PlanarConfig, TrackedVec);

/// Reads all pixels from the active directory as tracked contiguous sample bytes (handling
/// stripped and tiled, contig and separate inputs).
pub fn read_raw_contig_or_separate_scanlines_tracked(
    file: &mut TiffFile<BoxedIo>,
) -> Result<TrackedRawRasterData, String> {
    let buf = read_raster_buffer(file)?;
    let orig_planar = buf.planar;
    let bps = buf.bps[0];
    let contig = if buf.planar == PlanarConfig::Contig || buf.spp <= 1 {
        buf
    } else {
        convert_planar_tracked(&buf, PlanarConfig::Contig, &file.tracker_arc())?
    };
    let data = contig.planes.into_iter().next().unwrap_or_default();
    let res = contig.reservations.into_iter().next();
    Ok((
        contig.width,
        contig.height,
        contig.spp,
        bps,
        orig_planar,
        TrackedVec::from_parts(data, res),
    ))
}

/// Reads all pixels from the active directory as contiguous sample bytes (handling stripped and
/// tiled, contig and separate inputs).
pub fn read_raw_contig_or_separate_scanlines(
    file: &mut TiffFile<BoxedIo>,
) -> Result<RawRasterData, String> {
    let (w, h, spp, bps, orig_planar, data) = read_raw_contig_or_separate_scanlines_tracked(file)?;
    Ok((w, h, spp, bps, orig_planar, data.into_vec()))
}

fn validate_plane_span(
    plane: &[u8],
    w: usize,
    h: usize,
    pixel_bytes: usize,
    src_stride: usize,
    label: &str,
) -> Result<(), String> {
    let expected_src_stride =
        checked_mul_msg(w, pixel_bytes, "raster buffer size overflows usize")?;
    let needed_src = checked_plane_bytes(h, src_stride)?;
    if src_stride < expected_src_stride || plane.len() < needed_src {
        return Err(format!(
            "{label} too small/narrow (stride={src_stride}, expected>={expected_src_stride}, len={}, need>={needed_src})",
            plane.len()
        ));
    }
    Ok(())
}

fn convert_planar_inner(
    buf: &RasterBuffer,
    dst_planar: PlanarConfig,
    tracker: Option<&Arc<AllocTracker>>,
) -> Result<RasterBuffer, String> {
    if buf.planar == dst_planar || buf.spp <= 1 {
        return Ok(buf.clone());
    }
    if buf.bps.iter().any(|&b| !b.is_multiple_of(8)) {
        return Err(
            "changing PlanarConfiguration requires byte-aligned BitsPerSample (multiple of 8)"
                .to_owned(),
        );
    }
    let sample_bytes: Vec<usize> = buf.bps.iter().map(|&b| usize::from(b / 8)).collect();
    if sample_bytes.len() != usize::from(buf.spp) {
        return Err("BitsPerSample count does not match SamplesPerPixel".to_owned());
    }
    let pixel_bytes: usize = sample_bytes.iter().copied().sum();
    let w = usize::try_from(buf.width).unwrap_or(0);
    let h = usize::try_from(buf.height).unwrap_or(0);

    match dst_planar {
        PlanarConfig::Separate => {
            let (Some(contig), Some(&src_stride)) = (buf.planes.first(), buf.strides.first())
            else {
                return Err("missing contiguous raster plane data".to_owned());
            };
            validate_plane_span(contig, w, h, pixel_bytes, src_stride, "contiguous plane")?;
            let mut out_planes = Vec::with_capacity(sample_bytes.len());
            let mut out_strides = Vec::with_capacity(sample_bytes.len());
            let mut out_reservations = Vec::with_capacity(sample_bytes.len());
            let mut sample_off = 0usize;
            for &sb in &sample_bytes {
                let (dst_stride, plane_bytes) = checked_plane_layout(w, h, sb * 8)?;
                let mut plane_buf = alloc_tracked_vec(tracker, plane_bytes, 0u8)?;
                for y in 0..h {
                    let row_src = &contig[y * src_stride..];
                    let row_dst = &mut plane_buf[y * dst_stride..];
                    for x in 0..w {
                        let s = x * pixel_bytes + sample_off;
                        let d = x * sb;
                        row_dst[d..d + sb].copy_from_slice(&row_src[s..s + sb]);
                    }
                }
                sample_off += sb;
                let (p_vec, p_res) = plane_buf.into_parts();
                out_planes.push(p_vec);
                out_strides.push(dst_stride);
                out_reservations.extend(p_res);
            }
            Ok(RasterBuffer {
                width: buf.width,
                height: buf.height,
                spp: buf.spp,
                bps: buf.bps.clone(),
                planar: PlanarConfig::Separate,
                planes: out_planes,
                strides: out_strides,
                reservations: out_reservations,
            })
        }
        PlanarConfig::Contig => {
            if buf.planes.len() < sample_bytes.len() || buf.strides.len() < sample_bytes.len() {
                return Err("separate plane count does not match SamplesPerPixel".to_owned());
            }
            for (s_idx, &sb) in sample_bytes.iter().enumerate() {
                validate_plane_span(
                    &buf.planes[s_idx],
                    w,
                    h,
                    sb,
                    buf.strides[s_idx],
                    "separate plane",
                )?;
            }
            let (dst_stride, contig_bytes) = checked_plane_layout(w, h, pixel_bytes * 8)?;
            let mut contig = alloc_tracked_vec(tracker, contig_bytes, 0u8)?;
            let mut sample_off = 0usize;
            for (s_idx, &sb) in sample_bytes.iter().enumerate() {
                let plane_buf = &buf.planes[s_idx];
                let src_stride = buf.strides[s_idx];
                for y in 0..h {
                    let row_src = &plane_buf[y * src_stride..];
                    let row_dst = &mut contig[y * dst_stride..];
                    for x in 0..w {
                        let s = x * sb;
                        let d = x * pixel_bytes + sample_off;
                        row_dst[d..d + sb].copy_from_slice(&row_src[s..s + sb]);
                    }
                }
                sample_off += sb;
            }
            let (c_vec, c_res) = contig.into_parts();
            Ok(RasterBuffer {
                width: buf.width,
                height: buf.height,
                spp: buf.spp,
                bps: buf.bps.clone(),
                planar: PlanarConfig::Contig,
                planes: vec![c_vec],
                strides: vec![dst_stride],
                reservations: c_res.into_iter().collect(),
            })
        }
    }
}

/// Converts a [`RasterBuffer`] to `dst_planar` when byte-aligned multi-sample reorganization is needed.
pub fn convert_planar(
    buf: &RasterBuffer,
    dst_planar: PlanarConfig,
) -> Result<RasterBuffer, String> {
    convert_planar_inner(buf, dst_planar, None)
}

/// Converts a [`RasterBuffer`] to `dst_planar`, accounting allocations against `tracker`.
pub fn convert_planar_tracked(
    buf: &RasterBuffer,
    dst_planar: PlanarConfig,
    tracker: &Arc<AllocTracker>,
) -> Result<RasterBuffer, String> {
    convert_planar_inner(buf, dst_planar, Some(tracker))
}

/// Writes a [`RasterBuffer`] into `dst` configured with `layout`.
pub fn write_raster_buffer(
    dst: &mut TiffFile<BoxedIo>,
    buf: &RasterBuffer,
    layout: ResolvedLayout,
) -> Result<(), String> {
    let num_planes = if buf.planar == PlanarConfig::Separate {
        buf.spp
    } else {
        1
    };
    let tracker = dst.tracker_arc();

    match layout {
        ResolvedLayout::Tiled {
            width: tw,
            height: th,
        } => {
            let dst_tile_row_bytes = dst.tile_row_size().map_err(tiff_err)?;
            let dst_tile_bytes = dst.tile_size().map_err(tiff_err)?;
            let mut tile_buf = alloc_budgeted_cli_vec(&tracker, dst_tile_bytes)?;

            for plane in 0..num_planes {
                let p_idx = usize::from(plane);
                let plane_data = &buf.planes[p_idx];
                let src_stride = buf.strides[p_idx];
                let bpp_plane = plane_bpp_checked(&buf.bps, buf.planar, plane)?;

                let mut y = 0u32;
                while y < buf.height {
                    let copy_rows = (buf.height - y).min(th);
                    let mut x = 0u32;
                    while x < buf.width {
                        let valid_cols = (buf.width - x).min(tw);
                        tile_buf.fill(0);
                        let (src_x_byte, valid_bytes) = tile_x_span(x, valid_cols, bpp_plane)?;
                        copy_tile_rows(
                            plane_data,
                            src_stride,
                            y,
                            src_x_byte,
                            &mut tile_buf,
                            dst_tile_row_bytes,
                            0,
                            0,
                            copy_rows,
                            valid_bytes,
                        )?;
                        let tile = dst.compute_tile(x, y, 0, plane).map_err(tiff_err)?;
                        let _ = dst.write_encoded_tile(tile, &tile_buf).map_err(tiff_err)?;
                        x = x.saturating_add(tw);
                    }
                    y = y.saturating_add(th);
                }
            }
        }
        ResolvedLayout::Stripped { .. } => {
            let dst_row_bytes = dst.vstrip_size(1).map_err(tiff_err)?;
            let photo = opt_u16_field(dst, tag_ids::PHOTOMETRIC).unwrap_or(1);
            let strip_fast = if photo != 6
                && let (Ok(nstrips), Ok(strip_sz)) = (dst.number_of_strips(), dst.strip_size())
                && nstrips > 0
                && strip_sz > 0
                && dst_row_bytes > 0
                && strip_sz.is_multiple_of(dst_row_bytes)
                && let Ok(rps) = u32::try_from(strip_sz / dst_row_bytes)
                && rps > 0
            {
                let spp_u32 = u32::from(num_planes);
                let per_plane = nstrips / spp_u32;
                (nstrips == per_plane * spp_u32 && per_plane == buf.height.div_ceil(rps))
                    .then_some((per_plane, rps))
            } else {
                None
            };
            let mut scratch: Option<TrackedVec> = None;
            for plane in 0..num_planes {
                let p_idx = usize::from(plane);
                let plane_data = &buf.planes[p_idx];
                let src_stride = buf.strides[p_idx];
                if let Some((per_plane, rps)) = strip_fast
                    && src_stride == dst_row_bytes
                {
                    let mut row = 0u32;
                    for s in 0..per_plane {
                        let strip_idx = u32::from(plane) * per_plane + s;
                        let rows_here = (buf.height - row).min(rps);
                        let bytes_here = usize::try_from(rows_here).unwrap_or(0) * dst_row_bytes;
                        let off = usize::try_from(row).unwrap_or(0) * dst_row_bytes;
                        let _ = dst
                            .write_encoded_strip(strip_idx, &plane_data[off..off + bytes_here])
                            .map_err(tiff_err)?;
                        row += rows_here;
                    }
                } else {
                    for row in 0..buf.height {
                        let src_off = usize::try_from(row).unwrap_or(0) * src_stride;
                        if src_stride >= dst_row_bytes {
                            dst.write_scanline(
                                &plane_data[src_off..src_off + dst_row_bytes],
                                row,
                                plane,
                            )
                            .map_err(tiff_err)?;
                        } else {
                            let sc = match scratch.as_mut() {
                                Some(s) => s,
                                None => {
                                    scratch.insert(alloc_budgeted_cli_vec(&tracker, dst_row_bytes)?)
                                }
                            };
                            sc.fill(0);
                            sc[..src_stride]
                                .copy_from_slice(&plane_data[src_off..src_off + src_stride]);
                            dst.write_scanline(sc, row, plane).map_err(tiff_err)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Writes `rows` of packed scanlines into `file` row-by-row.
pub fn write_scanlines(
    file: &mut TiffFile<BoxedIo>,
    data: &[u8],
    row_bytes: usize,
    height: u32,
) -> Result<(), String> {
    for row in 0..height {
        let start = (row as usize) * row_bytes;
        let end = start + row_bytes;
        let Some(slice) = data.get(start..end) else {
            return Err(format!("internal raster buffer underflow at row {row}"));
        };
        file.write_scanline(slice, row, 0)
            .map_err(|e| format!("failed to write scanline {row}: {e}"))?;
    }
    Ok(())
}

/// Writes separate sample planes into `file`.
pub fn write_separate_scanlines(
    file: &mut TiffFile<BoxedIo>,
    planes: &[Vec<u8>],
    plane_row_bytes: usize,
    height: u32,
) -> Result<(), String> {
    for (sample_u16, plane) in (0u16..).zip(planes.iter()) {
        for row in 0..height {
            let start = (row as usize) * plane_row_bytes;
            let end = start + plane_row_bytes;
            let Some(slice) = plane.get(start..end) else {
                return Err(format!("internal plane buffer underflow at row {row}"));
            };
            file.write_scanline(slice, row, sample_u16)
                .map_err(|e| format!("failed to write plane {sample_u16} row {row}: {e}"))?;
        }
    }
    Ok(())
}

/// Copies pixels from `src` to `dst` using a zero-buffer scanline loop when compatible,
/// or full [`RasterBuffer`] conversion otherwise.
pub fn copy_raster_pixels(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    dst_planar: PlanarConfig,
    layout: ResolvedLayout,
) -> Result<(), String> {
    let src_planar = match opt_u16_field(src, tag_ids::PLANARCONFIG).unwrap_or(1) {
        2 => PlanarConfig::Separate,
        _ => PlanarConfig::Contig,
    };
    let tracker = src.tracker_arc();
    if !src.is_tiled()
        && matches!(layout, ResolvedLayout::Stripped { .. })
        && src_planar == dst_planar
        && let (Ok(src_rb), Ok(dst_rb)) = (src.vstrip_size(1), dst.vstrip_size(1))
        && src_rb == dst_rb
    {
        let height = req_u32_field(src, tag_ids::IMAGELENGTH, "ImageLength")?;
        let spp = opt_u16_field(src, tag_ids::SAMPLESPERPIXEL)
            .unwrap_or(1)
            .max(1);
        let planes = if src_planar == PlanarConfig::Separate {
            spp
        } else {
            1
        };
        if opt_u16_field(src, tag_ids::PHOTOMETRIC).unwrap_or(1) != 6
            && let (Ok(src_ns), Ok(dst_ns), Ok(src_ss), Ok(dst_ss)) = (
                src.number_of_strips(),
                dst.number_of_strips(),
                src.strip_size(),
                dst.strip_size(),
            )
            && src_ns > 0
            && src_ns == dst_ns
            && src_ss > 0
            && src_ss == dst_ss
        {
            let mut strip_buf = alloc_budgeted_cli_vec(&tracker, src_ss)?;
            for strip in 0..src_ns {
                let got = src
                    .read_encoded_strip(strip, &mut strip_buf)
                    .map_err(tiff_err)?;
                let _ = dst
                    .write_encoded_strip(strip, &strip_buf[..got])
                    .map_err(tiff_err)?;
            }
            return Ok(());
        }
        let mut row_buf = alloc_budgeted_cli_vec(&tracker, src_rb)?;
        for plane in 0..planes {
            for row in 0..height {
                let _ = src
                    .read_scanline(&mut row_buf, row, plane)
                    .map_err(tiff_err)?;
                dst.write_scanline(&row_buf, row, plane).map_err(tiff_err)?;
            }
        }
        return Ok(());
    }

    if src.is_tiled()
        && let ResolvedLayout::Tiled {
            width: dst_tw,
            height: dst_th,
        } = layout
        && src_planar == dst_planar
        && req_u32_field(src, tag_ids::TILEWIDTH, "TileWidth").ok() == Some(dst_tw)
        && req_u32_field(src, tag_ids::TILELENGTH, "TileLength").ok() == Some(dst_th)
        && let (Ok(src_tb), Ok(dst_tb), Ok(src_ntiles), Ok(dst_ntiles)) = (
            src.tile_size(),
            dst.tile_size(),
            src.number_of_tiles(),
            dst.number_of_tiles(),
        )
        && src_tb == dst_tb
        && src_ntiles == dst_ntiles
    {
        let mut tile_buf = alloc_budgeted_cli_vec(&tracker, src_tb)?;
        for tile in 0..src_ntiles {
            let _ = src
                .read_encoded_tile(tile, &mut tile_buf)
                .map_err(tiff_err)?;
            let _ = dst.write_encoded_tile(tile, &tile_buf).map_err(tiff_err)?;
        }
        return Ok(());
    }

    if src_planar != dst_planar && is_subsampled_ycbcr(src) {
        return Err(
            "changing PlanarConfiguration on subsampled YCbCr (Photometric=6) is unsupported"
                .to_owned(),
        );
    }

    let raw = read_raster_buffer(src)?;
    if raw.planar == dst_planar || raw.spp <= 1 {
        write_raster_buffer(dst, &raw, layout)
    } else {
        let converted = convert_planar_tracked(&raw, dst_planar, &tracker)?;
        write_raster_buffer(dst, &converted, layout)
    }
}

/// Validates RGBA compatibility and checks that the active directory's codec is configured.
pub fn ensure_rgba_ready(file: &TiffFile<BoxedIo>) -> Result<(), String> {
    let comp_id = get_u16_defaulted(file, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    if !file.is_codec_configured(comp_id) {
        return Err(format!(
            "input compression scheme {comp_id} is not configured"
        ));
    }
    file.rgba_image_ok()
        .map_err(|e| format!("unsupported TIFF format for RGBA: {e}"))
}

/// Converts any RGBA-compatible directory into tracked top-left `ABGR` pixels via `libtiff_core::TiffFile`.
pub fn read_directory_as_rgba_tracked(
    file: &mut TiffFile<BoxedIo>,
) -> Result<(u32, u32, TrackedBuf<u32>), String> {
    ensure_rgba_ready(file)?;
    let img = file
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .map_err(|e| format!("failed to decode RGBA image: {e}"))?;
    let bytes_u64 = u64::try_from(img.pixels.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(4);
    let res = file
        .tracker_arc()
        .try_alloc_owned(bytes_u64)
        .map_err(tiff_err)?;
    Ok((
        img.width,
        img.height,
        TrackedBuf::from_parts(img.pixels, Some(Arc::new(res))),
    ))
}

/// Converts any RGBA-compatible directory into top-left `ABGR` pixels via `libtiff_core::TiffFile`.
pub fn read_directory_as_rgba(
    file: &mut TiffFile<BoxedIo>,
) -> Result<(u32, u32, Vec<u32>), String> {
    let (w, h, abgr) = read_directory_as_rgba_tracked(file)?;
    Ok((w, h, abgr.into_vec()))
}

/// Composites a packed `ABGR` `u32` pixel onto background gray `(bg, bg, bg)` when dropping alpha,
/// returning `[r, g, b]`.
#[must_use]
pub fn composite_abgr_to_rgb(abgr: u32, bg: Option<u8>) -> [u8; 3] {
    let [r, g, b, a] = unpack_abgr(abgr);
    if let Some(bg_val) = bg {
        if a == 255 {
            [r, g, b]
        } else {
            let inv_a = u16::from(255 - a);
            let bg16 = u16::from(bg_val);
            let cr = u16::from(r) + (bg16 * inv_a + 127) / 255;
            let cg = u16::from(g) + (bg16 * inv_a + 127) / 255;
            let cb = u16::from(b) + (bg16 * inv_a + 127) / 255;
            #[allow(clippy::cast_possible_truncation)]
            [cr.min(255) as u8, cg.min(255) as u8, cb.min(255) as u8]
        }
    } else {
        [r, g, b]
    }
}

/// Looks up a [`FieldInfo`] by exact or case-insensitive tag name, or numeric ID string.
#[must_use]
pub fn lookup_field_by_name_or_id<'a>(reg: &'a FieldRegistry, spec: &str) -> Option<&'a FieldInfo> {
    if let Ok(id) = spec.parse::<u32>() {
        return reg.find_field(id, None);
    }
    if let Some(f) = reg
        .fields_for_domain(FieldDomain::Main)
        .find(|f| f.name() == spec)
    {
        return Some(f);
    }
    reg.fields_for_domain(FieldDomain::Main)
        .find(|f| f.name().eq_ignore_ascii_case(spec))
}

/// Consumes the next CLI argument after `flag`, formatting an error with `usage`.
pub fn next_arg<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
    tool: &str,
    usage: &str,
) -> Result<&'a str, String> {
    *idx += 1;
    let Some(arg) = args.get(*idx) else {
        return Err(format!(
            "{tool}: option requires an argument -- '{flag}'\n{usage}"
        ));
    };
    Ok(arg.as_str())
}

/// Parses a positive `u32` option argument.
pub fn parse_pos_u32(val: &str, flag: &str, tool: &str, usage: &str) -> Result<u32, String> {
    let Ok(parsed) = val.parse::<u32>() else {
        return Err(format!("{tool}: invalid {flag} value '{val}'\n{usage}"));
    };
    if parsed == 0 {
        return Err(format!("{tool}: {flag} must be positive\n{usage}"));
    }
    Ok(parsed)
}

/// Parses a non-negative `u64` option argument.
pub fn parse_u64_arg(val: &str, flag: &str, tool: &str, usage: &str) -> Result<u64, String> {
    let Ok(parsed) = val.parse::<u64>() else {
        return Err(format!("{tool}: invalid {flag} value '{val}'\n{usage}"));
    };
    Ok(parsed)
}

/// Parses an `i32` option argument.
pub fn parse_i32_arg(val: &str, flag: &str, tool: &str, usage: &str) -> Result<i32, String> {
    let Ok(parsed) = val.parse::<i32>() else {
        return Err(format!("{tool}: invalid {flag} value '{val}'\n{usage}"));
    };
    Ok(parsed)
}

/// Parses a finite `f64` option argument.
pub fn parse_f64_arg(val: &str, flag: &str, tool: &str, usage: &str) -> Result<f64, String> {
    let Ok(parsed) = val.parse::<f64>() else {
        return Err(format!("{tool}: invalid {flag} value '{val}'\n{usage}"));
    };
    if !parsed.is_finite() {
        return Err(format!("{tool}: {flag} must be finite\n{usage}"));
    }
    Ok(parsed)
}

/// Expands bundled POSIX `getopt` short options (`-sD` -> `["-s", "-D"]`, `-m5` -> `["-m", "5"]`).
///
/// Only flags listed in `bool_flags` or `value_flags` are split; everything after `--`, standalone
/// `-`, `--long` flags, and standalone unrecognized options (such as negative numbers) pass through
/// untouched.
#[must_use]
pub fn expand_short_flags(args: &[String], bool_flags: &str, value_flags: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut after_double_dash = false;
    let mut expect_value = false;

    for arg in args {
        if after_double_dash || expect_value {
            out.push(arg.clone());
            expect_value = false;
            continue;
        }
        if arg == "--" {
            out.push(arg.clone());
            after_double_dash = true;
            continue;
        }
        let Some(rest) = arg.strip_prefix('-') else {
            out.push(arg.clone());
            continue;
        };
        if rest.is_empty() || rest.starts_with('-') {
            out.push(arg.clone());
            continue;
        }
        for (idx, ch) in rest.char_indices() {
            if value_flags.contains(ch) {
                out.push(format!("-{ch}"));
                let tail = &rest[idx + ch.len_utf8()..];
                if tail.is_empty() {
                    expect_value = true;
                } else {
                    out.push(tail.to_owned());
                }
                break;
            }
            if bool_flags.contains(ch) {
                out.push(format!("-{ch}"));
            } else {
                if idx == 0 {
                    out.push(arg.clone());
                } else {
                    out.push(format!("-{}", &rest[idx..]));
                }
                break;
            }
        }
    }
    out
}
