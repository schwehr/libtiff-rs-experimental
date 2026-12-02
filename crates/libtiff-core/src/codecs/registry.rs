// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Built-in and user-overridable TIFF [`CodecRegistry`].

use std::sync::Arc;

use crate::common::{Result, TiffError, compression};

use crate::codec_bridge::{CcittTiffCodec, PixarLogTiffCodec, SgiLogTiffCodec};
use crate::codecs::ccitt::CcittScheme;
use crate::codecs::sgilog::SgiLogScheme;
use crate::codecs::{
    Codec, DeflateCodec, DumpModeCodec, JbigCodec, JpegCodec, LercCodec, LzmaCodec, LzwCodec,
    NextCodec, OjpegCodec, PackBitsCodec, ThunderScanCodec, WebpCodec, ZstdCodec,
};

/// Factory closure producing a fresh boxed [`Codec`] instance.
pub type CodecFactory = Arc<dyn Fn() -> Box<dyn Codec> + Send + Sync>;

/// Canonical metadata for a known or configured TIFF compression scheme.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecInfo {
    /// Numeric `Compression` (`259`) scheme ID.
    pub scheme: u16,
    /// Human-readable codec name.
    pub name: String,
    /// `true` when this scheme is one of the 21 standard built-in TIFF schemes.
    pub is_builtin: bool,
    /// `true` when an active codec implementation factory is registered.
    pub is_configured: bool,
}

/// All 21 built-in TIFF compression schemes and their canonical `LibTIFF` names.
pub const BUILTIN_SCHEMES: &[(u16, &str)] = &[
    (compression::NONE, "None"),
    (compression::CCITT_RLE, "CCITT RLE"),
    (compression::CCITT_FAX3, "CCITT Group 3"),
    (compression::CCITT_FAX4, "CCITT Group 4"),
    (compression::LZW, "LZW"),
    (compression::OJPEG, "Old-style JPEG"),
    (compression::JPEG, "JPEG"),
    (compression::ADOBE_DEFLATE, "AdobeDeflate"),
    (compression::NEXT, "NeXT"),
    (compression::CCITT_RLEW, "CCITT RLE/W"),
    (compression::PACKBITS, "PackBits"),
    (compression::THUNDERSCAN, "ThunderScan"),
    (compression::PIXARLOG, "PixarLog"),
    (compression::DEFLATE, "Deflate"),
    (compression::JBIG, "ISO JBIG"),
    (compression::SGILOG, "SGILog"),
    (compression::SGILOG24, "SGILog24"),
    (compression::LERC, "LERC"),
    (compression::LZMA, "LZMA"),
    (compression::ZSTD, "ZSTD"),
    (compression::WEBP, "WEBP"),
];

#[derive(Clone)]
struct BuiltinEntry {
    scheme: u16,
    name: &'static str,
    factory: Option<CodecFactory>,
}

#[derive(Clone)]
struct UserEntry {
    scheme: u16,
    name: String,
    factory: CodecFactory,
}

/// Registry mapping numeric TIFF `Compression` scheme IDs to [`Codec`] factories.
///
/// Mirrors `LibTIFF`'s built-in table plus LIFO `TIFFRegisterCODEC` / `TIFFUnRegisterCODEC`
/// user overrides: user registrations take precedence over built-ins and are restored
/// when unregistered.
#[derive(Clone)]
pub struct CodecRegistry {
    builtins: Vec<BuiltinEntry>,
    user_codecs: Vec<UserEntry>,
}

impl core::fmt::Debug for CodecRegistry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CodecRegistry")
            .field("builtin_count", &self.builtins.len())
            .field("user_override_count", &self.user_codecs.len())
            .finish()
    }
}

impl Default for CodecRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl CodecRegistry {
    /// Creates an empty registry containing only the 21 unconfigured scheme descriptors
    /// when `include_known_metadata` is handled via [`Self::with_builtins`]; `empty`
    /// starts with zero schemes configured or known.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            builtins: Vec::new(),
            user_codecs: Vec::new(),
        }
    }

    /// Creates a registry populated with all 21 built-in TIFF compression schemes and active
    /// factories (`None`, `CCITT`, `LZW`, `OJPEG`, `JPEG`, `AdobeDeflate`/`Deflate`, `NeXT`,
    /// `PackBits`, `ThunderScan`, `PixarLog`, `ISO JBIG`, `SGILog`/`SGILog24`, `LERC`,
    /// `LZMA`, `ZSTD`, `WEBP`).
    #[must_use]
    pub fn with_builtins() -> Self {
        let builtins = BUILTIN_SCHEMES
            .iter()
            .map(|&(scheme, name)| {
                let factory: Option<CodecFactory> = match scheme {
                    compression::NONE => Some(Arc::new(|| Box::new(DumpModeCodec::new()))),
                    compression::CCITT_RLE => {
                        Some(Arc::new(|| Box::new(CcittTiffCodec::new(CcittScheme::Rle))))
                    }
                    compression::CCITT_FAX3 => Some(Arc::new(|| {
                        Box::new(CcittTiffCodec::new(CcittScheme::Fax3))
                    })),
                    compression::CCITT_FAX4 => Some(Arc::new(|| {
                        Box::new(CcittTiffCodec::new(CcittScheme::Fax4))
                    })),
                    compression::LZW => Some(Arc::new(|| Box::new(LzwCodec::new()))),
                    compression::OJPEG => Some(Arc::new(|| Box::new(OjpegCodec::new()))),
                    compression::JPEG => Some(Arc::new(|| Box::new(JpegCodec::new()))),
                    compression::ADOBE_DEFLATE => {
                        Some(Arc::new(|| Box::new(DeflateCodec::adobe_deflate())))
                    }
                    compression::NEXT => Some(Arc::new(|| Box::new(NextCodec::new()))),
                    compression::CCITT_RLEW => Some(Arc::new(|| {
                        Box::new(CcittTiffCodec::new(CcittScheme::Rlew))
                    })),
                    compression::PACKBITS => Some(Arc::new(|| Box::new(PackBitsCodec::new()))),
                    compression::THUNDERSCAN => {
                        Some(Arc::new(|| Box::new(ThunderScanCodec::new())))
                    }
                    compression::PIXARLOG => Some(Arc::new(|| Box::new(PixarLogTiffCodec::new()))),
                    compression::DEFLATE => {
                        Some(Arc::new(|| Box::new(DeflateCodec::legacy_deflate())))
                    }
                    compression::JBIG => Some(Arc::new(|| Box::new(JbigCodec::new()))),
                    compression::SGILOG => Some(Arc::new(|| {
                        Box::new(SgiLogTiffCodec::new(SgiLogScheme::SgiLog))
                    })),
                    compression::SGILOG24 => Some(Arc::new(|| {
                        Box::new(SgiLogTiffCodec::new(SgiLogScheme::SgiLog24))
                    })),
                    compression::LERC => Some(Arc::new(|| Box::new(LercCodec::new()))),
                    compression::LZMA => Some(Arc::new(|| Box::new(LzmaCodec::new()))),
                    compression::ZSTD => Some(Arc::new(|| Box::new(ZstdCodec::new()))),
                    compression::WEBP => Some(Arc::new(|| Box::new(WebpCodec::new()))),
                    _ => None,
                };
                BuiltinEntry {
                    scheme,
                    name,
                    factory,
                }
            })
            .collect();
        Self {
            builtins,
            user_codecs: Vec::new(),
        }
    }

    /// Registers a user-supplied codec factory for `scheme`.
    ///
    /// If `scheme` already exists (built-in or previously registered), this registration
    /// takes precedence until removed by [`Self::unregister_codec`].
    pub fn register_codec<F>(&mut self, scheme: u16, name: impl Into<String>, factory: F)
    where
        F: Fn() -> Box<dyn Codec> + Send + Sync + 'static,
    {
        self.user_codecs.push(UserEntry {
            scheme,
            name: name.into(),
            factory: Arc::new(factory),
        });
    }

    /// Removes the most recent user registration for `scheme`.
    ///
    /// If a built-in (or earlier user registration) exists for `scheme`, it becomes
    /// active again. Returns [`TiffError::UnsupportedCodec`] if no user registration
    /// exists for `scheme`.
    pub fn unregister_codec(&mut self, scheme: u16) -> Result<()> {
        if let Some(idx) = self.user_codecs.iter().rposition(|e| e.scheme == scheme) {
            self.user_codecs.remove(idx);
            Ok(())
        } else {
            Err(TiffError::UnsupportedCodec(scheme))
        }
    }

    /// Looks up metadata for `scheme`, checking user overrides before built-ins.
    #[must_use]
    pub fn find_codec(&self, scheme: u16) -> Option<CodecInfo> {
        let is_builtin = self.builtins.iter().any(|b| b.scheme == scheme);
        if let Some(u) = self.user_codecs.iter().rev().find(|e| e.scheme == scheme) {
            return Some(CodecInfo {
                scheme: u.scheme,
                name: u.name.clone(),
                is_builtin,
                is_configured: true,
            });
        }
        self.builtins
            .iter()
            .find(|b| b.scheme == scheme)
            .map(|b| CodecInfo {
                scheme: b.scheme,
                name: b.name.to_owned(),
                is_builtin: true,
                is_configured: b.factory.is_some(),
            })
    }

    /// Returns `true` when `scheme` has an active configured factory.
    #[must_use]
    pub fn is_codec_configured(&self, scheme: u16) -> bool {
        self.find_codec(scheme)
            .is_some_and(|info| info.is_configured)
    }

    /// Instantiates a fresh [`Codec`] for `scheme`, or returns [`TiffError::UnsupportedCodec`].
    pub fn create_codec(&self, scheme: u16) -> Result<Box<dyn Codec>> {
        if let Some(u) = self.user_codecs.iter().rev().find(|e| e.scheme == scheme) {
            return Ok((u.factory)());
        }
        if let Some(b) = self.builtins.iter().find(|b| b.scheme == scheme)
            && let Some(factory) = &b.factory
        {
            return Ok(factory());
        }
        Err(TiffError::UnsupportedCodec(scheme))
    }

    /// Lists all currently configured codecs (active user registrations plus unshadowed
    /// configured built-ins), matching `LibTIFF`'s `TIFFGetConfiguredCODECs`.
    #[must_use]
    pub fn get_configured_codecs(&self) -> Vec<CodecInfo> {
        let mut out = Vec::new();
        let mut seen_schemes = Vec::new();
        for u in self.user_codecs.iter().rev() {
            if !seen_schemes.contains(&u.scheme) {
                seen_schemes.push(u.scheme);
                let is_builtin = self.builtins.iter().any(|b| b.scheme == u.scheme);
                out.push(CodecInfo {
                    scheme: u.scheme,
                    name: u.name.clone(),
                    is_builtin,
                    is_configured: true,
                });
            }
        }
        for b in &self.builtins {
            if b.factory.is_some() && !seen_schemes.contains(&b.scheme) {
                seen_schemes.push(b.scheme);
                out.push(CodecInfo {
                    scheme: b.scheme,
                    name: b.name.to_owned(),
                    is_builtin: true,
                    is_configured: true,
                });
            }
        }
        out
    }

    /// Lists all known schemes (all 21 built-in schemes plus any custom user schemes),
    /// indicating whether each is currently configured.
    #[must_use]
    pub fn all_known_codecs(&self) -> Vec<CodecInfo> {
        let mut out = Vec::with_capacity(self.builtins.len() + self.user_codecs.len());
        let mut seen_schemes = Vec::new();
        for b in &self.builtins {
            seen_schemes.push(b.scheme);
            if let Some(u) = self.user_codecs.iter().rev().find(|e| e.scheme == b.scheme) {
                out.push(CodecInfo {
                    scheme: u.scheme,
                    name: u.name.clone(),
                    is_builtin: true,
                    is_configured: true,
                });
            } else {
                out.push(CodecInfo {
                    scheme: b.scheme,
                    name: b.name.to_owned(),
                    is_builtin: true,
                    is_configured: b.factory.is_some(),
                });
            }
        }
        for u in self.user_codecs.iter().rev() {
            if !seen_schemes.contains(&u.scheme) {
                seen_schemes.push(u.scheme);
                out.push(CodecInfo {
                    scheme: u.scheme,
                    name: u.name.clone(),
                    is_builtin: false,
                    is_configured: true,
                });
            }
        }
        out
    }
}
