// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RIFF `WEBP` container demuxer and muxer (`VP8 `, `VP8L`, `VP8X`, `ALPH`, metadata chunks).

use crate::error::{Result, WebpError};

/// RIFF container `FourCC` `"RIFF"`.
pub const RIFF_FOURCC: [u8; 4] = *b"RIFF";
/// WebP form type `FourCC` `"WEBP"`.
pub const WEBP_FOURCC: [u8; 4] = *b"WEBP";
/// Lossy VP8 bitstream chunk `FourCC` `"VP8 "`.
pub const VP8_FOURCC: [u8; 4] = *b"VP8 ";
/// Lossless VP8L bitstream chunk `FourCC` `"VP8L"`.
pub const VP8L_FOURCC: [u8; 4] = *b"VP8L";
/// Extended WebP header chunk `FourCC` `"VP8X"`.
pub const VP8X_FOURCC: [u8; 4] = *b"VP8X";
/// Lossy alpha plane chunk `FourCC` `"ALPH"`.
pub const ALPH_FOURCC: [u8; 4] = *b"ALPH";
/// ICC color profile chunk `FourCC` `"ICCP"`.
pub const ICCP_FOURCC: [u8; 4] = *b"ICCP";
/// EXIF metadata chunk `FourCC` `"EXIF"`.
pub const EXIF_FOURCC: [u8; 4] = *b"EXIF";
/// XMP metadata chunk `FourCC` `"XMP "`.
pub const XMP_FOURCC: [u8; 4] = *b"XMP ";
/// Animation control chunk `FourCC` `"ANIM"`.
pub const ANIM_FOURCC: [u8; 4] = *b"ANIM";
/// Animation frame chunk `FourCC` `"ANMF"`.
pub const ANMF_FOURCC: [u8; 4] = *b"ANMF";

/// `VP8X` feature flag indicating animation chunks (`ANIM`/`ANMF`).
pub const VP8X_FLAG_ANIMATION: u32 = 0x0000_0002;
/// `VP8X` feature flag indicating an `XMP ` chunk.
pub const VP8X_FLAG_XMP: u32 = 0x0000_0004;
/// `VP8X` feature flag indicating an `EXIF` chunk.
pub const VP8X_FLAG_EXIF: u32 = 0x0000_0008;
/// `VP8X` feature flag indicating alpha transparency (`ALPH` or alpha-carrying `VP8L`).
pub const VP8X_FLAG_ALPHA: u32 = 0x0000_0010;
/// `VP8X` feature flag indicating an `ICCP` chunk.
pub const VP8X_FLAG_ICCP: u32 = 0x0000_0020;

/// Parsed `VP8X` extended WebP header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp8xHeader {
    /// Bitfield of `VP8X_FLAG_*` feature bits.
    pub flags: u32,
    /// Canvas width in pixels (`1..=16_777_216`).
    pub canvas_width: u32,
    /// Canvas height in pixels (`1..=16_777_216`).
    pub canvas_height: u32,
}

/// Primary image bitstream payload extracted from a RIFF `WEBP` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImagePayload<'a> {
    /// Lossy `VP8 ` bitstream with optional accompanying `ALPH` chunk bytes.
    Lossy {
        /// Raw `VP8 ` chunk payload.
        vp8: &'a [u8],
        /// Optional raw `ALPH` chunk payload (valid only in `VP8X` containers).
        alph: Option<&'a [u8]>,
    },
    /// Lossless `VP8L` bitstream chunk payload.
    Lossless {
        /// Raw `VP8L` chunk payload.
        vp8l: &'a [u8],
    },
}

/// Demuxed RIFF `WEBP` image and optional metadata chunk slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DemuxedWebp<'a> {
    /// Extended `VP8X` header if the file uses the extended WebP format.
    pub vp8x: Option<Vp8xHeader>,
    /// Primary `VP8 ` (+ optional `ALPH`) or `VP8L` image payload.
    pub payload: ImagePayload<'a>,
    /// Optional `ICCP` profile chunk payload.
    pub iccp: Option<&'a [u8]>,
    /// Optional `EXIF` metadata chunk payload.
    pub exif: Option<&'a [u8]>,
    /// Optional `XMP ` metadata chunk payload.
    pub xmp: Option<&'a [u8]>,
}

/// Optional metadata chunks to embed when muxing a RIFF `WEBP` container.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MuxOptions<'a> {
    /// Optional ICC profile payload (`ICCP` chunk).
    pub iccp: Option<&'a [u8]>,
    /// Optional EXIF metadata payload (`EXIF` chunk).
    pub exif: Option<&'a [u8]>,
    /// Optional XMP metadata payload (`XMP ` chunk).
    pub xmp: Option<&'a [u8]>,
}

fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_u24_le(bytes: &[u8]) -> u32 {
    u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16)
}

fn parse_vp8x(chunk: &[u8]) -> Result<Vp8xHeader> {
    if chunk.len() != 10 {
        return Err(WebpError::InvalidContainer("VP8X chunk must be 10 bytes"));
    }
    let flags = read_u32_le(&chunk[0..4]);
    let canvas_width = read_u24_le(&chunk[4..7]) + 1;
    let canvas_height = read_u24_le(&chunk[7..10]) + 1;
    if u64::from(canvas_width) * u64::from(canvas_height) > u64::from(u32::MAX) {
        return Err(WebpError::InvalidContainer(
            "VP8X canvas area exceeds 32-bit pixel limit",
        ));
    }
    Ok(Vp8xHeader {
        flags,
        canvas_width,
        canvas_height,
    })
}

/// Demux a RIFF `WEBP` byte stream into its image bitstream and optional metadata chunks.
///
/// Unknown metadata chunks (such as `ICCP`, `EXIF`, `XMP `, or unregistered `FourCC` chunks in
/// extended `VP8X` files) are skipped cleanly without failing. Animated WebP (`ANIM`/`ANMF`)
/// returns [`WebpError::UnsupportedFeature`].
pub fn demux_webp(data: &[u8]) -> Result<DemuxedWebp<'_>> {
    if data.len() < 12 {
        return Err(WebpError::InvalidContainer(
            "RIFF WebP header shorter than 12 bytes",
        ));
    }
    if data[0..4] != RIFF_FOURCC {
        return Err(WebpError::InvalidContainer("missing RIFF signature"));
    }
    if data[8..12] != WEBP_FOURCC {
        return Err(WebpError::InvalidContainer("missing WEBP form type"));
    }
    let riff_size = read_u32_le(&data[4..8]) as usize;
    if riff_size < 4 {
        return Err(WebpError::InvalidContainer("RIFF size smaller than 4"));
    }
    let Some(riff_end) = riff_size.checked_add(8) else {
        return Err(WebpError::InvalidContainer("RIFF size overflow"));
    };
    if riff_end > data.len() {
        return Err(WebpError::InvalidContainer(
            "RIFF container truncated before declared size",
        ));
    }

    let mut pos = 12usize;
    let mut vp8x: Option<Vp8xHeader> = None;
    let mut alph: Option<&[u8]> = None;
    let mut vp8: Option<&[u8]> = None;
    let mut vp8l: Option<&[u8]> = None;
    let mut iccp: Option<&[u8]> = None;
    let mut exif: Option<&[u8]> = None;
    let mut xmp: Option<&[u8]> = None;
    let mut is_first_chunk = true;

    while pos < riff_end {
        if riff_end - pos < 8 {
            return Err(WebpError::InvalidContainer("truncated RIFF chunk header"));
        }
        let fourcc: [u8; 4] = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
        let chunk_size = read_u32_le(&data[pos + 4..pos + 8]) as usize;
        pos += 8;
        let Some(payload_end) = pos.checked_add(chunk_size) else {
            return Err(WebpError::InvalidContainer("chunk size overflow"));
        };
        if payload_end > riff_end {
            return Err(WebpError::InvalidContainer(
                "RIFF chunk payload extends past container end",
            ));
        }
        let chunk_data = &data[pos..payload_end];
        let pad = chunk_size & 1;
        pos = payload_end.saturating_add(pad).min(riff_end);

        if fourcc == VP8X_FOURCC {
            if !is_first_chunk || vp8x.is_some() {
                return Err(WebpError::InvalidContainer(
                    "VP8X chunk must appear first and at most once",
                ));
            }
            let hdr = parse_vp8x(chunk_data)?;
            if (hdr.flags & VP8X_FLAG_ANIMATION) != 0 {
                return Err(WebpError::UnsupportedFeature(
                    "animated WebP is not supported",
                ));
            }
            vp8x = Some(hdr);
        } else if fourcc == ANIM_FOURCC || fourcc == ANMF_FOURCC {
            return Err(WebpError::UnsupportedFeature(
                "animated WebP is not supported",
            ));
        } else if fourcc == ALPH_FOURCC {
            if vp8x.is_none() {
                return Err(WebpError::InvalidContainer(
                    "ALPH chunk requires preceding VP8X header",
                ));
            }
            if alph.is_some() || vp8.is_some() || vp8l.is_some() {
                return Err(WebpError::InvalidContainer(
                    "duplicate or out-of-order ALPH chunk",
                ));
            }
            alph = Some(chunk_data);
        } else if fourcc == VP8_FOURCC {
            if vp8.is_some() || vp8l.is_some() {
                return Err(WebpError::InvalidContainer(
                    "multiple image bitstream chunks",
                ));
            }
            vp8 = Some(chunk_data);
        } else if fourcc == VP8L_FOURCC {
            if vp8.is_some() || vp8l.is_some() {
                return Err(WebpError::InvalidContainer(
                    "multiple image bitstream chunks",
                ));
            }
            if alph.is_some() {
                return Err(WebpError::InvalidContainer(
                    "ALPH chunk cannot precede VP8L lossless bitstream",
                ));
            }
            vp8l = Some(chunk_data);
        } else if fourcc == ICCP_FOURCC {
            if vp8x.is_some() && iccp.is_none() {
                iccp = Some(chunk_data);
            }
        } else if fourcc == EXIF_FOURCC {
            if vp8x.is_some() && exif.is_none() {
                exif = Some(chunk_data);
            }
        } else if fourcc == XMP_FOURCC {
            if vp8x.is_some() && xmp.is_none() {
                xmp = Some(chunk_data);
            }
        } else if vp8x.is_none() {
            return Err(WebpError::InvalidContainer(
                "unexpected metadata chunk in simple WebP container without VP8X",
            ));
        }
        is_first_chunk = false;
    }

    let payload = match (vp8, vp8l) {
        (Some(vp8_data), None) => ImagePayload::Lossy {
            vp8: vp8_data,
            alph,
        },
        (None, Some(vp8l_data)) => ImagePayload::Lossless { vp8l: vp8l_data },
        (None, None) => {
            return Err(WebpError::InvalidContainer(
                "RIFF WebP container contains neither VP8 nor VP8L bitstream",
            ));
        }
        (Some(_), Some(_)) => unreachable!(),
    };

    Ok(DemuxedWebp {
        vp8x,
        payload,
        iccp,
        exif,
        xmp,
    })
}

fn push_chunk(out: &mut Vec<u8>, fourcc: [u8; 4], payload: &[u8]) -> Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| WebpError::InvalidInput("chunk exceeds 4 GiB RIFF limit"))?;
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
    if !payload.len().is_multiple_of(2) {
        out.push(0);
    }
    Ok(())
}

fn write_vp8x_header(out: &mut Vec<u8>, flags: u32, width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 || width > 16_777_216 || height > 16_777_216 {
        return Err(WebpError::InvalidInput("invalid WebP canvas dimensions"));
    }
    let mut buf = [0u8; 10];
    buf[0..4].copy_from_slice(&flags.to_le_bytes());
    let w1 = width - 1;
    let h1 = height - 1;
    buf[4] = (w1 & 0xFF) as u8;
    buf[5] = ((w1 >> 8) & 0xFF) as u8;
    buf[6] = ((w1 >> 16) & 0xFF) as u8;
    buf[7] = (h1 & 0xFF) as u8;
    buf[8] = ((h1 >> 8) & 0xFF) as u8;
    buf[9] = ((h1 >> 16) & 0xFF) as u8;
    push_chunk(out, VP8X_FOURCC, &buf)
}

fn finalize_riff(mut out: Vec<u8>) -> Result<Vec<u8>> {
    let riff_len = u32::try_from(out.len() - 8)
        .map_err(|_| WebpError::InvalidInput("RIFF container exceeds 4 GiB limit"))?;
    out[4..8].copy_from_slice(&riff_len.to_le_bytes());
    Ok(out)
}

/// Mux a lossy `VP8 ` bitstream, optional `ALPH` chunk, and optional metadata into a RIFF `WEBP` container.
pub fn mux_vp8(
    vp8: &[u8],
    alph: Option<&[u8]>,
    width: u32,
    height: u32,
    meta: &MuxOptions<'_>,
) -> Result<Vec<u8>> {
    let needs_vp8x =
        alph.is_some() || meta.iccp.is_some() || meta.exif.is_some() || meta.xmp.is_some();
    let mut out = Vec::with_capacity(32 + vp8.len() + alph.map_or(0, <[u8]>::len));
    out.extend_from_slice(&RIFF_FOURCC);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&WEBP_FOURCC);

    if needs_vp8x {
        let mut flags = 0u32;
        if meta.iccp.is_some() {
            flags |= VP8X_FLAG_ICCP;
        }
        if alph.is_some() {
            flags |= VP8X_FLAG_ALPHA;
        }
        if meta.exif.is_some() {
            flags |= VP8X_FLAG_EXIF;
        }
        if meta.xmp.is_some() {
            flags |= VP8X_FLAG_XMP;
        }
        write_vp8x_header(&mut out, flags, width, height)?;
        if let Some(iccp) = meta.iccp {
            push_chunk(&mut out, ICCP_FOURCC, iccp)?;
        }
        if let Some(alph_data) = alph {
            push_chunk(&mut out, ALPH_FOURCC, alph_data)?;
        }
    }

    push_chunk(&mut out, VP8_FOURCC, vp8)?;
    if needs_vp8x {
        if let Some(exif) = meta.exif {
            push_chunk(&mut out, EXIF_FOURCC, exif)?;
        }
        if let Some(xmp) = meta.xmp {
            push_chunk(&mut out, XMP_FOURCC, xmp)?;
        }
    }
    finalize_riff(out)
}

/// Mux a lossless `VP8L` bitstream and optional metadata into a RIFF `WEBP` container.
pub fn mux_vp8l(
    vp8l: &[u8],
    width: u32,
    height: u32,
    has_alpha: bool,
    meta: &MuxOptions<'_>,
) -> Result<Vec<u8>> {
    let needs_vp8x = meta.iccp.is_some() || meta.exif.is_some() || meta.xmp.is_some();
    let mut out = Vec::with_capacity(32 + vp8l.len());
    out.extend_from_slice(&RIFF_FOURCC);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&WEBP_FOURCC);

    if needs_vp8x {
        let mut flags = 0u32;
        if meta.iccp.is_some() {
            flags |= VP8X_FLAG_ICCP;
        }
        if has_alpha {
            flags |= VP8X_FLAG_ALPHA;
        }
        if meta.exif.is_some() {
            flags |= VP8X_FLAG_EXIF;
        }
        if meta.xmp.is_some() {
            flags |= VP8X_FLAG_XMP;
        }
        write_vp8x_header(&mut out, flags, width, height)?;
        if let Some(iccp) = meta.iccp {
            push_chunk(&mut out, ICCP_FOURCC, iccp)?;
        }
    }

    push_chunk(&mut out, VP8L_FOURCC, vp8l)?;
    if needs_vp8x {
        if let Some(exif) = meta.exif {
            push_chunk(&mut out, EXIF_FOURCC, exif)?;
        }
        if let Some(xmp) = meta.xmp {
            push_chunk(&mut out, XMP_FOURCC, xmp)?;
        }
    }
    finalize_riff(out)
}
