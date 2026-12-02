// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Directory formatter mirroring C `libtiff`'s `TIFFPrintDirectory`.

use core::fmt;

use crate::tags::catalog::tag_ids;
use crate::tags::registry::FieldRegistry;
use crate::tags::types::FieldDomain;
use crate::tags::values::{TagStore, TagValue};

/// Bitflags controlling optional verbose sections in [`print_directory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PrintFlags(u32);

impl PrintFlags {
    /// Print standard directory fields and custom/anonymous tags only.
    pub const NONE: Self = Self(0x0000);
    /// Print strip/tile offset and byte-count tables (`TIFFPRINT_STRIPS`).
    pub const STRIPS: Self = Self(0x0001);
    /// Print `TransferFunction` curve values (`TIFFPRINT_CURVES`).
    pub const CURVES: Self = Self(0x0002);
    /// Print `ColorMap` palette entries (`TIFFPRINT_COLORMAP`).
    pub const COLORMAP: Self = Self(0x0004);
    /// Print JPEG quantization tables (`TIFFPRINT_JPEGQTABLES` = `0x0100`).
    pub const JPEG_QTABLES: Self = Self(0x0100);
    /// Print JPEG DC Huffman tables (`TIFFPRINT_JPEGDCTABLES` = `0x0200`).
    pub const JPEG_DC_TABLES: Self = Self(0x0200);
    /// Print JPEG AC Huffman tables (`TIFFPRINT_JPEGACTABLES` = `0x0400`).
    pub const JPEG_AC_TABLES: Self = Self(0x0400);
    /// Compatibility alias for `TIFFPRINT_JPEGTABLES` (`0x0200`).
    pub const JPEG_TABLES: Self = Self(0x0200);
    /// Enable all optional print sections.
    pub const ALL: Self = Self(0x0707);

    /// Constructs [`PrintFlags`] from raw bitmask bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw bitmask.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` if all bits in `other` are enabled.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Formats a directory into `out` mirroring `TIFFPrintDirectory`.
pub fn print_directory(
    out: &mut impl fmt::Write,
    store: &TagStore,
    registry: &FieldRegistry,
    flags: PrintFlags,
    dir_offset: Option<u64>,
) -> fmt::Result {
    print_directory_dyn(out, store, registry, flags, dir_offset)
}

fn print_directory_dyn(
    out: &mut dyn fmt::Write,
    store: &TagStore,
    registry: &FieldRegistry,
    flags: PrintFlags,
    dir_offset: Option<u64>,
) -> fmt::Result {
    if let Some(off) = dir_offset {
        writeln!(out, "TIFF Directory at offset 0x{off:x} ({off})")?;
    }

    if let Some(subfile) = store
        .get_field(tag_ids::SUBFILETYPE)
        .and_then(TagValue::first_u64)
    {
        write!(out, "  Subfile Type: ")?;
        let mut sep = "";
        if (subfile & 0x1) != 0 {
            out.write_str("reduced-resolution image")?;
            sep = "/";
        }
        if (subfile & 0x2) != 0 {
            write!(out, "{sep}multi-page document")?;
            sep = "/";
        }
        if (subfile & 0x4) != 0 {
            write!(out, "{sep}transparency mask")?;
        }
        writeln!(out, " ({subfile} = 0x{subfile:x})")?;
    }

    if let (Some(w), Some(l)) = (
        store
            .get_field(tag_ids::IMAGEWIDTH)
            .and_then(TagValue::first_u64),
        store
            .get_field(tag_ids::IMAGELENGTH)
            .and_then(TagValue::first_u64),
    ) {
        write!(out, "  Image Width: {w} Image Length: {l}")?;
        if let Some(d) = store
            .get_field(tag_ids::IMAGEDEPTH)
            .and_then(TagValue::first_u64)
        {
            write!(out, " Image Depth: {d}")?;
        }
        writeln!(out)?;
    }

    if let (Some(tw), Some(tl)) = (
        store
            .get_field(tag_ids::TILEWIDTH)
            .and_then(TagValue::first_u64),
        store
            .get_field(tag_ids::TILELENGTH)
            .and_then(TagValue::first_u64),
    ) {
        write!(out, "  Tile Width: {tw} Tile Length: {tl}")?;
        if let Some(td) = store
            .get_field(tag_ids::TILEDEPTH)
            .and_then(TagValue::first_u64)
        {
            write!(out, " Tile Depth: {td}")?;
        }
        writeln!(out)?;
    }

    if let (Some(xr), Some(yr)) = (
        store
            .get_field(tag_ids::XRESOLUTION)
            .and_then(first_float_or_rational),
        store
            .get_field(tag_ids::YRESOLUTION)
            .and_then(first_float_or_rational),
    ) {
        write!(out, "  Resolution: ")?;
        write_c_g(out, xr)?;
        out.write_str(", ")?;
        write_c_g(out, yr)?;
        if let Some(unit) = store
            .get_field(tag_ids::RESOLUTIONUNIT)
            .and_then(TagValue::first_u64)
        {
            let unit_label = match unit {
                1 => " (unitless)",
                2 => " pixels/inch",
                3 => " pixels/cm",
                _ => "",
            };
            out.write_str(unit_label)?;
        }
        writeln!(out)?;
    }

    if let Some(bps_val) = store.get_field(tag_ids::BITSPERSAMPLE) {
        match bps_val {
            TagValue::Shorts(bps) => {
                write!(out, "  Bits/Sample: ")?;
                write_joined_with(out, bps.len(), ",", &mut |o, i| write!(o, "{}", bps[i]))?;
                writeln!(out)?;
            }
            TagValue::Longs(bps) => {
                write!(out, "  Bits/Sample: ")?;
                write_joined_with(out, bps.len(), ",", &mut |o, i| write!(o, "{}", bps[i]))?;
                writeln!(out)?;
            }
            TagValue::Bytes(bps) => {
                write!(out, "  Bits/Sample: ")?;
                write_joined_with(out, bps.len(), ",", &mut |o, i| write!(o, "{}", bps[i]))?;
                writeln!(out)?;
            }
            _ => {}
        }
    }

    if let Some(TagValue::Shorts(sf)) = store.get_field(tag_ids::SAMPLEFORMAT) {
        write!(out, "  Sample Format: ")?;
        write_joined_with(out, sf.len(), ", ", &mut |o, i| {
            o.write_str(sample_format_label(sf[i]))
        })?;
        writeln!(out)?;
    }

    if let Some(comp) = store
        .get_field(tag_ids::COMPRESSION)
        .and_then(TagValue::first_u64)
    {
        writeln!(out, "  Compression Scheme: {}", compression_label(comp))?;
    }

    if let Some(photo) = store
        .get_field(tag_ids::PHOTOMETRIC)
        .and_then(TagValue::first_u64)
    {
        writeln!(
            out,
            "  Photometric Interpretation: {}",
            photometric_label(photo)
        )?;
    }

    if let Some(TagValue::Shorts(es)) = store.get_field(tag_ids::EXTRASAMPLES) {
        write!(out, "  Extra Samples: {}<", es.len())?;
        write_joined_with(out, es.len(), ", ", &mut |o, i| {
            o.write_str(match es[i] {
                1 => "assoc-alpha",
                2 => "unassoc-alpha",
                _ => "unspecified",
            })
        })?;
        writeln!(out, ">")?;
    }

    if let Some(thresh) = store
        .get_field(tag_ids::THRESHHOLDING)
        .and_then(TagValue::first_u64)
    {
        write!(out, "  Thresholding: ")?;
        match thresh {
            1 => writeln!(out, "bilevel art scan")?,
            2 => writeln!(out, "halftone or dithered scan")?,
            3 => writeln!(out, "error diffused")?,
            other => writeln!(out, "{other} (0x{other:x})")?,
        }
    }

    if let Some(fill) = store
        .get_field(tag_ids::FILLORDER)
        .and_then(TagValue::first_u64)
    {
        write!(out, "  FillOrder: ")?;
        match fill {
            1 => writeln!(out, "msb-to-lsb")?,
            2 => writeln!(out, "lsb-to-msb")?,
            other => writeln!(out, "{other} (0x{other:x})")?,
        }
    }

    if let Some(orient) = store
        .get_field(tag_ids::ORIENTATION)
        .and_then(TagValue::first_u64)
    {
        writeln!(out, "  Orientation: {}", orientation_label(orient))?;
    }

    if let Some(spp) = store
        .get_field(tag_ids::SAMPLESPERPIXEL)
        .and_then(TagValue::first_u64)
    {
        writeln!(out, "  Samples/Pixel: {spp}")?;
    }

    if let Some(rps) = store
        .get_field(tag_ids::ROWSPERSTRIP)
        .and_then(TagValue::first_u64)
    {
        writeln!(out, "  Rows/Strip: {rps}")?;
    }

    if let Some(min_sv) = store
        .get_field(tag_ids::MINSAMPLEVALUE)
        .and_then(TagValue::first_u64)
    {
        writeln!(out, "  Min Sample Value: {min_sv}")?;
    }

    if let Some(max_sv) = store
        .get_field(tag_ids::MAXSAMPLEVALUE)
        .and_then(TagValue::first_u64)
    {
        writeln!(out, "  Max Sample Value: {max_sv}")?;
    }

    if store.domain() == FieldDomain::Main
        && let Some(pc) = store
            .get_field_defaulted(tag_ids::PLANARCONFIG)
            .and_then(|v| v.first_u64())
    {
        let label = match pc {
            1 => "single image plane",
            2 => "separate image planes",
            other => {
                writeln!(out, "  Planar Configuration: unknown ({other})")?;
                ""
            }
        };
        if !label.is_empty() {
            writeln!(out, "  Planar Configuration: {label}")?;
        }
    }

    if let Some(TagValue::Shorts(pn)) = store.get_field(tag_ids::PAGENUMBER)
        && pn.len() >= 2
    {
        writeln!(out, "  Page Number: {}-{}", pn[0], pn[1])?;
    }

    if let Some(wp) = store
        .get_field(tag_ids::WHITEPOINT)
        .and_then(TagValue::to_f64_lossy_vec)
        && wp.len() >= 2
    {
        write!(out, "  White Point: ")?;
        write_c_g(out, wp[0])?;
        out.write_char('-')?;
        write_c_g(out, wp[1])?;
        writeln!(out)?;
    }

    if let Some(inks) = store.get_field(tag_ids::INKNAMES) {
        write!(out, "  Ink Names: ")?;
        match inks {
            TagValue::MultiAscii(items) => {
                write_joined_with(out, items.len(), ", ", &mut |o, i| {
                    write_sanitized_ascii(o, &items[i])
                })?;
            }
            TagValue::Ascii(s) => write_sanitized_ascii(out, s)?,
            other => format_tag_value(out, other)?,
        }
        writeln!(out)?;
    }

    if let Some(offs) = store.get_field(tag_ids::SUBIFD).and_then(to_u64_vec)
        && !offs.is_empty()
    {
        write!(out, "  SubIFD Offsets:")?;
        for off in offs {
            write!(out, " {off:5}")?;
        }
        writeln!(out)?;
    }

    for (tag, val) in store.iter() {
        let tag_u32 = u32::from(tag);
        if is_dedicated_header_tag(tag_u32) {
            continue;
        }
        let field = registry
            .find_field_in(store.domain(), tag_u32, Some(val.data_type()))
            .or_else(|| registry.find_field_in(store.domain(), tag_u32, None));
        let field_name = field.map(crate::tags::types::FieldInfo::name);
        let fallback_name;
        let label = match field_name {
            Some(nm) if !nm.is_empty() => nm,
            _ => {
                fallback_name = format!("Tag {tag}");
                &fallback_name
            }
        };
        write!(out, "  {label}: ")?;
        if field.is_some_and(|f| f.data_type == crate::tags::types::TiffDataType::Ascii)
            && let TagValue::Bytes(raw) | TagValue::Undefined(raw) = val
        {
            if field.is_some_and(|f| f.pass_count) {
                let items = crate::tags::values::parse_multi_ascii(raw);
                write_joined_with(out, items.len(), ", ", &mut |o, i| {
                    write_sanitized_ascii(o, &items[i])
                })?;
            } else {
                let s = crate::tags::values::parse_single_ascii(raw);
                write_sanitized_ascii(out, &s)?;
            }
        } else {
            format_tag_value(out, val)?;
        }
        writeln!(out)?;
    }

    if (flags.contains(PrintFlags::JPEG_TABLES)
        || flags.contains(PrintFlags::JPEG_DC_TABLES)
        || flags.contains(PrintFlags::JPEG_AC_TABLES))
        && let Some(val) = store.get_field(tag_ids::JPEGTABLES)
    {
        writeln!(out, "  JPEG Tables: ({} bytes)", val.element_count())?;
    }
    if flags.contains(PrintFlags::JPEG_QTABLES)
        && let Some(val) = store.get_field(tag_ids::JPEGQTABLES)
    {
        writeln!(out, "  JPEG Q Tables: ({} entries)", val.element_count())?;
    }
    if flags.contains(PrintFlags::JPEG_DC_TABLES)
        && let Some(val) = store.get_field(tag_ids::JPEGDCTABLES)
    {
        writeln!(out, "  JPEG DC Tables: ({} entries)", val.element_count())?;
    }
    if flags.contains(PrintFlags::JPEG_AC_TABLES)
        && let Some(val) = store.get_field(tag_ids::JPEGACTABLES)
    {
        writeln!(out, "  JPEG AC Tables: ({} entries)", val.element_count())?;
    }
    if let Some(TagValue::Shorts(cmap)) = store.get_field(tag_ids::COLORMAP) {
        if flags.contains(PrintFlags::COLORMAP) {
            let n = cmap.len() / 3;
            writeln!(out, "  Color Map: ")?;
            for i in 0..n {
                writeln!(
                    out,
                    "   {i:5}: {:5} {:5} {:5}",
                    cmap[i],
                    cmap[n + i],
                    cmap[2 * n + i]
                )?;
            }
        } else {
            writeln!(out, "  Color Map: (present)")?;
        }
    }
    if flags.contains(PrintFlags::CURVES)
        && let Some(TagValue::Shorts(tf)) = store.get_field(tag_ids::TRANSFERFUNCTION)
    {
        writeln!(out, "  Response Curve ({} entries)", tf.len())?;
    }
    if flags.contains(PrintFlags::STRIPS) {
        print_strile_table(
            out,
            store,
            "Strips",
            tag_ids::STRIPOFFSETS,
            tag_ids::STRIPBYTECOUNTS,
        )?;
        print_strile_table(
            out,
            store,
            "Tiles",
            tag_ids::TILEOFFSETS,
            tag_ids::TILEBYTECOUNTS,
        )?;
    }
    Ok(())
}

/// Convenience helper returning the formatted directory output as a [`String`].
#[must_use]
pub fn format_directory(
    store: &TagStore,
    registry: &FieldRegistry,
    flags: PrintFlags,
    dir_offset: Option<u64>,
) -> String {
    let mut s = String::new();
    let _ = print_directory(&mut s, store, registry, flags, dir_offset);
    s
}

fn print_strile_table(
    out: &mut dyn fmt::Write,
    store: &TagStore,
    kind: &str,
    off_tag: u32,
    cnt_tag: u32,
) -> fmt::Result {
    let Some(offs) = store.get_field(off_tag).and_then(to_u64_vec) else {
        return Ok(());
    };
    let cnts = store
        .get_field(cnt_tag)
        .and_then(to_u64_vec)
        .unwrap_or_default();
    writeln!(out, "  {} {kind}:", offs.len())?;
    for (idx, off) in offs.iter().enumerate() {
        let cnt = cnts.get(idx).copied().unwrap_or(0);
        writeln!(out, "    {idx:3}: [{off:8}, {cnt:8}]")?;
    }
    Ok(())
}

fn to_u64_vec(val: &TagValue) -> Option<Vec<u64>> {
    match val {
        TagValue::Longs(v) | TagValue::Ifds(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
        TagValue::Long8s(v) | TagValue::Ifd8s(v) => Some(v.clone()),
        _ => None,
    }
}

fn first_float_or_rational(val: &TagValue) -> Option<f64> {
    match val {
        TagValue::Floats(v) => v.first().copied().map(f64::from),
        TagValue::Doubles(v) => v.first().copied(),
        TagValue::Rationals(v) => v.first().map(|r| r.to_f64_or_zero()),
        TagValue::SRationals(v) => v.first().map(|r| r.to_f64_or_zero()),
        _ => None,
    }
}

const fn is_dedicated_header_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::SUBFILETYPE
            | tag_ids::IMAGEWIDTH
            | tag_ids::IMAGELENGTH
            | tag_ids::IMAGEDEPTH
            | tag_ids::TILEWIDTH
            | tag_ids::TILELENGTH
            | tag_ids::TILEDEPTH
            | tag_ids::BITSPERSAMPLE
            | tag_ids::SAMPLEFORMAT
            | tag_ids::COMPRESSION
            | tag_ids::PHOTOMETRIC
            | tag_ids::THRESHHOLDING
            | tag_ids::FILLORDER
            | tag_ids::EXTRASAMPLES
            | tag_ids::XRESOLUTION
            | tag_ids::YRESOLUTION
            | tag_ids::RESOLUTIONUNIT
            | tag_ids::ORIENTATION
            | tag_ids::SAMPLESPERPIXEL
            | tag_ids::ROWSPERSTRIP
            | tag_ids::MINSAMPLEVALUE
            | tag_ids::MAXSAMPLEVALUE
            | tag_ids::PLANARCONFIG
            | tag_ids::PAGENUMBER
            | tag_ids::WHITEPOINT
            | tag_ids::INKNAMES
            | tag_ids::STRIPOFFSETS
            | tag_ids::STRIPBYTECOUNTS
            | tag_ids::TILEOFFSETS
            | tag_ids::TILEBYTECOUNTS
            | tag_ids::SUBIFD
            | tag_ids::COLORMAP
            | tag_ids::TRANSFERFUNCTION
            | tag_ids::JPEGTABLES
            | tag_ids::JPEGQTABLES
            | tag_ids::JPEGDCTABLES
            | tag_ids::JPEGACTABLES
    )
}

fn format_c_g_sci(out: &mut dyn fmt::Write, sci: &str) -> fmt::Result {
    let Some((mant_raw, exp_raw)) = sci.split_once('e') else {
        return out.write_str(sci);
    };
    let Ok(exp) = exp_raw.parse::<i32>() else {
        return out.write_str(sci);
    };
    let mut digits = [b'0'; 6];
    let mut d_idx = 0usize;
    for b in mant_raw.bytes() {
        if b.is_ascii_digit() && d_idx < 6 {
            digits[d_idx] = b;
            d_idx += 1;
        }
    }
    if (-4..6).contains(&exp) {
        let mut buf = String::with_capacity(16);
        if exp < 0 {
            buf.push_str("0.");
            for _ in 0..((-exp - 1).cast_unsigned() as usize) {
                buf.push('0');
            }
            for &d in &digits {
                buf.push(char::from(d));
            }
        } else {
            let int_digits = (exp + 1).cast_unsigned() as usize;
            for &d in &digits[..int_digits] {
                buf.push(char::from(d));
            }
            if int_digits < 6 {
                buf.push('.');
                for &d in &digits[int_digits..] {
                    buf.push(char::from(d));
                }
            }
        }
        if buf.contains('.') {
            while buf.ends_with('0') {
                buf.pop();
            }
            if buf.ends_with('.') {
                buf.pop();
            }
        }
        out.write_str(&buf)
    } else {
        let mut mant = mant_raw.to_string();
        if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        write!(out, "{mant}e{exp:+03}")
    }
}

fn write_c_g(out: &mut dyn fmt::Write, value: f64) -> fmt::Result {
    if value.is_nan() {
        return out.write_str("nan");
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            out.write_str("-inf")
        } else {
            out.write_str("inf")
        };
    }
    if value == 0.0 {
        return out.write_str("0");
    }
    if value.is_sign_negative() {
        out.write_char('-')?;
    }
    let abs_val = value.abs();
    let sci = format!("{abs_val:.5e}");
    format_c_g_sci(out, &sci)
}

fn write_joined_with(
    out: &mut dyn fmt::Write,
    len: usize,
    sep: &str,
    write_item: &mut dyn FnMut(&mut dyn fmt::Write, usize) -> fmt::Result,
) -> fmt::Result {
    for i in 0..len {
        if i > 0 {
            out.write_str(sep)?;
        }
        write_item(out, i)?;
    }
    Ok(())
}

fn write_sanitized_ascii(out: &mut dyn fmt::Write, text: &str) -> fmt::Result {
    for ch in text.chars() {
        if ch.is_control() && ch != '\t' {
            write!(out, "\\x{:02x}", ch as u32)?;
        } else {
            out.write_char(ch)?;
        }
    }
    Ok(())
}

fn format_tag_value(out: &mut dyn fmt::Write, val: &TagValue) -> fmt::Result {
    match val {
        TagValue::Bytes(v) | TagValue::Undefined(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "0x{:02x}", v[i]))
        }
        TagValue::SBytes(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "{}", v[i]))
        }
        TagValue::Ascii(s) => write_sanitized_ascii(out, s),
        TagValue::MultiAscii(items) => write_joined_with(out, items.len(), ", ", &mut |o, i| {
            write_sanitized_ascii(o, &items[i])
        }),
        TagValue::Shorts(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "{}", v[i]))
        }
        TagValue::SShorts(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "{}", v[i]))
        }
        TagValue::Longs(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "{}", v[i]))
        }
        TagValue::Ifds(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "0x{:x}", v[i]))
        }
        TagValue::SLongs(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "{}", v[i]))
        }
        TagValue::Long8s(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "{}", v[i]))
        }
        TagValue::Ifd8s(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "0x{:x}", v[i]))
        }
        TagValue::SLong8s(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write!(o, "{}", v[i]))
        }
        TagValue::Rationals(v) => write_joined_with(out, v.len(), ",", &mut |o, i| {
            let r = &v[i];
            if r.is_zero_denominator() {
                write!(o, "{}/0", r.num)
            } else {
                write_c_g(o, r.to_f64_or_zero())
            }
        }),
        TagValue::SRationals(v) => write_joined_with(out, v.len(), ",", &mut |o, i| {
            let r = &v[i];
            if r.is_zero_denominator() {
                write!(o, "{}/0", r.num)
            } else {
                write_c_g(o, r.to_f64_or_zero())
            }
        }),
        TagValue::Floats(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write_c_g(o, f64::from(v[i])))
        }
        TagValue::Doubles(v) => {
            write_joined_with(out, v.len(), ",", &mut |o, i| write_c_g(o, v[i]))
        }
    }
}

const fn sample_format_label(code: u16) -> &'static str {
    match code {
        1 => "unsigned integer",
        2 => "signed integer",
        3 => "IEEE floating point",
        4 => "untyped data",
        5 => "complex signed integer",
        6 => "complex IEEE floating point",
        _ => "unknown",
    }
}

const fn compression_label(code: u64) -> &'static str {
    match code {
        1 => "None",
        2 => "CCITT RLE",
        3 => "CCITT Group 3",
        4 => "CCITT Group 4",
        5 => "LZW",
        6 => "Old-style JPEG",
        7 => "JPEG",
        8 => "AdobeDeflate",
        9 => "JBIG T.85",
        10 => "JBIG T.43",
        32766 => "NeXT",
        32771 => "CCITT RLE/W",
        32773 => "PackBits",
        32809 => "ThunderScan",
        32909 => "PixarLog",
        32946 => "Deflate",
        34661 => "ISO JBIG",
        34676 => "SGILog",
        34677 => "SGILog24",
        34887 => "LERC",
        34925 => "LZMA",
        50000 => "ZSTD",
        50001 => "WEBP",
        _ => "unknown",
    }
}

const fn photometric_label(code: u64) -> &'static str {
    match code {
        0 => "min-is-white",
        1 => "min-is-black",
        2 => "RGB color",
        3 => "palette color (RGB from colormap)",
        4 => "transparency mask",
        5 => "separated",
        6 => "YCbCr",
        8 => "CIE L*a*b*",
        9 => "ICC L*a*b*",
        10 => "ITU L*a*b*",
        32803 => "CFA",
        32844 => "CIE Log2(L)",
        32845 => "CIE Log2(L) (u',v')",
        34892 => "LinearRaw",
        _ => "unknown",
    }
}

const fn orientation_label(code: u64) -> &'static str {
    match code {
        1 => "row 0 top, col 0 lhs",
        2 => "row 0 top, col 0 rhs",
        3 => "row 0 bottom, col 0 rhs",
        4 => "row 0 bottom, col 0 lhs",
        5 => "row 0 lhs, col 0 top",
        6 => "row 0 rhs, col 0 top",
        7 => "row 0 rhs, col 0 bottom",
        8 => "row 0 lhs, col 0 bottom",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tags::values::{Rational, SRational};

    struct FailingWriter {
        remaining: usize,
    }

    impl fmt::Write for FailingWriter {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            if self.remaining == 0 {
                return Err(fmt::Error);
            }
            if s.len() > self.remaining {
                self.remaining = 0;
                return Err(fmt::Error);
            }
            self.remaining -= s.len();
            Ok(())
        }
    }

    #[test]
    fn test_print_directory_comprehensive() {
        let mut reg = FieldRegistry::full();
        let mut store = TagStore::default();
        store
            .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![640]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![480]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::TILEWIDTH, TagValue::Longs(vec![256]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::TILELENGTH, TagValue::Longs(vec![256]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::TILEDEPTH, TagValue::Longs(vec![1]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![8]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::EXTRASAMPLES,
                TagValue::Shorts(vec![0, 1, 2]),
            )
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::XRESOLUTION,
                TagValue::Rationals(vec![Rational::new(300, 1)]),
            )
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::YRESOLUTION,
                TagValue::Rationals(vec![Rational::new(300, 1)]),
            )
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::ORIENTATION, TagValue::Shorts(vec![1]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::SAMPLESPERPIXEL,
                TagValue::Shorts(vec![3]),
            )
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::INKNAMES,
                TagValue::MultiAscii(vec![String::from("Cyan"), String::from("Magenta")]),
            )
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::STRIPOFFSETS,
                TagValue::Long8s(vec![1024, 2048]),
            )
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::STRIPBYTECOUNTS,
                TagValue::Long8s(vec![512, 512]),
            )
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::COLORMAP, TagValue::Shorts(vec![0; 768]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::TRANSFERFUNCTION,
                TagValue::Shorts(vec![0, 65535]),
            )
            .unwrap();
        store
            .set_field(&mut reg, 65000, TagValue::Bytes(vec![1, 2]))
            .unwrap();
        store
            .set_field(&mut reg, 65001, TagValue::SBytes(vec![-1, 2]))
            .unwrap();
        store
            .set_field(&mut reg, 65002, TagValue::Ascii("hi\x07\t".into()))
            .unwrap();
        store
            .set_field(&mut reg, 65003, TagValue::SShorts(vec![-3, 4]))
            .unwrap();
        store
            .set_field(&mut reg, 65004, TagValue::SLongs(vec![-5, 6]))
            .unwrap();
        store
            .set_field(&mut reg, 65005, TagValue::Long8s(vec![7, 8]))
            .unwrap();
        store
            .set_field(&mut reg, 65006, TagValue::SLong8s(vec![-9, 10]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                65007,
                TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(3, 0)]),
            )
            .unwrap();
        store
            .set_field(
                &mut reg,
                65008,
                TagValue::SRationals(vec![SRational::new(-1, 2), SRational::new(4, 0)]),
            )
            .unwrap();
        store
            .set_field(&mut reg, 65009, TagValue::Floats(vec![1.5, 2.5]))
            .unwrap();
        store
            .set_field(&mut reg, 65010, TagValue::Doubles(vec![3.5, 4.5]))
            .unwrap();
        store
            .set_field(&mut reg, 65011, TagValue::Shorts(vec![11, 22]))
            .unwrap();
        store
            .set_field(&mut reg, 65012, TagValue::Longs(vec![33, 44]))
            .unwrap();

        let text = format_directory(&store, &reg, PrintFlags::ALL, Some(8));
        assert!(text.contains("TIFF Directory at offset 0x8 (8)"));
        assert!(text.contains("Image Width: 640 Image Length: 480 Image Depth: 2"));
        assert!(text.contains("Tile Width: 256 Tile Length: 256 Tile Depth: 1"));
        assert!(text.contains("Compression Scheme: AdobeDeflate"));
        assert!(text.contains("Photometric Interpretation: RGB color"));
        assert!(text.contains("Extra Samples: 3<unspecified, assoc-alpha, unassoc-alpha>"));
        assert!(text.contains("Ink Names: Cyan, Magenta"));
        assert!(text.contains("Tag 65002: hi\\x07\t"));
        assert!(text.contains("Tag 65007: 0.5,3/0"));
        assert!(text.contains("Tag 65008: -0.5,4/0"));
        assert!(text.contains("  Color Map: \n       0:     0     0     0\n"));
        assert!(text.contains("Response Curve (2 entries)"));
        assert!(text.contains("2 Strips:"));
        let text_no_cmap = format_directory(&store, &reg, PrintFlags::NONE, None);
        assert!(text_no_cmap.contains("  Color Map: (present)\n"));

        // Cover remaining enum labels and PrintFlags
        let pf = PrintFlags::from_bits(
            PrintFlags::JPEG_TABLES.bits()
                | PrintFlags::JPEG_QTABLES.bits()
                | PrintFlags::JPEG_AC_TABLES.bits(),
        );
        assert!(pf.contains(PrintFlags::JPEG_TABLES));
        assert!(pf.contains(PrintFlags::JPEG_DC_TABLES));
        assert!(pf.contains(PrintFlags::JPEG_QTABLES));
        assert!(pf.contains(PrintFlags::JPEG_AC_TABLES));
        assert_eq!(PrintFlags::JPEG_QTABLES.bits(), 0x0100);
        assert_eq!(PrintFlags::JPEG_DC_TABLES.bits(), 0x0200);
        assert_eq!(PrintFlags::JPEG_AC_TABLES.bits(), 0x0400);
        for code in 1..=7 {
            assert!(!sample_format_label(code).is_empty());
        }
        for code in [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 32766, 32771, 32773, 32809, 32909, 32946, 34661, 34676,
            34677, 34887, 34925, 50000, 50001, 99999,
        ] {
            assert!(!compression_label(code).is_empty());
        }
        for code in [
            0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 32803, 32844, 32845, 34892, 99999,
        ] {
            assert!(!photometric_label(code).is_empty());
        }
        for code in 1..=9 {
            assert!(!orientation_label(code).is_empty());
        }
        assert!(first_float_or_rational(&TagValue::Floats(vec![72.0])).is_some());
        assert!(first_float_or_rational(&TagValue::Doubles(vec![1.0])).is_some());
        assert!(
            first_float_or_rational(&TagValue::SRationals(vec![SRational::new(1, 2)])).is_some()
        );
        assert!(first_float_or_rational(&TagValue::Bytes(vec![1])).is_none());
        assert!(to_u64_vec(&TagValue::Longs(vec![1])).is_some());
        assert!(to_u64_vec(&TagValue::Ifds(vec![1])).is_some());
        assert!(to_u64_vec(&TagValue::Ifd8s(vec![1])).is_some());
        assert!(to_u64_vec(&TagValue::Bytes(vec![1])).is_none());
        let mut s_ifd = TagStore::default();
        s_ifd
            .set_field(&mut reg, tag_ids::SUBIFD, TagValue::Ifd8s(vec![128, 256]))
            .unwrap();
        s_ifd
            .set_field(&mut reg, tag_ids::JPL_CARTO_IFD, TagValue::Ifds(vec![256]))
            .unwrap();
        let t_ifd = format_directory(&s_ifd, &reg, PrintFlags::NONE, None);
        assert!(t_ifd.contains("SubIFD Offsets:   128   256"));
        assert!(t_ifd.contains("JPLCartoIFD: 0x100"));

        // SubfileType '/' separator & BYTE/UNDEFINED Software ASCII formatting
        let mut s_ascii = TagStore::default();
        s_ascii
            .set_field(&mut reg, tag_ids::SUBFILETYPE, TagValue::Longs(vec![7]))
            .unwrap();
        s_ascii
            .set_field(
                &mut reg,
                tag_ids::SOFTWARE,
                TagValue::Bytes(b"TestSoft\0".to_vec()),
            )
            .unwrap();
        let t_ascii = format_directory(&s_ascii, &reg, PrintFlags::NONE, None);
        assert!(
            t_ascii.contains(
                "reduced-resolution image/multi-page document/transparency mask (7 = 0x7)"
            )
        );
        assert!(t_ascii.contains("  Software: TestSoft\n"));

        // Also test planar separate & unknown planar & resolution units 1,3,4
        let mut s2 = TagStore::default();
        s2.set_field(&mut reg, tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
            .unwrap();
        s2.set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        s2.set_field(
            &mut reg,
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![1, 3]),
        )
        .unwrap();
        s2.set_field(&mut reg, tag_ids::XRESOLUTION, TagValue::Floats(vec![72.0]))
            .unwrap();
        s2.set_field(&mut reg, tag_ids::YRESOLUTION, TagValue::Floats(vec![72.0]))
            .unwrap();
        s2.set_field(&mut reg, tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![3]))
            .unwrap();
        let t2 = format_directory(&s2, &reg, PrintFlags::NONE, None);
        assert!(t2.contains("separate image planes"));
        assert!(t2.contains("pixels/cm"));
        assert!(t2.contains("unsigned integer, IEEE floating point"));

        let mut s3 = TagStore::default();
        s3.set_field(&mut reg, tag_ids::PLANARCONFIG, TagValue::Shorts(vec![3]))
            .unwrap();
        s3.set_field(&mut reg, tag_ids::XRESOLUTION, TagValue::Floats(vec![72.0]))
            .unwrap();
        s3.set_field(&mut reg, tag_ids::YRESOLUTION, TagValue::Floats(vec![72.0]))
            .unwrap();
        s3.set_field(&mut reg, tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![1]))
            .unwrap();
        s3.set_field(&mut reg, 65099, TagValue::Undefined(vec![0xAA, 0xBB]))
            .unwrap();
        // Format against core registry without 65099 to hit fallback "Tag N"
        let core_reg = FieldRegistry::libtiff_core();
        let t3 = format_directory(&s3, &core_reg, PrintFlags::default(), None);
        assert!(t3.contains("Planar Configuration: unknown (3)"));
        assert!(t3.contains("(unitless)"));
        assert!(t3.contains("Tag 65099: 0xaa,0xbb"));

        s3.set_field(&mut reg, tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![4]))
            .unwrap();
        let t4 = format_directory(&s3, &reg, PrintFlags::NONE, None);
        assert!(t4.contains("72, 72\n"));

        // Exercise every fmt::Write error propagation (?) path cleanly
        let full_len = text.len();
        for limit in 0..=full_len {
            let mut w = FailingWriter { remaining: limit };
            let _ = print_directory(&mut w, &store, &reg, PrintFlags::ALL, Some(8));
        }
        let s2_len = t2.len();
        for limit in 0..=s2_len {
            let mut w = FailingWriter { remaining: limit };
            let _ = print_directory(&mut w, &s2, &reg, PrintFlags::NONE, None);
        }
        let s3_len = t3.len();
        for limit in 0..=s3_len {
            let mut w = FailingWriter { remaining: limit };
            let _ = print_directory(&mut w, &s3, &core_reg, PrintFlags::NONE, None);
        }

        // Format pass_count Ascii tag holding raw Bytes (exercises L369-375), plus Undefined custom tag,
        // scientific float/double notation, ColorMap under PrintFlags::NONE, and FailingWriter sweep.
        reg.merge_field_info(&[crate::tags::types::FieldInfo::custom(
            65088,
            "MultiText",
            crate::common::TiffDataType::Ascii,
            crate::tags::types::FieldCount::Variable,
            crate::tags::types::FieldCount::Variable,
            true,
            crate::tags::types::SetGetType::C16Ascii,
            true,
        )]);
        let mut s_extra = TagStore::default();
        s_extra
            .set_field_from_ifd(
                &mut reg,
                65088,
                TagValue::Bytes(b"Cyan\0Magenta\0".to_vec()),
            )
            .unwrap();
        s_extra
            .set_field_from_ifd(&mut reg, 65089, TagValue::Undefined(vec![0x01, 0x02, 0x03]))
            .unwrap();
        s_extra
            .set_field_from_ifd(&mut reg, 65090, TagValue::Floats(vec![1e-8]))
            .unwrap();
        s_extra
            .set_field_from_ifd(&mut reg, 65091, TagValue::Doubles(vec![1e20]))
            .unwrap();
        let t_extra = format_directory(&s_extra, &reg, PrintFlags::NONE, None);
        assert!(t_extra.contains("MultiText: Cyan, Magenta"));
        for (st, fl, off) in [
            (&store, PrintFlags::ALL, Some(8)),
            (&store, PrintFlags::NONE, None),
            (&s_ifd, PrintFlags::NONE, None),
            (&s_extra, PrintFlags::NONE, None),
        ] {
            let full_len = format_directory(st, &reg, fl, off).len();
            for limit in 0..full_len {
                let mut w = FailingWriter { remaining: limit };
                assert!(print_directory(&mut w, st, &reg, fl, off).is_err());
            }
            let mut w_ok = FailingWriter {
                remaining: full_len,
            };
            print_directory(&mut w_ok, st, &reg, fl, off).unwrap();
        }

        // Bits/Sample as Longs (L168-171) and Bytes (L173-176), plus format_c_g_sci fallback/no-dot/non-zero mantissa (L567, 570, 620)
        let mut raw_reg = FieldRegistry::libtiff_core();
        raw_reg.merge_field_info(&[
            crate::tags::types::FieldInfo::custom(
                tag_ids::BITSPERSAMPLE,
                "BitsPerSample",
                crate::common::TiffDataType::NoType,
                crate::tags::types::FieldCount::Variable,
                crate::tags::types::FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Uint16,
                false,
            ),
            crate::tags::types::FieldInfo::custom(
                tag_ids::INKNAMES,
                "InkNames",
                crate::common::TiffDataType::NoType,
                crate::tags::types::FieldCount::Variable,
                crate::tags::types::FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Uint16,
                false,
            ),
            crate::tags::types::FieldInfo::custom(
                tag_ids::JPL_CARTO_IFD,
                "JPLCartoIFD",
                crate::common::TiffDataType::Ifd,
                crate::tags::types::FieldCount::Variable,
                crate::tags::types::FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Ifd8,
                false,
            ),
        ]);
        for (tag, val, needle) in [
            (
                tag_ids::BITSPERSAMPLE,
                TagValue::Longs(vec![8, 8]),
                "  Bits/Sample: ",
            ),
            (
                tag_ids::BITSPERSAMPLE,
                TagValue::Bytes(vec![8, 16]),
                "  Bits/Sample: ",
            ),
            (
                tag_ids::INKNAMES,
                TagValue::Shorts(vec![1, 2]),
                "  Ink Names: ",
            ),
            (
                tag_ids::JPL_CARTO_IFD,
                TagValue::Ifds(vec![256, 512]),
                "JPLCartoIFD:",
            ),
        ] {
            let mut s_raw = TagStore::default();
            s_raw.set_field(&mut raw_reg, tag, val).unwrap();
            let rendered = format_directory(&s_raw, &raw_reg, PrintFlags::NONE, None);
            assert!(rendered.contains(needle));
            for limit in 0..=rendered.len() {
                let mut w = FailingWriter { remaining: limit };
                let res = print_directory(&mut w, &s_raw, &raw_reg, PrintFlags::NONE, None);
                if limit == rendered.len() {
                    assert!(res.is_ok());
                } else {
                    assert!(res.is_err());
                }
            }
        }

        for cg_val in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            123_456.0,
            0.5,
            0.0012,
        ] {
            let mut buf = String::new();
            write_c_g(&mut buf, cg_val).unwrap();
            assert!(!buf.is_empty());
            for limit in 0..buf.len() {
                let mut w = FailingWriter { remaining: limit };
                assert!(write_c_g(&mut w, cg_val).is_err());
            }
        }

        let mut sci_buf = String::new();
        format_c_g_sci(&mut sci_buf, "plain").unwrap();
        assert_eq!(sci_buf, "plain");
        sci_buf.clear();
        format_c_g_sci(&mut sci_buf, "1.0ebad").unwrap();
        assert_eq!(sci_buf, "1.0ebad");
        sci_buf.clear();
        format_c_g_sci(&mut sci_buf, "12e20").unwrap();
        assert_eq!(sci_buf, "12e+20");
        sci_buf.clear();
        format_c_g_sci(&mut sci_buf, "1.50000e20").unwrap();
        assert_eq!(sci_buf, "1.5e+20");
    }
}
