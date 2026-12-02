// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust drop-in replacement for `LibTIFF` 4.7.2 `tiffdump`.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    ByteOrder, ContainerFormat, DEFAULT_CLI_MAX_MEM_BYTES, FieldRegistry, FileIo, HeaderKind,
    TiffDataType, TiffIo, alloc_budgeted_bytes_capped, expand_short_flags, parse_c_u64, tiff_err,
};

const USAGE: &str = "\nDisplay directory information from TIFF files\n\nusage: tiffdump [-h] [-o offset] [-m maxitems] file.tif ...\n";

/// Internal parsed options for `tiffdump`.
#[doc(hidden)]
pub struct DumpOptions {
    hex: bool,
    offset: Option<u64>,
    max_items: usize,
    files: Vec<PathBuf>,
}

/// Parses `tiffdump` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<DumpOptions, String> {
    let expanded = expand_short_flags(args, "h", "om");
    let mut opts = DumpOptions {
        hex: false,
        offset: None,
        max_items: 24,
        files: Vec::new(),
    };
    let mut idx = 0usize;
    while idx < expanded.len() {
        let arg = &expanded[idx];
        if arg == "--" {
            for rest in &expanded[idx + 1..] {
                opts.files.push(PathBuf::from(rest));
            }
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            opts.files.push(PathBuf::from(arg));
            idx += 1;
            continue;
        }
        match arg.as_str() {
            "-h" => opts.hex = true,
            "-o" => {
                idx += 1;
                let val = expanded
                    .get(idx)
                    .ok_or_else(|| String::from("tiffdump: option requires an argument -- 'o'"))?;
                opts.offset = Some(parse_c_u64(val)?);
            }
            "-m" => {
                idx += 1;
                let val = expanded
                    .get(idx)
                    .ok_or_else(|| String::from("tiffdump: option requires an argument -- 'm'"))?;
                let items = parse_c_u64(val)?;
                opts.max_items = usize::try_from(items).unwrap_or(usize::MAX);
            }
            other => return Err(format!("tiffdump: invalid option -- '{other}'")),
        }
        idx += 1;
    }

    if opts.files.is_empty() {
        return Err(String::new());
    }
    Ok(opts)
}

/// Executes `tiffdump` with CLI arguments (excluding `argv[0]`), writing output to `out`
/// and diagnostics to `err`.
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    run_impl(args, out, err)
}

fn run_impl(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(msg) => {
            if !msg.is_empty() {
                let _ = writeln!(err, "{msg}");
            }
            let _ = write!(err, "{USAGE}");
            return 1;
        }
    };

    let registry = FieldRegistry::full();
    let mut rc = 0i32;

    for path in &opts.files {
        let io = match FileIo::open(path) {
            Ok(io) => io,
            Err(e) => {
                let _ = writeln!(err, "tiffdump: {}: {e}", path.display());
                rc = 1;
                continue;
            }
        };
        let _ = writeln!(out, "{}:", path.display());
        if let Err(e) = dump_stream(&io, &path.display().to_string(), &opts, &registry, out) {
            let _ = writeln!(err, "{}: {e}", path.display());
            rc = 1;
        }
    }
    rc
}

/// Dumps TIFF headers and IFDs from an open `TiffIo` stream.
#[doc(hidden)]
pub fn dump_stream(
    io: &dyn TiffIo,
    label: &str,
    opts: &DumpOptions,
    registry: &FieldRegistry,
    out: &mut dyn Write,
) -> Result<(), String> {
    let (format, header_dir_off) =
        ContainerFormat::read_header(io).map_err(|e| format!("Not a TIFF file: {e}"))?;
    let magic: u16 = match (format.kind, format.byte_order) {
        (HeaderKind::Mdi, ByteOrder::Little) => 0x5045,
        (HeaderKind::Mdi, ByteOrder::Big) => 0x4550,
        (_, ByteOrder::Little) => 0x4949,
        (_, ByteOrder::Big) => 0x4d4d,
    };
    let endian_str = match format.byte_order {
        ByteOrder::Little => "little-endian",
        ByteOrder::Big => "big-endian",
    };
    let (ver, ver_str) = match format.kind {
        HeaderKind::Classic => (0x2a, "ClassicTIFF"),
        HeaderKind::BigTiff => (0x2b, "BigTIFF"),
        HeaderKind::Mdi => (0x2a, "MDI"),
    };
    let _ = writeln!(
        out,
        "Magic: 0x{magic:x} <{endian_str}> Version: 0x{ver:x} <{ver_str}>"
    );
    if format.is_bigtiff() {
        let _ = writeln!(out, "OffsetSize: 0x8 Unused: 0");
    }

    let file_len = io.len().map_err(tiff_err)?;
    let mut next = opts.offset.unwrap_or(header_dir_off);
    let mut dir_idx = 0usize;
    let mut visited = HashSet::new();

    while next != 0 {
        if !visited.insert(next) {
            return Err(format!("cyclic IFD chain at offset {next}"));
        }
        next = dump_directory(
            io, file_len, format, next, dir_idx, opts, registry, out, label,
        )?;
        dir_idx += 1;
    }
    Ok(())
}

fn read_ifd_uint(
    io: &dyn TiffIo,
    order: ByteOrder,
    offset: u64,
    size: usize,
) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    io.read_at(offset, &mut buf[..size]).map_err(tiff_err)?;
    Ok(match size {
        2 => u64::from(order.read_u16([buf[0], buf[1]])),
        4 => u64::from(order.read_u32([buf[0], buf[1], buf[2], buf[3]])),
        _ => order.read_u64(buf),
    })
}

#[allow(clippy::too_many_arguments)]
fn dump_directory(
    io: &dyn TiffIo,
    file_len: u64,
    format: ContainerFormat,
    offset: u64,
    dir_idx: usize,
    opts: &DumpOptions,
    registry: &FieldRegistry,
    out: &mut dyn Write,
    _label: &str,
) -> Result<u64, String> {
    let count_size = format.ifd_count_size();
    let entry_size = format.ifd_entry_size();
    let next_size = format.ifd_next_size();
    if offset
        .checked_add(count_size)
        .is_none_or(|end| end > file_len)
    {
        return Err("Error while reading directory count.".to_owned());
    }

    let count_bytes = if format.is_bigtiff() { 8 } else { 2 };
    let count = read_ifd_uint(io, format.byte_order, offset, count_bytes)?;

    let entries_start = offset + count_size;
    let entries_bytes = count
        .checked_mul(entry_size)
        .ok_or("IFD entry table size overflow")?;
    let next_field_off = entries_start
        .checked_add(entries_bytes)
        .ok_or("IFD next offset overflow")?;
    let table_end = next_field_off
        .checked_add(next_size)
        .ok_or("IFD table end overflow")?;
    if table_end > file_len {
        return Err("Error while reading directory entries.".to_owned());
    }

    let next_bytes = if format.is_bigtiff() { 8 } else { 4 };
    let next_ifd = read_ifd_uint(io, format.byte_order, next_field_off, next_bytes)?;

    if dir_idx > 0 {
        let _ = writeln!(out);
    }
    let next_hex = if next_ifd == 0 {
        String::from("0")
    } else {
        format!("0x{next_ifd:x}")
    };
    let _ = writeln!(
        out,
        "Directory {dir_idx}: offset {offset} (0x{offset:x}) next {next_ifd} ({next_hex})"
    );

    let entry_sz_usize = format.ifd_entry_size_usize();
    let inline_limit = format.inline_limit() as u64;
    let val_rel = if format.is_bigtiff() { 12usize } else { 8usize };

    let mut entry_chunk = [0u8; 20 * 256];
    let mut done = 0u64;
    while done < count {
        let batch = (count - done).min(256);
        let byte_len = usize::try_from(batch).unwrap_or(0) * entry_sz_usize;
        let disk_off = entries_start + done * entry_size;
        io.read_at(disk_off, &mut entry_chunk[..byte_len])
            .map_err(tiff_err)?;

        for entry in entry_chunk[..byte_len].chunks_exact(entry_sz_usize) {
            let tag = format.byte_order.read_u16([entry[0], entry[1]]);
            let raw_dt = format.byte_order.read_u16([entry[2], entry[3]]);
            let elem_count = if format.is_bigtiff() {
                format
                    .byte_order
                    .read_u64(entry[4..12].try_into().expect("8-byte count"))
            } else {
                u64::from(
                    format
                        .byte_order
                        .read_u32(entry[4..8].try_into().expect("4-byte count")),
                )
            };

            let tag_label = dump_tag_name(tag, registry);
            let dt_opt = TiffDataType::from_u16(raw_dt);
            let dt_name = dt_opt.map_or("UNKNOWN", dump_type_name);
            let elem_width = dt_opt.map_or(0u64, |d| u64::from(d.byte_width()));

            let _ = write!(out, "{tag_label} {dt_name} ({raw_dt}) {elem_count}<");
            let Some(dt) = dt_opt else {
                let _ = writeln!(out, ">");
                continue;
            };
            if elem_count == 0 {
                let _ = writeln!(out, ">");
                continue;
            }

            let max_print = usize::try_from(elem_count)
                .unwrap_or(usize::MAX)
                .min(opts.max_items);
            let total_bytes = elem_count.saturating_mul(elem_width);
            let read_bytes = u64::try_from(max_print)
                .unwrap_or(u64::MAX)
                .saturating_mul(elem_width);

            let inline_buf;
            let heap_buf;
            let payload: &[u8] = if total_bytes <= inline_limit {
                let len = usize::try_from(read_bytes).unwrap_or(0);
                inline_buf = &entry[val_rel..val_rel + len];
                inline_buf
            } else {
                let val_off = if format.is_bigtiff() {
                    format
                        .byte_order
                        .read_u64(entry[12..20].try_into().expect("8-byte offset"))
                } else {
                    u64::from(
                        format
                            .byte_order
                            .read_u32(entry[8..12].try_into().expect("4-byte offset")),
                    )
                };
                if val_off.checked_add(read_bytes).is_none_or(|e| e > file_len) {
                    let _ = writeln!(out, ">");
                    return Err(format!("Read error accessing tag {tag} value."));
                }
                let payload_len = usize::try_from(read_bytes).unwrap_or(usize::MAX);
                let mut buf = alloc_budgeted_bytes_capped(DEFAULT_CLI_MAX_MEM_BYTES, payload_len)?;
                if io.read_at(val_off, &mut buf).is_err() {
                    let _ = writeln!(out, ">");
                    return Err(format!("Read error accessing tag {tag} value."));
                }
                heap_buf = buf;
                &heap_buf
            };

            format_dump_values(dt, format.byte_order, payload, opts.hex, out);
            if elem_count > opts.max_items as u64 {
                let _ = write!(out, " ...");
            }
            let _ = writeln!(out, ">");
        }
        done += batch;
    }

    Ok(next_ifd)
}

fn dump_tag_name(tag: u16, registry: &FieldRegistry) -> String {
    let override_name = match tag {
        262 => Some("Photometric"),
        284 => Some("PlanarConfig"),
        318 => Some("Whitepoint"),
        320 => Some("Colormap"),
        _ => None,
    };
    if let Some(name) = override_name {
        return format!("{name} ({tag})");
    }
    if let Some(info) = registry.find_field(u32::from(tag), None)
        && !info.is_anonymous
    {
        return format!("{} ({tag})", info.name());
    }
    format!("{tag} (0x{tag:x})")
}

const fn dump_type_name(dt: TiffDataType) -> &'static str {
    match dt {
        TiffDataType::NoType => "NOTYPE",
        TiffDataType::Byte => "BYTE",
        TiffDataType::Ascii => "ASCII",
        TiffDataType::Short => "SHORT",
        TiffDataType::Long => "LONG",
        TiffDataType::Rational => "RATIONAL",
        TiffDataType::SByte => "SBYTE",
        TiffDataType::Undefined => "UNDEFINED",
        TiffDataType::SShort => "SSHORT",
        TiffDataType::SLong => "SLONG",
        TiffDataType::SRational => "SRATIONAL",
        TiffDataType::Float => "FLOAT",
        TiffDataType::Double => "DOUBLE",
        TiffDataType::Ifd => "IFD",
        TiffDataType::Long8 => "LONG8",
        TiffDataType::SLong8 => "SLONG8",
        TiffDataType::Ifd8 => "IFD8",
    }
}

fn write_hex_or_dec_u64(out: &mut dyn Write, val: u64, hex: bool) {
    if hex {
        if val == 0 {
            let _ = write!(out, "0");
        } else {
            let _ = write!(out, "0x{val:x}");
        }
    } else {
        let _ = write!(out, "{val}");
    }
}

fn format_dump_values(
    dt: TiffDataType,
    order: ByteOrder,
    raw: &[u8],
    hex: bool,
    out: &mut dyn Write,
) {
    match dt {
        TiffDataType::Ascii => {
            for &b in raw {
                match b {
                    b'\n' => {
                        let _ = write!(out, "\\n");
                    }
                    b'\r' => {
                        let _ = write!(out, "\\r");
                    }
                    b'\t' => {
                        let _ = write!(out, "\\t");
                    }
                    b'\0' => {
                        let _ = write!(out, "\\0");
                    }
                    0x20..=0x7e => {
                        let _ = write!(out, "{}", char::from(b));
                    }
                    other => {
                        let _ = write!(out, "\\{other:03o}");
                    }
                }
            }
        }
        TiffDataType::Byte | TiffDataType::Undefined => {
            for (i, &b) in raw.iter().enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                if dt == TiffDataType::Undefined {
                    let _ = write!(out, "0x{b:x}");
                } else {
                    write_hex_or_dec_u64(out, u64::from(b), hex);
                }
            }
        }
        TiffDataType::SByte => {
            for (i, &b) in raw.iter().enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let s = b.cast_signed();
                if hex {
                    write_hex_or_dec_u64(out, u64::from(b), true);
                } else {
                    let _ = write!(out, "{s}");
                }
            }
        }
        TiffDataType::Short => {
            for (i, c) in raw.chunks_exact(2).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                write_hex_or_dec_u64(out, u64::from(order.read_u16([c[0], c[1]])), hex);
            }
        }
        TiffDataType::SShort => {
            for (i, c) in raw.chunks_exact(2).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let v = order.read_i16([c[0], c[1]]);
                if hex {
                    write_hex_or_dec_u64(out, u64::from(v.cast_unsigned()), true);
                } else {
                    let _ = write!(out, "{v}");
                }
            }
        }
        TiffDataType::Long | TiffDataType::Ifd => {
            for (i, c) in raw.chunks_exact(4).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                write_hex_or_dec_u64(
                    out,
                    u64::from(order.read_u32([c[0], c[1], c[2], c[3]])),
                    hex,
                );
            }
        }
        TiffDataType::SLong => {
            for (i, c) in raw.chunks_exact(4).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let v = order.read_i32([c[0], c[1], c[2], c[3]]);
                if hex {
                    write_hex_or_dec_u64(out, u64::from(v.cast_unsigned()), true);
                } else {
                    let _ = write!(out, "{v}");
                }
            }
        }
        TiffDataType::Long8 | TiffDataType::Ifd8 => {
            for (i, c) in raw.chunks_exact(8).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let v = order.read_u64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                write_hex_or_dec_u64(out, v, hex);
            }
        }
        TiffDataType::SLong8 => {
            for (i, c) in raw.chunks_exact(8).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let v = order.read_i64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                if hex {
                    write_hex_or_dec_u64(out, v.cast_unsigned(), true);
                } else {
                    let _ = write!(out, "{v}");
                }
            }
        }
        TiffDataType::Rational => {
            for (i, c) in raw.chunks_exact(8).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let num = order.read_u32([c[0], c[1], c[2], c[3]]);
                let den = order.read_u32([c[4], c[5], c[6], c[7]]);
                let val = if den == 0 {
                    0.0
                } else {
                    f64::from(num) / f64::from(den)
                };
                let _ = write!(out, "{val}");
            }
        }
        TiffDataType::SRational => {
            for (i, c) in raw.chunks_exact(8).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let num = order.read_i32([c[0], c[1], c[2], c[3]]);
                let den = order.read_i32([c[4], c[5], c[6], c[7]]);
                let val = if den == 0 {
                    0.0
                } else {
                    f64::from(num) / f64::from(den)
                };
                let _ = write!(out, "{val}");
            }
        }
        TiffDataType::Float => {
            for (i, c) in raw.chunks_exact(4).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let v = order.read_f32([c[0], c[1], c[2], c[3]]);
                let _ = write!(out, "{v}");
            }
        }
        TiffDataType::Double => {
            for (i, c) in raw.chunks_exact(8).enumerate() {
                if i > 0 {
                    let _ = write!(out, " ");
                }
                let v = order.read_f64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let _ = write!(out, "{v}");
            }
        }
        TiffDataType::NoType => {}
    }
}
