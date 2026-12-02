// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust drop-in replacement for `LibTIFF` 4.7.2 `tiffset`.

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, FieldInfo, Rational, SRational, TagValue, TiffDataType, TiffFile, expand_short_flags,
    lookup_field_by_name_or_id, make_open_options, open_tiff_file, parse_c_u64, parse_mib_limit,
    tag_ids, tiff_err,
};

const USAGE: &str = "\
LIBTIFF, Version 4.7.2 (libtiff-rs)
Set the value of a TIFF header to a specified value

usage: tiffset [options] filename
where options are:
 -s  <tagname> [count] <value>...   set the tag value
 -u  <tagname> to unset the tag
 -d  <dirno> set the directory
 -sd <diroff> set the subdirectory
 -sf <tagname> <filename>  read the tag value from file (for ASCII tags only)
 -m  <size>  set maximum memory allocation size (MiB). 0 to disable limit.
 -h  this help screen
";

enum SetOp {
    SetDir(u32),
    SetSubDir(u64),
    SetTag {
        tag_spec: String,
        values: Vec<String>,
    },
    SetFromFile {
        tag_spec: String,
        file_path: PathBuf,
    },
    UnsetTag(String),
}

struct SetOptions {
    max_mem_bytes: Option<u64>,
    ops: Vec<SetOp>,
    file: PathBuf,
    show_help: bool,
}

fn parse_args(args: &[String]) -> Result<SetOptions, String> {
    if args.is_empty() {
        return Err(String::new());
    }
    if args.len() == 1 && (args[0] == "-h" || args[0] == "--help") {
        return Ok(SetOptions {
            max_mem_bytes: None,
            ops: Vec::new(),
            file: PathBuf::new(),
            show_help: true,
        });
    }

    let file = PathBuf::from(&args[args.len() - 1]);
    let expanded_opts = expand_short_flags(&args[..args.len() - 1], "h", "dmu");
    let opt_args = &expanded_opts;
    let mut max_mem_bytes = Some(crate::common::DEFAULT_MEM_LIMIT_MIB * 1024 * 1024);
    let mut ops = Vec::new();
    let mut idx = 0usize;

    while idx < opt_args.len() {
        match opt_args[idx].as_str() {
            "-h" | "--help" => {
                return Ok(SetOptions {
                    max_mem_bytes,
                    ops: Vec::new(),
                    file,
                    show_help: true,
                });
            }
            "-m" => {
                let v = next_val(opt_args, &mut idx, "tiffset: -m requires a size argument")?;
                max_mem_bytes = parse_mib_limit(v, "-m")?;
            }
            "-d" => {
                let v = next_val(
                    opt_args,
                    &mut idx,
                    "tiffset: -d requires a directory number",
                )?;
                let Ok(d) = v.parse::<u32>() else {
                    return Err(format!("tiffset: invalid directory number '{v}'"));
                };
                ops.push(SetOp::SetDir(d));
            }
            "-sd" => {
                let v = next_val(opt_args, &mut idx, "tiffset: -sd requires an offset")?;
                let off = parse_c_u64(v)?;
                ops.push(SetOp::SetSubDir(off));
            }
            "-u" => {
                let tag_spec =
                    next_val(opt_args, &mut idx, "tiffset: -u requires a tag name or id")?
                        .to_owned();
                ops.push(SetOp::UnsetTag(tag_spec));
            }
            "-sf" => {
                let tag_spec =
                    next_val(opt_args, &mut idx, "tiffset: -sf requires <tag> <filename>")?
                        .to_owned();
                let path = next_val(opt_args, &mut idx, "tiffset: -sf requires <tag> <filename>")?;
                ops.push(SetOp::SetFromFile {
                    tag_spec,
                    file_path: PathBuf::from(path),
                });
            }
            "-s" => {
                let tag_spec =
                    next_val(opt_args, &mut idx, "tiffset: -s requires <tag> <value...>")?
                        .to_owned();
                let mut values = Vec::new();
                while idx + 1 < opt_args.len() {
                    let next = &opt_args[idx + 1];
                    if is_known_flag(next) && !values.is_empty() {
                        break;
                    }
                    idx += 1;
                    values.push(next.clone());
                }
                if values.is_empty() {
                    return Err(format!(
                        "tiffset: -s {tag_spec} requires at least one value"
                    ));
                }
                ops.push(SetOp::SetTag { tag_spec, values });
            }
            other => {
                return Err(format!(
                    "Unrecognised option: {other}  or too few parameters left for this option."
                ));
            }
        }
        idx += 1;
    }

    Ok(SetOptions {
        max_mem_bytes,
        ops,
        file,
        show_help: false,
    })
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, err_msg: &str) -> Result<&'a str, String> {
    *idx += 1;
    let Some(val) = args.get(*idx) else {
        return Err(err_msg.to_owned());
    };
    Ok(val.as_str())
}

fn is_known_flag(s: &str) -> bool {
    matches!(
        s,
        "-s" | "-u" | "-d" | "-sd" | "-sf" | "-m" | "-h" | "--help"
    )
}

/// Executes `tiffset` with CLI arguments (excluding `argv[0]`).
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
    if opts.show_help {
        let _ = write!(out, "{USAGE}");
        return 0;
    }
    let mut exit_code = 1;
    match run_set_inner(&opts, &mut exit_code) {
        Ok(()) => 0,
        Err(msg) => {
            let _ = writeln!(err, "{msg}");
            exit_code
        }
    }
}

fn set_field_checked(
    tif: &mut TiffFile<BoxedIo>,
    tag: u32,
    name: &str,
    val: TagValue,
) -> Result<(), String> {
    tif.set_field(tag, val)
        .map_err(|e| format!("Failed to set {name}: {e}"))
}

#[derive(Clone, Copy)]
enum ActiveTarget {
    Main,
    SubIfd {
        parent_dir: u32,
        sub_idx: usize,
        expected_off: u64,
    },
}

fn subifd_offsets(tif: &TiffFile<BoxedIo>) -> Option<Vec<u64>> {
    match tif.get_field(tag_ids::SUBIFD).as_deref() {
        Some(TagValue::Ifd8s(v) | TagValue::Long8s(v)) => Some(v.clone()),
        _ => None,
    }
}

fn select_sub_directory(tif: &mut TiffFile<BoxedIo>, off: u64) -> Result<ActiveTarget, String> {
    let n_dirs = tif.number_of_directories().map_err(tiff_err)?;
    for d in 0..n_dirs {
        if matches!(tif.set_directory(d), Ok(true)) && tif.current_dir_offset() == off {
            return Ok(ActiveTarget::Main);
        }
    }
    for d in 0..n_dirs {
        if matches!(tif.set_directory(d), Ok(true))
            && let Some(offsets) = subifd_offsets(tif)
            && let Some(sub_idx) = offsets.iter().position(|&o| o == off)
        {
            tif.set_sub_directory(off).map_err(tiff_err)?;
            return Ok(ActiveTarget::SubIfd {
                parent_dir: d,
                sub_idx,
                expected_off: off,
            });
        }
    }
    Err(format!(
        "tiffset: directory offset {off} not found in main IFD chain or SubIFDs"
    ))
}

fn run_set_inner(opts: &SetOptions, exit_code: &mut i32) -> Result<(), String> {
    let open_opts = make_open_options(opts.max_mem_bytes, true);
    let mut tif = open_tiff_file(&opts.file, "r+", open_opts)?;

    let mut dirty = false;
    let mut active_target = ActiveTarget::Main;
    for op in &opts.ops {
        match op {
            SetOp::SetDir(dir) => {
                flush_dirty(&mut tif, &mut dirty, &mut active_target)?;
                if !matches!(tif.set_directory(*dir), Ok(true)) {
                    return Err(format!("Failed to set directory={dir}"));
                }
                active_target = ActiveTarget::Main;
            }
            SetOp::SetSubDir(off) => {
                flush_dirty(&mut tif, &mut dirty, &mut active_target)?;
                active_target = select_sub_directory(&mut tif, *off)?;
            }
            SetOp::UnsetTag(tag_spec) => {
                let Some(field) = lookup_field_by_name_or_id(tif.field_registry(), tag_spec) else {
                    return Err(format!("Field name \"{tag_spec}\" is not recognised."));
                };
                let tag_id = field.tag;
                let _ = tif.unset_field(tag_id);
                dirty = true;
            }
            SetOp::SetFromFile {
                tag_spec,
                file_path,
            } => {
                let Some(field) = lookup_field_by_name_or_id(tif.field_registry(), tag_spec) else {
                    *exit_code = 3;
                    return Err(format!("Field name \"{tag_spec}\" is not recognised."));
                };
                if field.data_type != TiffDataType::Ascii {
                    return Err(format!(
                        "Only ASCII tags are supported by -sf (got {})",
                        field.name()
                    ));
                }
                let tag_id = field.tag;
                let text = fs::read_to_string(file_path)
                    .map_err(|e| format!("{}: {e}", file_path.display()))?;
                set_field_checked(&mut tif, tag_id, tag_spec, TagValue::Ascii(text))?;
                dirty = true;
            }
            SetOp::SetTag { tag_spec, values } => {
                let Some(field) =
                    lookup_field_by_name_or_id(tif.field_registry(), tag_spec).cloned()
                else {
                    *exit_code = 3;
                    return Err(format!("Field name \"{tag_spec}\" is not recognised."));
                };
                let tv = parse_tag_values(&field, values).map_err(|e| format!("tiffset: {e}"))?;
                set_field_checked(&mut tif, field.tag, field.name(), tv)?;
                dirty = true;
            }
        }
    }

    flush_dirty(&mut tif, &mut dirty, &mut active_target)?;
    let _ = tif.close().map_err(tiff_err)?;
    Ok(())
}

fn flush_dirty(
    tif: &mut TiffFile<BoxedIo>,
    dirty: &mut bool,
    target: &mut ActiveTarget,
) -> Result<(), String> {
    if !*dirty {
        return Ok(());
    }
    let new_off = tif.rewrite_directory().map_err(tiff_err)?;
    *dirty = false;
    if let ActiveTarget::SubIfd {
        parent_dir,
        sub_idx,
        expected_off,
    } = target
        && new_off != *expected_off
    {
        if matches!(tif.set_directory(*parent_dir), Ok(true))
            && let Some(mut offsets) = subifd_offsets(tif)
            && *sub_idx < offsets.len()
        {
            offsets[*sub_idx] = new_off;
            tif.set_field(tag_ids::SUBIFD, TagValue::Ifd8s(offsets))
                .map_err(tiff_err)?;
            tif.rewrite_directory().map_err(tiff_err)?;
            *expected_off = new_off;
            tif.set_sub_directory(new_off).map_err(tiff_err)?;
        } else {
            return Err(format!(
                "Failed to revisit parent directory {parent_dir} SubIFD {sub_idx}"
            ));
        }
    }
    Ok(())
}

/// Parses CLI value strings into a typed [`TagValue`] according to `field`.
pub fn parse_tag_values(field: &FieldInfo, raw_vals: &[String]) -> Result<TagValue, String> {
    let first = raw_vals
        .first()
        .ok_or_else(|| format!("missing value for tag {}", field.name()))?;
    if field.data_type == TiffDataType::Ascii {
        return Ok(TagValue::Ascii(first.clone()));
    }

    let expected_fixed = field.write_count.to_c_i16();
    let slice: &[String] = if expected_fixed > 0 {
        let n = usize::try_from(expected_fixed).unwrap_or(1);
        &raw_vals[..raw_vals.len().min(n)]
    } else if raw_vals.len() >= 2
        && let Ok(cnt) = raw_vals[0].parse::<usize>()
        && cnt > 0
        && raw_vals.len() > cnt
    {
        &raw_vals[1..=cnt]
    } else {
        raw_vals
    };

    match field.data_type {
        TiffDataType::Byte | TiffDataType::Undefined => {
            let mut out = Vec::with_capacity(slice.len());
            for v in parse_u64s(slice)? {
                let Ok(b) = u8::try_from(v) else {
                    return Err(format!("value {v} out of range for Byte"));
                };
                out.push(b);
            }
            Ok(TagValue::Bytes(out))
        }
        TiffDataType::SByte => {
            let mut out = Vec::with_capacity(slice.len());
            for v in parse_i64s(slice)? {
                let Ok(b) = i8::try_from(v) else {
                    return Err(format!("value {v} out of range for SByte"));
                };
                out.push(b);
            }
            Ok(TagValue::SBytes(out))
        }
        TiffDataType::Short => {
            let mut out = Vec::with_capacity(slice.len());
            for v in parse_u64s(slice)? {
                let Ok(s) = u16::try_from(v) else {
                    return Err(format!("value {v} out of range for Short"));
                };
                out.push(s);
            }
            Ok(TagValue::Shorts(out))
        }
        TiffDataType::SShort => {
            let mut out = Vec::with_capacity(slice.len());
            for v in parse_i64s(slice)? {
                let Ok(s) = i16::try_from(v) else {
                    return Err(format!("value {v} out of range for SShort"));
                };
                out.push(s);
            }
            Ok(TagValue::SShorts(out))
        }
        TiffDataType::Long | TiffDataType::Ifd => {
            let mut out = Vec::with_capacity(slice.len());
            for v in parse_u64s(slice)? {
                let Ok(l) = u32::try_from(v) else {
                    return Err(format!("value {v} out of range for Long"));
                };
                out.push(l);
            }
            Ok(TagValue::Longs(out))
        }
        TiffDataType::SLong => {
            let mut out = Vec::with_capacity(slice.len());
            for v in parse_i64s(slice)? {
                let Ok(l) = i32::try_from(v) else {
                    return Err(format!("value {v} out of range for SLong"));
                };
                out.push(l);
            }
            Ok(TagValue::SLongs(out))
        }
        TiffDataType::Long8 | TiffDataType::Ifd8 => Ok(TagValue::Long8s(parse_u64s(slice)?)),
        TiffDataType::SLong8 => Ok(TagValue::SLong8s(parse_i64s(slice)?)),
        #[allow(clippy::cast_possible_truncation)]
        TiffDataType::Float => {
            let mut out = Vec::with_capacity(slice.len());
            for v in parse_f64s(slice)? {
                out.push(v as f32);
            }
            Ok(TagValue::Floats(out))
        }
        TiffDataType::Double => Ok(TagValue::Doubles(parse_f64s(slice)?)),
        TiffDataType::Rational => {
            let vals = parse_f64s(slice)?;
            let mut out = Vec::with_capacity(vals.len());
            for f in vals {
                out.push(Rational::from_f64(f).map_err(tiff_err)?);
            }
            Ok(TagValue::Rationals(out))
        }
        TiffDataType::SRational => {
            let vals = parse_f64s(slice)?;
            let mut out = Vec::with_capacity(vals.len());
            for f in vals {
                out.push(SRational::from_f64(f).map_err(tiff_err)?);
            }
            Ok(TagValue::SRationals(out))
        }
        TiffDataType::Ascii | TiffDataType::NoType => Err(format!(
            "unsupported data type {:?} for {}",
            field.data_type,
            field.name()
        )),
    }
}

fn parse_u64s(slice: &[String]) -> Result<Vec<u64>, String> {
    let mut out = Vec::with_capacity(slice.len());
    for s in slice {
        let Ok(v) = s.parse::<u64>() else {
            return Err(format!("invalid unsigned integer '{s}'"));
        };
        out.push(v);
    }
    Ok(out)
}

fn parse_i64s(slice: &[String]) -> Result<Vec<i64>, String> {
    let mut out = Vec::with_capacity(slice.len());
    for s in slice {
        let Ok(v) = s.parse::<i64>() else {
            return Err(format!("invalid signed integer '{s}'"));
        };
        out.push(v);
    }
    Ok(out)
}

fn parse_f64s(slice: &[String]) -> Result<Vec<f64>, String> {
    let mut out = Vec::with_capacity(slice.len());
    for s in slice {
        let Ok(v) = s.parse::<f64>() else {
            return Err(format!("invalid float '{s}'"));
        };
        out.push(v);
    }
    Ok(out)
}
