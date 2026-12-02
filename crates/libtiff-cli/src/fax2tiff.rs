// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `fax2tiff`: converts raw ITU-T T.4 (G3) / T.6 (G4) /
//! uncompressed facsimile streams into TIFF Class F (or classic) multi-page TIFF files.

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, CleanFaxData, CompressionSpec, DEFAULT_CLI_MAX_MEM_BYTES, FaxMode, FillOrder,
    Group3Options, Group4Options, Photometric, PlanarConfig, Rational, TagValue, TiffFile,
    checked_u32_mul_msg, close_tiff_write, compression, create_tiff_write, dispatch_tool,
    expand_short_flags, map_tiff_err, next_arg, parse_f64_arg, parse_i32_arg, prepare_tiff_write,
    set_tags, tag_ids, write_scanlines,
};
use crate::fax_raw::{RawFaxEncoding, RawFaxParams, RawFaxResult, decode_raw_fax};

/// Usage text for `fax2tiff`.
pub const USAGE: &str = "\
usage: fax2tiff [options] input.raw...
where options are:
 -3		input data is G3-encoded		[default]
 -4		input data is G4-encoded
 -U		input data is uncompressed (G3 or G4)
 -1		input data is 1D-encoded (G3 only)	[default]
 -2		input data is 2D-encoded (G3 only)
 -P		input is not EOL-aligned (G3 only)	[default]
 -A		input is EOL-aligned (G3 only)
 -M		input data has MSB2LSB bit order
 -L		input data has LSB2MSB bit order	[default]
 -B/-b		input data has min 0 means black
 -W/-w		input data has min 0 means white	[default]
 -R #		input data has # resolution (lines/inch) [default is 196]
 -X #		input data has # width			[default is 1728]

 -o out.tif	write output to out.tif
 -7		generate G3-encoded output		[default]
 -8		generate G4-encoded output
 -u		generate uncompressed output
 -5		generate 1D-encoded output (G3 only)
 -6		generate 2D-encoded output (G3 only)	[default]
 -p		generate not EOL-aligned output (G3 only)
 -a		generate EOL-aligned output (G3 only)	[default]
 -c		generate \"classic\" TIFF format
 -f		generate TIFF Class F (TIFF/F) format	[default]
 -m		output fill order is MSB2LSB
 -l		output fill order is LSB2MSB		[default]
 -r #		rows per strip (-1 = whole image)
 -s		stretch image by duplicating scanlines
 -v		print information about conversion work
 -z		generate LZW compressed output
";

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputCompression {
    G3,
    G4,
    Lzw,
    Uncompressed,
}

/// Parsed command-line options for `fax2tiff`.
#[doc(hidden)]
#[allow(clippy::struct_excessive_bools)]
pub struct Options {
    in_g4: bool,
    in_uncomp: bool,
    in_2d: bool,
    in_eol_aligned: bool,
    in_msb: bool,
    in_black_zero: bool,
    y_res: f64,
    width: u32,
    output: PathBuf,
    out_comp: OutputCompression,
    out_2d: bool,
    out_eol_aligned: bool,
    out_class_f: bool,
    out_msb: bool,
    rows_per_strip: Option<i32>,
    stretch: bool,
    verbose: bool,
    inputs: Vec<PathBuf>,
    help: bool,
}

/// Parses command-line arguments for `fax2tiff`.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "34U12PAMLBbWw78u56pacfmlsvzh", "RXor");
    let mut opts = Options {
        in_g4: false,
        in_uncomp: false,
        in_2d: false,
        in_eol_aligned: false,
        in_msb: false,
        in_black_zero: false,
        y_res: 196.0,
        width: 1728,
        output: PathBuf::from("fax.tif"),
        out_comp: OutputCompression::G3,
        out_2d: true,
        out_eol_aligned: true,
        out_class_f: true,
        out_msb: false,
        rows_per_strip: None,
        stretch: false,
        verbose: false,
        inputs: Vec::new(),
        help: false,
    };
    let mut pos = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            "-3" => opts.in_g4 = false,
            "-4" => opts.in_g4 = true,
            "-U" => opts.in_uncomp = true,
            "-1" => opts.in_2d = false,
            "-2" => opts.in_2d = true,
            "-P" => opts.in_eol_aligned = false,
            "-A" => opts.in_eol_aligned = true,
            "-M" => opts.in_msb = true,
            "-L" => opts.in_msb = false,
            "-B" | "-b" => opts.in_black_zero = true,
            "-W" | "-w" => opts.in_black_zero = false,
            "-R" => {
                let raw = next_arg(&args, &mut idx, "-R", "fax2tiff", USAGE)?;
                let r = parse_f64_arg(raw, "-R", "fax2tiff", USAGE)?;
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!("fax2tiff: -R resolution must be > 0\n{USAGE}"));
                }
                opts.y_res = r;
            }
            "-X" => {
                let raw = next_arg(&args, &mut idx, "-X", "fax2tiff", USAGE)?;
                let w = parse_i32_arg(raw, "-X", "fax2tiff", USAGE)?;
                if w <= 0 {
                    return Err(format!("fax2tiff: -X width must be positive\n{USAGE}"));
                }
                opts.width = w.cast_unsigned();
            }
            "-o" => {
                let raw = next_arg(&args, &mut idx, "-o", "fax2tiff", USAGE)?;
                opts.output = PathBuf::from(raw);
            }
            "-7" => opts.out_comp = OutputCompression::G3,
            "-8" => opts.out_comp = OutputCompression::G4,
            "-u" => opts.out_comp = OutputCompression::Uncompressed,
            "-z" => opts.out_comp = OutputCompression::Lzw,
            "-5" => opts.out_2d = false,
            "-6" => opts.out_2d = true,
            "-p" => opts.out_eol_aligned = false,
            "-a" => opts.out_eol_aligned = true,
            "-c" => opts.out_class_f = false,
            "-f" => opts.out_class_f = true,
            "-m" => opts.out_msb = true,
            "-l" => opts.out_msb = false,
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "fax2tiff", USAGE)?;
                opts.rows_per_strip = Some(parse_i32_arg(raw, "-r", "fax2tiff", USAGE)?);
            }
            "-s" => opts.stretch = true,
            "-v" => opts.verbose = true,
            other if other.starts_with('-') => {
                return Err(format!("fax2tiff: invalid option -- '{other}'\n{USAGE}"));
            }
            path => pos.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    if pos.is_empty() {
        return Err(USAGE.to_owned());
    }
    opts.inputs = pos;
    Ok(opts)
}

fn read_and_decode_fax_input(
    path: &std::path::Path,
    in_params: RawFaxParams,
    stretch: bool,
    verbose: bool,
    err: &mut dyn Write,
) -> Result<(RawFaxResult, u32), String> {
    let raw_bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return Err(format!("fax2tiff: {}: {e}", path.display())),
    };
    let decoded = decode_raw_fax(&raw_bytes, in_params)?;
    if verbose {
        let _ = writeln!(err, "{}:", path.display());
        let _ = writeln!(err, "{} rows in input", decoded.rows);
        let _ = writeln!(err, "{} total bad rows", decoded.bad_rows);
        let _ = writeln!(
            err,
            "{} max consecutive bad rows",
            decoded.max_consecutive_bad
        );
    }
    let rows_out = if stretch {
        checked_u32_mul_msg(
            decoded.rows,
            2,
            "fax2tiff: stretched row count overflows u32",
        )?
    } else {
        decoded.rows
    };
    if rows_out == 0 {
        return Err(format!(
            "fax2tiff: {}: no fax scanlines decoded",
            path.display()
        ));
    }
    Ok((decoded, rows_out))
}

/// Runs `fax2tiff` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("fax2tiff", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let in_encoding = if opts.in_g4 {
        RawFaxEncoding::Group4
    } else if opts.in_2d {
        RawFaxEncoding::Group3_2D
    } else {
        RawFaxEncoding::Group3_1D
    };
    let in_params = RawFaxParams {
        encoding: in_encoding,
        width: opts.width,
        msb_first: opts.in_msb,
        eol_aligned: opts.in_eol_aligned,
        allow_uncompressed: opts.in_uncomp,
        invert_black_is_zero: false,
        max_mem_bytes: DEFAULT_CLI_MAX_MEM_BYTES,
    };

    let _ = opts.in_black_zero;
    let total_pages = u16::try_from(opts.inputs.len()).unwrap_or(u16::MAX);
    let row_bytes = (opts.width as usize).div_ceil(8);

    // Decode first input before creating output file so invalid inputs do not clobber existing targets.
    let first =
        read_and_decode_fax_input(&opts.inputs[0], in_params, opts.stretch, opts.verbose, err)?;
    let mut dst = create_tiff_write(&opts.output, false)?;

    write_fax_page(
        &mut dst,
        &first.0.data,
        row_bytes,
        first.1,
        0,
        total_pages,
        first.0.bad_rows,
        first.0.max_consecutive_bad,
        &opts,
    )?;

    for (page_idx, path) in opts.inputs.iter().enumerate().skip(1) {
        map_tiff_err("fax2tiff: failed to write directory", dst.write_directory())?;
        let (decoded, rows_out) =
            read_and_decode_fax_input(path, in_params, opts.stretch, opts.verbose, err)?;
        write_fax_page(
            &mut dst,
            &decoded.data,
            row_bytes,
            rows_out,
            page_idx,
            total_pages,
            decoded.bad_rows,
            decoded.max_consecutive_bad,
            &opts,
        )?;
    }
    close_tiff_write(dst, "fax2tiff")
}

/// Writes one decoded fax page to an open output TIFF directory.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn write_fax_page(
    dst: &mut TiffFile<BoxedIo>,
    raster_out: &[u8],
    row_bytes: usize,
    rows_out: u32,
    page_idx: usize,
    total_pages: u16,
    bad_rows: u32,
    max_consecutive_bad: u32,
    opts: &Options,
) -> Result<(), String> {
    let fo = if opts.out_msb {
        FillOrder::Msb2Lsb
    } else {
        FillOrder::Lsb2Msb
    };
    let yrat = match Rational::from_f64(opts.y_res) {
        Ok(r) => r,
        Err(e) => return Err(format!("invalid YResolution: {e}")),
    };
    let (comp_spec, extra_tags) = match opts.out_comp {
        OutputCompression::G3 => {
            let mut g3 = Group3Options::NONE;
            if opts.out_2d {
                g3 = g3.union(Group3Options::ENCODING_2D);
            }
            if opts.out_eol_aligned {
                g3 = g3.union(Group3Options::FILLBITS);
            }
            let mut ex = vec![(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![g3.bits()]))];
            if opts.out_class_f {
                ex.push((
                    tag_ids::FAXMODE,
                    TagValue::Longs(vec![FaxMode::CLASSF.bits()]),
                ));
            }
            let clean = if bad_rows == 0 {
                CleanFaxData::Clean
            } else {
                CleanFaxData::Regenerated
            };
            let _ = dst.set_field(tag_ids::CLEANFAXDATA, TagValue::Shorts(vec![clean as u16]));
            let _ = dst.set_field(tag_ids::BADFAXLINES, TagValue::Longs(vec![bad_rows]));
            let _ = dst.set_field(
                tag_ids::CONSECUTIVEBADFAXLINES,
                TagValue::Longs(vec![max_consecutive_bad]),
            );
            (CompressionSpec::simple(compression::CCITT_FAX3), ex)
        }
        OutputCompression::G4 => (
            CompressionSpec::simple(compression::CCITT_FAX4),
            vec![(
                tag_ids::GROUP4OPTIONS,
                TagValue::Longs(vec![Group4Options::NONE.bits()]),
            )],
        ),
        OutputCompression::Lzw => (CompressionSpec::simple(compression::LZW), Vec::new()),
        OutputCompression::Uncompressed => (CompressionSpec::simple(compression::NONE), Vec::new()),
    };
    let rps_arg = match opts.rows_per_strip {
        Some(v) if v < 0 => Some(rows_out),
        Some(0) | None
            if matches!(opts.out_comp, OutputCompression::G3 | OutputCompression::G4) =>
        {
            Some(rows_out)
        }
        Some(0) | None => None,
        Some(v) => Some(v.cast_unsigned()),
    };
    let _ = dst.set_field(tag_ids::SOFTWARE, TagValue::Ascii(String::from("fax2tiff")));
    prepare_tiff_write(
        None,
        dst,
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![opts.width])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![rows_out])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::MinIsWhite as u16]),
            ),
            (
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            ),
            (tag_ids::ORIENTATION, TagValue::Shorts(vec![1])),
            (tag_ids::FILLORDER, TagValue::Shorts(vec![fo as u16])),
            (
                tag_ids::XRESOLUTION,
                TagValue::Rationals(vec![Rational::new(204, 1)]),
            ),
            (tag_ids::YRESOLUTION, TagValue::Rationals(vec![yrat])),
            (tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2])),
            (
                tag_ids::PAGENUMBER,
                TagValue::Shorts(vec![u16::try_from(page_idx).unwrap_or(0), total_pages]),
            ),
        ],
        comp_spec,
        rps_arg,
        &[],
    )?;
    if !extra_tags.is_empty() {
        set_tags(dst, &extra_tags)?;
    }
    if opts.stretch {
        for (idx, slice) in raster_out.chunks_exact(row_bytes).enumerate() {
            let r = u32::try_from(idx * 2).unwrap_or(0);
            map_tiff_err(
                "failed writing stretched scanline",
                dst.write_scanline(slice, r, 0),
            )?;
            map_tiff_err(
                "failed writing stretched scanline",
                dst.write_scanline(slice, r + 1, 0),
            )?;
        }
        Ok(())
    } else {
        write_scanlines(dst, raster_out, row_bytes, rows_out)
    }
}
