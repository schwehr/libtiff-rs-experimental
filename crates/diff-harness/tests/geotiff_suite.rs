// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stage 2 system differential suite:
//! - Direct `dlopen` oracle & C ABI parity: staged `target/release/soname/libgeotiff.so.5`
//!   vs system `/usr/lib/x86_64-linux-gnu/libgeotiff.so.5`
//! - Joint `LD_PRELOAD=".../libgeotiff.so.5:.../libtiff.so.6"` subprocess parity on
//!   `/usr/bin/gdalinfo`, `/usr/bin/gdal_translate -of COG`, `/usr/bin/gdalwarp`,
//!   and Python `osgeo.gdal` across CRSs, `PixelIsArea`/`PixelIsPoint`,
//!   `ModelTiepoint`/`ModelPixelScale`/`ModelTransformation`, multi-IFD, and XTIFF custom tags.

use core::ffi::{c_int, c_short};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::{BugRegistry, DynError, LibGeoTiffOracle, LibTiffOracle};

const SYSTEM_LIBGEOTIFF_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libgeotiff.so.5",
    "/usr/lib/x86_64-linux-gnu/libgeotiff.so",
    "/usr/lib/aarch64-linux-gnu/libgeotiff.so.5",
    "/usr/lib64/libgeotiff.so.5",
    "/usr/lib/libgeotiff.so.5",
    "libgeotiff.so.5",
    "libgeotiff.so",
];

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn find_tool(name: &str) -> Option<PathBuf> {
    let usr_bin = Path::new("/usr/bin").join(name);
    if usr_bin.is_file() {
        return Some(usr_bin);
    }
    let path_env = env::var_os("PATH")?;
    for dir in env::split_paths(&path_env) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

struct SuitePrereqs {
    staged_geotiff: PathBuf,
    staged_tiff: PathBuf,
    ld_preload: String,
    tools: BTreeMap<String, PathBuf>,
}

impl SuitePrereqs {
    fn tool(&self, name: &str) -> &Path {
        self.tools
            .get(name)
            .map_or_else(|| panic!("missing resolved tool {name}"), PathBuf::as_path)
    }
}

fn strict_staged_geotiff_required() -> bool {
    env::var("LIBTIFF_REQUIRE_STAGED_GEOTIFF").is_ok_and(|v| v == "1")
}

fn optional_oracle_enabled() -> bool {
    env::var("LIBTIFF_ORACLE_OPTIONAL").is_ok_and(|v| !v.is_empty() && v != "0")
}

fn skip_or_fail(reason: &str) -> Option<SuitePrereqs> {
    assert!(
        !strict_staged_geotiff_required() || optional_oracle_enabled(),
        "required geotiff_suite prerequisite missing: {reason}"
    );
    eprintln!("Skipping geotiff_suite test: {reason}");
    None
}

fn require_geotiff_suite_prereqs(required_tools: &[&str]) -> Option<SuitePrereqs> {
    if !cfg!(target_os = "linux") {
        assert!(
            !strict_staged_geotiff_required(),
            "LIBTIFF_REQUIRE_STAGED_GEOTIFF=1 requires target_os = \"linux\""
        );
        eprintln!("Skipping geotiff_suite Linux LD_PRELOAD/GDAL test on non-Linux target");
        return None;
    }

    let soname_dir = workspace_root().join("target/release/soname");
    let staged_geotiff = soname_dir.join("libgeotiff.so.5");
    let staged_tiff = soname_dir.join("libtiff.so.6");
    if !staged_geotiff.is_file() {
        return skip_or_fail(&format!(
            "missing staged libgeotiff.so.5 at {}",
            staged_geotiff.display()
        ));
    }
    if !staged_tiff.is_file() {
        return skip_or_fail(&format!(
            "missing staged libtiff.so.6 at {}",
            staged_tiff.display()
        ));
    }

    let mut tools = BTreeMap::new();
    for &tool_name in required_tools {
        let Some(path) = find_tool(tool_name) else {
            return skip_or_fail(&format!("required tool `{tool_name}` not found"));
        };
        tools.insert(tool_name.to_owned(), path);
    }

    let ld_preload = format!("{}:{}", staged_geotiff.display(), staged_tiff.display());
    Some(SuitePrereqs {
        staged_geotiff,
        staged_tiff,
        ld_preload,
        tools,
    })
}

fn open_system_oracle<T>(res: Result<T, DynError>, name: &str) -> Option<T> {
    match res {
        Ok(v) => Some(v),
        Err(err) => {
            assert!(
                !strict_staged_geotiff_required() || optional_oracle_enabled(),
                "system {name} must be installed: {err}"
            );
            eprintln!("Skipping geotiff_suite test (system {name} unavailable): {err}");
            None
        }
    }
}

fn run_cmd(bin: &Path, args: &[&str], preload: Option<&str>) -> std::process::Output {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    if env::var_os("PROJ_DATA").is_none() && Path::new("/usr/share/proj").is_dir() {
        cmd.env("PROJ_DATA", "/usr/share/proj");
    }
    if let Some(lp) = preload {
        cmd.env("LD_PRELOAD", lp);
    } else {
        cmd.env_remove("LD_PRELOAD");
        cmd.env_remove("LD_LIBRARY_PATH");
    }
    cmd.output()
        .unwrap_or_else(|e| panic!("failed to spawn {} {args:?}: {e}", bin.display()))
}

fn run_ok(bin: &Path, args: &[&str], preload: Option<&str>) -> String {
    let out = run_cmd(bin, args, preload);
    assert!(
        out.status.success(),
        "{} {args:?} (preload={preload:?}) failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        bin.display(),
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_ok_no_stderr_warning(
    bin: &Path,
    args: &[&str],
    preload: Option<&str>,
    forbidden_substr: &str,
) -> String {
    let out = run_cmd(bin, args, preload);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "{} {args:?} (preload={preload:?}) failed ({:?}):\nstdout:\n{}\nstderr:\n{stderr}",
        bin.display(),
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
    );
    assert!(
        !stderr.contains(forbidden_substr),
        "{} {args:?} (preload={preload:?}) emitted unexpected warning `{forbidden_substr}`:\n{stderr}",
        bin.display(),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

// ============================================================================
// Minimal Classic TIFF + GeoTIFF builder (no workspace crate dependencies)
// ============================================================================

#[derive(Clone)]
enum TiffTagData {
    Short(Vec<u16>),
    Long(Vec<u32>),
    Ascii(Vec<u8>),
    Double(Vec<f64>),
}

impl TiffTagData {
    fn type_id(&self) -> u16 {
        match self {
            Self::Short(_) => 3,
            Self::Long(_) => 4,
            Self::Ascii(_) => 2,
            Self::Double(_) => 12,
        }
    }

    fn count(&self) -> u32 {
        let len = match self {
            Self::Short(v) => v.len(),
            Self::Long(v) => v.len(),
            Self::Ascii(v) => v.len(),
            Self::Double(v) => v.len(),
        };
        u32::try_from(len).expect("tag count fits u32")
    }

    fn raw_bytes(&self) -> Vec<u8> {
        match self {
            Self::Short(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::Long(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::Ascii(v) => v.clone(),
            Self::Double(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

fn build_classic_tiff_multi_ifd(
    ifds: &[Vec<(u16, TiffTagData)>],
    pixel_strips: &[Vec<u8>],
) -> Vec<u8> {
    assert_eq!(ifds.len(), pixel_strips.len());
    let mut buf = Vec::with_capacity(4096);
    // Little-endian Classic TIFF header: II, 42, first IFD offset (patched below)
    buf.extend_from_slice(&[b'I', b'I', 42, 0, 0, 0, 0, 0]);

    let mut prev_next_ifd_patch: usize = 4;

    for (ifd_idx, (tags, pixels)) in ifds.iter().zip(pixel_strips.iter()).enumerate() {
        if !buf.len().is_multiple_of(2) {
            buf.push(0);
        }
        let strip_offset = u32::try_from(buf.len()).expect("strip offset fits u32");
        buf.extend_from_slice(pixels);

        let mut all_tags: BTreeMap<u16, TiffTagData> = BTreeMap::new();
        for (tag, val) in tags {
            all_tags.insert(*tag, val.clone());
        }
        all_tags.insert(273, TiffTagData::Long(vec![strip_offset]));
        all_tags.insert(
            279,
            TiffTagData::Long(vec![u32::try_from(pixels.len()).expect("strip bytes")]),
        );

        if !buf.len().is_multiple_of(2) {
            buf.push(0);
        }
        let ifd_offset = u32::try_from(buf.len()).expect("ifd offset fits u32");
        buf[prev_next_ifd_patch..prev_next_ifd_patch + 4]
            .copy_from_slice(&ifd_offset.to_le_bytes());

        let entry_count = u16::try_from(all_tags.len()).expect("entry count fits u16");
        buf.extend_from_slice(&entry_count.to_le_bytes());

        let entries_start = buf.len();
        buf.resize(entries_start + usize::from(entry_count) * 12, 0);
        let next_ifd_patch = buf.len();
        buf.extend_from_slice(&[0, 0, 0, 0]);

        for (slot, (tag, data)) in all_tags.iter().enumerate() {
            let entry_pos = entries_start + slot * 12;
            let bytes = data.raw_bytes();
            let count = data.count();
            let type_id = data.type_id();

            buf[entry_pos..entry_pos + 2].copy_from_slice(&tag.to_le_bytes());
            buf[entry_pos + 2..entry_pos + 4].copy_from_slice(&type_id.to_le_bytes());
            buf[entry_pos + 4..entry_pos + 8].copy_from_slice(&count.to_le_bytes());

            if bytes.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..bytes.len()].copy_from_slice(&bytes);
                buf[entry_pos + 8..entry_pos + 12].copy_from_slice(&inline);
            } else {
                if !buf.len().is_multiple_of(2) {
                    buf.push(0);
                }
                let val_off = u32::try_from(buf.len()).expect("value offset fits u32");
                buf.extend_from_slice(&bytes);
                buf[entry_pos + 8..entry_pos + 12].copy_from_slice(&val_off.to_le_bytes());
            }
        }

        prev_next_ifd_patch = next_ifd_patch;
        let _ = ifd_idx;
    }

    buf
}

fn base_gray_ifd(width: u32, height: u32) -> Vec<(u16, TiffTagData)> {
    vec![
        (256, TiffTagData::Long(vec![width])),
        (257, TiffTagData::Long(vec![height])),
        (258, TiffTagData::Short(vec![8])),
        (259, TiffTagData::Short(vec![1])), // Compression = None
        (262, TiffTagData::Short(vec![1])), // Photometric = MinIsBlack
        (277, TiffTagData::Short(vec![1])), // SamplesPerPixel = 1
        (278, TiffTagData::Long(vec![height])),
        (284, TiffTagData::Short(vec![1])), // PlanarConfig = Chunky
    ]
}

fn base_rgb_ifd(width: u32, height: u32) -> Vec<(u16, TiffTagData)> {
    vec![
        (256, TiffTagData::Long(vec![width])),
        (257, TiffTagData::Long(vec![height])),
        (258, TiffTagData::Short(vec![8, 8, 8])),
        (259, TiffTagData::Short(vec![1])), // Compression = None
        (262, TiffTagData::Short(vec![2])), // Photometric = RGB
        (277, TiffTagData::Short(vec![3])), // SamplesPerPixel = 3
        (278, TiffTagData::Long(vec![height])),
        (284, TiffTagData::Short(vec![1])), // PlanarConfig = Chunky
    ]
}

fn write_rgb_32610_raster(path: &Path, width: u32, height: u32) {
    let w = usize::try_from(width).expect("width fits usize");
    let h = usize::try_from(height).expect("height fits usize");
    let mut pixels = vec![0u8; w * h * 3];
    for r in 0..h {
        for c in 0..w {
            let off = (r * w + c) * 3;
            pixels[off] = u8::try_from((r * 3 + c * 5) % 256).expect("byte");
            pixels[off + 1] = u8::try_from((r * 7 + c * 11) % 256).expect("byte");
            pixels[off + 2] = u8::try_from(((r + c) * 13) % 256).expect("byte");
        }
    }
    let mut ifd = base_rgb_ifd(width, height);
    ifd.push((33550, TiffTagData::Double(vec![30.0, 30.0, 0.0])));
    ifd.push((
        33922,
        TiffTagData::Double(vec![0.0, 0.0, 0.0, 540_000.0, 4_190_000.0, 0.0]),
    ));
    ifd.push((
        34735,
        TiffTagData::Short(vec![
            1, 1, 1, 3, // OGC 1.1
            1024, 0, 1, 1, // Projected
            1025, 0, 1, 1, // PixelIsArea
            3072, 0, 1, 32610,
        ]),
    ));
    fs::write(path, build_classic_tiff_multi_ifd(&[ifd], &[pixels]))
        .unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    let slice: [u8; 2] = bytes[off..off + 2].try_into().expect("2 bytes");
    u16::from_le_bytes(slice)
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    let slice: [u8; 4] = bytes[off..off + 4].try_into().expect("4 bytes");
    u32::from_le_bytes(slice)
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    let slice: [u8; 8] = bytes[off..off + 8].try_into().expect("8 bytes");
    u64::from_le_bytes(slice)
}

fn read_ifd0_geokey_short(bytes: &[u8], target_key: u16) -> Option<u16> {
    assert!(bytes.len() >= 8 && &bytes[0..4] == b"II*\0");
    let ifd_off = usize::try_from(read_u32_le(bytes, 4)).expect("ifd_off");
    let count = usize::from(read_u16_le(bytes, ifd_off));
    for idx in 0..count {
        let entry = ifd_off + 2 + idx * 12;
        let tag = read_u16_le(bytes, entry);
        if tag == 34735 {
            let elem_count = usize::try_from(read_u32_le(bytes, entry + 4)).expect("geokey count");
            let val_off = usize::try_from(read_u32_le(bytes, entry + 8)).expect("geokey val_off");
            if elem_count < 4 {
                return None;
            }
            let num_keys = usize::from(read_u16_le(bytes, val_off + 6));
            for k in 0..num_keys {
                let k_off = val_off + 8 + k * 8;
                let key_id = read_u16_le(bytes, k_off);
                let loc = read_u16_le(bytes, k_off + 2);
                let cnt = read_u16_le(bytes, k_off + 4);
                let val = read_u16_le(bytes, k_off + 6);
                if key_id == target_key && loc == 0 && cnt == 1 {
                    return Some(val);
                }
            }
        }
    }
    None
}

fn assert_ogc_cog_21_026_layout(
    label: &str,
    path: &Path,
    expected_blocksize: u32,
    expected_comp_tag: u16,
    expected_lerc_params: Option<[u32; 2]>,
) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{label}: read {}: {e}", path.display()));
    assert!(
        bytes.len() >= 16 && &bytes[0..4] == b"II*\0",
        "{label}: expected little-endian Classic TIFF COG header"
    );
    let first_ifd = usize::try_from(read_u32_le(&bytes, 4)).expect("first_ifd fits usize");
    assert!(
        first_ifd > 8,
        "{label}: missing COG ghost header before IFD 0"
    );
    let ghost = String::from_utf8_lossy(&bytes[8..first_ifd]);
    assert!(
        ghost.contains("GDAL_STRUCTURAL_METADATA_SIZE="),
        "{label}: missing GDAL COG ghost header: {ghost:?}"
    );
    assert!(
        ghost.contains("LAYOUT=IFDS_BEFORE_DATA"),
        "{label}: missing LAYOUT=IFDS_BEFORE_DATA in ghost header: {ghost:?}"
    );

    let mut off = first_ifd;
    let mut ifd_idx = 0usize;
    let mut ifd_ends = Vec::new();
    let mut min_tile_off: Option<u64> = None;
    let mut found_comp: Option<u16> = None;
    let mut found_tw: Option<u32> = None;
    let mut found_tl: Option<u32> = None;
    let mut found_lerc_params: Option<[u32; 2]> = None;

    while off != 0 {
        assert!(ifd_idx < 32, "{label}: excessive IFD chain");
        let cnt = usize::from(read_u16_le(&bytes, off));
        let next_off_pos = off + 2 + cnt * 12;
        let ifd_end = u64::try_from(next_off_pos + 4).expect("ifd_end fits u64");
        ifd_ends.push(ifd_end);

        for i in 0..cnt {
            let entry = off + 2 + i * 12;
            let tag = read_u16_le(&bytes, entry);
            let typ = read_u16_le(&bytes, entry + 2);
            let elem_cnt = usize::try_from(read_u32_le(&bytes, entry + 4)).expect("cnt fits usize");
            let val_or_off = read_u32_le(&bytes, entry + 8);

            if ifd_idx == 0 {
                match tag {
                    259 => found_comp = Some(u16::try_from(val_or_off & 0xffff).expect("comp")),
                    322 => found_tw = Some(val_or_off),
                    323 => found_tl = Some(val_or_off),
                    50674 => {
                        assert_eq!(typ, 4, "{label}: LercParameters tag 50674 must be LONG");
                        assert_eq!(
                            elem_cnt, 2,
                            "{label}: LercParameters tag 50674 count must be 2"
                        );
                        let p_off = usize::try_from(val_or_off).expect("50674 offset");
                        found_lerc_params =
                            Some([read_u32_le(&bytes, p_off), read_u32_le(&bytes, p_off + 4)]);
                    }
                    _ => {}
                }
            }
            if tag == 324 {
                if typ == 4 {
                    if elem_cnt == 1 {
                        let o = u64::from(val_or_off);
                        if o != 0 {
                            min_tile_off = Some(min_tile_off.map_or(o, |m| m.min(o)));
                        }
                    } else {
                        let t_off = usize::try_from(val_or_off).expect("tile offs");
                        for j in 0..elem_cnt {
                            let o = u64::from(read_u32_le(&bytes, t_off + j * 4));
                            if o != 0 {
                                min_tile_off = Some(min_tile_off.map_or(o, |m| m.min(o)));
                            }
                        }
                    }
                } else if typ == 16 {
                    let t_off = usize::try_from(val_or_off).expect("tile offs64");
                    for j in 0..elem_cnt {
                        let o = read_u64_le(&bytes, t_off + j * 8);
                        if o != 0 {
                            min_tile_off = Some(min_tile_off.map_or(o, |m| m.min(o)));
                        }
                    }
                }
            }
        }

        off = usize::try_from(read_u32_le(&bytes, next_off_pos)).expect("next_ifd");
        ifd_idx += 1;
    }

    assert_eq!(
        found_comp,
        Some(expected_comp_tag),
        "{label}: IFD0 Compression tag"
    );
    assert_eq!(
        found_tw,
        Some(expected_blocksize),
        "{label}: IFD0 TileWidth"
    );
    assert_eq!(
        found_tl,
        Some(expected_blocksize),
        "{label}: IFD0 TileLength"
    );
    assert_eq!(
        found_lerc_params, expected_lerc_params,
        "{label}: IFD0 LercParameters (tag 50674)"
    );
    let min_tile = min_tile_off.unwrap_or_else(|| panic!("{label}: missing TileOffsets"));
    for (idx, end) in ifd_ends.iter().enumerate() {
        assert!(
            *end <= min_tile,
            "{label}: OGC COG 21-026 violation: IFD {idx} ends at {end} after first tile offset {min_tile}"
        );
    }
}

// ============================================================================
// Lightweight JSON parser for comparing `gdalinfo -json` outputs cleanly
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn parse(input: &str) -> Result<Self, String> {
        let bytes = input.as_bytes();
        let mut pos = 0usize;
        let val = parse_json_val(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err(format!("trailing JSON bytes at {pos}"));
        }
        Ok(val)
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?.get(key)
    }
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\n' | b'\r' | b'\t') {
        *pos += 1;
    }
}

fn parse_json_str(b: &[u8], pos: &mut usize) -> Result<String, String> {
    if b.get(*pos) != Some(&b'"') {
        return Err(format!("expected '\"' at {}", *pos));
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let ch = b[*pos];
        *pos += 1;
        match ch {
            b'"' => return Ok(out),
            b'\\' => {
                let esc = *b.get(*pos).ok_or_else(|| "eof in escape".to_string())?;
                *pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(
                            b.get(*pos..*pos + 4)
                                .ok_or_else(|| "short \\u escape".to_string())?,
                        )
                        .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        *pos += 4;
                        if let Some(c) = char::from_u32(code) {
                            out.push(c);
                        }
                    }
                    other => return Err(format!("unknown escape \\{}", other as char)),
                }
            }
            byte => {
                // Decode UTF-8 sequence starting at pos - 1
                let start = *pos - 1;
                let rest = &b[start..];
                let width = match byte {
                    0..=0x7F => 1,
                    0xC0..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    _ => 4,
                };
                let slice = rest
                    .get(..width)
                    .ok_or_else(|| "truncated utf8 in JSON string".to_string())?;
                let s = std::str::from_utf8(slice).map_err(|e| e.to_string())?;
                out.push_str(s);
                *pos = start + width;
            }
        }
    }
    Err("unterminated JSON string".to_string())
}

fn parse_json_val(b: &[u8], pos: &mut usize) -> Result<JsonVal, String> {
    skip_ws(b, pos);
    let ch = *b.get(*pos).ok_or_else(|| "unexpected EOF".to_string())?;
    match ch {
        b'n' if b[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(JsonVal::Null)
        }
        b't' if b[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(JsonVal::Bool(true))
        }
        b'f' if b[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(JsonVal::Bool(false))
        }
        b'"' => Ok(JsonVal::Str(parse_json_str(b, pos)?)),
        b'[' => {
            *pos += 1;
            let mut arr = Vec::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&b']') {
                *pos += 1;
                return Ok(JsonVal::Arr(arr));
            }
            loop {
                arr.push(parse_json_val(b, pos)?);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b']') => {
                        *pos += 1;
                        return Ok(JsonVal::Arr(arr));
                    }
                    _ => return Err(format!("expected ',' or ']' at {}", *pos)),
                }
            }
        }
        b'{' => {
            *pos += 1;
            let mut map = BTreeMap::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&b'}') {
                *pos += 1;
                return Ok(JsonVal::Obj(map));
            }
            loop {
                skip_ws(b, pos);
                let key = parse_json_str(b, pos)?;
                skip_ws(b, pos);
                if b.get(*pos) != Some(&b':') {
                    return Err(format!("expected ':' at {}", *pos));
                }
                *pos += 1;
                let val = parse_json_val(b, pos)?;
                map.insert(key, val);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b'}') => {
                        *pos += 1;
                        return Ok(JsonVal::Obj(map));
                    }
                    _ => return Err(format!("expected ',' or '}}' at {}", *pos)),
                }
            }
        }
        b'-' | b'0'..=b'9' => {
            let start = *pos;
            while *pos < b.len()
                && matches!(b[*pos], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
            {
                *pos += 1;
            }
            let s = std::str::from_utf8(&b[start..*pos]).map_err(|e| e.to_string())?;
            let n: f64 = s
                .parse()
                .map_err(|e| format!("bad JSON number '{s}': {e}"))?;
            Ok(JsonVal::Num(n))
        }
        other => Err(format!(
            "unexpected JSON char '{}' at {}",
            other as char, *pos
        )),
    }
}

fn assert_f64_slice_close(label: &str, a: &[JsonVal], b: &[JsonVal], tol: f64) {
    assert_eq!(a.len(), b.len(), "{label}: array len mismatch");
    for (idx, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
        let fa = va.as_f64().expect("numeric entry");
        let fb = vb.as_f64().expect("numeric entry");
        assert!(
            (fa - fb).abs() <= tol,
            "{label}[{idx}]: {fa} vs {fb} (diff={}, tol={tol})",
            (fa - fb).abs()
        );
    }
}

fn normalize_epsg3857_wkt2(wkt: &str) -> Option<&str> {
    if !wkt.contains("ID[\"EPSG\",3857]") {
        return None;
    }
    wkt.find("    CONVERSION[\"Popular Visualisation Pseudo-Mercator\"")
        .map(|idx| &wkt[idx..])
}

fn assert_gdalinfo_json_parity(label: &str, sys_json: &str, rs_json: &str) {
    let sys = JsonVal::parse(sys_json).expect("valid system gdalinfo JSON");
    let rs = JsonVal::parse(rs_json).expect("valid LD_PRELOAD gdalinfo JSON");

    assert_eq!(sys.get("size"), rs.get("size"), "{label}: raster size");
    let sys_wkt = sys
        .get("coordinateSystem")
        .and_then(|c| c.get("wkt"))
        .and_then(JsonVal::as_str);
    let rs_wkt = rs
        .get("coordinateSystem")
        .and_then(|c| c.get("wkt"))
        .and_then(JsonVal::as_str);
    match (sys_wkt, rs_wkt) {
        (Some(sw), Some(rw)) if sw != rw => {
            // Pure-Rust `libgeotiff.so.5` has zero `libproj.so` linkage, so unlike C `libgeotiff`
            // it does not mutate GDAL's `PJ_CONTEXT*`; for EPSG:3857 GDAL then formats BASEGEOGCRS
            // WGS 84 as `DATUM["World Geodetic System 1984"]` rather than `ENSEMBLE[...]`.
            let (Some(s_conv), Some(r_conv)) =
                (normalize_epsg3857_wkt2(sw), normalize_epsg3857_wkt2(rw))
            else {
                panic!("{label}: coordinateSystem.wkt mismatch:\nSYS: {sw}\nRS: {rw}");
            };
            assert!(
                sw.contains("ID[\"EPSG\",4326]") && rw.contains("ID[\"EPSG\",4326]"),
                "{label}: missing EPSG:4326 base CRS"
            );
            assert!(
                sw.contains("BASEGEOGCRS[\"WGS 84\"") && rw.contains("BASEGEOGCRS[\"WGS 84\""),
                "{label}: missing WGS 84 BASEGEOGCRS"
            );
            assert_eq!(
                s_conv, r_conv,
                "{label}: EPSG:3857 conversion/CS/ID mismatch"
            );
        }
        _ => assert_eq!(sys_wkt, rs_wkt, "{label}: coordinateSystem.wkt mismatch"),
    }
    assert_eq!(
        sys.get("coordinateSystem")
            .and_then(|c| c.get("dataAxisToSRSAxisMapping")),
        rs.get("coordinateSystem")
            .and_then(|c| c.get("dataAxisToSRSAxisMapping")),
        "{label}: dataAxisToSRSAxisMapping mismatch"
    );

    if let (Some(g_sys), Some(g_rs)) = (
        sys.get("geoTransform").and_then(JsonVal::as_arr),
        rs.get("geoTransform").and_then(JsonVal::as_arr),
    ) {
        assert_f64_slice_close(&format!("{label}.geoTransform"), g_sys, g_rs, 1e-11);
    } else {
        assert_eq!(
            sys.get("geoTransform"),
            rs.get("geoTransform"),
            "{label}: geoTransform presence"
        );
    }

    let cc_sys = sys
        .get("cornerCoordinates")
        .and_then(JsonVal::as_obj)
        .expect("system cornerCoordinates");
    let cc_rs = rs
        .get("cornerCoordinates")
        .and_then(JsonVal::as_obj)
        .expect("LD_PRELOAD cornerCoordinates");
    assert_eq!(cc_sys.len(), cc_rs.len(), "{label}: corner keys");
    for (k, va) in cc_sys {
        let vb = cc_rs.get(k).expect("matching corner key");
        assert_f64_slice_close(
            &format!("{label}.cornerCoordinates.{k}"),
            va.as_arr().expect("corner array"),
            vb.as_arr().expect("corner array"),
            1e-9,
        );
    }

    assert_eq!(
        sys.get("metadata"),
        rs.get("metadata"),
        "{label}: metadata mismatch"
    );

    let bands_sys = sys
        .get("bands")
        .and_then(JsonVal::as_arr)
        .expect("system bands");
    let bands_rs = rs
        .get("bands")
        .and_then(JsonVal::as_arr)
        .expect("LD_PRELOAD bands");
    assert_eq!(bands_sys.len(), bands_rs.len(), "{label}: band count");
    for (i, (ba, bb)) in bands_sys.iter().zip(bands_rs.iter()).enumerate() {
        assert_eq!(
            ba.get("checksum"),
            bb.get("checksum"),
            "{label}: band {i} checksum"
        );
        assert_eq!(ba.get("type"), bb.get("type"), "{label}: band {i} type");
        assert_eq!(
            ba.get("noDataValue"),
            bb.get("noDataValue"),
            "{label}: band {i} noDataValue"
        );
        assert_eq!(
            ba.get("overviews"),
            bb.get("overviews"),
            "{label}: band {i} overviews"
        );
    }
}

// ============================================================================
// Direct dlopen C ABI differential harness (staged libgeotiff.so.5 vs system)
// ============================================================================

#[allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
mod c_abi {
    use core::ffi::{CStr, c_char, c_double, c_int, c_short, c_uint, c_ushort, c_void};
    use std::ffi::CString;
    use std::mem::{MaybeUninit, size_of};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use diff_harness::{DynError, DynLibrary};

    use super::SYSTEM_LIBGEOTIFF_CANDIDATES;

    static C_ABI_LOCK: Mutex<()> = Mutex::new(());

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct CGtifDefn {
        pub model: c_short,
        pub pcs: c_short,
        pub gcs: c_short,
        pub uom_length: c_short,
        pub uom_length_in_meters: c_double,
        pub uom_angle: c_short,
        pub uom_angle_in_degrees: c_double,
        pub datum: c_short,
        pub pm: c_short,
        pub pm_long_to_greenwich: c_double,
        pub ellipsoid: c_short,
        pub semi_major: c_double,
        pub semi_minor: c_double,
        pub towgs84_count: c_short,
        pub towgs84: [c_double; 7],
        pub proj_code: c_short,
        pub projection: c_short,
        pub ct_projection: c_short,
        pub n_parms: c_int,
        pub proj_parm: [c_double; 10],
        pub proj_parm_id: [c_int; 10],
        pub map_sys: c_int,
        pub zone: c_int,
        pub defn_set: c_int,
    }

    type FnStCreate = unsafe extern "C" fn() -> *mut c_void;
    type FnStDestroy = unsafe extern "C" fn(*mut c_void);
    type FnStSetKey =
        unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *const c_void) -> c_int;
    type FnStGetKey =
        unsafe extern "C" fn(*mut c_void, c_int, *mut c_int, *mut c_int, *mut *mut c_void) -> c_int;
    type FnStTagType = unsafe extern "C" fn(c_int) -> c_int;

    type FnGtifNewSimpleTags = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type FnGtifFree = unsafe extern "C" fn(*mut c_void);
    type FnGtifFreeMemory = unsafe extern "C" fn(*mut c_void);
    type FnGtifSetVersionNumbers =
        unsafe extern "C" fn(*mut c_void, c_ushort, c_ushort, c_ushort) -> c_int;
    type FnGtifDirectoryInfo = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int);
    type FnGtifWriteKeys = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnGtifKeySet = unsafe extern "C" fn(*mut c_void, c_uint, c_int, c_int, ...) -> c_int;
    type FnGtifKeyInfo = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_int, *mut c_int) -> c_int;
    type FnGtifKeyGetShort =
        unsafe extern "C" fn(*mut c_void, c_uint, *mut u16, c_int, c_int) -> c_int;
    type FnGtifKeyGetAscii = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_char, c_int) -> c_int;
    type FnGtifKeyName = unsafe extern "C" fn(c_uint) -> *const c_char;
    type FnGtifKeyNameEx = unsafe extern "C" fn(*mut c_void, c_uint) -> *const c_char;
    type FnGtifValueNameEx = unsafe extern "C" fn(*mut c_void, c_uint, c_int) -> *const c_char;
    type FnGtifKeyCode = unsafe extern "C" fn(*const c_char) -> c_int;
    type FnGtifPrintCb = unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int;
    type FnGtifPrint = unsafe extern "C" fn(*mut c_void, FnGtifPrintCb, *mut c_void);
    type FnGtifReadCb = unsafe extern "C" fn(*mut c_char, *mut c_void) -> c_int;
    type FnGtifImport = unsafe extern "C" fn(*mut c_void, FnGtifReadCb, *mut c_void) -> c_int;
    type FnGtifGetDefn = unsafe extern "C" fn(*mut c_void, *mut CGtifDefn) -> c_int;
    type FnGtifGetProj4Defn = unsafe extern "C" fn(*const CGtifDefn) -> *mut c_char;
    type FnGtifSetFromProj4 = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
    type FnGtifProj4Coords =
        unsafe extern "C" fn(*const CGtifDefn, c_int, *mut c_double, *mut c_double) -> c_int;
    type FnGtifImagePcs = unsafe extern "C" fn(*mut c_void, *mut c_double, *mut c_double) -> c_int;
    type FnGtifGetPcsInfo = unsafe extern "C" fn(
        c_int,
        *mut *mut c_char,
        *mut c_short,
        *mut c_short,
        *mut c_short,
    ) -> c_int;
    type FnGtifGetGcsInfo = unsafe extern "C" fn(
        c_int,
        *mut *mut c_char,
        *mut c_short,
        *mut c_short,
        *mut c_short,
    ) -> c_int;
    type FnGtifGetUomLengthInfo =
        unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_double) -> c_int;
    type FnXtiffOpen = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
    type FnXtiffClose = unsafe extern "C" fn(*mut c_void);
    type FnGtifNew = unsafe extern "C" fn(*mut c_void) -> *mut c_void;

    pub struct GeoTiffCAbi {
        _guard: MutexGuard<'static, ()>,
        _lib: DynLibrary,
        st_create: FnStCreate,
        st_destroy: FnStDestroy,
        st_set_key: FnStSetKey,
        st_get_key: FnStGetKey,
        st_tag_type: FnStTagType,
        gtif_new_simple_tags: FnGtifNewSimpleTags,
        gtif_free: FnGtifFree,
        gtif_free_memory: FnGtifFreeMemory,
        gtif_set_version_numbers: FnGtifSetVersionNumbers,
        gtif_directory_info: FnGtifDirectoryInfo,
        gtif_write_keys: FnGtifWriteKeys,
        gtif_key_set: FnGtifKeySet,
        gtif_key_info: FnGtifKeyInfo,
        gtif_key_get_short: FnGtifKeyGetShort,
        gtif_key_get_ascii: FnGtifKeyGetAscii,
        gtif_key_name: FnGtifKeyName,
        gtif_key_name_ex: FnGtifKeyNameEx,
        gtif_value_name_ex: FnGtifValueNameEx,
        gtif_key_code: FnGtifKeyCode,
        gtif_print: FnGtifPrint,
        gtif_import: FnGtifImport,
        gtif_get_defn: FnGtifGetDefn,
        gtif_get_proj4_defn: FnGtifGetProj4Defn,
        gtif_set_from_proj4: FnGtifSetFromProj4,
        gtif_proj4_to_latlong: FnGtifProj4Coords,
        gtif_proj4_from_latlong: FnGtifProj4Coords,
        gtif_image_to_pcs: FnGtifImagePcs,
        gtif_pcs_to_image: FnGtifImagePcs,
        gtif_get_pcs_info: FnGtifGetPcsInfo,
        gtif_get_gcs_info: FnGtifGetGcsInfo,
        gtif_get_uom_length_info: FnGtifGetUomLengthInfo,
        xtiff_open: FnXtiffOpen,
        xtiff_close: FnXtiffClose,
        gtif_new: FnGtifNew,
    }

    #[derive(Debug, Clone)]
    pub struct AbiSnapshot {
        pub version: [c_int; 3],
        pub key_count: c_int,
        pub key_info_3072: (c_int, c_int, c_int),
        pub key_info_1026: (c_int, c_int, c_int),
        pub printed: String,
        pub defn: CGtifDefn,
        pub proj4: String,
        pub pcs_pt: (f64, f64),
        pub img_pt: (f64, f64),
        pub lon_lat: (f64, f64),
        pub back_xy: (f64, f64),
    }

    impl GeoTiffCAbi {
        pub fn open_system() -> Result<Self, DynError> {
            Self::open_candidates(SYSTEM_LIBGEOTIFF_CANDIDATES)
        }

        pub fn open(path: &str) -> Self {
            Self::open_candidates(&[path])
                .unwrap_or_else(|e| panic!("failed to dlopen {path}: {e}"))
        }

        pub fn open_candidates(candidates: &[&str]) -> Result<Self, DynError> {
            assert_eq!(size_of::<CGtifDefn>(), 288);
            let guard = C_ABI_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
            let lib = DynLibrary::open_first(candidates)?;
            // SAFETY: All symbol names and signatures match `<geotiff.h>`, `<geo_normalize.h>`,
            // `<geo_simpletags.h>`, and `<xtiffio.h>` in LibGeoTIFF 1.7.4.
            unsafe {
                Ok(Self {
                    st_create: *lib.symbol("ST_Create").unwrap(),
                    st_destroy: *lib.symbol("ST_Destroy").unwrap(),
                    st_set_key: *lib.symbol("ST_SetKey").unwrap(),
                    st_get_key: *lib.symbol("ST_GetKey").unwrap(),
                    st_tag_type: *lib.symbol("ST_TagType").unwrap(),
                    gtif_new_simple_tags: *lib.symbol("GTIFNewSimpleTags").unwrap(),
                    gtif_free: *lib.symbol("GTIFFree").unwrap(),
                    gtif_free_memory: *lib.symbol("GTIFFreeMemory").unwrap(),
                    gtif_set_version_numbers: *lib.symbol("GTIFSetVersionNumbers").unwrap(),
                    gtif_directory_info: *lib.symbol("GTIFDirectoryInfo").unwrap(),
                    gtif_write_keys: *lib.symbol("GTIFWriteKeys").unwrap(),
                    gtif_key_set: *lib.symbol("GTIFKeySet").unwrap(),
                    gtif_key_info: *lib.symbol("GTIFKeyInfo").unwrap(),
                    gtif_key_get_short: *lib.symbol("GTIFKeyGetSHORT").unwrap(),
                    gtif_key_get_ascii: *lib.symbol("GTIFKeyGetASCII").unwrap(),
                    gtif_key_name: *lib.symbol("GTIFKeyName").unwrap(),
                    gtif_key_name_ex: *lib.symbol("GTIFKeyNameEx").unwrap(),
                    gtif_value_name_ex: *lib.symbol("GTIFValueNameEx").unwrap(),
                    gtif_key_code: *lib.symbol("GTIFKeyCode").unwrap(),
                    gtif_print: *lib.symbol("GTIFPrint").unwrap(),
                    gtif_import: *lib.symbol("GTIFImport").unwrap(),
                    gtif_get_defn: *lib.symbol("GTIFGetDefn").unwrap(),
                    gtif_get_proj4_defn: *lib.symbol("GTIFGetProj4Defn").unwrap(),
                    gtif_set_from_proj4: *lib.symbol("GTIFSetFromProj4").unwrap(),
                    gtif_proj4_to_latlong: *lib.symbol("GTIFProj4ToLatLong").unwrap(),
                    gtif_proj4_from_latlong: *lib.symbol("GTIFProj4FromLatLong").unwrap(),
                    gtif_image_to_pcs: *lib.symbol("GTIFImageToPCS").unwrap(),
                    gtif_pcs_to_image: *lib.symbol("GTIFPCSToImage").unwrap(),
                    gtif_get_pcs_info: *lib.symbol("GTIFGetPCSInfo").unwrap(),
                    gtif_get_gcs_info: *lib.symbol("GTIFGetGCSInfo").unwrap(),
                    gtif_get_uom_length_info: *lib.symbol("GTIFGetUOMLengthInfo").unwrap(),
                    xtiff_open: *lib.symbol("XTIFFOpen").unwrap(),
                    xtiff_close: *lib.symbol("XTIFFClose").unwrap(),
                    gtif_new: *lib.symbol("GTIFNew").unwrap(),
                    _guard: guard,
                    _lib: lib,
                })
            }
        }

        fn take_c_str(ptr: *const c_char) -> String {
            assert!(!ptr.is_null());
            // SAFETY: Non-null NUL-terminated string returned from loaded libgeotiff.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }

        fn print_handle(&self, gtif: *mut c_void) -> String {
            // SAFETY: Matches `GTIFPrintMethod` C ABI signature and traps panics before unwinding across FFI.
            unsafe extern "C" fn collect(s: *const c_char, aux: *mut c_void) -> c_int {
                catch_unwind(AssertUnwindSafe(|| {
                    if s.is_null() || aux.is_null() {
                        return 0;
                    }
                    // SAFETY: `s` is NUL-terminated; `aux` points to caller's `String`.
                    let chunk = unsafe { CStr::from_ptr(s) }.to_string_lossy();
                    // SAFETY: `aux` is uniquely borrowed across `GTIFPrint` invocation.
                    let buf = unsafe { &mut *aux.cast::<String>() };
                    buf.push_str(&chunk);
                    1
                }))
                .unwrap_or(0)
            }
            let mut out = String::new();
            let aux = (&raw mut out).cast::<c_void>();
            // SAFETY: `gtif` is a live `GTIF *` handle and `aux` stays valid for `GTIFPrint`.
            unsafe { (self.gtif_print)(gtif, collect, aux) };
            out
        }

        fn import_into_handle(&self, gtif: *mut c_void, text: &str) -> c_int {
            struct Lines<'a> {
                lines: Vec<&'a str>,
                pos: usize,
            }
            // SAFETY: Matches `GTIFReadMethod` C ABI signature and traps panics before unwinding across FFI.
            unsafe extern "C" fn read_line(buf: *mut c_char, aux: *mut c_void) -> c_int {
                catch_unwind(AssertUnwindSafe(|| {
                    if buf.is_null() || aux.is_null() {
                        return 0;
                    }
                    // SAFETY: `aux` points to live `Lines` struct during `GTIFImport`.
                    let st = unsafe { &mut *aux.cast::<Lines<'_>>() };
                    if st.pos >= st.lines.len() {
                        return 0;
                    }
                    let line = st.lines[st.pos].trim();
                    st.pos += 1;
                    let bytes = line.as_bytes();
                    assert!(bytes.len() < 1023);
                    // SAFETY: `libgeotiff` passes a 1024-byte scratch buffer into `GTIFReadMethod`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            buf.cast::<u8>(),
                            bytes.len(),
                        );
                        *buf.add(bytes.len()) = 0;
                    }
                    1
                }))
                .unwrap_or(0)
            }
            let mut st = Lines {
                lines: text.lines().collect(),
                pos: 0,
            };
            let aux = (&raw mut st).cast::<c_void>();
            // SAFETY: `gtif` is valid and `aux` outlives `GTIFImport`.
            unsafe { (self.gtif_import)(gtif, read_line, aux) }
        }

        pub fn exercise_simple_tags_ogc11_and_transform(&self) -> AbiSnapshot {
            // SAFETY: Valid `SimpleTags`, `GTIF *`, C strings, and initialized output pointers.
            unsafe {
                let st = (self.st_create)();
                assert!(!st.is_null());
                let gtif = (self.gtif_new_simple_tags)(st);
                assert!(!gtif.is_null());

                // OGC GeoTIFF 1.1 header (1, 1, 1)
                assert_eq!((self.gtif_set_version_numbers)(gtif, 1, 1, 1), 1);
                assert_eq!((self.gtif_key_set)(gtif, 1024, 2, 1, 1 as c_int), 1); // GTModelTypeGeoKey = Projected
                assert_eq!((self.gtif_key_set)(gtif, 1025, 2, 1, 1 as c_int), 1); // GTRasterTypeGeoKey = Area
                let cit = CString::new("OGC 1.1 UTM 10N").unwrap();
                assert_eq!((self.gtif_key_set)(gtif, 1026, 5, 0, cit.as_ptr()), 1);
                assert_eq!((self.gtif_key_set)(gtif, 3072, 2, 1, 32610 as c_int), 1); // ProjectedCRSGeoKey = 32610
                assert_eq!((self.gtif_key_set)(gtif, 4096, 2, 1, 5703 as c_int), 1); // VerticalGeoKey = NAVD88
                assert_eq!((self.gtif_key_set)(gtif, 5120, 7, 1, 2020.5_f64), 1); // CoordinateEpochGeoKey
                assert_eq!((self.gtif_write_keys)(gtif), 1);

                let scale = [10.0_f64, 10.0, 0.0];
                let tie = [0.0_f64, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0];
                assert_eq!((self.st_set_key)(st, 33550, 3, 2, scale.as_ptr().cast()), 1);
                assert_eq!((self.st_set_key)(st, 33922, 6, 2, tie.as_ptr().cast()), 1);

                // Verify ST_GetKey & ST_TagType
                let (mut cnt, mut stt) = (0, 0);
                let mut ptr = core::ptr::null_mut();
                assert_eq!(
                    (self.st_get_key)(st, 34735, &raw mut cnt, &raw mut stt, &raw mut ptr),
                    1
                );
                assert_eq!(stt, 1);
                assert!(cnt >= 4);
                assert_eq!((self.st_tag_type)(34735), 1);
                assert_eq!((self.st_tag_type)(33550), 2);
                assert_eq!((self.st_tag_type)(34737), 3);

                // KeyInfo + KeyGetSHORT + KeyGetASCII + KeyNameEx / ValueNameEx
                let (mut kcnt, mut ktype) = (0, 0);
                let key_info_rc_3072 =
                    (self.gtif_key_info)(gtif, 3072, &raw mut kcnt, &raw mut ktype);
                let (mut acnt, mut atype) = (0, 0);
                let key_info_rc_1026 =
                    (self.gtif_key_info)(gtif, 1026, &raw mut acnt, &raw mut atype);
                let mut pcs_val = 0_u16;
                assert_eq!(
                    (self.gtif_key_get_short)(gtif, 3072, &raw mut pcs_val, 0, 1),
                    1
                );
                assert_eq!(pcs_val, 32610);
                let mut buf = [0 as c_char; 64];
                assert!((self.gtif_key_get_ascii)(gtif, 1026, buf.as_mut_ptr(), 64) > 0);
                assert_eq!(Self::take_c_str(buf.as_ptr()), "OGC 1.1 UTM 10N");
                assert_eq!(
                    Self::take_c_str((self.gtif_key_name)(2048)),
                    "GeographicTypeGeoKey"
                );
                assert_eq!(
                    Self::take_c_str((self.gtif_key_name_ex)(gtif, 2048)),
                    "GeodeticCRSGeoKey"
                );
                let kname_c = CString::new("GeodeticCRSGeoKey").unwrap();
                assert_eq!((self.gtif_key_code)(kname_c.as_ptr()), 2048);
                let vname_11 = Self::take_c_str((self.gtif_value_name_ex)(gtif, 3072, 32610));
                assert!(
                    vname_11.contains("32610"),
                    "unexpected 1.1 value name: {vname_11}"
                );

                let (mut key_count, mut version) = (0, [0 as c_int; 3]);
                (self.gtif_directory_info)(gtif, version.as_mut_ptr(), &raw mut key_count);
                assert!(version[0] == 1 && key_count >= 1);

                let printed = self.print_handle(gtif);

                let mut raw_defn = MaybeUninit::<CGtifDefn>::zeroed();
                assert_eq!((self.gtif_get_defn)(gtif, raw_defn.as_mut_ptr()), 1);
                let defn = raw_defn.assume_init();

                let p4_ptr = (self.gtif_get_proj4_defn)(&raw const defn);
                let proj4 = if p4_ptr.is_null() {
                    String::new()
                } else {
                    let s = Self::take_c_str(p4_ptr);
                    (self.gtif_free_memory)(p4_ptr.cast());
                    s
                };

                let (mut px, mut py) = (12.0_f64, 34.0_f64);
                assert_eq!((self.gtif_image_to_pcs)(gtif, &raw mut px, &raw mut py), 1);
                let (mut ix, mut iy) = (px, py);
                assert_eq!((self.gtif_pcs_to_image)(gtif, &raw mut ix, &raw mut iy), 1);

                let (mut tx, mut ty) = (px, py);
                assert_eq!(
                    (self.gtif_proj4_to_latlong)(&raw const defn, 1, &raw mut tx, &raw mut ty),
                    1
                );
                let (mut bx, mut by) = (tx, ty);
                assert_eq!(
                    (self.gtif_proj4_from_latlong)(&raw const defn, 1, &raw mut bx, &raw mut by),
                    1
                );

                // Round-trip `GTIFImport` on `gtif2`, then test `GTIFSetFromProj4` on a fresh handle `gtif3`
                let st2 = (self.st_create)();
                assert!(!st2.is_null());
                let gtif2 = (self.gtif_new_simple_tags)(st2);
                assert!(!gtif2.is_null());
                assert_eq!(self.import_into_handle(gtif2, &printed), 1);
                let printed2 = self.print_handle(gtif2);
                assert_eq!(printed, printed2);

                let st3 = (self.st_create)();
                assert!(!st3.is_null());
                let gtif3 = (self.gtif_new_simple_tags)(st3);
                assert!(!gtif3.is_null());
                let p4_in = CString::new("+proj=utm +zone=18 +datum=NAD83 +units=m").unwrap();
                assert_eq!((self.gtif_set_from_proj4)(gtif3, p4_in.as_ptr()), 1);
                let mut d2 = MaybeUninit::<CGtifDefn>::zeroed();
                assert_eq!((self.gtif_get_defn)(gtif3, d2.as_mut_ptr()), 1);
                let d2 = d2.assume_init();
                assert_eq!(d2.gcs, 4269);
                assert_eq!(d2.ct_projection, 1);

                (self.gtif_free)(gtif3);
                (self.st_destroy)(st3);
                (self.gtif_free)(gtif2);
                (self.st_destroy)(st2);
                (self.gtif_free)(gtif);
                (self.st_destroy)(st);

                AbiSnapshot {
                    version,
                    key_count,
                    key_info_3072: (key_info_rc_3072, kcnt, ktype),
                    key_info_1026: (key_info_rc_1026, acnt, atype),
                    printed,
                    defn,
                    proj4,
                    pcs_pt: (px, py),
                    img_pt: (ix, iy),
                    lon_lat: (tx, ty),
                    back_xy: (bx, by),
                }
            }
        }

        pub fn query_epsg_metadata(&self) -> (String, String, f64) {
            // SAFETY: Valid out pointers freed with `GTIFFreeMemory`.
            unsafe {
                let mut pcs_name_p: *mut c_char = core::ptr::null_mut();
                let (mut proj_op, mut uom_len, mut geog_cs) =
                    (0 as c_short, 0 as c_short, 0 as c_short);
                assert_eq!(
                    (self.gtif_get_pcs_info)(
                        32610,
                        &raw mut pcs_name_p,
                        &raw mut proj_op,
                        &raw mut uom_len,
                        &raw mut geog_cs
                    ),
                    1
                );
                let pcs_name = Self::take_c_str(pcs_name_p);
                (self.gtif_free_memory)(pcs_name_p.cast());
                assert_eq!((proj_op, uom_len, geog_cs), (16010, 9001, 4326));

                let mut gcs_name_p: *mut c_char = core::ptr::null_mut();
                let (mut datum, mut pm, mut uom_ang) = (0 as c_short, 0 as c_short, 0 as c_short);
                assert_eq!(
                    (self.gtif_get_gcs_info)(
                        4326,
                        &raw mut gcs_name_p,
                        &raw mut datum,
                        &raw mut pm,
                        &raw mut uom_ang
                    ),
                    1
                );
                let gcs_name = Self::take_c_str(gcs_name_p);
                (self.gtif_free_memory)(gcs_name_p.cast());
                assert_eq!((datum, pm), (6326, 8901));

                let mut uom_name_p: *mut c_char = core::ptr::null_mut();
                let mut to_m = 0.0_f64;
                assert_eq!(
                    (self.gtif_get_uom_length_info)(9003, &raw mut uom_name_p, &raw mut to_m),
                    1
                );
                (self.gtif_free_memory)(uom_name_p.cast());

                (pcs_name, gcs_name, to_m)
            }
        }

        pub fn inspect_tiff_via_xtiff(
            &self,
            path: &std::path::Path,
        ) -> (String, CGtifDefn, (f64, f64)) {
            let cpath = CString::new(path.to_str().expect("utf8 path")).unwrap();
            let cmode = CString::new("r").unwrap();
            // SAFETY: Valid C strings, live XTIFF handle, and initialized output structs.
            unsafe {
                let tif = (self.xtiff_open)(cpath.as_ptr(), cmode.as_ptr());
                assert!(!tif.is_null(), "XTIFFOpen failed on {}", path.display());
                let gtif = (self.gtif_new)(tif);
                assert!(!gtif.is_null());

                let printed = self.print_handle(gtif);
                let mut raw = MaybeUninit::<CGtifDefn>::zeroed();
                assert_eq!((self.gtif_get_defn)(gtif, raw.as_mut_ptr()), 1);
                let defn = raw.assume_init();
                let (mut x, mut y) = (5.0_f64, 7.0_f64);
                assert_eq!((self.gtif_image_to_pcs)(gtif, &raw mut x, &raw mut y), 1);

                (self.gtif_free)(gtif);
                (self.xtiff_close)(tif);
                (printed, defn, (x, y))
            }
        }
    }
}

struct CAbiRunOutput {
    snap: c_abi::AbiSnapshot,
    epsg: (String, String, f64),
    xtiff: (String, c_abi::CGtifDefn, (f64, f64)),
}

fn encode_hex(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.as_bytes() {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn decode_hex(hex: &str) -> Result<String, String> {
    if !hex.len().is_multiple_of(2) {
        return Err(format!("odd hex length: {}", hex.len()));
    }
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().chunks_exact(2) {
        let pair_str = std::str::from_utf8(pair).map_err(|e| e.to_string())?;
        let byte = u8::from_str_radix(pair_str, 16).map_err(|e| e.to_string())?;
        bytes.push(byte);
    }
    String::from_utf8(bytes).map_err(|e| e.to_string())
}

fn encode_f64(v: f64) -> String {
    format!("{:016x}", v.to_bits())
}

fn decode_f64(s: &str) -> Result<f64, String> {
    let bits = u64::from_str_radix(s, 16).map_err(|e| format!("bad f64 hex `{s}`: {e}"))?;
    Ok(f64::from_bits(bits))
}

fn write_int_triple(out: &mut String, prefix: &str, v: (c_int, c_int, c_int)) {
    let _ = writeln!(out, "{prefix}.0={}", v.0);
    let _ = writeln!(out, "{prefix}.1={}", v.1);
    let _ = writeln!(out, "{prefix}.2={}", v.2);
}

fn write_f64_pair(out: &mut String, prefix: &str, v: (f64, f64)) {
    let _ = writeln!(out, "{prefix}.0={}", encode_f64(v.0));
    let _ = writeln!(out, "{prefix}.1={}", encode_f64(v.1));
}

fn write_defn(out: &mut String, prefix: &str, defn: &c_abi::CGtifDefn) {
    let _ = writeln!(out, "{prefix}.model={}", defn.model);
    let _ = writeln!(out, "{prefix}.pcs={}", defn.pcs);
    let _ = writeln!(out, "{prefix}.gcs={}", defn.gcs);
    let _ = writeln!(out, "{prefix}.uom_length={}", defn.uom_length);
    let _ = writeln!(
        out,
        "{prefix}.uom_length_in_meters={}",
        encode_f64(defn.uom_length_in_meters)
    );
    let _ = writeln!(out, "{prefix}.uom_angle={}", defn.uom_angle);
    let _ = writeln!(
        out,
        "{prefix}.uom_angle_in_degrees={}",
        encode_f64(defn.uom_angle_in_degrees)
    );
    let _ = writeln!(out, "{prefix}.datum={}", defn.datum);
    let _ = writeln!(out, "{prefix}.pm={}", defn.pm);
    let _ = writeln!(
        out,
        "{prefix}.pm_long_to_greenwich={}",
        encode_f64(defn.pm_long_to_greenwich)
    );
    let _ = writeln!(out, "{prefix}.ellipsoid={}", defn.ellipsoid);
    let _ = writeln!(out, "{prefix}.semi_major={}", encode_f64(defn.semi_major));
    let _ = writeln!(out, "{prefix}.semi_minor={}", encode_f64(defn.semi_minor));
    let _ = writeln!(out, "{prefix}.towgs84_count={}", defn.towgs84_count);
    for (idx, val) in defn.towgs84.iter().enumerate() {
        let _ = writeln!(out, "{prefix}.towgs84.{idx}={}", encode_f64(*val));
    }
    let _ = writeln!(out, "{prefix}.proj_code={}", defn.proj_code);
    let _ = writeln!(out, "{prefix}.projection={}", defn.projection);
    let _ = writeln!(out, "{prefix}.ct_projection={}", defn.ct_projection);
    let _ = writeln!(out, "{prefix}.n_parms={}", defn.n_parms);
    for (idx, val) in defn.proj_parm.iter().enumerate() {
        let _ = writeln!(out, "{prefix}.proj_parm.{idx}={}", encode_f64(*val));
    }
    for (idx, val) in defn.proj_parm_id.iter().enumerate() {
        let _ = writeln!(out, "{prefix}.proj_parm_id.{idx}={val}");
    }
    let _ = writeln!(out, "{prefix}.map_sys={}", defn.map_sys);
    let _ = writeln!(out, "{prefix}.zone={}", defn.zone);
    let _ = writeln!(out, "{prefix}.defn_set={}", defn.defn_set);
}

fn encode_cabi_run_output(output: &CAbiRunOutput) -> String {
    let mut out = String::from("OK\n");
    for (idx, v) in output.snap.version.iter().enumerate() {
        let _ = writeln!(out, "snap.version.{idx}={v}");
    }
    let _ = writeln!(out, "snap.key_count={}", output.snap.key_count);
    write_int_triple(&mut out, "snap.key_info_3072", output.snap.key_info_3072);
    write_int_triple(&mut out, "snap.key_info_1026", output.snap.key_info_1026);
    let _ = writeln!(out, "snap.printed={}", encode_hex(&output.snap.printed));
    write_defn(&mut out, "snap.defn", &output.snap.defn);
    let _ = writeln!(out, "snap.proj4={}", encode_hex(&output.snap.proj4));
    write_f64_pair(&mut out, "snap.pcs_pt", output.snap.pcs_pt);
    write_f64_pair(&mut out, "snap.img_pt", output.snap.img_pt);
    write_f64_pair(&mut out, "snap.lon_lat", output.snap.lon_lat);
    write_f64_pair(&mut out, "snap.back_xy", output.snap.back_xy);
    let _ = writeln!(out, "epsg.0={}", encode_hex(&output.epsg.0));
    let _ = writeln!(out, "epsg.1={}", encode_hex(&output.epsg.1));
    let _ = writeln!(out, "epsg.2={}", encode_f64(output.epsg.2));
    let _ = writeln!(out, "xtiff.0={}", encode_hex(&output.xtiff.0));
    write_defn(&mut out, "xtiff.defn", &output.xtiff.1);
    write_f64_pair(&mut out, "xtiff.pt", output.xtiff.2);
    out
}

fn get_field<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str, String> {
    map.get(key)
        .map(String::as_str)
        .ok_or_else(|| format!("missing field `{key}`"))
}

fn parse_short(map: &BTreeMap<String, String>, key: &str) -> Result<c_short, String> {
    let raw = get_field(map, key)?;
    raw.parse::<c_short>()
        .map_err(|e| format!("bad c_short `{key}`={raw:?}: {e}"))
}

fn parse_int(map: &BTreeMap<String, String>, key: &str) -> Result<c_int, String> {
    let raw = get_field(map, key)?;
    raw.parse::<c_int>()
        .map_err(|e| format!("bad c_int `{key}`={raw:?}: {e}"))
}

fn parse_f64(map: &BTreeMap<String, String>, key: &str) -> Result<f64, String> {
    let raw = get_field(map, key)?;
    decode_f64(raw).map_err(|e| format!("bad f64 `{key}`: {e}"))
}

fn parse_hex_str(map: &BTreeMap<String, String>, key: &str) -> Result<String, String> {
    let raw = get_field(map, key)?;
    decode_hex(raw).map_err(|e| format!("bad string `{key}`: {e}"))
}

fn parse_int_triple(
    map: &BTreeMap<String, String>,
    prefix: &str,
) -> Result<(c_int, c_int, c_int), String> {
    Ok((
        parse_int(map, &format!("{prefix}.0"))?,
        parse_int(map, &format!("{prefix}.1"))?,
        parse_int(map, &format!("{prefix}.2"))?,
    ))
}

fn parse_f64_pair(map: &BTreeMap<String, String>, prefix: &str) -> Result<(f64, f64), String> {
    Ok((
        parse_f64(map, &format!("{prefix}.0"))?,
        parse_f64(map, &format!("{prefix}.1"))?,
    ))
}

fn parse_f64_array<const N: usize>(
    map: &BTreeMap<String, String>,
    prefix: &str,
) -> Result<[f64; N], String> {
    let mut arr = [0.0_f64; N];
    for (idx, slot) in arr.iter_mut().enumerate() {
        *slot = parse_f64(map, &format!("{prefix}.{idx}"))?;
    }
    Ok(arr)
}

fn parse_int_array<const N: usize>(
    map: &BTreeMap<String, String>,
    prefix: &str,
) -> Result<[c_int; N], String> {
    let mut arr = [0 as c_int; N];
    for (idx, slot) in arr.iter_mut().enumerate() {
        *slot = parse_int(map, &format!("{prefix}.{idx}"))?;
    }
    Ok(arr)
}

fn read_defn(map: &BTreeMap<String, String>, prefix: &str) -> Result<c_abi::CGtifDefn, String> {
    Ok(c_abi::CGtifDefn {
        model: parse_short(map, &format!("{prefix}.model"))?,
        pcs: parse_short(map, &format!("{prefix}.pcs"))?,
        gcs: parse_short(map, &format!("{prefix}.gcs"))?,
        uom_length: parse_short(map, &format!("{prefix}.uom_length"))?,
        uom_length_in_meters: parse_f64(map, &format!("{prefix}.uom_length_in_meters"))?,
        uom_angle: parse_short(map, &format!("{prefix}.uom_angle"))?,
        uom_angle_in_degrees: parse_f64(map, &format!("{prefix}.uom_angle_in_degrees"))?,
        datum: parse_short(map, &format!("{prefix}.datum"))?,
        pm: parse_short(map, &format!("{prefix}.pm"))?,
        pm_long_to_greenwich: parse_f64(map, &format!("{prefix}.pm_long_to_greenwich"))?,
        ellipsoid: parse_short(map, &format!("{prefix}.ellipsoid"))?,
        semi_major: parse_f64(map, &format!("{prefix}.semi_major"))?,
        semi_minor: parse_f64(map, &format!("{prefix}.semi_minor"))?,
        towgs84_count: parse_short(map, &format!("{prefix}.towgs84_count"))?,
        towgs84: parse_f64_array(map, &format!("{prefix}.towgs84"))?,
        proj_code: parse_short(map, &format!("{prefix}.proj_code"))?,
        projection: parse_short(map, &format!("{prefix}.projection"))?,
        ct_projection: parse_short(map, &format!("{prefix}.ct_projection"))?,
        n_parms: parse_int(map, &format!("{prefix}.n_parms"))?,
        proj_parm: parse_f64_array(map, &format!("{prefix}.proj_parm"))?,
        proj_parm_id: parse_int_array(map, &format!("{prefix}.proj_parm_id"))?,
        map_sys: parse_int(map, &format!("{prefix}.map_sys"))?,
        zone: parse_int(map, &format!("{prefix}.zone"))?,
        defn_set: parse_int(map, &format!("{prefix}.defn_set"))?,
    })
}

fn decode_cabi_run_output(encoded: &str) -> Result<Option<CAbiRunOutput>, String> {
    let mut lines = encoded.lines();
    let header = lines
        .next()
        .ok_or_else(|| "empty child output".to_string())?;
    if header == "SKIP" {
        return Ok(None);
    }
    if header != "OK" {
        return Err(format!("unexpected child output header: {header:?}"));
    }

    let mut map = BTreeMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (key, val) = line
            .split_once('=')
            .ok_or_else(|| format!("malformed key=value line: {line:?}"))?;
        map.insert(key.to_owned(), val.to_owned());
    }

    let snap = c_abi::AbiSnapshot {
        version: parse_int_array(&map, "snap.version")?,
        key_count: parse_int(&map, "snap.key_count")?,
        key_info_3072: parse_int_triple(&map, "snap.key_info_3072")?,
        key_info_1026: parse_int_triple(&map, "snap.key_info_1026")?,
        printed: parse_hex_str(&map, "snap.printed")?,
        defn: read_defn(&map, "snap.defn")?,
        proj4: parse_hex_str(&map, "snap.proj4")?,
        pcs_pt: parse_f64_pair(&map, "snap.pcs_pt")?,
        img_pt: parse_f64_pair(&map, "snap.img_pt")?,
        lon_lat: parse_f64_pair(&map, "snap.lon_lat")?,
        back_xy: parse_f64_pair(&map, "snap.back_xy")?,
    };
    let epsg = (
        parse_hex_str(&map, "epsg.0")?,
        parse_hex_str(&map, "epsg.1")?,
        parse_f64(&map, "epsg.2")?,
    );
    let xtiff = (
        parse_hex_str(&map, "xtiff.0")?,
        read_defn(&map, "xtiff.defn")?,
        parse_f64_pair(&map, "xtiff.pt")?,
    );
    Ok(Some(CAbiRunOutput { snap, epsg, xtiff }))
}

fn run_cabi_child(mode: &str) {
    let sample_tif = PathBuf::from(
        env::var_os("DIFF_GEOTIFF_SAMPLE_TIF")
            .expect("DIFF_GEOTIFF_SAMPLE_TIF must be set in child mode"),
    );
    let out_path = PathBuf::from(
        env::var_os("DIFF_GEOTIFF_OUT").expect("DIFF_GEOTIFF_OUT must be set in child mode"),
    );

    let abi = match mode {
        "sys" => {
            let Some(sys) =
                open_system_oracle(c_abi::GeoTiffCAbi::open_system(), "libgeotiff C ABI")
            else {
                fs::write(&out_path, "SKIP\n").expect("write SKIP marker");
                return;
            };
            sys
        }
        "rs" => {
            let Some(prereqs) = require_geotiff_suite_prereqs(&[]) else {
                fs::write(&out_path, "SKIP\n").expect("write SKIP marker");
                return;
            };
            let staged_geotiff_str = prereqs.staged_geotiff.to_str().expect("utf8 path");
            c_abi::GeoTiffCAbi::open(staged_geotiff_str)
        }
        other => panic!("unexpected DIFF_GEOTIFF_CABI_CHILD={other:?}"),
    };

    let output = CAbiRunOutput {
        snap: abi.exercise_simple_tags_ogc11_and_transform(),
        epsg: abi.query_epsg_metadata(),
        xtiff: abi.inspect_tiff_via_xtiff(&sample_tif),
    };
    fs::write(&out_path, encode_cabi_run_output(&output)).expect("write child C ABI output");
}

fn run_cabi_in_child(mode: &str, sample_tif: &Path, out_path: &Path) -> Option<CAbiRunOutput> {
    let exe = env::current_exe().expect("current_exe");
    let mut cmd = Command::new(exe);
    cmd.args([
        "--exact",
        "oracle_and_c_abi_parity_staged_vs_system",
        "--nocapture",
    ])
    .env("DIFF_GEOTIFF_CABI_CHILD", mode)
    .env("DIFF_GEOTIFF_SAMPLE_TIF", sample_tif)
    .env("DIFF_GEOTIFF_OUT", out_path)
    .env_remove("LD_PRELOAD")
    .env_remove("LD_LIBRARY_PATH");

    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn C ABI child ({mode}): {e}"));
    assert!(
        out.status.success(),
        "C ABI child ({mode}) failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let encoded = fs::read_to_string(out_path).unwrap_or_else(|e| {
        panic!(
            "failed to read C ABI child ({mode}) output {}: {e}",
            out_path.display()
        )
    });
    decode_cabi_run_output(&encoded)
        .unwrap_or_else(|e| panic!("invalid C ABI child ({mode}) output: {e}"))
}

#[test]
fn oracle_and_c_abi_parity_staged_vs_system() {
    if let Some(child_mode) = env::var_os("DIFF_GEOTIFF_CABI_CHILD") {
        run_cabi_child(&child_mode.to_string_lossy());
        return;
    }

    let Some(prereqs) = require_geotiff_suite_prereqs(&["gdal_create"]) else {
        return;
    };
    let staged_geotiff_str = prereqs.staged_geotiff.to_str().expect("utf8 path");
    let staged_tiff_str = prereqs.staged_tiff.to_str().expect("utf8 path");

    // 1. `diff_harness::LibGeoTiffOracle` & `LibTiffOracle` direct comparison
    let Some(sys_geo) = open_system_oracle(LibGeoTiffOracle::open_system(), "libgeotiff") else {
        return;
    };
    let rs_geo = LibGeoTiffOracle::open_from_candidates(&[staged_geotiff_str])
        .expect("staged libgeotiff.so.5");

    let reg = BugRegistry::load_from_workspace(&workspace_root()).expect("BUGS.md must load");
    assert!(reg.contains("BUG-GEOTIFF-001"));

    for tag in [33550, 33920, 33922, 34264, 34735, 34736, 34737] {
        assert_eq!(
            rs_geo.tag_name(tag),
            sys_geo.tag_name(tag),
            "GTIFTagName mismatch on tag {tag}"
        );
    }
    for (angle, uom) in [
        (1.0, 9101),
        (45.25, 9102),
        (30.0, 9103),
        (3600.0, 9104),
        (100.0, 9105),
    ] {
        let s = sys_geo.angle_to_dd(angle, uom);
        let r = rs_geo.angle_to_dd(angle, uom);
        assert!(
            (s - r).abs() < 1e-12,
            "GTIFAngleToDD({angle}, {uom}) mismatch: rs={r} vs sys={s}"
        );
    }

    let Some(sys_tiff) = open_system_oracle(LibTiffOracle::open_system(), "libtiff") else {
        return;
    };
    let rs_tiff =
        LibTiffOracle::open_from_candidates(&[staged_tiff_str]).expect("staged libtiff.so.6");
    assert_eq!(rs_tiff.data_width(12), sys_tiff.data_width(12));
    assert_eq!(rs_tiff.bit_rev_table(true), sys_tiff.bit_rev_table(true));

    drop(sys_geo);
    drop(rs_geo);
    drop(sys_tiff);
    drop(rs_tiff);

    // 2. Full GeoTIFF C ABI (`ST_*`, `GTIF*`, `XTIFF*`) staged vs system comparison
    // Run system and staged C ABI sessions in separate child processes so `sys` registering
    // `_XTIFFDefaultDirectory` in process-resident `libtiff.so.6` and `dlclose`-ing before `rs`
    // does not leave a dangling extender callback pointer.
    let tmp = TempDir::new("diff-geotiff-cabi");
    let sample_tif = tmp.path().join("sample_32610.tif");
    let gdal_create = prereqs.tool("gdal_create");
    run_ok(
        gdal_create,
        &[
            "-outsize",
            "16",
            "16",
            "-bands",
            "1",
            "-ot",
            "Byte",
            "-a_srs",
            "EPSG:32610",
            "-a_ullr",
            "500000",
            "4200000",
            "500160",
            "4199840",
            sample_tif.to_str().unwrap(),
        ],
        None,
    );

    let Some(CAbiRunOutput {
        snap: sys_snap,
        epsg: sys_epsg,
        xtiff: sys_xtiff,
    }) = run_cabi_in_child("sys", &sample_tif, &tmp.path().join("cabi_sys.txt"))
    else {
        return;
    };
    let Some(CAbiRunOutput {
        snap: rs_snap,
        epsg: rs_epsg,
        xtiff: rs_xtiff,
    }) = run_cabi_in_child("rs", &sample_tif, &tmp.path().join("cabi_rs.txt"))
    else {
        return;
    };

    assert_eq!(rs_snap.version, sys_snap.version);
    assert_eq!(rs_snap.key_count, sys_snap.key_count);
    assert_eq!(rs_snap.defn.model, sys_snap.defn.model);
    assert_eq!(rs_snap.defn.pcs, sys_snap.defn.pcs);
    assert_eq!(rs_snap.defn.gcs, sys_snap.defn.gcs);
    assert_eq!(rs_snap.defn.datum, sys_snap.defn.datum);
    assert_eq!(rs_snap.defn.ellipsoid, sys_snap.defn.ellipsoid);
    assert_eq!(rs_snap.defn.ct_projection, sys_snap.defn.ct_projection);
    assert_eq!(rs_snap.defn.map_sys, sys_snap.defn.map_sys);
    assert_eq!(rs_snap.defn.zone, sys_snap.defn.zone);
    assert_eq!(rs_snap.proj4, sys_snap.proj4);
    assert!((rs_snap.pcs_pt.0 - sys_snap.pcs_pt.0).abs() < 1e-9);
    assert!((rs_snap.pcs_pt.1 - sys_snap.pcs_pt.1).abs() < 1e-9);
    assert!((rs_snap.img_pt.0 - sys_snap.img_pt.0).abs() < 1e-9);
    assert!((rs_snap.img_pt.1 - sys_snap.img_pt.1).abs() < 1e-9);
    assert!((rs_snap.lon_lat.0 - sys_snap.lon_lat.0).abs() < 1e-7);
    assert!((rs_snap.lon_lat.1 - sys_snap.lon_lat.1).abs() < 1e-7);
    assert!((rs_snap.back_xy.0 - sys_snap.back_xy.0).abs() < 1e-4);
    assert!((rs_snap.back_xy.1 - sys_snap.back_xy.1).abs() < 1e-4);

    assert_eq!(rs_epsg.0, sys_epsg.0);
    assert_eq!(rs_epsg.1, sys_epsg.1);
    assert!((rs_epsg.2 - sys_epsg.2).abs() < 1e-12);

    assert_eq!(rs_xtiff.0, sys_xtiff.0);
    assert_eq!(rs_xtiff.1.pcs, sys_xtiff.1.pcs);
    assert!((rs_xtiff.2.0 - sys_xtiff.2.0).abs() < 1e-9);
    assert!((rs_xtiff.2.1 - sys_xtiff.2.1).abs() < 1e-9);

    // Optional upstream `geotiff-bin` CLI oracle checks if installed on the host.
    if let Some(listgeo_bin) = find_tool("listgeo") {
        let sys_out = run_ok(&listgeo_bin, &[sample_tif.to_str().unwrap()], None);
        let rs_out = run_ok(
            &listgeo_bin,
            &[sample_tif.to_str().unwrap()],
            Some(&prereqs.ld_preload),
        );
        assert_eq!(rs_out, sys_out, "listgeo joint LD_PRELOAD parity");
    }

    let mut abi_mismatches = Vec::new();
    if rs_snap.key_info_3072 != sys_snap.key_info_3072 {
        abi_mismatches.push(format!(
            "GTIFKeyInfo(3072): staged {:?} vs system {:?}",
            rs_snap.key_info_3072, sys_snap.key_info_3072
        ));
    }
    if rs_snap.key_info_1026 != sys_snap.key_info_1026 {
        abi_mismatches.push(format!(
            "GTIFKeyInfo(1026): staged {:?} vs system {:?}",
            rs_snap.key_info_1026, sys_snap.key_info_1026
        ));
    }
    if rs_snap.printed != sys_snap.printed {
        abi_mismatches.push(format!(
            "GTIFPrint OGC 1.1 mismatch:\n--- staged ---\n{}\n--- system ---\n{}",
            rs_snap.printed, sys_snap.printed
        ));
    }
    assert!(
        abi_mismatches.is_empty(),
        "C ABI divergences detected between staged and system libgeotiff.so.5:\n{}",
        abi_mismatches.join("\n")
    );
}

#[test]
fn joint_ld_preload_gdalinfo_crs_and_georef_parity() {
    let Some(prereqs) = require_geotiff_suite_prereqs(&["gdal_create", "gdalinfo", "gdaladdo"])
    else {
        return;
    };
    let lp = prereqs.ld_preload.clone();
    let gdal_create = prereqs.tool("gdal_create");
    let gdalinfo = prereqs.tool("gdalinfo");
    let gdaladdo = prereqs.tool("gdaladdo");
    let tmp = TempDir::new("diff-gdalinfo-ldpreload");

    // Verify dynamic linker resolves BOTH preloaded SONAME libraries from `target/release/soname/`
    let probe_tif = tmp.path().join("probe_32610.tif");
    run_ok(
        gdal_create,
        &[
            "-outsize",
            "32",
            "32",
            "-bands",
            "1",
            "-ot",
            "Byte",
            "-burn",
            "42",
            "-a_srs",
            "EPSG:32610",
            "-a_ullr",
            "500000",
            "4200000",
            "500320",
            "4199680",
            probe_tif.to_str().unwrap(),
        ],
        None,
    );
    let mut ld_cmd = Command::new(gdalinfo);
    ld_cmd
        .arg(probe_tif.to_str().unwrap())
        .env("LD_PRELOAD", &lp)
        .env("LD_DEBUG", "libs");
    if env::var_os("PROJ_DATA").is_none() && Path::new("/usr/share/proj").is_dir() {
        ld_cmd.env("PROJ_DATA", "/usr/share/proj");
    }
    let ld_out = ld_cmd.output().expect("LD_DEBUG=libs gdalinfo");
    assert!(ld_out.status.success());
    let ld_stderr = String::from_utf8_lossy(&ld_out.stderr);
    assert!(
        ld_stderr.contains(&prereqs.staged_geotiff.display().to_string()),
        "LD_PRELOAD did not load staged libgeotiff.so.5:\n{ld_stderr}"
    );
    assert!(
        ld_stderr.contains(&prereqs.staged_tiff.display().to_string()),
        "LD_PRELOAD did not load staged libtiff.so.6:\n{ld_stderr}"
    );

    // 1. CRS & PixelIsArea vs PixelIsPoint matrix via gdal_create
    let crs_cases = [
        (
            "epsg32610_area",
            "EPSG:32610",
            "500000",
            "4200000",
            "500320",
            "4199680",
            "Area",
        ),
        (
            "epsg32610_point",
            "EPSG:32610",
            "500000",
            "4200000",
            "500320",
            "4199680",
            "Point",
        ),
        (
            "epsg4326_area",
            "EPSG:4326",
            "-122.5",
            "38.0",
            "-122.0",
            "37.5",
            "Area",
        ),
        (
            "epsg4326_point",
            "EPSG:4326",
            "-122.5",
            "38.0",
            "-122.0",
            "37.5",
            "Point",
        ),
        (
            "epsg3857",
            "EPSG:3857",
            "-13636000",
            "4550000",
            "-13604000",
            "4518000",
            "Area",
        ),
        (
            "epsg26918",
            "EPSG:26918",
            "580000",
            "4510000",
            "583200",
            "4506800",
            "Area",
        ),
        (
            "epsg4978_geocentric",
            "EPSG:4978",
            "0",
            "10",
            "10",
            "0",
            "Area",
        ),
        (
            "epsg4979_3d",
            "EPSG:4979",
            "-122.5",
            "38.0",
            "-122.0",
            "37.5",
            "Area",
        ),
        (
            "compound_4326_5773",
            "EPSG:4326+5773",
            "-122.5",
            "38.0",
            "-122.0",
            "37.5",
            "Area",
        ),
        (
            "compound_32610_5703",
            "EPSG:32610+5703",
            "500000",
            "4200000",
            "500320",
            "4199680",
            "Area",
        ),
    ];

    for (name, srs, ulx, uly, lrx, lry, area_or_point) in crs_cases {
        let tif = tmp.path().join(format!("{name}.tif"));
        let area_meta = format!("AREA_OR_POINT={area_or_point}");
        run_ok(
            gdal_create,
            &[
                "-outsize",
                "32",
                "32",
                "-bands",
                "1",
                "-ot",
                "Float32",
                "-burn",
                "123.5",
                "-a_srs",
                srs,
                "-a_ullr",
                ulx,
                uly,
                lrx,
                lry,
                "-mo",
                &area_meta,
                tif.to_str().unwrap(),
            ],
            None,
        );
        let sys_json = run_ok(
            gdalinfo,
            &["-json", "-checksum", tif.to_str().unwrap()],
            None,
        );
        let rs_json = run_ok(
            gdalinfo,
            &["-json", "-checksum", tif.to_str().unwrap()],
            Some(&lp),
        );
        assert_gdalinfo_json_parity(name, &sys_json, &rs_json);
        if name == "epsg4978_geocentric" {
            let raw = fs::read(&tif).expect("read epsg4978 tif");
            assert_eq!(
                read_ifd0_geokey_short(&raw, 1024),
                Some(3),
                "EPSG:4978 must encode GTModelTypeGeoKey = 3 (ModelTypeGeocentric)"
            );
            assert!(
                rs_json.contains("CS[Cartesian,3]") && rs_json.contains("geocentricX"),
                "EPSG:4978 WKT missing Cartesian 3D geocentric CS:\n{rs_json}"
            );
        }
    }

    // 2. Rotated/sheared ModelTransformationTag (34264) GeoTIFF
    let angle = 0.25_f64;
    let scale = 10.0_f64;
    let cos_a = angle.cos() * scale;
    let sin_a = angle.sin() * scale;
    let matrix = [
        cos_a,
        -sin_a,
        0.0,
        550_000.0, //
        -sin_a,
        -cos_a,
        0.0,
        4_180_000.0, //
        0.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        0.0,
        1.0,
    ];
    let mut matrix_ifd = base_gray_ifd(16, 16);
    matrix_ifd.push((34264, TiffTagData::Double(matrix.to_vec())));
    matrix_ifd.push((
        34735,
        TiffTagData::Short(vec![
            1, 1, 1, 3, // GeoTIFF 1.1, 3 keys
            1024, 0, 1, 1, // Projected
            1025, 0, 1, 1, // PixelIsArea
            3072, 0, 1, 32610, // WGS 84 / UTM zone 10N
        ]),
    ));
    let pixels_16x16: Vec<u8> = (0..256).map(|i| u8::try_from(i % 251).unwrap()).collect();
    let matrix_tif = tmp.path().join("model_transformation_rotated.tif");
    fs::write(
        &matrix_tif,
        build_classic_tiff_multi_ifd(&[matrix_ifd], std::slice::from_ref(&pixels_16x16)),
    )
    .expect("write rotated matrix GeoTIFF");

    let sys_mat = run_ok(
        gdalinfo,
        &["-json", "-checksum", matrix_tif.to_str().unwrap()],
        None,
    );
    let rs_mat = run_ok(
        gdalinfo,
        &["-json", "-checksum", matrix_tif.to_str().unwrap()],
        Some(&lp),
    );
    assert_gdalinfo_json_parity("model_transformation_rotated", &sys_mat, &rs_mat);

    // 3. Multi-IFD GeoTIFF (IFD 0 = EPSG:32610, IFD 1 = EPSG:4326) + XTIFF custom tags
    let mut ifd0 = base_gray_ifd(16, 16);
    ifd0.push((33550, TiffTagData::Double(vec![10.0, 10.0, 0.0])));
    ifd0.push((
        33922,
        TiffTagData::Double(vec![0.0, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0]),
    ));
    ifd0.push((
        33920,
        TiffTagData::Double(vec![
            1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]),
    ));
    ifd0.push((34263, TiffTagData::Long(vec![0]))); // JPL_CARTO_IFD custom XTIFF tag
    ifd0.push((
        42112,
        TiffTagData::Ascii(
            b"<GDALMetadata><Item name=\"AUTHOR\">libtiff-rs</Item></GDALMetadata>\0".to_vec(),
        ),
    ));
    ifd0.push((42113, TiffTagData::Ascii(b"255\0".to_vec()))); // GDAL_NODATA
    ifd0.push((
        34735,
        TiffTagData::Short(vec![
            1, 1, 0, 4, // GeoTIFF 1.0, 4 keys
            1024, 0, 1, 1, // Projected
            1025, 0, 1, 1, // Area
            1026, 34737, 13, 0, // GTCitation
            3072, 0, 1, 32610,
        ]),
    ));
    ifd0.push((34737, TiffTagData::Ascii(b"MultiIFD_IFD0|\0".to_vec())));

    let mut ifd1 = base_gray_ifd(8, 8);
    ifd1.push((33550, TiffTagData::Double(vec![0.01, 0.01, 0.0])));
    ifd1.push((
        33922,
        TiffTagData::Double(vec![0.0, 0.0, 0.0, -122.0, 38.0, 0.0]),
    ));
    ifd1.push((
        34735,
        TiffTagData::Short(vec![
            1, 1, 1, 3, // OGC 1.1, 3 keys
            1024, 0, 1, 2, // Geographic
            1025, 0, 1, 2, // PixelIsPoint
            2048, 0, 1, 4326,
        ]),
    ));
    let pixels_8x8 = vec![77u8; 64];
    let multi_tif = tmp.path().join("multi_ifd_xtiff.tif");
    fs::write(
        &multi_tif,
        build_classic_tiff_multi_ifd(&[ifd0, ifd1], &[pixels_16x16, pixels_8x8]),
    )
    .expect("write multi-IFD GeoTIFF");

    for dir_spec in [
        multi_tif.to_str().unwrap().to_string(),
        format!("GTIFF_DIR:1:{}", multi_tif.display()),
        format!("GTIFF_DIR:2:{}", multi_tif.display()),
    ] {
        let sys_sub = run_ok(gdalinfo, &["-json", "-checksum", &dir_spec], None);
        let rs_sub = run_ok(gdalinfo, &["-json", "-checksum", &dir_spec], Some(&lp));
        assert_gdalinfo_json_parity(&dir_spec, &sys_sub, &rs_sub);
    }

    // Also add explicit GDAL overviews via gdaladdo and verify parity
    run_ok(
        gdaladdo,
        &["-r", "nearest", probe_tif.to_str().unwrap(), "2", "4"],
        Some(&lp),
    );
    let sys_ov = run_ok(
        gdalinfo,
        &["-json", "-checksum", probe_tif.to_str().unwrap()],
        None,
    );
    let rs_ov = run_ok(
        gdalinfo,
        &["-json", "-checksum", probe_tif.to_str().unwrap()],
        Some(&lp),
    );
    assert_gdalinfo_json_parity("gdaladdo_overviews", &sys_ov, &rs_ov);
}

#[test]
fn joint_ld_preload_cog_gdalwarp_worldfile_and_python_parity() {
    let Some(prereqs) =
        require_geotiff_suite_prereqs(&["gdal_create", "gdalinfo", "gdal_translate", "gdalwarp"])
    else {
        return;
    };
    let lp = prereqs.ld_preload.clone();
    let gdal_create = prereqs.tool("gdal_create");
    let gdalinfo = prereqs.tool("gdalinfo");
    let gdal_translate = prereqs.tool("gdal_translate");
    let gdalwarp = prereqs.tool("gdalwarp");
    let tmp = TempDir::new("diff-gdalwarp-cog");

    // Create deterministic gradient GeoTIFF inputs for COG + gdalwarp tests
    let src_32610 = tmp.path().join("src_32610.tif");
    let mut py_src = vec![0u8; 64 * 64];
    for r in 0..64usize {
        for c in 0..64usize {
            py_src[r * 64 + c] = u8::try_from((r * 3 + c * 5) % 256).unwrap();
        }
    }
    let mut src_ifd = base_gray_ifd(64, 64);
    src_ifd.push((33550, TiffTagData::Double(vec![30.0, 30.0, 0.0])));
    src_ifd.push((
        33922,
        TiffTagData::Double(vec![0.0, 0.0, 0.0, 540_000.0, 4_190_000.0, 0.0]),
    ));
    src_ifd.push((
        34735,
        TiffTagData::Short(vec![
            1, 1, 1, 3, // OGC 1.1
            1024, 0, 1, 1, // Projected
            1025, 0, 1, 1, // PixelIsArea
            3072, 0, 1, 32610,
        ]),
    ));
    fs::write(
        &src_32610,
        build_classic_tiff_multi_ifd(&[src_ifd], std::slice::from_ref(&py_src)),
    )
    .expect("write src_32610");

    let cog_rgb_src = tmp.path().join("src_rgb_256.tif");
    write_rgb_32610_raster(&cog_rgb_src, 256, 256);

    // 1. `gdal_translate -of COG` across NONE, DEFLATE, LZW, and ZSTD
    //    with OGC COG 21-026 `BLOCKSIZE=128` binary IFD-before-tile-offset layout verification.
    let cog_cases: &[(&str, u16, &[&str])] = &[
        ("NONE", 1, &["-co", "COMPRESS=NONE", "-co", "BLOCKSIZE=128"]),
        (
            "DEFLATE",
            8,
            &["-co", "COMPRESS=DEFLATE", "-co", "BLOCKSIZE=128"],
        ),
        ("LZW", 5, &["-co", "COMPRESS=LZW", "-co", "BLOCKSIZE=128"]),
        (
            "ZSTD",
            50000,
            &["-co", "COMPRESS=ZSTD", "-co", "BLOCKSIZE=128"],
        ),
    ];
    for &(comp, comp_tag, extra_args) in cog_cases {
        let sys_cog = tmp.path().join(format!("sys_{comp}.cog.tif"));
        let rs_cog = tmp.path().join(format!("rs_{comp}.cog.tif"));

        let mut sys_args = vec!["-of", "COG"];
        sys_args.extend_from_slice(extra_args);
        sys_args.push(cog_rgb_src.to_str().unwrap());
        sys_args.push(sys_cog.to_str().unwrap());
        run_ok(gdal_translate, &sys_args, None);

        let mut rs_args = vec!["-of", "COG"];
        rs_args.extend_from_slice(extra_args);
        rs_args.push(cog_rgb_src.to_str().unwrap());
        rs_args.push(rs_cog.to_str().unwrap());
        run_ok(gdal_translate, &rs_args, Some(&lp));

        let sys_info = run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_cog.to_str().unwrap()],
            None,
        );
        let rs_info = run_ok(
            gdalinfo,
            &["-json", "-checksum", rs_cog.to_str().unwrap()],
            Some(&lp),
        );
        assert_gdalinfo_json_parity(&format!("COG_{comp}"), &sys_info, &rs_info);
        assert_ogc_cog_21_026_layout(&format!("COG_{comp}_sys"), &sys_cog, 128, comp_tag, None);
        assert_ogc_cog_21_026_layout(&format!("COG_{comp}_rs"), &rs_cog, 128, comp_tag, None);
    }

    // 2. `gdalwarp` reprojection pipeline across EPSG:32610, 4326, 3857, 26918, Compound CRS,
    //    PixelIsPoint, and rotated ModelTransformationTag
    let sys_4326 = tmp.path().join("sys_4326.tif");
    let rs_4326 = tmp.path().join("rs_4326.tif");
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:4326",
            "-r",
            "bilinear",
            src_32610.to_str().unwrap(),
            sys_4326.to_str().unwrap(),
        ],
        None,
    );
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:4326",
            "-r",
            "bilinear",
            src_32610.to_str().unwrap(),
            rs_4326.to_str().unwrap(),
        ],
        Some(&lp),
    );
    assert_gdalinfo_json_parity(
        "warp_32610_to_4326",
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_4326.to_str().unwrap()],
            None,
        ),
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", rs_4326.to_str().unwrap()],
            Some(&lp),
        ),
    );

    let sys_3857 = tmp.path().join("sys_3857.tif");
    let rs_3857 = tmp.path().join("rs_3857.tif");
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:3857",
            sys_4326.to_str().unwrap(),
            sys_3857.to_str().unwrap(),
        ],
        None,
    );
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:3857",
            rs_4326.to_str().unwrap(),
            rs_3857.to_str().unwrap(),
        ],
        Some(&lp),
    );
    assert_gdalinfo_json_parity(
        "warp_4326_to_3857",
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_3857.to_str().unwrap()],
            None,
        ),
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", rs_3857.to_str().unwrap()],
            Some(&lp),
        ),
    );

    // East-coast EPSG:26918 -> EPSG:32610 & Compound CRS EPSG:4326+5773 -> EPSG:26918+5703
    let src_26918 = tmp.path().join("src_26918.tif");
    run_ok(
        gdal_create,
        &[
            "-outsize",
            "32",
            "32",
            "-bands",
            "1",
            "-ot",
            "Byte",
            "-burn",
            "99",
            "-a_srs",
            "EPSG:26918",
            "-a_ullr",
            "580000",
            "4510000",
            "580960",
            "4509040",
            src_26918.to_str().unwrap(),
        ],
        None,
    );
    let sys_26918_4326 = tmp.path().join("sys_26918_4326.tif");
    let rs_26918_4326 = tmp.path().join("rs_26918_4326.tif");
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:4326",
            src_26918.to_str().unwrap(),
            sys_26918_4326.to_str().unwrap(),
        ],
        None,
    );
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:4326",
            src_26918.to_str().unwrap(),
            rs_26918_4326.to_str().unwrap(),
        ],
        Some(&lp),
    );
    assert_gdalinfo_json_parity(
        "warp_26918_to_4326",
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_26918_4326.to_str().unwrap()],
            None,
        ),
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", rs_26918_4326.to_str().unwrap()],
            Some(&lp),
        ),
    );

    let comp_src = tmp.path().join("comp_4326_5773.tif");
    run_ok(
        gdal_create,
        &[
            "-outsize",
            "24",
            "24",
            "-bands",
            "1",
            "-ot",
            "Float32",
            "-burn",
            "150.25",
            "-a_srs",
            "EPSG:4326+5773",
            "-a_ullr",
            "-74.05",
            "40.75",
            "-73.95",
            "40.65",
            comp_src.to_str().unwrap(),
        ],
        None,
    );
    let sys_comp_warp = tmp.path().join("sys_comp_warp.tif");
    let rs_comp_warp = tmp.path().join("rs_comp_warp.tif");
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:26918+5703",
            comp_src.to_str().unwrap(),
            sys_comp_warp.to_str().unwrap(),
        ],
        None,
    );
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:26918+5703",
            comp_src.to_str().unwrap(),
            rs_comp_warp.to_str().unwrap(),
        ],
        Some(&lp),
    );
    assert_gdalinfo_json_parity(
        "warp_compound_26918_5703",
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_comp_warp.to_str().unwrap()],
            None,
        ),
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", rs_comp_warp.to_str().unwrap()],
            Some(&lp),
        ),
    );

    // PixelIsPoint warp + rotated ModelTransformationTag warp
    let point_src = tmp.path().join("point_32610.tif");
    run_ok(
        gdal_create,
        &[
            "-outsize",
            "20",
            "20",
            "-bands",
            "1",
            "-ot",
            "Byte",
            "-burn",
            "55",
            "-a_srs",
            "EPSG:32610",
            "-a_ullr",
            "500000",
            "4200000",
            "500200",
            "4199800",
            "-mo",
            "AREA_OR_POINT=Point",
            point_src.to_str().unwrap(),
        ],
        None,
    );
    let sys_pt_warp = tmp.path().join("sys_pt_4326.tif");
    let rs_pt_warp = tmp.path().join("rs_pt_4326.tif");
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:4326",
            point_src.to_str().unwrap(),
            sys_pt_warp.to_str().unwrap(),
        ],
        None,
    );
    run_ok(
        gdalwarp,
        &[
            "-t_srs",
            "EPSG:4326",
            point_src.to_str().unwrap(),
            rs_pt_warp.to_str().unwrap(),
        ],
        Some(&lp),
    );
    assert_gdalinfo_json_parity(
        "warp_pixel_is_point_to_4326",
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_pt_warp.to_str().unwrap()],
            None,
        ),
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", rs_pt_warp.to_str().unwrap()],
            Some(&lp),
        ),
    );

    // 3. `.tfw` worldfile embedding (`applygeo` / `gdal_translate -a_srs`) parity
    let plain_tif = tmp.path().join("plain.tif");
    let plain_tfw = tmp.path().join("plain.tfw");
    fs::write(
        &plain_tif,
        build_classic_tiff_multi_ifd(&[base_gray_ifd(16, 16)], &[vec![17u8; 256]]),
    )
    .expect("write plain tif");
    fs::write(&plain_tfw, "10.0\n0.0\n0.0\n-10.0\n500005.0\n4199995.0\n").expect("write tfw");
    let sys_wf_tif = tmp.path().join("sys_wf.tif");
    let rs_wf_tif = tmp.path().join("rs_wf.tif");
    run_ok(
        gdal_translate,
        &[
            "-a_srs",
            "EPSG:32610",
            plain_tif.to_str().unwrap(),
            sys_wf_tif.to_str().unwrap(),
        ],
        None,
    );
    run_ok(
        gdal_translate,
        &[
            "-a_srs",
            "EPSG:32610",
            plain_tif.to_str().unwrap(),
            rs_wf_tif.to_str().unwrap(),
        ],
        Some(&lp),
    );
    assert_gdalinfo_json_parity(
        "tfw_worldfile_embed",
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_wf_tif.to_str().unwrap()],
            None,
        ),
        &run_ok(
            gdalinfo,
            &["-json", "-checksum", rs_wf_tif.to_str().unwrap()],
            Some(&lp),
        ),
    );

    // 4. Python `osgeo.gdal` drop-in check under joint LD_PRELOAD (if installed)
    if let Some(py_bin) = find_tool("python3") {
        let py_check = run_cmd(&py_bin, &["-c", "import osgeo.gdal"], None);
        if py_check.status.success() {
            let py_script = format!(
                "import json; from osgeo import gdal, osr; gdal.UseExceptions(); \
                 ds = gdal.Open({:?}); \
                 out = {{'gt': list(ds.GetGeoTransform()), 'wkt': ds.GetProjection(), 'size': [ds.RasterXSize, ds.RasterYSize], 'cs': ds.GetRasterBand(1).Checksum()}}; \
                 print(json.dumps(out))",
                src_32610.to_str().unwrap()
            );
            let sys_py = run_ok(&py_bin, &["-c", &py_script], None);
            let rs_py = run_ok(&py_bin, &["-c", &py_script], Some(&lp));
            assert_eq!(rs_py, sys_py, "Python osgeo.gdal parity mismatch");
        }
    }
}

#[test]
fn joint_ld_preload_cog_lerc_and_webp_codecs_parity() {
    let Some(prereqs) = require_geotiff_suite_prereqs(&["gdalinfo", "gdal_translate"]) else {
        return;
    };
    let lp = prereqs.ld_preload.clone();
    let gdalinfo = prereqs.tool("gdalinfo");
    let gdal_translate = prereqs.tool("gdal_translate");
    let tmp = TempDir::new("diff-cog-lerc-webp");

    let src_rgb = tmp.path().join("src_lerc_256.tif");
    write_rgb_32610_raster(&src_rgb, 256, 256);

    // 1. LERC, LERC_DEFLATE, and LERC_ZSTD (`LERC_VERSION` / `LERC_ADD_COMPRESSION`, S2-T14-CONF-W3C-001)
    for (comp, expected_add_comp) in [
        ("LERC", 0_u32),
        ("LERC_DEFLATE", 1_u32),
        ("LERC_ZSTD", 2_u32),
    ] {
        // OGC COG (`-of COG -co BLOCKSIZE=128`) verifying `LERC_VERSION` & `LERC_ADD_COMPRESSION`
        let sys_cog = tmp.path().join(format!("sys_{comp}.cog.tif"));
        let rs_cog = tmp.path().join(format!("rs_{comp}.cog.tif"));
        let comp_co = format!("COMPRESS={comp}");

        run_ok(
            gdal_translate,
            &[
                "-of",
                "COG",
                "-co",
                &comp_co,
                "-co",
                "BLOCKSIZE=128",
                src_rgb.to_str().unwrap(),
                sys_cog.to_str().unwrap(),
            ],
            None,
        );
        run_ok_no_stderr_warning(
            gdal_translate,
            &[
                "-of",
                "COG",
                "-co",
                &comp_co,
                "-co",
                "BLOCKSIZE=128",
                src_rgb.to_str().unwrap(),
                rs_cog.to_str().unwrap(),
            ],
            Some(&lp),
            "Unknown Lerc version",
        );

        let sys_info = run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_cog.to_str().unwrap()],
            None,
        );
        let rs_info = run_ok_no_stderr_warning(
            gdalinfo,
            &["-json", "-checksum", rs_cog.to_str().unwrap()],
            Some(&lp),
            "Unknown Lerc version",
        );
        assert_gdalinfo_json_parity(&format!("COG_{comp}"), &sys_info, &rs_info);

        let rs_parsed = JsonVal::parse(&rs_info).expect("valid COG gdalinfo JSON");
        let img_struct = rs_parsed
            .get("metadata")
            .and_then(|m| m.get("IMAGE_STRUCTURE"))
            .expect("IMAGE_STRUCTURE metadata");
        assert_eq!(
            img_struct.get("COMPRESSION").and_then(JsonVal::as_str),
            Some(comp),
            "COG_{comp}: IMAGE_STRUCTURE.COMPRESSION mismatch"
        );
        assert_eq!(
            img_struct.get("LERC_VERSION").and_then(JsonVal::as_str),
            Some("2.4"),
            "COG_{comp}: IMAGE_STRUCTURE.LERC_VERSION mismatch"
        );
        assert_ogc_cog_21_026_layout(
            &format!("COG_{comp}"),
            &rs_cog,
            128,
            34887,
            Some([4, expected_add_comp]),
        );

        // Also verify GTiff tiled output for LERC / LERC_DEFLATE / LERC_ZSTD
        let sys_gtiff = tmp.path().join(format!("sys_{comp}.gtiff.tif"));
        let rs_gtiff = tmp.path().join(format!("rs_{comp}.gtiff.tif"));
        run_ok(
            gdal_translate,
            &[
                "-of",
                "GTiff",
                "-co",
                &comp_co,
                "-co",
                "TILED=YES",
                src_rgb.to_str().unwrap(),
                sys_gtiff.to_str().unwrap(),
            ],
            None,
        );
        run_ok_no_stderr_warning(
            gdal_translate,
            &[
                "-of",
                "GTiff",
                "-co",
                &comp_co,
                "-co",
                "TILED=YES",
                src_rgb.to_str().unwrap(),
                rs_gtiff.to_str().unwrap(),
            ],
            Some(&lp),
            "Unknown Lerc version",
        );
        let sys_ginfo = run_ok(
            gdalinfo,
            &["-json", "-checksum", sys_gtiff.to_str().unwrap()],
            None,
        );
        let rs_ginfo = run_ok_no_stderr_warning(
            gdalinfo,
            &["-json", "-checksum", rs_gtiff.to_str().unwrap()],
            Some(&lp),
            "Unknown Lerc version",
        );
        assert_gdalinfo_json_parity(&format!("GTiff_{comp}"), &sys_ginfo, &rs_ginfo);
    }

    // 2. Lossless WEBP COG (`WEBP_LOSSLESS` / `WEBP_LEVEL` TIFFGetField parity, S2-T14-CONF-W3C-001).
    // Pass `OVERVIEW_QUALITY=100` so overview IFD 1 also uses lossless VP8L rather than lossy Q=75 VP8.
    let sys_webp = tmp.path().join("sys_WEBP.cog.tif");
    let rs_webp = tmp.path().join("rs_WEBP.cog.tif");
    let webp_args = [
        "-of",
        "COG",
        "-co",
        "COMPRESS=WEBP",
        "-co",
        "QUALITY=100",
        "-co",
        "OVERVIEW_QUALITY=100",
        "-co",
        "BLOCKSIZE=128",
    ];
    let src_arg = src_rgb.to_str().unwrap();
    let mut sys_webp_cmd: Vec<&str> = webp_args.to_vec();
    sys_webp_cmd.extend_from_slice(&[src_arg, sys_webp.to_str().unwrap()]);
    run_ok(gdal_translate, &sys_webp_cmd, None);

    let mut rs_webp_cmd: Vec<&str> = webp_args.to_vec();
    rs_webp_cmd.extend_from_slice(&[src_arg, rs_webp.to_str().unwrap()]);
    run_ok(gdal_translate, &rs_webp_cmd, Some(&lp));
    let sys_webp_info = run_ok(
        gdalinfo,
        &["-json", "-checksum", sys_webp.to_str().unwrap()],
        None,
    );
    let rs_webp_info = run_ok(
        gdalinfo,
        &["-json", "-checksum", rs_webp.to_str().unwrap()],
        Some(&lp),
    );
    assert_gdalinfo_json_parity("COG_WEBP_LOSSLESS", &sys_webp_info, &rs_webp_info);
    assert_ogc_cog_21_026_layout("COG_WEBP_rs", &rs_webp, 128, 50001, None);
}
