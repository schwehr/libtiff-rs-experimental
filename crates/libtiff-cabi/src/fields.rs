// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Tag dictionary, `TIFFGetField`/`TIFFSetField` varargs marshaling, `TIFFPrintDirectory`,
//! custom field merging, and tag-extender C ABI exports.

use std::borrow::Cow;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_long, c_void};
use std::ptr;
use std::sync::OnceLock;

use c_variadic_abi::define_c_variadic_fn;
use c_variadic_abi::trampoline::NativeVaList;
use c_variadic_abi::va_list::VaArgSource;

use crate::abi_types::{
    CFile, Tiff, TiffDataTypeRaw, TiffExtendProc, TiffField, TiffFieldArray, TiffFieldInfo,
    TiffTagMethods, TiffVaList, TmsizeT,
};
use crate::core_bridge::catch_c;
use crate::core_bridge::raster::{
    AllocTracker, FieldDomain, FieldInfo, FieldRegistry, PrintFlags, Rational, SRational, TagValue,
    TiffDataType, default_fill_runs, tag_ids,
};
use crate::errors::{emit_tif_error, tiff_va_to_native, with_tiff_va};
use crate::ffi_externs::c_fwrite_and_flush;
use crate::handle::{
    CabiField, CabiTiff, CachedArray, HotScalarCache, HotScalarKind, borrow_field, borrow_tif,
    borrow_tif_mut,
};
use crate::io_adapter::{cstr_to_string, to_cstring_lossy};

static GLOBAL_C_TAG_EXTENDER: std::sync::atomic::AtomicPtr<std::ffi::c_void> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

#[repr(C)]
struct ReprTiffFieldArray {
    ty: c_int,
    allocated_size: u32,
    count: u32,
    fields: *const TiffField,
}

struct StaticFieldArrayStorage {
    _fields: Vec<CabiField>,
    hdr: ReprTiffFieldArray,
}

// SAFETY: Static EXIF/GPS field tables are built once inside `OnceLock` and never mutated.
unsafe impl Sync for StaticFieldArrayStorage {}
// SAFETY: Static EXIF/GPS field tables hold immutable `CabiField` entries and raw self-pointers.
unsafe impl Send for StaticFieldArrayStorage {}

static EXIF_FIELD_ARRAY: OnceLock<StaticFieldArrayStorage> = OnceLock::new();
static GPS_FIELD_ARRAY: OnceLock<StaticFieldArrayStorage> = OnceLock::new();

fn build_static_field_array(domain: FieldDomain, ty: c_int) -> StaticFieldArrayStorage {
    let reg = FieldRegistry::libtiff_core();
    let entries: Vec<CabiField> = reg
        .all_fields()
        .iter()
        .filter(|f| f.domain == domain)
        .map(CabiField::from_field_info)
        .collect();
    let count = u32::try_from(entries.len()).unwrap_or(u32::MAX);
    let first_ptr = entries
        .first()
        .map_or(ptr::null(), CabiField::as_tiff_field_ptr);
    StaticFieldArrayStorage {
        _fields: entries,
        hdr: ReprTiffFieldArray {
            ty,
            allocated_size: 0,
            count,
            fields: first_ptr,
        },
    }
}

/// Applies the global C `TIFFExtendProc` (if any) to `tif`.
pub(crate) fn apply_c_tag_extender(tif: *mut Tiff) {
    let raw = GLOBAL_C_TAG_EXTENDER.load(std::sync::atomic::Ordering::Acquire);
    if !raw.is_null() {
        // SAFETY: `raw` was stored from a non-null `TiffExtendProc` (`unsafe extern "C" fn(*mut Tiff)`).
        let func: unsafe extern "C" fn(*mut Tiff) = unsafe { std::mem::transmute(raw) };
        // SAFETY: Registered C `TIFFExtendProc` accepts valid `*mut TIFF`.
        unsafe { func(tif) };
    }
}

/// Inspects a `TIFFFieldArray` passed to `TIFFCreateCustomDirectory` / `TIFFReadCustomDirectory`.
///
/// # Safety
///
/// `infoarray` must be null or point to a valid `TIFFFieldArray` descriptor.
pub(crate) unsafe fn merge_c_field_array(
    _tif: *mut Tiff,
    infoarray: *const TiffFieldArray,
) -> FieldDomain {
    if infoarray.is_null() {
        return FieldDomain::Main;
    }
    // SAFETY: Caller guarantees non-null `infoarray` is a valid `ReprTiffFieldArray`.
    let hdr = unsafe { &*infoarray.cast::<ReprTiffFieldArray>() };
    match hdr.ty {
        1 => FieldDomain::Exif,
        2 => FieldDomain::Gps,
        3 => FieldDomain::Interop,
        _ => FieldDomain::Main,
    }
}

fn data_type_from_raw(raw: TiffDataTypeRaw) -> TiffDataType {
    u16::try_from(raw.0)
        .ok()
        .and_then(TiffDataType::from_u16)
        .unwrap_or(TiffDataType::NoType)
}

#[derive(Clone, Copy)]
struct FieldMeta {
    data_type: TiffDataType,
    read_count: i16,
    write_count: i16,
    pass_count: bool,
    setget_size: usize,
    setget_count_size: usize,
}

fn effective_cabi_type(meta: FieldMeta) -> TiffDataType {
    if !meta.pass_count && meta.read_count <= 1 && meta.write_count <= 1 && meta.setget_size == 4 {
        match meta.data_type {
            TiffDataType::Byte | TiffDataType::Short => return TiffDataType::Long,
            TiffDataType::SByte | TiffDataType::SShort => return TiffDataType::SLong,
            _ => {}
        }
    }
    if meta.data_type != TiffDataType::NoType {
        return meta.data_type;
    }
    match meta.setget_size {
        8 => TiffDataType::Double,
        4 => TiffDataType::Long,
        2 => TiffDataType::Short,
        1 => TiffDataType::Byte,
        _ => TiffDataType::NoType,
    }
}

thread_local! {
    static ACTIVE_C_FAX_FILL: Cell<usize> = const { Cell::new(0) };
}

/// Scoped TLS guard routing `libtiff-core` `FaxFillFunc` callbacks to a handle's C callback.
pub(crate) struct FaxFillTlsGuard {
    prev: Option<usize>,
}

impl FaxFillTlsGuard {
    #[inline]
    pub(crate) fn enter(c_fn: Option<usize>) -> Self {
        let Some(next) = c_fn else {
            return Self { prev: None };
        };
        let prev = ACTIVE_C_FAX_FILL.with(|cell| {
            let old = cell.get();
            cell.set(next);
            old
        });
        Self { prev: Some(prev) }
    }
}

impl Drop for FaxFillTlsGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(prev) = self.prev {
            ACTIVE_C_FAX_FILL.with(|cell| cell.set(prev));
        }
    }
}

/// Default C-ABI-compatible `TIFFFaxFillFunc` matching `LibTIFF` `_TIFFFax3fillruns`.
///
/// # Safety
///
/// `buf`, `runs`, and `erun` must follow `LibTIFF` 4-argument `TIFFFaxFillFunc` invariants.
pub(crate) unsafe extern "C" fn cabi_default_fax_fill_runs(
    buf: *mut u8,
    runs: *mut u32,
    erun: *mut u32,
    lastx: u32,
) {
    catch_c((), || {
        if buf.is_null() || runs.is_null() || erun.is_null() || erun <= runs || lastx == 0 {
            return;
        }
        let n_runs = ((erun as usize) - (runs as usize)) / std::mem::size_of::<u32>();
        let row_bytes = (lastx as usize).div_ceil(8);
        // SAFETY: Caller guarantees `buf` holds `row_bytes` bytes and `runs..erun` holds `n_runs` u32s.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf, row_bytes) };
        // SAFETY: Verified non-null `runs` and `n_runs > 0`.
        let run_slice = unsafe { std::slice::from_raw_parts(runs, n_runs) };
        default_fill_runs(dst, run_slice, lastx);
    });
}

fn cabi_fax_fill_trampoline(dst: &mut [u8], runs: &[u32], width_pixels: u32) {
    let fn_addr = ACTIVE_C_FAX_FILL.with(Cell::get);
    if fn_addr == 0 {
        default_fill_runs(dst, runs, width_pixels);
        return;
    }
    let need_bytes = (width_pixels as usize).div_ceil(8);
    if dst.len() < need_bytes {
        default_fill_runs(dst, runs, width_pixels);
        return;
    }
    // LibTIFF `_TIFFFax3fillruns` may write `0` at `*erun` when `runs.len()` is odd;
    // keep one trailing `0` slot so `erun = runs.add(runs.len())` is always in-bounds.
    let mut scratch = Vec::with_capacity(runs.len() + 1);
    scratch.extend_from_slice(runs);
    scratch.push(0);
    // SAFETY: Stored in `handle.fax_fill_func` from a valid `void (*)(unsigned char*, uint32_t*, uint32_t*, uint32_t)`.
    let c_fn: unsafe extern "C" fn(*mut u8, *mut u32, *mut u32, u32) =
        unsafe { std::mem::transmute(fn_addr) };
    let runs_ptr = scratch.as_mut_ptr();
    // SAFETY: `scratch` has `runs.len() + 1` initialized elements; `dst` holds `need_bytes`.
    unsafe {
        c_fn(
            dst.as_mut_ptr(),
            runs_ptr,
            runs_ptr.add(runs.len()),
            width_pixels,
        );
    };
}

const fn fm(
    data_type: TiffDataType,
    read_count: i16,
    write_count: i16,
    pass_count: bool,
    setget_size: usize,
    setget_count_size: usize,
) -> FieldMeta {
    FieldMeta {
        data_type,
        read_count,
        write_count,
        pass_count,
        setget_size,
        setget_count_size,
    }
}

/// O(1) metadata lookup for hottest standard main-IFD tags matching `catalog.rs::MAIN_FIELDS`.
#[inline]
const fn hot_builtin_main_meta(tag: u32) -> Option<FieldMeta> {
    match tag {
        tag_ids::SUBFILETYPE
        | tag_ids::IMAGEWIDTH
        | tag_ids::IMAGELENGTH
        | tag_ids::ROWSPERSTRIP
        | tag_ids::TILEWIDTH
        | tag_ids::TILELENGTH => Some(fm(TiffDataType::Long, 1, 1, false, 4, 0)),
        tag_ids::BITSPERSAMPLE
        | tag_ids::COMPRESSION
        | tag_ids::PHOTOMETRIC
        | tag_ids::FILLORDER
        | tag_ids::ORIENTATION
        | tag_ids::SAMPLESPERPIXEL
        | tag_ids::PLANARCONFIG
        | tag_ids::RESOLUTIONUNIT => Some(fm(TiffDataType::Short, 1, 1, false, 2, 0)),
        tag_ids::SAMPLEFORMAT => Some(fm(TiffDataType::Short, -1, -1, false, 2, 0)),
        tag_ids::XRESOLUTION | tag_ids::YRESOLUTION => {
            Some(fm(TiffDataType::Rational, 1, 1, false, 4, 0))
        }
        tag_ids::DOCUMENTNAME | tag_ids::IMAGEDESCRIPTION | tag_ids::SOFTWARE | tag_ids::ARTIST => {
            Some(fm(TiffDataType::Ascii, -1, -1, false, 1, 0))
        }
        tag_ids::DATETIME => Some(fm(TiffDataType::Ascii, 20, 20, false, 1, 0)),
        tag_ids::STRIPOFFSETS | tag_ids::STRIPBYTECOUNTS => {
            Some(fm(TiffDataType::Long8, -1, -1, false, 1, 0))
        }
        tag_ids::TILEOFFSETS | tag_ids::TILEBYTECOUNTS => {
            Some(fm(TiffDataType::Long8, -1, 1, false, 1, 0))
        }
        tag_ids::COLORMAP => Some(fm(TiffDataType::Short, -1, -1, false, 1, 0)),
        tag_ids::EXTRASAMPLES => Some(fm(TiffDataType::Short, -1, -1, true, 2, 2)),
        _ => None,
    }
}

#[inline]
fn lookup_field_meta_from_handle(handle: &CabiTiff, tag: u32) -> Option<FieldMeta> {
    if handle.active_domain == FieldDomain::Main
        && !handle.field_cache.has_custom_override
        && let Some(meta) = hot_builtin_main_meta(tag)
    {
        return Some(meta);
    }
    if let Some(cf) = handle.field_cache.find_exact(tag, 0) {
        return Some(FieldMeta {
            data_type: cf.data_type,
            read_count: cf.read_count,
            write_count: cf.write_count,
            pass_count: cf.pass_count,
            setget_size: cf.setget_size,
            setget_count_size: cf.setget_count_size,
        });
    }
    let file = handle.file_ref();
    let domain = handle.active_domain;
    let info = file
        .field_registry()
        .find_field_in(domain, tag, None)
        .or_else(|| match domain {
            FieldDomain::Main => None,
            _ => file.field_registry().find_field(tag, None),
        })?;
    Some(FieldMeta {
        data_type: info.data_type,
        read_count: info.read_count.to_c_i16(),
        write_count: info.write_count.to_c_i16(),
        pass_count: info.pass_count,
        setget_size: info.setget_size(),
        setget_count_size: info.setget_count_size(),
    })
}

/// Tags whose C `TIFFGetField`/`TIFFSetField` ABI switches to per-sample `double*` arrays
/// under `PERSAMPLE_MULTI` (only `SMINSAMPLEVALUE` and `SMAXSAMPLEVALUE` in `LibTIFF`).
fn is_per_sample_scalar_tag(tag: u32) -> bool {
    matches!(tag, tag_ids::SMINSAMPLEVALUE | tag_ids::SMAXSAMPLEVALUE)
}

/// Tags whose IFD count can be `SPP` or `Variable` (`< 0`), yet whose C ABI remains scalar.
fn is_scalar_var_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::BITSPERSAMPLE
            | tag_ids::MINSAMPLEVALUE
            | tag_ids::MAXSAMPLEVALUE
            | tag_ids::SAMPLEFORMAT
            | tag_ids::SMINSAMPLEVALUE
            | tag_ids::SMAXSAMPLEVALUE
            | tag_ids::DATATYPE
    )
}

fn build_replicated_u16_tag_value(
    val: u16,
    spp: usize,
    tracker: &AllocTracker,
) -> Option<TagValue> {
    const _: () = assert!(usize::BITS <= 64);
    let bytes = (spp as u64).saturating_mul(2);
    tracker.try_alloc(bytes).ok()?;
    let mut out = Vec::new();
    out.try_reserve_exact(spp).ok()?;
    out.resize(spp, val);
    Some(TagValue::Shorts(out))
}

fn is_uint16_pair_tag(tag: u32, meta: FieldMeta) -> bool {
    !meta.pass_count
        && matches!(
            tag,
            tag_ids::HALFTONEHINTS
                | tag_ids::PAGENUMBER
                | tag_ids::YCBCRSUBSAMPLING
                | tag_ids::DOTRANGE
        )
}

unsafe fn read_c_raw_bytes(
    ptr: *const c_void,
    elem_size: usize,
    count: usize,
    tracker: Option<&AllocTracker>,
) -> Option<Vec<u8>> {
    let bytes = count.checked_mul(elem_size)?;
    if bytes > (isize::MAX as usize) {
        return None;
    }
    if let Some(t) = tracker
        && t.try_alloc(bytes as u64).is_err()
    {
        return None;
    }
    let mut raw = Vec::<u8>::new();
    raw.try_reserve_exact(bytes).ok()?;
    if bytes > 0 {
        // SAFETY: Caller guarantees non-null `ptr` holds `bytes` readable bytes (`<= isize::MAX`).
        unsafe { std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), raw.as_mut_ptr(), bytes) };
        // SAFETY: All `bytes` bytes were just initialized above.
        unsafe { raw.set_len(bytes) };
    }
    Some(raw)
}

fn decode_ne_u16s(raw: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        out.push(u16::from_ne_bytes([c[0], c[1]]));
    }
    out
}

fn decode_ne_i16s(raw: &[u8]) -> Vec<i16> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        out.push(i16::from_ne_bytes([c[0], c[1]]));
    }
    out
}

fn decode_ne_u32s(raw: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        out.push(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    out
}

fn decode_ne_i32s(raw: &[u8]) -> Vec<i32> {
    let mut out = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        out.push(i32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    out
}

fn decode_ne_u64s(raw: &[u8]) -> Vec<u64> {
    let mut out = Vec::with_capacity(raw.len() / 8);
    for c in raw.chunks_exact(8) {
        out.push(u64::from_ne_bytes([
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        ]));
    }
    out
}

fn decode_ne_i64s(raw: &[u8]) -> Vec<i64> {
    let mut out = Vec::with_capacity(raw.len() / 8);
    for c in raw.chunks_exact(8) {
        out.push(i64::from_ne_bytes([
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        ]));
    }
    out
}

fn decode_ne_f32s(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    out
}

fn decode_ne_f64s(raw: &[u8]) -> Vec<f64> {
    let mut out = Vec::with_capacity(raw.len() / 8);
    for c in raw.chunks_exact(8) {
        out.push(f64::from_ne_bytes([
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        ]));
    }
    out
}

fn read_c_array_tag_value(
    dt: TiffDataType,
    sgs: usize,
    count: usize,
    ptr: *const c_void,
    tracker: Option<&AllocTracker>,
) -> Option<TagValue> {
    if count == 0 {
        return Some(match dt {
            TiffDataType::Byte => TagValue::Bytes(Vec::new()),
            TiffDataType::Ascii => TagValue::Ascii(String::new()),
            TiffDataType::Short => TagValue::Shorts(Vec::new()),
            TiffDataType::Long => TagValue::Longs(Vec::new()),
            TiffDataType::Rational => TagValue::Rationals(Vec::new()),
            TiffDataType::SByte => TagValue::SBytes(Vec::new()),
            TiffDataType::Undefined | TiffDataType::NoType => TagValue::Undefined(Vec::new()),
            TiffDataType::SShort => TagValue::SShorts(Vec::new()),
            TiffDataType::SLong => TagValue::SLongs(Vec::new()),
            TiffDataType::SRational => TagValue::SRationals(Vec::new()),
            TiffDataType::Float => TagValue::Floats(Vec::new()),
            TiffDataType::Double => TagValue::Doubles(Vec::new()),
            TiffDataType::Ifd => TagValue::Ifds(Vec::new()),
            TiffDataType::Long8 => TagValue::Long8s(Vec::new()),
            TiffDataType::SLong8 => TagValue::SLong8s(Vec::new()),
            TiffDataType::Ifd8 => TagValue::Ifd8s(Vec::new()),
        });
    }
    if ptr.is_null() {
        return None;
    }
    let elem_size = match dt {
        TiffDataType::Byte
        | TiffDataType::SByte
        | TiffDataType::Undefined
        | TiffDataType::NoType
        | TiffDataType::Ascii => 1usize,
        TiffDataType::Short | TiffDataType::SShort => 2,
        TiffDataType::Long | TiffDataType::Ifd | TiffDataType::SLong | TiffDataType::Float => 4,
        TiffDataType::Long8 | TiffDataType::SLong8 | TiffDataType::Ifd8 | TiffDataType::Double => 8,
        TiffDataType::Rational | TiffDataType::SRational => {
            if sgs == 8 {
                8
            } else {
                4
            }
        }
    };
    // SAFETY: Caller guarantees non-null `ptr` holds `count` elements matching `dt`/`sgs`.
    let raw = unsafe { read_c_raw_bytes(ptr, elem_size, count, tracker) }?;
    Some(match dt {
        TiffDataType::Byte => TagValue::Bytes(raw),
        TiffDataType::SByte => TagValue::SBytes(raw.into_iter().map(u8::cast_signed).collect()),
        TiffDataType::Undefined | TiffDataType::NoType => TagValue::Undefined(raw),
        TiffDataType::Ascii => {
            let trimmed = raw.strip_suffix(&[0]).unwrap_or(&raw);
            TagValue::Ascii(String::from_utf8_lossy(trimmed).into_owned())
        }
        TiffDataType::Short => TagValue::Shorts(decode_ne_u16s(&raw)),
        TiffDataType::SShort => TagValue::SShorts(decode_ne_i16s(&raw)),
        TiffDataType::Long => TagValue::Longs(decode_ne_u32s(&raw)),
        TiffDataType::Ifd => TagValue::Ifds(decode_ne_u32s(&raw)),
        TiffDataType::SLong => TagValue::SLongs(decode_ne_i32s(&raw)),
        TiffDataType::Long8 => TagValue::Long8s(decode_ne_u64s(&raw)),
        TiffDataType::SLong8 => TagValue::SLong8s(decode_ne_i64s(&raw)),
        TiffDataType::Ifd8 => TagValue::Ifd8s(decode_ne_u64s(&raw)),
        TiffDataType::Float => TagValue::Floats(decode_ne_f32s(&raw)),
        TiffDataType::Double => TagValue::Doubles(decode_ne_f64s(&raw)),
        TiffDataType::Rational | TiffDataType::SRational => {
            if sgs == 8 {
                let ds = decode_ne_f64s(&raw);
                if dt == TiffDataType::Rational {
                    let rs = ds
                        .into_iter()
                        .map(Rational::from_f64)
                        .collect::<Result<Vec<_>, _>>()
                        .ok()?;
                    TagValue::Rationals(rs)
                } else {
                    let rs = ds
                        .into_iter()
                        .map(SRational::from_f64)
                        .collect::<Result<Vec<_>, _>>()
                        .ok()?;
                    TagValue::SRationals(rs)
                }
            } else {
                let fs = decode_ne_f32s(&raw);
                if dt == TiffDataType::Rational {
                    let rs = fs
                        .into_iter()
                        .map(|f| Rational::from_f64(f64::from(f)))
                        .collect::<Result<Vec<_>, _>>()
                        .ok()?;
                    TagValue::Rationals(rs)
                } else {
                    let rs = fs
                        .into_iter()
                        .map(|f| SRational::from_f64(f64::from(f)))
                        .collect::<Result<Vec<_>, _>>()
                        .ok()?;
                    TagValue::SRationals(rs)
                }
            }
        }
    })
}

#[allow(clippy::cast_possible_truncation)]
fn build_scalar_tag_value(meta: FieldMeta, va: &mut NativeVaList) -> TagValue {
    let eff_dt = effective_cabi_type(meta);
    // SAFETY: Caller ensures `va` matches the C promoted scalar argument for `meta`.
    unsafe {
        match eff_dt {
            TiffDataType::Byte => TagValue::Bytes(vec![va.next_u32() as u8]),
            TiffDataType::SByte => TagValue::SBytes(vec![va.next_i32() as i8]),
            TiffDataType::Undefined => TagValue::Undefined(vec![va.next_u32() as u8]),
            TiffDataType::Short => TagValue::Shorts(vec![va.next_u32() as u16]),
            TiffDataType::SShort => TagValue::SShorts(vec![va.next_i32() as i16]),
            TiffDataType::Long => TagValue::Longs(vec![va.next_u32()]),
            TiffDataType::Ifd => TagValue::Ifds(vec![va.next_u32()]),
            TiffDataType::SLong | TiffDataType::NoType => TagValue::SLongs(vec![va.next_i32()]),
            TiffDataType::Long8 => TagValue::Long8s(vec![va.next_u64()]),
            TiffDataType::SLong8 => TagValue::SLong8s(vec![va.next_i64()]),
            TiffDataType::Ifd8 => TagValue::Ifd8s(vec![va.next_u64()]),
            TiffDataType::Float => TagValue::Floats(vec![va.next_f64() as f32]),
            TiffDataType::Double => TagValue::Doubles(vec![va.next_f64()]),
            TiffDataType::Rational | TiffDataType::SRational => {
                let val = va.next_f64();
                if meta.setget_size == 8 {
                    TagValue::Doubles(vec![val])
                } else {
                    TagValue::Floats(vec![val as f32])
                }
            }
            TiffDataType::Ascii => {
                let ptr = va.next_ptr().cast::<c_char>();
                let s = cstr_to_string(ptr).unwrap_or_default();
                TagValue::Ascii(s)
            }
        }
    }
}

macro_rules! conv_vec {
    ($slice:expr, $it:ident => $conv:expr) => {{
        let slice = $slice;
        let mut out = Vec::with_capacity(slice.len());
        for &$it in slice {
            out.push($conv);
        }
        out
    }};
}

#[allow(clippy::cast_possible_truncation)]
fn tag_value_to_u8s(v: &TagValue) -> Vec<u8> {
    match v {
        TagValue::Bytes(x) | TagValue::Undefined(x) => x.clone(),
        TagValue::SBytes(x) => conv_vec!(x, n => n.cast_unsigned()),
        TagValue::Ascii(s) => s.as_bytes().to_vec(),
        TagValue::Shorts(x) => conv_vec!(x, n => n as u8),
        TagValue::SShorts(x) => conv_vec!(x, n => (n as i8).cast_unsigned()),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => n as u8),
        TagValue::SLongs(x) => conv_vec!(x, n => (n as i8).cast_unsigned()),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as u8),
        TagValue::SLong8s(x) => conv_vec!(x, n => (n as i8).cast_unsigned()),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn tag_value_to_i8s(v: &TagValue) -> Vec<i8> {
    match v {
        TagValue::SBytes(x) => x.clone(),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => n.cast_signed()),
        TagValue::Shorts(x) => conv_vec!(x, n => n as i8),
        TagValue::SShorts(x) => conv_vec!(x, n => n as i8),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => n as i8),
        TagValue::SLongs(x) => conv_vec!(x, n => n as i8),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as i8),
        TagValue::SLong8s(x) => conv_vec!(x, n => n as i8),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn tag_value_to_u16s(v: &TagValue) -> Vec<u16> {
    match v {
        TagValue::Shorts(x) => x.clone(),
        TagValue::SShorts(x) => conv_vec!(x, n => n.cast_unsigned()),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => u16::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => i16::from(n).cast_unsigned()),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => n as u16),
        TagValue::SLongs(x) => conv_vec!(x, n => (n as i16).cast_unsigned()),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as u16),
        TagValue::SLong8s(x) => conv_vec!(x, n => (n as i16).cast_unsigned()),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn tag_value_to_i16s(v: &TagValue) -> Vec<i16> {
    match v {
        TagValue::SShorts(x) => x.clone(),
        TagValue::Shorts(x) => conv_vec!(x, n => n.cast_signed()),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => i16::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => i16::from(n)),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => n as i16),
        TagValue::SLongs(x) => conv_vec!(x, n => n as i16),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as i16),
        TagValue::SLong8s(x) => conv_vec!(x, n => n as i16),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn tag_value_to_u32s(v: &TagValue) -> Vec<u32> {
    match v {
        TagValue::Longs(x) | TagValue::Ifds(x) => x.clone(),
        TagValue::SLongs(x) => conv_vec!(x, n => n.cast_unsigned()),
        TagValue::Shorts(x) => conv_vec!(x, n => u32::from(n)),
        TagValue::SShorts(x) => conv_vec!(x, n => i32::from(n).cast_unsigned()),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => u32::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => i32::from(n).cast_unsigned()),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as u32),
        TagValue::SLong8s(x) => conv_vec!(x, n => (n as i32).cast_unsigned()),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn tag_value_to_i32s(v: &TagValue) -> Vec<i32> {
    match v {
        TagValue::SLongs(x) => x.clone(),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => n.cast_signed()),
        TagValue::Shorts(x) => conv_vec!(x, n => i32::from(n)),
        TagValue::SShorts(x) => conv_vec!(x, n => i32::from(n)),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => i32::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => i32::from(n)),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as i32),
        TagValue::SLong8s(x) => conv_vec!(x, n => n as i32),
        _ => Vec::new(),
    }
}

fn tag_value_to_u64s(v: &TagValue) -> Vec<u64> {
    match v {
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => x.clone(),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => u64::from(n)),
        TagValue::SLong8s(x) => conv_vec!(x, n => n.cast_unsigned()),
        TagValue::SLongs(x) => conv_vec!(x, n => i64::from(n).cast_unsigned()),
        TagValue::Shorts(x) => conv_vec!(x, n => u64::from(n)),
        TagValue::SShorts(x) => conv_vec!(x, n => i64::from(n).cast_unsigned()),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => u64::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => i64::from(n).cast_unsigned()),
        _ => Vec::new(),
    }
}

fn tag_value_to_i64s(v: &TagValue) -> Vec<i64> {
    match v {
        TagValue::SLong8s(x) => x.clone(),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n.cast_signed()),
        TagValue::SLongs(x) => conv_vec!(x, n => i64::from(n)),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => i64::from(n)),
        TagValue::SShorts(x) => conv_vec!(x, n => i64::from(n)),
        TagValue::Shorts(x) => conv_vec!(x, n => i64::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => i64::from(n)),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => i64::from(n)),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn tag_value_to_f32s(v: &TagValue) -> Vec<f32> {
    match v {
        TagValue::Floats(x) => x.clone(),
        TagValue::Doubles(x) => conv_vec!(x, d => d as f32),
        TagValue::Rationals(x) => conv_vec!(x, r => r.to_f32_or_zero()),
        TagValue::SRationals(x) => conv_vec!(x, r => r.to_f32_or_zero()),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => f32::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => f32::from(n)),
        TagValue::Shorts(x) => conv_vec!(x, n => f32::from(n)),
        TagValue::SShorts(x) => conv_vec!(x, n => f32::from(n)),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => n as f32),
        TagValue::SLongs(x) => conv_vec!(x, n => n as f32),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as f32),
        TagValue::SLong8s(x) => conv_vec!(x, n => n as f32),
        _ => Vec::new(),
    }
}

#[allow(clippy::cast_precision_loss)]
fn tag_value_to_f64s(v: &TagValue) -> Vec<f64> {
    match v {
        TagValue::Doubles(x) => x.clone(),
        TagValue::Floats(x) => conv_vec!(x, d => f64::from(d)),
        TagValue::Rationals(x) => conv_vec!(x, r => r.to_f64_or_zero()),
        TagValue::SRationals(x) => conv_vec!(x, r => r.to_f64_or_zero()),
        TagValue::Bytes(x) | TagValue::Undefined(x) => conv_vec!(x, n => f64::from(n)),
        TagValue::SBytes(x) => conv_vec!(x, n => f64::from(n)),
        TagValue::Shorts(x) => conv_vec!(x, n => f64::from(n)),
        TagValue::SShorts(x) => conv_vec!(x, n => f64::from(n)),
        TagValue::Longs(x) | TagValue::Ifds(x) => conv_vec!(x, n => f64::from(n)),
        TagValue::SLongs(x) => conv_vec!(x, n => f64::from(n)),
        TagValue::Long8s(x) | TagValue::Ifd8s(x) => conv_vec!(x, n => n as f64),
        TagValue::SLong8s(x) => conv_vec!(x, n => n as f64),
        _ => Vec::new(),
    }
}

fn tag_value_to_cstr_bytes(v: &TagValue) -> Vec<u8> {
    match v {
        TagValue::Ascii(s) => {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            b
        }
        TagValue::MultiAscii(items) => {
            if items.is_empty() {
                vec![0]
            } else {
                let mut out = Vec::new();
                for item in items {
                    out.extend_from_slice(item.as_bytes());
                    out.push(0);
                }
                out
            }
        }
        TagValue::Bytes(b) | TagValue::Undefined(b) => {
            let mut out = b.clone();
            out.push(0);
            out
        }
        _ => vec![0],
    }
}

fn parse_multi_nul_slice(raw: &[u8]) -> Vec<String> {
    if raw.is_empty() {
        return Vec::new();
    }
    let slice = raw.strip_suffix(&[0]).unwrap_or(raw);
    if slice.is_empty() {
        return Vec::new();
    }
    slice
        .split(|&b| b == 0)
        .map(|part| String::from_utf8_lossy(part).into_owned())
        .collect()
}

fn tag_value_first_i64(v: &TagValue) -> i64 {
    match v {
        TagValue::SBytes(x) => i64::from(x.first().copied().unwrap_or(0)),
        TagValue::SShorts(x) => i64::from(x.first().copied().unwrap_or(0)),
        TagValue::SLongs(x) => i64::from(x.first().copied().unwrap_or(0)),
        TagValue::SLong8s(x) => x.first().copied().unwrap_or(0),
        _ => v.first_u64().unwrap_or(0).cast_signed(),
    }
}

fn tag_value_first_u64(v: &TagValue) -> u64 {
    v.first_u64()
        .unwrap_or_else(|| tag_value_first_i64(v).cast_unsigned())
}

#[allow(clippy::cast_precision_loss)]
fn tag_value_first_f64(v: &TagValue) -> f64 {
    match v {
        TagValue::Floats(x) => f64::from(x.first().copied().unwrap_or(0.0)),
        TagValue::Doubles(x) => x.first().copied().unwrap_or(0.0),
        TagValue::Rationals(x) => x.first().copied().map_or(0.0, Rational::to_f64_or_zero),
        TagValue::SRationals(x) => x.first().copied().map_or(0.0, SRational::to_f64_or_zero),
        TagValue::SBytes(_) | TagValue::SShorts(_) | TagValue::SLongs(_) | TagValue::SLong8s(_) => {
            tag_value_first_i64(v) as f64
        }
        _ => v.first_u64().map_or(0.0, |n| n as f64),
    }
}

fn try_pad_f64s_to_spp(mut v: Vec<f64>, spp: usize, tracker: &AllocTracker) -> Option<Vec<f64>> {
    if v.len() == 1 && spp > 1 {
        const _: () = assert!(usize::BITS <= 64);
        let bytes = (spp as u64).saturating_mul(8);
        tracker.check_single(bytes).ok()?;
        v.try_reserve_exact(spp - 1).ok()?;
        let elem = v[0];
        v.resize(spp, elem);
    }
    Some(v)
}

fn cached_array_kind(eff_dt: TiffDataType, setget_size: usize, c0_rational_f64: bool) -> u8 {
    match eff_dt {
        TiffDataType::Byte
        | TiffDataType::Undefined
        | TiffDataType::NoType
        | TiffDataType::Ascii => 0,
        TiffDataType::SByte => 1,
        TiffDataType::Short => 2,
        TiffDataType::SShort => 3,
        TiffDataType::Long | TiffDataType::Ifd => 4,
        TiffDataType::SLong => 5,
        TiffDataType::Long8 | TiffDataType::Ifd8 => 6,
        TiffDataType::SLong8 => 7,
        TiffDataType::Float => 8,
        TiffDataType::Double => 9,
        TiffDataType::Rational | TiffDataType::SRational => {
            if c0_rational_f64 && setget_size == 8 {
                9
            } else {
                8
            }
        }
    }
}

fn build_cached_array(kind: u8, val: &TagValue) -> CachedArray {
    match kind {
        0 => CachedArray::U8(tag_value_to_u8s(val)),
        1 => CachedArray::I8(tag_value_to_i8s(val)),
        2 => CachedArray::U16(tag_value_to_u16s(val)),
        3 => CachedArray::I16(tag_value_to_i16s(val)),
        4 => CachedArray::U32(tag_value_to_u32s(val)),
        5 => CachedArray::I32(tag_value_to_i32s(val)),
        6 => CachedArray::U64(tag_value_to_u64s(val)),
        7 => CachedArray::I64(tag_value_to_i64s(val)),
        8 => CachedArray::F32(tag_value_to_f32s(val)),
        _ => CachedArray::F64(tag_value_to_f64s(val)),
    }
}

fn invalidate_tag_and_dependents(handle: &mut CabiTiff, tag: u32) {
    handle.dir_cache.invalidate_tag(tag);
    match tag {
        tag_ids::SAMPLESPERPIXEL => {
            handle.dir_cache.invalidate_tag(tag_ids::SMINSAMPLEVALUE);
            handle.dir_cache.invalidate_tag(tag_ids::SMAXSAMPLEVALUE);
            handle.dir_cache.invalidate_tag(tag_ids::TRANSFERFUNCTION);
        }
        tag_ids::BITSPERSAMPLE => {
            handle.dir_cache.invalidate_tag(tag_ids::COLORMAP);
            handle.dir_cache.invalidate_tag(tag_ids::TRANSFERFUNCTION);
        }
        tag_ids::EXTRASAMPLES => {
            handle.dir_cache.invalidate_tag(tag_ids::TRANSFERFUNCTION);
        }
        _ => {}
    }
}

#[inline]
fn is_persample_multi_active(handle: &CabiTiff, tag: u32) -> (bool, usize) {
    if !handle.persample_multi || !is_per_sample_scalar_tag(tag) {
        return (false, 1);
    }
    let spp = handle
        .file_ref()
        .get_field_defaulted(tag_ids::SAMPLESPERPIXEL)
        .and_then(|v| v.first_u64())
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(1)
        .max(1);
    (true, spp)
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
unsafe fn write_hot_scalar_slot(va: &mut NativeVaList, slot: usize, val: u32) {
    // SAFETY: Caller guarantees vararg pointer matches scalar width of `slot`.
    let out_ptr = unsafe { va.next_ptr() }.cast_mut();
    if !out_ptr.is_null() {
        // SAFETY: Caller guarantees non-null `out_ptr` points to writable `u16` or `u32`.
        unsafe {
            if slot < 6 {
                *out_ptr.cast::<u32>() = val;
            } else {
                *out_ptr.cast::<u16>() = val as u16;
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
#[inline]
unsafe fn write_hot_scalar_ptr(va: &mut NativeVaList, kind: HotScalarKind, val: u64) {
    let slot = match kind {
        HotScalarKind::U32 => 0,
        HotScalarKind::U16 => 6,
    };
    // SAFETY: Caller guarantees vararg pointer matches scalar `kind`.
    unsafe { write_hot_scalar_slot(va, slot, val as u32) };
}

fn default_vsetfield_inner(tif: *mut Tiff, tag: u32, va: &mut NativeVaList) -> c_int {
    // SAFETY: Exclusive borrow of `tif` for field lookup and mutation.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return 0;
    };
    default_vsetfield_inner_handle(handle, tif, tag, va)
}

#[allow(clippy::cast_possible_truncation)]
fn default_vsetfield_inner_handle(
    handle: &mut CabiTiff,
    tif: *mut Tiff,
    tag: u32,
    va: &mut NativeVaList,
) -> c_int {
    if handle.active_domain == FieldDomain::Main
        && !handle.field_cache.has_custom_override
        && !handle.persample_multi
        && let Some(slot) = HotScalarCache::slot_of(tag)
    {
        // SAFETY: Scalar type matches `slot` promoted C vararg convention.
        let val_u32 = unsafe {
            if slot < 6 {
                va.next_u32()
            } else {
                va.next_u32() & 0xFFFF
            }
        };
        if handle.hot_set_eligible
            && handle
                .hot_scalars
                .fast_get_explicit(tag)
                .is_some_and(|(_, cur)| cur == val_u32)
            && !(tag == tag_ids::COMPRESSION && handle.fax_fill_func.is_some())
        {
            return 1;
        }
        let res = if slot < 6 {
            handle
                .file_mut()
                .set_field_u32(tag, val_u32)
                .map(|()| val_u32)
        } else {
            handle
                .file_mut()
                .set_field_u16(tag, val_u32 as u16)
                .map(|()| val_u32)
        };
        return match res {
            Ok(v) => {
                invalidate_tag_and_dependents(handle, tag);
                handle.direct_strips.clear();
                handle.direct_tiles.clear();
                handle.hot_scalars.record_explicit_slot(slot, v);
                if tag == tag_ids::COMPRESSION && handle.fax_fill_func.is_some() {
                    let _ = handle
                        .file_mut()
                        .set_fax_fill_func(Some(cabi_fax_fill_trampoline));
                }
                handle.dir_dirty = true;
                handle.tag_list_dirty = true;
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFVSetField", &e.to_string(), &[]);
                0
            }
        };
    }
    let Some(meta) = lookup_field_meta_from_handle(handle, tag) else {
        emit_tif_error(tif, "TIFFVSetField", "Unknown tag %s", &[&tag.to_string()]);
        return 0;
    };

    // Handle special multi-pointer / quirky upstream signatures first.
    if tag == tag_ids::COLORMAP || tag == tag_ids::TRANSFERFUNCTION {
        let (bps, spp, extra_len) = {
            let f = handle.file_ref();
            let bps = f
                .get_field_defaulted(tag_ids::BITSPERSAMPLE)
                .and_then(|v| v.first_u64())
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(8);
            let spp = f
                .get_field_defaulted(tag_ids::SAMPLESPERPIXEL)
                .and_then(|v| v.first_u64())
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(1);
            let extra_len = f
                .get_field(tag_ids::EXTRASAMPLES)
                .map_or(0, |v| tag_value_to_u16s(v.as_ref()).len());
            (bps, spp, extra_len)
        };
        let table_len = 1usize.checked_shl(u32::from(bps.min(16))).unwrap_or(256);
        let num_tables =
            if tag == tag_ids::COLORMAP || usize::from(spp).saturating_sub(extra_len) > 1 {
                3usize
            } else {
                1usize
            };
        let total_elems = num_tables.saturating_mul(table_len);
        let mut combined = Vec::new();
        if combined.try_reserve_exact(total_elems).is_err() {
            return 0;
        }
        for _ in 0..num_tables {
            // SAFETY: Caller passed `num_tables` `uint16_t*` pointers of `table_len` elements.
            let p = unsafe { va.next_ptr() }.cast::<u16>();
            if p.is_null() {
                return 0;
            }
            // SAFETY: Caller guarantees non-null table pointer holds `1 << bps` entries.
            let Some(table_raw) = (unsafe {
                read_c_raw_bytes(p.cast(), 2, table_len, Some(handle.file_ref().tracker()))
            }) else {
                return 0;
            };
            combined.extend(decode_ne_u16s(&table_raw));
        }
        handle.dir_cache.invalidate_tag(tag);
        handle.direct_strips.clear();
        handle.direct_tiles.clear();
        return match handle.file_mut().set_field(tag, TagValue::Shorts(combined)) {
            Ok(()) => {
                handle.dir_dirty = true;
                handle.tag_list_dirty = true;
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFVSetField", &e.to_string(), &[]);
                0
            }
        };
    }

    if tag == tag_ids::INKNAMES {
        // SAFETY: `TIFFTAG_INKNAMES` passes `(int len, const char *s)`.
        let len = unsafe { va.next_i32() };
        // SAFETY: Second arg is `const char *`.
        let ptr = unsafe { va.next_ptr() }.cast::<u8>();
        if ptr.is_null() || len <= 0 {
            return 0;
        }
        // SAFETY: Caller guarantees `ptr` is valid for `len` bytes.
        let Some(raw) = (unsafe {
            read_c_raw_bytes(
                ptr.cast(),
                1,
                len.cast_unsigned() as usize,
                Some(handle.file_ref().tracker()),
            )
        }) else {
            return 0;
        };
        let items = parse_multi_nul_slice(&raw);
        let ninks = u16::try_from(items.len()).unwrap_or(u16::MAX);
        handle.dir_cache.invalidate_tag(tag);
        handle.direct_strips.clear();
        handle.direct_tiles.clear();
        return match handle
            .file_mut()
            .set_field(tag, TagValue::MultiAscii(items))
        {
            Ok(()) => {
                handle.dir_cache.invalidate_tag(tag_ids::NUMBEROFINKS);
                let _ = handle
                    .file_mut()
                    .set_field_u16(tag_ids::NUMBEROFINKS, ninks);
                handle.dir_dirty = true;
                handle.tag_list_dirty = true;
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFVSetField", &e.to_string(), &[]);
                0
            }
        };
    }

    if tag == tag_ids::FAXFILLFUNC {
        // SAFETY: Caller passes C `TIFFFaxFillFunc` function pointer or NULL.
        let fn_addr = unsafe { va.next_ptr() } as usize;
        let default_addr = cabi_default_fax_fill_runs as *const () as usize;
        let is_default = fn_addr == 0 || fn_addr == default_addr;
        handle.fax_fill_func = if is_default { None } else { Some(fn_addr) };
        let _ = handle.file_mut().set_fax_fill_func(if is_default {
            None
        } else {
            Some(cabi_fax_fill_trampoline)
        });
        return 1;
    }

    let eff_dt = effective_cabi_type(meta);
    let (is_ps_multi, ps_spp) = is_persample_multi_active(handle, tag);
    let is_scalar = !meta.pass_count
        && !is_uint16_pair_tag(tag, meta)
        && eff_dt != TiffDataType::Ascii
        && (meta.write_count <= 1 || is_scalar_var_tag(tag))
        && (meta.write_count >= 0 || is_scalar_var_tag(tag))
        && !is_ps_multi;

    if is_scalar {
        invalidate_tag_and_dependents(handle, tag);
        handle.direct_strips.clear();
        handle.direct_tiles.clear();
        handle.hot_scalars.invalidate(tag);
        // Zero-alloc scalar fast paths matching `libtiff-core` typed setters.
        let fast_res: Option<crate::core_bridge::raster::Result<()>> = match eff_dt {
            TiffDataType::Short => {
                // SAFETY: `eff_dt == Short` consumes one promoted `uint16_t` vararg.
                let v = (unsafe { va.next_u32() } & 0xFFFF) as u16;
                if handle.persample_multi
                    && matches!(
                        tag,
                        tag_ids::BITSPERSAMPLE
                            | tag_ids::MINSAMPLEVALUE
                            | tag_ids::MAXSAMPLEVALUE
                            | tag_ids::SAMPLEFORMAT
                    )
                {
                    let spp = handle
                        .file_ref()
                        .get_field_defaulted(tag_ids::SAMPLESPERPIXEL)
                        .and_then(|s| s.first_u64())
                        .and_then(|n| usize::try_from(n).ok())
                        .unwrap_or(1)
                        .max(1);
                    if spp > 1 {
                        let Some(tv) =
                            build_replicated_u16_tag_value(v, spp, handle.file_ref().tracker())
                        else {
                            emit_tif_error(
                                tif,
                                "TIFFVSetField",
                                "Failed to allocate per-sample scalar array",
                                &[],
                            );
                            return 0;
                        };
                        Some(handle.file_mut().set_field(tag, tv))
                    } else {
                        Some(handle.file_mut().set_field_u16(tag, v))
                    }
                } else {
                    Some(handle.file_mut().set_field_u16(tag, v))
                }
            }
            // SAFETY: Scalar type matches `eff_dt` promoted C vararg convention.
            TiffDataType::Long | TiffDataType::Ifd => Some(
                handle
                    .file_mut()
                    .set_field_u32(tag, unsafe { va.next_u32() }),
            ),
            // SAFETY: Scalar type matches `eff_dt` promoted C vararg convention.
            TiffDataType::Long8 | TiffDataType::Ifd8 => Some(
                handle
                    .file_mut()
                    .set_field_u64(tag, unsafe { va.next_u64() }),
            ),
            // SAFETY: Scalar type matches `eff_dt` promoted C vararg convention.
            TiffDataType::Double => Some(
                handle
                    .file_mut()
                    .set_field_f64(tag, unsafe { va.next_f64() }),
            ),
            TiffDataType::Rational if meta.data_type == TiffDataType::Rational => {
                // SAFETY: Rational passes `f64` C vararg.
                let raw = unsafe { va.next_f64() };
                #[allow(clippy::cast_possible_truncation)]
                let rounded = if meta.setget_size == 8 {
                    raw
                } else {
                    f64::from(raw as f32)
                };
                Some(
                    Rational::from_f64(rounded)
                        .and_then(|r| handle.file_mut().set_field_rational(tag, r)),
                )
            }
            _ => None,
        };
        if let Some(res) = fast_res {
            return match res {
                Ok(()) => {
                    if tag == tag_ids::PERSAMPLE {
                        handle.persample_multi = handle
                            .file_ref()
                            .get_field(tag_ids::PERSAMPLE)
                            .and_then(|v| v.first_u64())
                            == Some(1);
                        handle.hot_scalars.clear();
                    }
                    if tag == tag_ids::COMPRESSION && handle.fax_fill_func.is_some() {
                        let _ = handle
                            .file_mut()
                            .set_fax_fill_func(Some(cabi_fax_fill_trampoline));
                    }
                    handle.dir_dirty = true;
                    handle.tag_list_dirty = true;
                    1
                }
                Err(e) => {
                    emit_tif_error(tif, "TIFFVSetField", &e.to_string(), &[]);
                    0
                }
            };
        }
    }

    let tracker = handle.file_ref().tracker();
    let value = if meta.pass_count {
        // SAFETY: `pass_count` reads explicit integer count first (`u16` or `u32`).
        let count = if meta.setget_count_size == 2 {
            (unsafe { va.next_u32() } & 0xFFFF) as usize
        } else {
            // SAFETY: `pass_count` with 32-bit count size passes promoted `u32` count argument.
            (unsafe { va.next_u32() }) as usize
        };
        // SAFETY: Reads pointer after explicit count (`const char *` or typed slice).
        let ptr = unsafe { va.next_ptr() };
        read_c_array_tag_value(eff_dt, meta.setget_size, count, ptr, Some(tracker))
    } else if is_uint16_pair_tag(tag, meta) {
        // SAFETY: Reads two separate promoted `uint16_t` arguments.
        let a = (unsafe { va.next_u32() } & 0xFFFF) as u16;
        // SAFETY: Second `uint16_t` argument.
        let b = (unsafe { va.next_u32() } & 0xFFFF) as u16;
        Some(TagValue::Shorts(vec![a, b]))
    } else if eff_dt == TiffDataType::Ascii {
        Some(build_scalar_tag_value(meta, va))
    } else if is_ps_multi {
        // SAFETY: `PERSAMPLE_MULTI` passes pointer to `SamplesPerPixel` elements of `eff_dt`.
        let ptr = unsafe { va.next_ptr() };
        read_c_array_tag_value(eff_dt, meta.setget_size, ps_spp, ptr, Some(tracker))
    } else if meta.write_count > 1 && !is_scalar_var_tag(tag) {
        // `C0*` fixed-size array passed by pointer without count arg.
        // SAFETY: Caller passes pointer to `meta.write_count` elements.
        let ptr = unsafe { va.next_ptr() };
        read_c_array_tag_value(
            eff_dt,
            meta.setget_size,
            meta.write_count.cast_unsigned() as usize,
            ptr,
            Some(tracker),
        )
    } else if meta.write_count < 0 && !is_scalar_var_tag(tag) {
        // Fallback for `Variable` without `pass_count`: check pointer vs scalar if Spp/custom.
        if meta.read_count == -2 || meta.setget_size == 8 && eff_dt == TiffDataType::Double {
            Some(build_scalar_tag_value(meta, va))
        } else {
            // SAFETY: Reads `void*` or scalar depending on `setget_size`.
            let ptr = unsafe { va.next_ptr() };
            let spp = handle
                .file_ref()
                .get_field_defaulted(tag_ids::SAMPLESPERPIXEL)
                .and_then(|v| v.first_u64())
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(1);
            read_c_array_tag_value(eff_dt, meta.setget_size, spp, ptr, Some(tracker))
        }
    } else {
        Some(build_scalar_tag_value(meta, va))
    };

    let Some(val) = value else {
        emit_tif_error(tif, "TIFFVSetField", "Invalid field value", &[]);
        return 0;
    };
    invalidate_tag_and_dependents(handle, tag);
    handle.direct_strips.clear();
    handle.direct_tiles.clear();
    handle.hot_scalars.invalidate(tag);
    match handle.file_mut().set_field(tag, val) {
        Ok(()) => {
            handle.dir_dirty = true;
            handle.tag_list_dirty = true;
            1
        }
        Err(e) => {
            emit_tif_error(tif, "TIFFVSetField", &e.to_string(), &[]);
            0
        }
    }
}

#[allow(clippy::too_many_lines)]
fn default_vgetfield_inner(
    tif: *mut Tiff,
    tag: u32,
    va: &mut NativeVaList,
    defaulted: bool,
) -> c_int {
    if tag == tag_ids::SGILOGENCODE {
        return 0;
    }
    // SAFETY: Exclusive mutable borrow to update `dir_cache` and read `file`.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return 0;
    };
    if handle.active_domain == FieldDomain::Main
        && !handle.field_cache.has_custom_override
        && !handle.persample_multi
        && let Some((_, kind, def_opt)) = HotScalarCache::slot_spec(tag)
    {
        if let Some((k, opt_val)) = handle.hot_scalars.get_cached(tag, defaulted) {
            return match opt_val {
                Some(val) => {
                    // SAFETY: Caller supplies single scalar output pointer matching `k`.
                    unsafe { write_hot_scalar_ptr(va, k, val) };
                    1
                }
                None => 0,
            };
        }
        if let Some(v) = handle.file_ref().get_field(tag) {
            let val = v.first_u64().unwrap_or(0);
            handle.hot_scalars.record_explicit(tag, val);
            // SAFETY: Caller supplies single scalar output pointer matching `kind`.
            unsafe { write_hot_scalar_ptr(va, kind, val) };
            return 1;
        }
        handle.hot_scalars.record_absent(tag);
        if !defaulted {
            return 0;
        }
        if let Some(def_v) = def_opt {
            // SAFETY: Caller supplies single scalar output pointer matching `kind`.
            unsafe { write_hot_scalar_ptr(va, kind, def_v) };
            return 1;
        }
        let Some(v) = handle.file_ref().get_field_defaulted(tag) else {
            return 0;
        };
        let val = v.first_u64().unwrap_or(0);
        // SAFETY: Caller supplies single scalar output pointer matching `kind`.
        unsafe { write_hot_scalar_ptr(va, kind, val) };
        return 1;
    }
    let Some(meta) = lookup_field_meta_from_handle(handle, tag) else {
        return 0;
    };
    if tag == tag_ids::FAXFILLFUNC {
        let ptr_val = handle
            .fax_fill_func
            .unwrap_or(cabi_default_fax_fill_runs as *const () as usize)
            as *mut c_void;
        // SAFETY: Caller passes `*mut TIFFFaxFillFunc` output pointer.
        let out_ptr = unsafe { va.next_ptr() }.cast::<*mut c_void>().cast_mut();
        if !out_ptr.is_null() {
            // SAFETY: Caller guarantees non-null `out_ptr` is writable.
            unsafe { *out_ptr = ptr_val };
        }
        return 1;
    }
    let (is_ps_multi, ps_spp) = is_persample_multi_active(handle, tag);
    let CabiTiff {
        file, dir_cache, ..
    } = handle;
    let val_cow: Cow<'_, TagValue> = if defaulted {
        let Some(v) = file.get_field_defaulted(tag) else {
            return 0;
        };
        v
    } else {
        let Some(v) = file.get_field(tag) else {
            return 0;
        };
        v
    };

    if tag == tag_ids::COLORMAP || tag == tag_ids::TRANSFERFUNCTION {
        let bps = file
            .get_field_defaulted(tag_ids::BITSPERSAMPLE)
            .and_then(|v| v.first_u64())
            .and_then(|n| u16::try_from(n).ok())
            .unwrap_or(8);
        let n = 1usize.checked_shl(u32::from(bps.min(16))).unwrap_or(256);
        let data = tag_value_to_u16s(val_cow.as_ref());
        if data.len() < n {
            return 0;
        }
        let num_tables = if tag == tag_ids::COLORMAP || data.len() >= 3 * n {
            3usize
        } else {
            1usize
        };
        if num_tables == 3 && data.len() < 3 * n {
            return 0;
        }
        let dir_cache = dir_cache.ensure_inner_mut();
        dir_cache.mark_cached(tag);
        let arr_ref =
            dir_cache
                .split_u16_bufs
                .entry(tag)
                .or_insert([Vec::new(), Vec::new(), Vec::new()]);
        if arr_ref[0].len() != n
            || (num_tables != 1 && (arr_ref[1].len() != n || arr_ref[2].len() != n))
        {
            *arr_ref = if num_tables == 3 {
                [
                    data[..n].to_vec(),
                    data[n..2 * n].to_vec(),
                    data[2 * n..3 * n].to_vec(),
                ]
            } else {
                [data[..n].to_vec(), Vec::new(), Vec::new()]
            };
        }
        for plane in arr_ref.iter().take(num_tables) {
            // SAFETY: Caller supplies `num_tables` `const uint16_t**` output pointers.
            let out_ptr = unsafe { va.next_ptr() }.cast::<*const u16>().cast_mut();
            if !out_ptr.is_null() {
                // SAFETY: Caller guarantees non-null `out_ptr` is writable.
                unsafe { *out_ptr = plane.as_ptr() };
            }
        }
        return 1;
    }

    if tag == tag_ids::INKNAMES {
        let dir_cache = dir_cache.ensure_inner_mut();
        dir_cache.mark_cached(tag);
        let buf = dir_cache
            .strings
            .entry(tag)
            .or_insert_with(|| tag_value_to_cstr_bytes(val_cow.as_ref()));
        // SAFETY: `TIFFTAG_INKNAMES` `Get` takes ONLY `const char **`.
        let out_ptr = unsafe { va.next_ptr() }.cast::<*const c_char>().cast_mut();
        if !out_ptr.is_null() {
            // SAFETY: Caller guarantees non-null `out_ptr` is writable.
            unsafe { *out_ptr = buf.as_ptr().cast::<c_char>() };
        }
        return 1;
    }

    let eff_dt = effective_cabi_type(meta);
    if meta.pass_count {
        let dir_cache = dir_cache.ensure_inner_mut();
        // SAFETY: Reads `(count_out_ptr, data_out_ptr)`.
        let cnt_ptr = unsafe { va.next_ptr() }.cast_mut();
        // SAFETY: Reads `data_out_ptr`.
        let data_ptr = unsafe { va.next_ptr() }.cast_mut();

        if eff_dt == TiffDataType::Ascii {
            dir_cache.mark_cached(tag);
            let buf = dir_cache
                .strings
                .entry(tag)
                .or_insert_with(|| tag_value_to_cstr_bytes(val_cow.as_ref()));
            let len = buf.len();
            // SAFETY: Caller passes valid count/data output pointers matching `meta`.
            unsafe {
                if !cnt_ptr.is_null() {
                    if meta.setget_count_size == 2 {
                        *cnt_ptr.cast::<u16>() = u16::try_from(len).unwrap_or(u16::MAX);
                    } else {
                        *cnt_ptr.cast::<u32>() = u32::try_from(len).unwrap_or(u32::MAX);
                    }
                }
                if !data_ptr.is_null() {
                    *data_ptr.cast::<*const c_char>() = buf.as_ptr().cast::<c_char>();
                }
            }
            return 1;
        }

        let kind = cached_array_kind(eff_dt, meta.setget_size, false);
        let (len, ptr) = if let Some(arr) = dir_cache.arrays.get(&tag)
            && arr.kind() == kind
        {
            (arr.len(), arr.as_void_ptr())
        } else {
            let built = build_cached_array(kind, val_cow.as_ref());
            dir_cache.mark_cached(tag);
            let slot = dir_cache.arrays.entry(tag).insert_entry(built).into_mut();
            (slot.len(), slot.as_void_ptr())
        };
        // SAFETY: Caller passes valid typed output pointers matching `meta`.
        unsafe {
            if !cnt_ptr.is_null() {
                if meta.setget_count_size == 2 {
                    *cnt_ptr.cast::<u16>() = u16::try_from(len).unwrap_or(u16::MAX);
                } else {
                    *cnt_ptr.cast::<u32>() = u32::try_from(len).unwrap_or(u32::MAX);
                }
            }
            if !data_ptr.is_null() {
                *data_ptr.cast::<*const c_void>() = if len == 0 { std::ptr::null() } else { ptr };
            }
        }
        return 1;
    }

    if is_uint16_pair_tag(tag, meta) {
        let vals = tag_value_to_u16s(val_cow.as_ref());
        let v0 = vals.first().copied().unwrap_or(0);
        let v1 = vals.get(1).copied().unwrap_or(0);
        // SAFETY: Caller supplies two `*mut u16` pointers.
        unsafe {
            let p0 = va.next_ptr().cast::<u16>().cast_mut();
            let p1 = va.next_ptr().cast::<u16>().cast_mut();
            if !p0.is_null() {
                *p0 = v0;
            }
            if !p1.is_null() {
                *p1 = v1;
            }
        }
        return 1;
    }

    if eff_dt == TiffDataType::Ascii {
        let dir_cache = dir_cache.ensure_inner_mut();
        dir_cache.mark_cached(tag);
        let buf = dir_cache
            .strings
            .entry(tag)
            .or_insert_with(|| tag_value_to_cstr_bytes(val_cow.as_ref()));
        // SAFETY: Caller supplies `const char **` output pointer.
        let out_ptr = unsafe { va.next_ptr() }.cast::<*const c_char>().cast_mut();
        if !out_ptr.is_null() {
            // SAFETY: Caller guarantees non-null `out_ptr` is writable.
            unsafe { *out_ptr = buf.as_ptr().cast::<c_char>() };
        }
        return 1;
    }

    // Check `C0*` non-passcount array tags and `PERSAMPLE_MULTI` per-sample array tags.
    let is_c0_array = is_ps_multi
        || (!is_scalar_var_tag(tag)
            && (meta.read_count > 1 || meta.read_count == -1 || meta.write_count > 1));
    if is_c0_array {
        let dir_cache = dir_cache.ensure_inner_mut();
        let min_c0_len = if is_ps_multi {
            ps_spp.max(1)
        } else if meta.read_count > 1 {
            meta.read_count.cast_unsigned() as usize
        } else if meta.write_count > 1 {
            meta.write_count.cast_unsigned() as usize
        } else {
            1
        };
        // SAFETY: Caller supplies single `*mut *const T` output pointer.
        let out_ptr = unsafe { va.next_ptr() }.cast_mut();
        let kind = cached_array_kind(eff_dt, meta.setget_size, true);
        let ptr = if let Some(arr) = dir_cache.arrays.get(&tag)
            && arr.kind() == kind
            && arr.len() >= min_c0_len
        {
            arr.as_void_ptr()
        } else {
            let mut built = build_cached_array(kind, val_cow.as_ref());
            if is_ps_multi
                && eff_dt == TiffDataType::Double
                && let CachedArray::F64(raw) = built
            {
                let Some(padded) = try_pad_f64s_to_spp(raw, ps_spp, file.tracker()) else {
                    return 0;
                };
                built = CachedArray::F64(padded);
            }
            if built.len() < min_c0_len {
                return 0;
            }
            dir_cache.mark_cached(tag);
            let slot = dir_cache.arrays.entry(tag).insert_entry(built).into_mut();
            slot.as_void_ptr()
        };
        if !out_ptr.is_null() {
            // SAFETY: Non-null `out_ptr` is caller-provided writable `*mut *const T`.
            unsafe { *out_ptr.cast::<*const c_void>() = ptr };
        }
        return 1;
    }

    // Zero-allocation scalar output pointer (`*mut T`).
    // SAFETY: Caller provides single scalar output pointer matching `meta.data_type`.
    #[allow(clippy::cast_possible_truncation)]
    unsafe {
        let out_ptr = va.next_ptr().cast_mut();
        if out_ptr.is_null() {
            return 1;
        }
        match eff_dt {
            // `Ascii` already returned above.
            TiffDataType::Byte | TiffDataType::Undefined | TiffDataType::Ascii => {
                *out_ptr.cast::<u8>() = tag_value_first_u64(val_cow.as_ref()) as u8;
            }
            TiffDataType::SByte => {
                *out_ptr.cast::<i8>() = tag_value_first_i64(val_cow.as_ref()) as i8;
            }
            TiffDataType::Short => {
                *out_ptr.cast::<u16>() = tag_value_first_u64(val_cow.as_ref()) as u16;
            }
            TiffDataType::SShort => {
                *out_ptr.cast::<i16>() = tag_value_first_i64(val_cow.as_ref()) as i16;
            }
            TiffDataType::Long | TiffDataType::Ifd => {
                *out_ptr.cast::<u32>() = tag_value_first_u64(val_cow.as_ref()) as u32;
            }
            TiffDataType::SLong | TiffDataType::NoType => {
                *out_ptr.cast::<i32>() = tag_value_first_i64(val_cow.as_ref()) as i32;
            }
            TiffDataType::Long8 | TiffDataType::Ifd8 => {
                *out_ptr.cast::<u64>() = tag_value_first_u64(val_cow.as_ref());
            }
            TiffDataType::SLong8 => {
                *out_ptr.cast::<i64>() = tag_value_first_i64(val_cow.as_ref());
            }
            TiffDataType::Float => {
                *out_ptr.cast::<f32>() = tag_value_first_f64(val_cow.as_ref()) as f32;
            }
            TiffDataType::Double => {
                *out_ptr.cast::<f64>() = tag_value_first_f64(val_cow.as_ref());
            }
            TiffDataType::Rational | TiffDataType::SRational => {
                if meta.setget_size == 8 {
                    *out_ptr.cast::<f64>() = tag_value_first_f64(val_cow.as_ref());
                } else {
                    *out_ptr.cast::<f32>() = tag_value_first_f64(val_cow.as_ref()) as f32;
                }
            }
        }
    }
    1
}

/// Default internal `TIFFVSetMethod` stored in [`TiffTagMethods::vsetfield`].
///
/// # Safety
///
/// `tif` must be a live `*mut TIFF` handle and `ap` a valid target `va_list`.
pub(crate) unsafe extern "C" fn default_vsetfield(
    tif: *mut Tiff,
    tag: u32,
    ap: TiffVaList,
) -> c_int {
    catch_c(0, || {
        // SAFETY: `ap` is a valid C `va_list` forwarded by `TIFFVSetField`/`TIFFSetField`.
        let Some(mut va) = (unsafe { tiff_va_to_native(ap) }) else {
            return 0;
        };
        default_vsetfield_inner(tif, tag, &mut va)
    })
}

/// Default internal `TIFFVGetMethod` stored in [`TiffTagMethods::vgetfield`].
///
/// # Safety
///
/// `tif` must be a live `*mut TIFF` handle and `ap` a valid target `va_list`.
pub(crate) unsafe extern "C" fn default_vgetfield(
    tif: *mut Tiff,
    tag: u32,
    ap: TiffVaList,
) -> c_int {
    catch_c(0, || {
        // SAFETY: `ap` is a valid C `va_list` forwarded by `TIFFVGetField`/`TIFFGetField`.
        let Some(mut va) = (unsafe { tiff_va_to_native(ap) }) else {
            return 0;
        };
        default_vgetfield_inner(tif, tag, &mut va, false)
    })
}

/// Returns byte width of TIFF data type `dt` (`TIFFDataWidth(0)` returns `1` per `LibTIFF` ABI).
#[unsafe(no_mangle)]
pub extern "C" fn TIFFDataWidth(dt: TiffDataTypeRaw) -> c_int {
    catch_c(0, || {
        if dt.0 == 0 {
            return 1;
        }
        u16::try_from(dt.0)
            .ok()
            .and_then(TiffDataType::from_u16)
            .map_or(0, |d| c_int::from(d.byte_width()))
    })
}

/// Looks up field metadata by `tag` and `dt` (`0` / `TIFF_ANY` matches any type).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFindField(
    tif: *const Tiff,
    tag: u32,
    dt: TiffDataTypeRaw,
) -> *const TiffField {
    catch_c(ptr::null(), || {
        let want_dt = data_type_from_raw(dt);
        // SAFETY: Mutable borrow to lazily populate stable `FieldCache`.
        let Some(handle) = (unsafe { borrow_tif_mut(tif.cast_mut()) }) else {
            return ptr::null();
        };
        if let Some(cf) = handle.field_cache.find_exact(tag, want_dt.as_u16()) {
            return cf.as_tiff_field_ptr();
        }
        let domain = handle.active_domain;
        let reg = handle.file_ref().field_registry();
        let info_opt = reg
            .find_field_in(domain, tag, Some(want_dt))
            .or_else(|| match domain {
                FieldDomain::Main => None,
                _ => reg.find_field(tag, Some(want_dt)),
            })
            .cloned();
        info_opt.map_or(ptr::null(), |info| handle.field_cache.get_or_insert(&info))
    })
}

/// Looks up field metadata by `tag`, emitting an error and returning null when unknown.
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldWithTag(tif: *const Tiff, tag: u32) -> *const TiffField {
    catch_c(ptr::null(), || {
        // SAFETY: Delegates to `TIFFFindField`.
        let ptr = unsafe { TIFFFindField(tif, tag, TiffDataTypeRaw(0)) };
        if ptr.is_null() {
            emit_tif_error(
                tif.cast_mut(),
                "TIFFFieldWithTag",
                "Internal error, unknown tag 0x%s",
                &[&format!("{tag:x}")],
            );
        }
        ptr
    })
}

/// Looks up field metadata by exact ASCII field `name`.
///
/// # Safety
///
/// `tif` must be null or live; `field_name` must be null or a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldWithName(
    tif: *const Tiff,
    field_name: *const c_char,
) -> *const TiffField {
    catch_c(ptr::null(), || {
        // SAFETY: Caller guarantees `field_name` is null or valid C string.
        let Some(name) = (unsafe { cstr_to_string(field_name) }) else {
            return ptr::null();
        };
        // SAFETY: Mutable borrow to lazily populate `FieldCache`.
        let Some(handle) = (unsafe { borrow_tif_mut(tif.cast_mut()) }) else {
            return ptr::null();
        };
        let domain = handle.active_domain;
        let reg = handle.file_ref().field_registry();
        let info_opt = reg
            .field_with_name_in(domain, &name)
            .ok()
            .or_else(|| match domain {
                FieldDomain::Main => None,
                _ => reg.field_with_name(&name).ok(),
            })
            .cloned();
        if let Some(info) = info_opt {
            handle.field_cache.get_or_insert_by_name(&info)
        } else {
            emit_tif_error(
                tif.cast_mut(),
                "TIFFFieldWithName",
                "Internal error, unknown tag %s",
                &[&name],
            );
            ptr::null()
        }
    })
}

/// Returns numeric tag ID from `fld`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldTag(fld: *const TiffField) -> u32 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(0, |f| f.tag)
    })
}

/// Returns ASCII field name from `fld`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldName(fld: *const TiffField) -> *const c_char {
    catch_c(ptr::null(), || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(ptr::null(), |f| f.name_cstr.as_ptr())
    })
}

/// Returns `TIFFDataType` discriminant from `fld`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldDataType(fld: *const TiffField) -> TiffDataTypeRaw {
    catch_c(TiffDataTypeRaw(0), || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(TiffDataTypeRaw(0), CabiField::as_tiff_data_type_raw)
    })
}

/// Returns `field_readcount` from `fld`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldReadCount(fld: *const TiffField) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(0, |f| c_int::from(f.read_count))
    })
}

/// Returns `field_writecount` from `fld`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldWriteCount(fld: *const TiffField) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(0, |f| c_int::from(f.write_count))
    })
}

/// Returns `1` if `fld` passes an explicit count argument in `TIFFGetField`/`TIFFSetField`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldPassCount(fld: *const TiffField) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(0, |f| c_int::from(f.pass_count))
    })
}

/// Returns `1` if `fld` was auto-registered as an anonymous unknown tag.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldIsAnonymous(fld: *const TiffField) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(0, |f| c_int::from(f.is_anonymous))
    })
}

/// Returns the element size in bytes expected by `TIFFGetField`/`TIFFSetField`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldSetGetSize(fld: *const TiffField) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }.map_or(0, |f| c_int::try_from(f.setget_size).unwrap_or(0))
    })
}

/// Returns the count argument byte size (`0`, `2`, or `4`) expected by `TIFFGetField`/`TIFFSetField`.
///
/// # Safety
///
/// `fld` must be null or a live `*const TIFFField`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFieldSetGetCountSize(fld: *const TiffField) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `fld` is null or valid `CabiField`.
        unsafe { borrow_field(fld) }
            .map_or(0, |f| c_int::try_from(f.setget_count_size).unwrap_or(0))
    })
}

fn collect_active_custom_tags(handle: &CabiTiff) -> Vec<u32> {
    let file = handle.file_ref();
    let mut tags: Vec<u32> = file
        .field_registry()
        .fields_for_domain(handle.active_domain)
        .filter(|fi| (fi.bit_pos == 65 || fi.is_anonymous) && file.has_field(fi.tag))
        .map(|fi| fi.tag)
        .collect();
    tags.sort_unstable();
    tags.dedup();
    tags
}

/// Returns the number of custom/anonymous tags set in the active directory of `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetTagListCount(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| {
            c_int::try_from(collect_active_custom_tags(h).len()).unwrap_or(0)
        })
    })
}

/// Returns the `tag_index`-th custom/anonymous tag ID set in the active directory (`u32::MAX` if invalid).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetTagListEntry(tif: *const Tiff, tag_index: c_int) -> u32 {
    catch_c(u32::MAX, || {
        let Ok(idx) = usize::try_from(tag_index) else {
            return u32::MAX;
        };
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }
            .and_then(|h| collect_active_custom_tags(h).get(idx).copied())
            .unwrap_or(u32::MAX)
    })
}

fn select_template_field(
    full: &FieldRegistry,
    dt: TiffDataType,
    rc: i16,
    wc: i16,
    pc: bool,
) -> FieldInfo {
    let all = full.all_fields();
    if let Some(exact) = all.iter().find(|f| {
        f.data_type == dt
            && f.read_count.to_c_i16() == rc
            && f.write_count.to_c_i16() == wc
            && f.pass_count == pc
    }) {
        return exact.clone();
    }
    if let Some(same_dt_pc) = all.iter().find(|f| f.data_type == dt && f.pass_count == pc) {
        return same_dt_pc.clone();
    }
    all.iter()
        .find(|f| f.pass_count == pc && f.read_count.to_c_i16() == rc)
        .cloned()
        .unwrap_or_else(|| all[0].clone())
}

/// Merges `n` custom [`TiffFieldInfo`] descriptors into `tif` (`0` on ok, `-1` on err).
///
/// # Safety
///
/// `tif` must be null or live; if `n > 0`, `info` must point to `n` valid [`TiffFieldInfo`] items.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFMergeFieldInfo(
    tif: *mut Tiff,
    info: *const TiffFieldInfo,
    n: u32,
) -> c_int {
    catch_c(-1, || {
        // SAFETY: Exclusive borrow of `tif` for mutation.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        if n == 0 {
            return 0;
        }
        let n_usize = n as usize;
        let max_elem = std::mem::size_of::<TiffFieldInfo>()
            .max(std::mem::size_of::<FieldInfo>())
            .max(std::mem::size_of::<CabiField>());
        let max_bytes = n_usize.saturating_mul(max_elem);
        if info.is_null() || max_bytes > (isize::MAX as usize) {
            return -1;
        }
        let cb_u64 = (n_usize * std::mem::size_of::<FieldInfo>()) as u64;
        let Ok(merge_guard) = handle.file_ref().tracker().try_alloc(cb_u64) else {
            return -1;
        };
        let mut core_fields = Vec::new();
        let mut cabi_fields = Vec::new();
        if core_fields.try_reserve_exact(n_usize).is_err()
            || cabi_fields.try_reserve_exact(n_usize).is_err()
        {
            return -1;
        }
        // SAFETY: Caller guarantees `info` holds `n` readable `TiffFieldInfo` entries (`<= isize::MAX` bytes).
        let slice = unsafe { std::slice::from_raw_parts(info, n_usize) };
        let template_reg = FieldRegistry::full();
        let domain = handle.active_domain;

        for item in slice {
            let dt = data_type_from_raw(item.field_type);
            let pc = item.field_passcount != 0;
            // SAFETY: Caller guarantees `item.field_name` is null or a valid NUL-terminated C string.
            let name = unsafe { cstr_to_string(item.field_name) }
                .unwrap_or_else(|| format!("Tag {}", item.field_tag));
            let mut fi = select_template_field(
                &template_reg,
                dt,
                item.field_readcount,
                item.field_writecount,
                pc,
            );
            fi.tag = item.field_tag;
            fi.name = "";
            fi.owned_name = Some(name.clone());
            fi.data_type = dt;
            if let Some(rc) =
                crate::core_bridge::raster::FieldCount::from_c_i16(item.field_readcount)
            {
                fi.read_count = rc;
            }
            if let Some(wc) =
                crate::core_bridge::raster::FieldCount::from_c_i16(item.field_writecount)
            {
                fi.write_count = wc;
            }
            fi.pass_count = pc;
            fi.bit_pos = item.field_bit;
            fi.ok_to_change = item.field_oktochange != 0;
            fi.domain = domain;
            fi.is_anonymous = false;

            let sgs = if dt == TiffDataType::NoType {
                fi.setget_size().max(1)
            } else if matches!(dt, TiffDataType::Rational | TiffDataType::SRational) {
                4
            } else {
                usize::from(dt.byte_width()).max(1)
            };
            let sgcs = if !pc {
                0
            } else if item.field_readcount == -3 || item.field_writecount == -3 {
                4
            } else {
                2
            };
            cabi_fields.push(CabiField {
                tag: item.field_tag,
                name_cstr: to_cstring_lossy(&name),
                data_type: dt,
                read_count: item.field_readcount,
                write_count: item.field_writecount,
                pass_count: pc,
                is_anonymous: false,
                ok_to_change: item.field_oktochange != 0,
                setget_size: sgs,
                setget_count_size: sgcs,
            });
            core_fields.push(fi);
        }
        drop(merge_guard);

        let _ = handle.file_mut().merge_field_info(&core_fields);
        for cf in cabi_fields {
            let cf_tag = cf.tag;
            let _ = handle.field_cache.upsert_custom(cf);
            handle.dir_cache.invalidate_tag(cf_tag);
            handle.hot_scalars.invalidate(cf_tag);
        }
        0
    })
}

/// Returns the static EXIF field array descriptor (`_TIFFGetExifFields`).
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFGetExifFields() -> *const TiffFieldArray {
    catch_c(ptr::null(), || {
        let storage =
            EXIF_FIELD_ARRAY.get_or_init(|| build_static_field_array(FieldDomain::Exif, 1));
        (&raw const storage.hdr).cast::<TiffFieldArray>()
    })
}

/// Returns the static GPS field array descriptor (`_TIFFGetGpsFields`).
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFGetGpsFields() -> *const TiffFieldArray {
    catch_c(ptr::null(), || {
        let storage = GPS_FIELD_ARRAY.get_or_init(|| build_static_field_array(FieldDomain::Gps, 2));
        (&raw const storage.hdr).cast::<TiffFieldArray>()
    })
}

/// Returns mutable access to the per-handle `TIFFTagMethods` hook table.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFAccessTagMethods(tif: *mut Tiff) -> *mut TiffTagMethods {
    catch_c(ptr::null_mut(), || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        unsafe { borrow_tif_mut(tif) }.map_or(ptr::null_mut(), |h| &raw mut h.tag_methods)
    })
}

/// Registers a global C directory tag extender callback, returning the previous callback.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFSetTagExtender(extender: TiffExtendProc) -> TiffExtendProc {
    catch_c(None, || {
        crate::handle::anchor_bridge();
        let _ = core::hint::black_box(&crate::handle::LIBTIFF_BRIDGE_ANCHORS);
        let new_ptr = match extender {
            Some(f) => f as *mut std::ffi::c_void,
            None => std::ptr::null_mut(),
        };
        let prev = GLOBAL_C_TAG_EXTENDER.swap(new_ptr, std::sync::atomic::Ordering::AcqRel);
        if prev.is_null() {
            None
        } else {
            // SAFETY: `prev` was stored from a non-null `TiffExtendProc` (`unsafe extern "C" fn(*mut Tiff)`).
            Some(unsafe {
                std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(*mut Tiff)>(prev)
            })
        }
    })
}

/// Sets a tag or codec pseudo-tag from a C `va_list` (`TIFFVSetField`).
///
/// # Safety
///
/// `tif` must be null or live; `ap` must match the field's `<tiffio.h>` arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFVSetField(tif: *mut Tiff, tag: u32, ap: TiffVaList) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let hook = unsafe { borrow_tif(tif) }.and_then(|h| h.tag_methods.vsetfield);
        match hook {
            Some(func) => {
                // SAFETY: `tag_methods.vsetfield` takes `(tif, tag, ap)`.
                unsafe { func(tif, tag, ap) }
            }
            None => 0,
        }
    })
}

/// Queries an explicitly set tag into a C `va_list` (`TIFFVGetField`).
///
/// # Safety
///
/// `tif` must be null or live; `ap` must match the field's `<tiffio.h>` output pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFVGetField(tif: *mut Tiff, tag: u32, ap: TiffVaList) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let hook = unsafe { borrow_tif(tif) }.and_then(|h| h.tag_methods.vgetfield);
        match hook {
            Some(func) => {
                // SAFETY: `tag_methods.vgetfield` takes `(tif, tag, ap)`.
                unsafe { func(tif, tag, ap) }
            }
            None => 0,
        }
    })
}

/// Queries a tag or its canonical default into a C `va_list` (`TIFFVGetFieldDefaulted`).
///
/// # Safety
///
/// `tif` must be null or live; `ap` must match the field's `<tiffio.h>` output pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFVGetFieldDefaulted(tif: *mut Tiff, tag: u32, ap: TiffVaList) -> c_int {
    catch_c(0, || {
        // SAFETY: Extract native `va_list` from caller's `TiffVaList`.
        let Some(mut va) = (unsafe { tiff_va_to_native(ap) }) else {
            return 0;
        };
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        if let Some(hook) = handle.tag_methods.vgetfield
            && !std::ptr::fn_addr_eq(
                hook,
                default_vgetfield as unsafe extern "C" fn(*mut Tiff, u32, TiffVaList) -> c_int,
            )
            && {
                let mut copy = va;
                // SAFETY: Custom `vgetfield` hook inspects explicit/custom fields on a copy first.
                with_tiff_va(&mut copy, |ap_arg| unsafe { hook(tif, tag, ap_arg) }) != 0
            }
        {
            return 1;
        }
        default_vgetfield_inner(tif, tag, &mut va, true)
    })
}

// SAFETY: `ap` must be null or point to a `NativeVaList` initialized by the variadic trampoline.
unsafe fn dispatch_set_field_va(tif: *mut Tiff, tag: u32, ap: *mut NativeVaList) -> c_int {
    catch_c(0, || {
        if ap.is_null() {
            return 0;
        }
        // SAFETY: Caller guarantees `tif` is null or an exclusively borrowed live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.tag_methods.vsetfield {
            Some(func)
                if std::ptr::fn_addr_eq(
                    func,
                    default_vsetfield as unsafe extern "C" fn(*mut Tiff, u32, TiffVaList) -> c_int,
                ) =>
            {
                // SAFETY: Variadic trampoline initializes `ap` on stack.
                default_vsetfield_inner_handle(handle, tif, tag, unsafe { &mut *ap })
            }
            Some(func) => {
                // SAFETY: Variadic trampoline initializes `ap` on stack.
                let mut va = unsafe { *ap };
                let rc = with_tiff_va(&mut va, |ap_arg| {
                    // SAFETY: Custom `vsetfield` hook takes `(tif, tag, ap_arg)`.
                    unsafe { func(tif, tag, ap_arg) }
                });
                // SAFETY: Write updated cursor back to `ap`.
                unsafe { *ap = va };
                rc
            }
            None => 0,
        }
    })
}

// SAFETY: `ap` must be null or point to a `NativeVaList` initialized by the variadic trampoline.
unsafe fn dispatch_get_field_va(
    tif: *mut Tiff,
    tag: u32,
    ap: *mut NativeVaList,
    defaulted: bool,
) -> c_int {
    catch_c(0, || {
        if ap.is_null() {
            return 0;
        }
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        match handle.tag_methods.vgetfield {
            Some(func)
                if std::ptr::fn_addr_eq(
                    func,
                    default_vgetfield as unsafe extern "C" fn(*mut Tiff, u32, TiffVaList) -> c_int,
                ) =>
            {
                // SAFETY: Variadic trampoline initializes `ap` on stack.
                default_vgetfield_inner(tif, tag, unsafe { &mut *ap }, defaulted)
            }
            Some(func) => {
                // SAFETY: Variadic trampoline initializes `ap` on stack.
                let mut va = unsafe { *ap };
                if defaulted {
                    let mut copy = va;
                    let explicit_ok = with_tiff_va(&mut copy, |ap_arg| {
                        // SAFETY: Custom `vgetfield` hook inspects explicit fields first.
                        unsafe { func(tif, tag, ap_arg) }
                    });
                    if explicit_ok != 0 {
                        // SAFETY: Advance `ap` past any arguments consumed by the custom hook.
                        unsafe { *ap = copy };
                        return 1;
                    }
                    let rc = default_vgetfield_inner(tif, tag, &mut va, true);
                    // SAFETY: Write updated cursor back to `ap`.
                    unsafe { *ap = va };
                    return rc;
                }
                let rc = with_tiff_va(&mut va, |ap_arg| {
                    // SAFETY: Custom `vgetfield` hook takes `(tif, tag, ap_arg)`.
                    unsafe { func(tif, tag, ap_arg) }
                });
                // SAFETY: Write updated cursor back to `ap`.
                unsafe { *ap = va };
                rc
            }
            None => {
                if defaulted {
                    // SAFETY: Variadic trampoline initializes `ap` on stack.
                    default_vgetfield_inner(tif, tag, unsafe { &mut *ap }, true)
                } else {
                    0
                }
            }
        }
    })
}

unsafe extern "C" fn tiff_set_field_dispatch(
    tif: *mut Tiff,
    tag: u32,
    ap: *mut NativeVaList,
) -> c_int {
    // SAFETY: Trampoline initializes `ap` for `TIFFSetField`.
    unsafe { dispatch_set_field_va(tif, tag, ap) }
}

unsafe extern "C" fn tiff_get_field_dispatch(
    tif: *mut Tiff,
    tag: u32,
    ap: *mut NativeVaList,
) -> c_int {
    if !tif.is_null() && !ap.is_null() {
        // SAFETY: Caller guarantees non-null `tif` is a live `CabiTiff` and `ap` is initialized.
        let handle = unsafe { &*tif.cast::<CabiTiff>() };
        if handle.hot_fast_eligible_get()
            && let Some((slot, val)) = handle.hot_scalars.fast_get_explicit(tag)
        {
            // SAFETY: `ap` is initialized and caller provides scalar output ptr for `slot`.
            unsafe { write_hot_scalar_slot(&mut *ap, slot, val) };
            return 1;
        }
    }
    // SAFETY: Trampoline initializes `ap` for `TIFFGetField`.
    unsafe { dispatch_get_field_va(tif, tag, ap, false) }
}

unsafe extern "C" fn tiff_get_field_defaulted_dispatch(
    tif: *mut Tiff,
    tag: u32,
    ap: *mut NativeVaList,
) -> c_int {
    if !tif.is_null() && !ap.is_null() {
        // SAFETY: Caller guarantees non-null `tif` is a live `CabiTiff` and `ap` is initialized.
        let handle = unsafe { &*tif.cast::<CabiTiff>() };
        if handle.hot_fast_eligible_get()
            && let Some((slot, val)) = handle.hot_scalars.fast_get_defaulted(tag)
        {
            // SAFETY: `ap` is initialized and caller provides scalar output ptr for `slot`.
            unsafe { write_hot_scalar_slot(&mut *ap, slot, val) };
            return 1;
        }
    }
    // SAFETY: Trampoline initializes `ap` for `TIFFGetFieldDefaulted`.
    unsafe { dispatch_get_field_va(tif, tag, ap, true) }
}

define_c_variadic_fn!(pub fn TIFFSetField(fixed = 2) -> c_int => tiff_set_field_dispatch;);
define_c_variadic_fn!(pub fn TIFFGetField(fixed = 2) -> c_int => tiff_get_field_dispatch;);
define_c_variadic_fn!(pub fn TIFFGetFieldDefaulted(fixed = 2) -> c_int => tiff_get_field_defaulted_dispatch;);

/// Removes `tag` from the active writable directory (`1` on ok, `0` on fail).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFUnsetField(tif: *mut Tiff, tag: u32) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        invalidate_tag_and_dependents(handle, tag);
        handle.direct_strips.clear();
        handle.direct_tiles.clear();
        handle.hot_scalars.invalidate(tag);
        if tag == tag_ids::PERSAMPLE {
            handle.persample_multi = false;
            handle.hot_scalars.clear();
        }
        if tag == tag_ids::FAXFILLFUNC {
            handle.fax_fill_func = None;
            let _ = handle.file_mut().set_fax_fill_func(None);
        }
        let removed = handle.file_mut().unset_field(tag);
        if removed {
            handle.dir_dirty = true;
            handle.tag_list_dirty = true;
            return 1;
        }
        c_int::from(lookup_field_meta_from_handle(handle, tag).is_some())
    })
}

/// Prints a formatted summary of the active directory to C `FILE*` stream `fd`.
///
/// # Safety
///
/// `tif` must be null or live; `fd` must be null or a valid open C `FILE*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFPrintDirectory(tif: *mut Tiff, fd: *mut CFile, flags: c_long) {
    catch_c((), || {
        if fd.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `tif` is null or live.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return;
        };
        let mut out = String::new();
        #[allow(clippy::cast_possible_truncation)]
        let pf = PrintFlags::from_bits(flags.cast_unsigned() as u32);
        let _ = handle.file_ref().print_directory(&mut out, pf);
        // SAFETY: Caller guarantees `fd` is a valid open `FILE*`.
        unsafe { c_fwrite_and_flush(fd, out.as_bytes()) };
        if let Some(print_hook) = handle.tag_methods.printdir {
            // SAFETY: Registered `TIFFPrintMethod` accepts `(tif, fd, flags)`.
            unsafe { print_hook(tif, fd, flags) };
        }
    });
}

/// Rewrites an individual field on disk (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or live; `data` must be null or valid for `count` elements of `in_datatype`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _TIFFRewriteField(
    tif: *mut Tiff,
    tag: u16,
    in_datatype: TiffDataTypeRaw,
    count: TmsizeT,
    data: *mut c_void,
) -> c_int {
    catch_c(0, || {
        if count < 0 || (count > 0 && data.is_null()) {
            return 0;
        }
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        let dt = data_type_from_raw(in_datatype);
        let sgs = usize::from(dt.byte_width()).max(1);
        let Some(val) = read_c_array_tag_value(
            dt,
            sgs,
            count.cast_unsigned(),
            data,
            Some(handle.file_ref().tracker()),
        ) else {
            return 0;
        };
        invalidate_tag_and_dependents(handle, u32::from(tag));
        handle.direct_strips.clear();
        handle.direct_tiles.clear();
        handle.hot_scalars.invalidate(u32::from(tag));
        handle.hot_set_eligible = false;
        let file = handle.file_mut();
        if let Err(e) = file.set_field(u32::from(tag), val) {
            emit_tif_error(tif, "_TIFFRewriteField", &e.to_string(), &[]);
            return 0;
        }
        match handle.file_mut().checkpoint_directory() {
            Ok(_) => 1,
            Err(e) => {
                emit_tif_error(tif, "_TIFFRewriteField", &e.to_string(), &[]);
                0
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_field_conversion_and_dispatch_edge_paths() {
        assert_eq!(
            effective_cabi_type(FieldMeta {
                data_type: TiffDataType::NoType,
                read_count: 1,
                write_count: 1,
                pass_count: false,
                setget_size: 2,
                setget_count_size: 0,
            }),
            TiffDataType::Short
        );
        assert_eq!(
            effective_cabi_type(FieldMeta {
                data_type: TiffDataType::NoType,
                read_count: 1,
                write_count: 1,
                pass_count: false,
                setget_size: 4,
                setget_count_size: 0,
            }),
            TiffDataType::Long
        );
        assert_eq!(
            effective_cabi_type(FieldMeta {
                data_type: TiffDataType::NoType,
                read_count: 1,
                write_count: 1,
                pass_count: false,
                setget_size: 1,
                setget_count_size: 0,
            }),
            TiffDataType::Byte
        );
        assert_eq!(
            effective_cabi_type(FieldMeta {
                data_type: TiffDataType::NoType,
                read_count: 1,
                write_count: 1,
                pass_count: false,
                setget_size: 99,
                setget_count_size: 0,
            }),
            TiffDataType::NoType
        );

        // SAFETY: Reads null `TiffFieldArray` safely.
        assert_eq!(
            unsafe { merge_c_field_array(ptr::null_mut(), ptr::null()) },
            FieldDomain::Main
        );
        assert_eq!(parse_multi_nul_slice(&[]), Vec::<String>::new());
        assert_eq!(parse_multi_nul_slice(&[0]), Vec::<String>::new());
        let reg = FieldRegistry::full();
        let core_reg = FieldRegistry::libtiff_core();
        for dt in [
            TiffDataType::NoType,
            TiffDataType::Byte,
            TiffDataType::Ascii,
            TiffDataType::Short,
            TiffDataType::Long,
            TiffDataType::Rational,
            TiffDataType::SByte,
            TiffDataType::Undefined,
            TiffDataType::SShort,
            TiffDataType::SLong,
            TiffDataType::SRational,
            TiffDataType::Float,
            TiffDataType::Double,
            TiffDataType::Ifd,
            TiffDataType::Long8,
            TiffDataType::SLong8,
            TiffDataType::Ifd8,
        ] {
            let _ = select_template_field(&reg, dt, 99, 99, false);
            let _ = select_template_field(&core_reg, dt, 99, 99, false);
        }

        // Cover all TagValue conversions + fallbacks
        let r = Rational::new(1, 2);
        let sr = SRational::new(-1, 2);
        assert_eq!(tag_value_to_u8s(&TagValue::Bytes(vec![1])), [1]);
        assert_eq!(tag_value_to_u8s(&TagValue::SBytes(vec![-1])), [255]);
        assert_eq!(tag_value_to_u8s(&TagValue::Undefined(vec![2])), [2]);
        assert_eq!(tag_value_to_u8s(&TagValue::Ascii("a".into())), b"a");
        assert_eq!(tag_value_to_u8s(&TagValue::Shorts(vec![0x0102])), [2]);
        assert_eq!(tag_value_to_u8s(&TagValue::SShorts(vec![-2])), [254]);
        assert_eq!(tag_value_to_u8s(&TagValue::Longs(vec![0x0102])), [2]);
        assert_eq!(tag_value_to_u8s(&TagValue::Ifds(vec![3])), [3]);
        assert_eq!(tag_value_to_u8s(&TagValue::SLongs(vec![-3])), [253]);
        assert_eq!(tag_value_to_u8s(&TagValue::Long8s(vec![4])), [4]);
        assert_eq!(tag_value_to_u8s(&TagValue::Ifd8s(vec![5])), [5]);
        assert_eq!(tag_value_to_u8s(&TagValue::SLong8s(vec![-5])), [251]);
        assert!(tag_value_to_u8s(&TagValue::Doubles(vec![1.0])).is_empty());

        assert_eq!(tag_value_to_i8s(&TagValue::Bytes(vec![255])), [-1]);
        assert_eq!(tag_value_to_i8s(&TagValue::Undefined(vec![254])), [-2]);
        assert_eq!(tag_value_to_i8s(&TagValue::Shorts(vec![253])), [-3]);
        assert_eq!(tag_value_to_i8s(&TagValue::SShorts(vec![-4])), [-4]);
        assert_eq!(tag_value_to_i8s(&TagValue::Longs(vec![252])), [-4]);
        assert_eq!(tag_value_to_i8s(&TagValue::Ifds(vec![251])), [-5]);
        assert_eq!(tag_value_to_i8s(&TagValue::SLongs(vec![-5])), [-5]);
        assert_eq!(tag_value_to_i8s(&TagValue::Long8s(vec![6])), [6]);
        assert_eq!(tag_value_to_i8s(&TagValue::Ifd8s(vec![7])), [7]);
        assert_eq!(tag_value_to_i8s(&TagValue::SLong8s(vec![-7])), [-7]);
        assert!(tag_value_to_i8s(&TagValue::Ascii("x".into())).is_empty());

        assert_eq!(tag_value_to_u16s(&TagValue::SShorts(vec![-1])), [u16::MAX]);
        assert_eq!(tag_value_to_u16s(&TagValue::Bytes(vec![3])), [3]);
        assert_eq!(tag_value_to_u16s(&TagValue::SBytes(vec![-1])), [u16::MAX]);
        assert_eq!(tag_value_to_u16s(&TagValue::Undefined(vec![4])), [4]);
        assert_eq!(tag_value_to_u16s(&TagValue::Longs(vec![4])), [4]);
        assert_eq!(tag_value_to_u16s(&TagValue::Ifds(vec![6])), [6]);
        assert_eq!(
            tag_value_to_u16s(&TagValue::SLongs(vec![-2])),
            [u16::MAX - 1]
        );
        assert_eq!(tag_value_to_u16s(&TagValue::Long8s(vec![5])), [5]);
        assert_eq!(tag_value_to_u16s(&TagValue::Ifd8s(vec![7])), [7]);
        assert_eq!(
            tag_value_to_u16s(&TagValue::SLong8s(vec![-3])),
            [u16::MAX - 2]
        );
        assert!(tag_value_to_u16s(&TagValue::Doubles(vec![1.0])).is_empty());

        assert_eq!(tag_value_to_i16s(&TagValue::Shorts(vec![u16::MAX])), [-1]);
        assert_eq!(tag_value_to_i16s(&TagValue::Bytes(vec![2])), [2]);
        assert_eq!(tag_value_to_i16s(&TagValue::Undefined(vec![2])), [2]);
        assert_eq!(tag_value_to_i16s(&TagValue::SBytes(vec![-2])), [-2]);
        assert_eq!(tag_value_to_i16s(&TagValue::Longs(vec![3])), [3]);
        assert_eq!(tag_value_to_i16s(&TagValue::Ifds(vec![4])), [4]);
        assert_eq!(tag_value_to_i16s(&TagValue::SLongs(vec![-3])), [-3]);
        assert_eq!(tag_value_to_i16s(&TagValue::Long8s(vec![4])), [4]);
        assert_eq!(tag_value_to_i16s(&TagValue::Ifd8s(vec![5])), [5]);
        assert_eq!(tag_value_to_i16s(&TagValue::SLong8s(vec![-4])), [-4]);
        assert!(tag_value_to_i16s(&TagValue::Doubles(vec![1.0])).is_empty());

        assert_eq!(tag_value_to_u32s(&TagValue::SLongs(vec![-1])), [u32::MAX]);
        assert_eq!(tag_value_to_u32s(&TagValue::Shorts(vec![5])), [5]);
        assert_eq!(
            tag_value_to_u32s(&TagValue::SShorts(vec![-2])),
            [u32::MAX - 1]
        );
        assert_eq!(tag_value_to_u32s(&TagValue::Bytes(vec![6])), [6]);
        assert_eq!(tag_value_to_u32s(&TagValue::Undefined(vec![7])), [7]);
        assert_eq!(
            tag_value_to_u32s(&TagValue::SBytes(vec![-3])),
            [u32::MAX - 2]
        );
        assert_eq!(tag_value_to_u32s(&TagValue::Ifds(vec![8])), [8]);
        assert_eq!(tag_value_to_u32s(&TagValue::Long8s(vec![7])), [7]);
        assert_eq!(tag_value_to_u32s(&TagValue::Ifd8s(vec![8])), [8]);
        assert_eq!(
            tag_value_to_u32s(&TagValue::SLong8s(vec![-4])),
            [u32::MAX - 3]
        );
        assert!(tag_value_to_u32s(&TagValue::Doubles(vec![1.0])).is_empty());

        assert_eq!(tag_value_to_i32s(&TagValue::Longs(vec![u32::MAX])), [-1]);
        assert_eq!(tag_value_to_i32s(&TagValue::Ifds(vec![9])), [9]);
        assert_eq!(tag_value_to_i32s(&TagValue::Shorts(vec![2])), [2]);
        assert_eq!(tag_value_to_i32s(&TagValue::SShorts(vec![-2])), [-2]);
        assert_eq!(tag_value_to_i32s(&TagValue::Bytes(vec![3])), [3]);
        assert_eq!(tag_value_to_i32s(&TagValue::Undefined(vec![3])), [3]);
        assert_eq!(tag_value_to_i32s(&TagValue::SBytes(vec![-3])), [-3]);
        assert_eq!(tag_value_to_i32s(&TagValue::Long8s(vec![4])), [4]);
        assert_eq!(tag_value_to_i32s(&TagValue::Ifd8s(vec![5])), [5]);
        assert_eq!(tag_value_to_i32s(&TagValue::SLong8s(vec![-4])), [-4]);
        assert!(tag_value_to_i32s(&TagValue::Doubles(vec![1.0])).is_empty());

        assert_eq!(tag_value_to_u64s(&TagValue::Longs(vec![9])), [9]);
        assert_eq!(tag_value_to_u64s(&TagValue::Ifds(vec![10])), [10]);
        assert_eq!(tag_value_to_u64s(&TagValue::Ifd8s(vec![11])), [11]);
        assert_eq!(tag_value_to_u64s(&TagValue::SLong8s(vec![-1])), [u64::MAX]);
        assert_eq!(
            tag_value_to_u64s(&TagValue::SLongs(vec![-2])),
            [u64::MAX - 1]
        );
        assert_eq!(tag_value_to_u64s(&TagValue::Shorts(vec![8])), [8]);
        assert_eq!(
            tag_value_to_u64s(&TagValue::SShorts(vec![-3])),
            [u64::MAX - 2]
        );
        assert_eq!(tag_value_to_u64s(&TagValue::Bytes(vec![4])), [4]);
        assert_eq!(tag_value_to_u64s(&TagValue::Undefined(vec![5])), [5]);
        assert_eq!(
            tag_value_to_u64s(&TagValue::SBytes(vec![-4])),
            [u64::MAX - 3]
        );
        assert!(tag_value_to_u64s(&TagValue::Doubles(vec![1.0])).is_empty());

        assert_eq!(tag_value_to_i64s(&TagValue::Long8s(vec![u64::MAX])), [-1]);
        assert_eq!(tag_value_to_i64s(&TagValue::Ifd8s(vec![12])), [12]);
        assert_eq!(tag_value_to_i64s(&TagValue::Ifds(vec![13])), [13]);
        assert_eq!(tag_value_to_i64s(&TagValue::SLongs(vec![-3])), [-3]);
        assert_eq!(tag_value_to_i64s(&TagValue::Longs(vec![5])), [5]);
        assert_eq!(tag_value_to_i64s(&TagValue::SShorts(vec![-6])), [-6]);
        assert_eq!(tag_value_to_i64s(&TagValue::Shorts(vec![6])), [6]);
        assert_eq!(tag_value_to_i64s(&TagValue::SBytes(vec![-7])), [-7]);
        assert_eq!(tag_value_to_i64s(&TagValue::Bytes(vec![7])), [7]);
        assert_eq!(tag_value_to_i64s(&TagValue::Undefined(vec![8])), [8]);
        assert!(tag_value_to_i64s(&TagValue::Doubles(vec![1.0])).is_empty());

        assert_eq!(tag_value_to_f32s(&TagValue::Doubles(vec![1.5])), [1.5]);
        assert_eq!(tag_value_to_f32s(&TagValue::Rationals(vec![r])), [0.5]);
        assert_eq!(tag_value_to_f32s(&TagValue::SRationals(vec![sr])), [-0.5]);
        assert_eq!(tag_value_to_f32s(&TagValue::Bytes(vec![2])), [2.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::Undefined(vec![3])), [3.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::SBytes(vec![-2])), [-2.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::Shorts(vec![4])), [4.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::SShorts(vec![-4])), [-4.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::Longs(vec![1])), [1.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::Ifds(vec![2])), [2.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::SLongs(vec![-5])), [-5.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::Long8s(vec![6])), [6.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::Ifd8s(vec![7])), [7.0]);
        assert_eq!(tag_value_to_f32s(&TagValue::SLong8s(vec![-6])), [-6.0]);
        assert!(tag_value_to_f32s(&TagValue::Ascii("x".into())).is_empty());

        assert_eq!(tag_value_to_f64s(&TagValue::Floats(vec![2.0])), [2.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::Rationals(vec![r])), [0.5]);
        assert_eq!(tag_value_to_f64s(&TagValue::SRationals(vec![sr])), [-0.5]);
        assert_eq!(tag_value_to_f64s(&TagValue::Bytes(vec![1])), [1.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::Undefined(vec![2])), [2.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::SBytes(vec![-1])), [-1.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::Shorts(vec![3])), [3.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::SShorts(vec![-3])), [-3.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::Longs(vec![1])), [1.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::Ifds(vec![4])), [4.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::SLongs(vec![-5])), [-5.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::Long8s(vec![7])), [7.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::Ifd8s(vec![8])), [8.0]);
        assert_eq!(tag_value_to_f64s(&TagValue::SLong8s(vec![-7])), [-7.0]);
        assert!(tag_value_to_f64s(&TagValue::Ascii("x".into())).is_empty());

        assert_eq!(
            tag_value_to_cstr_bytes(&TagValue::MultiAscii(Vec::new())),
            [0]
        );
        assert_eq!(tag_value_to_cstr_bytes(&TagValue::Bytes(vec![65])), [65, 0]);
        assert_eq!(
            tag_value_to_cstr_bytes(&TagValue::Undefined(vec![66])),
            [66, 0]
        );
        assert_eq!(tag_value_to_cstr_bytes(&TagValue::Longs(vec![1])), [0]);

        assert!(
            read_c_array_tag_value(TiffDataType::Rational, 4, 1, [0.5f32].as_ptr().cast(), None)
                .is_some()
        );
        assert!(
            read_c_array_tag_value(
                TiffDataType::SRational,
                4,
                1,
                [-0.5f32].as_ptr().cast(),
                None
            )
            .is_some()
        );
        assert!(
            read_c_array_tag_value(
                TiffDataType::Rational,
                8,
                1,
                [f64::NAN].as_ptr().cast(),
                None
            )
            .is_none()
        );
        assert!(
            read_c_array_tag_value(
                TiffDataType::Rational,
                4,
                1,
                [f32::NAN].as_ptr().cast(),
                None
            )
            .is_none()
        );
        assert!(
            read_c_array_tag_value(
                TiffDataType::SRational,
                8,
                1,
                [f64::NAN].as_ptr().cast(),
                None
            )
            .is_none()
        );
        assert!(
            read_c_array_tag_value(
                TiffDataType::SRational,
                4,
                1,
                [f32::NAN].as_ptr().cast(),
                None
            )
            .is_none()
        );
        // Exercise new branches: pseudo-tag sgs==4, pair tags, unaligned read + bounds, fax fill, tag_value_first_i64/f64.
        assert_eq!(
            effective_cabi_type(FieldMeta {
                data_type: TiffDataType::Short,
                read_count: 0,
                write_count: 0,
                pass_count: false,
                setget_size: 4,
                setget_count_size: 0,
            }),
            TiffDataType::Long
        );
        assert_eq!(
            effective_cabi_type(FieldMeta {
                data_type: TiffDataType::SShort,
                read_count: 1,
                write_count: 1,
                pass_count: false,
                setget_size: 4,
                setget_count_size: 0,
            }),
            TiffDataType::SLong
        );
        let pair_meta = FieldMeta {
            data_type: TiffDataType::Short,
            read_count: 2,
            write_count: 2,
            pass_count: false,
            setget_size: 2,
            setget_count_size: 0,
        };
        assert!(is_uint16_pair_tag(tag_ids::PAGENUMBER, pair_meta));
        assert!(!is_uint16_pair_tag(65100, pair_meta));

        let unaligned_u32 = [0u8, 1, 2, 3, 4, 5];
        // SAFETY: Offset by 1 byte tests intentional unaligned `u32` read.
        let unaligned_raw =
            unsafe { read_c_raw_bytes(unaligned_u32.as_ptr().add(1).cast(), 4, 1, None) }.unwrap();
        assert_eq!(
            decode_ne_u32s(&unaligned_raw),
            [u32::from_ne_bytes([1, 2, 3, 4])]
        );
        let tight = AllocTracker::new(&crate::core_bridge::raster::OpenOptions {
            max_single_mem_alloc: Some(2),
            max_cumulated_mem_alloc: Some(2),
            ..Default::default()
        });
        // SAFETY: Valid 4-byte slice rejected cleanly by 2-byte `AllocTracker` budget.
        assert!(
            unsafe { read_c_raw_bytes(unaligned_u32.as_ptr().cast(), 4, 1, Some(&tight)) }
                .is_none()
        );
        // SAFETY: Overflowing `count * 4` fails bounds check before dereferencing `ptr`.
        assert!(
            unsafe { read_c_raw_bytes(unaligned_u32.as_ptr().cast(), 4, usize::MAX, None) }
                .is_none()
        );

        assert_eq!(tag_value_first_i64(&TagValue::SBytes(vec![-3])), -3);
        assert_eq!(tag_value_first_i64(&TagValue::SShorts(vec![-4])), -4);
        assert_eq!(tag_value_first_i64(&TagValue::SLongs(vec![-5])), -5);
        assert_eq!(tag_value_first_i64(&TagValue::SLong8s(vec![-6])), -6);
        assert_eq!(tag_value_first_i64(&TagValue::Longs(vec![7])), 7);
        assert!((tag_value_first_f64(&TagValue::Floats(vec![2.5])) - 2.5).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::Doubles(vec![3.5])) - 3.5).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::Rationals(vec![r])) - 0.5).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::SRationals(vec![sr])) + 0.5).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::Shorts(vec![4])) - 4.0).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::SBytes(vec![-2])) + 2.0).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::SShorts(vec![-3])) + 3.0).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::SLongs(vec![-4])) + 4.0).abs() < 1e-12);
        assert!((tag_value_first_f64(&TagValue::SLong8s(vec![-5])) + 5.0).abs() < 1e-12);
        let unlim_tracker = AllocTracker::new(&crate::core_bridge::raster::OpenOptions::default());
        assert_eq!(
            build_replicated_u16_tag_value(8, 3, &unlim_tracker),
            Some(TagValue::Shorts(vec![8, 8, 8]))
        );
        let tiny_tracker = AllocTracker::new(&crate::core_bridge::raster::OpenOptions {
            max_single_mem_alloc: Some(2),
            ..Default::default()
        });
        assert_eq!(build_replicated_u16_tag_value(8, 3, &tiny_tracker), None);
        assert_eq!(
            try_pad_f64s_to_spp(vec![8.0f64], 3, &unlim_tracker).as_deref(),
            Some([8.0f64, 8.0, 8.0].as_slice())
        );
        assert_eq!(try_pad_f64s_to_spp(vec![8.0f64], 3, &tiny_tracker), None);

        let mut fax_dst = [0u8; 2];
        let mut fax_runs = [0u32, 8u32, 0u32];
        // SAFETY: Valid 2-byte destination and 2-run array `[0, 8]` for width 8.
        unsafe {
            cabi_default_fax_fill_runs(
                fax_dst.as_mut_ptr(),
                fax_runs.as_mut_ptr(),
                fax_runs.as_mut_ptr().add(2),
                8,
            );
            cabi_default_fax_fill_runs(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 8);
        }
        assert_eq!(fax_dst[0], 0xFF);
        {
            let _g = FaxFillTlsGuard::enter(Some(cabi_default_fax_fill_runs as *const () as usize));
            let mut fax_dst2 = [0u8; 2];
            cabi_fax_fill_trampoline(&mut fax_dst2, &[0, 8], 8);
            assert_eq!(fax_dst2[0], 0xFF);
            cabi_fax_fill_trampoline(&mut fax_dst2[..0], &[0, 8], 8);
        }
        let mut fax_dst3 = [0u8; 2];
        cabi_fax_fill_trampoline(&mut fax_dst3, &[0, 8], 8);
        assert_eq!(fax_dst3[0], 0xFF);
        // SAFETY: Null `ap` returns `0` safely via `dispatch_set_field_va` and `dispatch_get_field_va`.
        assert_eq!(
            unsafe { dispatch_set_field_va(ptr::null_mut(), 0, ptr::null_mut()) },
            0
        );
        assert_eq!(
            unsafe { dispatch_get_field_va(ptr::null_mut(), 0, ptr::null_mut(), false) },
            0
        );
        assert_eq!(
            unsafe { dispatch_get_field_va(ptr::null_mut(), 0, ptr::null_mut(), true) },
            0
        );

        // Exercise `read_c_array_tag_value` across every `TiffDataType` (valid + tight AllocTracker OOM).
        let buf = [1u64, 2u64, 3u64, 4u64];
        let zero_budget = AllocTracker::new(&crate::core_bridge::raster::OpenOptions {
            max_cumulated_mem_alloc: Some(0),
            ..Default::default()
        });
        for dt in [
            TiffDataType::Byte,
            TiffDataType::SByte,
            TiffDataType::Undefined,
            TiffDataType::NoType,
            TiffDataType::Ascii,
            TiffDataType::Short,
            TiffDataType::SShort,
            TiffDataType::Long,
            TiffDataType::Ifd,
            TiffDataType::SLong,
            TiffDataType::Long8,
            TiffDataType::SLong8,
            TiffDataType::Ifd8,
            TiffDataType::Float,
            TiffDataType::Double,
            TiffDataType::Rational,
            TiffDataType::SRational,
        ] {
            let fbytes = [0.5f32, 1.5f32];
            let dbytes = [0.5f64, 1.5f64];
            if matches!(dt, TiffDataType::Rational | TiffDataType::SRational) {
                assert!(read_c_array_tag_value(dt, 4, 2, fbytes.as_ptr().cast(), None).is_some());
                assert!(read_c_array_tag_value(dt, 8, 2, dbytes.as_ptr().cast(), None).is_some());
                assert!(
                    read_c_array_tag_value(dt, 4, 1, fbytes.as_ptr().cast(), Some(&zero_budget))
                        .is_none()
                );
                assert!(
                    read_c_array_tag_value(dt, 8, 1, dbytes.as_ptr().cast(), Some(&zero_budget))
                        .is_none()
                );
            } else {
                assert!(read_c_array_tag_value(dt, 4, 2, buf.as_ptr().cast(), None).is_some());
                assert!(
                    read_c_array_tag_value(dt, 4, 1, buf.as_ptr().cast(), Some(&zero_budget))
                        .is_none()
                );
            }
        }
        // SAFETY: Valid `buf` for small non-null probe reads; huge/overflow counts return before dereferencing.
        unsafe {
            assert!(
                read_c_raw_bytes(buf.as_ptr().cast(), 8, (isize::MAX as usize / 8) + 1, None)
                    .is_none()
            );
            assert!(read_c_raw_bytes(buf.as_ptr().cast(), usize::MAX, 2, None).is_none());
            assert!(read_c_raw_bytes(buf.as_ptr().cast(), 4, 1, Some(&zero_budget)).is_none());
            assert!(
                read_c_raw_bytes(buf.as_ptr().cast(), 1, 0, None)
                    .unwrap()
                    .is_empty()
            );
        }
        let inf_f = [f32::INFINITY];
        let inf_d = [f64::INFINITY];
        assert!(
            read_c_array_tag_value(TiffDataType::Rational, 4, 1, inf_f.as_ptr().cast(), None)
                .is_none()
        );
        assert!(
            read_c_array_tag_value(TiffDataType::SRational, 4, 1, inf_f.as_ptr().cast(), None)
                .is_none()
        );
        assert!(
            read_c_array_tag_value(TiffDataType::Rational, 8, 1, inf_d.as_ptr().cast(), None)
                .is_none()
        );
        assert!(
            read_c_array_tag_value(TiffDataType::SRational, 8, 1, inf_d.as_ptr().cast(), None)
                .is_none()
        );

        // Exercise `build_scalar_tag_value` fallback arms cleanly (`Long`, `Ifd`, `Long8`, `Ifd8`, `Rational` sgs=8).
        {
            unsafe extern "C" fn scalar_harness_dispatch(
                dt_raw: usize,
                sgs: usize,
                ap: *mut NativeVaList,
            ) -> c_int {
                #[allow(clippy::cast_possible_truncation)]
                let meta = FieldMeta {
                    data_type: data_type_from_raw(TiffDataTypeRaw(dt_raw as u32)),
                    read_count: 1,
                    write_count: 1,
                    pass_count: false,
                    setget_size: sgs,
                    setget_count_size: 0,
                };
                // SAFETY: Trampoline initializes `ap` matching caller argument types.
                let mut va = unsafe { *ap };
                let _ = build_scalar_tag_value(meta, &mut va);
                1
            }
            define_c_variadic_fn!(
                pub fn cabi_test_scalar_harness(fixed = 2) -> c_int => scalar_harness_dispatch;
            );
            // SAFETY: Valid variadic calls matching `cabi_test_scalar_harness`.
            unsafe {
                let fn_u: unsafe extern "C" fn(usize, usize, u32) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                        cabi_test_scalar_harness,
                    );
                let fn_u64: unsafe extern "C" fn(usize, usize, u64) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                        cabi_test_scalar_harness,
                    );
                let fn_f64: unsafe extern "C" fn(usize, usize, f64) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                        cabi_test_scalar_harness,
                    );
                assert_eq!(fn_u(4, 4, 42u32), 1);
                assert_eq!(fn_u(13, 4, 42u32), 1);
                assert_eq!(fn_u64(16, 8, 42u64), 1);
                assert_eq!(fn_u64(18, 8, 42u64), 1);
                assert_eq!(fn_f64(5, 8, 0.5f64), 1);
            }
        }
    }

    #[test]
    fn hot_builtin_main_meta_and_hot_scalar_cache_parity() {
        let core_reg = FieldRegistry::libtiff_core();
        let mut hot_count = 0usize;
        for tag in 0u32..=65535u32 {
            let Some(hot) = hot_builtin_main_meta(tag) else {
                continue;
            };
            hot_count += 1;
            let info = core_reg
                .find_field_in(FieldDomain::Main, tag, None)
                .expect("hot tag present in libtiff_core");
            let actual = (
                info.data_type,
                info.read_count.to_c_i16(),
                info.write_count.to_c_i16(),
                info.pass_count,
                info.setget_size(),
                info.setget_count_size(),
            );
            let got = (
                hot.data_type,
                hot.read_count,
                hot.write_count,
                hot.pass_count,
                hot.setget_size,
                hot.setget_count_size,
            );
            assert_eq!(got, actual, "tag {tag} mismatch");
        }
        assert!(hot_count >= 25);

        // Exercise HotScalarCache transitions directly.
        let mut cache = HotScalarCache::default();
        assert_eq!(cache.get_cached(tag_ids::FAXFILLFUNC, false), None);
        assert_eq!(cache.get_cached(tag_ids::IMAGEWIDTH, false), None);
        assert_eq!(cache.get_cached(tag_ids::IMAGEWIDTH, true), None);

        cache.record_explicit(tag_ids::IMAGEWIDTH, 1234);
        assert_eq!(
            cache.get_cached(tag_ids::IMAGEWIDTH, false),
            Some((HotScalarKind::U32, Some(1234)))
        );
        assert_eq!(
            cache.get_cached(tag_ids::IMAGEWIDTH, true),
            Some((HotScalarKind::U32, Some(1234)))
        );
        cache.invalidate(tag_ids::IMAGEWIDTH);
        assert_eq!(cache.get_cached(tag_ids::IMAGEWIDTH, false), None);

        // Absent explicit vs defaulted behavior (including PREDICATOR fallback to None).
        cache.record_absent(tag_ids::ORIENTATION);
        assert_eq!(
            cache.get_cached(tag_ids::ORIENTATION, false),
            Some((HotScalarKind::U16, None))
        );
        assert_eq!(
            cache.get_cached(tag_ids::ORIENTATION, true),
            Some((HotScalarKind::U16, Some(1)))
        );

        cache.record_absent(tag_ids::PREDICTOR);
        assert_eq!(
            cache.get_cached(tag_ids::PREDICTOR, false),
            Some((HotScalarKind::U16, None))
        );
        assert_eq!(cache.get_cached(tag_ids::PREDICTOR, true), None);
        cache.record_explicit(tag_ids::PREDICTOR, 2);
        assert_eq!(
            cache.get_cached(tag_ids::PREDICTOR, true),
            Some((HotScalarKind::U16, Some(2)))
        );

        // Non-hot tag calls are harmless no-ops.
        cache.record_explicit(tag_ids::ARTIST, 99);
        cache.record_absent(tag_ids::ARTIST);
        cache.invalidate(tag_ids::ARTIST);

        // Exercise O(1) LUT fast_get_explicit / fast_get_defaulted paths across U32 and U16 slots.
        let width_slot = HotScalarCache::slot_of(tag_ids::IMAGEWIDTH).unwrap();
        let ori_slot = HotScalarCache::slot_of(tag_ids::ORIENTATION).unwrap();
        let pred_slot = HotScalarCache::slot_of(tag_ids::PREDICTOR).unwrap();
        assert_eq!(HotScalarCache::slot_of(tag_ids::ARTIST), None);

        cache.record_explicit_slot(width_slot, 777);
        assert_eq!(
            cache.fast_get_explicit(tag_ids::IMAGEWIDTH),
            Some((width_slot, 777))
        );
        assert_eq!(
            cache.fast_get_defaulted(tag_ids::IMAGEWIDTH),
            Some((width_slot, 777))
        );

        cache.record_absent_slot(ori_slot);
        assert_eq!(cache.fast_get_explicit(tag_ids::ORIENTATION), None);
        assert_eq!(
            cache.fast_get_defaulted(tag_ids::ORIENTATION),
            Some((ori_slot, 1))
        );

        cache.record_absent_slot(pred_slot);
        assert_eq!(cache.fast_get_explicit(tag_ids::PREDICTOR), None);
        assert_eq!(cache.fast_get_defaulted(tag_ids::PREDICTOR), None);
        cache.record_explicit_slot(pred_slot, 2);
        assert_eq!(
            cache.fast_get_defaulted(tag_ids::PREDICTOR),
            Some((pred_slot, 2))
        );

        cache.clear();
        assert_eq!(cache.get_cached(tag_ids::ORIENTATION, true), None);
        assert_eq!(cache.get_cached(tag_ids::PREDICTOR, false), None);
        assert_eq!(cache.fast_get_explicit(tag_ids::IMAGEWIDTH), None);
        assert_eq!(cache.fast_get_defaulted(tag_ids::ORIENTATION), None);

        // Verify TIFFVGetFieldDefaulted fallback with custom vgetfield hook via real va_list.
        {
            unsafe extern "C" fn custom_vget_zero(
                _tif: *mut Tiff,
                _tag: u32,
                _ap: TiffVaList,
            ) -> c_int {
                0
            }
            unsafe extern "C" fn custom_vget_one(
                _tif: *mut Tiff,
                _tag: u32,
                _ap: TiffVaList,
            ) -> c_int {
                1
            }
            unsafe extern "C" fn vgetdef_trampoline(
                tif: *mut Tiff,
                tag: u32,
                ap: *mut NativeVaList,
            ) -> c_int {
                // SAFETY: Valid `va_list` from trampoline.
                with_tiff_va(unsafe { &mut *ap }, |va| {
                    // SAFETY: `tif` and `va` are valid for `TIFFVGetFieldDefaulted`.
                    unsafe { TIFFVGetFieldDefaulted(tif, tag, va) }
                })
            }
            unsafe extern "C" fn vset_trampoline(
                tif: *mut Tiff,
                tag: u32,
                ap: *mut NativeVaList,
            ) -> c_int {
                // SAFETY: Valid `va_list` from trampoline.
                with_tiff_va(unsafe { &mut *ap }, |va| {
                    // SAFETY: `tif` and `va` are valid for `TIFFVSetField`.
                    unsafe { TIFFVSetField(tif, tag, va) }
                })
            }
            unsafe extern "C" fn vget_trampoline(
                tif: *mut Tiff,
                tag: u32,
                ap: *mut NativeVaList,
            ) -> c_int {
                // SAFETY: Valid `va_list` from trampoline.
                with_tiff_va(unsafe { &mut *ap }, |va| {
                    // SAFETY: `tif` and `va` are valid for `TIFFVGetField`.
                    unsafe { TIFFVGetField(tif, tag, va) }
                })
            }
            unsafe extern "C" fn def_vset_trampoline(
                tif: *mut Tiff,
                tag: u32,
                ap: *mut NativeVaList,
            ) -> c_int {
                // SAFETY: Valid `va_list` from trampoline.
                with_tiff_va(unsafe { &mut *ap }, |va| {
                    // SAFETY: Testing null-handle rejection in `default_vsetfield`.
                    unsafe { default_vsetfield(tif, tag, va) }
                })
            }
            unsafe extern "C" fn def_vget_trampoline(
                tif: *mut Tiff,
                tag: u32,
                ap: *mut NativeVaList,
            ) -> c_int {
                // SAFETY: Valid `va_list` from trampoline.
                with_tiff_va(unsafe { &mut *ap }, |va| {
                    // SAFETY: Testing null-handle rejection in `default_vgetfield`.
                    unsafe { default_vgetfield(tif, tag, va) }
                })
            }
            define_c_variadic_fn!(
                pub fn cabi_test_vget_defaulted(fixed = 2) -> c_int => vgetdef_trampoline;
            );
            define_c_variadic_fn!(
                pub fn cabi_test_vset_direct(fixed = 2) -> c_int => vset_trampoline;
            );
            define_c_variadic_fn!(
                pub fn cabi_test_vget_direct(fixed = 2) -> c_int => vget_trampoline;
            );
            define_c_variadic_fn!(
                pub fn cabi_test_def_vset(fixed = 2) -> c_int => def_vset_trampoline;
            );
            define_c_variadic_fn!(
                pub fn cabi_test_def_vget(fixed = 2) -> c_int => def_vget_trampoline;
            );
            let dir = std::env::temp_dir().join("libtiff_cabi_fields_unit");
            let _ = std::fs::create_dir_all(&dir);
            let p = dir.join(format!("vgetdef_{}.tif", std::process::id()));
            let _ = std::fs::remove_file(&p);
            let cp = to_cstring_lossy(p.to_str().unwrap());
            // SAFETY: Valid C ABI file handle and custom hook transitions.
            unsafe {
                unsafe extern "C" fn custom_fax_fill_noop(
                    _tif: *mut Tiff,
                    _buf: *mut c_void,
                    _runs: *const u32,
                    _eruns: *const u32,
                    _lastx: u32,
                ) {
                }
                custom_fax_fill_noop(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    0,
                );
                let fn_def_vset: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(cabi_test_def_vset);
                let fn_def_vget: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(cabi_test_def_vget);
                assert_eq!(fn_def_vset(ptr::null_mut(), tag_ids::IMAGEWIDTH, 8u32), 0);
                let mut dummy_w = 0u32;
                assert_eq!(
                    fn_def_vget(ptr::null_mut(), tag_ids::IMAGEWIDTH, &raw mut dummy_w),
                    0
                );
                let tif = crate::open_close::TIFFOpen(cp.as_ptr(), c"w".as_ptr());
                assert!(!tif.is_null());
                let tm = TIFFAccessTagMethods(tif);
                let orig_vg = (*tm).vgetfield;
                let fn_vgetdef: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                        cabi_test_vget_defaulted,
                    );
                let fn_vset: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                        cabi_test_vset_direct,
                    );
                let fn_vget: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                        cabi_test_vget_direct,
                    );

                let fn_getf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFGetField);
                let fn_getdf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                    std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                        TIFFGetFieldDefaulted,
                    );

                // Direct TIFFVSetField + TIFFVGetField coverage (`default_vsetfield` / `default_vgetfield`).
                assert_eq!(fn_vset(tif, tag_ids::IMAGEWIDTH, 32u32), 1);
                let mut got_w = 0u32;
                assert_eq!(fn_vget(tif, tag_ids::IMAGEWIDTH, &raw mut got_w), 1);
                assert_eq!(got_w, 32);
                // Null output pointer in cached hot scalar get + null tif in TIFFVGetFieldDefaulted.
                assert_eq!(
                    fn_vget(tif, tag_ids::IMAGEWIDTH, std::ptr::null_mut::<u32>()),
                    1
                );
                assert_eq!(
                    fn_vgetdef(std::ptr::null_mut(), tag_ids::ORIENTATION, &raw mut got_w),
                    0
                );

                // FAXFILLFUNC (non-default) + COMPRESSION on hot path AND non-hot override path.
                assert_eq!(
                    fn_vset(
                        tif,
                        tag_ids::FAXFILLFUNC,
                        custom_fax_fill_noop as *const c_void,
                    ),
                    1
                );
                assert_eq!(fn_vset(tif, tag_ids::COMPRESSION, 1u32), 1);
                assert_eq!(fn_vset(tif, tag_ids::COMPRESSION, 1u32), 1);
                let cname = to_cstring_lossy("CustomFaxOverride");
                let cinfo = [crate::abi_types::TiffFieldInfo {
                    field_tag: 65019,
                    field_readcount: 1,
                    field_writecount: 1,
                    field_type: TiffDataTypeRaw(4),
                    field_bit: 65,
                    field_oktochange: 1,
                    field_passcount: 0,
                    field_name: cname.as_ptr(),
                }];
                assert_eq!(TIFFMergeFieldInfo(tif, cinfo.as_ptr(), 1), 0);
                let mut got_cust = 0u32;
                assert_eq!(fn_vset(tif, 65019, 99u32), 1);
                assert_eq!(fn_vget(tif, 65019, &raw mut got_cust), 1);
                assert_eq!(got_cust, 99);
                assert_eq!(fn_vset(tif, tag_ids::COMPRESSION, 1u32), 1);
                assert_eq!(fn_vset(tif, tag_ids::COMPRESSION, 1u32), 1);
                assert_eq!(
                    fn_vset(tif, tag_ids::FAXFILLFUNC, std::ptr::null::<c_void>()),
                    1
                );
                assert_eq!(fn_vset(tif, tag_ids::PERSAMPLE, 1u32), 1);
                assert_eq!(fn_vset(tif, tag_ids::PERSAMPLE, 0u32), 1);

                (*tm).vgetfield = Some(custom_vget_zero);
                let mut ori = 0u16;
                assert_eq!(fn_vget(tif, tag_ids::ORIENTATION, &raw mut ori), 0);
                assert_eq!(fn_vgetdef(tif, tag_ids::ORIENTATION, &raw mut ori), 1);
                assert_eq!(ori, 1);
                (*tm).vgetfield = Some(custom_vget_one);
                let mut untouched = 77u16;
                assert_eq!(fn_vgetdef(tif, tag_ids::ORIENTATION, &raw mut untouched), 1);
                assert_eq!(untouched, 77);
                (*tm).vgetfield = None;
                let mut ori2 = 0u16;
                assert_eq!(fn_getdf(tif, tag_ids::ORIENTATION, &raw mut ori2), 1);
                assert_eq!(ori2, 1);
                assert_eq!(fn_getf(tif, tag_ids::ORIENTATION, &raw mut ori2), 0);
                (*tm).vgetfield = orig_vg;
                let h_ref = &mut *tif.cast::<crate::handle::CabiTiff>();
                h_ref.active_domain = FieldDomain::Exif;
                assert!(lookup_field_meta_from_handle(h_ref, 36864).is_some());
                assert!(lookup_field_meta_from_handle(h_ref, tag_ids::IMAGEWIDTH).is_some());
                assert!(lookup_field_meta_from_handle(h_ref, 65432).is_none());
                assert!(read_c_raw_bytes((&raw const got_cust).cast(), 2, 0, None).is_some());
                crate::open_close::TIFFCleanup(tif);
            }
            let _ = std::fs::remove_file(&p);

            // Cover `build_static_field_array` & `merge_c_field_array` domain branches in unit crate.
            let ex_arr = build_static_field_array(FieldDomain::Exif, 1);
            assert!(ex_arr.hdr.count > 0);
            // SAFETY: Valid local/static `ReprTiffFieldArray` headers cast to opaque `*const TiffFieldArray`.
            unsafe {
                assert_eq!(
                    merge_c_field_array(ptr::null_mut(), ptr::null()),
                    FieldDomain::Main
                );
                for (ty, dom) in [
                    (0, FieldDomain::Main),
                    (1, FieldDomain::Exif),
                    (2, FieldDomain::Gps),
                    (3, FieldDomain::Interop),
                ] {
                    let hdr = ReprTiffFieldArray {
                        ty,
                        allocated_size: 0,
                        count: 0,
                        fields: ptr::null(),
                    };
                    assert_eq!(
                        merge_c_field_array(ptr::null_mut(), (&raw const hdr).cast()),
                        dom
                    );
                }
            }
            for dt in [
                TiffDataType::Byte,
                TiffDataType::Ascii,
                TiffDataType::Short,
                TiffDataType::Long,
                TiffDataType::Rational,
                TiffDataType::SByte,
                TiffDataType::Undefined,
                TiffDataType::NoType,
                TiffDataType::SShort,
                TiffDataType::SLong,
                TiffDataType::SRational,
                TiffDataType::Float,
                TiffDataType::Double,
                TiffDataType::Ifd,
                TiffDataType::Long8,
                TiffDataType::SLong8,
                TiffDataType::Ifd8,
            ] {
                assert!(read_c_array_tag_value(dt, 4, 0, ptr::null(), None).is_some());
            }
            for (sz, expected) in [
                (8usize, TiffDataType::Double),
                (4, TiffDataType::Long),
                (2, TiffDataType::Short),
                (1, TiffDataType::Byte),
                (0, TiffDataType::NoType),
            ] {
                assert_eq!(
                    effective_cabi_type(fm(TiffDataType::NoType, 1, 1, false, sz, 0)),
                    expected
                );
            }
            let dummy_byte = 0u8;
            // SAFETY: Overflow/cap guards return `None` before reading from valid non-null pointer.
            unsafe {
                assert!(
                    read_c_raw_bytes((&raw const dummy_byte).cast(), usize::MAX, 2, None).is_none()
                );
                assert!(
                    read_c_raw_bytes(
                        (&raw const dummy_byte).cast(),
                        (isize::MAX as usize) / 2 + 8,
                        2,
                        None,
                    )
                    .is_none()
                );
            }
        }
    }

    #[test]
    fn tag_value_conversions_cover_all_ifd_and_undef_variants() {
        for (tv, expected) in [
            (TagValue::Ifds(vec![7]), 7u8),
            (TagValue::Ifd8s(vec![9]), 9u8),
            (TagValue::Undefined(vec![5]), 5u8),
            (TagValue::Longs(vec![7]), 7u8),
            (TagValue::Long8s(vec![9]), 9u8),
        ] {
            assert_eq!(tag_value_to_u16s(&tv), vec![u16::from(expected)]);
            assert_eq!(tag_value_to_i16s(&tv), vec![i16::from(expected)]);
            assert_eq!(tag_value_to_u32s(&tv), vec![u32::from(expected)]);
            assert_eq!(tag_value_to_i32s(&tv), vec![i32::from(expected)]);
            assert_eq!(tag_value_to_u64s(&tv), vec![u64::from(expected)]);
            assert_eq!(tag_value_to_i64s(&tv), vec![i64::from(expected)]);
            assert_eq!(tag_value_to_f32s(&tv), vec![f32::from(expected)]);
            assert_eq!(tag_value_to_f64s(&tv), vec![f64::from(expected)]);
        }
    }
}
