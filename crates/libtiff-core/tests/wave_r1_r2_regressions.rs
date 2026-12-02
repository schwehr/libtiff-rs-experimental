// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive Wave R1 Round-2 regression tests covering S1-T08..S1-T20 fixes
//! and `BUG-LIBTIFF-011`..`015`.

#![allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use core::ffi::{c_char, c_int, c_void};
use std::collections::HashMap;
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use diff_harness::DynLibrary;
use libtiff_core::codecs::sgilog::SgiLogDataFmt;
use libtiff_core::rgba::{
    Orientation, PixelSink, RasterSource, RgbaImageHeader, read_rgba_image_oriented,
};
use libtiff_core::samples::c_post_decode_swab_elem_bytes;
use std::time::Instant;

use libtiff_core::tag_sync::{
    RasterOpenMode, ensure_deferred_striles_loaded, load_ifd_file_into_state,
    read_strile_entry_or_deferred,
};
use libtiff_core::{
    AllocTracker, Codec, CodecOptionValue, CodecParams, ContainerFormat, FieldDomain,
    FieldRegistry, FileIo, FillOrder, IfdFile, IfdReadOptions, LercCodec, MemIo, OpenOptions,
    PerSampleMode, Photometric, PlanarConfig, PredictorKind, RasterCodec, RawPutHook,
    RgbaImageReader, SampleFormat, StrileLayout, StrileState, TagStore, TagValue, TiffError,
    TiffFile, TiffIo, compression, ifd::tag as ifd_tag, pack_abgr, read_rgba_tile,
    read_rgba_tile_clipped, read_rgba_tile_padded, register_external_codecs_on_file, reverse_bits,
    reverse_bits_with_level, rgba_image_ok_with_ink_set, swab_sample_bytes, swab_u16_with_level,
    swab_u32_with_level, swab_u64_with_level, tag_ids, unpack_abgr,
};
use tiff_simd::SimdLevel;
use tiff_simd::mmap::ReadOnlyMmap;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(prefix: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join("libtiff_core_r2_regressions");
        let _ = std::fs::create_dir_all(&dir);
        Self(dir.join(format!("{prefix}_{}_{id}.tif", std::process::id())))
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn setup_basic_dir(
    tf: &mut TiffFile<MemIo>,
    w: u32,
    h: u32,
    bps: u16,
    spp: u16,
    photo: Photometric,
    comp: u16,
) {
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
        .unwrap();
    tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
        .unwrap();
    tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
}

// ---------------------------------------------------------------------------
// 1. S1-T08: FileIo zero-heap-cache + ReadOnlyMmap + "rm" (disable_mmap)
// ---------------------------------------------------------------------------

#[test]
fn file_io_zero_heap_cache_read_only_mmap_and_rm_toggle() {
    let tmp = TempFileGuard::new("file_io_mmap");

    // Build a minimal 16x16 uncompressed RGB TIFF on disk.
    let mut mem = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(&mut mem, 16, 16, 8, 3, Photometric::Rgb, compression::NONE);
    mem.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
        .unwrap();
    let s0: Vec<u8> = (0..16 * 8 * 3).map(|i| (i & 0xFF) as u8).collect();
    let s1: Vec<u8> = (0..16 * 8 * 3).map(|i| ((i * 7) & 0xFF) as u8).collect();
    mem.write_encoded_strip(0, &s0).unwrap();
    mem.write_encoded_strip(1, &s1).unwrap();
    mem.write_directory().unwrap();
    let bytes = mem.into_io().into_vec();
    std::fs::write(&tmp.0, &bytes).unwrap();

    // Direct ReadOnlyMmap check via tiff_simd::mmap
    let std_file = std::fs::File::open(&tmp.0).unwrap();
    // SAFETY: `std_file` is read-only and unmodified during the test; `len == 0` returns None.
    assert!(unsafe { ReadOnlyMmap::from_file(&std_file, 0) }.is_none());
    // SAFETY: `std_file` length matches `bytes.len()` and is immutable for `mmap`'s lifetime.
    let mmap = unsafe { ReadOnlyMmap::from_file(&std_file, bytes.len() as u64) }
        .expect("mmap should succeed");
    assert_eq!(mmap.as_slice(), bytes.as_slice());

    // Safe FileIo never exposes SIGBUS/aliasing-prone `mapped_slice`, while still toggling buffered read-ahead cleanly.
    let mut fio = FileIo::open(&tmp.0).unwrap();
    assert!(fio.is_read_only());
    assert!(fio.mapped_slice(0, 4).is_none());
    fio.set_mmap_enabled(false);
    assert_eq!(fio.mapped_slice(0, 4), None);
    let mut hdr_buf = [0u8; 4];
    fio.read_at(0, &mut hdr_buf).unwrap();
    assert_eq!(hdr_buf, bytes[0..4]);
    fio.set_mmap_enabled(true);
    assert!(fio.mapped_slice(0, 4).is_none());
    fio.read_at(0, &mut hdr_buf).unwrap();
    assert_eq!(hdr_buf, bytes[0..4]);

    // TiffFile "r" uses bounded read-ahead and "rm" disables read-ahead; both stay under tight caps.
    let tight_opts = OpenOptions {
        max_single_mem_alloc: Some(4096),
        max_cumulated_mem_alloc: Some(4096),
        ..OpenOptions::default()
    };
    let mut tf_r = TiffFile::open_with_options(
        FileIo::open(&tmp.0).unwrap(),
        "r",
        tight_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(tf_r.io().mapped_slice(0, 8).is_none());
    let mut out_r0 = vec![0u8; s0.len()];
    let mut out_r1 = vec![0u8; s1.len()];
    assert_eq!(tf_r.read_encoded_strip(0, &mut out_r0).unwrap(), s0.len());
    assert_eq!(tf_r.read_encoded_strip(1, &mut out_r1).unwrap(), s1.len());
    assert_eq!(out_r0, s0);
    assert_eq!(out_r1, s1);

    let mut tf_rm = TiffFile::open_with_options(
        FileIo::open(&tmp.0).unwrap(),
        "rm",
        tight_opts,
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(tf_rm.io().mapped_slice(0, 8).is_none());
    let mut out_rm0 = vec![0u8; s0.len()];
    let mut out_rm1 = vec![0u8; s1.len()];
    assert_eq!(tf_rm.read_encoded_strip(0, &mut out_rm0).unwrap(), s0.len());
    assert_eq!(tf_rm.read_encoded_strip(1, &mut out_rm1).unwrap(), s1.len());
    assert_eq!(out_rm0, s0);
    assert_eq!(out_rm1, s1);
}

// ---------------------------------------------------------------------------
// 2. S1-T09: TiffFile "rD" lazy strile loading
// ---------------------------------------------------------------------------

#[test]
fn tiff_file_rd_lazy_strile_loading_and_on_demand_reads() {
    for &fmt in &[ContainerFormat::classic_le(), ContainerFormat::bigtiff_be()] {
        let mut wf = TiffFile::create(MemIo::new(), fmt, OpenOptions::default()).unwrap();
        let n_strips = 48u32;
        setup_basic_dir(
            &mut wf,
            8,
            n_strips,
            8,
            1,
            Photometric::MinIsBlack,
            compression::NONE,
        );
        wf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        for s in 0..n_strips {
            let row = vec![(s as u8).wrapping_mul(5).wrapping_add(1); 8];
            wf.write_encoded_strip(s, &row).unwrap();
        }
        wf.write_directory().unwrap();
        let bytes = wf.into_io().into_vec();

        // Open with "rD" (deferred strile loading) and verify individual strile reads work on demand
        let mut tf_rd = TiffFile::open(MemIo::read_only(bytes.clone()), "rD").unwrap();
        assert_eq!(tf_rd.number_of_strips().unwrap(), n_strips);
        for &idx in &[0u32, 17, 47] {
            let mut got = vec![0u8; 8];
            assert_eq!(tf_rd.read_encoded_strip(idx, &mut got).unwrap(), 8);
            assert_eq!(got, vec![(idx as u8).wrapping_mul(5).wrapping_add(1); 8]);
        }

        // Open via IfdReadOptions { defer_strile_load: true } and exercise tag_sync helpers directly
        let read_opts = IfdReadOptions {
            defer_strile_load: true,
            ..IfdReadOptions::default()
        };
        let ifd_file = IfdFile::open(
            MemIo::read_only(bytes.clone()),
            false,
            &OpenOptions::default(),
            &read_opts,
        )
        .unwrap();
        let mut layout = StrileLayout::new_stripped(8, n_strips, 1, 8, 1);
        layout.arrays.allocate(n_strips, n_strips, None).unwrap();
        let (off0, bc0) = read_strile_entry_or_deferred(&ifd_file, &layout, 0).unwrap();
        assert_eq!((off0, bc0), (layout.arrays.strile_offset(0).unwrap(), 0));

        let mut store = TagStore::default();
        let mut reg = FieldRegistry::full();
        let mode = RasterOpenMode::parse("rD", &OpenOptions::default()).unwrap();
        let _ = ensure_deferred_striles_loaded(&ifd_file, &mode, &mut store, &mut reg, &mut layout)
            .unwrap();

        // Also test "rD" on a tiled TIFF
        let mut tf_t = TiffFile::create(MemIo::new(), fmt, OpenOptions::default()).unwrap();
        setup_basic_dir(
            &mut tf_t,
            32,
            32,
            8,
            1,
            Photometric::MinIsBlack,
            compression::NONE,
        );
        tf_t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf_t.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        for t in 0..4u32 {
            tf_t.write_encoded_tile(t, &vec![(t as u8) + 10; 256])
                .unwrap();
        }
        tf_t.write_directory().unwrap();
        let t_bytes = tf_t.into_io().into_vec();
        let mut rt_t = TiffFile::open(MemIo::read_only(t_bytes), "rD").unwrap();
        let mut tile_buf = vec![0u8; 256];
        assert_eq!(rt_t.read_encoded_tile(3, &mut tile_buf).unwrap(), 256);
        assert_eq!(tile_buf, vec![13u8; 256]);
    }
}

// ---------------------------------------------------------------------------
// 3. S1-T11: number_of_strips vs number_of_striles, TileDepth cap, Chopped
// ---------------------------------------------------------------------------

#[test]
fn strile_number_of_strips_vs_striles_tile_depth_cap_and_o1_chop() {
    // (a) Tiled IFD: number_of_strips() follows C's strip formula, number_of_striles() returns tile count
    let mut layout = StrileLayout::new_tiled(32, 32, 16, 16, 3, 8);
    layout.planar_config = PlanarConfig::Separate;
    assert_eq!(layout.number_of_strips().unwrap(), 3);
    assert_eq!(layout.number_of_tiles().unwrap(), 12);
    assert_eq!(layout.number_of_striles().unwrap(), 12);

    // (b) Uncapped TileDepth on small 2D ImageDepth=1 TIFF must not attempt multi-GB allocation
    let mut raw_td = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(
        &mut raw_td,
        16,
        16,
        8,
        24,
        Photometric::Rgb,
        compression::NONE,
    );
    raw_td
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    raw_td
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    raw_td
        .set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![1]))
        .unwrap();
    let tile_payload: Vec<u8> = (0..16 * 16 * 24).map(|i| (i & 0xFF) as u8).collect();
    raw_td.write_encoded_tile(0, &tile_payload).unwrap();
    raw_td.write_directory().unwrap();
    let mut bytes_td = raw_td.into_io().into_vec();
    // Patch TileDepth tag (32998 = 0x80E6) value in IFD to 1_114_112 (6.85 GB raw product).
    let td_tag_bytes = 32998u16.to_le_bytes();
    let idx = bytes_td
        .windows(4)
        .position(|w| w == [td_tag_bytes[0], td_tag_bytes[1], 4, 0])
        .expect("TileDepth entry");
    bytes_td[idx + 8..idx + 12].copy_from_slice(&1_114_112u32.to_le_bytes());

    let mut rt_td = TiffFile::open(MemIo::read_only(bytes_td), "r").unwrap();
    let mut tile_out = vec![0u8; 6144];
    let n_read = rt_td.read_encoded_tile(0, &mut tile_out).unwrap();
    assert_eq!(n_read, 6144);
    assert_eq!(tile_out, tile_payload);

    // (c) StrileState::Chopped O(1) stripchop parity ("r" vs "rc")
    let w = 2000u32;
    let h = 200u32; // 2000 * 200 = 400,000 bytes -> ~48 chopped strips
    let mut tf_big = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(
        &mut tf_big,
        w,
        h,
        8,
        1,
        Photometric::MinIsBlack,
        compression::NONE,
    );
    tf_big
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
        .unwrap();
    let img: Vec<u8> = (0..(w * h) as usize)
        .map(|i| ((i * 13 + 7) & 0xFF) as u8)
        .collect();
    tf_big.write_encoded_strip(0, &img).unwrap();
    tf_big.write_directory().unwrap();
    let chop_bytes = tf_big.into_io().into_vec();

    let mut r_chop = TiffFile::open(MemIo::read_only(chop_bytes.clone()), "r").unwrap();
    let r_nochop = TiffFile::open(MemIo::read_only(chop_bytes), "rc").unwrap();
    let ns_chop = r_chop.number_of_strips().unwrap();
    assert!(ns_chop > 1);
    assert_eq!(r_nochop.number_of_strips().unwrap(), 1);

    let mut reassembled = Vec::with_capacity(img.len());
    for s in 0..ns_chop {
        let ssz = r_chop.raw_strip_size(s).unwrap();
        let mut sb = vec![0u8; ssz];
        let got = r_chop.read_encoded_strip(s, &mut sb).unwrap();
        reassembled.extend_from_slice(&sb[..got]);
    }
    assert_eq!(reassembled, img);

    // Direct StrileState::Chopped O(1) stripchop check on StrileLayout
    let mut chop_layout = StrileLayout::new_stripped(w, h, 1, 8, h);
    chop_layout.arrays.load(vec![8], vec![400_000], 1).unwrap();
    assert!(
        chop_layout
            .chop_single_uncompressed_strip_with_tracker(Some(400_000), None)
            .unwrap()
    );
    assert_eq!(chop_layout.arrays.state(), StrileState::Chopped);
    assert_eq!(chop_layout.arrays.len(), ns_chop as usize);
    assert_eq!(chop_layout.arrays.strile_offset(0).unwrap(), 8);
    assert_eq!(chop_layout.arrays.strile_bytecount(0).unwrap(), 8000);
}

// ---------------------------------------------------------------------------
// 4. S1-T12: c_post_decode_swab_elem_bytes, BUG-LIBTIFF-014, SIMD swab/bitrev
// ---------------------------------------------------------------------------

#[test]
fn bug_libtiff_014_c_post_decode_swab_compat_and_standalone_swab() {
    assert_eq!(c_post_decode_swab_elem_bytes(16, SampleFormat::Uint), 2);
    assert_eq!(
        c_post_decode_swab_elem_bytes(16, SampleFormat::ComplexInt),
        2
    );
    assert_eq!(c_post_decode_swab_elem_bytes(24, SampleFormat::Uint), 3);
    assert_eq!(
        c_post_decode_swab_elem_bytes(32, SampleFormat::ComplexInt),
        2
    );
    assert_eq!(
        c_post_decode_swab_elem_bytes(32, SampleFormat::ComplexIeeeFp),
        4
    );
    assert_eq!(c_post_decode_swab_elem_bytes(32, SampleFormat::IeeeFp), 4);
    assert_eq!(c_post_decode_swab_elem_bytes(40, SampleFormat::Uint), 0);
    assert_eq!(c_post_decode_swab_elem_bytes(48, SampleFormat::Uint), 0);
    assert_eq!(
        c_post_decode_swab_elem_bytes(48, SampleFormat::ComplexInt),
        0
    );
    assert_eq!(
        c_post_decode_swab_elem_bytes(48, SampleFormat::ComplexIeeeFp),
        0
    );
    assert_eq!(c_post_decode_swab_elem_bytes(56, SampleFormat::Int), 0);
    assert_eq!(
        c_post_decode_swab_elem_bytes(64, SampleFormat::ComplexInt),
        4
    );
    assert_eq!(
        c_post_decode_swab_elem_bytes(64, SampleFormat::ComplexIeeeFp),
        4
    );
    assert_eq!(c_post_decode_swab_elem_bytes(64, SampleFormat::IeeeFp), 8);
    assert_eq!(
        c_post_decode_swab_elem_bytes(128, SampleFormat::ComplexIeeeFp),
        8
    );

    // Big-endian ("MM") TiffFile swabbing matches C libtiff on ComplexInt16, ComplexIeeeFp32, and 48-bit
    let raw_be = [0x05u8, 0x2A, 0x4F, 0x74, 0x99, 0xBE];
    for &(bps, sf, expected) in &[
        (
            16u16,
            SampleFormat::ComplexInt,
            [0x2Au8, 0x05, 0x74, 0x4F, 0xBE, 0x99],
        ),
        (
            32u16,
            SampleFormat::ComplexIeeeFp,
            if cfg!(target_endian = "little") {
                [0x74u8, 0x4F, 0x2A, 0x05, 0xBE, 0x99] // 4-byte swab on first 4 bytes (w=1 -> 4B)
            } else {
                raw_be
            },
        ),
        (48u16, SampleFormat::ComplexInt, raw_be),
        (48u16, SampleFormat::ComplexIeeeFp, raw_be),
        (48u16, SampleFormat::Uint, raw_be),
    ] {
        let byte_w = usize::from(bps / 8);
        let n_px = raw_be.len() / byte_w;
        let strip_len = n_px * byte_w;
        let mut wf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_be(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(
            &mut wf,
            n_px as u32,
            1,
            bps,
            1,
            Photometric::MinIsBlack,
            compression::NONE,
        );
        wf.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf as u16]))
            .unwrap();
        wf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        wf.write_raw_strip(0, &raw_be[..strip_len]).unwrap();
        wf.write_directory().unwrap();
        let bytes = wf.into_io().into_vec();

        let mut rt = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let mut out = vec![0u8; strip_len];
        assert_eq!(rt.read_encoded_strip(0, &mut out).unwrap(), strip_len);
        if cfg!(target_endian = "little") {
            assert_eq!(out, expected[..strip_len], "BE swab bps={bps} sf={sf:?}");
        }
    }

    // Standalone swab_sample_bytes (component-wise per TIFF 6.0 / Tech Note 3)
    let mut c32_fp = [0x05u8, 0x2A, 0x4F, 0x74];
    swab_sample_bytes(
        &mut c32_fp,
        32,
        SampleFormat::ComplexIeeeFp,
        SimdLevel::Scalar,
    )
    .unwrap();
    assert_eq!(c32_fp, [0x2A, 0x05, 0x74, 0x4F]);

    // SIMD swab_u16/u32/u64 & reverse_bits parity across Scalar / Sse41 / Avx2 and edge lengths
    for len in [0usize, 1, 3, 7, 15, 31, 65, 259] {
        let base_u16: Vec<u16> = (0..len).map(|i| ((i * 257 + 13) & 0xFFFF) as u16).collect();
        let mut s16 = base_u16.clone();
        let mut a16 = base_u16;
        swab_u16_with_level(&mut s16, SimdLevel::Scalar);
        swab_u16_with_level(&mut a16, SimdLevel::Avx2);
        assert_eq!(s16, a16);

        let base_u32: Vec<u32> = (0..len)
            .map(|i| (i as u32).wrapping_mul(0x0103_0507))
            .collect();
        let mut s32 = base_u32.clone();
        let mut a32 = base_u32;
        swab_u32_with_level(&mut s32, SimdLevel::Scalar);
        swab_u32_with_level(&mut a32, SimdLevel::Avx2);
        assert_eq!(s32, a32);

        let base_u64: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x0102_0304_0506_0709))
            .collect();
        let mut s64 = base_u64.clone();
        let mut a64 = base_u64;
        swab_u64_with_level(&mut s64, SimdLevel::Scalar);
        swab_u64_with_level(&mut a64, SimdLevel::Avx2);
        assert_eq!(s64, a64);

        let base_b: Vec<u8> = (0..len).map(|i| ((i * 41 + 9) & 0xFF) as u8).collect();
        let mut sb = base_b.clone();
        let mut ab = base_b.clone();
        let mut rb = base_b;
        reverse_bits_with_level(&mut sb, SimdLevel::Scalar);
        reverse_bits_with_level(&mut ab, SimdLevel::Avx2);
        reverse_bits(&mut rb);
        assert_eq!(sb, ab);
        assert_eq!(sb, rb);
    }
}

// ---------------------------------------------------------------------------
// 5. S1-T10: TagStore::get_field_defaulted(TRANSFERFUNCTION) bps=24 & budgeted
// ---------------------------------------------------------------------------

#[test]
fn tag_store_transfer_function_bps24_rejected_unbudgeted_and_budgeted_enforced() {
    let mut reg = FieldRegistry::full();
    let mut store = TagStore::default();
    store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![24]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![3]),
        )
        .unwrap();

    // Unbudgeted get_field_defaulted rejects bps=24 TransferFunction (caps at bps <= 16 -> None)
    assert!(
        store
            .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
            .is_none()
    );

    // Budgeted get_field_defaulted_budgeted enforces AllocTracker on bps=24 (100 MiB) and bps=8 (1.5 KiB)
    let tiny_tracker = AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(1024),
        max_cumulated_mem_alloc: Some(1024),
        ..OpenOptions::default()
    });
    assert!(matches!(
        store.get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION, Some(&tiny_tracker)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    let mut store8 = TagStore::default();
    store8
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    store8
        .set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![3]),
        )
        .unwrap();
    // 256 * 3 * 2 = 1536 bytes > 1024 budget -> Err
    assert!(matches!(
        store8.get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION, Some(&tiny_tracker)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    let ok_tracker = AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(4096),
        max_cumulated_mem_alloc: Some(4096),
        ..OpenOptions::default()
    });
    let tf8 = store8
        .get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION, Some(&ok_tracker))
        .unwrap()
        .expect("8-bit TransferFunction");
    assert_eq!(tf8.element_count(), 256 * 3);
}

// ---------------------------------------------------------------------------
// 6. S1-T14 / S1-T19: LercCodec::handles_predictor_and_swab_internally & BUG-LIBTIFF-013
// ---------------------------------------------------------------------------

#[test]
fn bug_libtiff_013_be_lerc_lossy_and_nan_adjacent_f32() {
    let codec = LercCodec::new();
    assert!(codec.handles_predictor_and_swab_internally());

    // Predictor != None must be rejected for LERC
    let mut p_pred = CodecParams::for_strip(compression::LERC, 4, 1, 32, 1).unwrap();
    p_pred.sample_format = SampleFormat::IeeeFp;
    p_pred.predictor = PredictorKind::Horizontal;
    assert!(LercCodec::new().setup_encode(&p_pred).is_err());

    // (a) Lossless BE f32 containing 0x3F80_FF7F (whose byte-swap 0x7FFF_803F is a qNaN!)
    let lossless_vals = [f32::from_bits(0x3F80_FF7F), 2.0f32, 3.0, 4.0];
    let lossless_bytes: Vec<u8> = lossless_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut wf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_be(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut wf);
    setup_basic_dir(
        &mut wf,
        4,
        1,
        32,
        1,
        Photometric::MinIsBlack,
        compression::LERC,
    );
    wf.set_field(
        tag_ids::SAMPLEFORMAT,
        TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
    )
    .unwrap();
    wf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    wf.write_encoded_strip(0, &lossless_bytes).unwrap();
    wf.write_directory().unwrap();
    let mut rt = TiffFile::open(MemIo::read_only(wf.into_io().into_vec()), "r").unwrap();
    register_external_codecs_on_file(&mut rt);
    let mut got_lossless = vec![0u8; 16];
    assert_eq!(rt.read_encoded_strip(0, &mut got_lossless).unwrap(), 16);
    assert_eq!(got_lossless, lossless_bytes);

    // (b) Lossy BE f32 with LERC_MAXZERROR = 0.01 (in C libtiff tif_lerc.c, collapses to [2.5; 4])
    let lossy_vals = [1.5f32, 1.25, 2.5, 3.75];
    let lossy_bytes: Vec<u8> = lossy_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut wf2 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_be(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut wf2);
    setup_basic_dir(
        &mut wf2,
        4,
        1,
        32,
        1,
        Photometric::MinIsBlack,
        compression::LERC,
    );
    wf2.set_field(
        tag_ids::SAMPLEFORMAT,
        TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
    )
    .unwrap();
    wf2.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    wf2.set_codec_option(tag_ids::LERC_MAXZERROR, CodecOptionValue::F64(0.01))
        .unwrap();
    wf2.write_encoded_strip(0, &lossy_bytes).unwrap();
    wf2.write_directory().unwrap();
    let mut rt2 = TiffFile::open(MemIo::read_only(wf2.into_io().into_vec()), "r").unwrap();
    register_external_codecs_on_file(&mut rt2);
    let mut got_lossy = vec![0u8; 16];
    assert_eq!(rt2.read_encoded_strip(0, &mut got_lossy).unwrap(), 16);
    for (i, &orig) in lossy_vals.iter().enumerate() {
        let dec = f32::from_ne_bytes(got_lossy[i * 4..i * 4 + 4].try_into().unwrap());
        assert!(
            (dec - orig).abs() <= 0.011,
            "BE lossy LERC mismatch at {i}: orig={orig}, got={dec}"
        );
    }
}

// ---------------------------------------------------------------------------
// 7. S1-T18/19/20: PixarLog tiled stride & SGILog / OJPEG RGBA via prepare_for_rgba
// ---------------------------------------------------------------------------

#[test]
fn pixarlog_tiled_stride_when_image_width_differs_from_tile_width() {
    let w = 20u32;
    let h = 16u32;
    let tw = 16u32;
    let th = 16u32;
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut tf);
    setup_basic_dir(&mut tf, w, h, 8, 3, Photometric::Rgb, compression::PIXARLOG);
    tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![tw]))
        .unwrap();
    tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![th]))
        .unwrap();
    let tile_data: Vec<u8> = (0..(tw * th * 3) as usize)
        .map(|i| (((i / 3) % 16) * 15 + (i % 3) * 10) as u8)
        .collect();
    tf.write_encoded_tile(0, &tile_data).unwrap();
    tf.write_encoded_tile(1, &tile_data).unwrap();
    tf.write_directory().unwrap();
    let bytes = tf.into_io().into_vec();

    let mut rt = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
    register_external_codecs_on_file(&mut rt);
    let mut dec0 = vec![0u8; tile_data.len()];
    let mut dec1 = vec![0u8; tile_data.len()];
    assert_eq!(rt.read_encoded_tile(0, &mut dec0).unwrap(), tile_data.len());
    assert_eq!(rt.read_encoded_tile(1, &mut dec1).unwrap(), tile_data.len());
    assert_eq!(dec0, dec1);
    for (i, (&a, &b)) in tile_data.iter().zip(dec0.iter()).enumerate() {
        assert!(
            a.abs_diff(b) <= 2,
            "PixarLog tiled 20x16 tw=16 mismatch at byte {i}: expected {a}, got {b}"
        );
    }
}

#[test]
fn sgilog_and_ojpeg_rgba_via_prepare_for_rgba_and_reader() {
    // 1. SGILog (16-bit Int LogLuv): RgbaImageReader::begin_source + get AND rgba::read_rgba_image_oriented
    //    must automatically invoke RasterSource::prepare_for_rgba() and succeed!
    let mut tf_sgi = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    setup_basic_dir(
        &mut tf_sgi,
        2,
        2,
        16,
        3,
        Photometric::LogLuv,
        compression::SGILOG,
    );
    tf_sgi
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::Int as u16]),
        )
        .unwrap();
    tf_sgi
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    // Neutral L16=16384 (~0.5..1.0), u/v centered
    let sgi_px: Vec<u8> = [16384i16, 16384, 16384]
        .repeat(4)
        .into_iter()
        .flat_map(i16::to_ne_bytes)
        .collect();
    tf_sgi.write_encoded_strip(0, &sgi_px).unwrap();
    tf_sgi.write_directory().unwrap();
    let sgi_bytes = tf_sgi.into_io().into_vec();

    let mut rt_sgi = TiffFile::open(MemIo::read_only(sgi_bytes.clone()), "r").unwrap();
    assert!(rt_sgi.rgba_image_ok().is_ok());
    let img_sgi = read_rgba_image_oriented(&mut rt_sgi, Orientation::TopLeft, true).unwrap();
    assert_eq!(img_sgi.pixels.len(), 4);

    let mut rt_sgi2 = TiffFile::open(MemIo::read_only(sgi_bytes), "r").unwrap();
    let mut reader = RgbaImageReader::begin_source(&rt_sgi2, true).unwrap();
    let mut dst = vec![0u32; 4];
    reader.get(&mut rt_sgi2, &mut dst, 2, 2).unwrap();
    reader.end();

    // Also SGILOGDATAFMT=SixteenBit (1) must pass rgba_image_ok() (mapped to 16/Int, not 16/Uint)
    rt_sgi2
        .set_codec_option(
            tag_ids::SGILOGDATAFMT,
            CodecOptionValue::I32(SgiLogDataFmt::SixteenBit.as_i32()),
        )
        .unwrap();
    assert!(rt_sgi2.rgba_image_ok().is_ok());

    // 2. OJPEG YCbCr via prepare_for_rgba (sets JPEGCOLORMODE_RGB on OJPEG too)
    let mut rgb_in = Vec::with_capacity(8 * 8 * 3);
    for y in 0..8u8 {
        for x in 0..8u8 {
            rgb_in.push(32 + x * 24);
            rgb_in.push(48 + y * 20);
            rgb_in.push(160);
        }
    }
    let mut cfg = jpeg_rs::EncodeConfig::new(8, 8, jpeg_rs::ColorSpace::YCbCr);
    cfg.quality = 90;
    cfg.subsampling = jpeg_rs::Subsampling::S420;
    let jif = jpeg_rs::encode_u8(&rgb_in, &cfg).unwrap();
    let mut raw_oj = Vec::new();
    raw_oj.extend_from_slice(b"II\x2A\x00\x00\x00\x00\x00");
    let jif_off = u32::try_from(raw_oj.len()).unwrap();
    raw_oj.extend_from_slice(&jif);
    let jif_len = u32::try_from(jif.len()).unwrap();
    let ents: [(u16, u16, u32, u32); 12] = [
        (256, 4, 1, 8),
        (257, 4, 1, 8),
        (258, 3, 1, 8),
        (259, 3, 1, u32::from(compression::OJPEG)),
        (262, 3, 1, 6), // YCbCr
        (273, 4, 1, jif_off),
        (277, 3, 1, 3),
        (278, 4, 1, 8),
        (279, 4, 1, jif_len),
        (284, 3, 1, 1),
        (513, 4, 1, jif_off),
        (514, 4, 1, jif_len),
    ];
    let ifd_off = u32::try_from(raw_oj.len()).unwrap();
    raw_oj[4..8].copy_from_slice(&ifd_off.to_le_bytes());
    raw_oj.extend_from_slice(&(ents.len() as u16).to_le_bytes());
    for (t, ty, cnt, val) in ents {
        raw_oj.extend_from_slice(&t.to_le_bytes());
        raw_oj.extend_from_slice(&ty.to_le_bytes());
        raw_oj.extend_from_slice(&cnt.to_le_bytes());
        raw_oj.extend_from_slice(&val.to_le_bytes());
    }
    raw_oj.extend_from_slice(&0u32.to_le_bytes());

    let mut rt_oj = TiffFile::open(MemIo::read_only(raw_oj), "r").unwrap();
    register_external_codecs_on_file(&mut rt_oj);
    let img_oj = read_rgba_image_oriented(&mut rt_oj, Orientation::TopLeft, true).unwrap();
    assert_eq!((img_oj.width, img_oj.height), (8, 8));
    let [r0, g0, b0, a0] = unpack_abgr(img_oj.pixels[0]);
    assert_eq!(a0, 255);
    assert!(r0.abs_diff(32) < 20 && g0.abs_diff(48) < 20 && b0.abs_diff(160) < 20);
}

// ---------------------------------------------------------------------------
// 8. S1-T20: All 32 (file_orient, req_orient, edge_tile) combinations & lib.rs re-exports
// ---------------------------------------------------------------------------

struct MockTiledRaster {
    header: RgbaImageHeader,
    tiles: HashMap<u32, Vec<u8>>,
}

impl RasterSource for MockTiledRaster {
    fn header(&self) -> &RgbaImageHeader {
        &self.header
    }

    fn read_decoded_strip(&mut self, strip_idx: u32) -> libtiff_core::Result<Vec<u8>> {
        Err(TiffError::OutOfBounds(format!("no strip {strip_idx}")))
    }

    fn read_decoded_tile(&mut self, tile_idx: u32) -> libtiff_core::Result<Vec<u8>> {
        self.tiles
            .get(&tile_idx)
            .cloned()
            .ok_or_else(|| TiffError::OutOfBounds(format!("missing tile {tile_idx}")))
    }
}

#[test]
fn rgba_all_32_edge_tile_orientation_combinations_and_reexports() {
    // Verify all root re-exports from libtiff_core
    let mut h_ink = RgbaImageHeader::new_rgb(2, 2, 4);
    h_ink.photometric = Photometric::Separated;
    assert!(rgba_image_ok_with_ink_set(&h_ink, 1).is_ok());
    assert!(rgba_image_ok_with_ink_set(&h_ink, 2).is_err());

    let hook_ty: Option<&dyn RawPutHook> = None;
    let sink_ty: Option<&dyn PixelSink> = None;
    assert!(hook_ty.is_none() && sink_ty.is_none());

    // Edge tile (4, 4) on a 7x6 image with 4x4 tiles -> actual_w = 3, actual_h = 2, out_w = 4, out_h = 4
    let w = 7u32;
    let h = 6u32;
    let tw = 4u32;
    let th = 4u32;
    let actual_w = 3usize;
    let actual_h = 2usize;

    let mut edge_tile = vec![0u8; (tw * th * 3) as usize];
    for sy in 0..actual_h {
        for sx in 0..actual_w {
            let off = (sy * (tw as usize) + sx) * 3;
            edge_tile[off] = (10 + sy * 40 + sx * 10) as u8;
            edge_tile[off + 1] = (100 + sy * 20 + sx * 5) as u8;
            edge_tile[off + 2] = (200 + sy * 10 + sx * 3) as u8;
        }
    }
    let tiles: HashMap<u32, Vec<u8>> = [
        (0u32, vec![0u8; 48]),
        (1, vec![0u8; 48]),
        (2, vec![0u8; 48]),
        (3, edge_tile),
    ]
    .into_iter()
    .collect();

    // Test all 8 file_orientations x 4 canonical req_orientations = 32 combinations!
    let req_orients = [
        Orientation::TopLeft,
        Orientation::TopRight,
        Orientation::BotRight,
        Orientation::BotLeft,
    ];
    for &file_o in &Orientation::ALL {
        let mut hdr = RgbaImageHeader::new_rgb(w, h, 3);
        hdr.is_tiled = true;
        hdr.tile_width = tw;
        hdr.tile_length = th;
        hdr.orientation = file_o;
        let mut src = MockTiledRaster {
            header: hdr,
            tiles: tiles.clone(),
        };

        let file_flip_x = matches!(
            file_o,
            Orientation::TopRight
                | Orientation::BotRight
                | Orientation::RightTop
                | Orientation::RightBot
        );
        let file_flip_y = matches!(
            file_o,
            Orientation::BotRight
                | Orientation::BotLeft
                | Orientation::RightBot
                | Orientation::LeftBot
        );

        for &req_o in &req_orients {
            let req_flip_x = matches!(req_o, Orientation::TopRight | Orientation::BotRight);
            let req_flip_y = matches!(req_o, Orientation::BotRight | Orientation::BotLeft);
            let flip_x = file_flip_x ^ req_flip_x;
            let flip_y = file_flip_y ^ req_flip_y;

            let padded = read_rgba_tile(&mut src, 4, 4, req_o, true).unwrap();
            let padded_alias = read_rgba_tile_padded(&mut src, 4, 4, req_o, true).unwrap();
            assert_eq!(padded.pixels, padded_alias.pixels);
            assert_eq!((padded.width, padded.height), (tw, th));

            let clipped = read_rgba_tile_clipped(&mut src, 4, 4, req_o, true).unwrap();
            assert_eq!(
                (clipped.width, clipped.height),
                (actual_w as u32, actual_h as u32)
            );

            // C TIFFReadRGBATile always anchors the active region at dst_x0 = 0 and
            // dst_y0 = out_h - actual_h for BotLeft/BotRight (req_flip_y), or 0 for TopLeft/TopRight!
            let anchor_y = if req_flip_y {
                (th as usize) - actual_h
            } else {
                0
            };
            for sy in 0..actual_h {
                for sx in 0..actual_w {
                    let expected_px = pack_abgr(
                        (10 + sy * 40 + sx * 10) as u8,
                        (100 + sy * 20 + sx * 5) as u8,
                        (200 + sy * 10 + sx * 3) as u8,
                        255,
                    );
                    let dx = if flip_x { actual_w - 1 - sx } else { sx };
                    let dy_local = if flip_y { actual_h - 1 - sy } else { sy };
                    assert_eq!(
                        clipped.pixels[dy_local * actual_w + dx],
                        expected_px,
                        "clipped mismatch file={file_o:?} req={req_o:?} ({sx},{sy})"
                    );
                    assert_eq!(
                        padded.pixels[(anchor_y + dy_local) * (tw as usize) + dx],
                        expected_px,
                        "padded mismatch file={file_o:?} req={req_o:?} ({sx},{sy})"
                    );
                }
            }
            // Padding pixels outside [0..actual_w, anchor_y..anchor_y+actual_h] must be zero
            for py in 0..th as usize {
                for px in 0..tw as usize {
                    let in_active = px < actual_w && py >= anchor_y && py < anchor_y + actual_h;
                    if !in_active {
                        assert_eq!(
                            padded.pixels[py * (tw as usize) + px],
                            0,
                            "non-zero pad pixel at ({px},{py}) file={file_o:?} req={req_o:?}"
                        );
                    }
                }
            }
        }
    }

    // Differential check on real TiffFile vs system C libtiff.so.6 for BotLeft & TopLeft edge tile
    {
        #[repr(C)]
        struct MemBuf {
            data: Vec<u8>,
            pos: usize,
        }
        type ClientOpen = unsafe extern "C" fn(
            *const c_char,
            *const c_char,
            *mut c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
            *const c_void,
        ) -> *mut c_void;
        unsafe extern "C" fn m_read(h: *mut c_void, buf: *mut c_void, sz: isize) -> isize {
            let st = unsafe { &mut *h.cast::<MemBuf>() };
            let n = usize::try_from(sz)
                .unwrap_or(0)
                .min(st.data.len().saturating_sub(st.pos));
            if n > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        st.data.as_ptr().add(st.pos),
                        buf.cast::<u8>(),
                        n,
                    );
                }
                st.pos += n;
            }
            n as isize
        }
        unsafe extern "C" fn m_write(_: *mut c_void, _: *const c_void, _: isize) -> isize {
            -1
        }
        unsafe extern "C" fn m_seek(h: *mut c_void, off: u64, w: c_int) -> u64 {
            let st = unsafe { &mut *h.cast::<MemBuf>() };
            st.pos = match w {
                0 => off as usize,
                1 => (st.pos as i64 + off as i64) as usize,
                2 => (st.data.len() as i64 + off as i64) as usize,
                _ => st.pos,
            };
            st.pos as u64
        }
        unsafe extern "C" fn m_close(_: *mut c_void) -> c_int {
            0
        }
        unsafe extern "C" fn m_size(h: *mut c_void) -> u64 {
            unsafe { &*h.cast::<MemBuf>() }.data.len() as u64
        }
        unsafe extern "C" fn m_map(h: *mut c_void, base: *mut *mut c_void, sz: *mut u64) -> c_int {
            let st = unsafe { &mut *h.cast::<MemBuf>() };
            if st.data.is_empty() {
                return 0;
            }
            unsafe {
                *base = st.data.as_mut_ptr().cast();
                *sz = st.data.len() as u64;
            }
            1
        }
        unsafe extern "C" fn m_unmap(_: *mut c_void, _: *mut c_void, _: u64) {}

        let lib = DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libtiff.so.6"]).unwrap();

        let mut tf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        setup_basic_dir(&mut tf, 20, 18, 8, 3, Photometric::Rgb, compression::NONE);
        tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf.set_field(
            tag_ids::ORIENTATION,
            TagValue::Shorts(vec![Orientation::TopRight as u16]),
        )
        .unwrap();
        for t in 0..4u32 {
            let tile: Vec<u8> = (0..16 * 16 * 3)
                .map(|i| (((i + t as usize * 31) * 17) & 0xFF) as u8)
                .collect();
            tf.write_encoded_tile(t, &tile).unwrap();
        }
        tf.write_directory().unwrap();
        let bytes = tf.into_io().into_vec();

        let mut rt = TiffFile::open(MemIo::read_only(bytes.clone()), "r").unwrap();
        let r_tile = rt
            .read_rgba_tile(16, 16, Orientation::BotLeft, true)
            .unwrap();
        let client_open: ClientOpen = unsafe { *lib.symbol("TIFFClientOpen").unwrap() };
        let close_fn: unsafe extern "C" fn(*mut c_void) =
            unsafe { *lib.symbol("TIFFClose").unwrap() };
        let read_tile_ext: unsafe extern "C" fn(*mut c_void, u32, u32, *mut u32, c_int) -> c_int =
            unsafe { *lib.symbol("TIFFReadRGBATileExt").unwrap() };
        let mut mb = Box::new(MemBuf {
            data: bytes,
            pos: 0,
        });
        let name = CString::new("edge.tif").unwrap();
        let mode = CString::new("r").unwrap();
        let tif = unsafe {
            client_open(
                name.as_ptr(),
                mode.as_ptr(),
                (&raw mut *mb).cast(),
                m_read as *const c_void,
                m_write as *const c_void,
                m_seek as *const c_void,
                m_close as *const c_void,
                m_size as *const c_void,
                m_map as *const c_void,
                m_unmap as *const c_void,
            )
        };
        assert!(!tif.is_null());
        let mut c_tile = vec![0u32; 16 * 16];
        let ok = unsafe { read_tile_ext(tif, 16, 16, c_tile.as_mut_ptr(), 1) };
        unsafe { close_fn(tif) };
        assert_eq!(ok, 1);
        assert_eq!(r_tile.pixels, c_tile);
    }
}

fn build_synthetic_le_tiff(entries: &[(u16, u16, u32, u32)], extra_after_ifd: &[u8]) -> Vec<u8> {
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|e| e.0);
    let ifd_bytes = 2 + sorted.len() * 12 + 4;
    let mut out = Vec::with_capacity(8 + ifd_bytes + extra_after_ifd.len());
    out.extend_from_slice(b"II\x2A\x00");
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (tag, ty, cnt, val_or_off) in sorted {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        out.extend_from_slice(&val_or_off.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(extra_after_ifd);
    out
}

#[test]
fn w3b2_persample_on_readonly_handle_and_tag_accessors() {
    let mut w = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    w.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
    w.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
        .unwrap();
    w.set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .unwrap();
    w.set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    w.set_field_u16(tag_ids::SMINSAMPLEVALUE, 10).unwrap();
    w.set_field_u16(tag_ids::SMAXSAMPLEVALUE, 240).unwrap();
    w.write_encoded_strip(0, &[0xAAu8; 4 * 2 * 3]).unwrap();
    w.write_directory().unwrap();
    let bytes = w.into_io().into_vec();

    let mut ro = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
    assert_eq!(ro.persample_mode(), PerSampleMode::Merged);
    assert_eq!(
        ro.tags().get_field(tag_ids::IMAGEWIDTH),
        Some(&TagValue::Longs(vec![4]))
    );
    assert!(matches!(
        ro.set_field_u16(tag_ids::IMAGEWIDTH, 8),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.set_field(tag_ids::PERSAMPLE, TagValue::Ascii(String::from("multi"))),
        Err(TiffError::InvalidParameter(_))
    ));

    ro.set_field_u16(tag_ids::PERSAMPLE, 1).unwrap();
    assert_eq!(ro.persample_mode(), PerSampleMode::Multi);
    assert_eq!(
        ro.get_field(tag_ids::PERSAMPLE).as_deref(),
        Some(&TagValue::Shorts(vec![1]))
    );
    assert_eq!(
        ro.get_field_defaulted(tag_ids::SMINSAMPLEVALUE).as_deref(),
        Some(&TagValue::Shorts(vec![10, 10, 10]))
    );

    ro.set_field(tag_ids::PERSAMPLE, TagValue::Shorts(vec![0]))
        .unwrap();
    assert_eq!(ro.persample_mode(), PerSampleMode::Merged);
    assert!(matches!(
        ro.set_field_u16(tag_ids::PERSAMPLE, 2),
        Err(TiffError::InvalidTag(_))
    ));
    assert!(matches!(
        ro.set_codec_option(tag_ids::PERSAMPLE, CodecOptionValue::I32(1)),
        Err(TiffError::InvalidTag(_))
    ));
}

#[test]
fn w3b2_host_fill_order_l_b_h_scanline_strip_tile_raw_and_rgba() {
    let opts = OpenOptions::default();
    assert_eq!(
        RasterOpenMode::parse("rL", &opts).unwrap().host_fill_order,
        FillOrder::Lsb2Msb
    );
    assert_eq!(
        RasterOpenMode::parse("rB", &opts).unwrap().host_fill_order,
        FillOrder::Msb2Lsb
    );
    assert_eq!(
        RasterOpenMode::parse("rH", &opts).unwrap().host_fill_order,
        FillOrder::Msb2Lsb
    );

    // 1. Scanline / strip / raw / partial read / user_buffer / RGBA with FillOrder=1 file opened under "rL" and "rH".
    let logical: Vec<u8> = vec![0x12, 0x34, 0xA5, 0xC3, 0x0F, 0xF0, 0x81, 0x42];
    let mut rev_logical = logical.clone();
    reverse_bits(&mut rev_logical);

    let mut w =
        TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts.clone()).unwrap();
    w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    w.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    w.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    w.set_field_u16(tag_ids::FILLORDER, FillOrder::Msb2Lsb as u16)
        .unwrap();
    w.set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    w.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    w.write_encoded_strip(0, &logical).unwrap();
    w.write_directory().unwrap();
    let none_fo1_bytes = w.into_io().into_vec();

    // Open with 'L' host mode -> host expects reversed bits vs directory FO=1.
    let mut tf_l = TiffFile::open(MemIo::read_only(none_fo1_bytes.clone()), "rL").unwrap();
    assert_eq!(tf_l.host_fill_order(), FillOrder::Lsb2Msb);
    assert!(tf_l.needs_fill_order_reverse());

    let mut row0 = [0u8; 4];
    tf_l.read_scanline(&mut row0, 0, 0).unwrap();
    assert_eq!(&row0[..], &rev_logical[..4]);

    let mut full_strip = [0u8; 8];
    assert_eq!(tf_l.read_encoded_strip(0, &mut full_strip).unwrap(), 8);
    assert_eq!(&full_strip[..], &rev_logical[..]);

    // Prefix/partial strip read (0 < len < expected) exercises partial-read fallback reversal.
    let mut partial_strip = [0u8; 4];
    assert_eq!(tf_l.read_encoded_strip(0, &mut partial_strip).unwrap(), 4);
    assert_eq!(&partial_strip[..], &rev_logical[..4]);

    // Raw strip I/O NEVER reverses bits (matches C TIFFReadRawStrip / TIFFWriteRawStrip).
    let mut raw_strip = [0u8; 8];
    assert_eq!(tf_l.read_raw_strip(0, &mut raw_strip).unwrap(), 8);
    assert_eq!(&raw_strip[..], &logical[..]);

    // read_from_user_buffer honours host_fill_order too.
    let mut user_out = [0u8; 8];
    assert_eq!(
        tf_l.read_from_user_buffer(0, &logical, &mut user_out)
            .unwrap(),
        8
    );
    assert_eq!(&user_out[..], &rev_logical[..]);

    // RGBA reader reflects reversed samples when opened with 'L' (default BotLeft returns row 1 first).
    let rgba_l = tf_l.read_rgba_image(true).unwrap();
    assert_eq!((rgba_l.pixels[0] & 0xFF) as u8, rev_logical[4]);
    let rgba_tl = tf_l
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!((rgba_tl.pixels[0] & 0xFF) as u8, rev_logical[0]);

    // Same file opened with 'H' (alias for 'B', Msb2Lsb) matches directory FO=1 with no reversal.
    let mut tf_h = TiffFile::open(MemIo::read_only(none_fo1_bytes), "rH").unwrap();
    assert_eq!(tf_h.host_fill_order(), FillOrder::Msb2Lsb);
    assert!(!tf_h.needs_fill_order_reverse());
    let mut row_h = [0u8; 4];
    tf_h.read_scanline(&mut row_h, 0, 0).unwrap();
    assert_eq!(&row_h[..], &logical[..4]);

    // 2. Write paths under "wL": write_encoded_strip (FO=1 vs FO=2) + write_encoded_tile + compressed DEFLATE + CCITT internal FO.
    let mut w_l =
        TiffFile::open_with_options(MemIo::new(), "wL", opts.clone(), IfdReadOptions::default())
            .unwrap();
    assert_eq!(w_l.host_fill_order(), FillOrder::Lsb2Msb);
    w_l.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    w_l.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    w_l.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    w_l.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    w_l.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    w_l.set_field_u16(tag_ids::FILLORDER, FillOrder::Msb2Lsb as u16)
        .unwrap();
    w_l.set_field_u16(tag_ids::COMPRESSION, compression::ADOBE_DEFLATE)
        .unwrap();
    w_l.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    w_l.write_encoded_strip(0, &logical).unwrap();
    w_l.write_directory().unwrap();
    let wl_bytes = w_l.into_io().into_vec();

    // On compressed DEFLATE written under wL + FILLORDER=1, the disk stream is bit-reversed
    // (matching C LibTIFF): reading back with 'rB' (host == dir FO=1, no un-reversal) hits a zlib
    // decode error just like C TIFFReadEncodedStrip, whereas 'rL' reverses back and succeeds!
    let mut r_b = TiffFile::open(MemIo::read_only(wl_bytes.clone()), "rB").unwrap();
    let mut dec_b = [0u8; 8];
    assert!(r_b.read_encoded_strip(0, &mut dec_b).is_err());
    let mut r_l = TiffFile::open(MemIo::read_only(wl_bytes), "rL").unwrap();
    let mut dec_l = [0u8; 8];
    r_l.read_encoded_strip(0, &mut dec_l).unwrap();
    assert_eq!(&dec_l[..], &logical[..]);

    // Uncompressed 'wL' + FO=1 writes bit-reversed bytes to disk so 'rB' observes rev_logical cleanly.
    let mut wu_l =
        TiffFile::open_with_options(MemIo::new(), "wL", opts.clone(), IfdReadOptions::default())
            .unwrap();
    wu_l.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    wu_l.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    wu_l.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    wu_l.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    wu_l.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    wu_l.set_field_u16(tag_ids::FILLORDER, FillOrder::Msb2Lsb as u16)
        .unwrap();
    wu_l.set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    wu_l.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    wu_l.write_encoded_strip(0, &logical).unwrap();
    wu_l.write_directory().unwrap();
    let wul_bytes = wu_l.into_io().into_vec();
    let mut ru_b = TiffFile::open(MemIo::read_only(wul_bytes), "rB").unwrap();
    let mut dec_u_b = [0u8; 8];
    ru_b.read_encoded_strip(0, &mut dec_u_b).unwrap();
    assert_eq!(&dec_u_b[..], &rev_logical[..]);

    // Tiled 'L' write + 'B' / 'L' read.
    let tile_in = vec![0xD2u8; 16 * 16];
    let mut tile_rev = tile_in.clone();
    reverse_bits(&mut tile_rev);
    let mut wt_l =
        TiffFile::open_with_options(MemIo::new(), "wL", opts.clone(), IfdReadOptions::default())
            .unwrap();
    wt_l.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    wt_l.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    wt_l.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    wt_l.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    wt_l.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    wt_l.set_field_u16(tag_ids::FILLORDER, FillOrder::Msb2Lsb as u16)
        .unwrap();
    wt_l.set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    wt_l.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    wt_l.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    wt_l.write_encoded_tile(0, &tile_in).unwrap();
    wt_l.write_directory().unwrap();
    let wt_bytes = wt_l.into_io().into_vec();

    let mut rt_b = TiffFile::open(MemIo::read_only(wt_bytes.clone()), "rB").unwrap();
    let mut rt_b_buf = vec![0u8; 256];
    rt_b.read_encoded_tile(0, &mut rt_b_buf).unwrap();
    assert_eq!(rt_b_buf, tile_rev);
    let mut rt_l = TiffFile::open(MemIo::read_only(wt_bytes), "rL").unwrap();
    let mut rt_l_buf = vec![0u8; 256];
    rt_l.read_encoded_tile(0, &mut rt_l_buf).unwrap();
    assert_eq!(rt_l_buf, tile_in);

    // CCITT Fax4 handles fill order internally (`handles_fill_order_internally == true`): no extra reversal under 'L'.
    let fax_row = [0xAAu8; 2];
    let mut wf =
        TiffFile::open_with_options(MemIo::new(), "wL", opts, IfdReadOptions::default()).unwrap();
    wf.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    wf.set_field_u32(tag_ids::IMAGELENGTH, 1).unwrap();
    wf.set_field_u16(tag_ids::BITSPERSAMPLE, 1).unwrap();
    wf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    wf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsWhite as u16)
        .unwrap();
    wf.set_field_u16(tag_ids::FILLORDER, FillOrder::Lsb2Msb as u16)
        .unwrap();
    wf.set_field_u16(tag_ids::COMPRESSION, compression::CCITT_FAX4)
        .unwrap();
    wf.write_scanline(&fax_row, 0, 0).unwrap();
    wf.write_directory().unwrap();
    let wf_bytes = wf.into_io().into_vec();

    let mut rf_b = TiffFile::open(MemIo::read_only(wf_bytes), "rB").unwrap();
    let mut fax_out = [0u8; 2];
    rf_b.read_scanline(&mut fax_out, 0, 0).unwrap();
    assert_eq!(fax_out, fax_row);
}

#[test]
fn w3b2_strile_dimension_bomb_rows_per_strip_1_and_synthesis_guards() {
    // 1. Exact 142-byte RowsPerStrip=1 dimension bomb (SAFE-S1T26-W3R2-002):
    // 2147483647 x 2147483647, spp=4, bps=8, rps=1, StripOffsets=[8] (cnt=1), StripByteCounts=[16] (cnt=1).
    let bps_payload = [8u16, 8, 8, 8]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let off_bps = (8 + 2 + 9 * 12 + 4) as u32;
    let bomb_bytes = build_synthetic_le_tiff(
        &[
            (ifd_tag::IMAGE_WIDTH, 4, 1, i32::MAX as u32),
            (ifd_tag::IMAGE_LENGTH, 4, 1, i32::MAX as u32),
            (ifd_tag::BITS_PER_SAMPLE, 3, 4, off_bps),
            (ifd_tag::COMPRESSION, 3, 1, u32::from(compression::NONE)),
            (
                tag_ids::PHOTOMETRIC as u16,
                3,
                1,
                Photometric::Rgb as u16 as u32,
            ),
            (ifd_tag::STRIP_OFFSETS, 4, 1, 8),
            (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, 4),
            (ifd_tag::ROWS_PER_STRIP, 4, 1, 1),
            (ifd_tag::STRIP_BYTE_COUNTS, 4, 1, 16),
        ],
        &bps_payload,
    );
    assert!(bomb_bytes.len() <= 160);

    let t0 = Instant::now();
    let err_r = TiffFile::open(MemIo::read_only(bomb_bytes.clone()), "r");
    assert!(
        err_r.is_err(),
        "142-byte RowsPerStrip=1 bomb must fail eager open cleanly"
    );
    assert!(t0.elapsed().as_millis() < 50);

    // In deferred 'rD' mode with out-of-line StripOffsets (count=2 -> >4B so IfdFile defers),
    // open succeeds like C TIFFOpen("rD"), and deferred loading/read fails cleanly in < 50 ms.
    let opts = OpenOptions::default();
    let mode_rd = RasterOpenMode::parse("rD", &opts).unwrap();
    let mut reg = FieldRegistry::full();
    let mut ool_extra = bps_payload;
    let off2_pos = off_bps + ool_extra.len() as u32;
    ool_extra.extend_from_slice(&8u32.to_le_bytes());
    ool_extra.extend_from_slice(&8u32.to_le_bytes());
    let bc2_pos = off_bps + ool_extra.len() as u32;
    ool_extra.extend_from_slice(&16u32.to_le_bytes());
    ool_extra.extend_from_slice(&16u32.to_le_bytes());
    let bomb_ool_bytes = build_synthetic_le_tiff(
        &[
            (ifd_tag::IMAGE_WIDTH, 4, 1, i32::MAX as u32),
            (ifd_tag::IMAGE_LENGTH, 4, 1, i32::MAX as u32),
            (ifd_tag::BITS_PER_SAMPLE, 3, 4, off_bps),
            (ifd_tag::COMPRESSION, 3, 1, u32::from(compression::NONE)),
            (
                tag_ids::PHOTOMETRIC as u16,
                3,
                1,
                Photometric::Rgb as u16 as u32,
            ),
            (ifd_tag::STRIP_OFFSETS, 4, 2, off2_pos),
            (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, 4),
            (ifd_tag::ROWS_PER_STRIP, 4, 1, 1),
            (ifd_tag::STRIP_BYTE_COUNTS, 4, 2, bc2_pos),
        ],
        &ool_extra,
    );
    let ifd_file = IfdFile::open(
        MemIo::read_only(bomb_ool_bytes.clone()),
        false,
        &opts,
        &IfdReadOptions {
            defer_strile_load: true,
            ..IfdReadOptions::default()
        },
    )
    .unwrap();
    let mut st_rd = load_ifd_file_into_state(
        &ifd_file,
        FieldDomain::Main,
        &opts,
        &mode_rd,
        bomb_ool_bytes.len() as u64,
        &mut reg,
    )
    .unwrap();
    assert!(st_rd.layout.arrays.is_deferred());
    assert!(
        ensure_deferred_striles_loaded(
            &ifd_file,
            &mode_rd,
            &mut st_rd.store,
            &mut reg,
            &mut st_rd.layout,
        )
        .is_err()
    );
    assert!(read_strile_entry_or_deferred(&ifd_file, &st_rd.layout, 0).is_err());
    assert!(t0.elapsed().as_millis() < 50);

    // 2. Tiled > 1M expected tiles with TileOffsets count=1 fails cleanly ("TileOffsets").
    let tiled_bomb = build_synthetic_le_tiff(
        &[
            (ifd_tag::IMAGE_WIDTH, 4, 1, 16_000_016),
            (ifd_tag::IMAGE_LENGTH, 4, 1, 32),
            (ifd_tag::BITS_PER_SAMPLE, 3, 1, 8),
            (ifd_tag::COMPRESSION, 3, 1, u32::from(compression::NONE)),
            (
                tag_ids::PHOTOMETRIC as u16,
                3,
                1,
                Photometric::MinIsBlack as u16 as u32,
            ),
            (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, 1),
            (ifd_tag::TILE_WIDTH, 4, 1, 16),
            (ifd_tag::TILE_LENGTH, 4, 1, 16),
            (ifd_tag::TILE_OFFSETS, 4, 1, 8),
            (ifd_tag::TILE_BYTE_COUNTS, 4, 1, 256),
        ],
        &[],
    );
    assert!(TiffFile::open(MemIo::read_only(tiled_bomb), "r").is_err());

    // 3. Separate planar overflow (per_plane * spp > u32::MAX) hits Overflow cleanly.
    let sep_ovf = build_synthetic_le_tiff(
        &[
            (ifd_tag::IMAGE_WIDTH, 4, 1, 8),
            (ifd_tag::IMAGE_LENGTH, 4, 1, 1_500_000_000),
            (ifd_tag::BITS_PER_SAMPLE, 3, 1, 8),
            (ifd_tag::COMPRESSION, 3, 1, u32::from(compression::NONE)),
            (
                tag_ids::PHOTOMETRIC as u16,
                3,
                1,
                Photometric::Rgb as u16 as u32,
            ),
            (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, 4),
            (
                ifd_tag::PLANAR_CONFIG,
                3,
                1,
                PlanarConfig::Separate as u16 as u32,
            ),
            (ifd_tag::ROWS_PER_STRIP, 4, 1, 1),
            (ifd_tag::STRIP_OFFSETS, 4, 1, 8),
            (ifd_tag::STRIP_BYTE_COUNTS, 4, 1, 16),
        ],
        &[],
    );
    assert!(matches!(
        TiffFile::open(MemIo::read_only(sep_ovf), "r"),
        Err(TiffError::Overflow(_))
    ));

    // 4. Single-strip and multi-strip missing StripByteCounts with huge expected size beyond stream_len fail cleanly
    // (never synthesize multi-GiB StripByteCounts in eager or deferred mode).
    let no_bc_single = build_synthetic_le_tiff(
        &[
            (ifd_tag::IMAGE_WIDTH, 4, 1, i32::MAX as u32),
            (ifd_tag::IMAGE_LENGTH, 4, 1, 1),
            (ifd_tag::BITS_PER_SAMPLE, 3, 1, 8),
            (ifd_tag::COMPRESSION, 3, 1, u32::from(compression::NONE)),
            (
                tag_ids::PHOTOMETRIC as u16,
                3,
                1,
                Photometric::MinIsBlack as u16 as u32,
            ),
            (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, 1),
            (ifd_tag::ROWS_PER_STRIP, 4, 1, 1),
            (ifd_tag::STRIP_OFFSETS, 4, 1, 8),
        ],
        &[],
    );
    assert!(TiffFile::open(MemIo::read_only(no_bc_single.clone()), "r").is_err());
    assert!(TiffFile::open(MemIo::read_only(no_bc_single), "rD").is_err());

    let extra_offs = [8u32, 16u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let off_arr = (8 + 2 + 8 * 12 + 4) as u32;
    let no_bc_multi = build_synthetic_le_tiff(
        &[
            (ifd_tag::IMAGE_WIDTH, 4, 1, i32::MAX as u32),
            (ifd_tag::IMAGE_LENGTH, 4, 1, 2),
            (ifd_tag::BITS_PER_SAMPLE, 3, 1, 8),
            (ifd_tag::COMPRESSION, 3, 1, u32::from(compression::NONE)),
            (
                tag_ids::PHOTOMETRIC as u16,
                3,
                1,
                Photometric::MinIsBlack as u16 as u32,
            ),
            (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, 1),
            (ifd_tag::ROWS_PER_STRIP, 4, 1, 1),
            (ifd_tag::STRIP_OFFSETS, 4, 2, off_arr),
        ],
        &extra_offs,
    );
    assert!(TiffFile::open(MemIo::read_only(no_bc_multi.clone()), "r").is_err());
    let mut tf_no_bc_rd = TiffFile::open(MemIo::read_only(no_bc_multi), "rD").unwrap();
    let mut row_tmp = [0u8; 8];
    assert!(tf_no_bc_rd.read_scanline(&mut row_tmp, 0, 0).is_err());

    // 5. Present StripByteCounts=[0] with truncated huge expected strip refuses to synthesize multi-GiB counts[0].
    let bc_zero_huge = build_synthetic_le_tiff(
        &[
            (ifd_tag::IMAGE_WIDTH, 4, 1, i32::MAX as u32),
            (ifd_tag::IMAGE_LENGTH, 4, 1, 1),
            (ifd_tag::BITS_PER_SAMPLE, 3, 1, 8),
            (ifd_tag::COMPRESSION, 3, 1, u32::from(compression::NONE)),
            (
                tag_ids::PHOTOMETRIC as u16,
                3,
                1,
                Photometric::MinIsBlack as u16 as u32,
            ),
            (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, 1),
            (ifd_tag::ROWS_PER_STRIP, 4, 1, 1),
            (ifd_tag::STRIP_OFFSETS, 4, 1, 8),
            (ifd_tag::STRIP_BYTE_COUNTS, 4, 1, 0),
        ],
        &[],
    );
    let ifd_z = IfdFile::open(
        MemIo::read_only(bc_zero_huge.clone()),
        false,
        &opts,
        &IfdReadOptions::default(),
    )
    .unwrap();
    let st_z = load_ifd_file_into_state(
        &ifd_z,
        FieldDomain::Main,
        &opts,
        &RasterOpenMode::parse("r", &opts).unwrap(),
        bc_zero_huge.len() as u64,
        &mut reg,
    )
    .unwrap();
    assert_eq!(st_z.layout.arrays.strile_bytecount(0).unwrap(), 0);
    let ifd_z_rd = IfdFile::open(
        MemIo::read_only(bc_zero_huge.clone()),
        false,
        &opts,
        &IfdReadOptions {
            defer_strile_load: true,
            ..IfdReadOptions::default()
        },
    )
    .unwrap();
    let st_z_rd = load_ifd_file_into_state(
        &ifd_z_rd,
        FieldDomain::Main,
        &opts,
        &mode_rd,
        bc_zero_huge.len() as u64,
        &mut reg,
    )
    .unwrap();
    assert_eq!(
        read_strile_entry_or_deferred(&ifd_z_rd, &st_z_rd.layout, 0).unwrap(),
        (8, 0)
    );
}

#[test]
fn w3r3_partial_strile_read_guards_none_and_compressed_ratio_and_valid_short_reads() {
    // Core sibling of SAFE-S1T22-W3R3-004:
    // Partial strile reads (`0 < out_buf.len() < expected`) reject both truncated `NONE`
    // and impossible physical compression ratios BEFORE allocating `temp_out`.
    let make_partial_bomb = |comp: u16, w: u32, h: u32, bps: u16, spp: u16, bc: u32| {
        let mut raw = build_synthetic_le_tiff(
            &[
                (ifd_tag::IMAGE_WIDTH, 4, 1, w),
                (ifd_tag::IMAGE_LENGTH, 4, 1, h),
                (ifd_tag::BITS_PER_SAMPLE, 3, 1, u32::from(bps)),
                (ifd_tag::COMPRESSION, 3, 1, u32::from(comp)),
                (
                    tag_ids::PHOTOMETRIC as u16,
                    3,
                    1,
                    Photometric::MinIsBlack as u16 as u32,
                ),
                (ifd_tag::SAMPLES_PER_PIXEL, 3, 1, u32::from(spp)),
                (ifd_tag::ROWS_PER_STRIP, 4, 1, h),
                (ifd_tag::STRIP_OFFSETS, 4, 1, 8),
                (ifd_tag::STRIP_BYTE_COUNTS, 4, 1, bc),
            ],
            &[],
        );
        // Ensure `[8, 8 + bc)` fits inside the buffer so EOF checks pass and the ratio/length guard fires.
        if raw.len() < 8 + bc as usize {
            raw.resize(8 + bc as usize, 0);
        }
        raw
    };

    // 1. `NONE` 100_000_000 x 1 (spp=4, bps=8, expected=400 MB, bc=16), buf=[0u8; 16] -> CodecError, no 400 MB alloc.
    let none_bomb = make_partial_bomb(compression::NONE, 100_000_000, 1, 8, 4, 16);
    let mut tf_none = TiffFile::open(MemIo::read_only(none_bomb), "r").unwrap();
    let mut partial = [0u8; 16];
    let t0 = Instant::now();
    assert!(matches!(
        tf_none.read_encoded_strip(0, &mut partial),
        Err(TiffError::CodecError(_))
    ));
    assert!(t0.elapsed().as_millis() < 50);

    // 2. `ADOBE_DEFLATE` & `DEFLATE` + every codec ratio branch (`max_ratio > 0` and `_ => 0`) -> CompressionBomb, no 400 MB alloc.
    for comp in [
        compression::CCITT_RLE,
        compression::CCITT_FAX3,
        compression::CCITT_RLEW,
        compression::LZW,
        compression::JPEG,
        compression::ADOBE_DEFLATE,
        compression::DEFLATE,
        compression::PACKBITS,
        compression::PIXARLOG,
        compression::LZMA,
        compression::WEBP,
        compression::ZSTD,
    ] {
        let bomb = make_partial_bomb(comp, 100_000_000, 1, 8, 4, 16);
        let mut tf = TiffFile::open(MemIo::read_only(bomb), "r").unwrap();
        register_external_codecs_on_file(&mut tf);
        let t_comp = Instant::now();
        let res = tf.read_encoded_strip(0, &mut partial);
        assert!(
            matches!(res, Err(TiffError::CompressionBomb { .. })),
            "expected CompressionBomb for comp={comp}, got {res:?}"
        );
        assert!(t_comp.elapsed().as_millis() < 50);
    }

    // 3. `CCITT_FAX4` (comp=4) uses `image_width.max(256)` as max_ratio; tall 1-bit strip exceeds it.
    let fax4_bomb = make_partial_bomb(compression::CCITT_FAX4, 256, 1_000_000, 1, 1, 16);
    let mut tf_fax4 = TiffFile::open(MemIo::read_only(fax4_bomb), "r").unwrap();
    assert!(matches!(
        tf_fax4.read_encoded_strip(0, &mut partial),
        Err(TiffError::CompressionBomb { .. })
    ));

    // 4. Legitimate small compressed partial strip reads (`ADOBE_DEFLATE` and `ZSTD`) succeed cleanly.
    for comp in [compression::ADOBE_DEFLATE, compression::ZSTD] {
        let mut wf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        register_external_codecs_on_file(&mut wf);
        setup_basic_dir(&mut wf, 64, 1, 8, 4, Photometric::Rgb, comp);
        wf.set_field_u32(tag_ids::ROWSPERSTRIP, 1).unwrap();
        let strip_data: Vec<u8> = (0..64 * 4).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
        wf.write_encoded_strip(0, &strip_data).unwrap();
        wf.write_directory().unwrap();
        let bytes = wf.into_io().into_vec();

        let mut rt = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        register_external_codecs_on_file(&mut rt);
        let mut got = [0u8; 16];
        assert_eq!(rt.read_encoded_strip(0, &mut got).unwrap(), 16);
        assert_eq!(&got[..], &strip_data[..16]);
    }
}
