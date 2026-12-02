// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Integration tests exercising `io`, `header`, `math`, and `tiff-core-common`
//! end-to-end across adapters, fault injection, and resource limits.

use std::io::{Cursor, ErrorKind, Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

use libtiff_core::{
    AllocTracker, ByteOrder, CustomIo, FaultTrigger, FaultyIo, FaultyStats, FileIo, HeaderKind,
    MemIo, OpenOptions, TiffError, TiffHeader, TiffIo, align_up_u64, alloc_budgeted_bytes,
    cast_isize_to_usize, cast_usize_to_isize, cast_usize_to_u32, cast_usize_to_u64,
    check_alloc_budget, check_decompression_budget, checked_alloc_size, checked_range,
    checked_subslice, checked_subslice_mut, compute_row_size64, how_many_u64, read_exact_at,
    read_exact_loop, validated_tracker, view_or_read, write_all_loop,
};

#[test]
fn header_stream_and_budget_end_to_end() {
    let hdr = TiffHeader::bigtiff(ByteOrder::Big, 64);
    let mut mem = MemIo::with_capacity(256);
    hdr.write_to(&mut mem).unwrap();

    let row_bytes = compute_row_size64(17, 3, 12).unwrap();
    let aligned_row = align_up_u64(row_bytes, 2).unwrap();
    assert_eq!(row_bytes, 77);
    assert_eq!(aligned_row, 78);
    assert_eq!(align_up_u64(8, 4), Ok(8));
    assert!(align_up_u64(1, 0).is_err());
    assert!(how_many_u64(15, 4).is_ok());
    assert!(how_many_u64(1, 0).is_err());

    let opts = OpenOptions {
        max_single_mem_alloc: Some(256),
        max_cumulated_mem_alloc: Some(512),
        max_compression_ratio: Some(4.0),
        strip_chop: true,
    };
    let tracker = validated_tracker(&opts).unwrap();
    assert_eq!(checked_alloc_size(10, 4, &tracker), Ok(40));
    assert!(checked_alloc_size(300, 1, &tracker).is_err());

    let mut buf = alloc_budgeted_bytes(&tracker, aligned_row, 1).unwrap();
    assert_eq!(buf.len(), 78);
    assert!(!buf.is_empty());
    assert_eq!(buf.reserved_bytes(), 78);
    buf.as_mut_slice().fill(0x5A);
    buf[0] = 0x5B;
    assert_eq!(buf[0], 0x5B);
    assert_eq!(buf.as_slice()[1], 0x5A);
    mem.write_at(64, buf.as_slice()).unwrap();

    let mut scratch = Vec::new();
    assert_eq!(
        view_or_read(&mem, 64, 2, &mut scratch).unwrap(),
        &[0x5B, 0x5A]
    );
    assert!(view_or_read(&FaultyIo::new(MemIo::new()), 0, 4, &mut scratch).is_err());

    let faulty = FaultyIo::new(mem).with_max_read_chunk(5);
    assert_eq!(TiffHeader::read_from(&faulty).unwrap(), hdr);
    let view = view_or_read(&faulty, 64, 78, &mut scratch).unwrap();
    assert_eq!(view[0], 0x5B);
    assert!(view[1..].iter().all(|&b| b == 0x5A));
    assert!(faulty.stats().read_chunks >= 16);

    let r_extra = check_alloc_budget(&tracker, 10, 1).unwrap();
    drop(r_extra);
    let decomp = check_decompression_budget(&tracker, 20, 80).unwrap();
    assert_eq!(tracker.used_bytes(), 78 + 80);
    drop(decomp);
    drop(buf);
    assert_eq!(tracker.used_bytes(), 0);

    let unlimited = validated_tracker(&OpenOptions::default()).unwrap();
    assert!(alloc_budgeted_bytes(&unlimited, isize::MAX as u64, 1).is_err());
    assert!(
        validated_tracker(&OpenOptions {
            max_compression_ratio: Some(-1.0),
            ..OpenOptions::default()
        })
        .is_err()
    );
}

#[test]
fn cross_adapter_header_parity_file_custom_and_faulty() {
    let path = std::env::temp_dir().join(format!("s1_t08_int_{}.tif", std::process::id()));
    let hdr = TiffHeader::new(HeaderKind::Mdi, ByteOrder::Big, 32).unwrap();
    assert!(hdr.is_mdi());
    assert!(TiffHeader::new(HeaderKind::Classic, ByteOrder::Little, 1 << 40).is_err());

    let mut file = FileIo::create(&path).unwrap();
    hdr.write_to(&mut file).unwrap();
    file.truncate(16).unwrap();
    file.flush().unwrap();
    drop(file.into_file());

    let mut rw_file = FileIo::open_rw(&path).unwrap();
    assert!(!rw_file.is_read_only());
    rw_file.flush().unwrap();
    drop(rw_file);

    let mut ro_file = FileIo::open(&path).unwrap();
    assert_eq!(TiffHeader::read_from(&ro_file).unwrap(), hdr);
    assert_eq!(read_exact_at::<4>(&ro_file, 0).unwrap(), *b"PE\x00\x2a");
    assert!(read_exact_at::<4>(&ro_file, 100).is_err());
    assert_eq!(ro_file.write_at(0, b"X"), Err(TiffError::ReadOnly));
    assert_eq!(ro_file.truncate(1), Err(TiffError::ReadOnly));
    ro_file.flush().unwrap();
    let mut bad_trunc = FileIo::from_file(std::fs::File::open(&path).unwrap(), false);
    assert!(bad_trunc.truncate(10).is_err());
    let _ = std::fs::remove_file(&path);
    assert!(FileIo::open("/nonexistent_s1_t08_int_xyz").is_err());

    let mut cursor_io = CustomIo::from_read_writer(Cursor::new(Vec::<u8>::new()));
    hdr.write_to(&mut cursor_io).unwrap();
    assert_eq!(TiffHeader::read_from(&cursor_io).unwrap(), hdr);
    cursor_io.flush().unwrap();
    assert!(cursor_io.truncate(4).is_err());

    let mut fail_write = FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(0));
    assert!(matches!(
        hdr.write_to(&mut fail_write),
        Err(TiffError::Io(_))
    ));
    let mut ro_mem = MemIo::read_only(Vec::new());
    assert!(!ro_mem.as_slice().is_empty() || ro_mem.is_read_only());
    assert_eq!(hdr.write_to(&mut ro_mem), Err(TiffError::ReadOnly));
    assert_eq!(ro_mem.truncate(0), Err(TiffError::ReadOnly));
    ro_mem.flush().unwrap();
    assert!(ro_mem.read_at(u64::MAX, &mut [0u8; 2]).is_err());
    assert!(ro_mem.read_at(10, &mut [0u8; 2]).is_err());

    let mut rw_mem = MemIo::from_vec(vec![1, 2, 3, 4]);
    rw_mem.truncate(2).unwrap();
    rw_mem.flush().unwrap();
    assert_eq!(rw_mem.as_slice(), &[1, 2]);
    assert!(rw_mem.write_at(u64::MAX, &[1]).is_err());

    let mut too_small = [0u8; 4];
    assert!(hdr.encode_into(&mut too_small).is_err());
    assert!(
        TiffHeader {
            kind: HeaderKind::Classic,
            byte_order: ByteOrder::Little,
            first_ifd_offset: 1 << 40,
        }
        .to_vec()
        .is_err()
    );
    assert!(TiffHeader::parse_slice(&too_small).is_err());
    assert!(TiffHeader::parse_slice(b"II\x2b\x00\x08\x00\x00\x00").is_err());
    assert!(TiffHeader::read_from(&MemIo::read_only(too_small.to_vec())).is_err());

    let mut arr = [1u8, 2, 3, 4];
    assert_eq!(checked_subslice(&arr, 1, 2).unwrap(), &[2, 3]);
    assert!(checked_range(3, 5, 4).is_err());
    assert!(checked_subslice_mut(&mut arr, 2, 5).is_err());
    checked_subslice_mut(&mut arr, 0, 2)
        .unwrap()
        .copy_from_slice(&[9, 8]);
    assert_eq!(arr, [9, 8, 3, 4]);

    assert_eq!(cast_usize_to_u32(10), Ok(10));
    assert!(cast_usize_to_u32(usize::MAX).is_err());
    assert_eq!(cast_usize_to_isize(10), Ok(10));
    assert!(cast_usize_to_isize(usize::MAX).is_err());
    assert_eq!(cast_isize_to_usize(10), Ok(10));
    assert!(cast_isize_to_usize(-1).is_err());
}

#[test]
fn integration_covers_custom_faulty_and_loop_edge_cases() {
    struct FailIo {
        fail_seek: bool,
    }
    impl Read for FailIo {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("rerr"))
        }
    }
    impl Write for FailIo {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("werr"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::other("ferr"))
        }
    }
    impl Seek for FailIo {
        fn seek(&mut self, _pos: SeekFrom) -> std::io::Result<u64> {
            if self.fail_seek {
                Err(std::io::Error::other("serr"))
            } else {
                Ok(0)
            }
        }
    }

    let mut out = [0u8; 4];
    let mut step = 0usize;
    read_exact_loop(0, &mut out, |_, dst| {
        step += 1;
        if step == 1 {
            return Err(std::io::Error::from(ErrorKind::Interrupted));
        }
        dst.fill(0x11);
        Ok(dst.len())
    })
    .unwrap();
    assert!(read_exact_loop(0, &mut out, |_, _| Ok(0)).is_err());
    assert!(read_exact_loop(0, &mut out, |_, _| Ok(9)).is_err());
    assert!(read_exact_loop(u64::MAX, &mut out, |_, _| Ok(1)).is_err());
    assert!(read_exact_loop(0, &mut out, |_, _| Err(std::io::Error::other("x"))).is_err());

    let mut wstep = 0usize;
    write_all_loop(0, b"abcd", |_, src| {
        wstep += 1;
        if wstep == 1 {
            return Err(std::io::Error::from(ErrorKind::Interrupted));
        }
        Ok(src.len())
    })
    .unwrap();
    assert!(write_all_loop(0, b"a", |_, _| Ok(0)).is_err());
    assert!(write_all_loop(0, b"a", |_, _| Ok(5)).is_err());
    assert!(write_all_loop(u64::MAX, b"ab", |_, _| Ok(1)).is_err());
    assert!(write_all_loop(0, b"a", |_, _| Err(std::io::Error::other("y"))).is_err());

    let f_ro = CustomIo::from_reader(FailIo { fail_seek: true });
    assert!(f_ro.read_at(0, &mut out).is_err());
    assert!(f_ro.len().is_err());
    let f_ro2 = CustomIo::from_reader(FailIo { fail_seek: false });
    assert!(f_ro2.read_at(0, &mut out).is_err());
    let mut f_rw = CustomIo::from_read_writer(FailIo { fail_seek: true });
    assert!(f_rw.read_at(0, &mut out).is_err());
    assert!(f_rw.write_at(0, b"x").is_err());
    assert!(f_rw.len().is_err());
    assert!(f_rw.flush().is_err());
    let mut f_rw2 = CustomIo::from_read_writer(FailIo { fail_seek: false });
    assert!(f_rw2.read_at(0, &mut out).is_err());
    assert!(f_rw2.write_at(0, b"x").is_err());
    assert!(f_rw2.flush().is_err());

    let data = Arc::new(Mutex::new(vec![0u8; 6]));
    let d1 = Arc::clone(&data);
    let d2 = Arc::clone(&data);
    let d3 = Arc::clone(&data);
    let mut cb = CustomIo::from_callbacks(
        move |off, dst| {
            dst.copy_from_slice(checked_subslice(&d1.lock().unwrap(), off, dst.len())?);
            Ok(())
        },
        move || Ok(cast_usize_to_u64(d2.lock().unwrap().len())),
    )
    .with_writer(move |off, src| {
        checked_subslice_mut(&mut d3.lock().unwrap(), off, src.len())?.copy_from_slice(src);
        Ok(())
    })
    .with_truncate(|_| Ok(()))
    .with_flush(|| Ok(()));
    cb.write_at(1, b"hi").unwrap();
    cb.truncate(4).unwrap();
    cb.flush().unwrap();
    assert_eq!(cb.len().unwrap(), 6);

    let mut ro_inner_f = FaultyIo::new(MemIo::read_only(vec![]));
    assert_eq!(ro_inner_f.write_at(0, b"x"), Err(TiffError::ReadOnly));
    assert_eq!(ro_inner_f.truncate(1), Err(TiffError::ReadOnly));
    let mut ro_wb_f = FaultyIo::new(MemIo::read_only(vec![])).with_write_byte_fault(2);
    assert_eq!(ro_wb_f.write_at(0, b"abcd"), Err(TiffError::ReadOnly));
    let len_inner_err = FaultyIo::new(CustomIo::from_callbacks(
        |_, _| Ok(()),
        || Err(TiffError::Io(String::from("lenfail"))),
    ));
    assert!(len_inner_err.len().is_err());

    let mut faulty = FaultyIo::new(MemIo::from_vec(b"abcdefghij".to_vec()))
        .with_mapped_slice_enabled(true)
        .with_truncate_op_fault(FaultTrigger::AtOp(0))
        .with_flush_op_fault(FaultTrigger::AtOp(0))
        .with_len_op_fault(FaultTrigger::AtOp(0));
    assert_eq!(faulty.mapped_slice(0, 2), Some(b"ab".as_slice()));
    assert!(faulty.len().is_err());
    assert!(faulty.truncate(5).is_err());
    assert!(faulty.flush().is_err());
    assert_eq!(faulty.len().unwrap(), 10);
    faulty.truncate(5).unwrap();
    faulty.flush().unwrap();
    faulty.reset_stats();
    assert_eq!(faulty.stats(), FaultyStats::default());
    assert_eq!(faulty.inner().len().unwrap(), 5);

    let mut ro_f = FaultyIo::new(faulty.into_inner()).with_read_only(true);
    assert_eq!(ro_f.write_at(0, b"x"), Err(TiffError::ReadOnly));
    assert_eq!(ro_f.truncate(1), Err(TiffError::ReadOnly));

    let f_eof = FaultyIo::new(MemIo::from_vec(b"01234567".to_vec()))
        .with_eof_at(4)
        .with_read_byte_fault(2);
    assert_eq!(f_eof.len().unwrap(), 4);
    assert!(f_eof.mapped_slice(0, 2).is_none());
    assert!(f_eof.read_at(0, &mut out).is_err());

    let mut f_wb = FaultyIo::new(MemIo::new()).with_write_byte_fault(2);
    assert!(f_wb.write_at(0, b"abcd").is_err());

    // Wave R1: view_or_read checks stream length before allocating/resizing scratch
    let small_io = MemIo::from_vec(vec![1, 2, 3, 4]);
    let mut scratch = Vec::new();
    assert!(matches!(
        view_or_read(&small_io, 2, 100, &mut scratch),
        Err(TiffError::OutOfBounds(_))
    ));
    assert_eq!(scratch.capacity(), 0);
    assert!(matches!(
        view_or_read(&small_io, u64::MAX, 4, &mut scratch),
        Err(TiffError::Overflow(_))
    ));
    assert_eq!(scratch.capacity(), 0);

    // Wave 3A: Safe FileIo never exposes mmap zero-copy slices (`None`); buffered read-ahead still works cleanly.
    let path = std::env::temp_dir().join(format!(
        "libtiff_core_fileio_cache_{}_{}.bin",
        std::process::id(),
        line!()
    ));
    std::fs::write(&path, b"0123456789abcdef").unwrap();
    let mut ro = FileIo::open(&path).unwrap();
    let mut one = [0u8; 2];
    ro.read_at(0, &mut one).unwrap();
    assert_eq!(&one, b"01");
    assert!(ro.mapped_slice(4, 4).is_none());
    ro.read_at(4, &mut one).unwrap();
    assert_eq!(&one, b"45");
    assert!(
        ro.read_at(100, &mut one)
            .unwrap_err()
            .to_string()
            .contains("unexpected EOF")
    );
    ro.set_mmap_enabled(false);
    assert!(ro.mapped_slice(4, 4).is_none());
    ro.read_at(12, &mut one).unwrap();
    assert_eq!(&one, b"cd");
    let _ = std::fs::remove_file(&path);
}

#[test]
#[allow(unsafe_code)]
fn file_io_from_read_only_mmap_reads_slices_fallback_and_into_file() {
    let path = std::env::temp_dir().join(format!(
        "libtiff_io_unit_rommap_{}_{:?}.bin",
        std::process::id(),
        std::thread::current().id()
    ));
    let payload = b"0123456789ABCDEF";
    std::fs::write(&path, payload).unwrap();

    {
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: Test owns the read-only file and does not modify or truncate it while mapped.
        let mmap = unsafe { tiff_simd::mmap::ReadOnlyMmap::from_file(&file, payload.len() as u64) }
            .expect("ReadOnlyMmap::from_file should succeed");
        let mut mio = FileIo::from_read_only_mmap(file, mmap);

        assert!(mio.is_read_only());
        assert_eq!(mio.len().unwrap(), payload.len() as u64);
        assert_eq!(mio.write_at(0, b"X"), Err(TiffError::ReadOnly));
        assert_eq!(mio.truncate(1), Err(TiffError::ReadOnly));
        assert_eq!(mio.append_aligned(b"X"), Err(TiffError::ReadOnly));
        mio.flush().unwrap();

        let tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        }));
        mio.set_alloc_tracker(Arc::clone(&tracker));
        assert_eq!(tracker.used_bytes(), 0);

        // mapped_slice: valid, zero-length at EOF, OOB, and overflow.
        assert_eq!(mio.mapped_slice(0, 4), Some(b"0123".as_slice()));
        assert_eq!(mio.mapped_slice(12, 4), Some(b"CDEF".as_slice()));
        assert_eq!(mio.mapped_slice(16, 0), Some(b"".as_slice()));
        assert_eq!(mio.mapped_slice(14, 4), None);
        assert_eq!(mio.mapped_slice(17, 0), None);
        assert_eq!(mio.mapped_slice(u64::MAX, 2), None);

        // view_or_read uses zero-copy mapped_slice without growing scratch.
        let mut scratch = Vec::new();
        assert_eq!(view_or_read(&mio, 4, 4, &mut scratch).unwrap(), b"4567");
        assert!(scratch.is_empty());

        // read_at: empty, normal, EOF, and offset overflow.
        mio.read_at(0, &mut []).unwrap();
        let mut buf4 = [0u8; 4];
        mio.read_at(8, &mut buf4).unwrap();
        assert_eq!(&buf4, b"89AB");
        assert!(
            mio.read_at(14, &mut buf4)
                .unwrap_err()
                .to_string()
                .contains("unexpected EOF")
        );
        assert_eq!(
            mio.read_at(u64::MAX, &mut buf4).unwrap_err(),
            TiffError::Overflow("FileIo read end")
        );

        // set_mmap_enabled(false) drops the mapping and falls back cleanly to pread.
        mio.set_mmap_enabled(false);
        assert_eq!(mio.mapped_slice(0, 4), None);
        mio.read_at(2, &mut buf4).unwrap();
        assert_eq!(&buf4, b"2345");
        assert!(
            mio.read_at(14, &mut buf4)
                .unwrap_err()
                .to_string()
                .contains("unexpected EOF")
        );
        // Re-enabling keeps mapped_slice == None (never unsafely remaps) and uses ReadWindow.
        mio.set_mmap_enabled(true);
        assert_eq!(mio.mapped_slice(0, 4), None);
        mio.read_at(12, &mut buf4).unwrap();
        assert_eq!(&buf4, b"CDEF");
    }

    // into_file drops mapping and returns a valid File handle.
    {
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: Test owns the read-only file and does not modify or truncate it while mapped.
        let mmap = unsafe { tiff_simd::mmap::ReadOnlyMmap::from_file(&file, payload.len() as u64) }
            .expect("ReadOnlyMmap::from_file should succeed");
        let mio = FileIo::from_read_only_mmap(file, mmap);
        assert_eq!(mio.mapped_slice(0, 4), Some(b"0123".as_slice()));
        let mut raw = mio.into_file();
        let mut all = Vec::new();
        raw.seek(SeekFrom::Start(0)).unwrap();
        raw.read_to_end(&mut all).unwrap();
        assert_eq!(&all, payload);
    }

    std::fs::remove_file(&path).unwrap();
}
