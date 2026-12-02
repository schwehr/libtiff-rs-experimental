// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit, edge-case, COG deferred strile, and cycle/bomb defense tests for `tiff-ifd`.

#![forbid(unsafe_code)]

use libtiff_core::common::{
    ByteOrder, HeaderKind, OpenOptions, Result, TiffDataType, TiffError, TiffIo,
};
use libtiff_core::ifd::{
    ContainerFormat, DuplicateTagPolicy, EntryWriteRecord, Ifd, IfdFile, IfdNodeSpec,
    IfdReadOptions, MemIo, StrileKind, TagValue, WrittenIfd, align_even,
    patch_strile_arrays_in_place, read_ifd_at, read_ifd_link_info, read_ifd_tree, scan_ifd_chain,
    tag, try_update_ifd_in_place, write_ifd_at, write_ifd_tree,
};
use libtiff_core::io::{CustomIo, FaultyIo, FileIo};
use libtiff_core::strile::StrileLayout;
use libtiff_core::tag_sync::{
    RasterOpenMode, ensure_deferred_striles_loaded, ensure_ifd_strile_arrays,
    load_ifd_file_into_state, load_ifd_file_into_state_opts, read_strile_entry_or_deferred,
    sync_state_to_ifd_file,
};
use libtiff_core::tags::{FieldDomain, FieldRegistry, TagStore, TagValue as TagsValue};

struct FailIo {
    inner: MemIo,
    fail_reads: bool,
    fail_writes: bool,
    fail_len: bool,
}

impl FailIo {
    fn new(inner: MemIo) -> Self {
        Self {
            inner,
            fail_reads: false,
            fail_writes: false,
            fail_len: false,
        }
    }
}

impl TiffIo for FailIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if self.fail_reads {
            return Err(TiffError::Io("injected read failure".into()));
        }
        self.inner.read_at(offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        if self.fail_writes {
            return Err(TiffError::Io("injected write failure".into()));
        }
        self.inner.write_at(offset, buf)
    }

    fn len(&self) -> Result<u64> {
        if self.fail_len {
            return Err(TiffError::Io("injected len failure".into()));
        }
        self.inner.len()
    }

    fn truncate(&mut self, len: u64) -> Result<()> {
        self.inner.truncate(len)
    }

    fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }
}

#[test]
fn headers_and_format_variants_round_trip_and_reject_corrupt() {
    let formats = [
        ContainerFormat::classic_le(),
        ContainerFormat::classic_be(),
        ContainerFormat::bigtiff_le(),
        ContainerFormat::bigtiff_be(),
        ContainerFormat {
            byte_order: ByteOrder::Little,
            kind: HeaderKind::Mdi,
        },
        ContainerFormat {
            byte_order: ByteOrder::Big,
            kind: HeaderKind::Mdi,
        },
    ];
    for fmt in formats {
        let mut io = MemIo::new();
        fmt.write_header(&mut io, 42).unwrap();
        let (parsed_fmt, first) = ContainerFormat::read_header(&io).unwrap();
        assert_eq!(parsed_fmt, fmt);
        assert_eq!(first, 42);
        assert_eq!(
            parsed_fmt.first_ifd_pointer_offset(),
            if fmt.is_bigtiff() { 8 } else { 4 }
        );
    }

    // Overflow when writing Classic header or pointer with > u32 offset
    let mut overflow_io = MemIo::new();
    assert!(matches!(
        ContainerFormat::classic_le().write_header(&mut overflow_io, u64::from(u32::MAX) + 1),
        Err(TiffError::Overflow(_))
    ));
    assert!(matches!(
        ContainerFormat::classic_le().write_pointer_at(
            &mut overflow_io,
            4,
            u64::from(u32::MAX) + 1
        ),
        Err(TiffError::Overflow(_))
    ));

    // Short stream, invalid magic, unsupported version, truncated BigTIFF, bad offsetsize/reserved
    assert!(matches!(
        ContainerFormat::read_header(&MemIo::read_only(vec![b'I', b'I', 42])),
        Err(TiffError::InvalidHeader(_))
    ));
    assert!(matches!(
        ContainerFormat::read_header(&MemIo::read_only(vec![b'X', b'Y', 0, 42, 0, 0, 0, 0])),
        Err(TiffError::InvalidMagic(_))
    ));
    assert!(matches!(
        ContainerFormat::read_header(&MemIo::read_only(vec![b'I', b'I', 44, 0, 0, 0, 0, 0])),
        Err(TiffError::UnsupportedVersion(44))
    ));
    assert!(matches!(
        ContainerFormat::read_header(&MemIo::read_only(vec![b'I', b'I', 43, 0, 8, 0, 0, 0])),
        Err(TiffError::InvalidHeader(_))
    ));
    assert!(matches!(
        ContainerFormat::read_header(&MemIo::read_only(vec![
            b'I', b'I', 43, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ])),
        Err(TiffError::InvalidHeader(_))
    ));
    assert!(matches!(
        ContainerFormat::read_header(&MemIo::read_only(vec![
            b'I', b'I', 43, 0, 8, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ])),
        Err(TiffError::InvalidHeader(_))
    ));

    // read_offset_bytes mismatch
    assert!(matches!(
        ContainerFormat::bigtiff_le().read_offset_bytes(&[0; 4]),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        ContainerFormat::classic_le().read_offset_bytes(&[0; 8]),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(align_even(u64::MAX), Err(TiffError::Overflow(_))));
}

#[test]
fn all_data_types_endianness_and_ascii_multi_strings_round_trip() {
    let mut big_ifd = Ifd::new();
    big_ifd.set(100, TagValue::Byte(vec![1, 2, 3, 4, 5, 6, 7, 8, 9]));
    big_ifd.set(101, TagValue::ascii("hello").unwrap());
    big_ifd.set(
        102,
        TagValue::ascii_multi(&["Cyan", "Magenta", "Yellow", "Black"]).unwrap(),
    );
    big_ifd.set(103, TagValue::Short(vec![10, 20, 30, 40, 50]));
    big_ifd.set(104, TagValue::Long(vec![1_000_000, 2_000_000, 3_000_000]));
    big_ifd.set(105, TagValue::Rational(vec![(300, 1), (72, 1)]));
    big_ifd.set(106, TagValue::SByte(vec![-128, -1, 0, 127]));
    big_ifd.set(107, TagValue::Undefined(vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01]));
    big_ifd.set(108, TagValue::SShort(vec![-32768, 0, 32767]));
    big_ifd.set(109, TagValue::SLong(vec![-100_000, 0, 100_000]));
    big_ifd.set(110, TagValue::SRational(vec![(-1, 2), (3, -4)]));
    big_ifd.set(111, TagValue::Float(vec![1.25, -3.5]));
    big_ifd.set(112, TagValue::Double(vec![core::f64::consts::PI, -0.5]));
    big_ifd.set(113, TagValue::Ifd(vec![128, 256]));
    big_ifd.set(114, TagValue::Long8(vec![1u64 << 40, 2u64 << 40]));
    big_ifd.set(115, TagValue::SLong8(vec![-(1i64 << 40), 1i64 << 40]));
    big_ifd.set(116, TagValue::Ifd8(vec![4096, 8192]));
    big_ifd.set(117, TagValue::Ascii(Vec::new()));
    big_ifd.set(118, TagValue::Ascii(b"no_nul".to_vec()));

    for fmt in [ContainerFormat::bigtiff_le(), ContainerFormat::bigtiff_be()] {
        for use_mapped in [false, true] {
            let mut io = MemIo::new().with_mapped_slice(use_mapped);
            fmt.write_header(&mut io, 16).unwrap();
            let written = write_ifd_at(&mut io, fmt, 16, &big_ifd, 0).unwrap();
            assert_eq!(written.offset, 16);
            assert!(written.end_offset.is_multiple_of(2));

            let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());
            let parsed = read_ifd_at(&io, fmt, 16, &tracker, &IfdReadOptions::default()).unwrap();
            assert!(parsed.was_strictly_sorted);
            for (tag_id, orig_val) in big_ifd.iter() {
                let got = parsed.ifd.get(tag_id).expect("missing tag");
                if tag_id == 117 {
                    assert_eq!(got, &TagValue::Ascii(vec![0]));
                } else if tag_id == 118 {
                    assert_eq!(got, &TagValue::Ascii(b"no_nul\0".to_vec()));
                } else {
                    assert_eq!(got, orig_val, "mismatch at tag {tag_id}");
                }
            }
            assert_eq!(
                parsed
                    .ifd
                    .get(101)
                    .unwrap()
                    .as_ascii_str()
                    .unwrap()
                    .unwrap(),
                "hello"
            );
            assert_eq!(
                parsed
                    .ifd
                    .get(102)
                    .unwrap()
                    .as_ascii_strs()
                    .unwrap()
                    .unwrap(),
                vec!["Cyan", "Magenta", "Yellow", "Black"]
            );
            assert_eq!(
                parsed
                    .ifd
                    .get(117)
                    .unwrap()
                    .as_ascii_strs()
                    .unwrap()
                    .unwrap(),
                vec![""]
            );
        }
    }

    // ASCII edge & error cases
    assert!(TagValue::ascii("bad\0mid").is_err());
    assert!(
        TagValue::ascii_multi(&["a", "b"])
            .unwrap()
            .as_ascii_str()
            .unwrap()
            .is_err()
    );
    assert!(TagValue::Short(vec![1]).as_ascii_str().is_none());
    assert!(TagValue::Short(vec![1]).as_ascii_strs().is_none());
    let invalid_utf8 = TagValue::Ascii(vec![0xFF, 0xFE, 0]);
    assert!(invalid_utf8.as_ascii_str().unwrap().is_err());
    assert!(invalid_utf8.as_ascii_strs().unwrap().is_err());
    assert!(TagValue::Byte(vec![1]).as_ifd_offsets().is_none());
    assert!(TagValue::Byte(vec![1]).as_u64_vec().is_none());
    assert_eq!(TagValue::Short(vec![7, 8]).as_u64_vec(), Some(vec![7, 8]));
    assert!(matches!(
        TagValue::decode_bytes(TiffDataType::NoType, 0, &[], ByteOrder::Little, true),
        Err(TiffError::InvalidDataType(0))
    ));
    assert!(matches!(
        TagValue::decode_bytes(TiffDataType::Short, 1, &[1], ByteOrder::Little, true),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        TagValue::decode_bytes(TiffDataType::Ascii, 3, b"abc", ByteOrder::Little, false),
        Err(TiffError::CorruptIfd(_))
    ));

    // Reject BigTIFF-only types on Classic write & read
    let mut classic_bad = Ifd::new();
    classic_bad.set(500, TagValue::Long8(vec![1]));
    let mut io = MemIo::new();
    assert!(matches!(
        write_ifd_at(&mut io, ContainerFormat::classic_le(), 8, &classic_bad, 0),
        Err(TiffError::InvalidDataType(16))
    ));
}

#[test]
fn inline_vs_out_of_line_boundaries_and_word_alignment() {
    // Classic 4 vs 5 byte boundary
    let mut c_ifd = Ifd::new();
    c_ifd.set(1, TagValue::Byte(vec![1, 2, 3, 4])); // 4B -> inline
    c_ifd.set(2, TagValue::Byte(vec![1, 2, 3, 4, 5])); // 5B -> out-of-line + 1B pad
    c_ifd.set(3, TagValue::ascii("abc").unwrap()); // 4B ("abc\0") -> inline
    c_ifd.set(4, TagValue::ascii("abcd").unwrap()); // 5B ("abcd\0") -> out-of-line + 1B pad
    c_ifd.set(5, TagValue::Short(vec![])); // 0B -> inline

    let mut io = MemIo::new();
    let fmt_c = ContainerFormat::classic_be();
    fmt_c.write_header(&mut io, 8).unwrap();
    write_ifd_at(&mut io, fmt_c, 8, &c_ifd, 0).unwrap();
    let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());
    let parsed_c = read_ifd_at(&io, fmt_c, 8, &tracker, &IfdReadOptions::default()).unwrap();
    assert_eq!(parsed_c.raw_entries[0].value_offset, None);
    assert!(
        parsed_c.raw_entries[1]
            .value_offset
            .is_some_and(|o| o % 2 == 0)
    );
    assert_eq!(parsed_c.raw_entries[2].value_offset, None);
    assert!(
        parsed_c.raw_entries[3]
            .value_offset
            .is_some_and(|o| o % 2 == 0)
    );
    assert_eq!(parsed_c.raw_entries[4].value_offset, None);
    assert_eq!(parsed_c.ifd, c_ifd);

    // BigTIFF 8 vs 9 byte boundary
    let mut b_ifd = Ifd::new();
    b_ifd.set(1, TagValue::Byte(vec![1, 2, 3, 4, 5, 6, 7, 8])); // 8B -> inline
    b_ifd.set(2, TagValue::Byte(vec![1, 2, 3, 4, 5, 6, 7, 8, 9])); // 9B -> out-of-line
    b_ifd.set(3, TagValue::ascii("abcdefg").unwrap()); // 8B -> inline
    b_ifd.set(4, TagValue::ascii("abcdefgh").unwrap()); // 9B -> out-of-line
    b_ifd.set(5, TagValue::Long8(vec![0x0102_0304_0506_0708])); // 8B -> inline
    b_ifd.set(6, TagValue::Long8(vec![1, 2])); // 16B -> out-of-line

    let mut io_b = MemIo::new();
    let fmt_b = ContainerFormat::bigtiff_be();
    fmt_b.write_header(&mut io_b, 16).unwrap();
    write_ifd_at(&mut io_b, fmt_b, 16, &b_ifd, 0).unwrap();
    let parsed_b = read_ifd_at(&io_b, fmt_b, 16, &tracker, &IfdReadOptions::default()).unwrap();
    assert_eq!(parsed_b.raw_entries[0].value_offset, None);
    assert!(
        parsed_b.raw_entries[1]
            .value_offset
            .is_some_and(|o| o % 2 == 0)
    );
    assert_eq!(parsed_b.raw_entries[2].value_offset, None);
    assert!(
        parsed_b.raw_entries[3]
            .value_offset
            .is_some_and(|o| o % 2 == 0)
    );
    assert_eq!(parsed_b.raw_entries[4].value_offset, None);
    assert!(parsed_b.raw_entries[5].value_offset.is_some());
    assert_eq!(parsed_b.ifd, b_ifd);
}

#[test]
fn duplicate_tag_policies_unsorted_tags_and_odd_offset_rules() {
    // Hand-craft Classic LE TIFF with unsorted + duplicate tags: 300=10, 256=100, 256=200
    let mut raw = Vec::new();
    raw.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    raw.extend_from_slice(&3u16.to_le_bytes());
    // Tag 300, SHORT x 1 = 10
    raw.extend_from_slice(&300u16.to_le_bytes());
    raw.extend_from_slice(&3u16.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&[10, 0, 0, 0]);
    // Tag 256, LONG x 1 = 100
    raw.extend_from_slice(&256u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&100u32.to_le_bytes());
    // Duplicate Tag 256, LONG x 1 = 200
    raw.extend_from_slice(&256u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&200u32.to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());

    let io = MemIo::read_only(raw);
    let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());

    // Strict unsorted rejection
    let opts_sorted = IfdReadOptions {
        allow_unsorted_tags: false,
        ..IfdReadOptions::default()
    };
    assert!(matches!(
        read_ifd_at(
            &io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &opts_sorted
        ),
        Err(TiffError::CorruptIfd(_))
    ));

    // Duplicate Error
    let opts_err = IfdReadOptions::strict();
    assert!(matches!(
        read_ifd_at(&io, ContainerFormat::classic_le(), 8, &tracker, &opts_err),
        Err(TiffError::CorruptIfd(_))
    ));

    // KeepFirst
    let opts_first = IfdReadOptions {
        duplicate_policy: DuplicateTagPolicy::KeepFirst,
        ..IfdReadOptions::default()
    };
    let p_first =
        read_ifd_at(&io, ContainerFormat::classic_le(), 8, &tracker, &opts_first).unwrap();
    assert!(!p_first.was_strictly_sorted);
    assert_eq!(p_first.ifd.get(256), Some(&TagValue::Long(vec![100])));

    // KeepLast
    let opts_last = IfdReadOptions {
        duplicate_policy: DuplicateTagPolicy::KeepLast,
        ..IfdReadOptions::default()
    };
    let p_last = read_ifd_at(&io, ContainerFormat::classic_le(), 8, &tracker, &opts_last).unwrap();
    assert_eq!(p_last.ifd.get(256), Some(&TagValue::Long(vec![200])));

    // In-memory insert_with_policy
    let mut mem_ifd = Ifd::new();
    mem_ifd
        .insert_with_policy(256, TagValue::Long(vec![1]), DuplicateTagPolicy::Error)
        .unwrap();
    assert!(
        mem_ifd
            .insert_with_policy(256, TagValue::Long(vec![2]), DuplicateTagPolicy::Error)
            .is_err()
    );
    mem_ifd
        .insert_with_policy(256, TagValue::Long(vec![2]), DuplicateTagPolicy::KeepFirst)
        .unwrap();
    assert_eq!(mem_ifd.get(256), Some(&TagValue::Long(vec![1])));
    mem_ifd
        .insert_with_policy(256, TagValue::Long(vec![2]), DuplicateTagPolicy::KeepLast)
        .unwrap();
    assert_eq!(mem_ifd.get(256), Some(&TagValue::Long(vec![2])));

    // Odd IFD offset & odd out-of-line offset checks
    let mut odd_raw = vec![b'I', b'I', 42, 0, 9, 0, 0, 0, 0];
    odd_raw.extend_from_slice(&1u16.to_le_bytes()); // offset 9
    // Tag 270 ASCII len 5 at odd offset 27
    odd_raw.extend_from_slice(&270u16.to_le_bytes());
    odd_raw.extend_from_slice(&2u16.to_le_bytes());
    odd_raw.extend_from_slice(&5u32.to_le_bytes());
    odd_raw.extend_from_slice(&27u32.to_le_bytes());
    odd_raw.extend_from_slice(&0u32.to_le_bytes());
    odd_raw.extend_from_slice(b"ABCDX"); // unterminated ASCII at offset 27

    let odd_io = MemIo::read_only(odd_raw);
    assert!(matches!(
        read_ifd_at(
            &odd_io,
            ContainerFormat::classic_le(),
            9,
            &tracker,
            &IfdReadOptions {
                allow_odd_offsets: false,
                ..IfdReadOptions::default()
            }
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        read_ifd_at(
            &odd_io,
            ContainerFormat::classic_le(),
            9,
            &tracker,
            &IfdReadOptions {
                allow_unterminated_ascii: false,
                ..IfdReadOptions::default()
            }
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    let odd_ok = read_ifd_at(
        &odd_io,
        ContainerFormat::classic_le(),
        9,
        &tracker,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(
        odd_ok
            .ifd
            .get(270)
            .unwrap()
            .as_ascii_str()
            .unwrap()
            .unwrap(),
        "ABCDX"
    );

    // Odd out-of-line value offset on an even IFD offset
    let mut odd_val = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    odd_val.extend_from_slice(&1u16.to_le_bytes());
    odd_val.extend_from_slice(&270u16.to_le_bytes());
    odd_val.extend_from_slice(&2u16.to_le_bytes());
    odd_val.extend_from_slice(&5u32.to_le_bytes());
    odd_val.extend_from_slice(&27u32.to_le_bytes());
    odd_val.extend_from_slice(&0u32.to_le_bytes());
    odd_val.extend_from_slice(b"\0ABCD\0");
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(odd_val),
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions {
                allow_odd_offsets: false,
                ..IfdReadOptions::default()
            }
        ),
        Err(TiffError::CorruptIfd(_))
    ));
}

#[test]
fn cycle_detection_and_allocation_bomb_defense() {
    let opts = OpenOptions {
        max_single_mem_alloc: Some(1024),
        max_cumulated_mem_alloc: Some(1500),
        ..OpenOptions::default()
    };
    let tracker = libtiff_core::common::AllocTracker::new(&opts);

    // 1. Main chain 2-cycle: IFD 0 (off 8) -> IFD 1 (off 26) -> IFD 0 (off 8)
    let mut cyc = Vec::new();
    cyc.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    // IFD 0 at 8 (1 entry -> 2 + 12 + 4 = 18 bytes -> ends at 26)
    cyc.extend_from_slice(&1u16.to_le_bytes());
    cyc.extend_from_slice(&256u16.to_le_bytes());
    cyc.extend_from_slice(&4u16.to_le_bytes());
    cyc.extend_from_slice(&1u32.to_le_bytes());
    cyc.extend_from_slice(&10u32.to_le_bytes());
    cyc.extend_from_slice(&26u32.to_le_bytes());
    // IFD 1 at 26 -> points back to 8
    cyc.extend_from_slice(&1u16.to_le_bytes());
    cyc.extend_from_slice(&256u16.to_le_bytes());
    cyc.extend_from_slice(&4u16.to_le_bytes());
    cyc.extend_from_slice(&1u32.to_le_bytes());
    cyc.extend_from_slice(&20u32.to_le_bytes());
    cyc.extend_from_slice(&8u32.to_le_bytes());

    let cyc_io = MemIo::read_only(cyc);
    assert_eq!(
        scan_ifd_chain(
            &cyc_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CycleDetected(8))
    );
    assert_eq!(
        read_ifd_tree(
            &cyc_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CycleDetected(8))
    );

    // 2. SubIFD -> Main cycle & DAG duplicate bomb
    let mut sub_cyc = Vec::new();
    sub_cyc.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    // IFD 0 at 8: SubIFDs = [26]
    sub_cyc.extend_from_slice(&1u16.to_le_bytes());
    sub_cyc.extend_from_slice(&tag::SUB_IFDS.to_le_bytes());
    sub_cyc.extend_from_slice(&13u16.to_le_bytes());
    sub_cyc.extend_from_slice(&1u32.to_le_bytes());
    sub_cyc.extend_from_slice(&26u32.to_le_bytes());
    sub_cyc.extend_from_slice(&0u32.to_le_bytes());
    // SubIFD at 26: EXIFIFD = 8 (points back to IFD 0!)
    sub_cyc.extend_from_slice(&1u16.to_le_bytes());
    sub_cyc.extend_from_slice(&tag::EXIF_IFD.to_le_bytes());
    sub_cyc.extend_from_slice(&13u16.to_le_bytes());
    sub_cyc.extend_from_slice(&1u32.to_le_bytes());
    sub_cyc.extend_from_slice(&8u32.to_le_bytes());
    sub_cyc.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        read_ifd_tree(
            &MemIo::read_only(sub_cyc),
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CycleDetected(8))
    );

    // 3. SubIFD next_ifd cycle via IfdFile::next_directory()
    let mut sub_next_cyc = Vec::new();
    sub_next_cyc.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    // Main IFD at 8: SubIFDs = [26]
    sub_next_cyc.extend_from_slice(&1u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&tag::SUB_IFDS.to_le_bytes());
    sub_next_cyc.extend_from_slice(&13u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&1u32.to_le_bytes());
    sub_next_cyc.extend_from_slice(&26u32.to_le_bytes());
    sub_next_cyc.extend_from_slice(&0u32.to_le_bytes());
    // Sub 0 at 26 -> next_ifd = 44
    sub_next_cyc.extend_from_slice(&1u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&256u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&4u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&1u32.to_le_bytes());
    sub_next_cyc.extend_from_slice(&1u32.to_le_bytes());
    sub_next_cyc.extend_from_slice(&44u32.to_le_bytes());
    // Sub 1 at 44 -> next_ifd = 26 (cycle!)
    sub_next_cyc.extend_from_slice(&1u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&256u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&4u16.to_le_bytes());
    sub_next_cyc.extend_from_slice(&1u32.to_le_bytes());
    sub_next_cyc.extend_from_slice(&2u32.to_le_bytes());
    sub_next_cyc.extend_from_slice(&26u32.to_le_bytes());
    let mut f = IfdFile::open(
        MemIo::read_only(sub_next_cyc),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(f.read_sub_ifd(0).unwrap());
    assert!(f.next_directory().unwrap());
    assert_eq!(f.next_directory(), Err(TiffError::CycleDetected(26)));

    // 4. DAG duplicate offset bomb (SubIFDs = [26, 26])
    let mut dag = Vec::new();
    dag.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    dag.extend_from_slice(&1u16.to_le_bytes());
    dag.extend_from_slice(&tag::SUB_IFDS.to_le_bytes());
    dag.extend_from_slice(&13u16.to_le_bytes());
    dag.extend_from_slice(&2u32.to_le_bytes());
    dag.extend_from_slice(&26u32.to_le_bytes());
    dag.extend_from_slice(&0u32.to_le_bytes());
    // Out-of-line SubIFDs array at 26 -> [34, 34]
    dag.extend_from_slice(&34u32.to_le_bytes());
    dag.extend_from_slice(&34u32.to_le_bytes());
    // SubIFD at 34 (1 valid entry)
    dag.extend_from_slice(&1u16.to_le_bytes());
    dag.extend_from_slice(&256u16.to_le_bytes());
    dag.extend_from_slice(&4u16.to_le_bytes());
    dag.extend_from_slice(&1u32.to_le_bytes());
    dag.extend_from_slice(&16u32.to_le_bytes());
    dag.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        read_ifd_tree(
            &MemIo::read_only(dag),
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CycleDetected(34))
    );

    // 5. Malicious entry_count bombs (BigTIFF u64::MAX overflow + truncated + AllocTracker limit)
    let mut bomb_trunc = vec![b'I', b'I', 43, 0, 8, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0];
    bomb_trunc.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(bomb_trunc.clone()),
            ContainerFormat::bigtiff_le(),
            16,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    let mut bomb1 = bomb_trunc;
    bomb1.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(bomb1),
            ContainerFormat::bigtiff_le(),
            16,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::Overflow(_))
    ));

    // Real large BigTIFF file with 100 entries (> max_single_mem_alloc=1024 -> 100*20+8=2008 > 1024)
    let mut big_entries = vec![0u8; 16 + 8 + 100 * 20 + 8];
    big_entries[0..16].copy_from_slice(&[b'I', b'I', 43, 0, 8, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0]);
    big_entries[16..24].copy_from_slice(&100u64.to_le_bytes());
    assert!(matches!(
        read_ifd_link_info(
            &MemIo::read_only(big_entries.clone()),
            ContainerFormat::bigtiff_le(),
            16,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(big_entries),
            ContainerFormat::bigtiff_le(),
            16,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // Cumulative allocation bomb: 2 entries x 800B = 1600B > max_cumulated_mem_alloc = 1500B
    let mut cum_ifd = Ifd::new();
    cum_ifd.set(1, TagValue::Byte(vec![7u8; 800]));
    cum_ifd.set(2, TagValue::Byte(vec![9u8; 800]));
    let mut cum_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut cum_io, 8)
        .unwrap();
    write_ifd_at(&mut cum_io, ContainerFormat::classic_le(), 8, &cum_ifd, 0).unwrap();
    assert!(matches!(
        read_ifd_at(
            &cum_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // Depth limit & chain length limit & malformed offsets
    let mut depth_ifd = Ifd::new();
    depth_ifd.set(256, TagValue::Long(vec![1]));
    let spec = IfdNodeSpec {
        ifd: depth_ifd.clone(),
        sub_ifds: vec![IfdNodeSpec {
            ifd: depth_ifd,
            ..IfdNodeSpec::default()
        }],
        ..IfdNodeSpec::default()
    };
    let mut depth_io = MemIo::new();
    let offs = write_ifd_tree(&mut depth_io, ContainerFormat::classic_le(), &[spec]).unwrap();
    assert!(matches!(
        read_ifd_tree(
            &depth_io,
            ContainerFormat::classic_le(),
            offs[0],
            &libtiff_core::common::AllocTracker::new(&OpenOptions::default()),
            &IfdReadOptions {
                max_subifd_depth: 0,
                ..IfdReadOptions::default()
            }
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        read_ifd_tree(
            &depth_io,
            ContainerFormat::classic_le(),
            offs[0],
            &libtiff_core::common::AllocTracker::new(&OpenOptions::default()),
            &IfdReadOptions {
                max_ifd_chain_len: Some(0),
                ..IfdReadOptions::default()
            }
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        scan_ifd_chain(
            &depth_io,
            ContainerFormat::classic_le(),
            offs[0],
            &libtiff_core::common::AllocTracker::new(&OpenOptions::default()),
            &IfdReadOptions {
                max_ifd_chain_len: Some(0),
                ..IfdReadOptions::default()
            }
        ),
        Err(TiffError::CorruptIfd(_))
    ));

    // Corrupt offsets (inside header, truncated IFD, bad type, BigTIFF type in classic, bad next_ifd, bad value offset)
    let unlimited = libtiff_core::common::AllocTracker::new(&OpenOptions::default());
    assert!(matches!(
        read_ifd_at(
            &depth_io,
            ContainerFormat::classic_le(),
            4,
            &unlimited,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(vec![0u8; 10]),
            ContainerFormat::classic_le(),
            8,
            &unlimited,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    // IFD entry count exceeds file length
    let mut trunc_tbl = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    trunc_tbl.extend_from_slice(&5u16.to_le_bytes());
    trunc_tbl.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(trunc_tbl),
            ContainerFormat::classic_le(),
            8,
            &unlimited,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    // Invalid data type 99 & BigTIFF type 16 in Classic & value offset inside header & value past EOF & next_ifd inside header
    let make_single = |tag_id: u16, dt: u16, cnt: u32, val: u32, next: u32| {
        let mut b = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&tag_id.to_le_bytes());
        b.extend_from_slice(&dt.to_le_bytes());
        b.extend_from_slice(&cnt.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
        b.extend_from_slice(&next.to_le_bytes());
        MemIo::read_only(b)
    };
    let strict_opts = IfdReadOptions::strict();
    assert!(matches!(
        read_ifd_at(
            &make_single(256, 99, 1, 0, 0),
            ContainerFormat::classic_le(),
            8,
            &unlimited,
            &strict_opts
        ),
        Err(TiffError::InvalidDataType(99))
    ));
    assert!(matches!(
        read_ifd_at(
            &make_single(256, 16, 1, 0, 0),
            ContainerFormat::classic_le(),
            8,
            &unlimited,
            &strict_opts
        ),
        Err(TiffError::InvalidDataType(16))
    ));
    assert!(matches!(
        read_ifd_at(
            &make_single(270, 2, 10, 4, 0),
            ContainerFormat::classic_le(),
            8,
            &unlimited,
            &strict_opts
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        read_ifd_at(
            &make_single(270, 2, 10, 1000, 0),
            ContainerFormat::classic_le(),
            8,
            &unlimited,
            &strict_opts
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    assert!(matches!(
        read_ifd_at(
            &make_single(256, 4, 1, 1, 4),
            ContainerFormat::classic_le(),
            8,
            &unlimited,
            &strict_opts
        ),
        Err(TiffError::CorruptIfd(_))
    ));
    // Element byte count overflow in BigTIFF
    let mut elem_ovf = vec![b'I', b'I', 43, 0, 8, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0];
    elem_ovf.extend_from_slice(&1u64.to_le_bytes());
    elem_ovf.extend_from_slice(&256u16.to_le_bytes());
    elem_ovf.extend_from_slice(&12u16.to_le_bytes()); // DOUBLE (8B)
    elem_ovf.extend_from_slice(&(u64::MAX / 4).to_le_bytes());
    elem_ovf.extend_from_slice(&0u64.to_le_bytes());
    elem_ovf.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(elem_ovf),
            ContainerFormat::bigtiff_le(),
            16,
            &unlimited,
            &strict_opts
        ),
        Err(TiffError::Overflow(_))
    ));
}

#[test]
fn directory_lifecycle_checkpoint_rewrite_unlink_custom_and_subifd_tree() {
    let mut file = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    assert_eq!(file.format(), ContainerFormat::classic_le());
    assert_eq!(file.current_directory(), None);
    assert_eq!(file.current_dir_offset(), 0);
    assert!(file.last_directory());
    assert_eq!(file.number_of_directories().unwrap(), 0);
    assert!(!file.set_directory(0).unwrap());
    assert!(!file.next_directory().unwrap());

    // Write 3 pages using checkpoint + write_directory
    for page in 0..3u32 {
        file.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![100 + page]))
            .unwrap();
        file.set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii("short").unwrap())
            .unwrap();
        let cp1 = file.checkpoint_directory().unwrap();
        assert_eq!(file.current_directory(), Some(page));
        assert_eq!(file.current_dir_offset(), cp1);
        // Same-size update hits in-place path!
        file.set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii("shor2").unwrap())
            .unwrap();
        let cp2 = file.checkpoint_directory().unwrap();
        assert_eq!(cp2, cp1);
        // Adding a new tag triggers relocation on checkpoint
        file.set_tag(tag::SOFTWARE, TagValue::ascii("tiff-ifd-test").unwrap())
            .unwrap();
        let cp3 = file.checkpoint_directory().unwrap();
        assert!(cp3 > cp2);
        let _ = file.write_directory().unwrap();
    }
    assert_eq!(file.number_of_directories().unwrap(), 3);

    // Navigate via set_directory & next_directory
    assert!(file.set_directory(0).unwrap());
    assert!(!file.last_directory());
    assert_eq!(
        file.current_ifd().unwrap().get(tag::IMAGE_WIDTH),
        Some(&TagValue::Long(vec![100]))
    );
    assert!(file.next_directory().unwrap());
    assert_eq!(file.current_directory(), Some(1));
    assert!(file.next_directory().unwrap());
    assert_eq!(file.current_directory(), Some(2));
    assert!(file.last_directory());
    assert!(!file.next_directory().unwrap());

    // Rewrite dir 0 and dir 1
    assert!(file.set_directory(0).unwrap());
    let old0 = file.current_dir_offset();
    file.set_tag(
        tag::IMAGE_DESCRIPTION,
        TagValue::ascii("rewritten_dir_zero").unwrap(),
    )
    .unwrap();
    let new0 = file.rewrite_directory().unwrap();
    assert!(new0 > old0);

    // Unlink middle (1), verify [0, 2] remain and current shifts properly
    assert!(file.set_directory(2).unwrap());
    file.unlink_directory(1).unwrap();
    assert_eq!(file.current_directory(), Some(1));
    assert_eq!(file.number_of_directories().unwrap(), 2);

    // Unlink 1-based error on 0, valid on 1 (removes dir 0)
    assert!(matches!(
        file.unlink_directory_one_based(0),
        Err(TiffError::InvalidParameter(_))
    ));
    file.unlink_directory_one_based(1).unwrap();
    assert_eq!(file.number_of_directories().unwrap(), 1);
    assert!(file.set_directory(0).unwrap());
    assert_eq!(
        file.current_ifd().unwrap().get(tag::IMAGE_WIDTH),
        Some(&TagValue::Long(vec![102]))
    );
    // Remove tag & unlink last remaining directory -> empty file
    assert!(file.remove_tag(tag::SOFTWARE).unwrap().is_some());
    assert!(file.remove_tag(tag::SOFTWARE).unwrap().is_none());
    file.unlink_directory(0).unwrap();
    assert_eq!(file.number_of_directories().unwrap(), 0);
    assert!(file.unlink_directory(0).is_err());

    // Custom directories: EXIF, GPS, Interop, SubIFD
    file.create_custom_directory().unwrap();
    file.set_tag(36864, TagValue::Undefined(b"0231".to_vec()))
        .unwrap();
    let _ = file.checkpoint_directory().unwrap();
    file.set_tag(36864, TagValue::Undefined(b"0232".to_vec()))
        .unwrap();
    let exif_off = file.write_custom_directory().unwrap();

    file.create_custom_directory().unwrap();
    file.set_tag(0, TagValue::Byte(vec![2, 3, 0, 0])).unwrap();
    let gps_off = file.write_custom_directory().unwrap();

    file.create_custom_directory().unwrap();
    file.set_tag(1, TagValue::ascii("R98").unwrap()).unwrap();
    let interop_off = file.write_custom_directory().unwrap();

    file.create_custom_directory().unwrap();
    file.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![16]))
        .unwrap();
    let sub_off = file.write_custom_directory().unwrap();

    file.create_directory().unwrap();
    file.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![64]))
        .unwrap();
    file.set_tag(
        tag::SUB_IFDS,
        TagValue::Ifd(vec![u32::try_from(sub_off).unwrap()]),
    )
    .unwrap();
    file.set_tag(
        tag::EXIF_IFD,
        TagValue::Ifd(vec![u32::try_from(exif_off).unwrap()]),
    )
    .unwrap();
    file.set_tag(
        tag::GPS_IFD,
        TagValue::Ifd(vec![u32::try_from(gps_off).unwrap()]),
    )
    .unwrap();
    file.set_tag(
        tag::INTEROPERABILITY_IFD,
        TagValue::Ifd(vec![u32::try_from(interop_off).unwrap()]),
    )
    .unwrap();
    let _ = file.write_directory().unwrap();
    file.flush().unwrap();

    // Verify full tree & SubIFD navigation
    let tree = file.read_full_tree().unwrap();
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].sub_ifds.len(), 1);
    assert!(tree[0].exif_ifd.is_some());
    assert!(tree[0].gps_ifd.is_some());
    assert!(tree[0].interop_ifd.is_some());

    assert!(file.set_directory(0).unwrap());
    assert!(file.read_exif_directory().unwrap());
    assert_eq!(file.current_directory(), None);
    assert!(file.set_directory(0).unwrap());
    assert!(file.read_gps_directory().unwrap());
    assert!(file.set_directory(0).unwrap());
    assert!(file.read_interoperability_directory().unwrap());
    assert!(file.set_directory(0).unwrap());
    assert!(file.read_sub_ifd(0).unwrap());
    assert!(!file.next_directory().unwrap());
    assert!(file.set_directory(0).unwrap());
    assert!(!file.read_sub_ifd(5).unwrap());

    // Header-only open + next_directory loading dir 0
    let bytes = file.into_io().into_vec();
    let mut ro = IfdFile::open_header_only(
        MemIo::read_only(bytes),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(ro.next_directory().unwrap());
    assert_eq!(ro.current_directory(), Some(0));
    assert!(matches!(ro.create_directory(), Err(TiffError::ReadOnly)));
    assert_eq!(ro.tracker().used_bytes(), 0);
    assert!(!ro.io().as_slice().is_empty());

    // Empty write_ifd_tree
    let mut empty_tree_io = MemIo::new();
    assert!(
        write_ifd_tree(&mut empty_tree_io, ContainerFormat::bigtiff_le(), &[])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn cog_deferred_strile_writing_classic_and_bigtiff_strips_and_tiles() {
    for fmt in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_be()] {
        let mut file = IfdFile::create(MemIo::new(), fmt, &OpenOptions::default()).unwrap();

        // Page 0: 4 strips (out-of-line in both Classic 16B and BigTIFF 32B)
        file.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![8]))
            .unwrap();
        file.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![4]))
            .unwrap();
        file.defer_strile_array_writing(StrileKind::Strips, 4)
            .unwrap();
        let dir0_off = file.write_directory().unwrap();

        // Page 1: 1 tile (inline in both Classic 4B and BigTIFF 8B)
        file.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![4]))
            .unwrap();
        file.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![4]))
            .unwrap();
        file.defer_strile_array_writing(StrileKind::Tiles, 1)
            .unwrap();
        let dir1_off = file.write_directory().unwrap();

        // Now populate strip/tile payloads AFTER all IFDs
        file.set_directory(0).unwrap();
        for s in 0..4usize {
            let payload = vec![0xA0 + u8::try_from(s).unwrap(); 8];
            let off = file.write_strile_payload(s, &payload).unwrap();
            assert!(off >= dir1_off);
            assert_eq!(file.strile_offset(s).unwrap(), off);
            assert_eq!(file.strile_byte_count(s).unwrap(), 8);
        }
        assert_eq!(
            file.force_strile_array_writing().unwrap(),
            StrileKind::Strips
        );
        assert_eq!(file.current_dir_offset(), dir0_off);

        file.set_directory(1).unwrap();
        let tile_off = file.write_strile_payload(0, &[0x55; 16]).unwrap();
        assert_eq!(
            file.force_strile_array_writing().unwrap(),
            StrileKind::Tiles
        );
        assert_eq!(file.current_dir_offset(), dir1_off);

        // Reopen and verify IFDs did not move and strile values match
        let raw = file.into_io().into_vec();
        let mut ro = IfdFile::open(
            MemIo::read_only(raw),
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(ro.current_dir_offset(), dir0_off);
        for s in 0..4usize {
            assert!(ro.strile_offset(s).unwrap() > dir1_off);
            assert_eq!(ro.strile_byte_count(s).unwrap(), 8);
        }
        assert!(ro.set_directory(1).unwrap());
        assert_eq!(ro.current_dir_offset(), dir1_off);
        assert_eq!(ro.strile_offset(0).unwrap(), tile_off);
        assert_eq!(ro.strile_byte_count(0).unwrap(), 16);
    }

    // Error branches for striles & tree/file edge cases
    let mut err_file = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    assert!(
        err_file
            .defer_strile_array_writing(StrileKind::Strips, 0)
            .is_err()
    );
    assert!(err_file.force_strile_array_writing().is_err()); // not written yet
    assert!(err_file.set_strile_entry(0, 100, 10).is_err()); // no strile tags
    err_file
        .defer_strile_array_writing(StrileKind::Strips, 1)
        .unwrap();
    err_file
        .defer_strile_array_writing(StrileKind::Tiles, 1)
        .unwrap(); // switches & removes old
    assert!(err_file.set_strile_entry(1, 100, 10).is_err()); // OOB
    let _ = err_file.checkpoint_directory().unwrap();
    assert!(
        err_file
            .defer_strile_array_writing(StrileKind::Strips, 1)
            .is_err()
    ); // already on disk
    err_file
        .set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii("changed").unwrap())
        .unwrap();
    assert!(err_file.force_strile_array_writing().is_err()); // non_strile_dirty!
    assert!(err_file.write_custom_directory().is_err()); // not Custom slot

    // try_update_ifd_in_place error branches
    let mut mem = MemIo::new();
    let mut base = Ifd::new();
    base.set(256, TagValue::Long(vec![10]));
    base.set(270, TagValue::ascii("hello").unwrap());
    let written = write_ifd_at(&mut mem, ContainerFormat::classic_le(), 8, &base, 0).unwrap();
    let mut diff_len = Ifd::new();
    diff_len.set(256, TagValue::Long(vec![10]));
    assert!(
        !try_update_ifd_in_place(
            &mut mem,
            ContainerFormat::classic_le(),
            &written,
            &diff_len,
            0
        )
        .unwrap()
    );
    let mut diff_tag = Ifd::new();
    diff_tag.set(257, TagValue::Long(vec![10]));
    diff_tag.set(270, TagValue::ascii("hello").unwrap());
    assert!(
        !try_update_ifd_in_place(
            &mut mem,
            ContainerFormat::classic_le(),
            &written,
            &diff_tag,
            0
        )
        .unwrap()
    );
    let mut grew = base.clone();
    grew.set(270, TagValue::ascii("way_longer_string").unwrap());
    assert!(
        !try_update_ifd_in_place(&mut mem, ContainerFormat::classic_le(), &written, &grew, 0)
            .unwrap()
    );

    // Inject I/O failures
    let mut fio = FailIo::new(MemIo::new());
    fio.fail_len = true;
    assert!(ContainerFormat::read_header(&fio).is_err());
    fio.fail_len = false;
    fio.fail_writes = true;
    assert!(
        ContainerFormat::classic_le()
            .write_header(&mut fio, 0)
            .is_err()
    );
}

#[test]
fn extra_error_branches_coverage() {
    // SubIFD / pointer tag malformed values & 0-offset children
    let mut bad_sub = Ifd::new();
    bad_sub.set(tag::SUB_IFDS, TagValue::ascii("bad").unwrap());
    assert!(bad_sub.sub_ifd_offsets().is_err());
    bad_sub.set(tag::EXIF_IFD, TagValue::Ifd(vec![10, 20]));
    assert!(bad_sub.exif_ifd_offset().is_err());

    // Zero offset in SubIFD / EXIFIFD inside read_ifd_tree
    let mut z_ifd = Ifd::new();
    z_ifd.set(tag::SUB_IFDS, TagValue::Ifd(vec![0]));
    let mut z_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut z_io, 8)
        .unwrap();
    write_ifd_at(&mut z_io, ContainerFormat::classic_le(), 8, &z_ifd, 0).unwrap();
    let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());
    assert!(
        read_ifd_tree(
            &z_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );

    let mut z_exif = Ifd::new();
    z_exif.set(tag::EXIF_IFD, TagValue::Ifd(vec![0]));
    let mut z_io2 = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut z_io2, 8)
        .unwrap();
    write_ifd_at(&mut z_io2, ContainerFormat::classic_le(), 8, &z_exif, 0).unwrap();
    assert!(
        read_ifd_tree(
            &z_io2,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );

    // Write tree with GPS + Interop + EXIF + SubIFDs in BigTIFF and verify missing pointer navigation returns false
    let mut leaf = Ifd::new();
    leaf.set(tag::IMAGE_WIDTH, TagValue::Long(vec![1]));
    let spec = IfdNodeSpec {
        ifd: leaf.clone(),
        sub_ifds: vec![IfdNodeSpec {
            ifd: leaf.clone(),
            ..IfdNodeSpec::default()
        }],
        exif_ifd: Some(Box::new(IfdNodeSpec {
            ifd: leaf.clone(),
            ..IfdNodeSpec::default()
        })),
        gps_ifd: Some(Box::new(IfdNodeSpec {
            ifd: leaf.clone(),
            ..IfdNodeSpec::default()
        })),
        interop_ifd: Some(Box::new(IfdNodeSpec {
            ifd: leaf,
            ..IfdNodeSpec::default()
        })),
    };
    let mut tree_io = MemIo::new();
    write_ifd_tree(&mut tree_io, ContainerFormat::bigtiff_le(), &[spec]).unwrap();
    let mut f = IfdFile::open(
        tree_io,
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    let tree = f.read_full_tree().unwrap();
    assert_eq!(tree.len(), 1);
    assert!(f.read_exif_directory().unwrap());
    assert!(!f.read_exif_directory().unwrap());
    assert!(!f.read_gps_directory().unwrap());
    assert!(!f.read_interoperability_directory().unwrap());
    assert!(f.strile_offset(0).is_err());
    assert!(f.strile_byte_count(0).is_err());

    // MemIo read-only, EOF & truncating coverage
    let mut ro = MemIo::read_only(vec![1, 2, 3]);
    assert_eq!(ro.truncate(1), Err(TiffError::ReadOnly));
    assert_eq!(ro.write_at(0, &[1]), Err(TiffError::ReadOnly));
    let mut eof_buf = [0u8; 4];
    assert!(matches!(ro.read_at(1, &mut eof_buf), Err(TiffError::Io(_))));
    assert!(Ifd::new().is_empty());
    let mut rw = MemIo::new();
    assert_eq!(rw.is_empty(), Ok(true));
    rw.write_at(0, &[1, 2, 3, 4]).unwrap();
    rw.truncate(2).unwrap();
    assert_eq!(rw.len(), Ok(2));
}

#[test]
fn remaining_writer_striles_reader_and_tree_edge_branches() {
    let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());

    // 1. Classic > u16::MAX entry count overflow in write_ifd_at
    let mut giant_ifd = Ifd::new();
    for t in 0..=u16::MAX {
        giant_ifd.set(t, TagValue::Byte(vec![1]));
    }
    let mut g_io = MemIo::new();
    assert!(matches!(
        write_ifd_at(&mut g_io, ContainerFormat::classic_le(), 8, &giant_ifd, 0),
        Err(TiffError::Overflow(_))
    ));

    // 2. BigTIFF checkpoint in-place update + relocation + write_ifd_tree with 2 root pages
    let mut bf = IfdFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    bf.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![64]))
        .unwrap();
    bf.set_tag(
        tag::IMAGE_DESCRIPTION,
        TagValue::ascii("big_init_str").unwrap(),
    )
    .unwrap();
    bf.set_tag(tag::STRIP_OFFSETS, TagValue::Long8(vec![0]))
        .unwrap();
    let cp1 = bf.checkpoint_directory().unwrap();
    bf.set_tag(
        tag::IMAGE_DESCRIPTION,
        TagValue::ascii("big_init_st2").unwrap(),
    )
    .unwrap();
    assert_eq!(bf.checkpoint_directory().unwrap(), cp1);
    let _ = bf.write_directory().unwrap();
    assert_eq!(bf.number_of_directories().unwrap(), 1);

    let mut page_a = Ifd::new();
    page_a.set(tag::IMAGE_WIDTH, TagValue::Long(vec![1]));
    let mut page_b = Ifd::new();
    page_b.set(tag::IMAGE_WIDTH, TagValue::Long(vec![2]));
    let mut multi_io = MemIo::new();
    let offs = write_ifd_tree(
        &mut multi_io,
        ContainerFormat::bigtiff_le(),
        &[
            IfdNodeSpec {
                ifd: page_a,
                ..IfdNodeSpec::default()
            },
            IfdNodeSpec {
                ifd: page_b,
                ..IfdNodeSpec::default()
            },
        ],
    )
    .unwrap();
    assert_eq!(offs.len(), 2);
    let multi_tree = read_ifd_tree(
        &multi_io,
        ContainerFormat::bigtiff_le(),
        offs[0],
        &tracker,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(multi_tree.len(), 2);

    // 3. Unmapped out-of-line Undefined + strict unterminated ASCII on inline & mapped_slice
    let mut u_ifd = Ifd::new();
    u_ifd.set(
        700,
        TagValue::Undefined(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    );
    let mut u_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut u_io, 8)
        .unwrap();
    write_ifd_at(&mut u_io, ContainerFormat::classic_le(), 8, &u_ifd, 0).unwrap();
    let p_u = read_ifd_at(
        &u_io,
        ContainerFormat::classic_le(),
        8,
        &tracker,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(
        p_u.ifd.get(700),
        Some(&TagValue::Undefined(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]))
    );

    // Inline unterminated ASCII ("ABCD" 4 bytes, no NUL)
    let mut in_raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    in_raw.extend_from_slice(&1u16.to_le_bytes());
    in_raw.extend_from_slice(&270u16.to_le_bytes());
    in_raw.extend_from_slice(&2u16.to_le_bytes());
    in_raw.extend_from_slice(&4u32.to_le_bytes());
    in_raw.extend_from_slice(b"ABCD");
    in_raw.extend_from_slice(&0u32.to_le_bytes());
    let strict_ascii = IfdReadOptions {
        allow_unterminated_ascii: false,
        ..IfdReadOptions::default()
    };
    assert!(
        read_ifd_at(
            &MemIo::read_only(in_raw),
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &strict_ascii
        )
        .is_err()
    );

    // Mapped-slice out-of-line unterminated ASCII (5 bytes, no NUL)
    let mut map_raw = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    map_raw.extend_from_slice(&1u16.to_le_bytes());
    map_raw.extend_from_slice(&270u16.to_le_bytes());
    map_raw.extend_from_slice(&2u16.to_le_bytes());
    map_raw.extend_from_slice(&5u32.to_le_bytes());
    map_raw.extend_from_slice(&26u32.to_le_bytes());
    map_raw.extend_from_slice(&0u32.to_le_bytes());
    map_raw.extend_from_slice(b"ABCDE");
    let map_io = MemIo::read_only(map_raw).with_mapped_slice(true);
    assert!(
        read_ifd_at(
            &map_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &strict_ascii
        )
        .is_err()
    );

    // 4. Open empty TIFF & exercise active_dir / active_dir_mut None error branches
    let mut empty_raw = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut empty_raw, 0)
        .unwrap();
    let mut empty_file = IfdFile::open(
        empty_raw,
        true,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(!empty_file.next_directory().unwrap());
    assert!(empty_file.set_tag(256, TagValue::Long(vec![1])).is_err());
    assert!(empty_file.remove_tag(256).is_err());
    assert!(empty_file.read_sub_ifd(0).is_err());
    assert!(empty_file.read_exif_directory().is_err());
    assert!(empty_file.write_directory().is_err());
    assert!(empty_file.write_custom_directory().is_err());
    assert!(
        empty_file
            .defer_strile_array_writing(StrileKind::Strips, 1)
            .is_err()
    );
    assert!(empty_file.set_strile_entry(0, 10, 10).is_err());
    assert!(empty_file.force_strile_array_writing().is_err());
    assert!(empty_file.strile_offset(0).is_err());

    // 5. patch_strile_arrays_in_place error & Short branches
    let mut patch_io = MemIo::new();
    let no_strile = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 10,
        end_offset: 14,
        entries: Vec::new(),
    };
    assert!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &no_strile,
            &[1],
            &[1]
        )
        .is_err()
    );

    let short_written = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 34,
        end_offset: 38,
        entries: vec![
            EntryWriteRecord {
                tag: tag::STRIP_OFFSETS,
                data_type: TiffDataType::Short,
                count: 2,
                entry_file_offset: 10,
                value_field_offset: 18,
                out_of_line: None,
            },
            EntryWriteRecord {
                tag: tag::STRIP_BYTE_COUNTS,
                data_type: TiffDataType::Short,
                count: 2,
                entry_file_offset: 22,
                value_field_offset: 30,
                out_of_line: None,
            },
        ],
    };
    assert_eq!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &short_written,
            &[100, 200],
            &[10, 20]
        )
        .unwrap(),
        StrileKind::Strips
    );
    // Short overflow (> u16::MAX) & count mismatch
    assert!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &short_written,
            &[70_000, 1],
            &[1, 1]
        )
        .is_err()
    );
    assert!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &short_written,
            &[1],
            &[1, 1]
        )
        .is_err()
    );

    // Long overflow, invalid type, inline overflow, out-of-line cap overflow
    let long_written = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 34,
        end_offset: 38,
        entries: vec![
            EntryWriteRecord {
                tag: tag::STRIP_OFFSETS,
                data_type: TiffDataType::Long,
                count: 1,
                entry_file_offset: 10,
                value_field_offset: 18,
                out_of_line: None,
            },
            EntryWriteRecord {
                tag: tag::STRIP_BYTE_COUNTS,
                data_type: TiffDataType::Long,
                count: 2,
                entry_file_offset: 22,
                value_field_offset: 30,
                out_of_line: None, // count=2 Long is 8B > 4B inline limit!
            },
        ],
    };
    assert!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &long_written,
            &[u64::from(u32::MAX) + 1],
            &[1, 1]
        )
        .is_err()
    );
    assert!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &long_written,
            &[10],
            &[1, 2]
        )
        .is_err()
    );

    let out_cap_written = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 34,
        end_offset: 38,
        entries: vec![
            EntryWriteRecord {
                tag: tag::STRIP_OFFSETS,
                data_type: TiffDataType::Long,
                count: 2,
                entry_file_offset: 10,
                value_field_offset: 18,
                out_of_line: Some((100, 4)), // cap=4 < 8B!
            },
            EntryWriteRecord {
                tag: tag::STRIP_BYTE_COUNTS,
                data_type: TiffDataType::Long,
                count: 2,
                entry_file_offset: 22,
                value_field_offset: 30,
                out_of_line: Some((120, 8)),
            },
        ],
    };
    assert!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &out_cap_written,
            &[1, 2],
            &[1, 2]
        )
        .is_err()
    );

    let bad_dt_written = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 34,
        end_offset: 38,
        entries: vec![
            EntryWriteRecord {
                tag: tag::STRIP_OFFSETS,
                data_type: TiffDataType::Ascii,
                count: 1,
                entry_file_offset: 10,
                value_field_offset: 18,
                out_of_line: None,
            },
            EntryWriteRecord {
                tag: tag::STRIP_BYTE_COUNTS,
                data_type: TiffDataType::Long,
                count: 1,
                entry_file_offset: 22,
                value_field_offset: 30,
                out_of_line: None,
            },
        ],
    };
    assert!(
        patch_strile_arrays_in_place(
            &mut patch_io,
            ContainerFormat::classic_le(),
            &bad_dt_written,
            &[1],
            &[1]
        )
        .is_err()
    );
}

struct CountdownFailIo {
    inner: MemIo,
    ops: core::cell::Cell<usize>,
    fail_at: usize,
}

impl CountdownFailIo {
    fn new(inner: MemIo, fail_at: usize) -> Self {
        Self {
            inner,
            ops: core::cell::Cell::new(0),
            fail_at,
        }
    }

    fn tick(&self) -> Result<()> {
        let cur = self.ops.get();
        self.ops.set(cur + 1);
        if cur == self.fail_at {
            return Err(TiffError::Io("countdown fault".into()));
        }
        Ok(())
    }
}

impl TiffIo for CountdownFailIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.tick()?;
        self.inner.read_at(offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        self.tick()?;
        self.inner.write_at(offset, buf)
    }

    fn len(&self) -> Result<u64> {
        self.tick()?;
        self.inner.len()
    }

    fn truncate(&mut self, len: u64) -> Result<()> {
        self.tick()?;
        self.inner.truncate(len)
    }

    fn flush(&mut self) -> Result<()> {
        self.tick()?;
        self.inner.flush()
    }
}

#[test]
fn systematic_io_fault_injection_and_all_remaining_error_paths() {
    // 1. Countdown fault injection across full write_ifd_tree + read_ifd_tree
    let mut base_ifd = Ifd::new();
    base_ifd.set(tag::IMAGE_WIDTH, TagValue::Long(vec![10]));
    base_ifd.set(
        tag::IMAGE_DESCRIPTION,
        TagValue::ascii("fault_inject_long").unwrap(),
    );
    let tree_spec = [
        IfdNodeSpec {
            ifd: base_ifd.clone(),
            sub_ifds: vec![IfdNodeSpec {
                ifd: base_ifd.clone(),
                ..IfdNodeSpec::default()
            }],
            exif_ifd: Some(Box::new(IfdNodeSpec {
                ifd: base_ifd.clone(),
                ..IfdNodeSpec::default()
            })),
            gps_ifd: Some(Box::new(IfdNodeSpec {
                ifd: base_ifd.clone(),
                ..IfdNodeSpec::default()
            })),
            interop_ifd: Some(Box::new(IfdNodeSpec {
                ifd: base_ifd.clone(),
                ..IfdNodeSpec::default()
            })),
        },
        IfdNodeSpec {
            ifd: base_ifd,
            ..IfdNodeSpec::default()
        },
    ];
    let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());

    for fmt in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_le()] {
        // First count total ops in a clean run
        let mut clean = CountdownFailIo::new(MemIo::new(), usize::MAX);
        let offs = write_ifd_tree(&mut clean, fmt, &tree_spec).unwrap();
        let _ = read_ifd_tree(&clean, fmt, offs[0], &tracker, &IfdReadOptions::default()).unwrap();
        let total = clean.ops.get();

        for fail_idx in 0..total {
            let mut fio = CountdownFailIo::new(MemIo::new(), fail_idx);
            if let Ok(w_offs) = write_ifd_tree(&mut fio, fmt, &tree_spec) {
                let _ = read_ifd_tree(&fio, fmt, w_offs[0], &tracker, &IfdReadOptions::default());
            }
        }
    }

    // 2. Countdown fault injection across IfdFile lifecycle
    let run_lifecycle = |fail_at: usize| -> Result<()> {
        let io = CountdownFailIo::new(MemIo::new(), fail_at);
        let mut f = IfdFile::create(io, ContainerFormat::classic_le(), &OpenOptions::default())?;
        f.create_custom_directory()?;
        f.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![7]))?;
        let sub_off = f.write_custom_directory()?;

        f.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![8]))?;
        f.set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii("abcdefgh").unwrap())?;
        f.set_tag(
            tag::SUB_IFDS,
            TagValue::Ifd(vec![u32::try_from(sub_off).unwrap()]),
        )?;
        f.defer_strile_array_writing(StrileKind::Strips, 2)?;
        let _ = f.checkpoint_directory()?;
        f.set_tag(tag::IMAGE_DESCRIPTION, TagValue::ascii("abcdefg").unwrap())?;
        let _ = f.checkpoint_directory()?;
        let _ = f.write_directory()?;

        f.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![9]))?;
        let _ = f.write_directory()?;
        assert!(f.set_directory(0)?);
        let _ = f.write_strile_payload(0, &[1, 2, 3])?;
        let _ = f.write_strile_payload(1, &[4, 5])?;
        let _ = f.force_strile_array_writing()?;
        f.set_tag(tag::SOFTWARE, TagValue::ascii("added_after").unwrap())?;
        let _ = f.rewrite_directory()?;
        f.unlink_directory(1)?;
        let _ = f.number_of_directories()?;
        assert!(f.set_directory(0)?);
        assert!(f.read_sub_ifd(0)?);
        let _ = f.current_dir_offset();
        let _ = f.last_directory();
        f.flush()?;

        let bytes = f.into_io().inner.into_vec();
        let ro_io = CountdownFailIo::new(MemIo::read_only(bytes), fail_at);
        let _ = IfdFile::open(
            ro_io,
            false,
            &OpenOptions::default(),
            &IfdReadOptions::default(),
        )?;
        Ok(())
    };
    run_lifecycle(usize::MAX).unwrap();
    for k in 0..180 {
        let _ = run_lifecycle(k);
    }

    // 3. MemIo extreme bounds + TagValue helper variants
    let mut mio = MemIo::new().with_mapped_slice(true);
    assert!(matches!(
        mio.read_at(u64::MAX, &mut [0]),
        Err(TiffError::Overflow(_))
    ));
    assert!(matches!(
        mio.write_at(u64::MAX, &[1]),
        Err(TiffError::Overflow(_))
    ));
    assert!(mio.mapped_slice(u64::MAX, 1).is_none());
    assert_eq!(TagValue::Long8(vec![42]).as_ifd_offsets(), Some(vec![42]));
    assert_eq!(TagValue::Ifd(vec![12]).as_u64_vec(), Some(vec![12]));
    assert_eq!(TagValue::Long8(vec![34]).as_u64_vec(), Some(vec![34]));
    assert_eq!(TagValue::Ifd8(vec![56]).as_u64_vec(), Some(vec![56]));

    // 4. Reader overflow corner cases: validate_ifd_offset(u64::MAX), table_end overflow, val_end overflow
    let tiny_io = MemIo::read_only(vec![
        b'I', b'I', 43, 0, 8, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ]);
    assert!(matches!(
        read_ifd_at(
            &tiny_io,
            ContainerFormat::bigtiff_le(),
            u64::MAX,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::Overflow(_))
    ));
    let mut big_tbl_ovf = vec![b'I', b'I', 43, 0, 8, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0];
    big_tbl_ovf.resize(56, 0);
    let cnt_ovf: u64 = (u64::MAX - 16) / 20;
    big_tbl_ovf[32..40].copy_from_slice(&cnt_ovf.to_le_bytes());
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(big_tbl_ovf),
            ContainerFormat::bigtiff_le(),
            32,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::Overflow(_))
    ));
    let mut val_ovf = vec![b'I', b'I', 43, 0, 8, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0];
    val_ovf.extend_from_slice(&1u64.to_le_bytes());
    val_ovf.extend_from_slice(&270u16.to_le_bytes());
    val_ovf.extend_from_slice(&2u16.to_le_bytes());
    val_ovf.extend_from_slice(&16u64.to_le_bytes());
    val_ovf.extend_from_slice(&(u64::MAX - 4).to_le_bytes());
    val_ovf.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        read_ifd_at(
            &MemIo::read_only(val_ovf),
            ContainerFormat::bigtiff_le(),
            16,
            &tracker,
            &IfdReadOptions::strict()
        ),
        Err(TiffError::Overflow(_))
    ));

    // 5. Writer overflow corner cases
    let mut w_ifd = Ifd::new();
    w_ifd.set(270, TagValue::ascii("out_of_line_bytes").unwrap());
    let mut w_io = MemIo::new();
    assert!(matches!(
        write_ifd_at(
            &mut w_io,
            ContainerFormat::classic_le(),
            u64::from(u32::MAX) + 2,
            &w_ifd,
            0
        ),
        Err(TiffError::Overflow(_))
    ));
    assert!(matches!(
        write_ifd_at(
            &mut w_io,
            ContainerFormat::classic_le(),
            8,
            &w_ifd,
            u64::from(u32::MAX) + 1
        ),
        Err(TiffError::Overflow(_))
    ));
    assert!(matches!(
        write_ifd_at(
            &mut w_io,
            ContainerFormat::bigtiff_le(),
            u64::MAX - 8,
            &w_ifd,
            0
        ),
        Err(TiffError::Overflow(_))
    ));
    assert!(matches!(
        write_ifd_at(
            &mut w_io,
            ContainerFormat::bigtiff_le(),
            u64::MAX - 50,
            &w_ifd,
            0
        ),
        Err(TiffError::Overflow(_))
    ));
    let w_ok = write_ifd_at(&mut w_io, ContainerFormat::classic_le(), 8, &w_ifd, 0).unwrap();
    assert!(matches!(
        try_update_ifd_in_place(
            &mut w_io,
            ContainerFormat::classic_le(),
            &w_ok,
            &w_ifd,
            u64::from(u32::MAX) + 1
        ),
        Err(TiffError::Overflow(_))
    ));

    // 6. Read-only IfdFile error checks on every mutating method + Custom defer/force + GPS/Interop 0/invalid
    let mut src_file = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    src_file.create_custom_directory().unwrap();
    src_file
        .defer_strile_array_writing(StrileKind::Strips, 1)
        .unwrap();
    let custom_off = src_file.write_custom_directory().unwrap();
    // Re-load custom dir, verify defer fails once written, verify force works on Custom dir!
    src_file.set_sub_directory(custom_off).unwrap();
    assert!(
        src_file
            .defer_strile_array_writing(StrileKind::Strips, 1)
            .is_err()
    );
    src_file.write_strile_payload(0, &[1, 2, 3, 4]).unwrap();
    src_file.force_strile_array_writing().unwrap();

    // Custom dir without strile tags -> force fails; Classic set_strile_entry > u32::MAX fails; missing bytecounts fails
    src_file.create_custom_directory().unwrap();
    src_file.set_tag(256, TagValue::Long(vec![1])).unwrap();
    let no_str_custom = src_file.write_custom_directory().unwrap();
    src_file.set_sub_directory(no_str_custom).unwrap();
    assert!(src_file.force_strile_array_writing().is_err());
    src_file.create_directory().unwrap();
    src_file
        .defer_strile_array_writing(StrileKind::Strips, 1)
        .unwrap();
    assert!(
        src_file
            .set_strile_entry(0, u64::from(u32::MAX) + 1, 1)
            .is_err()
    );
    assert!(
        src_file
            .set_strile_entry(0, 100, u64::from(u32::MAX) + 1)
            .is_err()
    );
    let _ = src_file.remove_tag(tag::STRIP_BYTE_COUNTS).unwrap();
    assert!(src_file.set_strile_entry(0, 100, 1).is_err());
    src_file
        .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![5]))
        .unwrap();
    let _ = src_file.write_directory().unwrap();

    // Check read-only rejections across all mutating APIs
    let mut ro_file = IfdFile::open(
        MemIo::read_only(src_file.into_io().into_vec()),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(ro_file.set_tag(256, TagValue::Long(vec![1])).is_err());
    assert!(ro_file.remove_tag(256).is_err());
    assert!(ro_file.create_custom_directory().is_err());
    assert!(ro_file.checkpoint_directory().is_err());
    assert!(ro_file.rewrite_directory().is_err());
    assert!(ro_file.write_directory().is_err());
    assert!(ro_file.write_custom_directory().is_err());
    assert!(ro_file.unlink_directory(0).is_err());
    assert!(
        ro_file
            .defer_strile_array_writing(StrileKind::Strips, 1)
            .is_err()
    );
    assert!(ro_file.write_strile_payload(0, &[1]).is_err());
    assert!(ro_file.set_strile_entry(0, 10, 1).is_err());
    assert!(ro_file.force_strile_array_writing().is_err());

    // 7. GPS/Interop zero/corrupt offsets & corrupt SubIFD/EXIF targets
    for bad_tag in [tag::GPS_IFD, tag::INTEROPERABILITY_IFD] {
        let mut z = Ifd::new();
        z.set(bad_tag, TagValue::Ifd(vec![0]));
        let mut zio = MemIo::new();
        ContainerFormat::classic_le()
            .write_header(&mut zio, 8)
            .unwrap();
        write_ifd_at(&mut zio, ContainerFormat::classic_le(), 8, &z, 0).unwrap();
        assert!(
            read_ifd_tree(
                &zio,
                ContainerFormat::classic_le(),
                8,
                &tracker,
                &IfdReadOptions::default()
            )
            .is_err()
        );

        let mut bad_type = Ifd::new();
        bad_type.set(bad_tag, TagValue::ascii("bad").unwrap());
        let mut bio = MemIo::new();
        ContainerFormat::classic_le()
            .write_header(&mut bio, 8)
            .unwrap();
        write_ifd_at(&mut bio, ContainerFormat::classic_le(), 8, &bad_type, 0).unwrap();
        assert!(
            read_ifd_tree(
                &bio,
                ContainerFormat::classic_le(),
                8,
                &tracker,
                &IfdReadOptions::default()
            )
            .is_err()
        );
    }

    // Corrupt SubIFD and EXIFIFD target offset (points past EOF)
    let mut ptr_bad = Ifd::new();
    ptr_bad.set(tag::SUB_IFDS, TagValue::Ifd(vec![9999]));
    ptr_bad.set(tag::EXIF_IFD, TagValue::Ifd(vec![9999]));
    let mut pio = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut pio, 8)
        .unwrap();
    write_ifd_at(&mut pio, ContainerFormat::classic_le(), 8, &ptr_bad, 0).unwrap();
    let mut pf = IfdFile::open(
        pio,
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(pf.read_sub_ifd(0).is_err());
    assert!(pf.read_exif_directory().is_err());

    // Classic write_ifd_at overflow when cursor > u32::MAX & out-of-line offset > u32::MAX & write_pos = u64::MAX
    let mut big_blob = Ifd::new();
    big_blob.set(270, TagValue::ascii("out_of_line_bytes").unwrap());
    let mut dummy_mem = MemIo::new();
    assert!(
        write_ifd_at(
            &mut dummy_mem,
            ContainerFormat::classic_le(),
            u64::from(u32::MAX) + 2,
            &big_blob,
            0
        )
        .is_err()
    );
    assert!(
        write_ifd_at(
            &mut dummy_mem,
            ContainerFormat::classic_le(),
            u64::from(u32::MAX) - 10,
            &big_blob,
            0
        )
        .is_err()
    );
    assert!(
        write_ifd_at(
            &mut dummy_mem,
            ContainerFormat::bigtiff_le(),
            u64::MAX,
            &big_blob,
            0
        )
        .is_err()
    );

    // Independent CountdownFailIo loops for open(Classic), open(BigTIFF), and write_ifd_tree(&[])
    for fmt in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_le()] {
        let mut f = IfdFile::create(MemIo::new(), fmt, &OpenOptions::default()).unwrap();
        f.set_tag(256, TagValue::Long(vec![1])).unwrap();
        let _ = f.write_directory().unwrap();
        let raw = f.into_io().into_vec();
        for fail_idx in 0..10 {
            let fio = CountdownFailIo::new(MemIo::read_only(raw.clone()), fail_idx);
            let _ = IfdFile::open(
                fio,
                false,
                &OpenOptions::default(),
                &IfdReadOptions::default(),
            );
        }
    }
    let mut fail0 = CountdownFailIo::new(MemIo::new(), 0);
    assert!(write_ifd_tree(&mut fail0, ContainerFormat::classic_le(), &[]).is_err());

    // strile_offset OOB on directory with StripOffsets + invalid strile tag types + missing StripByteCounts
    let mut strile_f = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    strile_f
        .defer_strile_array_writing(StrileKind::Strips, 1)
        .unwrap();
    assert!(strile_f.strile_offset(99).is_err());
    strile_f
        .set_tag(tag::STRIP_OFFSETS, TagValue::ascii("bad").unwrap())
        .unwrap();
    assert!(strile_f.set_strile_entry(0, 10, 10).is_err());

    // force_strile_array_writing error when StripByteCounts missing on disk
    let mut miss_bc = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    miss_bc
        .set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![0]))
        .unwrap();
    let _ = miss_bc.checkpoint_directory().unwrap();
    assert!(miss_bc.force_strile_array_writing().is_err());

    // patch_strile_arrays_in_place: StripOffsets without StripByteCounts & StripByteCounts count mismatch
    let mut p_io = MemIo::new();
    let only_off = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 22,
        end_offset: 26,
        entries: vec![EntryWriteRecord {
            tag: tag::STRIP_OFFSETS,
            data_type: TiffDataType::Long,
            count: 1,
            entry_file_offset: 10,
            value_field_offset: 18,
            out_of_line: None,
        }],
    };
    assert!(
        patch_strile_arrays_in_place(
            &mut p_io,
            ContainerFormat::classic_le(),
            &only_off,
            &[1],
            &[1]
        )
        .is_err()
    );
    let mismatch_bc = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 34,
        end_offset: 38,
        entries: vec![
            EntryWriteRecord {
                tag: tag::STRIP_OFFSETS,
                data_type: TiffDataType::Long,
                count: 1,
                entry_file_offset: 10,
                value_field_offset: 18,
                out_of_line: None,
            },
            EntryWriteRecord {
                tag: tag::STRIP_BYTE_COUNTS,
                data_type: TiffDataType::Long,
                count: 2,
                entry_file_offset: 22,
                value_field_offset: 30,
                out_of_line: None,
            },
        ],
    };
    assert!(
        patch_strile_arrays_in_place(
            &mut p_io,
            ContainerFormat::classic_le(),
            &mismatch_bc,
            &[1],
            &[1]
        )
        .is_err()
    );

    // reader.rs: read_ifd_link_info errors, scan_ifd_chain alloc limit, read_ifd_at cumulated alloc limits
    assert!(
        read_ifd_link_info(
            &MemIo::read_only(vec![0; 12]),
            ContainerFormat::classic_le(),
            4,
            &tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let mut tiny_alloc_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut tiny_alloc_io, 8)
        .unwrap();
    let mut tmp_ifd = Ifd::new();
    tmp_ifd.set(270, TagValue::ascii("hello_world").unwrap());
    write_ifd_at(
        &mut tiny_alloc_io,
        ContainerFormat::classic_le(),
        8,
        &tmp_ifd,
        0,
    )
    .unwrap();
    let tight_chain = libtiff_core::common::AllocTracker::new(&OpenOptions {
        max_cumulated_mem_alloc: Some(4),
        ..OpenOptions::default()
    });
    assert!(
        scan_ifd_chain(
            &tiny_alloc_io,
            ContainerFormat::classic_le(),
            8,
            &tight_chain,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let tight_tail = libtiff_core::common::AllocTracker::new(&OpenOptions {
        max_cumulated_mem_alloc: Some(32),
        ..OpenOptions::default()
    });
    assert!(
        read_ifd_at(
            &tiny_alloc_io,
            ContainerFormat::classic_le(),
            8,
            &tight_tail,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    // Hit inline alloc limit & out-of-line alloc limit specifically
    let mut inline_and_out = Ifd::new();
    inline_and_out.set(256, TagValue::Long(vec![1])); // 4B inline
    inline_and_out.set(270, TagValue::ascii("longer_than_4_bytes").unwrap()); // 20B out-of-line
    let mut io_lim = MemIo::new().with_mapped_slice(false);
    ContainerFormat::classic_le()
        .write_header(&mut io_lim, 8)
        .unwrap();
    write_ifd_at(
        &mut io_lim,
        ContainerFormat::classic_le(),
        8,
        &inline_and_out,
        0,
    )
    .unwrap();
    let raw_meta = core::mem::size_of::<libtiff_core::ifd::RawIfdEntry>() as u64 * 2 + 30;
    let lim_inline = libtiff_core::common::AllocTracker::new(&OpenOptions {
        max_cumulated_mem_alloc: Some(raw_meta + 1),
        ..OpenOptions::default()
    });
    assert!(
        read_ifd_at(
            &io_lim,
            ContainerFormat::classic_le(),
            8,
            &lim_inline,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let lim_out = libtiff_core::common::AllocTracker::new(&OpenOptions {
        max_cumulated_mem_alloc: Some(raw_meta + 5),
        ..OpenOptions::default()
    });
    assert!(
        read_ifd_at(
            &io_lim,
            ContainerFormat::classic_le(),
            8,
            &lim_out,
            &IfdReadOptions::default()
        )
        .is_err()
    );

    // FailIo during read_ifd_link_info on next_ifd (Classic and BigTIFF)
    let mut single_tag = Ifd::new();
    single_tag.set(tag::IMAGE_WIDTH, TagValue::Long(vec![16]));
    for fmt in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_le()] {
        let mut io_link = MemIo::new();
        fmt.write_header(&mut io_link, fmt.header_size()).unwrap();
        write_ifd_at(&mut io_link, fmt, fmt.header_size(), &single_tag, 0).unwrap();
        // op 0: len(), op 1: read_at(count), op 2: read_at(next_ifd) -> fail at 2!
        let fail_next = CountdownFailIo::new(io_link, 2);
        assert!(
            read_ifd_link_info(
                &fail_next,
                fmt,
                fmt.header_size(),
                &tracker,
                &IfdReadOptions::default()
            )
            .is_err()
        );
    }

    // Invalid SubIFDs / EXIFIFD tag types on read_sub_ifd, read_exif_directory, read_ifd_tree, try_update_ifd_in_place Long8 in Classic, unlink when current is None
    let mut bad_sub_type = Ifd::new();
    bad_sub_type.set(tag::SUB_IFDS, TagValue::ascii("bad").unwrap());
    let mut bst_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut bst_io, 8)
        .unwrap();
    write_ifd_at(
        &mut bst_io,
        ContainerFormat::classic_le(),
        8,
        &bad_sub_type,
        0,
    )
    .unwrap();
    assert!(
        read_ifd_tree(
            &bst_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let mut bst_f = IfdFile::open(
        bst_io,
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(bst_f.read_sub_ifd(0).is_err());

    let mut bad_exif_type = Ifd::new();
    bad_exif_type.set(tag::EXIF_IFD, TagValue::ascii("bad").unwrap());
    let mut bet_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut bet_io, 8)
        .unwrap();
    write_ifd_at(
        &mut bet_io,
        ContainerFormat::classic_le(),
        8,
        &bad_exif_type,
        0,
    )
    .unwrap();
    assert!(
        read_ifd_tree(
            &bet_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let mut bet_f = IfdFile::open(
        bet_io,
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(bet_f.read_exif_directory().is_err());

    // Custom checkpoint failing try_update_ifd_in_place with Long8 on Classic + unlink when current is None
    let mut cf = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    cf.create_custom_directory().unwrap();
    cf.set_tag(256, TagValue::Long(vec![1])).unwrap();
    let _ = cf.checkpoint_directory().unwrap();
    cf.set_tag(256, TagValue::Long8(vec![1])).unwrap();
    assert!(cf.checkpoint_directory().is_err());
    cf.create_directory().unwrap();
    cf.set_tag(256, TagValue::Long(vec![2])).unwrap();
    let _ = cf.write_directory().unwrap();
    assert_eq!(cf.current_directory(), None);
    cf.unlink_directory(0).unwrap();

    // CountdownFailIo specifically covering write_custom_directory, write_strile_payload, flush_current_keep_slot errors
    for fail_at in 0..16 {
        let mut fc = IfdFile::create(
            CountdownFailIo::new(MemIo::new(), fail_at),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        );
        if let Ok(ref mut f) = fc
            && f.create_custom_directory().is_ok()
        {
            let _ = f.set_tag(256, TagValue::Long(vec![1]));
            let _ = f.write_custom_directory();
        }
    }
    for fail_at in 0..20 {
        if let Ok(mut f) = IfdFile::create(
            CountdownFailIo::new(MemIo::new(), fail_at),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        ) && f.defer_strile_array_writing(StrileKind::Strips, 1).is_ok()
            && f.checkpoint_directory().is_ok()
        {
            let _ = f.write_strile_payload(0, &[1, 2]);
        }
    }

    // Cover read_ifd_link_info truncated table, read_ifd_at tail_bytes alloc limit, and write_strile_payload errors
    let mut trunc_link = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    trunc_link.extend_from_slice(&5u16.to_le_bytes());
    trunc_link.extend_from_slice(&0u32.to_le_bytes());
    assert!(
        read_ifd_link_info(
            &MemIo::read_only(trunc_link),
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let mut one_entry_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut one_entry_io, 8)
        .unwrap();
    let mut one_ifd = Ifd::new();
    one_ifd.set(256, TagValue::Long(vec![1]));
    write_ifd_at(
        &mut one_entry_io,
        ContainerFormat::classic_le(),
        8,
        &one_ifd,
        0,
    )
    .unwrap();
    let meta_only_lim = libtiff_core::common::AllocTracker::new(&OpenOptions {
        max_cumulated_mem_alloc: Some(
            core::mem::size_of::<libtiff_core::ifd::RawIfdEntry>() as u64 + 1,
        ),
        ..OpenOptions::default()
    });
    assert!(
        read_ifd_at(
            &one_entry_io,
            ContainerFormat::classic_le(),
            8,
            &meta_only_lim,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let mut str_err_f = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    str_err_f
        .defer_strile_array_writing(StrileKind::Strips, 1)
        .unwrap();
    assert!(str_err_f.write_strile_payload(99, &[1, 2]).is_err());
    let mut c_str2 = IfdFile::create(
        CountdownFailIo::new(MemIo::new(), 2),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    c_str2
        .defer_strile_array_writing(StrileKind::Strips, 1)
        .unwrap();
    assert!(c_str2.write_strile_payload(0, &[1, 2]).is_err());

    // Cover ContainerFormat::read_offset_bytes valid paths & decode_bytes overflow
    assert_eq!(
        ContainerFormat::classic_le().read_offset_bytes(&42u32.to_le_bytes()),
        Ok(42)
    );
    assert_eq!(
        ContainerFormat::bigtiff_be().read_offset_bytes(&99u64.to_be_bytes()),
        Ok(99)
    );
    assert!(matches!(
        TagValue::decode_bytes(
            TiffDataType::Double,
            usize::MAX / 2,
            &[],
            ByteOrder::Little,
            true
        ),
        Err(TiffError::Overflow(_))
    ));
}

#[test]
fn wave_r1_ifd_hardening_conformance_and_perf() {
    use libtiff_core::ifd::reader::scan_ifd_chain;
    use libtiff_core::ifd::writer::try_update_ifd_in_place_returning;

    // 1. OpenOptions invalidation works across IfdFile::create and open
    let bad_opts = OpenOptions {
        max_compression_ratio: Some(f64::NAN),
        ..OpenOptions::default()
    };
    assert!(IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &bad_opts).is_err());

    // 2. ascii_multi(&[]) -> [0] (1 byte)
    let empty_ascii = TagValue::ascii_multi(&[]).unwrap();
    assert_eq!(empty_ascii, TagValue::Ascii(vec![0]));
    assert_eq!(empty_ascii.encoded_byte_len().unwrap(), 1);

    // 3. Reject empty 0-entry IFD on write and read (unless allow_empty_ifd = true)
    assert!(
        write_ifd_at(
            &mut MemIo::new(),
            ContainerFormat::classic_le(),
            8,
            &Ifd::new(),
            0
        )
        .is_err()
    );
    let empty_ifd_raw = vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, // header -> 8
        0, 0, // entry_count = 0
        0, 0, 0, 0, // next_ifd = 0
    ];
    let tracker = libtiff_core::common::AllocTracker::new(&OpenOptions::default());
    assert!(
        read_ifd_at(
            &MemIo::read_only(empty_ifd_raw.clone()),
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let allow_empty_opts = IfdReadOptions {
        allow_empty_ifd: true,
        ..IfdReadOptions::default()
    };
    assert_eq!(
        read_ifd_at(
            &MemIo::read_only(empty_ifd_raw),
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &allow_empty_opts
        )
        .unwrap()
        .ifd
        .len(),
        0
    );

    // 4. write_ifd_tree emits LONG/LONG8 for EXIFIFD & GPSIFD, IFD/IFD8 for SubIFDs & Interop
    for fmt in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_le()] {
        let mut root_ifd = Ifd::new();
        root_ifd.set(tag::IMAGE_WIDTH, TagValue::Long(vec![16]));
        let mut child = Ifd::new();
        child.set(tag::IMAGE_WIDTH, TagValue::Long(vec![8]));
        let spec = IfdNodeSpec {
            ifd: root_ifd,
            sub_ifds: vec![IfdNodeSpec {
                ifd: child.clone(),
                ..Default::default()
            }],
            exif_ifd: Some(Box::new(IfdNodeSpec {
                ifd: child.clone(),
                ..Default::default()
            })),
            gps_ifd: Some(Box::new(IfdNodeSpec {
                ifd: child.clone(),
                ..Default::default()
            })),
            interop_ifd: Some(Box::new(IfdNodeSpec {
                ifd: child,
                ..Default::default()
            })),
        };
        let mut tree_io = MemIo::new();
        let offs = write_ifd_tree(&mut tree_io, fmt, &[spec]).unwrap();
        let parsed =
            read_ifd_at(&tree_io, fmt, offs[0], &tracker, &IfdReadOptions::default()).unwrap();
        if fmt.is_bigtiff() {
            assert_eq!(
                parsed.ifd.get(tag::EXIF_IFD).unwrap().data_type(),
                TiffDataType::Long8
            );
            assert_eq!(
                parsed.ifd.get(tag::GPS_IFD).unwrap().data_type(),
                TiffDataType::Long8
            );
            assert_eq!(
                parsed.ifd.get(tag::SUB_IFDS).unwrap().data_type(),
                TiffDataType::Ifd8
            );
            assert_eq!(
                parsed
                    .ifd
                    .get(tag::INTEROPERABILITY_IFD)
                    .unwrap()
                    .data_type(),
                TiffDataType::Ifd8
            );
        } else {
            assert_eq!(
                parsed.ifd.get(tag::EXIF_IFD).unwrap().data_type(),
                TiffDataType::Long
            );
            assert_eq!(
                parsed.ifd.get(tag::GPS_IFD).unwrap().data_type(),
                TiffDataType::Long
            );
            assert_eq!(
                parsed.ifd.get(tag::SUB_IFDS).unwrap().data_type(),
                TiffDataType::Ifd
            );
            assert_eq!(
                parsed
                    .ifd
                    .get(tag::INTEROPERABILITY_IFD)
                    .unwrap()
                    .data_type(),
                TiffDataType::Ifd
            );
        }
    }

    // 5. read_ifd_tree cumulates live payload reservations across nodes
    let mut node_ifd = Ifd::new();
    node_ifd.set(
        tag::IMAGE_DESCRIPTION,
        TagValue::ascii(&"x".repeat(256)).unwrap(),
    );
    let two_nodes = vec![
        IfdNodeSpec {
            ifd: node_ifd.clone(),
            ..Default::default()
        },
        IfdNodeSpec {
            ifd: node_ifd,
            ..Default::default()
        },
    ];
    let mut tree_io = MemIo::new();
    let tree_offs =
        write_ifd_tree(&mut tree_io, ContainerFormat::classic_le(), &two_nodes).unwrap();
    let tight_tree_tracker = libtiff_core::common::AllocTracker::new(&OpenOptions {
        max_cumulated_mem_alloc: Some(400),
        ..OpenOptions::default()
    });
    assert!(
        read_ifd_at(
            &tree_io,
            ContainerFormat::classic_le(),
            tree_offs[0],
            &tight_tree_tracker,
            &IfdReadOptions::default()
        )
        .is_ok()
    );
    assert!(
        read_ifd_tree(
            &tree_io,
            ContainerFormat::classic_le(),
            tree_offs[0],
            &tight_tree_tracker,
            &IfdReadOptions::default()
        )
        .is_err()
    );

    // 6. SubIFDs sibling chain enforces max_ifd_chain_len
    let mut sub_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut sub_io, 8)
        .unwrap();
    let mut sub1 = Ifd::new();
    sub1.set(tag::IMAGE_WIDTH, TagValue::Long(vec![1]));
    let mut sub2 = Ifd::new();
    sub2.set(tag::IMAGE_WIDTH, TagValue::Long(vec![2]));
    let w_sub2 = write_ifd_at(&mut sub_io, ContainerFormat::classic_le(), 64, &sub2, 0).unwrap();
    let w_sub1 = write_ifd_at(
        &mut sub_io,
        ContainerFormat::classic_le(),
        40,
        &sub1,
        w_sub2.offset,
    )
    .unwrap();
    let mut root = Ifd::new();
    root.set(
        tag::SUB_IFDS,
        TagValue::Ifd(vec![u32::try_from(w_sub1.offset).unwrap()]),
    );
    write_ifd_at(&mut sub_io, ContainerFormat::classic_le(), 8, &root, 0).unwrap();
    let sub_limit_opts = IfdReadOptions {
        max_ifd_chain_len: Some(1),
        ..IfdReadOptions::default()
    };
    assert!(
        read_ifd_tree(
            &sub_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &sub_limit_opts
        )
        .is_err()
    );

    // 7. WrittenIfd in-place aliasing check + metadata refresh + flush_current_keep_slot fault preservation
    let mut alias_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut alias_io, 8)
        .unwrap();
    let mut alias_ifd = Ifd::new();
    alias_ifd.set(270, TagValue::ascii("abcdefgh").unwrap());
    alias_ifd.set(271, TagValue::ascii("12345678").unwrap());
    let mut written = write_ifd_at(
        &mut alias_io,
        ContainerFormat::classic_le(),
        8,
        &alias_ifd,
        0,
    )
    .unwrap();
    let shared_off = written.entries[0].out_of_line.unwrap();
    written.entries[1].out_of_line = Some(shared_off);
    assert!(
        !try_update_ifd_in_place_returning(
            &mut alias_io,
            ContainerFormat::classic_le(),
            &mut written,
            &alias_ifd,
            0
        )
        .unwrap()
    );

    let mut clean_written = write_ifd_at(
        &mut alias_io,
        ContainerFormat::classic_le(),
        8,
        &alias_ifd,
        0,
    )
    .unwrap();
    let mut shorter_ifd = Ifd::new();
    shorter_ifd.set(270, TagValue::ascii("abcdefgh").unwrap());
    shorter_ifd.set(271, TagValue::ascii("12345").unwrap());
    assert!(
        try_update_ifd_in_place_returning(
            &mut alias_io,
            ContainerFormat::classic_le(),
            &mut clean_written,
            &shorter_ifd,
            0
        )
        .unwrap()
    );
    assert_eq!(clean_written.entries[1].count, 6);

    let mut fail_flush = IfdFile::create(
        CountdownFailIo::new(MemIo::new(), 2),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    fail_flush
        .set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![10]))
        .unwrap();
    assert!(fail_flush.rewrite_directory().is_err());
    assert!(fail_flush.current_ifd().is_some());

    // 8. Non-strict tolerance: bad entry skip, truncated EOF next_ifd=0, and corrupt later chain stop
    let mut bad_later = Vec::new();
    bad_later.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    // IFD 0 at 8: 2 entries (tag 256 Long=42, tag 257 bad dt=99) + next_ifd pointing inside header (4)
    bad_later.extend_from_slice(&2u16.to_le_bytes());
    bad_later.extend_from_slice(&256u16.to_le_bytes());
    bad_later.extend_from_slice(&4u16.to_le_bytes());
    bad_later.extend_from_slice(&1u32.to_le_bytes());
    bad_later.extend_from_slice(&42u32.to_le_bytes());
    bad_later.extend_from_slice(&257u16.to_le_bytes());
    bad_later.extend_from_slice(&99u16.to_le_bytes());
    bad_later.extend_from_slice(&1u32.to_le_bytes());
    bad_later.extend_from_slice(&99u32.to_le_bytes());
    bad_later.extend_from_slice(&4u32.to_le_bytes());
    let mut f_bad = IfdFile::open(
        MemIo::read_only(bad_later),
        false,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(f_bad.number_of_directories().unwrap(), 1);
    assert_eq!(
        f_bad.current_ifd().unwrap().get(256),
        Some(&TagValue::Long(vec![42]))
    );
    assert!(f_bad.current_ifd().unwrap().get(257).is_none());

    // EOF missing next_ifd bytes treated as 0 in default mode
    let mut eof_next = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    eof_next.extend_from_slice(&1u16.to_le_bytes());
    eof_next.extend_from_slice(&256u16.to_le_bytes());
    eof_next.extend_from_slice(&4u16.to_le_bytes());
    eof_next.extend_from_slice(&1u32.to_le_bytes());
    eof_next.extend_from_slice(&77u32.to_le_bytes());
    let parsed_eof = read_ifd_at(
        &MemIo::read_only(eof_next),
        ContainerFormat::classic_le(),
        8,
        &tracker,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(parsed_eof.next_ifd, 0);
    assert_eq!(parsed_eof.ifd.get(256), Some(&TagValue::Long(vec![77])));

    // scan_ifd_chain still reports cycle when invoked directly
    let mut cyc_io = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut cyc_io, 8)
        .unwrap();
    let mut c_ifd = Ifd::new();
    c_ifd.set(256, TagValue::Long(vec![1]));
    write_ifd_at(&mut cyc_io, ContainerFormat::classic_le(), 8, &c_ifd, 8).unwrap();
    assert_eq!(
        scan_ifd_chain(
            &cyc_io,
            ContainerFormat::classic_le(),
            8,
            &tracker,
            &IfdReadOptions::default()
        ),
        Err(TiffError::CycleDetected(8))
    );

    // 9. Strile in-place updates via set_strile_entry and force_strile_array_writing
    let mut sf = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    sf.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![1]))
        .unwrap();
    sf.defer_strile_array_writing(StrileKind::Strips, 128)
        .unwrap();
    sf.rewrite_directory().unwrap();
    for idx in 0..128usize {
        sf.set_strile_entry(idx, 1000 + idx as u64 * 4, 4).unwrap();
    }
    assert_eq!(sf.force_strile_array_writing().unwrap(), StrileKind::Strips);
    assert_eq!(sf.strile_offset(127).unwrap(), 1000 + 127 * 4);

    // 10. Exercise tag_sync public <I: TiffIo> entrypoints across FileIo, CustomIo, and FaultyIo<MemIo>.
    let opts = OpenOptions::default();
    let mut reg = FieldRegistry::full();
    let mode_rd = RasterOpenMode::parse("rD", &opts).unwrap();
    let mut src = IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
    src.set_tag(tag::IMAGE_WIDTH, TagValue::Long(vec![4]))
        .unwrap();
    src.set_tag(tag::IMAGE_LENGTH, TagValue::Long(vec![4]))
        .unwrap();
    src.set_tag(tag::ROWS_PER_STRIP, TagValue::Long(vec![2]))
        .unwrap();
    src.set_tag(tag::STRIP_OFFSETS, TagValue::Long(vec![100, 120]))
        .unwrap();
    src.set_tag(tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![16, 16]))
        .unwrap();
    src.checkpoint_directory().unwrap();
    let raw = src.into_io().into_vec();

    let tmp_path = std::env::temp_dir().join(format!(
        "libtiff_ifd_unit_sync_{}_{:?}.tif",
        std::process::id(),
        std::thread::current().id()
    ));
    let raw_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)
        .unwrap();
    let mut fio = FileIo::from_file(raw_file, false);
    fio.write_at(0, &raw).unwrap();
    fio.flush().unwrap();
    let mut file_ifd = IfdFile::open(
        fio,
        true,
        &opts,
        &IfdReadOptions {
            defer_strile_load: true,
            ..Default::default()
        },
    )
    .unwrap();
    let loaded_f = load_ifd_file_into_state(
        &file_ifd,
        FieldDomain::Main,
        &opts,
        &mode_rd,
        raw.len() as u64,
        &mut reg,
    )
    .unwrap();
    assert!(loaded_f.layout.arrays.is_deferred());
    let mut dl_f = StrileLayout::new_stripped(4, 4, 1, 8, 2);
    dl_f.arrays.defer().unwrap();
    assert_eq!(
        read_strile_entry_or_deferred(&file_ifd, &dl_f, 0).unwrap(),
        (100, 16)
    );
    let mut store_f = TagStore::default();
    assert!(
        !ensure_deferred_striles_loaded(&file_ifd, &mode_rd, &mut store_f, &mut reg, &mut dl_f)
            .unwrap()
    );
    ensure_ifd_strile_arrays(&mut file_ifd, false, 2).unwrap();
    store_f
        .set_field(
            &mut reg,
            u32::from(tag::IMAGE_WIDTH),
            TagsValue::Longs(vec![4]),
        )
        .unwrap();
    sync_state_to_ifd_file(&store_f, &dl_f, true, true, &mut file_ifd).unwrap();
    drop(file_ifd);
    if tmp_path.exists() {
        std::fs::remove_file(&tmp_path).unwrap();
    }

    let cio = IfdFile::open(
        CustomIo::from_reader(std::io::Cursor::new(raw.clone())),
        false,
        &opts,
        &IfdReadOptions {
            defer_strile_load: true,
            ..Default::default()
        },
    )
    .unwrap();
    let loaded_c = load_ifd_file_into_state_opts(
        &cio,
        FieldDomain::Main,
        &opts,
        &mode_rd,
        raw.len() as u64,
        &mut reg,
        true,
    )
    .unwrap();
    assert!(loaded_c.layout.arrays.is_deferred());
    let mut dl_c = loaded_c.layout;
    let mut s_c = loaded_c.store;
    assert_eq!(
        read_strile_entry_or_deferred(&cio, &dl_c, 1).unwrap(),
        (120, 16)
    );
    assert!(
        !ensure_deferred_striles_loaded(&cio, &mode_rd, &mut s_c, &mut reg, &mut dl_c).unwrap()
    );

    let faulty = IfdFile::open(
        FaultyIo::new(MemIo::read_only(raw.clone())),
        false,
        &opts,
        &IfdReadOptions {
            defer_strile_load: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut dl_flt = StrileLayout::new_stripped(4, 4, 1, 8, 2);
    dl_flt.arrays.defer().unwrap();
    let mut s_flt = TagStore::default();
    assert_eq!(
        read_strile_entry_or_deferred(&faulty, &dl_flt, 0).unwrap(),
        (100, 16)
    );
    assert!(
        !ensure_deferred_striles_loaded(&faulty, &mode_rd, &mut s_flt, &mut reg, &mut dl_flt)
            .unwrap()
    );
}

#[test]
fn integration_tag_sync_double_and_codec_option_branches() {
    use libtiff_core::common::AllocTracker;
    use libtiff_core::ifd::tag as ifd_tag;
    use libtiff_core::tag_sync::{
        collapse_uniform_per_sample, load_ifd_into_state, tag_value_to_codec_option,
    };
    use libtiff_core::tags::{FieldCount, FieldInfo, Rational, SRational, SetGetType, tag_ids};

    let opts = OpenOptions::default();
    let tracker = AllocTracker::new(&opts);
    let mode_r = RasterOpenMode::parse("r", &opts).unwrap();
    let mut reg = FieldRegistry::full();
    reg.merge_field_info(&[
        FieldInfo::custom(
            65100,
            "TestDouble64",
            TiffDataType::Double,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Double,
            false,
        ),
        FieldInfo::custom(
            65101,
            "TestSRational65101",
            TiffDataType::SRational,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Double,
            false,
        ),
    ]);

    for custom_val in [TagValue::Long8(vec![42]), TagValue::SLong8(vec![-7])] {
        let mut ifd = Ifd::default();
        ifd.set(ifd_tag::IMAGE_WIDTH, TagValue::Long(vec![4]));
        ifd.set(ifd_tag::IMAGE_LENGTH, TagValue::Long(vec![4]));
        ifd.set(ifd_tag::STRIP_OFFSETS, TagValue::Long(vec![16]));
        ifd.set(ifd_tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![16]));
        ifd.set(65100, custom_val);
        let loaded = load_ifd_into_state(
            &ifd,
            FieldDomain::Main,
            &opts,
            &mode_r,
            64,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(loaded.store.has_field(65100));
    }

    let xres_tag = u16::try_from(tag_ids::XRESOLUTION).unwrap();
    for (idx, (tag, val, expect_present)) in [
        (xres_tag, TagValue::Short(vec![72]), true),
        (xres_tag, TagValue::SRational(vec![(72, 1)]), true),
        (xres_tag, TagValue::SRational(vec![(-1, -2)]), true),
        (xres_tag, TagValue::SRational(vec![(-1, 2)]), false),
        (xres_tag, TagValue::Float(vec![72.0]), true),
        (xres_tag, TagValue::Double(vec![72.5]), true),
        (xres_tag, TagValue::SRational(vec![(-1, 0)]), false),
        (xres_tag, TagValue::Float(vec![f32::NAN]), false),
        (xres_tag, TagValue::Double(vec![f64::NAN]), false),
        (xres_tag, TagValue::Long8(vec![u64::MAX]), false),
        (xres_tag, TagValue::Undefined(vec![1]), false),
        (65101, TagValue::SShort(vec![-7]), true),
        (65101, TagValue::Rational(vec![(3, 2)]), true),
        (
            65101,
            TagValue::Rational(vec![(3_000_000_000, 3_000_000_000)]),
            true,
        ),
        (65101, TagValue::Rational(vec![(u32::MAX, 2)]), false),
        (65101, TagValue::Float(vec![-1.5]), true),
        (65101, TagValue::Double(vec![-2.5]), true),
        (65101, TagValue::Rational(vec![(u32::MAX, 0)]), false),
        (65101, TagValue::Float(vec![f32::NAN]), false),
        (65101, TagValue::Double(vec![f64::NAN]), false),
        (65101, TagValue::SLong8(vec![i64::MAX]), false),
        (65101, TagValue::Undefined(vec![1]), false),
    ]
    .into_iter()
    .enumerate()
    {
        let mut ifd = Ifd::default();
        ifd.set(ifd_tag::IMAGE_WIDTH, TagValue::Long(vec![4]));
        ifd.set(ifd_tag::IMAGE_LENGTH, TagValue::Long(vec![4]));
        ifd.set(ifd_tag::STRIP_OFFSETS, TagValue::Long(vec![16]));
        ifd.set(ifd_tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![16]));
        ifd.set(tag, val);
        let loaded = load_ifd_into_state(
            &ifd,
            FieldDomain::Main,
            &opts,
            &mode_r,
            64,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert_eq!(
            loaded.store.has_field(u32::from(tag)),
            expect_present,
            "case idx={idx} tag={tag}"
        );
    }

    let mut ms_ifd = Ifd::default();
    ms_ifd.set(ifd_tag::IMAGE_WIDTH, TagValue::Long(vec![4]));
    ms_ifd.set(ifd_tag::IMAGE_LENGTH, TagValue::Long(vec![4]));
    ms_ifd.set(ifd_tag::STRIP_OFFSETS, TagValue::Long(vec![16]));
    ms_ifd.set(ifd_tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![32]));
    ms_ifd.set(ifd_tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![2]));
    ms_ifd.set(
        u16::try_from(tag_ids::MINSAMPLEVALUE).unwrap(),
        TagValue::Short(vec![1]),
    );
    ms_ifd.set(
        u16::try_from(tag_ids::MAXSAMPLEVALUE).unwrap(),
        TagValue::Short(vec![10, 20]),
    );
    let ms_loaded = load_ifd_into_state(
        &ms_ifd,
        FieldDomain::Main,
        &opts,
        &mode_r,
        64,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert!(ms_loaded.store.has_field(tag_ids::MINSAMPLEVALUE));

    for mut tv in [
        TagsValue::Bytes(vec![5]),
        TagsValue::Bytes(vec![5, 5]),
        TagsValue::Undefined(vec![5]),
        TagsValue::SBytes(vec![-5]),
        TagsValue::SBytes(vec![-5, -5]),
        TagsValue::Shorts(vec![5]),
        TagsValue::Shorts(vec![5, 5]),
        TagsValue::SShorts(vec![-5]),
        TagsValue::SShorts(vec![-5, -5]),
        TagsValue::Longs(vec![5]),
        TagsValue::Longs(vec![5, 5]),
        TagsValue::Ifds(vec![5]),
        TagsValue::SLongs(vec![-5]),
        TagsValue::SLongs(vec![-5, -5]),
        TagsValue::Long8s(vec![5]),
        TagsValue::Long8s(vec![5, 5]),
        TagsValue::Ifd8s(vec![5]),
        TagsValue::SLong8s(vec![-5]),
        TagsValue::SLong8s(vec![-5, -5]),
        TagsValue::Floats(vec![1.5]),
        TagsValue::Floats(vec![1.5, 1.5]),
        TagsValue::Doubles(vec![2.5]),
        TagsValue::Doubles(vec![2.5, 2.5]),
        TagsValue::Rationals(vec![Rational::new(3, 2)]),
        TagsValue::Rationals(vec![Rational::new(3, 2), Rational::new(3, 2)]),
        TagsValue::SRationals(vec![SRational::new(-3, 2)]),
        TagsValue::SRationals(vec![SRational::new(-3, 2), SRational::new(-3, 2)]),
        TagsValue::Ascii(String::from("a")),
        TagsValue::MultiAscii(vec![String::from("a")]),
    ] {
        assert!(collapse_uniform_per_sample(&mut tv));
    }
    for mut tv in [
        TagsValue::Bytes(vec![5, 6]),
        TagsValue::Undefined(vec![5, 6]),
        TagsValue::SBytes(vec![-5, -6]),
        TagsValue::Shorts(vec![5, 6]),
        TagsValue::SShorts(vec![-5, -6]),
        TagsValue::Longs(vec![5, 6]),
        TagsValue::Ifds(vec![5, 6]),
        TagsValue::SLongs(vec![-5, -6]),
        TagsValue::Long8s(vec![5, 6]),
        TagsValue::Ifd8s(vec![5, 6]),
        TagsValue::SLong8s(vec![-5, -6]),
        TagsValue::Floats(vec![1.5, 2.5]),
        TagsValue::Doubles(vec![2.5, 3.5]),
        TagsValue::Rationals(vec![Rational::new(1, 2), Rational::new(3, 2)]),
        TagsValue::SRationals(vec![SRational::new(-1, 2), SRational::new(-3, 2)]),
    ] {
        assert!(!collapse_uniform_per_sample(&mut tv));
    }

    for (bps_val, expect_ok) in [
        (TagValue::Long(vec![8, 8]), true),
        (TagValue::Ifd(vec![8, 8]), true),
        (TagValue::Long8(vec![8, 8]), true),
        (TagValue::Ifd8(vec![8, 8]), true),
        (TagValue::Long(vec![8, 16]), false),
    ] {
        let mut ifd = Ifd::default();
        ifd.set(ifd_tag::IMAGE_WIDTH, TagValue::Long(vec![4]));
        ifd.set(ifd_tag::IMAGE_LENGTH, TagValue::Long(vec![4]));
        ifd.set(ifd_tag::STRIP_OFFSETS, TagValue::Long(vec![16]));
        ifd.set(ifd_tag::STRIP_BYTE_COUNTS, TagValue::Long(vec![32]));
        ifd.set(ifd_tag::SAMPLES_PER_PIXEL, TagValue::Short(vec![2]));
        ifd.set(ifd_tag::BITS_PER_SAMPLE, bps_val);
        let res = load_ifd_into_state(
            &ifd,
            FieldDomain::Main,
            &opts,
            &mode_r,
            64,
            &mut reg,
            &tracker,
        );
        if expect_ok {
            assert!(res.unwrap().store.has_field(tag_ids::BITSPERSAMPLE));
        } else {
            assert!(res.is_err());
        }
    }

    assert!(
        tag_value_to_codec_option(tag_ids::XRESOLUTION, &TagsValue::Rationals(vec![])).is_none()
    );
    assert!(tag_value_to_codec_option(65402, &TagsValue::SRationals(vec![])).is_none());
    assert!(
        tag_value_to_codec_option(
            tag_ids::XRESOLUTION,
            &TagsValue::Rationals(vec![Rational::new(72, 1)])
        )
        .is_some()
    );
    assert!(
        tag_value_to_codec_option(65402, &TagsValue::SRationals(vec![SRational::new(-3, 2)]))
            .is_some()
    );
    assert!(tag_value_to_codec_option(65405, &TagsValue::SLong8s(vec![-7])).is_some());
    assert!(tag_value_to_codec_option(65405, &TagsValue::SLong8s(vec![])).is_none());
    assert!(
        tag_value_to_codec_option(tag_ids::YCBCRSUBSAMPLING, &TagsValue::Long8s(vec![2, 1]))
            .is_some()
    );
    assert!(
        tag_value_to_codec_option(tag_ids::YCBCRSUBSAMPLING, &TagsValue::Shorts(vec![300, 1]))
            .is_none()
    );
    assert!(
        tag_value_to_codec_option(
            tag_ids::LERC_PARAMETERS,
            &TagsValue::Long8s(vec![u64::from(u32::MAX) + 1, 0])
        )
        .is_none()
    );
}
