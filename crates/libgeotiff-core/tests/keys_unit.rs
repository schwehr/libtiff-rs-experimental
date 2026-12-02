// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, edge-case, error-path, and >99% coverage tests for
//! `host`, `simple_tags`, `xtiff`, `geokeys`, and `trans`.

use core::fmt;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use libgeotiff_core::xtiff::ExtendHook;
use libgeotiff_core::{
    CallbackHost, ErrorLevel, GTIFF_TYPE_SIZES, GeoKeyValue, GeoTiff, GeoTiffError, GeoTiffHost,
    KeyEntry, KeyHeader, KeyInfo, MAX_KEYS, MAX_VALUES, MemoryTiffHost, PrintHookChain, RasterType,
    SimpleTagKey, SimpleTagType, SimpleTagValue, SimpleTags, TagData, TagType, TiffDirectoryTarget,
    TiffFieldType, TransformMethod, XtiffExtender, XtiffFieldInfo, active_transform_method,
    format_geotiff_directory, image_to_pcs, image_to_pcs_3d, invert_4x4, pcs_to_image,
    pcs_to_image_3d, pcs_to_pixel_center, pixel_center_to_pcs, print_flags, raster_type, tags,
    xtiff_field_info, xtiff_field_info_with_jpl,
};

#[derive(Default)]
struct DummyTiffTarget {
    fields: Vec<XtiffFieldInfo>,
    events: Vec<&'static str>,
}

impl DummyTiffTarget {
    fn record_prior(&mut self) {
        self.events.push("prior");
    }
}

impl TiffDirectoryTarget for DummyTiffTarget {
    fn merge_field_info(&mut self, fields: &[XtiffFieldInfo]) {
        self.fields.extend_from_slice(fields);
        self.events.push("xtiff");
    }
}

struct FailingHost;
impl GeoTiffHost for FailingHost {
    fn get_tag(&mut self, _tag: u16) -> Result<Option<TagData>, GeoTiffError> {
        Err(GeoTiffError::HostError("read fail".into()))
    }
    fn set_tag(&mut self, _tag: u16, _data: TagData) -> Result<(), GeoTiffError> {
        Err(GeoTiffError::HostError("write fail".into()))
    }
    fn remove_tag(&mut self, _tag: u16) -> Result<bool, GeoTiffError> {
        Err(GeoTiffError::HostError("remove fail".into()))
    }
    fn tag_type(&self, _tag: u16) -> TagType {
        TagType::Unknown
    }
}

struct FailWriter;
impl fmt::Write for FailWriter {
    fn write_str(&mut self, _s: &str) -> fmt::Result {
        Err(fmt::Error)
    }
}

#[test]
fn host_types_data_errors_memory_and_callback() {
    assert_eq!(GTIFF_TYPE_SIZES[0], 0);
    for raw in 1u16..=11 {
        let tt = TagType::from_raw(raw).unwrap();
        assert_eq!(tt.as_u16(), raw);
        assert_eq!(tt.byte_size(), GTIFF_TYPE_SIZES[usize::from(raw)]);
        let _ = format!("{tt:?}");
        let cloned = tt;
        assert_eq!(cloned, tt);
    }
    assert!(TagType::from_raw(0).is_none());
    assert!(TagType::from_raw(12).is_none());

    let tiff_pairs = [
        (1u16, TagType::Byte, 1u16),
        (2, TagType::Ascii, 2),
        (3, TagType::Short, 3),
        (4, TagType::Long, 4),
        (5, TagType::Rational, 5),
        (6, TagType::SByte, 6),
        (8, TagType::SShort, 8),
        (9, TagType::SLong, 9),
        (11, TagType::Float, 11),
        (12, TagType::Double, 12),
        (13, TagType::Long, 4),
        (0, TagType::Unknown, 0),
        (99, TagType::Unknown, 0),
    ];
    for (tiff_t, expected_gt, roundtrip_t) in tiff_pairs {
        let gt = TagType::from_tiff_data_type(tiff_t);
        assert_eq!(gt, expected_gt);
        assert_eq!(gt.to_tiff_data_type(), roundtrip_t);
    }

    let variants = [
        TagData::Byte(vec![1, 2]),
        TagData::Short(vec![3]),
        TagData::Long(vec![4]),
        TagData::Rational(vec![[1, 2]]),
        TagData::from_ascii_str("abc"),
        TagData::from_ascii_str("xyz\0"),
        TagData::Float(vec![1.5]),
        TagData::Double(vec![2.5]),
        TagData::SByte(vec![-1]),
        TagData::SShort(vec![-2]),
        TagData::SLong(vec![-3]),
    ];
    for v in &variants {
        assert!(!v.is_empty());
        assert!(v.count() >= 1);
        let _ = format!("{:?}", v.clone());
        assert_eq!(v, &v.clone());
    }
    assert!(TagData::Byte(vec![]).is_empty());
    assert_eq!(TagData::Short(vec![7]).as_shorts(), Some(&[7][..]));
    assert_eq!(TagData::Byte(vec![7]).as_shorts(), None);
    assert_eq!(TagData::Double(vec![7.0]).as_doubles(), Some(&[7.0][..]));
    assert_eq!(TagData::Byte(vec![7]).as_doubles(), None);
    assert_eq!(
        TagData::from_ascii_str("ab").as_ascii_bytes(),
        Some(&b"ab\0"[..])
    );
    assert_eq!(TagData::Short(vec![1]).as_ascii_bytes(), None);
    assert_eq!(TagData::Byte(vec![1]).tag_type(), TagType::Byte);
    assert_eq!(TagData::Ascii(vec![]).tag_type(), TagType::Ascii);
    assert_eq!(TagData::Long(vec![1]).tag_type(), TagType::Long);
    assert_eq!(
        TagData::Rational(vec![[1, 1]]).tag_type(),
        TagType::Rational
    );
    assert_eq!(TagData::Float(vec![1.0]).tag_type(), TagType::Float);
    assert_eq!(TagData::SByte(vec![1]).tag_type(), TagType::SByte);
    assert_eq!(TagData::SShort(vec![1]).tag_type(), TagType::SShort);
    assert_eq!(TagData::SLong(vec![1]).tag_type(), TagType::SLong);

    // Exercise all GeoTiffError Display/Debug/Clone/PartialEq variants
    let errs = [
        GeoTiffError::InvalidArgument("bad"),
        GeoTiffError::HostError("io".into()),
        GeoTiffError::TypeMismatch {
            expected: TagType::Short,
            actual: TagType::Double,
        },
        GeoTiffError::KeyNotFound(1024),
        GeoTiffError::UnsupportedVersion(2),
        GeoTiffError::TruncatedDirectory {
            len: 2,
            expected_min: 4,
        },
        GeoTiffError::CorruptDirectory("bad".into()),
        GeoTiffError::TooManyKeys {
            count: 101,
            max: 100,
        },
        GeoTiffError::TooManyValues {
            count: 1001,
            max: 1000,
        },
        GeoTiffError::BufferTooSmall {
            required: 10,
            available: 4,
        },
        GeoTiffError::MissingGeoreference,
        GeoTiffError::InsufficientTiepoints(2),
        GeoTiffError::SingularMatrix("det=0"),
        GeoTiffError::NonFiniteValue("nan"),
    ];
    for e in &errs {
        assert!(!e.to_string().is_empty());
        assert_eq!(e, &e.clone());
        let _ = format!("{e:?}");
    }
    assert_eq!(ErrorLevel::Warning, ErrorLevel::Warning);
    assert_ne!(ErrorLevel::Warning, ErrorLevel::Error);
    let _ = format!("{:?}", ErrorLevel::Error);

    // MemoryTiffHost & &mut T forwarding
    let mut mem = MemoryTiffHost::new();
    let mem_ref: &mut MemoryTiffHost = &mut mem;
    assert_eq!(mem_ref.tag_type(33550), TagType::Double);
    let _ = mem_ref;
    assert!(mem.is_empty());
    assert_eq!(mem.tag_type(33550), TagType::Double);
    assert_eq!(mem.tag_type(34263), TagType::Long);
    assert_eq!(mem.tag_type(34735), TagType::Short);
    assert_eq!(mem.tag_type(34737), TagType::Ascii);
    assert_eq!(mem.tag_type(9999), TagType::Unknown);
    mem.set_tag(256, TagData::Long(vec![64])).unwrap();
    assert_eq!(mem.len(), 1);
    assert!(!mem.is_empty());
    assert_eq!(mem.tag_type(256), TagType::Long);
    assert_eq!(mem.get_tag(256).unwrap(), Some(TagData::Long(vec![64])));
    assert!(mem.remove_tag(256).unwrap());
    assert!(!mem.remove_tag(256).unwrap());
    let mem_clone = mem.clone();
    assert_eq!(mem, mem_clone);

    // CallbackHost
    let backing = Rc::new(RefCell::new(BTreeMap::<u16, TagData>::new()));
    let b_get = Rc::clone(&backing);
    let b_set = Rc::clone(&backing);
    let b_rem = Rc::clone(&backing);
    let b_typ = Rc::clone(&backing);
    let mut cb = CallbackHost::new(
        move |tag| Ok(b_get.borrow().get(&tag).cloned()),
        move |tag, data| {
            b_set.borrow_mut().insert(tag, data);
            Ok(())
        },
        move |tag| Ok(b_rem.borrow_mut().remove(&tag).is_some()),
        move |tag| {
            b_typ
                .borrow()
                .get(&tag)
                .map_or(TagType::Unknown, TagData::tag_type)
        },
    );
    cb.set_tag(34735, TagData::Short(vec![1, 1, 0, 0])).unwrap();
    assert_eq!(cb.tag_type(34735), TagType::Short);
    assert!(cb.get_tag(34735).unwrap().is_some());
    assert!(cb.remove_tag(34735).unwrap());
    assert_eq!(cb.tag_type(34735), TagType::Unknown);
}

#[test]
fn simple_tags_all_paths() {
    for raw in 1..=3 {
        let st = SimpleTagType::from_raw(raw).unwrap();
        assert_eq!(st.as_i32(), raw);
        let tt = st.to_tag_type();
        assert_eq!(SimpleTagType::from_tag_type(tt), Some(st));
        let _ = format!("{st:?}");
    }
    assert!(SimpleTagType::from_raw(0).is_none());
    assert!(SimpleTagType::from_raw(4).is_none());
    assert!(SimpleTagType::from_tag_type(TagType::Byte).is_none());

    let svs = [
        SimpleTagValue::Short(vec![1, 2]),
        SimpleTagValue::Double(vec![3.5]),
        SimpleTagValue::Ascii(b"hi\0".to_vec()),
    ];
    for sv in &svs {
        let _ = sv.simple_type();
        let _ = sv.count();
        let td = sv.to_tag_data();
        assert_eq!(SimpleTagValue::from_tag_data(td).unwrap(), *sv);
        let _ = format!("{sv:?}");
    }
    assert!(matches!(
        SimpleTagValue::from_tag_data(TagData::Byte(vec![1])),
        Err(GeoTiffError::TypeMismatch { .. })
    ));

    let mut st = SimpleTags::create();
    st.set_shorts(34735, &[1, 1, 0, 0]).unwrap();
    st.set_doubles(33550, &[10.0, 10.0, 0.0]).unwrap();
    st.set_ascii_bytes(34737, b"abc").unwrap();
    st.set_ascii_cstr(34737, "def").unwrap();
    st.set_ascii_cstr(34737, "ghi\0").unwrap();
    assert_eq!(st.key_count(), 3);
    assert_eq!(st.keys().len(), 3);
    let k0: &SimpleTagKey = &st.keys()[0];
    let _ = format!("{:?}", k0.clone());
    assert_eq!(k0, k0);
    assert_eq!(st.tag_type(34735), TagType::Short);
    assert_eq!(st.tag_type(33550), TagType::Double);
    assert_eq!(st.tag_type(34737), TagType::Ascii);
    assert_eq!(st.tag_type(256), TagType::Unknown);

    assert!(st.get_key(34737).is_some());
    assert!(st.get_key(9999).is_none());
    assert!(st.remove_key(34737));
    assert!(!st.remove_key(34737));

    // Host trait methods on SimpleTags
    GeoTiffHost::set_tag(&mut st, 34736, TagData::Double(vec![1.0])).unwrap();
    assert!(GeoTiffHost::get_tag(&mut st, 34736).unwrap().is_some());
    assert!(GeoTiffHost::remove_tag(&mut st, 34736).unwrap());
    assert!(matches!(
        GeoTiffHost::set_tag(&mut st, 256, TagData::Long(vec![1])),
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Short,
            actual: TagType::Long
        })
    ));
    assert!(matches!(
        GeoTiffHost::set_tag(&mut st, 33550, TagData::Long(vec![1])),
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Double,
            actual: TagType::Long
        })
    ));
    assert!(matches!(
        GeoTiffHost::set_tag(&mut st, 34737, TagData::Byte(vec![1])),
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Ascii,
            actual: TagType::Byte
        })
    ));
}

#[test]
fn xtiff_extender_and_print_hooks() {
    let base = xtiff_field_info();
    assert_eq!(base.len(), 7);
    let with_jpl = xtiff_field_info_with_jpl();
    assert_eq!(with_jpl.len(), 8);
    assert_eq!(with_jpl[3].field_tag, tags::TIFFTAG_JPL_CARTO_IFD);
    assert_eq!(TiffFieldType::Ascii as u16, 2);
    assert_eq!(TiffFieldType::Short as u16, 3);
    assert_eq!(TiffFieldType::Long as u16, 4);
    assert_eq!(TiffFieldType::Double as u16, 12);
    let _ = format!("{:?} {:?}", base[0], TiffFieldType::Double);

    // Chained parent extender + idempotency
    let mut ext = XtiffExtender::default();
    assert!(!ext.is_initialized());
    let prior: ExtendHook = Box::new(|tgt| {
        tgt.merge_field_info(&[]);
    });
    let mut slot = Some(prior);
    assert!(ext.initialize(&mut || slot.take()));
    assert!(ext.is_initialized());
    // Second call must be a no-op
    let mut panic_fn = || panic!("should not be invoked twice");
    assert!(!ext.initialize(&mut panic_fn));

    let mut target = DummyTiffTarget::default();
    ext.extend_directory(&mut target);
    assert_eq!(target.fields.len(), 7);
    assert_eq!(target.events, vec!["xtiff", "xtiff"]);

    // Include JPL without prior
    let mut ext_jpl = XtiffExtender::new(true);
    assert!(ext_jpl.initialize(&mut || None));
    let mut target2 = DummyTiffTarget::default();
    ext_jpl.extend_directory(&mut target2);
    assert_eq!(target2.fields.len(), 8);
    assert_eq!(target2.events, vec!["xtiff"]);
    target2.record_prior();
    assert_eq!(target2.events, vec!["xtiff", "prior"]);

    // Directory print hook formatting across flags
    let mut host = MemoryTiffHost::new();
    assert_eq!(format_geotiff_directory(&mut host, 0).unwrap(), "");
    host.set_tag(
        tags::TIFFTAG_GEOPIXELSCALE,
        TagData::Double(vec![10.0, 20.0, 0.0]),
    )
    .unwrap();
    host.set_tag(
        tags::TIFFTAG_INTERGRAPH_MATRIX,
        TagData::Double(vec![1.0; 4]),
    )
    .unwrap();
    host.set_tag(tags::TIFFTAG_GEOTIEPOINTS, TagData::Double(vec![0.0; 6]))
        .unwrap();
    host.set_tag(tags::TIFFTAG_GEOTRANSMATRIX, TagData::Double(vec![1.0; 16]))
        .unwrap();
    host.set_tag(
        tags::TIFFTAG_GEOKEYDIRECTORY,
        TagData::Short(vec![1, 1, 0, 0]),
    )
    .unwrap();
    host.set_tag(
        tags::TIFFTAG_GEODOUBLEPARAMS,
        TagData::Double(vec![1.5, 2.5]),
    )
    .unwrap();
    host.set_tag(
        tags::TIFFTAG_GEOASCIIPARAMS,
        TagData::Ascii(b"Test|\0".to_vec()),
    )
    .unwrap();

    let full = format_geotiff_directory(
        &mut host,
        print_flags::TIFFPRINT_GEOKEYDIRECTORY | print_flags::TIFFPRINT_GEOKEYPARAMS,
    )
    .unwrap();
    assert!(full.contains("GeoPixelScale: 10.000000,20.000000,0.000000"));
    assert!(full.contains("GeoKeyDirectory: 1,1,0,0"));
    assert!(full.contains("GeoDoubleParams: 1.500000,2.500000"));
    assert!(full.contains("GeoASCIIParams: Test|"));

    let summary = format_geotiff_directory(&mut host, 1).unwrap();
    assert!(summary.contains("GeoKeyDirectory: (4 shorts)"));
    assert!(summary.contains("GeoDoubleParams: (2 doubles)"));
    assert!(summary.contains("GeoASCIIParams: (6 bytes)"));

    // Large doubles use scientific notation instead of 316-byte fixed-point amplification
    let mut big_host = MemoryTiffHost::new();
    big_host
        .set_tag(
            tags::TIFFTAG_GEODOUBLEPARAMS,
            TagData::Double(vec![1.0e308, -1.0e15, f64::NAN]),
        )
        .unwrap();
    let big_dir = format_geotiff_directory(&mut big_host, 0).unwrap();
    assert!(big_dir.contains("1.000000e308,-1.000000e15,NaN"));
    assert!(big_dir.len() < 80);

    // PrintHookChain with prior + no prior + failing cases
    let mut chain_none = PrintHookChain::default();
    let mut buf = String::new();
    chain_none.print_directory(&mut host, &mut buf, 0).unwrap();
    assert!(buf.contains("GeoKeyDirectory: 1,1,0,0"));

    let mut chain_prior =
        PrintHookChain::new(Some(Box::new(|out, _flags| out.write_str("PRIOR\n"))));
    let mut buf2 = String::new();
    chain_prior
        .print_directory(&mut host, &mut buf2, 0)
        .unwrap();
    assert!(buf2.starts_with("PRIOR\n"));

    let mut chain_fail = PrintHookChain::new(Some(Box::new(|_out, _flags| Err(fmt::Error))));
    let mut buf3 = String::new();
    assert!(chain_fail.print_directory(&mut host, &mut buf3, 0).is_err());
    assert!(
        chain_none
            .print_directory(&mut host, &mut FailWriter, 0)
            .is_err()
    );
    assert!(
        chain_none
            .print_directory(&mut FailingHost, &mut buf3, 0)
            .is_err()
    );
    for fail_tag in [34735u16, 34736, 34737] {
        let mut cb_fail = CallbackHost::new(
            move |t| {
                if t == fail_tag {
                    Err(GeoTiffError::HostError("fail tag".into()))
                } else {
                    Ok(None)
                }
            },
            |_, _| Ok(()),
            |_| Ok(false),
            |_| TagType::Unknown,
        );
        assert!(format_geotiff_directory(&mut cb_fail, 0).is_err());
    }
}

#[test]
fn geokeys_crud_validation_and_corrupt_recovery() {
    let logs: Rc<RefCell<Vec<(ErrorLevel, String)>>> = Rc::new(RefCell::new(Vec::new()));
    let logs_cb = Rc::clone(&logs);
    let mut st = SimpleTags::create();
    let mut gt = GeoTiff::new_with_error_handler(
        &mut st,
        Some(Box::new(move |lvl, msg| {
            logs_cb.borrow_mut().push((lvl, msg.to_owned()));
        })),
    )
    .unwrap();

    // Unmodified write is a no-op
    gt.write_keys().unwrap();
    assert!(gt.host().tag_type(34735) == TagType::Short);

    // Version checks
    assert!(matches!(
        gt.set_version_numbers(2, 1, 0),
        Err(GeoTiffError::UnsupportedVersion(2))
    ));
    gt.set_version_1_1().unwrap();
    assert_eq!(gt.directory_info(), ([1, 1, 1], 0));
    gt.set_version_1_0().unwrap();
    assert_eq!(gt.directory_info(), ([1, 1, 0], 0));

    // Set keys of every type & overwrite
    gt.key_set_short(1024, 1).unwrap();
    gt.key_set_shorts(40000, &[10, 20, 30]).unwrap();
    gt.key_set_double(3082, 500_000.0).unwrap();
    gt.key_set_doubles(2062, &[1.0, 2.0, 3.0]).unwrap();
    gt.key_set_ascii(1026, "hello").unwrap();
    gt.key_set_ascii(1026, "updated").unwrap();
    assert_eq!(gt.keys().count(), 5);
    assert_eq!(
        gt.key_info(40000),
        Some(KeyInfo {
            count: 3,
            element_size: 2,
            tag_type: TagType::Short
        })
    );
    assert!(gt.key_info(9999).is_none());

    // Key get variants + error branches
    assert!(matches!(
        gt.key_get(1024, 0, 0),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert!(matches!(
        gt.key_get_short(1024, 0, 0),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert!(matches!(
        gt.key_get_double(3082, 0, 0),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert!(matches!(
        gt.key_get(9999, 0, 1),
        Err(GeoTiffError::KeyNotFound(9999))
    ));
    assert!(matches!(
        gt.key_get_short(9999, 0, 1),
        Err(GeoTiffError::KeyNotFound(9999))
    ));
    assert!(matches!(
        gt.key_get_double(9999, 0, 1),
        Err(GeoTiffError::KeyNotFound(9999))
    ));
    assert!(matches!(
        gt.key_get_ascii_c_buf(9999, &mut []),
        Err(GeoTiffError::KeyNotFound(9999))
    ));
    assert!(matches!(
        gt.key_get_short(40000, 10, 1),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert!(matches!(
        gt.key_get_double(2062, 10, 1),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert!(matches!(
        gt.key_get(40000, 10, 1),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert!(matches!(
        gt.key_get(2062, 10, 1),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert!(matches!(
        gt.key_get(1026, 99, 1),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    assert_eq!(gt.key_get_short(40000, 1, 10).unwrap(), vec![20, 30]);
    assert_eq!(
        gt.key_get(40000, 0, 2).unwrap(),
        GeoKeyValue::Short(vec![10, 20])
    );
    assert_eq!(
        gt.key_get(2062, 1, 5).unwrap(),
        GeoKeyValue::Double(vec![2.0, 3.0])
    );
    assert_eq!(
        gt.key_get(1026, 2, 3).unwrap(),
        GeoKeyValue::Ascii(b"dat".to_vec())
    );
    assert!(matches!(
        gt.key_get_short(1026, 0, 1),
        Err(GeoTiffError::TypeMismatch { .. })
    ));
    assert!(matches!(
        gt.key_get_double(1024, 0, 1),
        Err(GeoTiffError::TypeMismatch { .. })
    ));
    assert!(matches!(
        gt.key_get_ascii(1024),
        Err(GeoTiffError::TypeMismatch { .. })
    ));
    assert!(!logs.borrow().is_empty());

    // ASCII C buf empty vs truncated vs full
    assert_eq!(gt.key_get_ascii_c_buf(1026, &mut []).unwrap(), 8);
    let mut small = [0u8; 4];
    assert_eq!(gt.key_get_ascii_c_buf(1026, &mut small).unwrap(), 4);
    assert_eq!(&small, b"upd\0");
    assert_eq!(gt.key_get_ascii(1026).unwrap(), "updated");

    // Validation errors on key_set_*
    assert!(gt.key_set_shorts(1024, &[]).is_err());
    assert!(gt.key_set_doubles(3082, &[]).is_err());
    assert!(matches!(
        gt.key_set_shorts(40001, &[1; MAX_VALUES + 1]),
        Err(GeoTiffError::TooManyValues { .. })
    ));
    assert!(matches!(
        gt.key_set_doubles(40001, &[1.0; MAX_VALUES + 1]),
        Err(GeoTiffError::TooManyValues { .. })
    ));
    assert!(gt.key_set(1024, GeoKeyValue::Short(vec![])).is_err());
    assert!(gt.key_set(3082, GeoKeyValue::Double(vec![])).is_err());
    assert!(gt.key_set_ascii(1026, "a\0b").is_err());
    assert!(
        gt.key_set(1026, GeoKeyValue::Ascii(b"a\0b".to_vec()))
            .is_err()
    );
    assert!(matches!(
        gt.key_set(40001, GeoKeyValue::Double(vec![0.0; MAX_VALUES + 1])),
        Err(GeoTiffError::TooManyValues { .. })
    ));
    // TYPE_ASCII is bounded by u16::MAX (65535), NOT MAX_VALUES (1000)
    assert!(matches!(
        gt.key_set(40001, GeoKeyValue::Ascii(vec![b'a'; usize::from(u16::MAX)])),
        Err(GeoTiffError::TooManyValues {
            count: 65536,
            max: 65535
        })
    ));
    assert!(matches!(
        gt.key_set_ascii(40001, &"a".repeat(usize::from(u16::MAX))),
        Err(GeoTiffError::TooManyValues {
            count: 65536,
            max: 65535
        })
    ));

    // Zero-alloc borrowed slice & _into getters, key_value, in-place & cross-type overwrites
    assert!(gt.key_value(9999).is_none());
    assert!(matches!(gt.key_value(1024), Some(GeoKeyValue::Short(_))));
    assert_eq!(gt.key_get_short_slice(40000, 1, 2).unwrap(), &[20, 30]);
    assert!(gt.key_get_short_slice(1024, 0, 0).is_err());
    assert!(matches!(
        gt.key_get_short_slice(1026, 0, 1),
        Err(GeoTiffError::TypeMismatch { .. })
    ));
    let mut short_out = [0u16; 2];
    assert_eq!(gt.key_get_short_into(40000, 1, &mut short_out).unwrap(), 2);
    assert_eq!(short_out, [20, 30]);
    assert_eq!(gt.key_get_double_slice(2062, 1, 2).unwrap(), &[2.0, 3.0]);
    assert!(gt.key_get_double_slice(3082, 0, 0).is_err());
    assert!(matches!(
        gt.key_get_double_slice(1024, 0, 1),
        Err(GeoTiffError::TypeMismatch { .. })
    ));
    let mut dbl_out = [0.0f64; 2];
    assert_eq!(gt.key_get_double_into(2062, 1, &mut dbl_out).unwrap(), 2);
    assert_eq!(
        dbl_out.map(f64::to_bits),
        [2.0f64.to_bits(), 3.0f64.to_bits()]
    );
    assert_eq!(gt.key_get_ascii_slice(1026).unwrap(), b"updated");
    assert_eq!(gt.key_get_ascii_bytes(1026).unwrap(), b"updated");
    assert!(matches!(
        gt.key_get_ascii_slice(1024),
        Err(GeoTiffError::TypeMismatch { .. })
    ));

    // In-place & cross-type overwrites + direct key_set + empty ASCII key_get(1026, 0, 1)
    let mut gt_ov = GeoTiff::new(SimpleTags::create()).unwrap();
    gt_ov.key_set(40011, GeoKeyValue::Short(vec![5])).unwrap();
    gt_ov
        .key_set(40012, GeoKeyValue::Double(vec![2.5]))
        .unwrap();
    gt_ov
        .key_set(40013, GeoKeyValue::Ascii(b"direct".to_vec()))
        .unwrap();
    assert_eq!(gt_ov.key_get_short_slice(40011, 0, 1).unwrap(), &[5]);
    assert_eq!(gt_ov.key_get_double_slice(40012, 0, 1).unwrap(), &[2.5]);
    assert_eq!(gt_ov.key_get_ascii_bytes(40013).unwrap(), b"direct");
    gt_ov.key_set_short(40010, 11).unwrap();
    gt_ov.key_set_short(40010, 22).unwrap();
    assert_eq!(gt_ov.key_get_short_slice(40010, 0, 1).unwrap(), &[22]);
    gt_ov.key_set_double(40010, 3.5).unwrap();
    gt_ov.key_set_double(40010, 4.5).unwrap();
    assert_eq!(gt_ov.key_get_double_slice(40010, 0, 1).unwrap(), &[4.5]);
    gt_ov.key_set_ascii(40010, "first").unwrap();
    gt_ov.key_set_ascii(40010, "").unwrap();
    assert_eq!(gt_ov.key_info(40010).unwrap().count, 1);
    assert_eq!(
        gt_ov.key_get(40010, 0, 1).unwrap(),
        GeoKeyValue::Ascii(Vec::new())
    );
    assert!(matches!(
        gt_ov.key_get(40010, 1, 1),
        Err(GeoTiffError::InvalidArgument(_))
    ));
    gt_ov.key_set_short(40010, 99).unwrap();
    assert_eq!(gt_ov.key_get_short_slice(40010, 0, 1).unwrap(), &[99]);

    // Long ASCII (1500 & 65534 bytes) roundtrip + '|' + NUL stripping + unterminated 65535 reject
    let mut gt_long = GeoTiff::new(SimpleTags::create()).unwrap();
    let long_1500 = "x".repeat(1500);
    gt_long.key_set_ascii(1026, &long_1500).unwrap();
    gt_long.write_keys().unwrap();
    let mut gt_long_re = GeoTiff::from_boxed(gt_long.into_host(), None).unwrap();
    assert_eq!(gt_long_re.key_get_ascii(1026).unwrap(), long_1500);

    let mut gt_max_asc = GeoTiff::new(SimpleTags::create()).unwrap();
    let max_65534 = "m".repeat(usize::from(u16::MAX) - 1);
    gt_max_asc.key_set_ascii(1026, &max_65534).unwrap();
    gt_max_asc.write_keys().unwrap();
    let mut gt_max_re = GeoTiff::from_boxed(gt_max_asc.into_host(), None).unwrap();
    assert_eq!(gt_max_re.key_get_ascii(1026).unwrap(), max_65534);

    let mut st_pipe_nul = SimpleTags::create();
    st_pipe_nul
        .set_shorts(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            &[1, 1, 0, 1, 1026, 34737, 7, 0],
        )
        .unwrap();
    st_pipe_nul
        .set_ascii_bytes(tags::TIFFTAG_GEOASCIIPARAMS, b"WGS84|\0")
        .unwrap();
    let mut gt_pn = GeoTiff::new(st_pipe_nul).unwrap();
    assert_eq!(gt_pn.key_get_ascii(1026).unwrap(), "WGS84");

    let mut st_unterm_65535 = SimpleTags::create();
    st_unterm_65535
        .set_shorts(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            &[1, 1, 0, 1, 1026, 34737, u16::MAX, 0],
        )
        .unwrap();
    st_unterm_65535
        .set_ascii_bytes(
            tags::TIFFTAG_GEOASCIIPARAMS,
            &vec![b'z'; usize::from(u16::MAX)],
        )
        .unwrap();
    assert!(matches!(
        GeoTiff::new(st_unterm_65535),
        Err(GeoTiffError::CorruptDirectory(_))
    ));

    // Write, remove all keys, rewrite removes 34735/34736/34737
    gt.write_keys().unwrap();
    assert!(
        gt.host_mut()
            .get_tag(tags::TIFFTAG_GEOKEYDIRECTORY)
            .unwrap()
            .is_some()
    );
    assert!(
        gt.host_mut()
            .get_tag(tags::TIFFTAG_GEODOUBLEPARAMS)
            .unwrap()
            .is_some()
    );
    assert!(
        gt.host_mut()
            .get_tag(tags::TIFFTAG_GEOASCIIPARAMS)
            .unwrap()
            .is_some()
    );

    // Remove doubles and ascii, verify 34736 and 34737 get removed cleanly
    assert!(gt.key_remove(3082));
    assert!(gt.key_remove(2062));
    assert!(gt.key_remove(1026));
    assert!(!gt.key_remove(9999));
    gt.write_keys().unwrap();
    assert!(
        gt.host_mut()
            .get_tag(tags::TIFFTAG_GEODOUBLEPARAMS)
            .unwrap()
            .is_none()
    );
    assert!(
        gt.host_mut()
            .get_tag(tags::TIFFTAG_GEOASCIIPARAMS)
            .unwrap()
            .is_none()
    );

    // Remove remaining short keys -> removes 34735 too
    assert!(gt.key_remove(1024));
    assert!(gt.key_remove(40000));
    gt.write_keys().unwrap();
    assert!(
        gt.host_mut()
            .get_tag(tags::TIFFTAG_GEOKEYDIRECTORY)
            .unwrap()
            .is_none()
    );

    // MAX_KEYS limit = 100
    for i in 0..MAX_KEYS {
        gt.key_set_short(32768 + u16::try_from(i).unwrap(), 1)
            .unwrap();
    }
    assert!(matches!(
        gt.key_set_short(40000, 1),
        Err(GeoTiffError::TooManyKeys { .. })
    ));
    let _host = gt.into_host();

    // Also test write_keys overflow on total doubles > MAX_VALUES and total ASCII > u16::MAX,
    // plus write_keys host write/remove failure propagation via CallbackHost.
    let mut gt_ovf_dbl = GeoTiff::new(SimpleTags::create()).unwrap();
    gt_ovf_dbl.key_set_doubles(40001, &[1.0; 600]).unwrap();
    gt_ovf_dbl.key_set_doubles(40002, &[2.0; 500]).unwrap();
    assert!(matches!(
        gt_ovf_dbl.write_keys(),
        Err(GeoTiffError::TooManyValues { .. })
    ));

    let mut gt_ovf_asc = GeoTiff::new(SimpleTags::create()).unwrap();
    let long_s = "a".repeat(999);
    for i in 0..67u16 {
        gt_ovf_asc.key_set_ascii(40000 + i, &long_s).unwrap();
    }
    assert!(matches!(
        gt_ovf_asc.write_keys(),
        Err(GeoTiffError::TooManyValues { .. })
    ));

    // Write failures via CallbackHost
    let mut gt_fail_set = GeoTiff::new(CallbackHost::new(
        |_| Ok(None),
        |_, _| Err(GeoTiffError::HostError("set err".into())),
        |_| Err(GeoTiffError::HostError("rem err".into())),
        |_| TagType::Unknown,
    ))
    .unwrap();
    gt_fail_set.key_set_short(1024, 1).unwrap();
    assert!(gt_fail_set.write_keys().is_err());

    let mut gt_fail_rem = GeoTiff::new(CallbackHost::new(
        |_| Ok(None),
        |_, _| Ok(()),
        |_| Err(GeoTiffError::HostError("rem err".into())),
        |_| TagType::Unknown,
    ))
    .unwrap();
    gt_fail_rem.key_set_short(1024, 1).unwrap();
    assert!(gt_fail_rem.key_remove(1024));
    assert!(gt_fail_rem.write_keys().is_err());

    // Fails when removing 34736 after writing 34735
    let mut gt_fail_rem_dbl = GeoTiff::new(CallbackHost::new(
        |_| Ok(None),
        |_, _| Ok(()),
        |_| Err(GeoTiffError::HostError("rem dbl err".into())),
        |_| TagType::Unknown,
    ))
    .unwrap();
    gt_fail_rem_dbl.key_set_short(1024, 1).unwrap();
    assert!(gt_fail_rem_dbl.write_keys().is_err());

    // Fails when writing 34736 or 34737
    let mut gt_fail_set_dbl = GeoTiff::new(CallbackHost::new(
        |_| Ok(None),
        |tag, _| {
            if tag == tags::TIFFTAG_GEODOUBLEPARAMS || tag == tags::TIFFTAG_GEOASCIIPARAMS {
                Err(GeoTiffError::HostError("set aux err".into()))
            } else {
                Ok(())
            }
        },
        |_| Ok(false),
        |_| TagType::Unknown,
    ))
    .unwrap();
    gt_fail_set_dbl.key_set_double(3082, 1.0).unwrap();
    assert!(gt_fail_set_dbl.write_keys().is_err());
    let _ = gt_fail_set_dbl.key_remove(3082);
    gt_fail_set_dbl.key_set_ascii(1026, "hi").unwrap();
    assert!(gt_fail_set_dbl.write_keys().is_err());

    // Fails when removing 34737 after writing 34735 and 34736
    let mut gt_fail_rem_asc = GeoTiff::new(CallbackHost::new(
        |_| Ok(None),
        |_, _| Ok(()),
        |tag| {
            if tag == tags::TIFFTAG_GEOASCIIPARAMS {
                Err(GeoTiffError::HostError("rem asc err".into()))
            } else {
                Ok(false)
            }
        },
        |_| TagType::Unknown,
    ))
    .unwrap();
    gt_fail_rem_asc.key_set_double(3082, 1.0).unwrap();
    assert!(gt_fail_rem_asc.write_keys().is_err());

    // Empty ASCII + multi-short > u16::MAX check + empty remove_tag failures + reading 34736/34737 failures
    let mut gt_ovf_short = GeoTiff::new(SimpleTags::create()).unwrap();
    for i in 0..67u16 {
        gt_ovf_short.key_set_shorts(40000 + i, &[7; 1000]).unwrap();
    }
    assert!(matches!(
        gt_ovf_short.write_keys(),
        Err(GeoTiffError::TooManyValues { .. })
    ));

    for fail_tag in [34736u16, 34737] {
        let mut gt_empty_rem = GeoTiff::new(CallbackHost::new(
            |_| Ok(None),
            |_, _| Ok(()),
            move |t| {
                if t == fail_tag {
                    Err(GeoTiffError::HostError("empty rem fail".into()))
                } else {
                    Ok(false)
                }
            },
            |_| TagType::Unknown,
        ))
        .unwrap();
        gt_empty_rem.key_set_short(1024, 1).unwrap();
        assert!(gt_empty_rem.key_remove(1024));
        assert!(gt_empty_rem.write_keys().is_err());
    }

    let mut gt_read_aux_fail = GeoTiff::new(CallbackHost::new(
        |tag| match tag {
            34735 => Ok(Some(TagData::Short(vec![1, 1, 0, 0]))),
            34736 => Err(GeoTiffError::HostError("get 34736 fail".into())),
            _ => Ok(None),
        },
        |_, _| Ok(()),
        |_| Ok(false),
        |_| TagType::Unknown,
    ));
    assert!(gt_read_aux_fail.is_err());
    gt_read_aux_fail = GeoTiff::new(CallbackHost::new(
        |tag| match tag {
            34735 => Ok(Some(TagData::Short(vec![1, 1, 0, 0]))),
            34737 => Err(GeoTiffError::HostError("get 34737 fail".into())),
            _ => Ok(None),
        },
        |_, _| Ok(()),
        |_| Ok(false),
        |_| TagType::Unknown,
    ));
    assert!(gt_read_aux_fail.is_err());

    // Read multi-SHORT from 34735 and raw ASCII without '|' or NUL terminator
    let mut st_multi_raw = SimpleTags::create();
    st_multi_raw
        .set_shorts(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            &[
                1, 1, 0, 2, 1026, 34737, 3, 0, 40000, 34735, 3, 12, 11, 22, 33,
            ],
        )
        .unwrap();
    st_multi_raw
        .set_ascii_bytes(tags::TIFFTAG_GEOASCIIPARAMS, b"raw")
        .unwrap();
    let mut gt_multi_raw = GeoTiff::new(st_multi_raw).unwrap();
    assert_eq!(gt_multi_raw.key_get_ascii(1026).unwrap(), "raw");
    assert_eq!(
        gt_multi_raw.key_get_short(40000, 0, 3).unwrap(),
        vec![11, 22, 33]
    );

    // Non-UTF-8 ASCII bytes in tag -> key_get_ascii returns CorruptDirectory
    let mut st_bad_utf8 = SimpleTags::create();
    st_bad_utf8
        .set_shorts(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            &[1, 1, 0, 1, 1026, 34737, 2, 0],
        )
        .unwrap();
    st_bad_utf8
        .set_ascii_bytes(tags::TIFFTAG_GEOASCIIPARAMS, &[0xFF, b'|', 0])
        .unwrap();
    let mut gt_utf8 = GeoTiff::new(st_bad_utf8).unwrap();
    assert!(matches!(
        gt_utf8.key_get_ascii(1026),
        Err(GeoTiffError::CorruptDirectory(_))
    ));

    // Corrupt / truncated directory recovery tests
    let corrupt_cases: Vec<(&str, Vec<(u16, TagData)>)> = vec![
        (
            "wrong 34735 type",
            vec![(34735, TagData::Double(vec![1.0]))],
        ),
        ("truncated < 4", vec![(34735, TagData::Short(vec![1, 1]))]),
        (
            "unsupported ver",
            vec![(34735, TagData::Short(vec![2, 1, 0, 0]))],
        ),
        (
            "too many keys",
            vec![(34735, TagData::Short(vec![1, 1, 0, 101]))],
        ),
        (
            "truncated entries",
            vec![(34735, TagData::Short(vec![1, 1, 0, 2, 1024, 0, 1, 1]))],
        ),
        (
            "wrong 34736 type",
            vec![
                (34735, TagData::Short(vec![1, 1, 0, 0])),
                (34736, TagData::Short(vec![1])),
            ],
        ),
        (
            "wrong 34737 type",
            vec![
                (34735, TagData::Short(vec![1, 1, 0, 0])),
                (34737, TagData::Short(vec![1])),
            ],
        ),
        (
            "duplicate key",
            vec![(
                34735,
                TagData::Short(vec![1, 1, 0, 2, 1024, 0, 1, 1, 1024, 0, 1, 2]),
            )],
        ),
        (
            "zero count",
            vec![(34735, TagData::Short(vec![1, 1, 0, 1, 1024, 0, 0, 1]))],
        ),
        (
            "inline count != 1",
            vec![(34735, TagData::Short(vec![1, 1, 0, 1, 1024, 0, 2, 1]))],
        ),
        (
            "34735 overlap header",
            vec![(
                34735,
                TagData::Short(vec![1, 1, 0, 1, 40000, 34735, 2, 4, 10, 20]),
            )],
        ),
        (
            "34735 oob",
            vec![(34735, TagData::Short(vec![1, 1, 0, 1, 40000, 34735, 5, 8]))],
        ),
        (
            "missing 34736",
            vec![(34735, TagData::Short(vec![1, 1, 0, 1, 3082, 34736, 1, 0]))],
        ),
        (
            "34736 oob",
            vec![
                (34735, TagData::Short(vec![1, 1, 0, 1, 3082, 34736, 2, 0])),
                (34736, TagData::Double(vec![1.0])),
            ],
        ),
        (
            "missing 34737",
            vec![(34735, TagData::Short(vec![1, 1, 0, 1, 1026, 34737, 2, 0]))],
        ),
        (
            "34737 oob",
            vec![
                (34735, TagData::Short(vec![1, 1, 0, 1, 1026, 34737, 5, 1])),
                (34737, TagData::Ascii(b"hi\0".to_vec())),
            ],
        ),
        (
            "unsupported loc",
            vec![(34735, TagData::Short(vec![1, 1, 0, 1, 1024, 999, 1, 0]))],
        ),
        (
            "u16 overflow offset+count",
            vec![
                (
                    34735,
                    TagData::Short(vec![1, 1, 0, 1, 1026, 34737, 10, 65530]),
                ),
                (34737, TagData::Ascii(b"hi\0".to_vec())),
            ],
        ),
    ];
    for (name, items) in corrupt_cases {
        let mut h = MemoryTiffHost::new();
        for (tag, data) in items {
            h.set_tag(tag, data).unwrap();
        }
        assert!(GeoTiff::new(h).is_err(), "expected error for case {name}");
    }

    // Valid KeyEntry / KeyHeader Debug/Clone/Eq coverage + NUL-terminated ASCII without '|'
    let hdr = KeyHeader {
        version: 1,
        rev_major: 1,
        rev_minor: 0,
        num_keys: 1,
    };
    let ent = KeyEntry {
        key: 1026,
        tiff_tag_location: 34737,
        count: 3,
        value_offset: 0,
    };
    assert_eq!(hdr, hdr.clone());
    assert_eq!(ent, ent.clone());
    let _ = format!("{hdr:?} {ent:?}");

    let mut st_nul = SimpleTags::create();
    st_nul
        .set_shorts(
            tags::TIFFTAG_GEOKEYDIRECTORY,
            &[1, 1, 0, 1, 1026, 34737, 3, 0],
        )
        .unwrap();
    st_nul
        .set_ascii_bytes(tags::TIFFTAG_GEOASCIIPARAMS, b"hi\0")
        .unwrap();
    let mut gt_nul = GeoTiff::new(st_nul).unwrap();
    assert_eq!(gt_nul.key_get_ascii(1026).unwrap(), "hi");

    // Failing host during GeoTiff::new
    assert!(matches!(
        GeoTiff::new(FailingHost),
        Err(GeoTiffError::HostError(_))
    ));
}

#[test]
fn trans_all_methods_3d_pixel_center_and_errors() {
    // 1. Missing georeference & invalid input coords
    let mut empty = SimpleTags::create();
    assert!(matches!(
        image_to_pcs(&mut empty, 0.0, 0.0),
        Err(GeoTiffError::MissingGeoreference)
    ));
    assert!(matches!(
        image_to_pcs(&mut empty, f64::NAN, 0.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));
    assert!(matches!(
        pcs_to_image(&mut empty, f64::INFINITY, 0.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));

    // 2. PixelIsArea vs PixelIsPoint pixel_center helpers
    for rtype in [RasterType::PixelIsArea, RasterType::PixelIsPoint] {
        let mut st = SimpleTags::create();
        st.set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &[10.0, 10.0, 2.0])
            .unwrap();
        st.set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[0.0, 0.0, 0.0, 100.0, 200.0, 50.0],
        )
        .unwrap();
        let mut gt = GeoTiff::new(st).unwrap();
        gt.key_set_short(1025, rtype as u16).unwrap();
        assert_eq!(raster_type(&mut gt), rtype);

        let (px, py) = pixel_center_to_pcs(&mut gt, 0.0, 0.0).unwrap();
        if rtype == RasterType::PixelIsArea {
            assert!((px - 105.0).abs() < 1e-12);
            assert!((py - 195.0).abs() < 1e-12);
        } else {
            assert!((px - 100.0).abs() < 1e-12);
            assert!((py - 200.0).abs() < 1e-12);
        }
        let (col, row) = pcs_to_pixel_center(&mut gt, px, py).unwrap();
        assert!((col - 0.0).abs() < 1e-12);
        assert!((row - 0.0).abs() < 1e-12);

        // 3D scale + tiepoint
        let p3 = image_to_pcs_3d(gt.host_mut(), 1.0, 2.0, 3.0).unwrap();
        assert_eq!(p3, (110.0, 180.0, 56.0));
        let i3 = pcs_to_image_3d(gt.host_mut(), p3.0, p3.1, p3.2).unwrap();
        assert_eq!(i3, (1.0, 2.0, 3.0));
    }

    // 3. 3D scale zero Z error
    let mut st_z0 = SimpleTags::create();
    st_z0
        .set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &[10.0, 10.0, 0.0])
        .unwrap();
    st_z0
        .set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &[0.0; 6])
        .unwrap();
    assert!(matches!(
        pcs_to_image_3d(&mut st_z0, 0.0, 0.0, 0.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));

    // 4. ModelTransformationTag: 3D with row swapping (permutation pivot!), projective, and errors
    let mut st_m3d = SimpleTags::create();
    // Requires row pivoting in invert_4x4 because m[0] == 0!
    let m3d = [
        0.0, 2.0, 0.0, 10.0, //
        3.0, 0.0, 0.0, 20.0, //
        0.0, 0.0, 4.0, 30.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    st_m3d
        .set_doubles(tags::TIFFTAG_GEOTRANSMATRIX, &m3d)
        .unwrap();
    let method = active_transform_method(&mut st_m3d).unwrap();
    let _ = format!("{:?}", method.clone());
    assert_eq!(method, method.clone());
    assert!(matches!(method, TransformMethod::ModelTransformation(_)));
    let p3 = image_to_pcs_3d(&mut st_m3d, 2.0, 5.0, 1.5).unwrap();
    assert_eq!(p3, (20.0, 26.0, 36.0));
    let i3 = pcs_to_image_3d(&mut st_m3d, p3.0, p3.1, p3.2).unwrap();
    assert!((i3.0 - 2.0).abs() < 1e-12);
    assert!((i3.1 - 5.0).abs() < 1e-12);
    assert!((i3.2 - 1.5).abs() < 1e-12);

    // Zero row 4: ignored in 2D affine (GeoTIFF 1.0 §2.6.1 / OGC 1.1 §7.2.4), rejected in 3D homogeneous
    let mut st_w0 = SimpleTags::create();
    st_w0
        .set_doubles(
            tags::TIFFTAG_GEOTRANSMATRIX,
            &[
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
    assert_eq!(image_to_pcs(&mut st_w0, 1.0, 1.0).unwrap(), (1.0, 1.0));
    assert_eq!(pcs_to_image(&mut st_w0, 1.0, 1.0).unwrap(), (1.0, 1.0));
    assert!(matches!(
        image_to_pcs_3d(&mut st_w0, 1.0, 1.0, 1.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));
    // Projective row 4 [1,0,0,1]: ignored in 2D affine, produces w=0 in 3D inverse at X=1
    let mut st_winv = SimpleTags::create();
    st_winv
        .set_doubles(
            tags::TIFFTAG_GEOTRANSMATRIX,
            &[
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                1.0, 0.0, 0.0, 1.0,
            ],
        )
        .unwrap();
    assert_eq!(pcs_to_image(&mut st_winv, 1.0, 0.0).unwrap(), (1.0, 0.0));
    assert!(matches!(
        pcs_to_image_3d(&mut st_winv, 1.0, 0.0, 0.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));

    // Real-world UTM 1m, Web Mercator 1m, WGS84 1e-4 deg, and 3D UTM with z_scale=1e-6
    for (m, px_in, py_in) in [
        (
            [
                1.0,
                0.0,
                0.0,
                500_000.0, //
                0.0,
                -1.0,
                0.0,
                4_500_000.0, //
                0.0,
                0.0,
                0.0,
                0.0, //
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            10.0,
            20.0,
        ),
        (
            [
                1.0,
                0.0,
                0.0,
                -13_600_000.0, //
                0.0,
                -1.0,
                0.0,
                4_500_000.0, //
                0.0,
                0.0,
                0.0,
                0.0, //
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            12.5,
            34.5,
        ),
        (
            [
                1.0e-4, 0.0, 0.0, -122.4, //
                0.0, -1.0e-4, 0.0, 37.7, //
                0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
            100.0,
            250.0,
        ),
    ] {
        let mut h = SimpleTags::create();
        h.set_doubles(tags::TIFFTAG_GEOTRANSMATRIX, &m).unwrap();
        let (px, py) = image_to_pcs(&mut h, px_in, py_in).unwrap();
        let (ix, iy) = pcs_to_image(&mut h, px, py).unwrap();
        assert!((ix - px_in).abs() < 1e-8);
        assert!((iy - py_in).abs() < 1e-8);
    }
    let mut h_3d_utm = SimpleTags::create();
    h_3d_utm
        .set_doubles(
            tags::TIFFTAG_GEOTRANSMATRIX,
            &[
                1.0,
                0.0,
                0.0,
                500_000.0, //
                0.0,
                -1.0,
                0.0,
                4_500_000.0, //
                0.0,
                0.0,
                1.0e-6,
                100.0, //
                0.0,
                0.0,
                0.0,
                1.0,
            ],
        )
        .unwrap();
    let p_3d_utm = image_to_pcs_3d(&mut h_3d_utm, 10.0, 20.0, 30.0).unwrap();
    let i_3d_utm = pcs_to_image_3d(&mut h_3d_utm, p_3d_utm.0, p_3d_utm.1, p_3d_utm.2).unwrap();
    assert!((i_3d_utm.0 - 10.0).abs() < 1e-8);
    assert!((i_3d_utm.1 - 20.0).abs() < 1e-8);
    assert!((i_3d_utm.2 - 30.0).abs() < 1e-8);

    // Singular 2D affine and singular/overflowing 4x4 cases
    let mut st_sing = SimpleTags::create();
    st_sing
        .set_doubles(
            tags::TIFFTAG_GEOTRANSMATRIX,
            &[
                1.0, 2.0, 0.0, 0.0, //
                2.0, 4.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        pcs_to_image(&mut st_sing, 1.0, 1.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));
    assert!(invert_4x4([0.0; 16]).is_err());
    assert!(invert_4x4([f64::NAN; 16]).is_err());
    // Zero row with all non-zero columns
    assert!(matches!(
        invert_4x4([
            0.0, 0.0, 0.0, 0.0, //
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 1.0,
        ]),
        Err(GeoTiffError::SingularMatrix(_))
    ));
    // Rank-deficient non-zero rows and columns
    assert!(matches!(
        invert_4x4([
            1.0, 1.0, 0.0, 0.0, //
            1.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ]),
        Err(GeoTiffError::SingularMatrix(_))
    ));
    // Overflowing inverse entry caught by ensure_all_finite(&inv)
    assert!(matches!(
        invert_4x4([
            1.0e-200, 0.0, 0.0, 1.0e200, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ]),
        Err(GeoTiffError::NonFiniteValue(_))
    ));
    // Zero linear 2x2 matrix + overflowing 2x2 det
    let mut st_zero_2d = SimpleTags::create();
    st_zero_2d
        .set_doubles(tags::TIFFTAG_GEOTRANSMATRIX, &[0.0; 16])
        .unwrap();
    assert!(matches!(
        pcs_to_image(&mut st_zero_2d, 0.0, 0.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));
    let mut st_ovf_det = SimpleTags::create();
    st_ovf_det
        .set_doubles(
            tags::TIFFTAG_GEOTRANSMATRIX,
            &[
                1.0e200, 0.0, 0.0, 0.0, //
                0.0, 1.0e200, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        pcs_to_image(&mut st_ovf_det, 0.0, 0.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));
    // Sub-1e-6 multi-tiepoint affine works without .max(1.0) floor, and extreme tiepoints return NonFiniteValue
    let mut st_sub_tie = SimpleTags::create();
    st_sub_tie
        .set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                1.0e-8, 0.0, 0.0, 1.0e-8, 0.0, 0.0, //
                0.0, 1.0e-8, 0.0, 0.0, 1.0e-8, 0.0,
            ],
        )
        .unwrap();
    let sub_pcs = image_to_pcs(&mut st_sub_tie, 5.0e-9, 5.0e-9).unwrap();
    assert!((sub_pcs.0 - 5.0e-9).abs() < 1e-18);
    let sub_img = pcs_to_image(&mut st_sub_tie, sub_pcs.0, sub_pcs.1).unwrap();
    assert!((sub_img.0 - 5.0e-9).abs() < 1e-18);

    let mut st_inf_mean = SimpleTags::create();
    st_inf_mean
        .set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[
                0.0, 0.0, 0.0, 1.0e308, 1.0e308, 0.0, //
                1.0, 0.0, 0.0, 1.0e308, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, 1.0e308, 0.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        active_transform_method(&mut st_inf_mean),
        Err(GeoTiffError::NonFiniteValue(_))
    ));
    let mut st_inf_coeff = SimpleTags::create();
    st_inf_coeff
        .set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                1.0e-50, 0.0, 0.0, 1.0e260, 0.0, 0.0, //
                0.0, 1.0e-50, 0.0, 0.0, 1.0e260, 0.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        active_transform_method(&mut st_inf_coeff),
        Err(GeoTiffError::NonFiniteValue(_))
    ));

    // 5. Multi-tiepoint least-squares with noisy 5 GCPs + 3D fallback + singular cases
    let mut st_gcp = SimpleTags::create();
    // Slight perturbation on 5th point so residual_rms > 0
    st_gcp
        .set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[
                0.0, 0.0, 0.0, 100.0, 200.0, 0.0, //
                10.0, 0.0, 0.0, 120.0, 205.0, 0.0, //
                0.0, 10.0, 0.0, 110.0, 170.0, 0.0, //
                10.0, 10.0, 0.0, 130.0, 175.0, 0.0, //
                5.0, 5.0, 0.0, 115.2, 187.3, 0.0,
            ],
        )
        .unwrap();
    match active_transform_method(&mut st_gcp).unwrap() {
        TransformMethod::MultiTiepointAffine { residual_rms, .. } => {
            assert!(residual_rms > 0.0);
        }
        other => panic!("unexpected method {other:?}"),
    }
    let (mx, my, mz) = image_to_pcs_3d(&mut st_gcp, 3.0, 4.0, 7.0).unwrap();
    assert_eq!(mz.to_bits(), 7.0f64.to_bits());
    let (ix, iy, iz) = pcs_to_image_3d(&mut st_gcp, mx, my, mz).unwrap();
    assert!((ix - 3.0).abs() < 1e-9);
    assert!((iy - 4.0).abs() < 1e-9);
    assert_eq!(iz.to_bits(), 7.0f64.to_bits());
    assert!(matches!(
        image_to_pcs_3d(&mut st_gcp, 1e308, 1e308, 0.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));

    // Collinear tiepoints -> SingularMatrix
    let mut st_col = SimpleTags::create();
    st_col
        .set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[
                0.0, 0.0, 0.0, 10.0, 20.0, 0.0, //
                1.0, 1.0, 0.0, 11.0, 21.0, 0.0, //
                2.0, 2.0, 0.0, 12.0, 22.0, 0.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        image_to_pcs(&mut st_col, 0.0, 0.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));

    // Non-collinear pixel tiepoints all mapping to constant PCS -> singular inverse
    let mut st_deg = SimpleTags::create();
    st_deg
        .set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[
                0.0, 0.0, 0.0, 10.0, 20.0, 0.0, //
                10.0, 0.0, 0.0, 10.0, 20.0, 0.0, //
                0.0, 10.0, 0.0, 10.0, 20.0, 0.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        pcs_to_image(&mut st_deg, 10.0, 20.0),
        Err(GeoTiffError::SingularMatrix(_))
    ));

    // Insufficient tiepoints (2) and malformed tag shapes/types
    let mut st_2 = SimpleTags::create();
    st_2.set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &[0.0; 12])
        .unwrap();
    assert!(matches!(
        active_transform_method(&mut st_2),
        Err(GeoTiffError::InsufficientTiepoints(2))
    ));

    let bad_tag_cases = [
        (tags::TIFFTAG_GEOTRANSMATRIX, TagData::Short(vec![1])),
        (tags::TIFFTAG_GEOTRANSMATRIX, TagData::Double(vec![1.0; 8])),
        (
            tags::TIFFTAG_GEOTRANSMATRIX,
            TagData::Double(vec![f64::NAN; 16]),
        ),
        (tags::TIFFTAG_GEOPIXELSCALE, TagData::Double(vec![1.0, 2.0])),
        (tags::TIFFTAG_GEOTIEPOINTS, TagData::Double(vec![1.0; 5])),
    ];
    for (tag, data) in bad_tag_cases {
        let mut h = MemoryTiffHost::new();
        h.set_tag(tag, data).unwrap();
        if tag == tags::TIFFTAG_GEOPIXELSCALE {
            h.set_tag(tags::TIFFTAG_GEOTIEPOINTS, TagData::Double(vec![0.0; 6]))
                .unwrap();
        }
        assert!(active_transform_method(&mut h).is_err());
    }

    // Scale ok, tiepoint bad length when both present + NaN values + wrong types
    let mut h_bad_tie = MemoryTiffHost::new();
    h_bad_tie
        .set_tag(
            tags::TIFFTAG_GEOPIXELSCALE,
            TagData::Double(vec![1.0, 1.0, 0.0]),
        )
        .unwrap();
    h_bad_tie
        .set_tag(tags::TIFFTAG_GEOTIEPOINTS, TagData::Double(vec![0.0; 5]))
        .unwrap();
    assert!(active_transform_method(&mut h_bad_tie).is_err());

    let mut h_nan_scale = MemoryTiffHost::new();
    h_nan_scale
        .set_tag(
            tags::TIFFTAG_GEOPIXELSCALE,
            TagData::Double(vec![f64::NAN, 1.0, 0.0]),
        )
        .unwrap();
    h_nan_scale
        .set_tag(tags::TIFFTAG_GEOTIEPOINTS, TagData::Double(vec![0.0; 6]))
        .unwrap();
    assert!(active_transform_method(&mut h_nan_scale).is_err());

    let mut h_nan_tie = MemoryTiffHost::new();
    h_nan_tie
        .set_tag(
            tags::TIFFTAG_GEOPIXELSCALE,
            TagData::Double(vec![1.0, 1.0, 0.0]),
        )
        .unwrap();
    h_nan_tie
        .set_tag(
            tags::TIFFTAG_GEOTIEPOINTS,
            TagData::Double(vec![f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();
    assert!(active_transform_method(&mut h_nan_tie).is_err());

    let mut h_nan_multi = MemoryTiffHost::new();
    h_nan_multi
        .set_tag(
            tags::TIFFTAG_GEOTIEPOINTS,
            TagData::Double(vec![f64::INFINITY; 18]),
        )
        .unwrap();
    assert!(active_transform_method(&mut h_nan_multi).is_err());

    let mut h_wrong_tie = MemoryTiffHost::new();
    h_wrong_tie
        .set_tag(tags::TIFFTAG_GEOTIEPOINTS, TagData::Short(vec![1]))
        .unwrap();
    assert!(active_transform_method(&mut h_wrong_tie).is_err());

    let mut h_wrong_scale = MemoryTiffHost::new();
    h_wrong_scale
        .set_tag(tags::TIFFTAG_GEOPIXELSCALE, TagData::Short(vec![1]))
        .unwrap();
    assert!(active_transform_method(&mut h_wrong_scale).is_err());

    // 3D error paths & overflow-to-infinity output guards
    assert!(active_transform_method(&mut FailingHost).is_err());
    assert!(pcs_to_image(&mut FailingHost, 0.0, 0.0).is_err());
    assert!(image_to_pcs_3d(&mut FailingHost, 0.0, 0.0, 0.0).is_err());
    assert!(pcs_to_image_3d(&mut FailingHost, 0.0, 0.0, 0.0).is_err());
    assert!(image_to_pcs_3d(&mut st_m3d, f64::NAN, 0.0, 0.0).is_err());
    assert!(pcs_to_image_3d(&mut st_m3d, 0.0, f64::NAN, 0.0).is_err());
    assert!(pcs_to_image_3d(&mut st_sing, 0.0, 0.0, 0.0).is_err());
    assert!(pcs_to_image_3d(&mut st_deg, 10.0, 20.0, 0.0).is_err());

    // Overflow to infinity on huge inputs/scales
    let mut st_huge = SimpleTags::create();
    st_huge
        .set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &[1e200, 1e200, 1e200])
        .unwrap();
    st_huge
        .set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &[0.0; 6])
        .unwrap();
    assert!(matches!(
        image_to_pcs(&mut st_huge, 1e200, 1.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));
    assert!(matches!(
        image_to_pcs_3d(&mut st_huge, 1e200, 1.0, 1.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));

    let mut st_tiny = SimpleTags::create();
    st_tiny
        .set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &[1e-200, 1e-200, 1e-200])
        .unwrap();
    st_tiny
        .set_doubles(tags::TIFFTAG_GEOTIEPOINTS, &[0.0; 6])
        .unwrap();
    assert!(matches!(
        pcs_to_image(&mut st_tiny, 1e200, 1.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));
    assert!(matches!(
        pcs_to_image_3d(&mut st_tiny, 1e200, 1.0, 1.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));

    let mut st_huge_mat = SimpleTags::create();
    st_huge_mat
        .set_doubles(
            tags::TIFFTAG_GEOTRANSMATRIX,
            &[
                1e200, 0.0, 0.0, 0.0, //
                0.0, 1e200, 0.0, 0.0, //
                0.0, 0.0, 1e200, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        image_to_pcs_3d(&mut st_huge_mat, 1e200, 0.0, 0.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));
    let mut st_tiny_mat = SimpleTags::create();
    st_tiny_mat
        .set_doubles(
            tags::TIFFTAG_GEOTRANSMATRIX,
            &[
                1e-10, 0.0, 0.0, 0.0, //
                0.0, 1e-10, 0.0, 0.0, //
                0.0, 0.0, 1e-10, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
        )
        .unwrap();
    assert!(matches!(
        pcs_to_image_3d(&mut st_tiny_mat, 1e300, 0.0, 0.0),
        Err(GeoTiffError::NonFiniteValue(_))
    ));

    // Also test non-trivial pcs_to_pixel_center error propagation
    let mut gt_empty = GeoTiff::new(SimpleTags::create()).unwrap();
    assert!(pcs_to_pixel_center(&mut gt_empty, 0.0, 0.0).is_err());
    assert!(pixel_center_to_pcs(&mut gt_empty, 0.0, 0.0).is_err());
}

#[test]
fn native_tiff_file_host_all_variants_and_geotiff_roundtrip() {
    use libgeotiff_core::{GEOTIFF_TIFF_TAGS, GeoKeyValue, TiffFileHost};
    use libtiff_core::{
        ContainerFormat, FieldDomain, FieldInfo, MemIo, OpenOptions, TagValue, TiffDataType,
        TiffFile, tag_ids,
    };

    assert!(GEOTIFF_TIFF_TAGS.contains(&(tags::TIFFTAG_GEOKEYDIRECTORY as u32)));
    let mut tif = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tif.merge_field_info(&[
        FieldInfo::anonymous(65010, TiffDataType::Byte, FieldDomain::Main),
        FieldInfo::anonymous(65011, TiffDataType::Float, FieldDomain::Main),
        FieldInfo::anonymous(65012, TiffDataType::SByte, FieldDomain::Main),
        FieldInfo::anonymous(65013, TiffDataType::SShort, FieldDomain::Main),
        FieldInfo::anonymous(65014, TiffDataType::SLong, FieldDomain::Main),
        FieldInfo::anonymous(65015, TiffDataType::Undefined, FieldDomain::Main),
    ]);
    tif.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tif.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tif.set_field(65015, TagValue::Undefined(vec![7, 8]))
        .unwrap();

    {
        let mut host = TiffFileHost(&mut tif);
        assert_eq!(
            host.get_tag(65015).unwrap(),
            Some(TagData::Byte(vec![7, 8]))
        );
        assert!(host.get_tag(65000).unwrap().is_none());
        assert_eq!(host.tag_type(34735), TagType::Short);

        host.set_tag(65010, TagData::Byte(vec![1, 2])).unwrap();
        assert_eq!(
            host.get_tag(65010).unwrap(),
            Some(TagData::Byte(vec![1, 2]))
        );
        host.set_tag(65011, TagData::Float(vec![1.5])).unwrap();
        assert_eq!(
            host.get_tag(65011).unwrap(),
            Some(TagData::Float(vec![1.5]))
        );
        host.set_tag(65012, TagData::SByte(vec![-3])).unwrap();
        assert_eq!(host.get_tag(65012).unwrap(), Some(TagData::SByte(vec![-3])));
        host.set_tag(65013, TagData::SShort(vec![-42])).unwrap();
        assert_eq!(
            host.get_tag(65013).unwrap(),
            Some(TagData::SShort(vec![-42]))
        );
        host.set_tag(65014, TagData::SLong(vec![-1000])).unwrap();
        assert_eq!(
            host.get_tag(65014).unwrap(),
            Some(TagData::SLong(vec![-1000]))
        );
        host.set_tag(282, TagData::Rational(vec![[96, 1]])).unwrap();
        assert_eq!(
            host.get_tag(282).unwrap(),
            Some(TagData::Rational(vec![[96, 1]]))
        );
        host.set_tag(256, TagData::Long(vec![8])).unwrap();
        assert_eq!(host.get_tag(256).unwrap(), Some(TagData::Long(vec![8])));
        host.set_tag(270, TagData::Ascii(b"geo\0".to_vec()))
            .unwrap();
        assert_eq!(
            host.get_tag(270).unwrap(),
            Some(TagData::Ascii(b"geo\0".to_vec()))
        );
        assert!(host.remove_tag(65015).unwrap());
        assert!(!host.remove_tag(65015).unwrap());

        host.0
            .set_field(
                tag_ids::INKNAMES,
                TagValue::MultiAscii(vec!["C".into(), "M".into()]),
            )
            .unwrap();
        assert!(host.get_tag(333).is_err());
        assert!(
            host.set_tag(256, TagData::Ascii(b"bad\0".to_vec()))
                .is_err()
        );
        // SAFE-S2T05-001: reject non-UTF-8 bytes instead of expanding offsets, and strip at most 1 trailing NUL
        assert!(matches!(
            host.set_tag(
                tags::TIFFTAG_GEOASCIIPARAMS,
                TagData::Ascii(vec![0xFF, b'A', b'|', 0])
            ),
            Err(GeoTiffError::InvalidArgument(_))
        ));
        assert!(
            host.set_tag(
                tags::TIFFTAG_GEOASCIIPARAMS,
                TagData::Ascii(vec![b'A', 0, 0])
            )
            .is_err()
        );
    }

    let mut gtif = GeoTiff::new(TiffFileHost(&mut tif)).unwrap();
    gtif.key_set_short(1024, 1).unwrap();
    gtif.key_set_short(3072, 32610).unwrap();
    gtif.key_set_ascii(1026, "UTM 10N").unwrap();
    gtif.key_set_double(2057, 6_378_137.0).unwrap();
    gtif.write_keys().unwrap();
    drop(gtif);

    let mut gtif2 = GeoTiff::new(TiffFileHost(&mut tif)).unwrap();
    assert_eq!(
        gtif2.key_get(3072, 0, 1),
        Ok(GeoKeyValue::Short(vec![32610]))
    );
    assert_eq!(gtif2.key_get_ascii(1026), Ok(String::from("UTM 10N")));
    let _ = &mut gtif2;
}

#[test]
fn tiff_file_host_preserves_latin1_geoasciiparams_offsets() {
    use libgeotiff_core::TiffFileHost;
    use libtiff_core::{
        ContainerFormat, Ifd, IfdNodeSpec, IfdTagValue, MemIo, TagValue, TiffFile, write_ifd_tree,
    };

    // Write a classic TIFF containing raw Latin-1 0xe9 in GeoAsciiParamsTag (34737):
    // b"R\xe9seau|WGS 84|\0" (key 1026: off=0, cnt=7; key 2049: off=7, cnt=7).
    let mut ifd = Ifd::new();
    ifd.set(256, IfdTagValue::Long(vec![1]));
    ifd.set(257, IfdTagValue::Long(vec![1]));
    ifd.set(258, IfdTagValue::Short(vec![8]));
    ifd.set(259, IfdTagValue::Short(vec![1]));
    ifd.set(273, IfdTagValue::Long(vec![8]));
    ifd.set(279, IfdTagValue::Long(vec![1]));
    ifd.set(
        tags::TIFFTAG_GEOKEYDIRECTORY,
        IfdTagValue::Short(vec![
            1, 1, 0, 2, //
            1026, 34737, 7, 0, //
            2049, 34737, 7, 7,
        ]),
    );
    ifd.set(
        tags::TIFFTAG_GEOASCIIPARAMS,
        IfdTagValue::Ascii(b"R\xe9seau|WGS 84|\0".to_vec()),
    );

    let mut io = MemIo::new();
    write_ifd_tree(
        &mut io,
        ContainerFormat::classic_le(),
        &[IfdNodeSpec {
            ifd,
            ..IfdNodeSpec::default()
        }],
    )
    .unwrap();

    let mut tf = TiffFile::open(io, "r+").unwrap();
    let mut gtif = GeoTiff::new(TiffFileHost(&mut tf)).unwrap();
    assert_eq!(gtif.key_get_ascii_bytes(1026).unwrap(), b"R\xe9seau");
    assert!(gtif.key_get_ascii(1026).is_err());
    assert_eq!(gtif.key_get_ascii(2049).unwrap(), "WGS 84");

    // In-memory TagStore update (no trailing NUL in TagStore) ensures single trailing NUL via TiffFileHost.
    gtif.host_mut()
        .set_tag(
            tags::TIFFTAG_GEOASCIIPARAMS,
            TagData::Ascii(b"WGS 84|\0".to_vec()),
        )
        .unwrap();
    assert_eq!(
        gtif.host_mut()
            .get_tag(tags::TIFFTAG_GEOASCIIPARAMS)
            .unwrap(),
        Some(TagData::Ascii(b"WGS 84|\0".to_vec()))
    );

    // Unsupported TagValue::Long8s error still propagates on get_double_tag_into.
    drop(gtif);
    tf.set_field(65020, TagValue::Long8s(vec![1])).unwrap();
    let mut host = TiffFileHost(&mut tf);
    let mut buf = [0.0; 4];
    assert!(matches!(
        host.get_double_tag_into(65020, &mut buf),
        Err(GeoTiffError::HostError(_))
    ));
}

fn build_latin1_geotiff_bytes(
    format: libtiff_core::ContainerFormat,
    initial_software: Option<&[u8]>,
) -> Vec<u8> {
    use libtiff_core::{Ifd, IfdNodeSpec, IfdTagValue, MemIo, write_ifd_tree};

    let mut ifd = Ifd::new();
    ifd.set(256, IfdTagValue::Long(vec![1]));
    ifd.set(257, IfdTagValue::Long(vec![1]));
    ifd.set(258, IfdTagValue::Short(vec![8]));
    ifd.set(259, IfdTagValue::Short(vec![1]));
    ifd.set(273, IfdTagValue::Long(vec![8]));
    ifd.set(279, IfdTagValue::Long(vec![1]));
    if let Some(sw) = initial_software {
        ifd.set(305, IfdTagValue::Ascii(sw.to_vec()));
    }
    ifd.set(
        tags::TIFFTAG_GEOKEYDIRECTORY,
        IfdTagValue::Short(vec![
            1, 1, 0, 2, //
            1026, 34737, 7, 0, //
            2049, 34737, 7, 7,
        ]),
    );
    ifd.set(
        tags::TIFFTAG_GEOASCIIPARAMS,
        IfdTagValue::Ascii(b"R\xe9seau|WGS 84|\0".to_vec()),
    );

    let mut io = MemIo::new();
    write_ifd_tree(
        &mut io,
        format,
        &[IfdNodeSpec {
            ifd,
            ..IfdNodeSpec::default()
        }],
    )
    .unwrap();
    io.into_vec()
}

fn assert_unrelated_software_edit_preserves_latin1_geoasciiparams(
    format: libtiff_core::ContainerFormat,
    initial_software: Option<&[u8]>,
    new_software: &str,
    use_rewrite: bool,
) {
    use libgeotiff_core::TiffFileHost;
    use libtiff_core::{
        AllocTracker, ContainerFormat, IfdReadOptions, IfdTagValue, MemIo, OpenOptions, TagValue,
        TiffFile, read_ifd_tree, tag_ids,
    };

    let initial = build_latin1_geotiff_bytes(format, initial_software);
    let mut tf = TiffFile::open(MemIo::from_vec(initial), "r+").unwrap();
    tf.set_field(tag_ids::SOFTWARE, TagValue::Ascii(new_software.to_owned()))
        .unwrap();
    if use_rewrite {
        tf.rewrite_directory().unwrap();
    } else {
        tf.checkpoint_directory().unwrap();
    }
    let edited_bytes = tf.into_io().into_vec();

    // Verify exact raw Latin-1 34737 bytes and GeoKeyDirectory offsets on disk after reopening.
    let ro = MemIo::read_only(edited_bytes.clone());
    let (reopened_fmt, first_ifd) = ContainerFormat::read_header(&ro).unwrap();
    assert_eq!(reopened_fmt, format);
    let tracker = AllocTracker::new(&OpenOptions::default());
    let tree = read_ifd_tree(
        &ro,
        reopened_fmt,
        first_ifd,
        &tracker,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(tree.len(), 1);
    assert_eq!(
        tree[0].ifd.get(tags::TIFFTAG_GEOASCIIPARAMS),
        Some(&IfdTagValue::Ascii(b"R\xe9seau|WGS 84|\0".to_vec()))
    );
    assert_eq!(
        tree[0].ifd.get(tags::TIFFTAG_GEOKEYDIRECTORY),
        Some(&IfdTagValue::Short(vec![
            1, 1, 0, 2, //
            1026, 34737, 7, 0, //
            2049, 34737, 7, 7,
        ]))
    );
    let mut expected_sw = new_software.as_bytes().to_vec();
    expected_sw.push(0);
    assert_eq!(
        tree[0].ifd.get(u16::try_from(tag_ids::SOFTWARE).unwrap()),
        Some(&IfdTagValue::Ascii(expected_sw))
    );

    // Reopen through TiffFile + GeoTiff and verify GeoKey ASCII offsets (1026, 2049).
    let mut reopened = TiffFile::open(MemIo::read_only(edited_bytes), "r").unwrap();
    assert_eq!(
        reopened.get_field(tag_ids::SOFTWARE).as_deref(),
        Some(&TagValue::Ascii(new_software.to_owned()))
    );
    assert_eq!(
        reopened.get_raw_ascii_field(tags::TIFFTAG_GEOASCIIPARAMS),
        Some(&b"R\xe9seau|WGS 84|\0"[..])
    );

    let mut gtif = GeoTiff::new(TiffFileHost(&mut reopened)).unwrap();
    assert_eq!(
        gtif.key_get_ascii_bytes(1026).unwrap(),
        b"R\xe9seau".to_vec()
    );
    assert!(gtif.key_get_ascii(1026).is_err());
    assert_eq!(gtif.key_get_ascii_bytes(2049).unwrap(), b"WGS 84".to_vec());
    assert_eq!(gtif.key_get_ascii(2049).unwrap(), "WGS 84");
    assert_eq!(
        gtif.key_info(1026).map(|i| (i.tag_type, i.count)),
        Some((TagType::Ascii, 7))
    );
    assert_eq!(
        gtif.key_info(2049).map(|i| (i.tag_type, i.count)),
        Some((TagType::Ascii, 7))
    );
}

#[test]
fn tiff_file_rewrite_directory_preserves_latin1_geoasciiparams_and_offsets() {
    use libtiff_core::ContainerFormat;

    for format in [
        ContainerFormat::classic_le(),
        ContainerFormat::classic_be(),
        ContainerFormat::bigtiff_le(),
        ContainerFormat::bigtiff_be(),
    ] {
        assert_unrelated_software_edit_preserves_latin1_geoasciiparams(
            format,
            None,
            "edited-software",
            true,
        );
        assert_unrelated_software_edit_preserves_latin1_geoasciiparams(
            format,
            Some(b"init\0"),
            "edit",
            true,
        );
    }
}

#[test]
fn tiff_file_checkpoint_directory_preserves_latin1_geoasciiparams_and_offsets() {
    use libtiff_core::ContainerFormat;

    for format in [
        ContainerFormat::classic_le(),
        ContainerFormat::classic_be(),
        ContainerFormat::bigtiff_le(),
        ContainerFormat::bigtiff_be(),
    ] {
        assert_unrelated_software_edit_preserves_latin1_geoasciiparams(
            format,
            None,
            "edited-software",
            false,
        );
        assert_unrelated_software_edit_preserves_latin1_geoasciiparams(
            format,
            Some(b"init\0"),
            "edit",
            false,
        );
    }
}

#[test]
fn get_double_tag_into_and_key_get_short_first_across_hosts() {
    use libgeotiff_core::TiffFileHost;
    use libtiff_core::{ContainerFormat, MemIo, OpenOptions, TagValue, TiffFile, tag_ids};

    struct InconsistentHost;
    impl GeoTiffHost for InconsistentHost {
        fn get_tag(&mut self, _tag: u16) -> Result<Option<TagData>, GeoTiffError> {
            Ok(None)
        }
        fn get_double_tag_into(
            &mut self,
            tag: u16,
            _out: &mut [f64],
        ) -> Result<Option<usize>, GeoTiffError> {
            Ok((tag == tags::TIFFTAG_GEOTIEPOINTS).then_some(24))
        }
        fn set_tag(&mut self, _tag: u16, _data: TagData) -> Result<(), GeoTiffError> {
            Ok(())
        }
        fn remove_tag(&mut self, _tag: u16) -> Result<bool, GeoTiffError> {
            Ok(false)
        }
        fn tag_type(&self, _tag: u16) -> TagType {
            TagType::Double
        }
    }

    // 1. MemoryTiffHost & &mut T forwarding
    let mut mem = MemoryTiffHost::new();
    mem.set_tag(33550, TagData::Double(vec![10.0, 20.0, 0.0]))
        .unwrap();
    mem.set_tag(34735, TagData::Short(vec![1, 1, 0, 0]))
        .unwrap();
    let mut out2 = [0.0; 2];
    let mut out4 = [0.0; 4];
    let mem_ref: &mut MemoryTiffHost = &mut mem;
    assert_eq!(
        mem_ref.get_double_tag_into(33550, &mut out2).unwrap(),
        Some(3)
    );
    assert_eq!(
        out2.map(f64::to_bits),
        [10.0_f64.to_bits(), 20.0_f64.to_bits()]
    );
    assert_eq!(mem.get_double_tag_into(33550, &mut out4).unwrap(), Some(3));
    assert_eq!(
        [out4[0].to_bits(), out4[1].to_bits(), out4[2].to_bits()],
        [10.0_f64.to_bits(), 20.0_f64.to_bits(), 0.0_f64.to_bits()]
    );
    assert_eq!(mem.get_double_tag_into(33922, &mut out4).unwrap(), None);
    assert!(matches!(
        mem.get_double_tag_into(34735, &mut out4),
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Double,
            actual: TagType::Short
        })
    ));

    // 2. SimpleTags
    let mut st = SimpleTags::create();
    st.set_doubles(33550, &[5.0, 6.0, 0.0]).unwrap();
    st.set_shorts(34735, &[1, 1, 0, 0]).unwrap();
    assert_eq!(st.get_double_tag_into(33550, &mut out2).unwrap(), Some(3));
    assert_eq!(
        out2.map(f64::to_bits),
        [5.0_f64.to_bits(), 6.0_f64.to_bits()]
    );
    assert_eq!(st.get_double_tag_into(33922, &mut out4).unwrap(), None);
    assert!(matches!(
        st.get_double_tag_into(34735, &mut out4),
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Double,
            actual: TagType::Short
        })
    ));

    // 3. CallbackHost (exercises default GeoTiffHost::get_double_tag_into)
    let backing = Rc::new(RefCell::new(BTreeMap::<u16, TagData>::new()));
    backing
        .borrow_mut()
        .insert(33550, TagData::Double(vec![1.0, 2.0, 3.0]));
    backing
        .borrow_mut()
        .insert(34735, TagData::Short(vec![1, 1, 0, 0]));
    let b_get = Rc::clone(&backing);
    let b_typ = Rc::clone(&backing);
    let mut cb = CallbackHost::new(
        move |tag| Ok(b_get.borrow().get(&tag).cloned()),
        |_tag, _data| Ok(()),
        |_tag| Ok(false),
        move |tag| {
            b_typ
                .borrow()
                .get(&tag)
                .map_or(TagType::Unknown, TagData::tag_type)
        },
    );
    assert_eq!(cb.get_double_tag_into(33550, &mut out2).unwrap(), Some(3));
    assert_eq!(
        out2.map(f64::to_bits),
        [1.0_f64.to_bits(), 2.0_f64.to_bits()]
    );
    assert_eq!(cb.get_double_tag_into(33922, &mut out4).unwrap(), None);
    assert!(matches!(
        cb.get_double_tag_into(34735, &mut out4),
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Double,
            actual: TagType::Short
        })
    ));

    // 4. TiffFileHost
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    let mut thost = TiffFileHost(&mut tf);
    thost
        .set_tag(33550, TagData::Double(vec![2.0, 3.0, 0.0]))
        .unwrap();
    thost
        .set_tag(34735, TagData::Short(vec![1, 1, 0, 0]))
        .unwrap();
    assert_eq!(
        thost.get_double_tag_into(33550, &mut out2).unwrap(),
        Some(3)
    );
    assert_eq!(
        out2.map(f64::to_bits),
        [2.0_f64.to_bits(), 3.0_f64.to_bits()]
    );
    assert_eq!(thost.get_double_tag_into(33922, &mut out4).unwrap(), None);
    assert!(matches!(
        thost.get_double_tag_into(34735, &mut out4),
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Double,
            actual: TagType::Short
        })
    ));

    // 5. GeoTiff::key_get_short_first + NaN single tiepoint error precedence + 0-len tiepoints
    let mut gt = GeoTiff::new(SimpleTags::create()).unwrap();
    assert_eq!(gt.key_get_short_first(1025), None);
    gt.key_set_ascii(1025, "bad").unwrap();
    assert_eq!(gt.key_get_short_first(1025), None);
    gt.key_set_short(1025, 2).unwrap();
    assert_eq!(gt.key_get_short_first(1025), Some(2));

    let mut mem_nan1 = MemoryTiffHost::new();
    mem_nan1
        .set_tag(
            tags::TIFFTAG_GEOTIEPOINTS,
            TagData::Double(vec![f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();
    assert!(matches!(
        active_transform_method(&mut mem_nan1),
        Err(GeoTiffError::NonFiniteValue(_))
    ));

    let mut mem_empty_tie = MemoryTiffHost::new();
    mem_empty_tie
        .set_tag(tags::TIFFTAG_GEOTIEPOINTS, TagData::Double(Vec::new()))
        .unwrap();
    assert!(matches!(
        active_transform_method(&mut mem_empty_tie),
        Err(GeoTiffError::CorruptDirectory(_))
    ));

    // Fallback when get_double_tag_into reports >18 doubles and subsequent get_tag returns None
    assert!(matches!(
        active_transform_method(&mut InconsistentHost),
        Err(GeoTiffError::MissingGeoreference)
    ));
}
