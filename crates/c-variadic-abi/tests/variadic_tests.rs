// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for `c-variadic-abi` register-spill cursors, exported trampolines, and C99 `printf`.

#![allow(unsafe_code)]

use core::cell::Cell;
use core::ffi::c_void;
#[cfg(feature = "c-abi-probes")]
use core::ffi::{c_char, c_int};
use std::alloc::{GlobalAlloc, Layout, System};

use c_variadic_abi::printf::{
    ByteSink as _, CStrReader, FormatError, PrintfConfig, SliceByteSink, VecByteSink,
    vformat_c_printf_with, vformat_to_bytes, vformat_to_sink,
};
use c_variadic_abi::trampoline::read_cstr_lossy;
#[cfg(feature = "c-abi-probes")]
use c_variadic_abi::trampoline::{
    libtiff_rs_varargs_probe_2, libtiff_rs_varargs_probe_mixed, libtiff_rs_vsnprintf_probe,
};
use c_variadic_abi::va_list::{
    Aapcs64VaList, FlatStackVaList, SliceVaList, SysVVaList, VaArgSource, VaValue,
};

std::thread_local! {
    static TRACK_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    TRACK_THREAD.with(|a| a.set(true));
    let res = f();
    TRACK_THREAD.with(|a| a.set(false));
    let n = THREAD_ALLOCS.with(Cell::get);
    (res, n)
}

struct SliceCStrReader;

impl CStrReader for SliceCStrReader {
    unsafe fn with_c_bytes(
        &mut self,
        ptr: *const c_void,
        _max_len: Option<usize>,
        cb: &mut dyn FnMut(Option<&[u8]>),
    ) {
        if ptr.is_null() {
            cb(None);
        } else {
            cb(Some(b"tiff"));
        }
    }
}

fn mock_read_cstr(ptr: *const c_void) -> Option<String> {
    let addr = ptr as usize;
    match addr {
        0 => None,
        1 => Some("hello_world".to_owned()),
        2 => Some("café☕".to_owned()),
        _ => Some("ptr".to_owned()),
    }
}

#[test]
fn test_sysv_aapcs64_flat_va_list_layouts() {
    let mut reg_save = [0u64; 22];
    reg_save[2] = 0xDEAD_BEEF_0000_002A;
    reg_save[3] = 0xFFFF_FFFF_FFFF_FFFE;
    reg_save[4] = 0x1122_3344_5566_7788;
    reg_save[5] = 0xABCD_EF01_2345_6789;
    reg_save[6] = 1.5_f64.to_bits();
    reg_save[20] = 2.5_f64.to_bits();

    let overflow = [
        0xCAFE_BABE_0000_0063u64,
        (-1_234_567_890_123_i64).cast_unsigned(),
        3.75_f64.to_bits(),
    ];

    let mut sysv = SysVVaList {
        gp_offset: 16,
        fp_offset: 48,
        overflow_arg_area: overflow.as_ptr().cast::<u8>(),
        reg_save_area: reg_save.as_ptr().cast::<u8>(),
    };
    unsafe {
        assert_eq!(sysv.next_i32(), 42);
        assert_eq!(sysv.next_u32(), (-2i32).cast_unsigned());
        assert_eq!(sysv.next_i64(), 0x1122_3344_5566_7788);
        assert_eq!(sysv.next_u64(), 0xABCD_EF01_2345_6789);
        assert_eq!(sysv.next_i32(), 99);
        assert_eq!(sysv.next_i64(), -1_234_567_890_123_i64);
        assert!((sysv.next_f64() - 1.5).abs() < 1e-12);
        sysv.fp_offset = 160;
        assert!((sysv.next_f64() - 2.5).abs() < 1e-12);
        assert!((sysv.next_f64() - 3.75).abs() < 1e-12);
    }

    let gp_area = [0xDEAD_0000_0000_0007u64, 0x0102_0304_0506_0708u64];
    let vr_area = [4.25_f64.to_bits(), 0u64];
    let aapcs_stack = [0xBEEF_0000_0000_000Bu64, 9.5_f64.to_bits(), 0x1234u64];
    let mut aapcs = Aapcs64VaList {
        stack: aapcs_stack.as_ptr().cast::<u8>(),
        gr_top: unsafe { gp_area.as_ptr().add(2).cast::<u8>() },
        vr_top: unsafe { vr_area.as_ptr().add(2).cast::<u8>() },
        gr_offs: -16,
        vr_offs: -16,
    };
    unsafe {
        assert_eq!(aapcs.next_i32(), 7);
        assert_eq!(aapcs.next_i64(), 0x0102_0304_0506_0708);
        assert_eq!(aapcs.next_i32(), 11);
        assert!((aapcs.next_f64() - 4.25).abs() < 1e-12);
        assert!((aapcs.next_f64() - 9.5).abs() < 1e-12);
        assert_eq!(aapcs.next_usize(), 0x1234);
    }

    let flat_slots = [
        0xAAAA_0000_FFFF_FF9Cu64,
        0x1111_2222_3333_4444u64,
        6.5_f64.to_bits(),
    ];
    let mut flat = FlatStackVaList {
        cursor: flat_slots.as_ptr().cast::<u8>(),
    };
    unsafe {
        assert_eq!(flat.next_i32(), -100);
        assert_eq!(flat.next_i64(), 0x1111_2222_3333_4444);
        assert!((flat.next_f64() - 6.5).abs() < 1e-12);
    }
}

#[test]
fn test_slice_va_list_conversions() {
    let vals = [
        VaValue::I32(-5),
        VaValue::I64(100),
        VaValue::U64(200),
        VaValue::F64(3.5),
        VaValue::Ptr(0x40),
        VaValue::I32(7),
        VaValue::I64(-8),
        VaValue::U64(9),
        VaValue::F64(1.25),
        VaValue::Ptr(0x50),
        VaValue::F64(2.5),
        VaValue::I32(4),
        VaValue::I64(5),
        VaValue::U64(6),
        VaValue::Ptr(7),
    ];
    let mut s = SliceVaList::new(&vals);
    unsafe {
        assert_eq!(s.next_i32(), -5);
        assert_eq!(s.next_i32(), 100);
        assert_eq!(s.next_i32(), 200);
        assert_eq!(s.next_i32(), 3);
        assert_eq!(s.next_i32(), 0x40);
        assert_eq!(s.next_i64(), 7);
        assert_eq!(s.next_i64(), -8);
        assert_eq!(s.next_i64(), 9);
        assert_eq!(s.next_i64(), 1);
        assert_eq!(s.next_i64(), 0x50);
        assert!((s.next_f64() - 2.5).abs() < 1e-12);
        assert!((s.next_f64() - 4.0).abs() < 1e-12);
        assert!((s.next_f64() - 5.0).abs() < 1e-12);
        assert!((s.next_f64() - 6.0).abs() < 1e-12);
        assert!((s.next_f64() - 7.0).abs() < 1e-12);
    }
}

#[test]
fn test_printf_all_specifiers_and_c99_conformance() {
    let args = [
        VaValue::I32(-42),
        VaValue::I32(7),
        VaValue::I32(-5),
        VaValue::I32(9),
        VaValue::U64(0xdead),
        VaValue::U64(0o755),
        VaValue::U64(0xBEEF),
        VaValue::U64(0),
        VaValue::Ptr(1),
        VaValue::Ptr(2),
        VaValue::Ptr(0),
        VaValue::Ptr(0x1234),
        VaValue::Ptr(0),
        VaValue::I32(b'A' as i32),
        VaValue::I32(0x123),
        VaValue::I32(-1),
        VaValue::I64(42),
        VaValue::U64(99),
        VaValue::I32(10),
        VaValue::I32(3),
        VaValue::I32(7),
        VaValue::Ptr(9),
    ];
    let mut src = SliceVaList::new(&args);
    let fmt = b"int=%+05d sp=% d negw=%*d pct=%% %5% hex=%#x oct=%#o HEX=%#X z=%zu s1=%s s2=%.5s s3=%s p1=%p p2=%p c=%-3c hh=%hhd h=%hd ll=%lld zu=%zu star=%*.*d s4=%s";
    let res = unsafe { vformat_c_printf_with(fmt, &mut src, &mut mock_read_cstr) }.unwrap();
    assert_eq!(
        res,
        "int=-0042 sp= 7 negw=9     pct=% % hex=0xdead oct=0755 HEX=0XBEEF z=0 s1=hello_world s2=café s3=(null) p1=0x1234 p2=(nil) c=A   hh=35 h=-1 ll=42 zu=99 star=       007 s4=ptr"
    );

    let args2 = [
        VaValue::I32(0),
        VaValue::U64(0),
        VaValue::U64(0),
        VaValue::U64(8),
        VaValue::I32(5),
        VaValue::I32(4),
        VaValue::U64(7),
        VaValue::U64(0x2a),
        VaValue::U64(0x2b),
        VaValue::I32(12),
        VaValue::I32(13),
        VaValue::I32(7),
        VaValue::I32(14),
        VaValue::U64(9),
        VaValue::U64(9),
        VaValue::U64(9),
    ];
    let mut src2 = SliceVaList::new(&args2);
    let fmt2 = b"%.0d|%.0u|%#.0o|%#.4o|%04i|%-5i|%lX|%jX|%hhu|%hu|%.3d|%.*d|%04u|%-04u|%04.2u";
    let res2 = unsafe { vformat_c_printf_with(fmt2, &mut src2, &mut mock_read_cstr) }.unwrap();
    assert_eq!(
        res2,
        "||0|0010|0005|4    |7|2A|43|12|013|0000014|0009|9   |  09"
    );

    // Bare `.` precision (Some(0)) and signed `%zd` / `%ti`
    let mut zsrc_i = SliceVaList::new(&[
        VaValue::F64(3.0),
        VaValue::I32(0),
        VaValue::I64(-42),
        VaValue::I64(17),
    ]);
    assert_eq!(
        unsafe { vformat_c_printf_with(b"%.f|%.d|%zd|%ti", &mut zsrc_i, &mut mock_read_cstr) }
            .unwrap(),
        "3||-42|17"
    );

    // Byte-exact preservation of raw Latin-1 / arbitrary UTF-8 bytes & NULL %s precision < 6
    let latin1 = b"caf\xe9=%c";
    let mut b_src = SliceVaList::new(&[VaValue::I32(0xE9), VaValue::Ptr(0)]);
    let raw_bytes =
        unsafe { vformat_to_bytes(b"caf\xe9=%c|%.3s", &mut b_src, &mut mock_read_cstr) }.unwrap();
    assert_eq!(latin1[3], 0xE9);
    assert_eq!(raw_bytes, b"caf\xe9=\xe9|");
    assert_eq!(
        unsafe { vformat_to_bytes(b"%n", &mut SliceVaList::new(&[]), &mut mock_read_cstr) },
        Err(FormatError::WriteBackForbidden)
    );

    // Float formats including +/-/space, alt `#`, zero-pad, e/E/g/G (post-rounding), a/A, Inf/NaN
    let fargs = [
        VaValue::F64(3.5),
        VaValue::F64(1.5),
        VaValue::F64(1234.5),
        VaValue::F64(0.000_012),
        VaValue::F64(1_234_567.0),
        VaValue::F64(12.5),
        VaValue::F64(123_456.0),
        VaValue::F64(999_999.5),
        VaValue::F64(f64::INFINITY),
        VaValue::F64(-f64::INFINITY),
        VaValue::F64(f64::NAN),
        VaValue::F64(f64::NAN),
        VaValue::F64(-1.5),
        VaValue::F64(2.5),
        VaValue::I32(42),
        VaValue::F64(1.0),
        VaValue::F64(0.0),
        VaValue::F64(f64::MIN_POSITIVE / 2.0),
        VaValue::F64(1.999_999_999_999_999_8),
        VaValue::F64(1.5),
        VaValue::F64(1.09375),
        VaValue::F64(1.0),
    ];
    let mut fsrc = SliceVaList::new(&fargs);
    let ffmt =
        b"%+#08.0f|%#.0e|%.2E|%g|%G|%g|%#g|%g|%+F|%f|%G|% f|%f|% f|%+d|%011a|%#a|%a|%.0A|%.16A|%.1a|%.1a";
    let fres = unsafe { vformat_c_printf_with(ffmt, &mut fsrc, &mut mock_read_cstr) }.unwrap();
    assert_eq!(
        fres,
        "+000004.|2.e+00|1.23E+03|1.2e-05|1.23457E+06|12.5|123456.|1e+06|+INF|-inf|NAN| nan|-1.500000| 2.500000|+42|0x000001p+0|0x0.p+0|0x0.8p-1022|0X1P+1|0X1.8000000000000000P+0|0x1.2p+0|0x1.0p+0"
    );

    // Zero float with %g and `%#.0f` / `%#.6g` edge cases, plus huge precision cap safety (SAFE-S0-T05-004)
    let mut zsrc = SliceVaList::new(&[
        VaValue::F64(0.0),
        VaValue::I32(i32::MAX),
        VaValue::F64(1e-4),
    ]);
    let zres =
        unsafe { vformat_c_printf_with(b"%g|%.*g", &mut zsrc, &mut mock_read_cstr) }.unwrap();
    assert!(zres.starts_with("0|0.0001"));

    // Negative `.*` precision is omitted per C99 §7.19.6.1p5 (keeps default 6 decimal digits)
    let mut neg_prec = SliceVaList::new(&[VaValue::I32(-3), VaValue::F64(7.25)]);
    assert_eq!(
        unsafe { vformat_c_printf_with(b"%.*f", &mut neg_prec, &mut mock_read_cstr) }.unwrap(),
        "7.250000"
    );

    // Errors and Error Display substrings
    assert_eq!(
        unsafe { vformat_c_printf_with(b"%12", &mut SliceVaList::new(&[]), &mut mock_read_cstr) },
        Err(FormatError::TruncatedSpecifier)
    );
    assert_eq!(
        unsafe { vformat_c_printf_with(b"%", &mut SliceVaList::new(&[]), &mut mock_read_cstr) },
        Err(FormatError::TruncatedSpecifier)
    );
    assert_eq!(
        unsafe { vformat_c_printf_with(b"%ll", &mut SliceVaList::new(&[]), &mut mock_read_cstr) },
        Err(FormatError::TruncatedSpecifier)
    );
    assert_eq!(
        unsafe { vformat_c_printf_with(b"%q", &mut SliceVaList::new(&[]), &mut mock_read_cstr) },
        Err(FormatError::InvalidSpecifier(b'q'))
    );
    assert!(FormatError::WriteBackForbidden.to_string().contains("%n"));
    assert!(
        FormatError::TruncatedSpecifier
            .to_string()
            .contains("truncated")
    );
    assert!(
        FormatError::InvalidSpecifier(b'q')
            .to_string()
            .contains("0x71")
    );

    // Explicit PrintfConfig::default(), ByteSink::total_len(), and Windows LLP64 config tests
    assert_eq!(PrintfConfig::default(), PrintfConfig::native());
    let win_cfg = PrintfConfig {
        long_is_32bit: true,
        alt_windows_ptr: true,
        accept_win_i_mod: true,
    };
    let mut win_args = SliceVaList::new(&[
        VaValue::I32(-7),
        VaValue::U64(0xFFFF_FFFF_0000_000Au64),
        VaValue::Ptr(0),
        VaValue::Ptr(0xAB),
        VaValue::U64(999_999_999_999),
        VaValue::I32(-5),
        VaValue::U64(77),
    ]);
    let mut win_sink = VecByteSink::default();
    let mut win_reader = SliceCStrReader;
    unsafe {
        vformat_to_sink(
            b"%ld|%lu|%p|%p|%I64u|%I32d|%Iu",
            &mut win_args,
            &mut win_reader,
            &mut win_sink,
            win_cfg,
        )
        .unwrap();
    }
    assert_eq!(win_sink.total_len(), win_sink.0.len());
    assert_eq!(
        String::from_utf8(win_sink.0).unwrap(),
        "-7|10|0000000000000000|00000000000000AB|999999999999|-5|77"
    );

    // Verify `read_cstr_lossy`
    let raw_c = c"libtiff";
    unsafe {
        assert_eq!(read_cstr_lossy(core::ptr::null()), None);
        assert_eq!(
            read_cstr_lossy(raw_c.as_ptr().cast::<c_void>()),
            Some("libtiff".to_owned())
        );
    }
}

#[cfg(feature = "c-abi-probes")]
#[test]
fn test_exported_trampolines_and_zero_heap_allocations() {
    let vprobe: unsafe extern "C" fn(u32, u32, ...) -> f64 = unsafe {
        core::mem::transmute(libtiff_rs_varargs_probe_2 as unsafe extern "C" fn() -> f64)
    };
    let mp: unsafe extern "C" fn(u32, u32, ...) -> i64 = unsafe {
        core::mem::transmute(libtiff_rs_varargs_probe_mixed as unsafe extern "C" fn() -> i64)
    };
    let vsnp: unsafe extern "C" fn(*mut c_char, usize, *const c_char, ...) -> c_int = unsafe {
        core::mem::transmute(libtiff_rs_vsnprintf_probe as unsafe extern "C" fn() -> c_int)
    };

    let sum = unsafe {
        vprobe(
            10, 10, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32, 8i32, 9i32, 10i32, 0.5f64, 1.5f64,
            2.5f64, 3.5f64, 4.5f64, 5.5f64, 6.5f64, 7.5f64, 8.5f64, 9.5f64,
        )
    };
    assert!((sum - 105.0).abs() < 1e-12);

    let x: i32 = 42;
    let y: i32 = -7;
    let mixed = unsafe {
        mp(
            2,
            3,
            10i32,
            20i32,
            &raw const x,
            core::ptr::null::<i32>(),
            &raw const y,
        )
    };
    assert_eq!(mixed, 65);

    // Assert ZERO heap allocations via exported vsnprintf trampoline, even with width 50_000_000 & %.5s
    let mut buf1 = [0u8; 64];
    let mut buf2 = [0u8; 16];
    let long_s = c"abcdefghijklmnopqrstuvwxyz";
    let ((n1, n2), allocs) = count_allocs(|| unsafe {
        let a = vsnp(
            buf1.as_mut_ptr().cast::<c_char>(),
            buf1.len(),
            c"msg: %s err=%d fp=%.3f tail=%.5s".as_ptr(),
            c"tiff".as_ptr(),
            -12i32,
            3.5f64,
            long_s.as_ptr(),
        );
        let b = vsnp(
            buf2.as_mut_ptr().cast::<c_char>(),
            buf2.len(),
            c"%*d".as_ptr(),
            50_000_000i32,
            1i32,
        );
        (a, b)
    });
    assert_eq!(allocs, 0, "vsnprintf must perform 0 heap allocations");
    assert_eq!(n1, 37);
    assert_eq!(&buf1[..38], b"msg: tiff err=-12 fp=3.500 tail=abcde\0");
    assert_eq!(n2, 50_000_000);
    assert_eq!(&buf2, b"               \0");

    // NULL fmt and bad %n via FFI
    unsafe {
        assert_eq!(
            vsnp(buf2.as_mut_ptr().cast::<c_char>(), 16, core::ptr::null()),
            -1
        );
        assert_eq!(
            vsnp(buf2.as_mut_ptr().cast::<c_char>(), 16, c"%n".as_ptr()),
            -1
        );
        assert_eq!(vsnp(core::ptr::null_mut(), 0, c"%d".as_ptr(), 123i32), 3);
    }
}

#[test]
fn test_slice_byte_sink_total_len() {
    let ((total0, total1, fin), allocs) = count_allocs(|| {
        let mut empty = [];
        let mut empty_sink = SliceByteSink::new(&mut empty);
        let t0 = empty_sink.total_len();
        empty_sink.write_byte(b'x');
        let t1 = empty_sink.total_len();
        (t0, t1, empty_sink.finish())
    });
    assert_eq!(allocs, 0);
    assert_eq!(total0, 0);
    assert_eq!(total1, 1);
    assert_eq!(fin, 1);
}
