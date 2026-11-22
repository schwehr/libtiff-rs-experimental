// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Zero-allocation C99 `printf` / `vsnprintf` formatter over [`VaArgSource`].

use core::ffi::c_void;
use core::fmt::{self, Write as _};

use crate::va_list::VaArgSource;

const MAX_FLOAT_PREC: usize = 350;

/// Errors emitted while parsing or formatting a C format string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatError {
    /// `%n` write-back specifier is unconditionally rejected for memory safety.
    WriteBackForbidden,
    /// Format string ended unexpectedly after `%` or incomplete specifier.
    TruncatedSpecifier,
    /// Unknown conversion specifier byte.
    InvalidSpecifier(u8),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::WriteBackForbidden => f.write_str("C printf `%n` write-back is forbidden"),
            Self::TruncatedSpecifier => f.write_str("truncated C printf conversion specifier"),
            Self::InvalidSpecifier(b) => {
                write!(f, "invalid C printf conversion specifier `{b:#x}`")
            }
        }
    }
}

/// Target C data-model configuration for length modifiers and `%p` NULL display.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrintfConfig {
    /// `true` on LLP64 targets (Windows) where `long` is 32 bits; `false` on LP64.
    pub long_is_32bit: bool,
    /// `true` on Windows (`%p` zero-padded uppercase hex); `false` on Unix (`0x...`/`(nil)`).
    pub alt_windows_ptr: bool,
    /// `true` to accept MSVC/MinGW `I`, `I32`, `I64` length modifiers.
    pub accept_win_i_mod: bool,
}

impl PrintfConfig {
    /// Return configuration matching the current compilation target ABI.
    #[must_use]
    pub const fn native() -> Self {
        Self {
            long_is_32bit: core::mem::size_of::<core::ffi::c_long>() == 4,
            alt_windows_ptr: cfg!(windows),
            accept_win_i_mod: cfg!(windows),
        }
    }
}

impl Default for PrintfConfig {
    fn default() -> Self {
        Self::native()
    }
}

/// Zero-allocation byte destination for streaming C formatting (`snprintf` or `Vec<u8>`).
pub trait ByteSink {
    /// Append raw bytes to the formatted stream.
    fn write_bytes(&mut self, bytes: &[u8]);
    /// Append a single raw byte.
    fn write_byte(&mut self, byte: u8);
    /// Append `count` copies of `byte` (O(1) when bounded destination is full).
    fn write_repeat(&mut self, byte: u8, count: usize);
    /// Total logical byte length produced (independent of destination truncation).
    fn total_len(&self) -> usize;
}

/// Bounded `snprintf`-style sink writing at most `cap.saturating_sub(1)` bytes plus NUL.
pub struct SliceByteSink<'a> {
    buf: &'a mut [u8],
    written: usize,
}

impl<'a> SliceByteSink<'a> {
    /// Wrap a caller buffer for bounded C `vsnprintf` output.
    #[must_use]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, written: 0 }
    }

    /// NUL-terminate `buf` (if non-empty) and return total logical formatted byte length.
    #[must_use]
    pub fn finish(self) -> usize {
        if !self.buf.is_empty() {
            let nul_idx = self.written.min(self.buf.len() - 1);
            self.buf[nul_idx] = 0;
        }
        self.written
    }
}

impl ByteSink for SliceByteSink<'_> {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        let cap = self.buf.len().saturating_sub(1);
        if self.written < cap {
            let avail = cap - self.written;
            let copy_n = bytes.len().min(avail);
            self.buf[self.written..self.written + copy_n].copy_from_slice(&bytes[..copy_n]);
        }
        self.written = self.written.saturating_add(bytes.len());
    }

    #[inline]
    fn write_byte(&mut self, byte: u8) {
        let cap = self.buf.len().saturating_sub(1);
        if self.written < cap {
            self.buf[self.written] = byte;
        }
        self.written = self.written.saturating_add(1);
    }

    #[inline]
    fn write_repeat(&mut self, byte: u8, count: usize) {
        let cap = self.buf.len().saturating_sub(1);
        if self.written < cap && count > 0 {
            let fill_n = count.min(cap - self.written);
            self.buf[self.written..self.written + fill_n].fill(byte);
        }
        self.written = self.written.saturating_add(count);
    }

    #[inline]
    fn total_len(&self) -> usize {
        self.written
    }
}

/// Growable byte vector sink for unbounded internal formatting.
#[derive(Default)]
pub struct VecByteSink(pub Vec<u8>);

impl ByteSink for VecByteSink {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    #[inline]
    fn write_byte(&mut self, byte: u8) {
        self.0.push(byte);
    }

    #[inline]
    fn write_repeat(&mut self, byte: u8, count: usize) {
        if count > 0 {
            let old = self.0.len();
            self.0.resize(old.saturating_add(count), byte);
        }
    }

    #[inline]
    fn total_len(&self) -> usize {
        self.0.len()
    }
}

/// Trait providing bounded, zero-copy C-string reads for `%s`.
pub trait CStrReader {
    /// Borrow bytes from `ptr` stopping at NUL or `max_len`, invoking `cb` with `None` if NULL.
    ///
    /// # Safety
    /// Caller guarantees non-null `ptr` is valid for up to `max_len` bytes or until NUL.
    unsafe fn with_c_bytes(
        &mut self,
        ptr: *const c_void,
        max_len: Option<usize>,
        cb: &mut dyn FnMut(Option<&[u8]>),
    );
}

struct StackWriter<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackWriter<N> {
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl<const N: usize> fmt::Write for StackWriter<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let avail = N.saturating_sub(self.len);
        let take = bytes.len().min(avail);
        self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
        self.len += take;
        Ok(())
    }
}

#[derive(Default)]
struct Flags(u8);

impl Flags {
    const LEFT_ALIGN: u8 = 1 << 0;
    const PLUS: u8 = 1 << 1;
    const SPACE: u8 = 1 << 2;
    const ALT: u8 = 1 << 3;
    const ZERO_PAD: u8 = 1 << 4;

    const fn has(&self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }

    const fn set(&mut self, mask: u8) {
        self.0 |= mask;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LengthMod {
    None,
    Hh,
    H,
    L,
    Ll,
    Z,
}

/// Format C `fmt_bytes` directly into a caller-provided [`ByteSink`] using zero heap allocations
/// for literals, `%s`, `%c`, `%p`, integers, and standard-precision floats.
///
/// # Safety
/// Caller guarantees variadic arguments in `args` and C pointers match the format specifiers.
pub unsafe fn vformat_to_sink(
    fmt_bytes: &[u8],
    args: &mut dyn VaArgSource,
    reader: &mut dyn CStrReader,
    sink: &mut dyn ByteSink,
    cfg: PrintfConfig,
) -> Result<(), FormatError> {
    let mut i = 0;

    while i < fmt_bytes.len() {
        let rem = &fmt_bytes[i..];
        let Some(pct_off) = rem.iter().position(|&b| b == b'%') else {
            sink.write_bytes(rem);
            break;
        };
        if pct_off > 0 {
            sink.write_bytes(&rem[..pct_off]);
            i += pct_off;
        }
        i += 1;
        if i >= fmt_bytes.len() {
            return Err(FormatError::TruncatedSpecifier);
        }
        if fmt_bytes[i] == b'%' {
            sink.write_byte(b'%');
            i += 1;
            continue;
        }

        let mut flags = Flags::default();
        while i < fmt_bytes.len() {
            match fmt_bytes[i] {
                b'-' => flags.set(Flags::LEFT_ALIGN),
                b'+' => flags.set(Flags::PLUS),
                b' ' => flags.set(Flags::SPACE),
                b'#' => flags.set(Flags::ALT),
                b'0' => flags.set(Flags::ZERO_PAD),
                _ => break,
            }
            i += 1;
        }

        let (width, new_i) = parse_width_or_prec(fmt_bytes, i, args);
        i = new_i;
        let width_usize = match width {
            Some(w) if w < 0 => {
                flags.set(Flags::LEFT_ALIGN);
                Some(w.unsigned_abs() as usize)
            }
            Some(w) => Some(w.cast_unsigned() as usize),
            None => None,
        };

        let mut prec: Option<usize> = None;
        if i < fmt_bytes.len() && fmt_bytes[i] == b'.' {
            i += 1;
            let (p, next_i) = parse_width_or_prec(fmt_bytes, i, args);
            i = next_i;
            prec = match p {
                // C99 §7.19.6.1p5: negative `*` precision is treated as omitted (`None`).
                Some(v) if v < 0 => None,
                Some(v) => Some(v.cast_unsigned() as usize),
                // Bare `.` without digits sets precision to `0`.
                None => Some(0),
            };
        }

        let (len_mod, next_i) = parse_length_modifier(fmt_bytes, i, cfg.accept_win_i_mod);
        i = next_i;
        if i >= fmt_bytes.len() {
            return Err(FormatError::TruncatedSpecifier);
        }

        let spec = fmt_bytes[i];
        i += 1;
        match spec {
            b'%' => sink.write_byte(b'%'),
            b'n' => return Err(FormatError::WriteBackForbidden),
            b'd' | b'i' => {
                let val = unsafe { read_signed_arg(args, len_mod, cfg.long_is_32bit) };
                format_signed(sink, val, &flags, width_usize, prec);
            }
            b'u' | b'o' | b'x' | b'X' => {
                let val = unsafe { read_unsigned_arg(args, len_mod, cfg.long_is_32bit) };
                format_unsigned(sink, val, spec, &flags, width_usize, prec);
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let val = unsafe { args.next_f64() };
                format_float(sink, val, spec, &flags, width_usize, prec);
            }
            b'c' => {
                let ch = (unsafe { args.next_i32() }).cast_unsigned() as u8;
                let b = [ch];
                emit_padded(sink, b"", &b, 0, &flags, width_usize, false);
            }
            b's' => {
                let ptr = unsafe { args.next_ptr() };
                unsafe {
                    reader.with_c_bytes(ptr, prec, &mut |opt_bytes| {
                        if let Some(raw) = opt_bytes {
                            let s = match prec {
                                Some(p) if p < raw.len() => &raw[..p],
                                _ => raw,
                            };
                            emit_padded(sink, b"", s, 0, &flags, width_usize, false);
                        } else {
                            let s: &[u8] = match prec {
                                Some(p) if p < 6 => b"",
                                _ => b"(null)",
                            };
                            emit_padded(sink, b"", s, 0, &flags, width_usize, false);
                        }
                    });
                }
            }
            b'p' => {
                let ptr = unsafe { args.next_ptr() };
                format_pointer(sink, ptr, &flags, width_usize, cfg.alt_windows_ptr);
            }
            other => return Err(FormatError::InvalidSpecifier(other)),
        }
    }

    Ok(())
}

/// Format into an owned byte buffer (convenience helper for tests and callers).
///
/// # Safety
/// Caller guarantees variadic argument types in `args` match the format specifiers in `fmt`.
pub unsafe fn vformat_to_bytes(
    fmt_bytes: &[u8],
    args: &mut dyn VaArgSource,
    read_cstr: &mut dyn FnMut(*const c_void) -> Option<String>,
) -> Result<Vec<u8>, FormatError> {
    struct ClosureReader<'a>(&'a mut dyn FnMut(*const c_void) -> Option<String>);
    impl CStrReader for ClosureReader<'_> {
        unsafe fn with_c_bytes(
            &mut self,
            ptr: *const c_void,
            _max_len: Option<usize>,
            cb: &mut dyn FnMut(Option<&[u8]>),
        ) {
            let owned = (self.0)(ptr);
            cb(owned.as_deref().map(str::as_bytes));
        }
    }
    let mut reader = ClosureReader(read_cstr);
    let mut sink = VecByteSink(Vec::with_capacity(fmt_bytes.len()));
    unsafe {
        vformat_to_sink(
            fmt_bytes,
            args,
            &mut reader,
            &mut sink,
            PrintfConfig::native(),
        )
    }?;
    Ok(sink.0)
}

/// Format into an owned UTF-8 lossy `String` (convenience wrapper over [`vformat_to_bytes`]).
///
/// # Safety
/// Caller guarantees variadic argument types in `args` match the format specifiers in `fmt`.
pub unsafe fn vformat_c_printf_with(
    fmt_bytes: &[u8],
    args: &mut dyn VaArgSource,
    read_cstr: &mut dyn FnMut(*const c_void) -> Option<String>,
) -> Result<String, FormatError> {
    let bytes = unsafe { vformat_to_bytes(fmt_bytes, args, read_cstr) }?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

unsafe fn read_signed_arg(args: &mut dyn VaArgSource, m: LengthMod, long_32: bool) -> i64 {
    match m {
        LengthMod::None => i64::from(unsafe { args.next_i32() }),
        LengthMod::Hh => i64::from((unsafe { args.next_i32() }) as i8),
        LengthMod::H => i64::from((unsafe { args.next_i32() }) as i16),
        LengthMod::L if long_32 => i64::from(unsafe { args.next_i32() }),
        LengthMod::L | LengthMod::Ll => unsafe { args.next_i64() },
        LengthMod::Z => (unsafe { args.next_usize() }) as isize as i64,
    }
}

unsafe fn read_unsigned_arg(args: &mut dyn VaArgSource, m: LengthMod, long_32: bool) -> u64 {
    match m {
        LengthMod::None => u64::from(unsafe { args.next_u32() }),
        LengthMod::Hh => u64::from((unsafe { args.next_u32() }) as u8),
        LengthMod::H => u64::from((unsafe { args.next_u32() }) as u16),
        LengthMod::L if long_32 => u64::from(unsafe { args.next_u32() }),
        LengthMod::L | LengthMod::Ll => unsafe { args.next_u64() },
        LengthMod::Z => (unsafe { args.next_usize() }) as u64,
    }
}

fn parse_width_or_prec(
    fmt_bytes: &[u8],
    mut i: usize,
    args: &mut dyn VaArgSource,
) -> (Option<i32>, usize) {
    if i < fmt_bytes.len() && fmt_bytes[i] == b'*' {
        // SAFETY: Caller guarantees `*` width/precision has a matching `c_int` vararg.
        let v = unsafe { args.next_i32() };
        return (Some(v), i + 1);
    }
    let start = i;
    let mut val: u64 = 0;
    while i < fmt_bytes.len() && fmt_bytes[i].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add(u64::from(fmt_bytes[i] - b'0'));
        i += 1;
    }
    if i == start {
        (None, i)
    } else {
        (Some(val.min(i32::MAX as u64) as i32), i)
    }
}

fn parse_length_modifier(fmt_bytes: &[u8], i: usize, accept_win_i: bool) -> (LengthMod, usize) {
    if i >= fmt_bytes.len() {
        return (LengthMod::None, i);
    }
    match fmt_bytes[i] {
        b'h' if i + 1 < fmt_bytes.len() && fmt_bytes[i + 1] == b'h' => (LengthMod::Hh, i + 2),
        b'h' => (LengthMod::H, i + 1),
        b'l' if i + 1 < fmt_bytes.len() && fmt_bytes[i + 1] == b'l' => (LengthMod::Ll, i + 2),
        b'l' => (LengthMod::L, i + 1),
        b'z' | b't' | b'j' => (LengthMod::Z, i + 1),
        b'I' if accept_win_i => {
            if i + 2 < fmt_bytes.len() && &fmt_bytes[i + 1..i + 3] == b"64" {
                (LengthMod::Ll, i + 3)
            } else if i + 2 < fmt_bytes.len() && &fmt_bytes[i + 1..i + 3] == b"32" {
                (LengthMod::None, i + 3)
            } else {
                (LengthMod::Z, i + 1)
            }
        }
        _ => (LengthMod::None, i),
    }
}

fn format_radix_buf(mut val: u64, base: u64, upper: bool, buf: &mut [u8; 32]) -> &[u8] {
    if val == 0 {
        buf[31] = b'0';
        return &buf[31..32];
    }
    let hex_digits: &[u8; 16] = if upper {
        b"0123456789ABCDEF"
    } else {
        b"0123456789abcdef"
    };
    let mut pos = buf.len();
    while val != 0 {
        pos -= 1;
        buf[pos] = hex_digits[(val % base) as usize];
        val /= base;
    }
    &buf[pos..]
}

fn format_signed(
    sink: &mut dyn ByteSink,
    val: i64,
    flags: &Flags,
    width: Option<usize>,
    prec: Option<usize>,
) {
    let prefix: &[u8] = if val < 0 {
        b"-"
    } else if flags.has(Flags::PLUS) {
        b"+"
    } else if flags.has(Flags::SPACE) {
        b" "
    } else {
        b""
    };
    let mag = val.unsigned_abs();
    let mut buf = [0u8; 32];
    let digits = if mag == 0 && prec == Some(0) {
        &[][..]
    } else {
        format_radix_buf(mag, 10, false, &mut buf)
    };
    let zero_prec = prec.map_or(0, |p| p.saturating_sub(digits.len()));
    let allow_zero = flags.has(Flags::ZERO_PAD) && !flags.has(Flags::LEFT_ALIGN) && prec.is_none();
    emit_padded(sink, prefix, digits, zero_prec, flags, width, allow_zero);
}

fn format_unsigned(
    sink: &mut dyn ByteSink,
    val: u64,
    spec: u8,
    flags: &Flags,
    width: Option<usize>,
    prec: Option<usize>,
) {
    let base = match spec {
        b'o' => 8,
        b'x' | b'X' => 16,
        _ => 10,
    };
    let mut buf = [0u8; 32];
    let digits = if val == 0 && prec == Some(0) {
        &[][..]
    } else {
        format_radix_buf(val, base, spec == b'X', &mut buf)
    };
    let zero_prec = prec.map_or(0, |p| p.saturating_sub(digits.len()));
    let prefix: &[u8] = match (flags.has(Flags::ALT), val != 0, spec) {
        (true, true, b'x') => b"0x",
        (true, true, b'X') => b"0X",
        // C99 §7.19.6.1p6: `%#o` guarantees first digit is `'0'`, including `%#.0o` on `0`.
        (true, _, b'o') if zero_prec == 0 && digits.first() != Some(&b'0') => b"0",
        _ => b"",
    };
    let allow_zero = flags.has(Flags::ZERO_PAD) && !flags.has(Flags::LEFT_ALIGN) && prec.is_none();
    emit_padded(sink, prefix, digits, zero_prec, flags, width, allow_zero);
}

fn format_pointer(
    sink: &mut dyn ByteSink,
    ptr: *const c_void,
    flags: &Flags,
    width: Option<usize>,
    windows_style: bool,
) {
    let addr = ptr as usize;
    if addr == 0 && !windows_style {
        emit_padded(sink, b"", b"(nil)", 0, flags, width, false);
        return;
    }
    let mut buf = [0u8; 32];
    let digits = format_radix_buf(addr as u64, 16, windows_style, &mut buf);
    if windows_style {
        let ptr_nibbles = core::mem::size_of::<usize>() * 2;
        let zpad = ptr_nibbles.saturating_sub(digits.len());
        emit_padded(sink, b"", digits, zpad, flags, width, false);
    } else {
        emit_padded(sink, b"0x", digits, 0, flags, width, false);
    }
}

fn format_float_prefix(val: f64, flags: &Flags) -> &'static [u8] {
    if val.is_sign_negative() {
        b"-"
    } else if flags.has(Flags::PLUS) {
        b"+"
    } else if flags.has(Flags::SPACE) {
        b" "
    } else {
        b""
    }
}

fn build_c_exp(
    mantissa: &[u8],
    exp_val: i32,
    upper: bool,
    force_dot: bool,
    strip_zeros: bool,
    out: &mut StackWriter<1024>,
) {
    let mut trim_len = mantissa.len();
    if strip_zeros && mantissa.contains(&b'.') {
        while trim_len > 0 && mantissa[trim_len - 1] == b'0' {
            trim_len -= 1;
        }
        if trim_len > 0 && mantissa[trim_len - 1] == b'.' {
            trim_len -= 1;
        }
    }
    let _ = out.write_str(core::str::from_utf8(&mantissa[..trim_len]).unwrap_or(""));
    if force_dot && !mantissa[..trim_len].contains(&b'.') {
        let _ = out.write_char('.');
    }
    let exp_ch = if upper { 'E' } else { 'e' };
    let sign_ch = if exp_val < 0 { '-' } else { '+' };
    let exp_abs = exp_val.unsigned_abs();
    let _ = write!(out, "{exp_ch}{sign_ch}{exp_abs:02}");
}

fn format_float(
    sink: &mut dyn ByteSink,
    val: f64,
    spec: u8,
    flags: &Flags,
    width: Option<usize>,
    prec: Option<usize>,
) {
    let upper = matches!(spec, b'F' | b'E' | b'G' | b'A');
    let prefix = format_float_prefix(val, flags);
    if !val.is_finite() {
        let label: &[u8] = match (val.is_nan(), upper) {
            (true, true) => b"NAN",
            (true, false) => b"nan",
            (false, true) => b"INF",
            (false, false) => b"inf",
        };
        emit_padded(sink, prefix, label, 0, flags, width, false);
        return;
    }

    let abs = val.abs();
    let allow_zero = flags.has(Flags::ZERO_PAD) && !flags.has(Flags::LEFT_ALIGN);

    if matches!(spec, b'a' | b'A') {
        format_hex_float(sink, abs, prefix, upper, flags, width, prec);
        return;
    }

    let mut scratch = StackWriter::<1024>::new();
    match spec {
        b'f' | b'F' => {
            let dp = prec.unwrap_or(6).min(MAX_FLOAT_PREC);
            let _ = write!(scratch, "{abs:.dp$}");
            if flags.has(Flags::ALT) && !scratch.as_slice().contains(&b'.') {
                let _ = scratch.write_char('.');
            }
            emit_padded(
                sink,
                prefix,
                scratch.as_slice(),
                0,
                flags,
                width,
                allow_zero,
            );
        }
        b'e' | b'E' => {
            let dp = prec.unwrap_or(6).min(MAX_FLOAT_PREC);
            let mut tmp = StackWriter::<1024>::new();
            let _ = write!(tmp, "{abs:.dp$e}");
            let s = tmp.as_slice();
            let e_pos = s.iter().position(|&b| b == b'e').unwrap_or(s.len());
            let exp_val: i32 = core::str::from_utf8(&s[e_pos + 1..])
                .ok()
                .and_then(|t| t.parse().ok())
                .unwrap_or(0);
            build_c_exp(
                &s[..e_pos],
                exp_val,
                upper,
                flags.has(Flags::ALT),
                false,
                &mut scratch,
            );
            emit_padded(
                sink,
                prefix,
                scratch.as_slice(),
                0,
                flags,
                width,
                allow_zero,
            );
        }
        _ => {
            // C99 §7.19.6.1p8 (`%g` / `%G`): determine exponent X from rounded `P - 1` `%e` form.
            let p = prec.unwrap_or(6).clamp(1, MAX_FLOAT_PREC);
            let sci_dp = p - 1;
            let mut sci_tmp = StackWriter::<1024>::new();
            let _ = write!(sci_tmp, "{abs:.sci_dp$e}");
            let s = sci_tmp.as_slice();
            let e_pos = s.iter().position(|&b| b == b'e').unwrap_or(s.len());
            let exp_x: i32 = core::str::from_utf8(&s[e_pos + 1..])
                .ok()
                .and_then(|t| t.parse().ok())
                .unwrap_or(0);

            if exp_x < -4 || i64::from(exp_x) >= p as i64 {
                build_c_exp(
                    &s[..e_pos],
                    exp_x,
                    upper,
                    flags.has(Flags::ALT),
                    !flags.has(Flags::ALT),
                    &mut scratch,
                );
            } else {
                let dec = (i64::from(p as i32) - 1 - i64::from(exp_x))
                    .clamp(0, MAX_FLOAT_PREC as i64)
                    .cast_unsigned() as usize;
                let _ = write!(scratch, "{abs:.dec$}");
                if !flags.has(Flags::ALT) && scratch.as_slice().contains(&b'.') {
                    let mut len = scratch.len;
                    while len > 0 && scratch.buf[len - 1] == b'0' {
                        len -= 1;
                    }
                    if len > 0 && scratch.buf[len - 1] == b'.' {
                        len -= 1;
                    }
                    scratch.len = len;
                } else if flags.has(Flags::ALT) && !scratch.as_slice().contains(&b'.') {
                    let _ = scratch.write_char('.');
                }
            }
            emit_padded(
                sink,
                prefix,
                scratch.as_slice(),
                0,
                flags,
                width,
                allow_zero,
            );
        }
    }
}

fn format_hex_float(
    sink: &mut dyn ByteSink,
    abs: f64,
    prefix: &[u8],
    upper: bool,
    flags: &Flags,
    width: Option<usize>,
    prec: Option<usize>,
) {
    let allow_zero = flags.has(Flags::ZERO_PAD) && !flags.has(Flags::LEFT_ALIGN);
    let bits = abs.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    let (mut lead, mut exp, mut nibs) = if raw_exp == 0 && frac == 0 {
        (0u8, 0i32, 0u64)
    } else if raw_exp == 0 {
        (0u8, -1022, frac)
    } else {
        (1u8, raw_exp - 1023, frac)
    };

    if let Some(p) = prec
        && p < 13
    {
        let shift = (13 - p) * 4;
        let round_bit = 1u64 << (shift - 1);
        let tail_mask = (1u64 << shift) - 1;
        let rem = nibs & tail_mask;
        let mut kept = nibs >> shift;
        if rem > round_bit || (rem == round_bit && (kept & 1) != 0) {
            kept += 1;
            if kept == (1u64 << (p * 4)) {
                kept = 0;
                lead += 1;
                if lead == 2 {
                    lead = 1;
                    exp += 1;
                }
            }
        }
        nibs = kept << shift;
    }

    let hex_digits = if upper {
        b"0123456789ABCDEF"
    } else {
        b"0123456789abcdef"
    };
    let mut full_prefix = [0u8; 4];
    full_prefix[..prefix.len()].copy_from_slice(prefix);
    full_prefix[prefix.len()] = b'0';
    full_prefix[prefix.len() + 1] = if upper { b'X' } else { b'x' };
    let fp_slice = &full_prefix[..prefix.len() + 2];

    let mut body = StackWriter::<64>::new();
    let _ = body.write_char(char::from(b'0' + lead));

    let mut mant = [b'0'; 13];
    let mut last_nz = 0usize;
    for (idx, m) in mant.iter_mut().enumerate() {
        let nib = ((nibs >> ((12 - idx) * 4)) & 0xF) as usize;
        *m = hex_digits[nib];
        if nib != 0 {
            last_nz = idx + 1;
        }
    }
    let emit_n = match prec {
        Some(p) => p,
        None => last_nz,
    };
    if emit_n > 0 || flags.has(Flags::ALT) {
        let _ = body.write_char('.');
        let direct = emit_n.min(13);
        let _ = body.write_str(core::str::from_utf8(&mant[..direct]).unwrap_or(""));
        for _ in 13..emit_n.min(48) {
            let _ = body.write_char('0');
        }
    }
    let p_ch = if upper { 'P' } else { 'p' };
    let s_ch = if exp < 0 { '-' } else { '+' };
    let e_abs = exp.unsigned_abs();
    let _ = write!(body, "{p_ch}{s_ch}{e_abs}");
    emit_padded(sink, fp_slice, body.as_slice(), 0, flags, width, allow_zero);
}

fn emit_padded(
    sink: &mut dyn ByteSink,
    prefix: &[u8],
    body: &[u8],
    zero_prec: usize,
    flags: &Flags,
    width: Option<usize>,
    allow_zero_width: bool,
) {
    let total = prefix
        .len()
        .saturating_add(zero_prec)
        .saturating_add(body.len());
    let pad = width.unwrap_or(0).saturating_sub(total);
    if !flags.has(Flags::LEFT_ALIGN) && !allow_zero_width {
        sink.write_repeat(b' ', pad);
    }
    sink.write_bytes(prefix);
    if !flags.has(Flags::LEFT_ALIGN) && allow_zero_width {
        sink.write_repeat(b'0', pad);
    }
    sink.write_repeat(b'0', zero_prec);
    sink.write_bytes(body);
    if flags.has(Flags::LEFT_ALIGN) {
        sink.write_repeat(b' ', pad);
    }
}
