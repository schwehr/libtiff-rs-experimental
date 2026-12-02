// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Platform-accurate `va_list` argument cursors and safe slice-backed mocks.

use core::ffi::c_void;

/// Abstract source of C variadic arguments following default C promotions.
pub trait VaArgSource {
    /// Read a C `int` (or promoted `uint16_t` / `int16_t` / `uint8_t` / `int8_t`).
    ///
    /// # Safety
    /// Caller must ensure the underlying variadic argument list holds a compatible scalar slot.
    unsafe fn next_i32(&mut self) -> i32;

    /// Read a C `unsigned int` (or promoted unsigned 8/16-bit argument).
    ///
    /// # Safety
    /// Caller must ensure the underlying variadic argument list holds a compatible scalar slot.
    #[inline]
    unsafe fn next_u32(&mut self) -> u32 {
        // SAFETY: Caller guarantees the variadic argument list holds a compatible 32-bit slot.
        let val = unsafe { self.next_i32() };
        val.cast_unsigned()
    }

    /// Read a C `int64_t` / `long long` (or 64-bit `long`).
    ///
    /// # Safety
    /// Caller must ensure the underlying variadic argument list holds a compatible 64-bit slot.
    unsafe fn next_i64(&mut self) -> i64;

    /// Read a C `uint64_t` / `unsigned long long`.
    ///
    /// # Safety
    /// Caller must ensure the underlying variadic argument list holds a compatible 64-bit slot.
    #[inline]
    unsafe fn next_u64(&mut self) -> u64 {
        // SAFETY: Caller guarantees the variadic argument list holds a compatible 64-bit slot.
        let val = unsafe { self.next_i64() };
        val.cast_unsigned()
    }

    /// Read a C `double` (or default-promoted `float`).
    ///
    /// # Safety
    /// Caller must ensure the underlying variadic argument list holds a floating-point slot.
    unsafe fn next_f64(&mut self) -> f64;

    /// Read a pointer-sized unsigned integer (`size_t` / `uintptr_t`).
    ///
    /// # Safety
    /// Caller must ensure the underlying variadic argument list holds a pointer-sized slot.
    #[inline]
    unsafe fn next_usize(&mut self) -> usize {
        // SAFETY: Caller guarantees the variadic argument list holds a pointer-sized slot.
        let val = unsafe { self.next_u64() };
        val as usize
    }

    /// Read an arbitrary C pointer (`void*` / `const char*` / typed output pointer).
    ///
    /// # Safety
    /// Caller must ensure the underlying variadic argument list holds a pointer slot.
    #[inline]
    unsafe fn next_ptr(&mut self) -> *const c_void {
        // SAFETY: Caller guarantees the variadic argument list holds a pointer slot.
        let addr = unsafe { self.next_usize() };
        addr as *const c_void
    }
}

/// System V AMD64 `va_list` descriptor (`24` bytes on `x86_64` Unix/macOS).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SysVVaList {
    /// Byte offset into `reg_save_area` for GP registers (`0..=40`).
    pub gp_offset: u32,
    /// Byte offset into `reg_save_area` for SSE XMM registers (`48..=160`).
    pub fp_offset: u32,
    /// Pointer to stack overflow arguments beyond register limits.
    pub overflow_arg_area: *const u8,
    /// Base pointer to the 176-byte GP + XMM register save area.
    pub reg_save_area: *const u8,
}

impl SysVVaList {
    #[inline]
    unsafe fn next_gp_slot(&mut self) -> *const u8 {
        if self.gp_offset <= 40 {
            // SAFETY: caller ensures `reg_save_area` is at least 176 bytes and `gp_offset <= 40`.
            let slot = unsafe { self.reg_save_area.add(self.gp_offset as usize) };
            self.gp_offset += 8;
            slot
        } else {
            let slot = self.overflow_arg_area;
            // SAFETY: SysV overflow arguments occupy 8-byte aligned stack slots.
            self.overflow_arg_area = unsafe { self.overflow_arg_area.add(8) };
            slot
        }
    }

    #[inline]
    unsafe fn next_fp_slot(&mut self) -> *const u8 {
        if self.fp_offset <= 160 {
            // SAFETY: caller ensures `reg_save_area` covers `48..=176` and `fp_offset <= 160`.
            let slot = unsafe { self.reg_save_area.add(self.fp_offset as usize) };
            self.fp_offset += 16;
            slot
        } else {
            let slot = self.overflow_arg_area;
            // SAFETY: SysV overflow double arguments occupy 8-byte aligned stack slots.
            self.overflow_arg_area = unsafe { self.overflow_arg_area.add(8) };
            slot
        }
    }
}

impl VaArgSource for SysVVaList {
    #[inline]
    unsafe fn next_i32(&mut self) -> i32 {
        // SAFETY: Caller guarantees the next GP variadic slot holds a promoted `int`.
        let slot = unsafe { self.next_gp_slot() };
        // SAFETY: Reading only 4 bytes avoids undefined upper 32 bits in SysV 8-byte stack slots.
        unsafe { slot.cast::<i32>().read_unaligned() }
    }

    #[inline]
    unsafe fn next_i64(&mut self) -> i64 {
        // SAFETY: Caller guarantees the next GP variadic slot holds a 64-bit integer.
        let slot = unsafe { self.next_gp_slot() };
        // SAFETY: `next_gp_slot` returns an 8-byte slot in `reg_save_area` or `overflow_arg_area`.
        unsafe { slot.cast::<i64>().read_unaligned() }
    }

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    unsafe fn next_f64(&mut self) -> f64 {
        // SAFETY: Caller guarantees the next FP variadic slot holds an `f64`.
        let slot = unsafe { self.next_fp_slot() };
        // SAFETY: `next_fp_slot` returns an 8-byte double value in XMM save slot or overflow area.
        unsafe { slot.cast::<f64>().read_unaligned() }
    }
}

/// AAPCS64 (Linux ARM64 GNU/musl) `__va_list` descriptor (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Aapcs64VaList {
    /// Stack pointer for overflow arguments beyond `x0..x7` / `v0..v7`.
    pub stack: *const u8,
    /// Top (end) of the general-purpose register save area (`x0..x7`, 64 bytes below `gr_top`).
    pub gr_top: *const u8,
    /// Top (end) of the SIMD/FP register save area (`v0..v7`, 128 bytes below `vr_top`).
    pub vr_top: *const u8,
    /// Negative byte offset from `gr_top` to next GP register (`-64..=0`).
    pub gr_offs: i32,
    /// Negative byte offset from `vr_top` to next FP/SIMD register (`-128..=0`).
    pub vr_offs: i32,
}

impl Aapcs64VaList {
    #[inline]
    unsafe fn next_gp_slot(&mut self) -> *const u8 {
        if self.gr_offs < 0 {
            let offs = self.gr_offs as isize;
            // SAFETY: `gr_offs` is in `-64..0`, indexing within the 64-byte GP save area below `gr_top`.
            let slot = unsafe { self.gr_top.offset(offs) };
            self.gr_offs += 8;
            slot
        } else {
            let slot = self.stack;
            // SAFETY: AAPCS64 stack overflow arguments advance in 8-byte slots.
            self.stack = unsafe { self.stack.add(8) };
            slot
        }
    }

    #[inline]
    unsafe fn next_vr_slot(&mut self) -> *const u8 {
        if self.vr_offs < 0 {
            let offs = self.vr_offs as isize;
            // SAFETY: `vr_offs` is in `-128..0`, indexing within the 128-byte VR save area below `vr_top`.
            let slot = unsafe { self.vr_top.offset(offs) };
            self.vr_offs += 16;
            slot
        } else {
            let slot = self.stack;
            // SAFETY: AAPCS64 stack overflow doubles advance in 8-byte slots.
            self.stack = unsafe { self.stack.add(8) };
            slot
        }
    }
}

impl VaArgSource for Aapcs64VaList {
    #[inline]
    unsafe fn next_i32(&mut self) -> i32 {
        // SAFETY: Caller guarantees the next GP variadic slot holds a promoted `int`.
        let slot = unsafe { self.next_gp_slot() };
        // SAFETY: Reading 4 bytes ignores indeterminate upper bits on stack slots.
        unsafe { slot.cast::<i32>().read_unaligned() }
    }

    #[inline]
    unsafe fn next_i64(&mut self) -> i64 {
        // SAFETY: Caller guarantees the next GP variadic slot holds a 64-bit integer.
        let slot = unsafe { self.next_gp_slot() };
        // SAFETY: `next_gp_slot` points to an 8-byte slot.
        unsafe { slot.cast::<i64>().read_unaligned() }
    }

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    unsafe fn next_f64(&mut self) -> f64 {
        // SAFETY: Caller guarantees the next VR variadic slot holds an `f64`.
        let slot = unsafe { self.next_vr_slot() };
        // SAFETY: `next_vr_slot` points to the low 8 bytes of a 16-byte SIMD save slot or stack slot.
        unsafe { slot.cast::<f64>().read_unaligned() }
    }
}

/// Contiguous 8-byte-slot `va_list` cursor (Windows x64/ARM64 and Apple Darwin ARM64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FlatStackVaList {
    /// Current pointer into contiguous 8-byte variadic argument slots.
    pub cursor: *const u8,
}

impl FlatStackVaList {
    #[inline]
    unsafe fn advance(&mut self) -> *const u8 {
        let slot = self.cursor;
        // SAFETY: Win64, Win ARM64, and Darwin ARM64 store promoted scalar/pointer slots in 8-byte steps.
        self.cursor = unsafe { self.cursor.add(8) };
        slot
    }
}

impl VaArgSource for FlatStackVaList {
    #[inline]
    unsafe fn next_i32(&mut self) -> i32 {
        // SAFETY: Caller guarantees the next flat-stack variadic slot holds a promoted `int`.
        let slot = unsafe { self.advance() };
        // SAFETY: Read low 32 bits of the 8-byte slot to avoid uninitialized upper bits.
        unsafe { slot.cast::<i32>().read_unaligned() }
    }

    #[inline]
    unsafe fn next_i64(&mut self) -> i64 {
        // SAFETY: Caller guarantees the next flat-stack variadic slot holds a 64-bit integer.
        let slot = unsafe { self.advance() };
        // SAFETY: `advance` points to an 8-byte slot.
        unsafe { slot.cast::<i64>().read_unaligned() }
    }

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    unsafe fn next_f64(&mut self) -> f64 {
        // SAFETY: Caller guarantees the next flat-stack variadic slot holds an `f64`.
        let slot = unsafe { self.advance() };
        // SAFETY: `advance` points to an 8-byte IEEE f64 slot.
        unsafe { slot.cast::<f64>().read_unaligned() }
    }
}

/// Safe typed variadic argument value for pure-Rust tests and internal formatting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VaValue {
    /// Signed 32-bit promoted integer.
    I32(i32),
    /// Signed 64-bit integer.
    I64(i64),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Double-precision floating point (`float` promotes to `f64`).
    F64(f64),
    /// Pointer address (`usize`).
    Ptr(usize),
}

/// Pure-Rust slice-backed [`VaArgSource`] for safe unit testing.
#[derive(Debug, Clone)]
pub struct SliceVaList<'a> {
    items: &'a [VaValue],
    idx: usize,
}

impl<'a> SliceVaList<'a> {
    /// Construct a [`SliceVaList`] over a slice of [`VaValue`]s.
    #[must_use]
    pub const fn new(items: &'a [VaValue]) -> Self {
        Self { items, idx: 0 }
    }

    #[inline]
    fn take(&mut self) -> VaValue {
        let val = self.items[self.idx];
        self.idx += 1;
        val
    }
}

impl VaArgSource for SliceVaList<'_> {
    #[inline]
    unsafe fn next_i32(&mut self) -> i32 {
        match self.take() {
            VaValue::I32(v) => v,
            VaValue::I64(v) => v as i32,
            VaValue::U64(v) => v as i32,
            VaValue::F64(v) => v as i32,
            VaValue::Ptr(v) => v as i32,
        }
    }

    #[inline]
    unsafe fn next_i64(&mut self) -> i64 {
        match self.take() {
            VaValue::I32(v) => i64::from(v),
            VaValue::I64(v) => v,
            VaValue::U64(v) => v as i64,
            VaValue::F64(v) => v as i64,
            VaValue::Ptr(v) => v as i64,
        }
    }

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    unsafe fn next_f64(&mut self) -> f64 {
        match self.take() {
            VaValue::F64(v) => v,
            VaValue::I32(v) => f64::from(v),
            VaValue::I64(v) => v as f64,
            VaValue::U64(v) => v as f64,
            VaValue::Ptr(v) => v as f64,
        }
    }
}
