/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "tiff/tiffio.h"

#if defined(__cplusplus)
#define ABI_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define ABI_ALIGNOF(T) alignof(T)
#else
#include <stdalign.h>
#define ABI_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define ABI_ALIGNOF(T) _Alignof(T)
#endif

/* =========================================================================
 * 1. Core enum & primitive constants: 17 TIFFDataType values & sentinels
 * ========================================================================= */
ABI_STATIC_ASSERT(TIFF_NOTYPE == 0, "TIFF_NOTYPE == 0");
ABI_STATIC_ASSERT(TIFF_BYTE == 1, "TIFF_BYTE == 1");
ABI_STATIC_ASSERT(TIFF_ASCII == 2, "TIFF_ASCII == 2");
ABI_STATIC_ASSERT(TIFF_SHORT == 3, "TIFF_SHORT == 3");
ABI_STATIC_ASSERT(TIFF_LONG == 4, "TIFF_LONG == 4");
ABI_STATIC_ASSERT(TIFF_RATIONAL == 5, "TIFF_RATIONAL == 5");
ABI_STATIC_ASSERT(TIFF_SBYTE == 6, "TIFF_SBYTE == 6");
ABI_STATIC_ASSERT(TIFF_UNDEFINED == 7, "TIFF_UNDEFINED == 7");
ABI_STATIC_ASSERT(TIFF_SSHORT == 8, "TIFF_SSHORT == 8");
ABI_STATIC_ASSERT(TIFF_SLONG == 9, "TIFF_SLONG == 9");
ABI_STATIC_ASSERT(TIFF_SRATIONAL == 10, "TIFF_SRATIONAL == 10");
ABI_STATIC_ASSERT(TIFF_FLOAT == 11, "TIFF_FLOAT == 11");
ABI_STATIC_ASSERT(TIFF_DOUBLE == 12, "TIFF_DOUBLE == 12");
ABI_STATIC_ASSERT(TIFF_IFD == 13, "TIFF_IFD == 13");
ABI_STATIC_ASSERT(TIFF_LONG8 == 16, "TIFF_LONG8 == 16");
ABI_STATIC_ASSERT(TIFF_SLONG8 == 17, "TIFF_SLONG8 == 17");
ABI_STATIC_ASSERT(TIFF_IFD8 == 18, "TIFF_IFD8 == 18");
ABI_STATIC_ASSERT(sizeof(TIFFDataType) == sizeof(int), "TIFFDataType matches int");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFDataType) == ABI_ALIGNOF(int), "TIFFDataType align matches int");

/* =========================================================================
 * 2. All 14 public typedefs (scalar/handle/addressing/pixel/enum)
 * ========================================================================= */
ABI_STATIC_ASSERT(sizeof(tmsize_t) == sizeof(void *), "tmsize_t pointer width");
ABI_STATIC_ASSERT((tmsize_t)-1 < 0, "tmsize_t is signed");
ABI_STATIC_ASSERT(sizeof(toff_t) == 8, "toff_t is 64-bit");
ABI_STATIC_ASSERT((toff_t)-1 > 0, "toff_t is unsigned");
ABI_STATIC_ASSERT(sizeof(tdir_t) == 4 && (tdir_t)-1 > 0, "tdir_t is uint32_t");
ABI_STATIC_ASSERT(sizeof(ttag_t) == 4 && (ttag_t)-1 > 0, "ttag_t is uint32_t");
ABI_STATIC_ASSERT(sizeof(tsample_t) == 2 && (tsample_t)-1 > 0, "tsample_t is uint16_t");
ABI_STATIC_ASSERT(sizeof(tstrile_t) == 4 && (tstrile_t)-1 > 0, "tstrile_t is uint32_t");
ABI_STATIC_ASSERT(sizeof(tstrip_t) == 4 && (tstrip_t)-1 > 0, "tstrip_t is uint32_t");
ABI_STATIC_ASSERT(sizeof(ttile_t) == 4 && (ttile_t)-1 > 0, "ttile_t is uint32_t");
ABI_STATIC_ASSERT(sizeof(tsize_t) == sizeof(tmsize_t), "tsize_t aliases tmsize_t");
ABI_STATIC_ASSERT(sizeof(tdata_t) == sizeof(void *), "tdata_t is void*");
ABI_STATIC_ASSERT(sizeof(thandle_t) == sizeof(void *), "thandle_t pointer width");
ABI_STATIC_ASSERT(sizeof(TIFFRGBValue) == 1 && (TIFFRGBValue)-1 > 0, "TIFFRGBValue is uint8");
ABI_STATIC_ASSERT(sizeof(uint16_vap) == sizeof(int) && (uint16_vap)-1 < 0, "uint16_vap is int");

/* Opaque handle pointer widths (TIFF, TIFFField, TIFFFieldArray, TIFFOpenOptions). */
ABI_STATIC_ASSERT(sizeof(TIFF *) == sizeof(void *), "TIFF* width");
ABI_STATIC_ASSERT(sizeof(TIFFField *) == sizeof(void *), "TIFFField* width");
ABI_STATIC_ASSERT(sizeof(TIFFFieldArray *) == sizeof(void *), "TIFFFieldArray* width");
ABI_STATIC_ASSERT(sizeof(TIFFOpenOptions *) == sizeof(void *), "TIFFOpenOptions* width");

/* =========================================================================
 * 3. All 11 complete public C ABI structs (+ nested TIFFRGBAImage::put union)
 * ========================================================================= */
ABI_STATIC_ASSERT(sizeof(TIFFHeaderCommon) == 4, "TIFFHeaderCommon size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFHeaderCommon) == 2, "TIFFHeaderCommon align");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderCommon, tiff_magic) == 0, "TIFFHeaderCommon::tiff_magic");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderCommon, tiff_version) == 2, "TIFFHeaderCommon::tiff_version");

ABI_STATIC_ASSERT(sizeof(TIFFHeaderClassic) == 8, "TIFFHeaderClassic size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFHeaderClassic) == 4, "TIFFHeaderClassic align");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderClassic, tiff_magic) == 0, "TIFFHeaderClassic::tiff_magic");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderClassic, tiff_version) == 2, "TIFFHeaderClassic::tiff_version");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderClassic, tiff_diroff) == 4, "TIFFHeaderClassic::tiff_diroff");

ABI_STATIC_ASSERT(sizeof(TIFFHeaderBig) == 16, "TIFFHeaderBig size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFHeaderBig) == 8, "TIFFHeaderBig align");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_magic) == 0, "TIFFHeaderBig::tiff_magic");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_version) == 2, "TIFFHeaderBig::tiff_version");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_offsetsize) == 4, "TIFFHeaderBig::tiff_offsetsize");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_unused) == 6, "TIFFHeaderBig::tiff_unused");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_diroff) == 8, "TIFFHeaderBig::tiff_diroff");

ABI_STATIC_ASSERT(sizeof(TIFFDisplay) == 84, "TIFFDisplay size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFDisplay) == 4, "TIFFDisplay align");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_mat) == 0, "TIFFDisplay::d_mat");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_YCR) == 36, "TIFFDisplay::d_YCR");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_YCG) == 40, "TIFFDisplay::d_YCG");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_YCB) == 44, "TIFFDisplay::d_YCB");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Vrwr) == 48, "TIFFDisplay::d_Vrwr");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Vrwg) == 52, "TIFFDisplay::d_Vrwg");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Vrwb) == 56, "TIFFDisplay::d_Vrwb");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Y0R) == 60, "TIFFDisplay::d_Y0R");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Y0G) == 64, "TIFFDisplay::d_Y0G");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Y0B) == 68, "TIFFDisplay::d_Y0B");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_gammaR) == 72, "TIFFDisplay::d_gammaR");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_gammaG) == 76, "TIFFDisplay::d_gammaG");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_gammaB) == 80, "TIFFDisplay::d_gammaB");

ABI_STATIC_ASSERT(sizeof(TIFFYCbCrToRGB) == 6 * sizeof(void *), "TIFFYCbCrToRGB size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFYCbCrToRGB) == ABI_ALIGNOF(void *), "TIFFYCbCrToRGB align");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, clamptab) == 0, "TIFFYCbCrToRGB::clamptab");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cr_r_tab) == sizeof(void *), "TIFFYCbCrToRGB::Cr_r_tab");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cb_b_tab) == 2 * sizeof(void *), "TIFFYCbCrToRGB::Cb_b_tab");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cr_g_tab) == 3 * sizeof(void *), "TIFFYCbCrToRGB::Cr_g_tab");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cb_g_tab) == 4 * sizeof(void *), "TIFFYCbCrToRGB::Cb_g_tab");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Y_tab) == 5 * sizeof(void *), "TIFFYCbCrToRGB::Y_tab");

ABI_STATIC_ASSERT(sizeof(TIFFCIELabToRGB) == 18124, "TIFFCIELabToRGB size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFCIELabToRGB) == 4, "TIFFCIELabToRGB align");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, range) == 0, "TIFFCIELabToRGB::range");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, rstep) == 4, "TIFFCIELabToRGB::rstep");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, gstep) == 8, "TIFFCIELabToRGB::gstep");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, bstep) == 12, "TIFFCIELabToRGB::bstep");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, X0) == 16, "TIFFCIELabToRGB::X0");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Y0) == 20, "TIFFCIELabToRGB::Y0");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Z0) == 24, "TIFFCIELabToRGB::Z0");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, display) == 28, "TIFFCIELabToRGB::display");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Yr2r) == 112, "TIFFCIELabToRGB::Yr2r");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Yg2g) == 6116, "TIFFCIELabToRGB::Yg2g");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Yb2b) == 12120, "TIFFCIELabToRGB::Yb2b");

ABI_STATIC_ASSERT(sizeof(TIFFRational_t) == 8, "TIFFRational_t size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFRational_t) == 4, "TIFFRational_t align");
ABI_STATIC_ASSERT(offsetof(TIFFRational_t, uNum) == 0, "TIFFRational_t::uNum");
ABI_STATIC_ASSERT(offsetof(TIFFRational_t, uDenom) == 4, "TIFFRational_t::uDenom");

ABI_STATIC_ASSERT(sizeof(TIFFCodec) >= 2 * sizeof(void *) + sizeof(uint16_t), "TIFFCodec min size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFCodec) == ABI_ALIGNOF(void *), "TIFFCodec align");
ABI_STATIC_ASSERT(offsetof(TIFFCodec, name) == 0, "TIFFCodec::name");
ABI_STATIC_ASSERT(offsetof(TIFFCodec, scheme) == sizeof(void *), "TIFFCodec::scheme");

ABI_STATIC_ASSERT(sizeof(TIFFTagMethods) == 3 * sizeof(void *), "TIFFTagMethods size");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFTagMethods) == ABI_ALIGNOF(void *), "TIFFTagMethods align");
ABI_STATIC_ASSERT(offsetof(TIFFTagMethods, vsetfield) == 0, "TIFFTagMethods::vsetfield");
ABI_STATIC_ASSERT(offsetof(TIFFTagMethods, vgetfield) == sizeof(void *), "TIFFTagMethods::vgetfield");
ABI_STATIC_ASSERT(offsetof(TIFFTagMethods, printdir) == 2 * sizeof(void *), "TIFFTagMethods::printdir");

ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFFieldInfo) == ABI_ALIGNOF(void *), "TIFFFieldInfo align");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_tag) == 0, "TIFFFieldInfo::field_tag");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_readcount) == 4, "TIFFFieldInfo::field_readcount");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_writecount) == 6, "TIFFFieldInfo::field_writecount");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_type) == 8, "TIFFFieldInfo::field_type");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_bit) == 12, "TIFFFieldInfo::field_bit");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_oktochange) == 14, "TIFFFieldInfo::field_oktochange");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_passcount) == 15, "TIFFFieldInfo::field_passcount");

ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFRGBAImage) == ABI_ALIGNOF(void *), "TIFFRGBAImage align");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, tif) == 0, "TIFFRGBAImage::tif");

/* =========================================================================
 * 4. Exact compile-time checks against Rust `abi_types.rs` when provided
 * ========================================================================= */
#ifdef RUST_CHECK_ALL
ABI_STATIC_ASSERT(sizeof(tmsize_t) == RUST_SIZEOF_TMSIZE_T, "tmsize_t size matches Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(tmsize_t) == RUST_ALIGNOF_TMSIZE_T, "tmsize_t align matches Rust");
ABI_STATIC_ASSERT(sizeof(toff_t) == RUST_SIZEOF_TOFF_T, "toff_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(tdir_t) == RUST_SIZEOF_TDIR_T, "tdir_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(ttag_t) == RUST_SIZEOF_TTAG_T, "ttag_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(tsample_t) == RUST_SIZEOF_TSAMPLE_T, "tsample_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(tstrile_t) == RUST_SIZEOF_TSTRILE_T, "tstrile_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(tstrip_t) == RUST_SIZEOF_TSTRIP_T, "tstrip_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(ttile_t) == RUST_SIZEOF_TTILE_T, "ttile_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(tsize_t) == RUST_SIZEOF_TSIZE_T, "tsize_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(tdata_t) == RUST_SIZEOF_TDATA_T, "tdata_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(thandle_t) == RUST_SIZEOF_THANDLE_T, "thandle_t size matches Rust");
ABI_STATIC_ASSERT(sizeof(TIFFRGBValue) == RUST_SIZEOF_TIFFRGBVALUE, "TIFFRGBValue size matches Rust");
ABI_STATIC_ASSERT(sizeof(uint16_vap) == RUST_SIZEOF_UINT16_VAP, "uint16_vap size matches Rust");
ABI_STATIC_ASSERT(sizeof(TIFFDataType) == RUST_SIZEOF_TIFFDATATYPE, "TIFFDataType size matches Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFDataType) == RUST_ALIGNOF_TIFFDATATYPE, "TIFFDataType align matches Rust");

ABI_STATIC_ASSERT(sizeof(TIFFHeaderCommon) == RUST_SIZEOF_TIFFHEADERCOMMON, "TIFFHeaderCommon size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFHeaderCommon) == RUST_ALIGNOF_TIFFHEADERCOMMON, "TIFFHeaderCommon align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderCommon, tiff_magic) == RUST_OFF_THC_MAGIC, "THC::magic");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderCommon, tiff_version) == RUST_OFF_THC_VERSION, "THC::version");

ABI_STATIC_ASSERT(sizeof(TIFFHeaderClassic) == RUST_SIZEOF_TIFFHEADERCLASSIC, "TIFFHeaderClassic size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFHeaderClassic) == RUST_ALIGNOF_TIFFHEADERCLASSIC, "TIFFHeaderClassic align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderClassic, tiff_magic) == RUST_OFF_THCL_MAGIC, "THCL::magic");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderClassic, tiff_version) == RUST_OFF_THCL_VERSION, "THCL::version");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderClassic, tiff_diroff) == RUST_OFF_THCL_DIROFF, "THCL::diroff");

ABI_STATIC_ASSERT(sizeof(TIFFHeaderBig) == RUST_SIZEOF_TIFFHEADERBIG, "TIFFHeaderBig size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFHeaderBig) == RUST_ALIGNOF_TIFFHEADERBIG, "TIFFHeaderBig align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_magic) == RUST_OFF_THB_MAGIC, "THB::magic");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_version) == RUST_OFF_THB_VERSION, "THB::version");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_offsetsize) == RUST_OFF_THB_OFFSETSIZE, "THB::offsetsize");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_unused) == RUST_OFF_THB_UNUSED, "THB::unused");
ABI_STATIC_ASSERT(offsetof(TIFFHeaderBig, tiff_diroff) == RUST_OFF_THB_DIROFF, "THB::diroff");

ABI_STATIC_ASSERT(sizeof(TIFFDisplay) == RUST_SIZEOF_TIFFDISPLAY, "TIFFDisplay size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFDisplay) == RUST_ALIGNOF_TIFFDISPLAY, "TIFFDisplay align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_mat) == RUST_OFF_TD_MAT, "TD::mat");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_YCR) == RUST_OFF_TD_YCR, "TD::YCR");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_YCG) == RUST_OFF_TD_YCG, "TD::YCG");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_YCB) == RUST_OFF_TD_YCB, "TD::YCB");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Vrwr) == RUST_OFF_TD_VRWR, "TD::Vrwr");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Vrwg) == RUST_OFF_TD_VRWG, "TD::Vrwg");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Vrwb) == RUST_OFF_TD_VRWB, "TD::Vrwb");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Y0R) == RUST_OFF_TD_Y0R, "TD::Y0R");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Y0G) == RUST_OFF_TD_Y0G, "TD::Y0G");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_Y0B) == RUST_OFF_TD_Y0B, "TD::Y0B");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_gammaR) == RUST_OFF_TD_GAMMAR, "TD::gammaR");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_gammaG) == RUST_OFF_TD_GAMMAG, "TD::gammaG");
ABI_STATIC_ASSERT(offsetof(TIFFDisplay, d_gammaB) == RUST_OFF_TD_GAMMAB, "TD::gammaB");

ABI_STATIC_ASSERT(sizeof(TIFFYCbCrToRGB) == RUST_SIZEOF_TIFFYCBCRTORGB, "TIFFYCbCrToRGB size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFYCbCrToRGB) == RUST_ALIGNOF_TIFFYCBCRTORGB, "TIFFYCbCrToRGB align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, clamptab) == RUST_OFF_YCB_CLAMPTAB, "YCB::clamptab");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cr_r_tab) == RUST_OFF_YCB_CR_R, "YCB::Cr_r");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cb_b_tab) == RUST_OFF_YCB_CB_B, "YCB::Cb_b");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cr_g_tab) == RUST_OFF_YCB_CR_G, "YCB::Cr_g");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Cb_g_tab) == RUST_OFF_YCB_CB_G, "YCB::Cb_g");
ABI_STATIC_ASSERT(offsetof(TIFFYCbCrToRGB, Y_tab) == RUST_OFF_YCB_Y, "YCB::Y");

ABI_STATIC_ASSERT(sizeof(TIFFCIELabToRGB) == RUST_SIZEOF_TIFFCIELABTORGB, "TIFFCIELabToRGB size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFCIELabToRGB) == RUST_ALIGNOF_TIFFCIELABTORGB, "TIFFCIELabToRGB align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, range) == RUST_OFF_LAB_RANGE, "LAB::range");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, rstep) == RUST_OFF_LAB_RSTEP, "LAB::rstep");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, gstep) == RUST_OFF_LAB_GSTEP, "LAB::gstep");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, bstep) == RUST_OFF_LAB_BSTEP, "LAB::bstep");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, X0) == RUST_OFF_LAB_X0, "LAB::X0");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Y0) == RUST_OFF_LAB_Y0, "LAB::Y0");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Z0) == RUST_OFF_LAB_Z0, "LAB::Z0");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, display) == RUST_OFF_LAB_DISPLAY, "LAB::display");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Yr2r) == RUST_OFF_LAB_YR2R, "LAB::Yr2r");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Yg2g) == RUST_OFF_LAB_YG2G, "LAB::Yg2g");
ABI_STATIC_ASSERT(offsetof(TIFFCIELabToRGB, Yb2b) == RUST_OFF_LAB_YB2B, "LAB::Yb2b");

ABI_STATIC_ASSERT(sizeof(TIFFCodec) == RUST_SIZEOF_TIFFCODEC, "TIFFCodec size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFCodec) == RUST_ALIGNOF_TIFFCODEC, "TIFFCodec align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFCodec, name) == RUST_OFF_CODEC_NAME, "CODEC::name");
ABI_STATIC_ASSERT(offsetof(TIFFCodec, scheme) == RUST_OFF_CODEC_SCHEME, "CODEC::scheme");
ABI_STATIC_ASSERT(offsetof(TIFFCodec, init) == RUST_OFF_CODEC_INIT, "CODEC::init");

ABI_STATIC_ASSERT(sizeof(TIFFRational_t) == RUST_SIZEOF_TIFFRATIONAL, "TIFFRational_t size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFRational_t) == RUST_ALIGNOF_TIFFRATIONAL, "TIFFRational_t align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFRational_t, uNum) == RUST_OFF_RAT_NUM, "RAT::uNum");
ABI_STATIC_ASSERT(offsetof(TIFFRational_t, uDenom) == RUST_OFF_RAT_DENOM, "RAT::uDenom");

ABI_STATIC_ASSERT(sizeof(TIFFTagMethods) == RUST_SIZEOF_TIFFTAGMETHODS, "TIFFTagMethods size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFTagMethods) == RUST_ALIGNOF_TIFFTAGMETHODS, "TIFFTagMethods align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFTagMethods, vsetfield) == RUST_OFF_TM_VSET, "TM::vsetfield");
ABI_STATIC_ASSERT(offsetof(TIFFTagMethods, vgetfield) == RUST_OFF_TM_VGET, "TM::vgetfield");
ABI_STATIC_ASSERT(offsetof(TIFFTagMethods, printdir) == RUST_OFF_TM_PRINTDIR, "TM::printdir");

ABI_STATIC_ASSERT(sizeof(TIFFFieldInfo) == RUST_SIZEOF_TIFFFIELDINFO, "TIFFFieldInfo size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFFieldInfo) == RUST_ALIGNOF_TIFFFIELDINFO, "TIFFFieldInfo align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_tag) == RUST_OFF_FI_TAG, "FI::tag");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_readcount) == RUST_OFF_FI_READCOUNT, "FI::readcount");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_writecount) == RUST_OFF_FI_WRITECOUNT, "FI::writecount");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_type) == RUST_OFF_FI_TYPE, "FI::type");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_bit) == RUST_OFF_FI_BIT, "FI::bit");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_oktochange) == RUST_OFF_FI_OKTOCHANGE, "FI::oktochange");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_passcount) == RUST_OFF_FI_PASSCOUNT, "FI::passcount");
ABI_STATIC_ASSERT(offsetof(TIFFFieldInfo, field_name) == RUST_OFF_FI_NAME, "FI::name");

ABI_STATIC_ASSERT(sizeof(TIFFRGBAImage) == RUST_SIZEOF_TIFFRGBAIMAGE, "TIFFRGBAImage size vs Rust");
ABI_STATIC_ASSERT(ABI_ALIGNOF(TIFFRGBAImage) == RUST_ALIGNOF_TIFFRGBAIMAGE, "TIFFRGBAImage align vs Rust");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, tif) == RUST_OFF_RGBA_TIF, "RGBA::tif");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, stoponerr) == RUST_OFF_RGBA_STOPONERR, "RGBA::stoponerr");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, isContig) == RUST_OFF_RGBA_IS_CONTIG, "RGBA::isContig");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, alpha) == RUST_OFF_RGBA_ALPHA, "RGBA::alpha");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, width) == RUST_OFF_RGBA_WIDTH, "RGBA::width");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, height) == RUST_OFF_RGBA_HEIGHT, "RGBA::height");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, bitspersample) == RUST_OFF_RGBA_BPS, "RGBA::bitspersample");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, samplesperpixel) == RUST_OFF_RGBA_SPP, "RGBA::samplesperpixel");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, orientation) == RUST_OFF_RGBA_ORIENTATION, "RGBA::orientation");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, req_orientation) == RUST_OFF_RGBA_REQ_ORIENTATION, "RGBA::req_orientation");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, photometric) == RUST_OFF_RGBA_PHOTOMETRIC, "RGBA::photometric");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, redcmap) == RUST_OFF_RGBA_REDCMAP, "RGBA::redcmap");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, greencmap) == RUST_OFF_RGBA_GREENCMAP, "RGBA::greencmap");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, bluecmap) == RUST_OFF_RGBA_BLUECMAP, "RGBA::bluecmap");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, get) == RUST_OFF_RGBA_GET, "RGBA::get");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, put) == RUST_OFF_RGBA_PUT, "RGBA::put");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, Map) == RUST_OFF_RGBA_MAP, "RGBA::Map");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, BWmap) == RUST_OFF_RGBA_BWMAP, "RGBA::BWmap");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, PALmap) == RUST_OFF_RGBA_PALMAP, "RGBA::PALmap");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, ycbcr) == RUST_OFF_RGBA_YCBCR, "RGBA::ycbcr");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, cielab) == RUST_OFF_RGBA_CIELAB, "RGBA::cielab");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, UaToAa) == RUST_OFF_RGBA_UATOAA, "RGBA::UaToAa");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, Bitdepth16To8) == RUST_OFF_RGBA_BITDEPTH16TO8, "RGBA::Bitdepth16To8");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, row_offset) == RUST_OFF_RGBA_ROW_OFFSET, "RGBA::row_offset");
ABI_STATIC_ASSERT(offsetof(TIFFRGBAImage, col_offset) == RUST_OFF_RGBA_COL_OFFSET, "RGBA::col_offset");
#endif

int main(int argc, char **argv) {
    if (argc > 1 && argv[1][0] == '-' && argv[1][1] == '-' && argv[1][2] == 'd') {
        printf("tmsize_t=%zu toff_t=%zu tdir_t=%zu ttag_t=%zu tsample_t=%zu\n",
               sizeof(tmsize_t), sizeof(toff_t), sizeof(tdir_t),
               sizeof(ttag_t), sizeof(tsample_t));
        printf("TIFFHeaderCommon=%zu TIFFHeaderClassic=%zu TIFFHeaderBig=%zu\n",
               sizeof(TIFFHeaderCommon), sizeof(TIFFHeaderClassic),
               sizeof(TIFFHeaderBig));
        printf("TIFFDisplay=%zu TIFFYCbCrToRGB=%zu TIFFCIELabToRGB=%zu\n",
               sizeof(TIFFDisplay), sizeof(TIFFYCbCrToRGB),
               sizeof(TIFFCIELabToRGB));
        printf("TIFFCodec=%zu TIFFRational_t=%zu TIFFTagMethods=%zu\n",
               sizeof(TIFFCodec), sizeof(TIFFRational_t),
               sizeof(TIFFTagMethods));
        printf("TIFFFieldInfo=%zu TIFFRGBAImage=%zu\n",
               sizeof(TIFFFieldInfo), sizeof(TIFFRGBAImage));
    }
    return 0;
}
