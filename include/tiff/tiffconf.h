/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef _TIFFCONF_
#define _TIFFCONF_

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>

/* Signed machine-addressing size type (32-bit on ILP32, 64-bit on LP64/LLP64). */
#if !defined(__ILP32__) &&                                                     \
    (defined(_WIN64) || defined(__LP64__) || defined(__x86_64__) ||            \
     defined(__aarch64__) || defined(__powerpc64__) ||                         \
     (defined(__riscv) && __riscv_xlen == 64) ||                               \
     (defined(UINTPTR_MAX) && defined(UINT64_MAX) &&                           \
      UINTPTR_MAX == UINT64_MAX))
#define TIFF_SSIZE_T int64_t
#else
#define TIFF_SSIZE_T int32_t
#endif

/* Target uses IEEE 754 floating point representation. */
#define HAVE_IEEEFP 1

/* Legacy host fill-order constant fixed to FILLORDER_LSB2MSB since LibTIFF 4.5.1. */
#define HOST_FILLORDER FILLORDER_LSB2MSB

/* Host CPU endianness: 1 for big-endian, 0 for little-endian. */
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) &&                \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define HOST_BIGENDIAN 1
#elif defined(__BIG_ENDIAN__) || defined(__ARMEB__) || defined(__THUMBEB__) || \
    defined(__AARCH64EB__) || defined(_MIPSEB) || defined(__MIPSEB) ||         \
    defined(__MIPSEB__)
#define HOST_BIGENDIAN 1
#else
#define HOST_BIGENDIAN 0
#endif

/* Built-in compression and format support flags (all enabled in pure-Rust builds). */
#define CCITT_SUPPORT 1
#define JPEG_SUPPORT 1
#define JBIG_SUPPORT 1
#define LERC_SUPPORT 1
#define LOGLUV_SUPPORT 1
#define LZW_SUPPORT 1
#define NEXT_SUPPORT 1
#define OJPEG_SUPPORT 1
#define PACKBITS_SUPPORT 1
#define PIXARLOG_SUPPORT 1
#define THUNDER_SUPPORT 1
#define ZIP_SUPPORT 1
#define LIBDEFLATE_SUPPORT 1

#define STRIPCHOP_DEFAULT TIFF_STRIPCHOP
#define SUBIFD_SUPPORT 1
#define DEFAULT_EXTRASAMPLE_AS_ALPHA 1
#define CHECK_JPEG_YCBCR_SUBSAMPLING 1
#define MDI_SUPPORT 1

/* Legacy feature macros retained for downstream source compatibility. */
#define COLORIMETRY_SUPPORT
#define YCBCR_SUPPORT
#define CMYK_SUPPORT
#define ICC_SUPPORT
#define PHOTOSHOP_SUPPORT
#define IPTC_SUPPORT

#endif /* _TIFFCONF_ */
