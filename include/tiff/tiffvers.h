/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef _TIFFVERS_
#define _TIFFVERS_

/*
 * Version metadata for drop-in LibTIFF 4.7.2 compatibility.
 * Keep TIFFLIB_VERSION_STR on a single line for CMake FindTIFF detection.
 */

#define TIFFLIB_VERSION_STR "LIBTIFF, Version 4.7.2\nlibtiff-rs-experimental (Apache-2.0)"

/* Date-encoded compile-time version integer matching LibTIFF 4.7.2. */
#define TIFFLIB_VERSION 20260627

/* Semantic version components introduced in LibTIFF 4.5.0. */
#define TIFFLIB_MAJOR_VERSION 4
#define TIFFLIB_MINOR_VERSION 7
#define TIFFLIB_MICRO_VERSION 2
#define TIFFLIB_VERSION_STR_MAJ_MIN_MIC "4.7.2"

/* Returns non-zero if library version >= major.minor.micro. */
#define TIFFLIB_AT_LEAST(major, minor, micro)                                  \
    (TIFFLIB_MAJOR_VERSION > (major) ||                                        \
     (TIFFLIB_MAJOR_VERSION == (major) && TIFFLIB_MINOR_VERSION > (minor)) ||  \
     (TIFFLIB_MAJOR_VERSION == (major) && TIFFLIB_MINOR_VERSION == (minor) &&  \
      TIFFLIB_MICRO_VERSION >= (micro)))

#endif /* _TIFFVERS_ */
