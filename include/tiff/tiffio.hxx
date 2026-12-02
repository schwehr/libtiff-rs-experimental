/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef _TIFFIO_HXX_
#define _TIFFIO_HXX_

#include "tiff.h"
#include "tiffio.h"
#include <iostream>

extern TIFF *TIFFStreamOpen(const char *, std::ostream *);
extern TIFF *TIFFStreamOpen(const char *, std::istream *);

#endif /* _TIFFIO_HXX_ */
