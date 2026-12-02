/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_XTIFFIO_H_
#define LIBGEOTIFF_XTIFFIO_H_

#include "geo_config.h"
#include "tiffio.h"

#ifndef GTIF_DLL
#define GTIF_DLL
#endif

/* Extended GeoTIFF TIFF tags. */
#define TIFFTAG_GEOPIXELSCALE 33550
#define TIFFTAG_INTERGRAPH_MATRIX 33920
#define TIFFTAG_GEOTIEPOINTS 33922
#define TIFFTAG_GEOTRANSMATRIX 34264
#define TIFFTAG_GEOKEYDIRECTORY 34735
#define TIFFTAG_GEODOUBLEPARAMS 34736
#define TIFFTAG_GEOASCIIPARAMS 34737

/* Directory printing bitflags for GeoTIFF tags. */
#define TIFFPRINT_GEOKEYDIRECTORY 0x80000000
#define TIFFPRINT_GEOKEYPARAMS 0x40000000

/* Indicates availability of XTIFFClientOpenExt / TIFFClientOpenExt. */
#define HAVE_TIFFClientOpenExt

#ifdef __cplusplus
extern "C"
{
#endif

    extern void GTIF_DLL XTIFFInitialize(void);
    extern TIFF GTIF_DLL *XTIFFOpen(const char *name, const char *mode);
    extern TIFF GTIF_DLL *XTIFFFdOpen(int fd, const char *name,
                                      const char *mode);
    extern void GTIF_DLL XTIFFClose(TIFF *tif);
    extern TIFF GTIF_DLL *XTIFFClientOpen(const char *name, const char *mode,
                                          thandle_t thehandle,
                                          TIFFReadWriteProc, TIFFReadWriteProc,
                                          TIFFSeekProc, TIFFCloseProc,
                                          TIFFSizeProc, TIFFMapFileProc,
                                          TIFFUnmapFileProc);
    extern TIFF GTIF_DLL *XTIFFOpenExt(const char *name, const char *mode,
                                       TIFFOpenOptions *opts);
    extern TIFF GTIF_DLL *XTIFFFdOpenExt(int fd, const char *name,
                                         const char *mode,
                                         TIFFOpenOptions *opts);
    extern TIFF GTIF_DLL *XTIFFClientOpenExt(
        const char *name, const char *mode, thandle_t thehandle,
        TIFFReadWriteProc, TIFFReadWriteProc, TIFFSeekProc, TIFFCloseProc,
        TIFFSizeProc, TIFFMapFileProc, TIFFUnmapFileProc,
        TIFFOpenOptions *opts);

#ifdef __cplusplus
}
#endif

#endif /* LIBGEOTIFF_XTIFFIO_H_ */
