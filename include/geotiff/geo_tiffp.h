/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_GEO_TIFFP_H_
#define LIBGEOTIFF_GEO_TIFFP_H_

#include "cpl_serv.h"
#include "geotiff.h"
#include "xtiffio.h"

/* Internal TIFF tag aliases used by GeoTIFF I/O methods. */
#define GTIFF_GEOKEYDIRECTORY TIFFTAG_GEOKEYDIRECTORY
#define GTIFF_DOUBLEPARAMS TIFFTAG_GEODOUBLEPARAMS
#define GTIFF_ASCIIPARAMS TIFFTAG_GEOASCIIPARAMS
#define GTIFF_PIXELSCALE TIFFTAG_GEOPIXELSCALE
#define GTIFF_TIEPOINTS TIFFTAG_GEOTIEPOINTS
#define GTIFF_TRANSMATRIX TIFFTAG_GEOTRANSMATRIX
#define GTIFF_INTERGRAPH_MATRIX TIFFTAG_INTERGRAPH_MATRIX
#define GTIFF_LOCAL 0

typedef double dblparam_t;
typedef unsigned short pinfo_t;
typedef TIFF tiff_t;
typedef tdata_t gdata_t;
typedef tsize_t gsize_t;

#ifdef __cplusplus
extern "C"
{
#endif

    typedef int (*GTGetFunction)(tiff_t *tif, pinfo_t tag, int *count,
                                 void *value);
    typedef int (*GTSetFunction)(tiff_t *tif, pinfo_t tag, int count,
                                 void *value);
    typedef tagtype_t (*GTTypeFunction)(tiff_t *tif, pinfo_t tag);

    typedef struct _TIFFMethod
    {
        GTGetFunction get;
        GTSetFunction set;
        GTTypeFunction type;
    } TIFFMethod_t;

    extern gsize_t GTIF_DLL _gtiff_size[];

    extern void GTIF_DLL _GTIFSetDefaultTIFF(TIFFMethod *method);
    extern gdata_t GTIF_DLL _GTIFcalloc(gsize_t);
    extern gdata_t GTIF_DLL _GTIFrealloc(gdata_t, gsize_t);
    extern void GTIF_DLL _GTIFFree(gdata_t data);
    extern void GTIF_DLL _GTIFmemcpy(gdata_t out, gdata_t in, gsize_t size);

#ifdef __cplusplus
}
#endif

#endif /* LIBGEOTIFF_GEO_TIFFP_H_ */
