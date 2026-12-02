/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_GEO_SIMPLETAGS_H_
#define LIBGEOTIFF_GEO_SIMPLETAGS_H_

#include "geotiff.h"

#ifdef __cplusplus
extern "C"
{
#endif

#define STT_SHORT 1
#define STT_DOUBLE 2
#define STT_ASCII 3

    typedef struct
    {
        int tag;
        int count;
        int type;
        void *data;
    } ST_KEY;

    typedef struct
    {
        int key_count;
        ST_KEY *key_list;
    } ST_TIFF;

    typedef void *STIFF;

    extern void GTIF_DLL GTIFSetSimpleTagsMethods(TIFFMethod *method);

    extern int GTIF_DLL ST_SetKey(ST_TIFF *, int tag, int count, int st_type,
                                  void *data);
    extern int GTIF_DLL ST_GetKey(ST_TIFF *, int tag, int *count, int *st_type,
                                  void **data_ptr);

    extern ST_TIFF GTIF_DLL *ST_Create(void);
    extern void GTIF_DLL ST_Destroy(ST_TIFF *);
    extern int GTIF_DLL ST_TagType(int tag);

#ifdef __cplusplus
}
#endif

#endif /* LIBGEOTIFF_GEO_SIMPLETAGS_H_ */
