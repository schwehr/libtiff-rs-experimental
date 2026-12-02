/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_GEO_KEYP_H_
#define LIBGEOTIFF_GEO_KEYP_H_

#include "geo_tiffp.h"
#include "geotiff.h"

#ifndef PROJ_H
struct pj_ctx;
typedef struct pj_ctx PJ_CONTEXT;
#endif

#ifdef __cplusplus
extern "C"
{
#endif

    /* Parsed in-memory GeoKey representation. */
    typedef struct GeoKey
    {
        int gk_key;
        size_t gk_size;
        tagtype_t gk_type;
        long gk_count;
        char *gk_data;
    } GeoKey;

    /* Binary GeoKeyDirectoryTag (34735) 4-short entry record. */
    typedef struct KeyEntry
    {
        pinfo_t ent_key;
        pinfo_t ent_location;
        pinfo_t ent_count;
        pinfo_t ent_val_offset;
    } KeyEntry;

    /* Binary GeoKeyDirectoryTag (34735) 4-short header record. */
    typedef struct KeyHeader
    {
        pinfo_t hdr_version;
        pinfo_t hdr_rev_major;
        pinfo_t hdr_rev_minor;
        pinfo_t hdr_num_keys;
    } KeyHeader;

    /* Temporary buffer state used when packing GeoAsciiParamsTag. */
    typedef struct TempKeyData
    {
        char *tk_asciiParams;
        int tk_asciiParamsLength;
        int tk_asciiParamsOffset;
    } TempKeyData;

    /* Internal GeoTIFF directory state backing opaque GTIF*. */
    struct gtiff
    {
        tiff_t *gt_tif;
        struct _TIFFMethod gt_methods;
        int gt_flags;
        pinfo_t gt_version;
        pinfo_t gt_rev_major;
        pinfo_t gt_rev_minor;
        int gt_num_keys;
        GeoKey *gt_keys;
        int *gt_keyindex;
        int gt_keymin;
        int gt_keymax;
        pinfo_t *gt_short;
        double *gt_double;
        int gt_nshorts;
        int gt_ndoubles;
        GTErrorCallback gt_error_callback;
        void *gt_user_data;
        PJ_CONTEXT *pj_context;
        int own_pj_context;
        char szTmpBufferForGTIFValueNameEx[160];
    };

#define MAX_KEYINDEX 65535
#define MAX_KEYS 100
#define MAX_VALUES 1000

    typedef enum
    {
        FLAG_FILE_OPEN = 1,
        FLAG_FILE_MODIFIED = 2
    } gtiff_flags;

#ifdef __cplusplus
}
#endif

#endif /* LIBGEOTIFF_GEO_KEYP_H_ */
