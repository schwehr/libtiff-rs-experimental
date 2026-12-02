/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LIBGEOTIFF_GEOTIFF_H_
#define LIBGEOTIFF_GEOTIFF_H_

#include "geo_config.h"
#include "geokeys.h"

/* Library and GeoTIFF specification version metadata matching LibGeoTIFF 1.7.4. */
#define LIBGEOTIFF_MAJOR_VERSION 1
#define LIBGEOTIFF_MINOR_VERSION 7
#define LIBGEOTIFF_PATCH_VERSION 4
#define LIBGEOTIFF_REV_VERSION 0
#define LIBGEOTIFF_STRING_VERSION "1.7.4"
#define LIBGEOTIFF_VERSION 1740

#define GvCurrentVersion 1

#define GEOTIFF_SPEC_1_0_VERSION 1
#define GEOTIFF_SPEC_1_0_KEY_REVISION 1
#define GEOTIFF_SPEC_1_0_MINOR_REVISION 0

#define GEOTIFF_SPEC_1_1_VERSION 1
#define GEOTIFF_SPEC_1_1_KEY_REVISION 1
#define GEOTIFF_SPEC_1_1_MINOR_REVISION 1

#ifndef GTIF_DLL
#define GTIF_DLL
#endif

#if defined(__GNUC__) || defined(__clang__)
#define GTIF_PRINT_FUNC_FORMAT(format_idx, arg_idx)                            \
    __attribute__((__format__(__printf__, format_idx, arg_idx)))
#else
#define GTIF_PRINT_FUNC_FORMAT(format_idx, arg_idx)
#endif

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct gtiff GTIF;
    typedef struct _TIFFMethod TIFFMethod;
    typedef unsigned short tifftag_t;
    typedef unsigned short geocode_t;

    typedef int (*GTIFPrintMethod)(char *string, void *aux);
    typedef int (*GTIFReadMethod)(char *string, void *aux);

    typedef enum
    {
        TYPE_BYTE = 1,
        TYPE_SHORT = 2,
        TYPE_LONG = 3,
        TYPE_RATIONAL = 4,
        TYPE_ASCII = 5,
        TYPE_FLOAT = 6,
        TYPE_DOUBLE = 7,
        TYPE_SBYTE = 8,
        TYPE_SSHORT = 9,
        TYPE_SLONG = 10,
        TYPE_UNKNOWN = 11
    } tagtype_t;

#define LIBGEOTIFF_WARNING 0
#define LIBGEOTIFF_ERROR 1

#ifndef GTERRORCALLBACK_DEFINED
#define GTERRORCALLBACK_DEFINED
    typedef void (*GTErrorCallback)(GTIF *, int, const char *, ...);
#endif

    extern GTIF GTIF_DLL *GTIFNew(void *tif);
    extern GTIF GTIF_DLL *GTIFNewEx(void *tif, GTErrorCallback error_callback,
                                    void *user_data);
    extern GTIF GTIF_DLL *GTIFNewSimpleTags(void *tif);
    extern GTIF GTIF_DLL *GTIFNewWithMethods(void *tif, TIFFMethod *);
    extern GTIF GTIF_DLL *GTIFNewWithMethodsEx(void *tif, TIFFMethod *methods,
                                               GTErrorCallback error_callback,
                                               void *user_data);
    extern void GTIF_DLL GTIFFree(GTIF *gtif);

    extern int GTIF_DLL GTIFWriteKeys(GTIF *gtif);
    extern void GTIF_DLL GTIFDirectoryInfo(GTIF *gtif, int *versions,
                                            int *keycount);
    extern void GTIF_DLL *GTIFGetUserData(GTIF *gtif);
    extern int GTIF_DLL GTIFSetVersionNumbers(GTIF *gtif,
                                              unsigned short version,
                                              unsigned short key_revision,
                                              unsigned short minor_revision);

    extern int GTIF_DLL GTIFKeyInfo(GTIF *gtif, geokey_t key, int *size,
                                    tagtype_t *type);
    extern int GTIF_DLL GTIFKeyGet(GTIF *gtif, geokey_t key, void *val,
                                   int index, int count);
    extern int GTIF_DLL GTIFKeyGetASCII(GTIF *gtif, geokey_t key, char *szStr,
                                        int szStrMaxLen);
    extern int GTIF_DLL GTIFKeyGetSHORT(GTIF *gtif, geokey_t key,
                                        unsigned short *val, int index,
                                        int count);
    extern int GTIF_DLL GTIFKeyGetDOUBLE(GTIF *gtif, geokey_t key, double *val,
                                         int index, int count);
    extern int GTIF_DLL GTIFKeySet(GTIF *gtif, geokey_t keyID, tagtype_t type,
                                   int count, ...);

    extern void GTIF_DLL GTIFPrint(GTIF *gtif, GTIFPrintMethod print,
                                   void *aux);
    extern int GTIF_DLL GTIFImport(GTIF *gtif, GTIFReadMethod scan, void *aux);

    extern char GTIF_DLL *GTIFKeyName(geokey_t key);
    extern const char GTIF_DLL *GTIFKeyNameEx(GTIF *gtif, geokey_t key);
    extern char GTIF_DLL *GTIFValueName(geokey_t key, int value);
    extern const char GTIF_DLL *GTIFValueNameEx(GTIF *gtif, geokey_t key,
                                                int value);
    extern char GTIF_DLL *GTIFTypeName(tagtype_t type);
    extern char GTIF_DLL *GTIFTagName(int tag);

    extern int GTIF_DLL GTIFKeyCode(const char *key);
    extern int GTIF_DLL GTIFValueCode(geokey_t key, const char *value);
    extern int GTIF_DLL GTIFTypeCode(const char *type);
    extern int GTIF_DLL GTIFTagCode(const char *tag);

    extern int GTIF_DLL GTIFImageToPCS(GTIF *gtif, double *x, double *y);
    extern int GTIF_DLL GTIFPCSToImage(GTIF *gtif, double *x, double *y);

#ifdef __cplusplus
}
#endif

#endif /* LIBGEOTIFF_GEOTIFF_H_ */
